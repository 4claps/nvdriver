# nvdriver

<img width="2172" height="724" alt="image" src="https://github.com/user-attachments/assets/a8c2c70c-a365-4ad2-a738-7e89e749555e" />

> **Platform:** This is the **Linux** driver repository. For Windows, see **[`nvdriver/nvdriver-windows`](https://github.com/nvdriver/nvdriver-windows)**.

I am taking applications for co-maintainer, if you have been contributing and wish to help maintain this project, please reach out.  eric@quixi.ai

`nvdriver` (`nvidia_rs.ko`) is a clean-room, open-source `#![no_std]` Rust Linux kernel driver for NVIDIA GPUs. The goal is a full drop-in replacement for NVIDIA's proprietary kernel driver across core Linux hardware support, CUDA compute, 3D graphics (Vulkan/OpenGL), and Linux desktop video output (Wayland/X11/KMS), without the software restrictions NVIDIA ships in the closed driver.

It works with unmodified NVIDIA userspace (`libcuda.so`, `libnvidia-ml.so`, `nvidia-smi`, `NVENC`/`NVDEC`, PyTorch, cuDNN, NCCL, `llama.cpp`, Vulkan/OpenGL) and ships both standalone companion modules (`nvidia_rs_modeset.ko`, `nvidia_rs_drm.ko`, `nvidia_rs_peermem.ko`) and `CONFIG_MODVERSIONS` bridges for stock `nvidia-uvm.ko` and `nvidia-modeset.ko`/`nvidia-drm.ko`. One codebase covers pre-GSP GPUs (Maxwell, Pascal, Volta) alongside Turing, Ampere, Hopper, Ada Lovelace, Blackwell, and Rubin.

On Tesla V100 (`GV100`), `nvdriver` also supports opt-in HBM2 overclocking to 1107 MHz (V100S factory spec, +26.2% memory bandwidth, `1,041.7 GB/s` per card / `8.33 TB/s` across 8x V100) using `v100_hbm_ndiv=82`, along with dynamic P0 boost (`1290 MHz` default / `1425 MHz` configurable, `1380 MHz` XBAR, 1 Hz thermal guard) and live `nvidia-smi` / `hwmon` telemetry. The V100 HBM2 clock unlock builds on the hardware work of [arikamidotnet](https://github.com/arikamidotnet) and [FBR-ROM/FBR-RAM-Downloader](https://github.com/FBR-ROM/FBR-RAM-Downloader).

---

## Goals

- **Core Linux driver:** Native `#![no_std]` Rust bring-up for Maxwell through Blackwell and Rubin. Handles PCI/MMU/Pre-GSP and GSP-RM boot, `nvidia-smi`/NVML, `/sys/class/hwmon` sensors, clocks/power/thermals, NVENC/NVDEC, multi-GPU P2P/NVLink/RDMA, S3/RTD3 suspend, and both `x86_64` and `arm64`.
- **CUDA and compute:** Drop-in support for unmodified `libcuda.so`, UVM, PyTorch, cuDNN, NCCL, and `llama.cpp`, matching or beating the proprietary driver where hardware locks can be removed.
- **3D graphics (Vulkan and OpenGL):** Full hardware-accelerated rendering and compute with unmodified Vulkan and OpenGL stacks, including headless and PRIME render offload on datacenter and mining cards.
- **Linux desktop (video output):** Native display output for Wayland and X11 through `nvidia_rs_modeset.ko` and `nvidia_rs_drm.ko`: VBIOS DCB connector enumeration, KMS CRTC/plane/encoder pipelines, DP/HDMI/eDP link training, EDID, hotplug, and VRR/G-Sync on display-capable cards.

---

## What It Does Today

- **Unmodified userspace compatibility:** Runs stock `libcuda.so`, `libnvidia-ml.so`, `nvidia-smi`, `libnvidia-encode.so`, `libnvcuvid.so`, Vulkan/OpenGL userspace, PyTorch, cuDNN, NCCL, and `llama.cpp`, plus stock `nvidia-uvm.ko` and `nvidia-modeset.ko`/`nvidia-drm.ko` via version-aware bridges.
- **No artificial software locks:** Enables PCIe and Dynamic BAR1 P2P (`RMDynBar1P2PEnable=1` + `RMDisableFeatureDisablement=1`, plus optional PCIe P2P Atomics), Resizable BAR1 by default, native Linux `dma-buf` + `P2PDMA` / GPUDirect RDMA, unrestricted NVENC sessions and telemetry, full compute on mining cards (`CMP 100-210`, `170HX`, `90HX`, `70HX`, `50HX`, `40HX`, `30HX`, `P102-100`), opt-in SM Speed-Select FP32-accumulate Tensor unlock (`unlock_tensor_fp32_acc=1`), unprivileged hardware profiling (`unpriv_profiling=1` by default for non-root `ncu`/`nsys`/CUPTI), zero-reboot ECC toggle (`disable_ecc=1`), and vGPU/SR-IOV without CPUID or GRID licensing timers.
- **Opt-in HBM2/HBM2e and GDDR5X memory tuning:** Supports live runtime-writable HBM2 clock scaling on V100 (`v100_hbm_ndiv=82` for `1107 MHz` / +26.2% bandwidth, stock `877.5 MHz` by default for safety across all cards), multi-gen HBM2/HBM2e profiles for P100 and A100 (`p100_hbm_ndiv`, `ga100_hbm_ndiv`, verified with `tools/hbm_gate.py`), and Pascal GP102/GP104 GDDR5X timing profiles (`gddr5x_timing_profile`), with per-partition lock checks, automatic rollback on error, and clean restore on unload.
- **Native telemetry (`nvidia-smi` + `/sys/class/hwmon`):** Exposes per-GPU Linux `hwmon` sensors (`temp1_input`, `power1_average`, `in0_input`, `gpc_clock_mhz`, `mem_clock_mhz`, `gpu_util_pct`, `mem_util_pct` for `lm-sensors`, `btop`, `nvtop`, Prometheus `node_exporter`) alongside NVML/RMAPI telemetry (PROM BIT VBIOS version, `NV_PPWR_PMU_IDLE_COUNT` GPU/memory utilization, and PMGR I2C INA3221 power readings).
- **x86_64 and ARM64 PCIe (`ARCH=arm64`):** Builds for `x86_64-unknown-none` and `aarch64-unknown-none` (`-C target-feature=-neon,-fp-armv8`) with explicit non-coherent DMA cache sync (`dma_sync_single_for_cpu`/`device`) for ARM64 PCIe boards (RK3588, Ampere Altra, Apple Silicon Linux).
- **Pre-GSP and GSP-RM in one driver:** Drives Maxwell, Pascal, and Volta natively in Rust alongside Turing, Ampere, Hopper, Ada Lovelace, Blackwell (`620.70.06` GSP-RM default, `580` compat), and Rubin (`GR100`).
- **Kernel ABI hygiene:** `#![no_std]` Rust core linked into a thin Linux C shim, audited on every build for zero GOT relocations, zero SIMD/x87, zero `memcpy`/`memset`/`memmove`/`strlen` leaks, zero unwind sections, stack frames `<= 1,024` bytes, and `CONFIG_MITIGATION_RETHUNK`, `CONFIG_MITIGATION_SLS`, `CONFIG_X86_KERNEL_IBT`, and `CONFIG_CALL_PADDING` compatibility across Linux 5.15–7.3+.
- **Live Linux desktop video output & 3D gaming (GA102):** Verified Dual-4K@60Hz GNOME Wayland desktop (`DP-2` + `HDMI-1`), smooth OpenGL (`Xonotic` at 250 fps), and Vulkan + sparse resources (`Counter-Strike 2`) on physical RTX 3080 Ti via `nvidia_rs.ko` + `nvidia_rs_modeset_bridge.ko` backing stock `nvidia-modeset.ko`/`nvidia-drm.ko modeset=1`, alongside standalone `nvidia_rs_modeset.ko` / `nvidia_rs_drm.ko` KMS/DRM modules.
- **Tested on 8x physical V100s:** Verified side-by-side against stock NVIDIA `580.178.04` on 8x physical Tesla V100-SXM2-32GB (256 GiB VRAM): 77/77 CUDA Parity Suite checks, 8-GPU PyTorch/NCCL `AllReduce` (`59.71 GB/s` BusBW, `max_err = 0.0`), `8.33 TB/s` aggregate HBM2 STREAM Triad (at `1107 MHz`), multi-GPU FP16/FP32 GEMM and `llama.cpp`, 25.781 Gbps NVLink 2.0, H.264/HEVC NVENC & NVDEC, S3/S4 suspend/resume, and automatic Xid 31 fault recovery with clean module unload.

---

## Performance vs. Proprietary NVIDIA `580.178.04` (Tesla V100-SXM2-32GB)

### Single-GPU & 2-GPU NVLink Head-to-Head (Identical VFIO VMs, `0000:b2/b3:00.0`)

| Benchmark | Proprietary `580.178.04` (`877.5 MHz` HBM2) | `nvdriver` Stock HBM2 (`877.5 MHz`) | **`nvdriver` Opt-in Tuned** (`1107 MHz` HBM2 `v100_hbm_ndiv=82` + `1425`/`1380`/`1410 MHz` GPC/XBAR/SYS) | Tuned vs. Proprietary |
|---|---:|---:|---:|---:|
| **PyTorch STREAM Triad** (768 MiB) | `821.85 GB/s` | `831.78 GB/s` | **`1,040.75 GB/s`** | **+26.6% (>1 TB/s!)** |
| **HBM2 D2D Copy** (512 MiB) | `819.01 GB/s` | `817.51 GB/s` | **`1,018.28 GB/s`** | **+24.3% (>1 TB/s!)** |
| **FP16 Tensor Core GEMM** (8192³) | `97.69 TFLOPS` | `103.39 TFLOPS` | **`107.17 TFLOPS`** | **+9.7%** |
| **FP32 GEMM** (8192³) | `14.18 TFLOPS` | `13.91 TFLOPS` | **`14.37 TFLOPS`** | **+1.3%** |
| **Memory-Bound LayerNorm + GELU** | `2.612 ms` | `2.636 ms` | **`2.126 ms`** | **1.23x faster** |
| **`llama.cpp` Prompt Eval (`pp512`)** | `31,067 tok/s` | `32,886 tok/s` | **`34,884 tok/s`** | **+12.3%** |
| **Transformer Layer Fwd + Bwd** | `13.245 ms` | `14.174 ms` | **`12.885 ms`** | **+2.7% faster** |
| **CUDA Graph 50-op Replay** | `76.17 µs` | `80.20 µs` | **`80.20 µs`** | **95.0% parity** |
| **PCIe Pinned H2D / D2H** (256 MiB) | `12.39 / 13.16 GB/s` | `12.37 / 13.16 GB/s` | **`12.40 / 13.16 GB/s`** | **100% parity** |
| **2-GPU NVLink 2.0 `NV2` Bidir / Unidir** | `94.0 / 48.1 GB/s` | `96.98 / 48.49 GB/s` | **`96.98 / 48.49 GB/s`** | **+3.2% (25.781 Gbps)** |

### Bare-Metal 8x Tesla V100-SXM2-32GB (`geodd03`, 256 GiB VRAM)

| Workload | Measured on `nvidia_rs.ko` |
|---|---|
| **8x V100 HBM2 STREAM Triad (`1107 MHz`)** | **`8,334.1 GB/s` (`8.33 TB/s`)** aggregate (`1,041.3–1,041.9 GB/s` per GPU) |
| **8-GPU PyTorch/NCCL `AllReduce` (FP16 256 MiB)** | **`59.71 GB/s` BusBW** (`34.12 GB/s` AlgBW, `max_err = 0.0`) |
| **8-GPU PyTorch DDP Transformer (92.4M, FP16 AMP)** | **`497,072 tok/s`** (`970.8 samples/s`, **`275.4 TFLOPS`** eff., `0.0e+00` weight parity) |
| **8-GPU Simultaneous FP16 / FP32 GEMM (`8192³`)** | **`776.14 TFLOPS` FP16 / `103.44 TFLOPS` FP32** aggregate (`1290 MHz`, `97.00–97.03 TFLOPS`/GPU; `106.8 TFLOPS`/GPU @ `1425 MHz`) |
| **8-GPU Layer-Split `llama.cpp` (`-sm layer`, 256 GiB)** | **`30,169.8 tok/s` `pp512`**, **`492.28 tok/s` `tg128`** across all 8 GPUs |

See [docs/PARITY_AND_UNLOCKS.md](docs/PARITY_AND_UNLOCKS.md) for the full 3-way breakdown comparing stock `877.5 MHz` vs. unlocked `1107 MHz` HBM2 (`v100_hbm_ndiv=82`).

### GGUF model loading

`tools/llama_cpp_load.py` checks local GGUF metadata and shard numbering before launching
the runtime. Supply free VRAM in MiB in visible device order. When weights exceed
the total budget, the runtime fitter can choose the GPU split and expert placement.
An explicit `--cpu-experts all` or `--cpu-experts N` uses manual placement and
keeps all experts or the first N layers of experts in host memory. Manual GPU
splits use the remaining budget on each device. File size estimates weight
placement. The runtime also needs space for the KV cache and working buffers.

```sh
python3 tools/llama_cpp_load.py target/models/model.gguf --gpu-mib 30000,30000
```

`--run` times startup and reports CUDA model buffers. Warmup is disabled, and omitting
`--prompt-file` supplies a placeholder prompt and generates zero tokens.
Use `--binary` with a local `llama-completion` built for the model and GPU. Compare
`--load-mode mmap` and `--load-mode dio` with a runtime that supports those options.
Interpret startup timings in light of the operating system's page cache. Use the
repository hardware gate and approved guest workflow before running on the V100s.
[llama.cpp completion options](https://github.com/ggml-org/llama.cpp/blob/master/tools/completion/README.md)

Add `--prompt-file` to measure prompt processing and decoding separately. The JSON
report includes the runtime's processed token count and tokens per second for both
phases. Tune `--threads` and `--threads-batch` independently when using CPU experts.
`--batch-size`, `--ubatch-size`, and `--flash-attn` let you compare GPU settings.
`--prompt-cache-dir` stores prompt state for repeat runs with the same model,
runtime settings, and prompt. Use a directory you own with no other writers.
Compare processed token counts when measuring a cache hit.

```sh
python3 tools/llama_cpp_load.py target/models/model.gguf --gpu-mib 30000,30000 \
  --run --prompt-file prompt.txt --tokens 128 --prompt-cache-dir target/prompt-cache
```

Step 5 Preview requires a compatible runtime for its specific checkpoint. The
experimental GGUF release documents a CUDA fork and the tested architectures.
V100 loading and speed remain unverified here. [StepFun deployment guide](https://github.com/stepfun-ai/Step-5-Preview) · [Experimental GGUF runtime](https://huggingface.co/smalinin/Step-5-Preview-GGUF)

### PyTorch training throughput

`tools/pytorch_training_perf.py` compares gradient synchronization on every
microbatch with synchronization at the end of each optimizer update. Both runs
use the same effective batch. A four-microbatch update needs one synchronizing
backward pass in the deferred mode. The benchmark reports tokens per second,
wall time per update, and CUDA peak allocated memory when applicable. DDP uses
gradient views into reduction buckets. Peak CUDA memory is measured after
warmup and before report generation.

```sh
torchrun --standalone --nproc-per-node=2 tools/pytorch_training_perf.py --device cpu --accumulate 4
```

For an approved CUDA run, select `--device cuda` and use one process per GPU.
`--fp16` enables CUDA autocast with gradient scaling, and `--fused-adamw` lets
you measure the fused optimizer separately. The benchmark uses synthetic,
device-resident batches. `train_update` accepts a sum-reduced loss. When
training with masked labels across DDP ranks, pass the global valid-label count
divided by world size as `loss_normalizer` on each rank. [PyTorch DDP guidance](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) · [PyTorch AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html)

### CUDA transfer and training diagnostics

`python3 tools/perf_bench.py --queued-transfers` also measures pinned H2D and D2H
copies queued on a private CUDA stream. Each timed batch waits for completion
once. The benchmark checks the first and last words of each transfer outside
the timed region. It releases the 512 MiB device-to-device destination buffer
before allocating the 256 MiB pinned host buffer. [CUDA copy synchronization](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html)

The native CUDA DDP harness stores loss samples on-device and reads the full
history once per GPU. The worker barriers still order forward and backward work
before the peer reductions. Use the repository's existing hardware gates for
live diagnostics.


---

## GPU Support Matrix

GPU families targeted by this driver, ordered newest to oldest and grouped by silicon and display outputs. Silicon results apply to the named devices and workloads. Results that depend on open pull requests are described below the matrix.

- **Core:** kernel bring-up, Pre-GSP/GSP-RM boot, `nvidia-smi`/NVML, `hwmon`, clocks and power
- **CUDA:** compute, UVM, PyTorch, `llama.cpp`, NCCL
- **Graphics:** Vulkan and OpenGL 3D rendering, including headless/PRIME offload
- **Display:** Linux desktop video output (KMS/DRM, DP/HDMI/eDP, Wayland/X11)
- **vs. Proprietary:** measured speedup over the proprietary NVIDIA driver

**Legend:** *(blank)* = supported target, not started · <img src="docs/assets/dial-25.svg" width="16" height="16" alt="25%" align="absmiddle" /> **25%** = offline HAL/firmware wired · <img src="docs/assets/dial-50.svg" width="16" height="16" alt="50%" align="absmiddle" /> **50%** = active silicon bring-up · <img src="docs/assets/dial-75.svg" width="16" height="16" alt="75%" align="absmiddle" /> **75%** = working on silicon (some dies or partial features) · <img src="docs/assets/dial-100.svg" width="16" height="16" alt="100%" align="absmiddle" /> **100%** = verified on silicon · `n/a` = no GPU-owned video outputs (headless or separate SoC display engine).

| GPU Series | Arch / Silicon | Core | CUDA | Graphics | Display | vs. Proprietary |
|---|---|:---:|:---:|:---:|:---:|:---:|
| **Rubin Datacenter** (`GR100`) | Rubin (`GR100`) | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - R620 GSP-RM arch profile and framing wired offline" /> | | | `n/a` | |
| **Blackwell Datacenter** (`GB300`, `GB200`, `B300`, `B200`, `B100`) | Blackwell 1 (`GB100`/`GB102`) | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - GSP-RM 620/580 + MMU V3 + FMC wired offline" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - MMU V3 + compute/CE classes wired offline" /> | | `n/a` | |
| **RTX PRO Blackwell Server** (`RTX PRO 6000 Blackwell Server`) | Blackwell 2 (`GB202`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - GSP-RM boot and stock nvidia-smi on 2x RTX PRO 6000 Blackwell Server Edition in a VFIO guest (#1104)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - CUDA parity suite, PyTorch digests equal to stock, P2P and FP8 on 2x RTX PRO 6000 Blackwell Server Edition in a VFIO guest (#1104/#1118)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - DRM/NVKMS UAPI scaffolding" /> | `n/a` | |
| **RTX PRO Blackwell Workstation** (`6000`–`500`, Desktop & Laptop) | Blackwell 2 (`GB202`–`GB207`) | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - GSP-RM 620/580 + MMU V3 wired offline" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - MMU V3 + compute/CE classes wired offline" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - DRM/NVKMS/Vulkan UAPI + Blackwell 0xcd40 inline-to-memory wired (#417/#608)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Stage 1 & Stage 2 Blackwell CA display (0xca70-0xca7e) wired (#608/#621)" /> | |
| **GeForce RTX 50 Series** (`5090`/`5090 D`, `5080`, `5070 Ti`, `5070`, `5060 Ti`, `5060`, `5050`, Desktop & Laptop; `GB10`; [50-series notes](docs/50-series-notes.md)) | Blackwell 2 (`GB202`–`GB207`/`GB10B`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - GB203 RTX 5070 Ti: GSP-RM 580 boot, open/close and clean unload on physical silicon (#1242); GB206 2x RTX 5060 Ti live GSP boot and PCIe P2P on the contributor fork (#430/#499/#609); GB207 RTX 5050 level-0 (#379); GB202/GB203 offline bring-up" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - CUDA and direct PCIe P2P LLM serving reported on 2x RTX 5060 Ti with 16 GiB BAR1 on the contributor fork (GB206, #430/#499/#609); RTX 5070 Ti CUDA smoke in a VFIO guest with 620.73.04 userspace (#896); 2x RTX 5080 and GB205 CUDA smoke with #991 stacked" /> | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - Vulkan transfer and compute on RTX 5070 (GB205, 20/20 processes with #417+#991) and RTX 5070 Ti/5080 (GB203, with #991); PR #417 alone hit DEVICE_LOST, and Vulkan drawing remains pending" /> | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - Blackwell CA display code (#608/#621), RTX 5050 connector bring-up (#189), and RTX 5070 Ti fbcon bring-up in PR #857" /> | **+10.4–12.2%** tensor-split prefill vs stock 615.71.09 (2× 5060 Ti, 16 GiB BAR1, [#499](https://github.com/nvdriver/nvdriver/issues/499)) |
| **Hopper Datacenter** (`GH200`, `H200`, `H100`, `H800`, `H20`) | Hopper (`GH100`) | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - GSP-RM + MMU V3 + FMC wired offline" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - MMU V3 + compute/CE classes wired offline" /> | | `n/a` | |
| **Ada Datacenter Headless** (`L20`, `L4`, `L2`) | Ada (`AD104`/`AD107`) | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Ada GSP-RM 580 + 615.71.09 GMCAPI profiles (#619) + scrubber path wired" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Ada compute/UVM classes wired" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - DRM/NVKMS UAPI scaffolding (#608)" /> | `n/a` | |
| **Ada Workstation & Display Datacenter** (`L40S`, `L40`, `RTX 6000`–`500 Ada`; *RTX 500 Ada Laptop verified*) | Ada (`AD102`–`AD107`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live on RTX 500 Ada Laptop GPU (AD107GLM, VFIO, #1595): GSP-RM 580.196.07 boot, nvidia-smi, 10/10 reloads with full booter-unload; Ada GSP-RM 580 + 615.71.09 GMCAPI profiles (#619)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - CUDA parity suite (26/26 digests equal to stock 580.196.07, #1616) and smoke, 12 concurrent NVENC sessions and H.264/HEVC/AV1 through ffmpeg on RTX 500 Ada Laptop GPU (AD107GLM, VFIO, #1595); MPS clients fail (#1625)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Vulkan instance, device, transfer, compute and offscreen draw matching stock 580.196.07 on RTX 500 Ada Laptop GPU (AD107GLM, #1425); OpenGL untested" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Stage 1 & Stage 2 Ada C7 display (0xc770-0xc77e) wired (#608/#620)" /> | |
| **GeForce RTX 40 Series** (`4090`–`4050`, Desktop & Laptop; *4090, 4060, 4060 Laptop verified*; [40-series notes](docs/40-series-notes.md)) | Ada (`AD102`–`AD107`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live on RTX 4090 (#236), RTX 4060 (AD107: auto 580.196.07 GSP-RM, nvidia-smi, hwmon, clean unload, #145/#167/#1026), and RTX 4060 Laptop (#540); GSP-RM 615.71.09 GMCAPI (#619) & Ada boot firmware install (#502)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - 77/77 CUDA parity suite + UVM + H.264/HEVC/AV1 NVENC/NVDEC (0 diffs vs stock 580.196.07) on RTX 4060 (AD107, #167/#1026), 37/37 CUDA parity checks on RTX 4090 (#236), and verified CUDA on RTX 4060 Laptop (#540)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live on RTX 4060 (AD107, #1026/#1027/#1042): offscreen Vulkan 1.4 3D VkGraphicsPipeline/SPIR-V draw and EGL/GBM OpenGL ES 3.2 matching stock 580.196.07 bit-for-bit, plus Weston 16 GL renderer" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live on RTX 4060 (AD107, #1027/#1042) via standalone nvidia_rs_modeset + nvidia_rs_drm: HDMI-A-2 3440x1440@50Hz KMS/fbdev (0 Xid 56, HW DISP vblanks), Weston 16 DRM Wayland compositor (HW cursor + explicit sync), and clean unload; other AD102-AD106 cards pending" /> | **9.8×** cold init / **2.45×** CUDA suite / **2.2–2.9×** 1080p NVENC/NVDEC (RTX 4060 default; **99.9–100%** warm BW/Tensor — [details](docs/40-series-notes.md)) |
| **Ampere Datacenter HBM** (`A100`, `A800`, `A30`; *A100 verified*) | Ampere (`GA100`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live on 4x 80 GiB GA100 (PCIe Gen4 x16, GSP-RM 580/615, 8-lane CE scrubber, 80 GiB BAR1, HBM2e DDLL, #378) + A100 PCIe 40 GB NVGI PROM/V2 FWSEC (#585)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified full GA100 compute, 4-GPU tensor-parallel LLM serving, AMD EPYC static BAR1 P2P, and POSIX FD VMM IPC (#378)" /> | | `n/a` | |
| **Ampere Datacenter PCIe Headless** (`A16`, `A10`, `A10G`, `A2`) | Ampere (`GA102`/`GA107`) | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - GA10x GSP-RM 580 + 615.71.09 GMCAPI profiles (#619) wired" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - GA10x compute/UVM classes wired" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - DRM/NVKMS UAPI wired (#608)" /> | `n/a` | |
| **Ampere Workstation & Display Datacenter** (`A40`, `RTX A6000`–`A400`; *RTX A4500, A400 verified*) | Ampere (`GA102`–`GA107`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live on RTX A4500 (GA102GL, #504) and RTX A400 (GA107GL, #629) with nvidia-smi, hwmon, and clean rmmod; GA104/GA106 pending" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified CUDA + llama.cpp bench parity on RTX A4500 (#504) and CUDA/UVM smoke on RTX A400 (#629)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - DRM/NVKMS UAPI wired (#608)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Stage 1 modeset bridge & Stage 2 standalone nvidia_rs_modeset/drm wired (#608)" /> | |
| **GeForce RTX 30 Series** (`3090 Ti`–`3050`, `RTX 2050`/`MX570`; *3090, 3080 Ti, 3060, 3080 Ti/3050/3050 Ti Laptop verified*) | Ampere (`GA102`–`GA107`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live on RTX 3090 (#25/#562), RTX 3080 Ti (#383), RTX 3060 (GA106 R620 GSP-RM #363 + SR-IOV/vGPU #364), RTX 3080 Ti Laptop (GA103, #522), and RTX 3050/3050 Ti Laptop (#147/#187); GSP-RM 615.71.09 (#619)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified CUDA + PyTorch stock parity on RTX 3090 (#25/#562), 11.1 GB/s CE P2P on GA103 (#522), and CUDA 12 matrix on RTX 3050 Laptop (#187)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live OpenGL (Xonotic 250 fps) + Vulkan/sparse (CS2) on RTX 3080 Ti (#383), Vulkan 1.4/OpenGL 4.6/Blender 5.3 EEVEE on RTX 3060 (GA106, #363), and Vulkan 1.4 on GA107M (#266)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live Dual-4K@60Hz GNOME Wayland desktop (DP-2 + HDMI-1) on RTX 3080 Ti (#383) via modeset bridge + Stage 2 standalone nvidia_rs_modeset/drm (#608)" /> |  |
| **Ampere Mining** (`CMP 170HX`, `90HX`, `70HX`; *CMP 170HX verified*) | Ampere (`GA100`/`GA102`/`GA104`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Unlocked in CMP_UNLOCK_PRODUCTS; verified live GA100/CMP 170HX GSP-RM 580/615 bring-up & HBM2e DDLL (#378) + CMP 90HX bring-up (#57)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live GA100/CMP 170HX compute & multi-GPU tensor-parallel LLM serving (#378)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Headless PRIME render offload scaffolding (#172)" /> | `n/a` | |
| **Tesla T4** | Turing (`TU104`) | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - Turing FWSEC-FRTS, SEC2 booters & TU104 scrubber landed (#267/#268/#590); T4 bring-up (#3)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Turing compute/CE classes wired" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - DRM/NVKMS UAPI wired (#608)" /> | `n/a` | |
| **Quadro RTX / TITAN RTX / T-Series** (`RTX 8000`–`3000`, `T1200`–`T400`) | Turing (`TU102`–`TU117`) | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - Turing GSP-RM booters & TU104 SEC2 scrubber landed (#267/#590); Quadro RTX 6000 (#39) and Quadro RTX 4000 (TU104, #544) level-9 bring-up" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Turing compute/CE classes wired" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - DRM/NVKMS UAPI wired (#608)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Stage 1 modeset bridge & Stage 2 standalone nvidia_rs_modeset/drm wired (#608)" /> | |
| **GeForce RTX 20 Series** (`2080 Ti`–`2060`, Desktop & Laptop; *2060 verified*) | Turing (`TU102`–`TU106`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live GSP-RM boot on RTX 2060 (TU106, #436); bundled TU102/TU116 booters, TU104 SEC2 scrubber (#590), and 580.178.04/580.196.07 support (#267/#268)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified 25/25 CUDA Parity Suite digests matching stock 580.178.04 on RTX 2060 (TU106, #436)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - DRM/NVKMS UAPI wired (#608)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Stage 1 modeset bridge & Stage 2 standalone nvidia_rs_modeset/drm wired (#608)" /> | |
| **GeForce GTX 16 Series** (`1660 Ti`–`1630`, Desktop & Laptop; `MX550`/`MX450`; *1650 verified*) | Turing (`TU116`–`TU117`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Live GSP-RM boot, nvidia-smi, 10/10 warm reloads and FLR recovery on GTX 1650 (TU117, VFIO, #1535); GSP-RM boot on GTX 1660 SUPER (PR #845)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - 25/25 CUDA parity digests equal to stock 580.178.04/580.196.07 and H.264/HEVC NVENC/NVDEC bitstream parity on GTX 1650 (TU117, VFIO, #1535); native CUDA checks on GTX 1660 SUPER (PR #845)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - DRM/NVKMS UAPI wired (#608)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Stage 1 modeset bridge & Stage 2 standalone nvidia_rs_modeset/drm wired (#608)" /> |  |
| **Turing Mining** (`CMP 50HX`, `40HX`, `30HX`) | Turing (`TU102`/`TU106`/`TU116`) | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Unlocked in CMP_UNLOCK_PRODUCTS + Turing booters" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Turing compute/CE classes wired" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Headless PRIME render offload scaffolding (#172)" /> | `n/a` | |
| **Tesla V100** (`SXM2`, `SXM3`, `PCIe 16GB/32GB`, `V100S`; [V100 notes](docs/v100-notes.md)) | Volta (`GV100`) | <img src="docs/assets/dial-100.svg" width="18" height="18" alt="100% verified" title="100% - Verified on 8x V100-SXM2-32GB & 4x V100-SXM2-16GB (NVML, hwmon, live nvidia-smi -pl #573, NVLink 2.0, S3/RTD3, Xid 31 recovery, Voyager VOLT #534; auto VBIOS 1530 MHz V/F + P8 300 MHz/650 mV idle on PRs #1196/#1216)" /> | <img src="docs/assets/dial-100.svg" width="18" height="18" alt="100% verified" title="100% - 77/77 CUDA Parity Suite, 8-GPU PyTorch/NCCL, llama.cpp, vLLM Host KV (#566), H.264/HEVC NVENC/NVDEC (0 diffs), plus 12-replica llama-server & 4-GPU Whisper/Applio bare-metal production runs (PR #1216)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - DRM render node & modeset bridge wired; full Vulkan/GL 3D validation pending" /> | `n/a` | **+26.8%** BW / **+9.7–13.5%** FP16 / **-38.5%** idle W ([details](docs/v100-notes.md)) |
| **Quadro GV100 / TITAN V** (*Quadro GV100 32GB verified*) | Volta (`GV100`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified on 6x physical Quadro GV100 32GB (10de:1dba, VGA class 0x030000, display-aware VRAM placement, PDISP preserve, NVDEC VPR scrub via fuse 0x2167c, 256 MiB BAR1 partial PDE0, per-rail boot-voltage NAFLL cap, NVLink 2.0, nvidia-smi, hwmon, clean rmmod/reload); TITAN V (0x1d81) silicon test pending" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live CUDA SAXPY + 27.46 GiB full-VRAM sweeps (covering former VPR range) across all 6x Quadro GV100 32GB alongside 2x Tesla V100 16GB (8/8 GPUs, 0 errs, 0 ECC errors); TITAN V silicon test pending" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - DRM/modeset bridge wired" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Display/DCB/KMS scaffolding; scanout pending" /> | |
| **CMP 100-210** | Volta (`GV100`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Unlocked in CMP_UNLOCK_PRODUCTS; verified live on 0x1df4 12 GB (#399) with HBM2 unlock; 0x1d84 WPR1 unload open (#558)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified 96.8 TFLOPS FP16 GEMM on 0x1df4 (#399); shares verified GV100 CUDA/UVM stack" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Headless PRIME render offload scaffolding" /> | `n/a` | |
| **Jetson AGX Xavier** (`Tegra194`, integrated) | Volta Integrated (`GV11B`, `sm_72`) | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - GV11B arch profile + VoltaIntegrated MMU (#355), opt-in tegra_gv11b=1 platform driver/firmware loader/sysmem BAR2/IRQs (#385/#435), power/hwmon/DVFS/NVML/runtime PM (#443/#444/#467/#594/#602), privring/sysmem FB (#468) wired offline; silicon bring-up pending" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - sm_72 RM API/sysmem USERD (#356/#438), Volta UVM arch 0x150 + 40-bit DMA (#439/#593/#601), sysmem GR/FECS/GPCCS (#469), PMU HS ACR (#470) wired offline; runtime silicon execution pending" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Volta 3D 0xc397 / 2D 0x902d GR0 classes (#440) + opt-in tegra_gv11b=1 render-only DRM node (#441) wired offline; Tegra scanout stays on tegra-drm" /> | `n/a` | |
| **Tesla P100** (`SXM2`, `PCIe 12GB/16GB`) | Pascal (`GP100`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live on 2x/4x Tesla P100-PCIe-16GB (#1/#141): nvidia-smi, 1328 MHz core clock plan, stepped HBM2 overclock to 837/850.5 MHz (#1/#207), physical capacity guard (#599), live CE caps (#352)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live 2-GPU 27B llama.cpp matching stock 580.178.04 token-for-token (0/130 diffs at 837 MHz HBM2, #1/#141) + pre-GSP UVM L2 cache eviction (#568)" /> | | `n/a` | **+22%** BW / **+7%** tok/s (837 MHz HBM2) |
| **Tesla P40 / P6 / P4** | Pascal (`GP102`/`GP104`) | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - Live nvidia-smi on physical P40 (#177/#339) and Tesla P4 stages 0-9 (#586), NVDEC VPR scrubber (#433), XP PCIe Gen3 retrain (#524)" /> | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - GP102/GP104 CUDA bring-up (#177/#339/#358/#545/#554) and UVM L2 eviction work (#568). Tesla P4 signed CUDA and IPC reported on draft PR #897" /> |  | `n/a` |  |
| **Quadro Pascal & TITAN** (`Quadro GP100`, `P6000`–`P400`, `TITAN Xp`, `TITAN X`; *P2000 Mobile verified*) | Pascal (`GP100`–`GP107`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live bring-up & signed-PMU automatic boost on Quadro P2000 Mobile (GP107, #332), NVDEC VPR scrubber (#433), XP PCIe Gen3 retrain (#524)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live CUDA runtime on Quadro P2000 Mobile (GP107, #332) + GP102/GP104/GP106 Pascal CUDA runtime (#358/#545)" /> | | | |
| **GeForce GTX 10 / GT 10 Series** (`1080 Ti`–`1010`, Desktop & Laptop; `MX350`–`MX150`; *1080 Ti, 1070 Ti, 1070 verified*) | Pascal (`GP102`–`GP108`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live on GTX 1080 Ti (GP102: Boost 3.0 1961 MHz, GDDR5X 5505 MHz, PMU fan curve, VPR scrub, PCIe Gen3 #433/#476/#483/#524/#530/#545), GTX 1070 Ti (GP104: Boost 3.0 & GDDR5 P0 #554), 2x GTX 1070 (#358/#628), GTX 1080 (#616), and GTX 1050 Ti (#332/#345)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live CUDA runtime on GP102 GTX 1080 Ti (#545/#411/#476/#530), GP104 GTX 1070 Ti (#554) & 2x GTX 1070 (#358/#628), GP106 (#358), and GP107 (#332), plus UVM L2 cache eviction (#568) and TLB PRI_FIFO_EMPTY (#611)" /> | | | |
| **Pascal Mining** (`P102-100`, `P104-100`, `P106-100`, `P106-090`; *P106-100 verified*) | Pascal (`GP102`–`GP106`) | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - P102-100 unlocked (#342); verified live P106-100 (GP106) bring-up with FECS boot-interrupt ack (#358); XP PCIe Gen3 retrain (#524)" /> | <img src="docs/assets/dial-75.svg" width="18" height="18" alt="75% partial silicon" title="75% - Verified live GP106 CUDA runtime on P106-100 (#358) + GP102/GP104 Pascal CUDA runtime (#545/#358)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Headless PRIME render offload scaffolding (#172)" /> | `n/a` | |
| **Tesla Maxwell** (`M60`, `M40`, `M10`, `M6`, `M4`) | Maxwell 2/1 (`GM20x`/`GM107`) | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - Pre-GSP HALs + Tesla M10 product admission (#270), CE caps (#286), per-FBPA CSTATUS VRAM sizing (#617), TLB PRI_FIFO_EMPTY sync (#611), and GM200 M40 cold POST on PR #858" /> | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - Tesla M40 24 GB CUDA kernels and copies reported on the opt-in GM200 path in PR #858" /> |  | `n/a` |  |
| **Quadro Maxwell & TITAN** (`M6000`–`M520`, `K2200`–`K620`, `NVS 810`, `GTX TITAN X`) | Maxwell 2/1 (`GM20x`/`GM107`) | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - Active community GM200 TITAN X bring-up (#24) + per-FBPA VRAM sizing (#617) and TLB sync (#611)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Maxwell MMU V1 & compute classes wired offline" /> | | | |
| **GeForce GTX 900 Series** (`980 Ti`–`950`, Desktop & Laptop) | Maxwell 2 (`GM200`–`GM206`) | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - Active community GM204 GTX 970 (#615/#617 per-FBPA VRAM sizing) and GM206 GTX 960 bring-up (#84/#338 silicon class list, CE/GR/FIFO topology) + TLB sync (#611)" /> | <img src="docs/assets/dial-25.svg" width="18" height="18" alt="25% offline" title="25% - Maxwell MMU V1 & compute classes wired offline" /> | | | |
| **GeForce GTX 750 Ti / 750 / 745 & `800M`/`900M`** (`940MX`/`MX130`/`MX110`) | Maxwell 1 (`GM107`–`GM108`) | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - GM10x HALs, live telemetry/clocks/VBIOS (#1185/#1314/#1279/#1450/#1456), copy-engine admission (#1045/#1144/#1192/#1354), and GM108 940MX cold POST (PR #693)" /> | <img src="docs/assets/dial-50.svg" width="18" height="18" alt="50% bring-up" title="50% - Master still stops at GPFIFO_SCHEDULE on GM107; single-topic GM107 CUDA split tracked in #1337 (superseding idle #643/#645 and closed #856). Development branches: CUDA samples on M2000M (#245); CUDA and llama.cpp on 750 Ti and M10" /> |  |  |  |

Notes:
- **vs. Proprietary** shows real-silicon deltas vs. stock NVIDIA drivers. On Tesla V100 (`v100_hbm_ndiv=82`), that is `+26.8%` STREAM Triad HBM2 bandwidth, `+9.7%` FP16 Tensor Core GEMM, and `+12.3%` `llama.cpp` prompt eval; on 2× Tesla P100 (`p100_hbm_ndiv=62`, `#1`), `837 MHz` HBM2 adds `+22%` copy bandwidth and `+7%` 27B LLM generation speed with 0/130 token diffs; on 2× RTX 5060 Ti (`GB206`), direct PCIe P2P delivered `+10.4–12.2%` tensor-split prefill throughput over stock `615.71.09` across the three tested prompt lengths on the contributor build with 16 GiB BAR1 per card. [#499](https://github.com/nvdriver/nvdriver/issues/499) Other GPUs will fill in as head-to-head benchmarks are run.
- **RTX 5060 Ti report conditions.** The paired tests used [jimdawdy-hub/nvdriver at `a7d6b73`](https://github.com/jimdawdy-hub/nvdriver/tree/a7d6b73bef722254cfbb895e8247f586dece4552) with 16 GiB BAR1 per card. On the same build with 256 MiB windows, the peer-enabled model suites passed 0 of 24 Qwen cases and 0 of 7 DeepSeek cases. [#430](https://github.com/nvdriver/nvdriver/issues/430)
- **Tesla V100 (`GV100`) report conditions.** Paired VFIO benchmarks on physical Tesla V100-SXM2-32GB vs. stock `580.178.04`, bare-metal 8× V100-SXM2-32GB & 4× V100-SXM2-16GB production runs, built-in HBM2/V/F unlocks, and `master` vs. open PR (`#1196`/`#1216`) scope are summarized in [docs/v100-notes.md](docs/v100-notes.md) (full tables in [docs/PARITY_AND_UNLOCKS.md](docs/PARITY_AND_UNLOCKS.md#verified-workloads--subsystem-parity-gv100-tesla-v100)).
- **RTX 4060 (`AD107`) report conditions.** Paired VFIO benchmarks on the same physical RTX 4060 (`10de:2882`) vs. stock `580.196.07` — plain-English summary, hardware-fuse notes, and out-of-the-box vs. warm-GPU results are in [docs/40-series-notes.md](docs/40-series-notes.md) (full tables in [docs/PARITY_AND_UNLOCKS.md](docs/PARITY_AND_UNLOCKS.md#head-to-head-performance-benchmark-ad107-geforce-rtx-4060), logs in [#1042](https://github.com/nvdriver/nvdriver/pull/1042#issuecomment-7533208463)).
- **Tegra / Jetson and older GPUs:** `Jetson AGX Xavier (T194 / GV11B)` offline core, UVM, and render-only DRM bring-up is wired (`platform_driver`/firmware loader/sysmem BAR2/IRQs `#385`/`#435`, render-only DRM `#441`, privring/sysmem FB/PDB TLB `#468`, sysmem GR/FECS/GPCCS `#469`, PMU HS ACR `#470`, Volta UVM `0x150` `#593`, runtime PM/fault recovery `#594`); `Jetson Orin (T234)` and `Thor (T264)` are not supported yet. Pre-Maxwell GPUs (Kepler, Fermi, Tesla) are outside the `580.x` driver scope.
- To test a card on real hardware, see [docs/GPU_BRINGUP_GUIDE.md](docs/GPU_BRINGUP_GUIDE.md). For the full 43-chip tuple table, verified workload digests, and disassembly notes on unlocked restrictions, see [docs/PARITY_AND_UNLOCKS.md](docs/PARITY_AND_UNLOCKS.md).

### Hardware results from open pull requests

These results were reported by contributors on the tested PR builds.

| GPU | Reported result | Evidence |
|---|---|---|
| RTX PRO 6000 Blackwell Server Edition (`GB202`, `10de:2bb5`) | In a VFIO guest with R580.178.04 userspace: GSP-RM boot, stock `nvidia-smi`, CUDA, the CUDA parity suite, PyTorch digests equal to stock (BF16 426 TFLOPS; stock 424-426), and Qwen3-0.6B greedy text equal to stock. Two cards in one guest: `torch.cuda.can_device_access_peer` is true both ways on nvidia_rs and false both ways on stock; card-to-card copies are equal on both drivers and run at the same speed (43.5 and 43.6 GB/s on nvidia_rs, 42.8 and 43.5 GB/s on stock). FP8 matrix multiply at about 830 TFLOPS per card with the same result as stock. Known gaps in the CUDA device properties: total memory (218 MB less), async engine count and pageable memory access. A 6-round soak in one guest gave the same training digest every round. Qwen3-0.6B: 56.9 vs 54.7 tok/s at batch 1, 1576 vs 1654 tok/s at batch 32. Needs the 64-bit BAR0 fix; two cards need one root port each in the VM runner. | [#1104](https://github.com/nvdriver/nvdriver/pull/1104), [#1118](https://github.com/nvdriver/nvdriver/pull/1118), [#1102](https://github.com/nvdriver/nvdriver/issues/1102) |
| Tesla V100 (`GV100`, 4× SXM2-16GB & 8× SXM2-32GB) | Auto VBIOS V/F scaling up to `1530 MHz` (`110.83 TFLOPS` FP16, +13.5% vs stock), 5 Hz live 300 W power-cap governor, automatic P8 `300 MHz / 650 mV` idle (`25.83 W` 1-GPU VFIO, -38.5% vs stock), full 4-GPU NVLink 2.0 (`48.22 GB/s` unidir / `96.43 GB/s` bidir), and sustained bare-metal production runs (12-replica `llama-server` TranslateGemma 4B with hidden-BAR2 fault method buffers and 4-GPU `faster_whisper` + PyTorch Applio RVC) with zero faults. | [#1196](https://github.com/nvdriver/nvdriver/pull/1196), [#1216](https://github.com/nvdriver/nvdriver/pull/1216), [docs/v100-notes.md](docs/v100-notes.md) |
| RTX 5070 Ti (`GB203`, `10de:2c05`) | Visible fbcon on two monitors. Unload emitted a warning. Wayland/X11, cursor, and hotplug tests are pending. A separate VFIO test reported CUDA smoke with R620.73.04 userspace and R580.178.04 firmware. | [#857](https://github.com/nvdriver/nvdriver/pull/857), [#896](https://github.com/nvdriver/nvdriver/pull/896) |
| RTX 5070 (`GB205`) | Vulkan transfer and compute ran on silicon. Vulkan drawing and display output remain unverified in this report. | [#417](https://github.com/nvdriver/nvdriver/pull/417) |
| RTX 3060 Ti (`GA104`) and RTX 3090 (`GA102`) | With a 256 MiB BAR1, the original PR reported desktop scanout and `vkcube` on a 3060 Ti. The port reported successful Vulkan device creation on a 3090. | [#556](https://github.com/nvdriver/nvdriver/pull/556), [#843](https://github.com/nvdriver/nvdriver/pull/843) |
| GTX 1660 SUPER (`TU116`, `10de:21c4`) | GSP-RM boot, native CUDA kernel checks, and clean unload in a VFIO guest. CUDA math library probes lacked the guest libraries. | [#845](https://github.com/nvdriver/nvdriver/pull/845) |
| Tesla P4 (`GP104`, `10de:1bb3`) | CUDA, cross-process IPC, and a 32-token LLM run matched stock R580.178.04 in paired VFIO guests. CUDA usable memory was about 431 MiB lower and the CUDA parity workload took 57 s vs 11 s on stock. Video engines are pending. | Draft [#897](https://github.com/nvdriver/nvdriver/pull/897) |
| Tesla M40 24 GB (`GM200`, `10de:17fd`) | Opt-in cold POST, CUDA kernel launches, and copies under R580 userspace. Memory ran at the boot clock. | [#858](https://github.com/nvdriver/nvdriver/pull/858) |
| GTX 750 (`GM107`, `10de:1381`) and GeForce 940MX (`GM108`, `10de:134d`) | GTX 750 reached GR firmware and golden-context initialization. GeForce 940MX completed cold POST and reported 2 GiB VRAM. The GM108 CUDA context is still incomplete. | [#643](https://github.com/nvdriver/nvdriver/pull/643), [#645](https://github.com/nvdriver/nvdriver/pull/645), [#693](https://github.com/nvdriver/nvdriver/pull/693), draft [#856](https://github.com/nvdriver/nvdriver/pull/856) |
| GTX 750 Ti (`GM107`, `10de:1380`) | After stock R580.178.04 prepared the card, the first `nvidia_rs` load passed a 64-word CUDA smoke test. llama.cpp ran MiniCPM5-1B Q4_K_M with all 25 layers on CUDA at 104.25 tokens/s prompt and 9.79 tokens/s generation in one run. The build combined SAFry76's Tesla M10 series, Dino Vitale's #611 TLB fixes, Scottcjn's #617 VRAM sizing and h4rm0n1c's #1045 copy-engine order. gdevenyi's #643 and #645 carry the equivalent FIFO, MMU and GR work upstream. Separate native-POST builds without stock preparation complete POST, then stall in CUDA context creation. | [Tested commit](https://github.com/h4rm0n1c/nvdriver/commit/7a1e1a4acb3947fc6eb03ab0b06fcfa8d61ac45a), [M10 series](https://github.com/SAFry76/nvdriver/commit/f74c58a9841043fe25c12a8183dcfca23b0c12b9), [#611](https://github.com/nvdriver/nvdriver/pull/611), [#617](https://github.com/nvdriver/nvdriver/pull/617), [#1045](https://github.com/nvdriver/nvdriver/pull/1045), [#643](https://github.com/nvdriver/nvdriver/pull/643), [#645](https://github.com/nvdriver/nvdriver/pull/645), [native POST report](https://github.com/nvdriver/nvdriver/issues/245#issuecomment-7541495746) |
| Tesla M10 (`GM107`, `10de:13bd`, 4× 8 GiB dies) | On stock-prepared die 3 (`0000:08:00.0`), development branch `m10-gm107-cuda-31338120` (`5540d3c3`) ran CUDA smoke tests, kernels, and a 139-cell sparse-read sweep (`128 KiB` big pages). `llama.cpp` output matched stock R580.178.04 byte for byte (94%/98% pp/tg with userspace clocks). On `master` (`0bf821c5`, post-#617), `nvidia-smi` matches stock at 8192 MiB and `cuDeviceTotalMem` reports 7680 MiB versus 8120 MiB on stock; GM107 CUDA is being split into single-topic PRs under #1337. | [#245](https://github.com/nvdriver/nvdriver/issues/245), [#617](https://github.com/nvdriver/nvdriver/pull/617), [#1337](https://github.com/nvdriver/nvdriver/issues/1337), [#1381](https://github.com/nvdriver/nvdriver/issues/1381), [`5540d3c3`](https://github.com/SAFry76/nvdriver/commit/5540d3c3) |

The Pascal desktop, workstation, and mining CUDA cells include development-branch tests. On `master` (`2294243b`), a GTX 1060 3GB (`GP106`, `10de:1c02`) reaches `nvidia-smi`, but CUDA context creation fails with error 999 ([#1593](https://github.com/nvdriver/nvdriver/issues/1593), [#1616](https://github.com/nvdriver/nvdriver/issues/1616)). Quadro P2000 Mobile, GTX 1080 Ti, GTX 1070, and P106-100 reports describe their specific branches and workloads. [#332](https://github.com/nvdriver/nvdriver/pull/332), [#545](https://github.com/nvdriver/nvdriver/pull/545), [#628](https://github.com/nvdriver/nvdriver/issues/628), [#358](https://github.com/nvdriver/nvdriver/pull/358)

---

## Quick Start

For a step-by-step distro install guide (Ubuntu/Debian, Arch/CachyOS, Fedora, NixOS, Secure Boot, upgrading, troubleshooting, and rollback), see [docs/INSTALL.md](docs/INSTALL.md).

### Prerequisites
- Linux `x86_64` or `arm64` (`aarch64`) with kernel headers (`/lib/modules/$(uname -r)/build`)
- Rust toolchain with the `x86_64-unknown-none` (or `aarch64-unknown-none`) target
- Existing NVIDIA userspace libraries (`libcuda.so`, `nvidia-smi`, etc.)

### Build & Validate
```sh
# Build nvidia_rs.ko and run the 36-step unit, oracle, QEMU guest & kernel-hygiene gate
sh tools/validate_all.sh

# ARM64 / SBC PCIe build (RK3588, Ampere Altra, Apple Silicon Linux)
ARCH=arm64 make modules

# Optional: x86_64 Unicorn binary oracles & companion module bridges
python3 tools/mock_gv100_diff.py
make uvm-bridge && python3 tools/check_uvm_symbol_conformance.py
make modeset-bridge && python3 tools/check_modeset_symbol_conformance.py
```

### Install & Module Options
Run `./install.sh` to install with `runtime_engines=1`, `pci_target=*`, and `BIND_DEV_NODES=1`. It extracts pre-GSP firmware packs, copies GSP blobs, writes `/etc/modprobe.d/nvdriver.conf` and udev rules, handles Secure Boot MOK signing, and on Volta `GV100` / Tesla V100 installs pinned [`volta-forever`](https://github.com/nbald/volta-forever) for CUDA 13 compatibility (pass `SKIP_VOLTA_FOREVER=1` to skip). Any `MODPROBE_ARGS` you pass are saved to `/etc/modprobe.d/nvdriver.conf` so they persist across reboots. `./uninstall.sh` unloads the modules and removes the files the installer wrote (`REMOVE_FIRMWARE=1` also deletes `/lib/firmware/nvidia-rs`). If the stock `nvidia` module is loaded, the uninstaller leaves `nvidia-persistenced` running.

Or set options directly in `/etc/modprobe.d/nvdriver.conf`:

```text
options nvidia_rs pci_target=* runtime_engines=1
```

> **UVM bridge PMA window (`uvm_pma_window`):** On GV100 and pre-GSP GPUs, the UVM bridge PMA window defaults to disabled (`uvm_pma_window=0`, fail-closed `(0, 0)`) so the RM user heap keeps all available VRAM and `nvidia_rs_uvm_bridge` receives no PMA frames. If you load `nvidia_rs_uvm_bridge` for UVM PMA allocations, pass `uvm_pma_window=1` (for example in `/etc/modprobe.d/nvdriver.conf` or `MODPROBE_ARGS`).

Key module parameters:
- `v100_hbm_ndiv=0` *(default = stock `877.5 MHz`, runtime-writable `0644`)*: GV100 / CMP 100-210 HBM2 clock divider. Opt in to `82` (`1107 MHz` V100S spec / +26.2%), `80` (`1080 MHz` / +23%), or `78` (`1053 MHz` / +20%). One V100-PCIe-32GB field report saw hangs or NaN results at 1107 and 1053 MHz while stock clocks ran clean; stability varies by card ([Issue #76](https://github.com/nvdriver/nvdriver/issues/76)).
- `v100_hbm_ndiv_map=""` *(optional, runtime-writable `0644`)*: Per-BDF GV100 HBM2 NDIV overrides (e.g. `v100_hbm_ndiv_map="0000:81:00.0=67,82:00.0=82"`), falling back to `v100_hbm_ndiv`.
- `p100_hbm_ndiv=0` / `ga100_hbm_ndiv=0` *(opt-in, runtime-writable `0644`; plus `p100_hbm_ndiv_map` / `ga100_hbm_ndiv_map`)*: Multi-gen HBM2/HBM2e clock dividers for GP100 and GA100 (see `tools/hbm_gate.py`).
- `gddr5x_timing_profile=0` *(opt-in, runtime-writable `0644`; plus `gddr5x_timing_map`)*: Runtime GDDR5X memory timing controller for Pascal GP102/GP104.
- `v100_p0_gpc_ndiv=190` *(default, runtime-writable `0644`, auto-capped to `172` / `1290 MHz` unless Level-3 HS voltage scaling succeeds)*: GV100 dynamic P0 GPC NAFLL divider; writable live via `/sys/module/nvidia_rs/parameters/v100_p0_gpc_ndiv` (plus `v100_p0_gpc_ndiv_map` for per-BDF overrides). The parameter always reads back the requested value; when the cap lowers a request, `dmesg` shows a `GV100 P0 GPC NDIV request capped` line with the requested and applied NDIV/MHz once per distinct capped request on each GPU (an uncapped request in between re-arms it) ([Issue #367](https://github.com/QuixiAI/nvdriver/issues/367)).
- `v100_p0_volt_uv=0` *(default, experimental)*: Optional GV100 LOGIC rail voltage target in µV (clamped to `[800_000, 1_050_000] µV` in `<= 25 mV` steps; `0` keeps VBIOS boot voltage and caps GPC at `1290 MHz`).
- `unlock_ada_tensor=0` *(alias `unlock_tensor_fp32_acc=0`, opt-in)*: Multi-gen SM Speed-Select FP32-accumulate Tensor Core unlock (PLM-guarded).
- `dyn_bar1_p2p=1` *(default)*: Enables Dynamic BAR1 P2P (`RMDynBar1P2PEnable=1` + `RMDisableFeatureDisablement=1` + `RMForceP2PType=2`) in the GSP-RM registry alongside `EnableResizableBar=1`.
- `unpriv_profiling=1` *(default)*: Allows non-root CUPTI / `ncu` / `nsys` hardware performance counters (`RMRestrictProfilingToAdminUsers=0`).
- `disable_ecc=0` *(opt-in)*: Zero-reboot ECC disable toggle across RMAPI, UVM, and GSP-RM without flashing InfoROM.
- `live_pci_irq=1` *(default)*: Enables storm-guarded hardware MSI-X/PCI IRQ handling across PFIFO, PGRAPH, PMU, THERM, and HUB/MMU (`0` to disable).
- `enable_resizable_bar=1` *(default)*: Expands BAR1 to the largest supported ReBAR aperture automatically.
- `force_p2p=0x11` *(default)*: Enables PCIe P2P Read+Write (`0x211` adds PCIe P2P Atomics).
- `force_pcie_gen=0` *(opt-in, runtime-writable `0644`; plus `force_pcie_gen_map`)*: Overrides target PCIe link generation, clamped to upstream bridge `LNKCAP`.
- `vram_limit_mb=0` *(opt-in)*: Caps exposed VRAM size in MiB (useful for testing or isolating bad memory regions).
- `idle_pstate=0` *(opt-in, runtime-writable `0644`; plus `idle_pstate_delay_s=5`, `idle_pstate_gpc_khz=0`)*: Activity-wake idle clock governor.
- `hwmon_poll_ms` *(runtime-writable `0644`)*: Cache TTL in ms for on-demand GSP-RM `hwmon` telemetry polling.
- `gsp_abi=620` *(default)*: Selects GSP-RM `620.70.06` / `620.73.04` MCTP+NVDM framing for Turing–Blackwell–Rubin (`580` for `580.178.04` compat).
- With `driver_version=auto` and `strict_version_check=0` *(defaults)*, each open file keeps the version it negotiates. Files that skip negotiation use a shared fallback that tracks the most recently negotiated version.
  On hosts with mixed userspace versions, running a 620-series `nvidia-smi` can therefore change the version seen by a later 580-series CUDA process and cause `cuInit` to fail with error 803 ([#1581](https://github.com/nvdriver/nvdriver/issues/1581)).
  Set `driver_version=<ver>` to pin the fallback. The separate `strict_version_check=1` option restores strict stock version matching.
- `ga10x_gsp=1` *(default)*: Boots Turing through Blackwell (`TU10x`/`TU11x`, `GA100`/`GA10x`, `AD10x`, `GH100`, `GB10x`/`GB20x`) on GSP-RM `580.178.04` through `ga10x_gsp.rs` regardless of `gsp_abi`; with `driver_version=580.196.07`, TU102/TU116 and GA102-class GPUs boot GSP-RM `580.196.07` instead. Set `0` to use `gsp_bringup`.
- `ga10x_events=1` *(default)*: Delivers RM events from GR and copy-engine non-stall interrupts on GA10x and GV100 so blocking-sync waits wake right away instead of hitting `libcuda`'s 100 ms fallback timer.
- `system_memory_pool_retain_mb=0` *(default)*: Trims cached system-memory pages on client close so `MemAvailable` stays accurate.

### Bare-Metal Setup (GV100 / Pre-GSP)
1. **Extract signed GV100 firmware** from your installed stock `580.178.04` package (auto-detects `/usr/src/nvidia-srv-580.178.04/` and `/usr/src/nvidia-580.178.04/`):
   ```sh
   sudo python3 tools/extract_gv100_firmware.py --out /lib/firmware/nvidia-rs/580.178.04/gv100.fw
   ```
   If the host has a different stock version installed (for example `580.196.07`), fetch the `580.178.04` object first. This unpacks one file from NVIDIA's installer without running or installing it, and verifies its digest:
   ```sh
   sh tools/fetch_580_kernel_object.sh
   sudo python3 tools/extract_gv100_firmware.py --rm-object target/stock-580.178.04/nv-kernel.o_binary --out /lib/firmware/nvidia-rs/580.178.04/gv100.fw
   ```
2. **Keep `nvidia-modprobe` from loading stock `nvidia.ko` over `nvidia_rs`** (plain `blacklist` is bypassed by explicit `modprobe nvidia`; boot clean so stock `nvidia.ko` does not touch the GPU first):
   ```text
   # /etc/modprobe.d/nvidia-blacklist.conf
   install nvidia /bin/false
   install nvidia_uvm /bin/false
   ```
3. **Load `nvidia_rs` with live runtime engines** (for example via `./install.sh` with `MODPROBE_ARGS="pci_target=* runtime_engines=1"`), and run unmodified `nvidia-smi` / CUDA workloads through `tools/rmapi_namespace_launcher.py` (which bind-mounts `/sys/module/nvidia_rs` -> `/sys/module/nvidia` so NVML sees `/sys/module/nvidia/initstate` == `live`).

### Live `/sys/class/hwmon` Telemetry & Runtime Clock Tuning
Every GPU exposes a Linux `hwmon` sensor node (`name = nvdriver`) readable by `lm-sensors`, `btop`, `nvtop`, and Prometheus `node_exporter`. GV100 clocks can be adjusted live without reloading `nvidia_rs.ko`:

```sh
# Read live per-GPU sensors directly from sysfs (no libnvidia-ml.so required)
for h in /sys/class/hwmon/hwmon*; do
  [ "$(cat "$h/name" 2>/dev/null)" = "nvdriver" ] && \
    echo "$h: $(( $(cat $h/temp1_input)/1000 ))C $(( $(cat $h/power1_average)/1000000 ))W gpc=$(cat $h/gpc_clock_mhz)MHz mem=$(cat $h/mem_clock_mhz)MHz util=$(cat $h/gpu_util_pct)%"
done

# Tune GV100 GPC NAFLL clock live (takes effect within 1 s, no reload)
echo 160 | sudo tee /sys/module/nvidia_rs/parameters/v100_p0_gpc_ndiv   # 1200 MHz
echo 172 | sudo tee /sys/module/nvidia_rs/parameters/v100_p0_gpc_ndiv   # 1290 MHz
```

### Safe Live Testing in a Disposable VFIO VM
```sh
# Single-GPU CUDA Parity Suite v19 on a VFIO-bound Tesla V100
sudo python3 tools/vm/run_vfio_guest.py --bdf 0000:b3:00.0 --driver rust
```

---

## `580.178.04` Subsystem Parity & Kernel Modules

`nvdriver` ships 4 standalone Linux kernel modules (`nvidia_rs.ko` with integrated UVM, `nvidia_rs_modeset.ko`, `nvidia_rs_drm.ko`, and `nvidia_rs_peermem.ko`), covering 100% of Linux UVM ioctls (`73/73`), `2,107/2,107` RM controls dispatched (plus R620 userspace RM/channel translation `#514`/`#519`), native VRAM `dma-buf` export by RM handle and CUDA address (`#148`), and 1,717+ passing Rust unit/oracle tests:

| Domain | Ported Subsystems (`src/nvidia/src/` & `kernel-open/`) |
| :--- | :--- |
| **Compute, Scheduling & Sync** | `CILP` / `GFXP` preemption (`cilp_preempt.rs`), Persisting L2 `EVICT_LAST` (`l2_cache.rs`), Explicit Sync `dma_fence` timelines `0x00da` (`sync_timeline.rs`), NVIDIA MPS (`UVM_REGISTER_MPS_*`), Async CE VRAM/ECC Scrubber (`mem_scrub.rs`) |
| **Memory, UVM & P2P** | 100% Linux UVM ioctls (`73/73`), Linux HMM / SVA-ATS (`uvm/hmm.rs`), Thrashing/Prefetch heuristics (`uvm/perf_heuristics.rs`), Access Counter Notify Buffer `0xc365`, Native `dma-buf` P2PDMA (`NV_ESC_EXPORT_TO_DMABUF_FD`), `nvidia_rs_peermem.ko` |
| **Telemetry, Debug & Reliability** | HWPM (`0x90cc`/`0xb0cc`/`0xb1cc`/`0xb2cc`) & `cuda-gdb` (`0x83de`/`0x83df`) + 13 `UVM_TOOLS_*` ioctls, SPI/PROM InfoROM (`inforom_spi.rs`), ECC Poison Xid 94/95 containment (`ecc_poison.rs`), RC Watchdog (`rc_watchdog.rs`), FECS Ctxsw Timeout Dump (`ctxsw_dump.rs`), GSP CrashCat decoder (`crashcat.rs`), stock `NVRM: Xid` logs, full `/proc/driver/nvidia/` tree |
| **Power, Thermals & Interconnect** | Full PMU task stack `VFE->THERM->VOLT->CLK->PMGR->PERF` (`pmu_task_stack.rs`), LPWR `GR-PG`/`MSCG`/`ELPG` (`lpwr_pg.rs`), RTD3 & S3 VRAM preservation (`rtd3_pm.rs`), Fan 2.0/3.0 PWM (`fan_cooler.rs`), PCIe Gen1–5 & ASPM (`pcie_bif.rs`), NVLink 2.0 telemetry (`nvlink_telemetry.rs`), NVLink-C2C (`nvlink_c2c.rs`), NVSwitch/NVLS Multicast `0x00fd` (`nvls_multicast.rs`) |
| **Display, Media & Datacenter** | `nvidia_rs_drm.ko` (GEM/PRIME/KMS `/dev/dri/renderD*`), `nvidia_rs_modeset.ko` (`/dev/nvidia-rs-modeset`), EDID/vblank (`display_kms.rs`), DP AUX/DPCD (`dp_aux.rs`), VRR/G-Sync (`vrr_gsync.rs`), HDCP 1.x/2.2 (`hdcp.rs`), ACPI NBCI mux (`acpi_nbci.rs`), Video Falcons `NVDEC`/`NVENC`/`SEC2` (`video_falcon.rs`), `OFA`/`NVJPG` (`ofa_nvjpg.rs`), MIG `0xc637`/`0xc638` & IMEX (`mig_fabric.rs`), SR-IOV/vGPU `0xa080`–`0xa084` (`sriov_vgpu.rs`) |

---

## Field Reports

Independent installs on real hardware: environment, measurements, and the rough edges hit
along the way. Host identifiers redacted.

### V100-SXM2-32GB, Ubuntu 26.04, kernel 7.0.0-44 — [full report](docs/FIELD-REPORT-v100-sxm2.md)

Single card, bare metal, a 251B-class MoE (`IQ3_S`, 84 GiB, ~45 GiB of experts streamed) at
256k context, `--kv k8v4`, 4k-token prompt, warm cache, two to three runs per arm:

| Arm | decode tok/s | prefill tok/s |
|---|---|---|
| stock `580.178.04`, experts resident | 44.42 | 798.5 |
| `nvidia_rs`, resident, HBM 1107 | 43.72 / 41.98 | 815.3 / 818.4 |
| stock, paging | 23.74 / 22.68 | 133.3 / 264.7 |
| `nvidia_rs`, paging | 21.93 / 22.67 / 22.50 | 266.6 / 274.0 / 275.2 |

**The workload's memory strategy dominates the driver.** Paging versus resident is worth
~1.9x decode and ~3x prefill; the driver stays inside the noise band in both strategies, and
the only lever with a consistent sign is the HBM unlock (~5%, resident arm).

**Clock behaviour.** Under load stock holds **1530 MHz at 100% utilisation** and `nvidia_rs`
holds **1290 MHz** — the driver is 19% lower and still lands within noise, so SM clock is not
the binding constraint here. 1290 is a ceiling, not a choice: above `v100_p0_gpc_ndiv=172` the
divider needs `v100_p0_volt_uv`, and every `RM_PMU_UNIT_VOLT` RPC answers
`NV_ERR_NOT_SUPPORTED` because the PMU task stack (`VFE -> THERM -> VOLT -> ...`) is never
executed. `PMGR_LOAD` on the same path returns `0x0`, so the transport is fine and this is a
missing-prerequisite problem, not a payload one.

The report also covers the two installer gaps this install exposed (both since fixed upstream),
the flaky first start after boot, `power.draw` reading `N/A`, and the empty process table
(since wired for Pre-GSP in `#354`; `utilization.gpu` does work — it tracks load correctly;
an earlier note claiming otherwise was sampled during model load).

### RTX A4500 (GA102GL, 20 GB), NixOS 27.05, kernel 7.3.6 — [full report](docs/FIELD-REPORT-rtx-a4500-ga102gl.md)

Single card, bare metal (`#504`), tested on default `ga10x_gsp=1` with `580.178.04` GSP firmware
and `580.178.04` userspace (`runtime_engines=1`), against stock `620.73.04` with the same
`llama.cpp` binary (`ee4671584`) and GGUF weights (`-ngl 99 -r 3 -fa on -b 4096 -ub 2048`):

| Model | KV | Test | Stock `620.73.04` | `nvidia_rs` (`580.178.04`) |
|---|---|---|---:|---:|
| Qwen3.8-27B UD-Q3_K_XL (12.23 GiB) | `q4_0` | pp512 / tg128 | 1038.42 / 32.31 t/s | 1064.87 / 32.73 t/s |
| Qwen3.8-27B UD-Q3_K_XL (12.23 GiB) | `q4_0` | pp4096 / tg128 | 1033.17 / 31.54 t/s | 1061.39 / 32.24 t/s |
| gemma-4-26B-A4B IQ4_NL (12.66 GiB) | `q8_0` | pp512 / tg128 | 3454.47 / 104.28 t/s | 3497.15 / 105.09 t/s |

GSP-RM booted in 1.75 s (`20470 MiB` FB, `nvidia-smi`, `hwmon`, and CUDA Driver API all passed)
and unloaded cleanly (`fwsec-sb` + `booter-unload`, `WPR2 hi=0`). The report also documents two
edge cases: R620 userspace controls returning `0x1f` against 580.178.04 GSP-RM (`cuInit=100`),
and `ga10x_gsp=0` + `gsp_abi=620` timing out on `620.73.04/gsp_ga10x.bin`.

### RTX 4070 Laptop (AD106M, 8 GiB), Ubuntu kernel 7.0.0-48 — [full report](docs/FIELD-REPORT-rtx-4070-mobile-ad106.md)

Hybrid laptop (`amdgpu` desktop, NVIDIA compute + HDMI), VFIO VM and bare metal, against stock `580.178.04`:
CUDA parity, workload matrix, NVDEC and C hardware tests match stock; NVENC 12/12 sessions vs stock 8/12; cold CUDA
process ~0.28 s vs ~2.15 s; offsets `+200/+2000` give +12.8% triad. Not reproduced: `disable_cuda_p2` shows no
steady-state gain, `unlock_ada_tensor` is refused (`plm=0xffffff8f`), `gpu-unlock` has no `0x2860` recipe. Found:
`+400/+4000` offsets accepted unchanged then CUDA 700 (bounds not measured), `desktop_drm_smoke` 17/19, ~184 MiB less
VRAM, occasional D2D dip.

### GeForce RTX 4090 (AD102, 24 GB), Void Linux, kernel 7.3.1 — [full report](docs/FIELD-REPORT-rtx-4090-ad102-615.md)

Single card, bare metal, display GPU, on the GMCAPI path with GSP-RM 615.71.09 and the installed 615.71.09 stack, on
`master` plus open PRs (listed in the report). With the 615 userspace the CUDA parity suite passes with every digest
equal to stock 615; in the trial's `perf` steps FP16 GEMM measured 169.7–172.4 TFLOPS against 170–173 on stock.
Stage 1 (`nvidia_rs` + modeset bridge + stock 615 `nvidia-modeset`/`nvidia-drm`) runs Xorg with the stock DDX on three
1080p monitors at 144 Hz with vsync, sddm and an Openbox session, OpenGL 4.6 as a normal user, Vulkan (`vkcube`, a
game under Proton for ~30 min) and `hwmon` from the RUSD buffer. Still open: `cuInit` 999 in the desktop
configuration, VDPAU and one Vulkan client (`libplacebo`).

### GeForce GTX 750 Ti (GM107), Debian kernel 6.12 — [full report](docs/FIELD-REPORT-gm107-750ti-big-pages.md)

A controlled A/B of two nvdriver builds that differ only in SAFry76's 128 KiB big-page commit (`44b9f43b`), on one
GTX 750 Ti at its boot clock. This is not a comparison with the stock driver. With big pages, sparse reads at 4 KiB
stride are about 96× to 154× faster (medians of 5 samples). At 128 KiB stride the gain is about 148× over 1 GiB.
(The report's "about 1.6×" over 64 MiB is not established as a big-page effect: that measurement was dominated
by per-launch overhead, and why the two values differed is not known. See the
[stride-sweep report](docs/FIELD-REPORT-gm107-750ti-stride-sweep.md), which maps 139 span and stride pairs on the same
card.) Contiguous reads and compute are unchanged. A stock run at stock's own (higher) clocks is included as
an unmatched reference: its sparse-read rates are in the big-page regime. llama.cpp generation is
about 15% faster in single runs, with identical greedy output. There were no faults in either arm.

### GeForce GTX 750 Ti (GM107), 128 KiB big pages: sparse-read sweep — [full report](docs/FIELD-REPORT-gm107-750ti-stride-sweep.md)

**64× to 232× higher sparse-read throughput in 55 of 139 tested span and stride combinations, with matched measured
SM clocks.**

[![Speedup of the build with 128 KiB big pages over the build without, by allocation span and access stride, GTX 750 Ti](docs/assets/gm107-750ti-stride-sweep-speedup.png)](docs/FIELD-REPORT-gm107-750ti-stride-sweep.md)

Two nvdriver builds that differ only in SAFry76's 128 KiB big-page commit (`44b9f43b`), on one GTX 750 Ti, both at
a measured SM clock of 404.5 MHz. The 55 combinations are those with a span of 64 MiB or more and 1,024 or more
distinct addresses per launch. Outside them, from 32 MiB up, the two builds agree within 4.5 %. Every repetition
is checksum-verified. This is sparse-read throughput in that region; it is not a general memory-performance figure
and not a comparison with the stock driver.

### GeForce RTX 4090 (AD102, 24 GB), Linux 7.3.6 (`620.85.02` Parity & Ada `D2b-v5`) — [full report](docs/FIELD-REPORT-rtx-4090-ad102-620-parity.md)

Single card, bare metal (`AMD Ryzen 7 5800X`), on the stacked Wave 13 integration branch (`feat/wave13-full-parity` @ `0f8fbb32`: `master` plus the open Wave 13, Ada Display, and Stage 3/4 PRs listed in the report, not bare `master` alone), paired against True Locked-Stock `620.85.02` (`ss0=0x0`, symmetric
thermal equalization `<= 38.5 °C`). Across 61 benchmarks (PyTorch/cuBLAS/cuDNN, CUDA bandwidth/launch/API/UVM,
Vulkan 1.4, and NVENC/NVDEC), `nvidia_rs` Wave 13 R9 matches or beats Stock on **`49/61` (`80.3%`)** and lands
within `>= 98%` on **`54/61`**, cutting aggregate kernel time across four `ioctl_time.so` profiles by **`-754.904 ms`
(`-23.3%`)** with `0` Xids. Standalone `nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko` (`D2b-v5`) restores a dual-head
Wayland desktop (`2560x1440@144Hz` + `3840x2160@239.99Hz` `2Heads1OR` DP 1.4a DSC, `10bpc` HDR10, dynamic VRR) with
zero flip failures. Still open: pageable H2D/D2H throughput (`11.66`/`7.17` vs `14.05`/`8.69 GB/s`) due to `attr 88`
(Linux HMM/SVM gap).

### GeForce RTX 4090 (AD102, 24 GB), Linux 7.3.6-17 (`620.85.02` Wave 19 R13.2 Zero-Load Paired & Cold-Boot Display) — [full report](docs/FIELD-REPORT-rtx-4090-ad102-620-r13-2.md)

Follow-up bare-metal Run `097` on the stacked Wave 19 R13.2 integration branch (`feat/wave13-r13-perf` @ `bdc95f85`: `master` plus the open prerequisite and Wave 19 follow-up PRs listed in the report, not bare `master` alone): fresh cold boot straight into R13.2 (`NVRS_BOOT_OK`), followed by a zero-load (`1m load <= 0.35`, `0` compile procs, `fbdev=0`, no `drop_caches=3`) same-session `3×`-per-arm paired benchmark against Stock `620.85.02` (`unlock_ada_tensor=0`). Matches or beats Paired Stock on **`45/61` (`73.8%`)** and lands `>= 98%` on **`52/61`** (**`127.69%`** geomean, **`131.32%`** excl. 2 zero-ioctl userspace loops, **`101.53%`** median ratio; **`52/61 >= 100%`** vs. archived `083` Stock where Paired Stock itself is `49/61 >= 100%`), sweeping Vulkan+NVENC+NVDEC (`8/8`), UVM/Managed (`6/6`), Alloc/Reg/Ctx (`11/11`), and small pinned H2D/D2H (`6/6`), while cutting 4-profile `ioctl_time.so` total to **`2,239.393 ms`** vs. **`3,169.448 ms`** (**`-930.055 ms`**, **`1.415×` faster**). DRM refcount-leak fix verified (`nvidia_rs_drm refcnt=0` on iter 1) alongside `6/6` dual-display verification (`4K@240` `10bpc` DSC `2Heads1OR` + `1440p@144`, DPMS `D3 -> D0`, Order-B simultaneous commit) with `0` Xids and `tainted=12288`. Below-100% metrics (`16/61`, all itemized in the report): 2 zero-ioctl userspace loops (tied Stock on S3), `d2h_pageable_gbs` (`86.51%`, `attr 88 = 0`), `cuda_bw` pinned S3 variance (`94.9%–97.3%`), event-sync (`+0.21–0.80 us`), and 7 metrics within `98.98%–99.98%`.

### GeForce RTX 2070 (TU106, 8 GiB, 256 MiB BAR1), Debian 13 Linux 6.12.121 (`580.178.04` GSP-RM & `C57D`/`C57E` Display) — [full report](docs/FIELD-REPORT-rtx-2070-tu106-580-display-compute.md)

Single card, bare metal (PCIe Gen3 x8), on a stacked Turing integration branch (`fc485e85`: `master` plus open PRs
`#1204`, `#1205`, `#1227`, `#1230`, `#1232`, `#1233`, `#1241`, `#1309`, Turing display `#1421`, CE scrubber draft
`#932`/local, and local D3 desktop WSI work — not bare `master` alone), compared against the same physical card on
installed Stock `550.163.01`. Matches or beats Stock on **`20/25` (`80.0%`)** paired compute, CUDA API, VMM, and
production metrics (`8,606.7 GFLOP/s` FP32 FMA `+35.6%`, `61.3–62.8 tok/s` warm `Ollama qwen3:8b`, `301–317 fps` 4K
HDR10 `tonemap_cuda -> h264_nvenc`, active `COPY2` `0xc5b5` CE scrubber with `0` leaked words across 2× `7.65 GiB`
`SIGKILL` tests). Standalone `nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko` (`C57D`/`C57E`) drives `DP-4` across Head 0
and Head 1 (`1080p@120Hz`, `1440p@100Hz`), `64x64`/`256x256` HW cursor, dynamic VRR toggle, `CTM`/`GAMMA`/`DEGAMMA`,
isolated `Xorg :2`, bit-exact Vulkan 1.4.312 3D + `vkcube` X11 WSI, and OpenGL 4.6.0 / EGL 1.5 GBM 3D + PRIME exports
with `0` Xids. Caveats: Stock reference used `550.163.01` vs `580.178.04` on `nvidia_rs`; `cuCtxCreate` reuse
(`77.35` vs `62.89 ms`) and kernel launch enqueue/stream (`2.09`/`1.966` vs `1.95`/`1.89 µs`) trail stock; fresh
1 GiB `COPY2` CE scrub is `24.52 ms` (no separate fresh-allocation stock number recorded; clean reuse-pool 1 GiB
allocation is `89.5 µs` vs `162 µs` stock).

### GeForce RTX 2070 (TU106, 8 GiB, 256 MiB BAR1), Debian 13 Linux 6.12.121 (`580.178.04` Wave 19 R13.2 90-Metric Paired & Display) — [full report](docs/FIELD-REPORT-rtx-2070-tu106-580-r13-2.md)

Follow-up bare-metal Run `098` on the stacked Wave 19 R13.2 integration branch (`feat/wave13-r13-perf` @ `bdc95f85` + minimal 4-file TU106 `C57D`/BAR1/Linux-6.12 overlay, not bare `master` alone; `check_kernel_module.py` PASS `largest_stack=1008 B`), paired `3×`-per-arm against host-installed Stock `550.163.01` on the same card (`580.178.04` GSP-RM + userspace on `nvidia_rs`). Matches or beats Paired Stock on **`60/90` (`66.7%`)** metrics (`71/90 >= 98%`, median **`102.90%`**, all-90 geomean **`105.09%`**; **`60/85`** and **`142.71%`** geomean excluding the 5 observed `256 MiB` managed-memory losses against Stock `550.163.01`), sweeping Vulkan+Media (`10/10`), SM 7.5 raw compute (`3/3`), CUDA PCIe BW (`7/7`), and PyTorch compute/training (`6/6`), with `1.237×` faster 3-profile `ioctl_time.so` (`973.812` vs `1,204.919 ms`; `api_bench` `+844.4 ms` driven by `nvidia-uvm mmap0` `+762.3 ms` and `nvidia-uvm 0x1c` `+129.1 ms`, partially offset by faster RM/UVM ioctls). Over prior `v4` (`fc485e85`): `vmm_e_hostreg_pin` `2.26×`, `vmm_c_scatter` `2.09×`, `ctx_create` `77.35 -> 65.43 ms` (`1.18×`, tying Stock), `+24 MiB` usable VRAM (`7,923 MiB`), warm `Ollama qwen3:8b` `60.97 tok/s` (`+16.2%` vs Stock), warm 4K HDR10 `150f` `0.65 s` (`7.51×` RT) / `600f` `324 fps` (`10.8×` RT), and pre-/post-Stock `C57D`/`C57E` display PASS with **`0` `-EBUSY`**, `nvidia_rs_drm refcnt=0`, `0` Xids, and `tainted=12289`. Caveats: Stock baseline is `550.163.01` (`1410 MHz` GPC) vs `580.178.04` (`1890–1905 MHz`), host background load `~6`, and all `30/90` sub-100% metrics (5 observed `256 MiB` managed losses vs. Stock `550`, `memalloc_64m` `7.44%`, 13 moderate, 11 near-parity) are itemized in the report.

### GeForce GTX 1650 (TU117, 4 GiB, 256 MiB BAR1), VFIO guest, Ubuntu 24.04 kernel 6.8 (`580.178.04` & `580.196.07` GSP-RM) — [full report](docs/FIELD-REPORT-gtx1650-tu117-vfio.md)

Single card in a Proxmox VFIO guest on bare `master` `c27a1d48` (no PRs stacked), compared against the stock open
kernel module on the same VM and card for both GSP-RM releases. Cold and warm bring-up, 10/10 warm reloads, hard-stop
recovery via FLR, and clean `rmmod` every time. **`25/25`** CUDA Parity Suite digests match stock on both releases,
H.264/HEVC NVENC/NVDEC bitstream parity passes, and compute and memory bandwidth are at parity with launch latency
`7–10%` higher. Rough edges: CPU maps above the 256 MiB BAR1 window are refused (`RM_MAP_MEMORY` `0x1f`), which
fails a 3rd `cuCtxCreate` in one process (on master `ac1dd0bb` the 2nd fails for about 3 s after a large `cuMemFree`, #1577),
and a single NVENC session once another process holds 100 MiB; fresh `cuMemAlloc` ran about `14 s/GiB` under the global RM lock until
the CE scrubber (#932, #1579), and on master `ac1dd0bb` 3 GiB takes `26 ms` (stock `26-28 ms`) with clean zero checks and no stall of other clients; injected MMU faults produce no stock-format `NVRM: Xid`
line; `total_mem` is `123.75 MiB` above stock; CUDA MPS clients fail (#1625); and on `2294243b`, setting a display mode with `nvidia_rs_drm modeset=1` corrupts guest kernel memory ([#1612 report](https://github.com/nvdriver/nvdriver/issues/1612#issuecomment-7728936661)).

### RTX 500 Ada Generation Laptop GPU (AD107GLM, 4 GiB), VFIO guest on a laptop host, Ubuntu 24.04 kernel 6.8 (`580.196.07` GSP-RM) — [full report](docs/FIELD-REPORT-rtx-500-ada-laptop-ad107-vfio.md)

Compute/encode-only dGPU (every connector is wired to the Intel iGPU, no MUX) passed through to a QEMU guest on bare
`master` `d801036d`. With the Ada boot ucode extracted by `tools/extract_gsp_boot_ucode.py --chip ad102`, GSP-RM
`580.196.07` comes up about 1 s after booter-load; `nvidia-smi`, the CUDA parity suite (cuBLAS tensor, cuFFT,
cuSPARSE, cuSOLVER, NVRTC, VMM, IPC) and smoke pass, 10/10 reloads run a full booter-unload (#720 not reproduced),
NVENC runs 12/12 concurrent sessions and H.264/HEVC/AV1 through ffmpeg, and GSP-RM `615.71.09` also runs CUDA.
Rough edges: no `/dev/nvidiactl` without the udev rule and `nvdriver-devnodes.service`, the first power sample after
load reads `590.01 W` (stock does the same on AD107GLM, NVIDIA/open-gpu-kernel-modules#1237) and `power.limit` reads N/A. On `2294243b`, the NVIDIA Vulkan ICD needs `libEGL.so.1` (`libegl1`) in the guest, after which Vulkan matches stock ([#1425 report](https://github.com/nvdriver/nvdriver/issues/1425#issuecomment-7729084159)),
CUDA MPS clients fail because `MPS_COMPUTE` (`0x900e`) is not supported (#1625). CUDA fault kernels (`trap`, `brkpt`, misaligned load) hung on `master` before #1542. The parity suite's sm_70 cubin has no Ada code, so it needs a replacement such as PTX.

---

## Documentation

- [docs/INSTALL.md](docs/INSTALL.md): Distro-by-distro install guide (Ubuntu/Debian, Arch/CachyOS, Fedora, NixOS), Secure Boot, troubleshooting, and rollback.
- [docs/PARITY_AND_UNLOCKS.md](docs/PARITY_AND_UNLOCKS.md): Full 43-chip architecture matrix, verified workload digests, and unlocked NVIDIA restrictions.
- [docs/GPU_BRINGUP_GUIDE.md](docs/GPU_BRINGUP_GUIDE.md): Guide for safe GPU bring-up, disposable VFIO VM testing, `BRINGUP=0..9` staging, and `dmesg` diagnostics.
- [docs/KERNEL_COMPAT.md](docs/KERNEL_COMPAT.md): Kernel-version compatibility guards across Linux 5.15–7.3+.
- [docs/REPLAY_TESTING.md](docs/REPLAY_TESTING.md): Offline replay testing workflow.
- [docs/blog-nvidia-artificial-restrictions.md](docs/blog-nvidia-artificial-restrictions.md): Write-up on the software locks found in NVIDIA's closed driver.
- [reports/nvidia-580-artificial-restrictions-rea.md](reports/nvidia-580-artificial-restrictions-rea.md): Reverse-engineering notes, disassembly, `.rodata` tables, and struct offsets.
- [CONTRIBUTING.md](CONTRIBUTING.md) & [SECURITY.md](SECURITY.md): Contribution workflow and private vulnerability reporting.
- [HANDOFF.md](HANDOFF.md): Engineering log and verified artifact digests.

---

## Repository Layout

```text
.
├── src/
│   ├── common/abi/           # Stable C/Rust ABI definitions (nv_rs_abi)
│   └── nvidia/
│       ├── src/              # Core #![no_std] Rust driver (nv_rs_core): gpu, mmu, fifo, rmapi, uvm
│       └── kernel/           # Linux kernel FFI & live GV100/GSP bring-up (nv_rs_kernel)
├── kernel-open/
│   ├── nvidia/               # Minimal Linux PCI/chardev/DMA/hwmon/dmabuf C shim -> nvidia_rs.ko
│   ├── nvidia-modeset/       # Standalone /dev/nvidia-rs-modeset module -> nvidia_rs_modeset.ko
│   ├── nvidia-drm/           # Standalone Linux DRM GEM/PRIME/KMS module -> nvidia_rs_drm.ko
│   ├── nvidia-peermem/       # Standalone GPUDirect RDMA peermem bridge -> nvidia_rs_peermem.ko
│   ├── uvm_bridge/           # 82-symbol version-aware UVM bridge -> nvidia_rs_uvm_bridge.ko
│   └── modeset_bridge/       # nvidia_get_rm_ops bridge -> nvidia_rs_modeset_bridge.ko
├── docs/                     # Install/bring-up guides, parity tables, assets & write-ups
├── tools/                    # Validation gate, Unicorn binary oracles, VFIO VM harness & parity suites
├── dkms.conf                 # DKMS packaging for automatic rebuilds across kernel upgrades
├── install.sh                # Installer with Secure Boot MOK signing support
└── uninstall.sh              # Reverses install.sh
```

---

## Known Limitations & Roadmap

- **Linux desktop video output:** Native display output (`nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko`) runs a dual-4K@60 Hz GNOME Wayland desktop on GA102 ([#383](https://github.com/nvdriver/nvdriver/pull/383)), and KMS scanout is reported on TU106 on a stacked integration branch that bare `master` does not yet reproduce ([#1422](https://github.com/nvdriver/nvdriver/pull/1422), [field report](docs/FIELD-REPORT-rtx-2070-tu106-580-display-compute.md)) and AD107 ([#1425](https://github.com/nvdriver/nvdriver/issues/1425)). It is not a daily driver yet: there is no output on Pascal ([#1253](https://github.com/nvdriver/nvdriver/issues/1253), [#747](https://github.com/nvdriver/nvdriver/issues/747), [#1449](https://github.com/nvdriver/nvdriver/issues/1449); pre-GSP scanout for Maxwell2 is in [#1426](https://github.com/nvdriver/nvdriver/pull/1426)), RTX 4000 Ada ([#1576](https://github.com/nvdriver/nvdriver/issues/1576)) or one RTX 3070 (`GA104`, `10de:2484`) on bare metal with a single GPU or an iGPU display ([#737](https://github.com/nvdriver/nvdriver/issues/737)).
- **Multi-arch silicon validation:** Physical silicon parity is verified on Tesla V100 (`GV100`), and live bring-up/CUDA is verified on 6× Quadro GV100 32GB (`GV100` `0x1dba`, alongside 2× Tesla V100-PCIE-16GB in an 8-GPU host), 2× RTX 5060 Ti (`GB206`), RTX 4090 (`AD102`), RTX 4060 (`AD107`), RTX 3090 / RTX 3080 Ti / RTX A4500 (`GA102`/`GA102GL`), RTX 3080 Ti Laptop (`GA103`), RTX 3050 / 3050 Ti Laptop (`GA107M`), RTX 2060 (`TU106`), and CMP 100-210 (`GV100` `0x1df4`). Other Maxwell through Rubin dies have HALs and GSP-RM paths verified offline (`119/119` `mock_gv100_diff.py` + `19/19` `oracle_gsp_620.py`) and are going through community hardware bring-up.
- **GV100 dynamic V/F above boot-voltage cap:** Raising `NV_THERM_VID0_PWM_1` (`0x20344`, Priv Level 3) above VBIOS boot voltage (`~0.72 V` on Tesla V100 `duty=0x43`, `~0.67–0.69 V` on Quadro GV100 `duty=0x3b..0x3f`) for `1425–1530 MHz` across all bins needs the full PMU `VFE` + `THERM` + `CLK` + `VOLT` bring-up. Until then, `nvidia_rs.ko` caps GPC to `1290 MHz` on Tesla V100 (`duty >= 0x43`) and conservatively derates all four NAFLL domains (`XBAR`/`NVD`/`SYS`/`GPC`) on lower-voltage boot rails (`930–1110 MHz` on Quadro GV100 `0x3b..0x3f`) whenever voltage scaling is inactive.
- **Discrete PCIe GPUs first (`x86_64` and `arm64`):** `Jetson AGX Xavier (T194 / GV11B)` offline SoC bring-up is wired (`#385`, `#468`, `#469`, `#470`); `Jetson Orin` and `Thor` are not supported yet.

---

## Maintainers

- **Eric Hartford (QuixiAI)** — founder
- **Chris Or**
- **Joshua Dorst**
- **Mike Biggerstaff**
- **Alexandre N**
- **LIghtJUNction**
- **Dino Vitale**

---

## Credits & Acknowledgments

- **[arikamidotnet](https://github.com/arikamidotnet)** & **[FBR-ROM/FBR-RAM-Downloader](https://github.com/FBR-ROM/FBR-RAM-Downloader)** (MIT): Live GV100 / Tesla V100 HBM2 memory-clock unlock (`0x98BC98` multicast HBMPLL coefficient programming, `PMC_BOOT_0` canary, PRI-ring write-only safety window, 16-partition lock + readback verification, and 36-bit hardware DRAM cycle-counter metering), along with the upstream research it credits (`cmpunlocker`, `170tune`, `CMP100-210`).
- **[Zagitta/gpu-unlock](https://github.com/Zagitta/gpu-unlock)** & **[JustAResearcher/gpu-unlock-ada](https://github.com/JustAResearcher/gpu-unlock-ada)**: Ada Lovelace (`AD10x`) pre-GSP SM Speed-Select (`SS0`/`SS1`) FP32-accumulate Tensor Core unlock research.
- **[Cinderella-Man/geforce-dynbar1-p2p](https://github.com/Cinderella-Man/geforce-dynbar1-p2p)** & **[tinygrad/open-gpu-kernel-modules](https://github.com/tinygrad/open-gpu-kernel-modules)**: Consumer GeForce Dynamic BAR1 P2P (`RMDynBar1P2PEnable`) & P2P unlock research.
- **[us4us/nvidia-open-gpu-kernel-modules](https://github.com/us4us/nvidia-open-gpu-kernel-modules)** & **[scottjg/nvidia-armsbc](https://github.com/scottjg/nvidia-armsbc)**: Mainline Linux `dma-buf` / P2PDMA export and non-coherent ARM64 SBC PCIe support inspiration.

---

## Star History

<a href="https://www.star-history.com/#nvdriver/nvdriver&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=nvdriver/nvdriver&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=nvdriver/nvdriver&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=nvdriver/nvdriver&type=Date" />
 </picture>
</a>
