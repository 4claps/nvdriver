# GeForce RTX 40 Series (Ada Lovelace) — Plain-English Notes & Performance

This page explains, in plain English, what works today on **GeForce RTX 40 Series** (`AD102`–`AD107`) cards, how `nvidia_rs.ko` compares in speed to NVIDIA's proprietary **580.196.07** driver on a real **RTX 4060 (`AD107`, `10de:2882`, `8 GiB` GDDR6)**, what built-in unlocks and clock tuning `nvidia_rs.ko` includes ([#1059](https://github.com/nvdriver/nvdriver/pull/1059)), and how pairing it with the optional pre-boot **[`Zagitta/gpu-unlock`](https://github.com/zagitta/gpu-unlock)** tool unlocks full 2× FP32-accumulate Tensor Core throughput.

For the full raw benchmark tables and architecture matrix, see [docs/PARITY_AND_UNLOCKS.md](PARITY_AND_UNLOCKS.md#head-to-head-performance-benchmark-ad107-geforce-rtx-4060). For verbatim hardware run logs, see [#1042](https://github.com/nvdriver/nvdriver/pull/1042#issuecomment-7533208463) (driver fixes in [#1026](https://github.com/nvdriver/nvdriver/pull/1026), [#1027](https://github.com/nvdriver/nvdriver/pull/1027), and [#1059](https://github.com/nvdriver/nvdriver/pull/1059)).

---

## Performance vs. NVIDIA's Official Driver (RTX 4060)

All comparisons were run on the **exact same physical RTX 4060** inside identical disposable Linux VFIO VMs, comparing `nvidia_rs.ko` against NVIDIA's stock `580.196.07` driver.

### 1. Cold-Start Latency (Stock Without a Persistence Holder): **9.8× Faster Program Start-Up**

> **What the "2×–10× faster" figures mean:** these gains are driven by cold start and apply to stock `580.196.07` **without** a persistence holder (no `nvidia-persistenced`, nothing holding `/dev/nvidia0` open; with one, stock stays warm, see section 2). In that setup stock puts the GSP firmware back to sleep when a program exits and needs about **1.63 s** to wake it for the next one, while `nvidia_rs.ko` keeps it awake after the first open. Only the **9.8×** figure is a direct start-up latency measurement (`165.1 / 167.0 ms` for subsequent runs, `1,711.6 ms` on the initial boot). The **1.90×–2.87×** figures below are whole-run wall-time or throughput results; the page does not break down how much of each comes from the wake-up, and they are not first-call latency. They are not a steady-state throughput gain: once stock is warm, memory bandwidth, PCIe transfers and Tensor math are at **99.9%–100.0%** parity (section 2). At default clocks, warm 50-op CUDA Graph replay is not faster than warm stock (`43.20 µs` vs. `41.49 µs`, 96.0%; see [PARITY_AND_UNLOCKS.md](PARITY_AND_UNLOCKS.md)); the lower kernel submit (**-14.0%**) and Graph replay (**-9.8%**) latencies in section 2 were measured with identical locked clocks. The NVENC session cap is removed by default (`unlock_nvenc_sessions=1`, 12/12 concurrent streams vs. 8/12 on stock). Bandwidth gains beyond stock come from the opt-in memory and core clock settings (`disable_cuda_p2=1`, `gpc_clk_offset_mhz`/`mem_clk_offset_mhz`) under [Built-in Unlocks & Clock Tuning](#built-in-unlocks--clock-tuning-in-nvidia_rsko-1059), and the optional `Zagitta/gpu-unlock` tensor unlock has its combined results table under [Optional Pre-Boot Tensor Unlock](#optional-pre-boot-tensor-unlock-pairing-nvidia_rsko-with-zagittagpu-unlock). PCIe P2P is unlocked by default and is not one of these opt-in switches.

- On Linux by default (without `nvidia-persistenced` running in the background), NVIDIA's official driver puts the GPU's internal GSP firmware back to sleep every time a program exits, then takes about **1.63 seconds** to wake it back up for the next command.
- Our Rust driver (`nvidia_rs.ko`) keeps the GPU awake after the first open, so subsequent programs start in about **0.17 seconds instead of 1.63 seconds** — a **9.8× median speedup** (3-run samples: `165.1 / 167.0 / 1,711.6 ms` with `1,711.6 ms` on the initial boot vs. `1,631.1 / 1,632.8 / 1,710.5 ms` on every run with stock).
- Because of that, real CLI and batch workloads finish dramatically faster out of the box, with **bit-identical** outputs:
  - **77-check CUDA Parity Suite:** `2.25 s` vs. `5.53 s` (**2.45× faster**)
  - **1080p NVENC video encoding** (300 frames, H.264 / HEVC / AV1, preset `p4`): `218.6–220.5 fps` vs. `98.2–99.6 fps` (**2.21×–2.23× faster**)
  - **1080p NVDEC video decoding** (300 frames, H.264 / HEVC / AV1): `266.7–339.0 fps` vs. `107.2–118.3 fps` (**2.49×–2.87× faster**)
  - **Full mixed workflow wall time** (compute + parity + 3-codec video): `16.52 s` vs. `31.35 s` (**1.90× faster**)

### 2. Long-Running / Steady-State Speed (Default Clocks): **Tied on Bandwidth, Faster on Launch Latency**

When NVIDIA's official driver is kept warm (by holding `/dev/nvidia0` open in the background), both drivers run at essentially the same hardware speed at default clocks:

- **VRAM memory bandwidth, VRAM copy, PCIe transfers, and raw AI/Tensor math:** **99.9%–100.0%** identical (`253.61` vs. `253.76 GB/s` STREAM Triad, `251.25` vs. `251.20 GB/s` D2D copy, `13.15 / 13.20` vs. `13.17 / 13.21 GB/s` PCIe H2D/D2H, `34.38 / 68.67` vs. `34.37 / 68.67 TFLOPS` raw PTX Tensor MMA).
- **Kernel submission & Graph latency (identical locked clocks):** `nvidia_rs.ko` beats warm stock `580.196.07` on CPU launch submit (`1.66 µs` vs. `1.93 µs`, **-14.0%**), single launch+sync round-trip (`4.35 µs` vs. `4.58 µs`, **-5.0%**), 50-op CUDA Graph replay (`34.61 µs` vs. `38.37 µs`, **-9.8%**), and warm context creation (`152.0 ms` vs. `193.7 ms`, **-21.5%**).
- **Short warm video runs (300 frames):** `219–339 fps` vs. `231–368 fps` (90%–96%), with the small difference coming from one-time per-process startup (~52 ms) rather than steady-state encode/decode speed, and bit-identical frame hashes.

---

## Built-in Unlocks & Clock Tuning in `nvidia_rs.ko` ([#1059](https://github.com/nvdriver/nvdriver/pull/1059))

Even without touching any hardware fuses, `nvidia_rs.ko` removes NVIDIA's software-only GeForce caps and exposes clean module parameters for memory and core tuning:

1. **Unlimited Concurrent NVENC Video Streams (On by Default: `unlock_nvenc_sessions=1`)**
   - NVIDIA's consumer driver artificially stops you at **8 simultaneous hardware video encodes** on GeForce cards (`incompatible client key (21)` on stream 9+).
   - `nvidia_rs.ko` removes that cap cleanly in the kernel driver. Verified live on RTX 4060 running **12 simultaneous 720p `h264_nvenc` streams** back-to-back (**12/12 × 2 batches, 0 errors**, vs. **8/12** on stock `580.196.07`).
   - Also unlocked by default: full **PCIe / BAR1 peer-to-peer (P2P)** across multiple GeForce cards/VFIO VMs and **Resizable BAR1** (`enable_resizable_bar=1`).

2. **Disable CUDA "Force-P2" Memory Downclocking (Opt-In: `disable_cuda_p2=1`)**
   - By default, NVIDIA's driver drops GDDR6/GDDR6X memory clocks from factory **P0 (`8500 MHz`)** down to **P2 (`8250 MHz`)** whenever a CUDA program starts.
   - Loading `nvidia_rs.ko` with `disable_cuda_p2=1` keeps your card at its full factory **P0** memory speed during CUDA compute — a free **+3.0% memory bandwidth boost** (`261.43 GB/s` STREAM Triad and `258.98 GB/s` D2D copy vs. `253.76 / 251.20 GB/s` stock) with zero overclocking.

3. **Core & GDDR6 Clock Offsets (Opt-In: `gpc_clk_offset_mhz=<MHz> mem_clk_offset_mhz=<MHz>`)**
   - Applies standard overclocking offsets once at GPU boot directly through GSP-RM's official clock-offset interface, automatically clamped to your card's VBIOS safety bounds (no separate GUI daemon required).
   - Verified live on RTX 4060 with `77/77` bit-identical CUDA parity:
     - **Moderate (`disable_cuda_p2=1 gpc_clk_offset_mhz=180 mem_clk_offset_mhz=1500`):** peaks `3000 MHz` core / `9250 MHz` GDDR6 (`18.5 Gbps`), delivering **`284.98 GB/s`** STREAM Triad (**+12.3%**) and **`282.27 GB/s`** D2D (**+12.4%**).
     - **High (`disable_cuda_p2=1 gpc_clk_offset_mhz=200 mem_clk_offset_mhz=2000`):** peaks `3000 MHz` core / `9500 MHz` GDDR6 (`19.0 Gbps`), delivering **`292.75 GB/s`** STREAM Triad (**+15.4%**) and **`289.94 GB/s`** D2D (**+15.4%**).

Example module load (all active values are shown in `/proc/driver/nvidia-rs/params`):

```sh
sudo modprobe nvidia_rs disable_cuda_p2=1 gpc_clk_offset_mhz=180 mem_clk_offset_mhz=1500
```

---

## Optional Pre-Boot Tensor Unlock: Pairing `nvidia_rs.ko` with `Zagitta/gpu-unlock`

### Why Hardware Fuses Can't Be Unlocked Inside `nvidia_rs.ko` Alone

On older datacenter cards like the **Tesla V100** (`GV100`), NVIDIA capped memory clocks in software, so `nvidia_rs.ko` raises them directly for **+26.8% more memory bandwidth**.

On the **RTX 4060 (`AD107`)**, NVIDIA burned a consumer-SKU fuse that cuts **FP16/BF16/TF32 → FP32-accumulate Tensor Core throughput in half**, and locked the control registers behind hardware privilege protection (PLM `0xffffff8f`). Only microcode cryptographically signed by NVIDIA's private key can write those registers, so a clean-room Linux driver by itself cannot flip them.

### What Happens When You Combine [`Zagitta/gpu-unlock`](https://github.com/zagitta/gpu-unlock) + `nvidia_rs.ko`

`nvidia_rs.ko` stays strictly clean-room and never ships or runs third-party unlock payloads. However, if you optionally run **[`Zagitta/gpu-unlock`](https://github.com/zagitta/gpu-unlock)** (v2.0.0) on your host **before** loading `nvidia_rs.ko`, it uses NVIDIA's own signed `610.43.03` SEC2/FWSEC firmware to unlock full-rate Tensor Cores (`feat_ss0`/`feat_ss1`). The unlock persists across PCIe/VFIO resets until the next full GPU power cycle and works seamlessly with `nvidia_rs.ko`.

Tested live on the exact same physical **RTX 4060 (`AD107`, 115 W board limit)** comparing stock `580.196.07` vs. **`Zagitta/gpu-unlock` + `nvidia_rs.ko` (`disable_cuda_p2=1 gpc_clk_offset_mhz=200 mem_clk_offset_mhz=2000`)**:

| Workload (RTX 4060 `AD107`) | Stock `580.196.07` (Warm, Default) | `nvidia_rs.ko` + `Zagitta/gpu-unlock` + Tuning | Gain vs. Stock |
|---|---:|---:|---:|
| **Raw FP16→FP32 Tensor Math** (`mma.sync`, PTX) | `34.37 TFLOPS` *(half-rate)* | **`60.73 TFLOPS`** *(full 2× rate, 115 W limit)* | **+76.7%** |
| **cuBLAS 4096³ FP16→FP32 GEMM** (AI/ML matmul) | `32.82 TFLOPS` | **`54.55 TFLOPS`** *(up to **`59.43 TFLOPS`** at `+180/+1000`)* | **+66.2% to +81.1%** |
| **cuBLAS 4096³ FP32 SGEMM** | `8.10 TFLOPS` | **`8.45 TFLOPS`** *(vs. `7.34` on stock + `gpu-unlock`)* | **+4.3%** |
| **VRAM Bandwidth (STREAM Triad / D2D Copy)** | `253.75 / 251.20 GB/s` | **`292.75 / 289.94 GB/s`** *(9500 MHz GDDR6)* | **+15.4%** |
| **50-op CUDA Graph Replay** | `38.37 µs` *(locked clocks)* | **`34.61 µs`** | **-9.8% latency** |
| **CPU Kernel Submit / Sync RTT** | `1.93 µs / 4.58 µs` | **`1.66 µs / 4.35 µs`** | **-14.0% / -5.0%** |
| **Warm `cuInit` + Context Create** | `193.7 ms` | **`152.0 ms`** | **-21.5% faster** |
| **Concurrent 720p `h264_nvenc` Streams** | `8 / 12` *(capped)* | **`12 / 12`** *(0 errors, 2× batches)* | **Cap removed** |
| **77-Check CUDA Parity Suite** | `77/77` | **`77/77`** *(bit-identical digests `0xea699dc5` / `0x9ae69dc5`)* | **100% exact** |

> **Tip on power budget (115 W RTX 4060):** Because the RTX 4060 has a strict 115 W board limit, pushing GDDR6 all the way to `+2000 MHz` (`9500 MHz`) maximizes memory-bandwidth workloads (`292.75 GB/s`, +15.4%), while a lighter memory offset like `+1000 MHz` (`+180` core) leaves more power headroom for the Tensor Cores, pushing cuBLAS FP16→FP32 GEMM up to **`59.43 TFLOPS`** (**+81.1%** over stock).

---

## Verified Silicon Coverage on RTX 4060 (`AD107`)

Verified live on physical RTX 4060 (`10de:2882`) across all four standalone kernel modules (`nvidia_rs`, `nvidia_rs_modeset`, `nvidia_rs_drm`, `nvidia_rs_peermem`) with clean unload and zero kernel warnings:

- **Core & Tuning:** Automatic `580.196.07` GSP-RM selection ([#1026](https://github.com/nvdriver/nvdriver/pull/1026)), `nvidia-smi`/NVML, `hwmon` sensors (`temp1_input`, `power1_cap`, clocks), unlimited NVENC sessions, `disable_cuda_p2`, and VBIOS-clamped GSP clock offsets ([#1059](https://github.com/nvdriver/nvdriver/pull/1059)).
- **CUDA & Video:** `77/77` CUDA Parity Suite, UVM prefetch/replayable faults/DMA-BUF export, 12-way concurrent NVENC, and bit-identical H.264 / HEVC / AV1 NVENC + NVDEC.
- **3D Graphics:** Offscreen Vulkan 1.4 3D (`VkGraphicsPipeline` / SPIR-V draw, hash `0x30de46beb4c76a0d`) and EGL/GBM OpenGL ES 3.2 (`0xc17554c0c8fdbc65`), both bit-identical to stock `580.196.07`.
- **Desktop Display:** Standalone `nvidia_rs_modeset` + `nvidia_rs_drm` driving physical `HDMI-A-2` at `3440×1440@50Hz` (`fb0`/KMS, zero `Xid 56`, hardware DISP vblanks) and **Weston 16** DRM Wayland compositor (`GL renderer: NVIDIA GeForce RTX 4060/PCIe/SSE2`, hardware cursor planes, explicit sync) ([#1027](https://github.com/nvdriver/nvdriver/pull/1027), [#1042](https://github.com/nvdriver/nvdriver/pull/1042#issuecomment-7533208463)).
- **Other Ada dies:** RTX 4090 (`AD102`, [#236](https://github.com/nvdriver/nvdriver/issues/236)) and RTX 4060 Laptop ([#540](https://github.com/nvdriver/nvdriver/issues/540)) are verified for Core/CUDA; Graphics and Display silicon validation on `AD102`–`AD106` cards remains pending, so the RTX 40 Series matrix row is marked **75%** across all four columns.
