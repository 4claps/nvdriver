# Field report: RTX 4050 Laptop (AD107M, 6 GiB), 615 path, bare metal — power, clocks and root CUDA against stock 615.71.09
Status: **with the NVPCF and 615 clock-offset fixes (PRs #1372, #1371), `nvidia_rs` matches stock 615.71.09 within 1 %
on this laptop; root's CUDA needs `uvm_sysfs_compat=1`; memory offsets fail silently before they fail visibly.**
Written 2026-12-12 against `master` `b294b129`. Evidence tags: `[O]` observed on live silicon.

## Environment
- **GPU:** NVIDIA GeForce RTX 4050 Laptop (`AD107M`, `10de:28e1`, subsystem `17aa:3c4b`), 6 GiB GDDR6, 96-bit, VBIOS
  `95.07.18.00.E1`, default TGP 55 W, Dynamic Boost to 140 W through `nvidia-powerd`. Lenovo Legion 5 Pro 82WM002EHV,
  Ryzen 5 7645HX; the iGPU drives the screen, the dGPU is compute only.
- **OS:** Arch Linux, kernel `7.2.11` (linux-tkg).
- **nvdriver:** `master` `b294b129` plus PRs #1372 and #1371, the 615 path: `ga10x_gsp=1 gsp_abi=580
  ga10x_gsp_rm=615.71.09 driver_version=615.71.09 disable_cuda_p2=1 uvm_sysfs_compat=1`, `runtime_engines=1`.
  Zagitta/gpu-unlock loaded first, as in `40-series-notes.md`.
- **Stock baseline:** NVIDIA 615.71.09, kernel and userspace; the same gpu-unlock.
- **Method:** bare metal, one session, no reboot: `nvidia_rs` live, then stock by unbinding, removing the GPU from the
  bus and rescanning, then `nvidia_rs` again the same way. The VFIO-VM path was not used; the host has no QEMU.
- **LLM workload:** llama.cpp's own `llama-bench`, build 11669 (`620d222`), CUDA backend, default settings, run as
  a user: `-ngl 99 -p 512 -n 128 -r 3`, every layer on the GPU, the mean of three runs with its deviation.
  - pp512 reads a 512-token prompt as one batch: matrix math, bound by the core clock and the power limit.
  - tg128 writes 128 tokens one at a time, each reading every weight once: bound by memory bandwidth.
  - Nemotron-3.5-Bolt E4B Q4_K_M: 3.0 GiB of weights on the GPU; its token and per-layer embedding tables, 3.5 GiB,
    stay in system RAM as llama.cpp places them, read a row per token, so the compute is all on the GPU.
  - MiniCPM5 1B F16 (plain Llama architecture, 2.0 GiB, no quantization) in the memory steps: its tg128 reads about
    203 GB/s, near the 96-bit bus's ~223 GB/s at 9311 MHz, so it measures the memory almost alone.
- **Separation workload:** BS-RoFormer (`model_bs_roformer_ep_368_sdr_12.9628`) in PyTorch 2.11.0 (CUDA 12.8) through
  audio-separator, 60 s of audio after a 10 s warm-up, three 16-bit passes and one 32-bit, TF32 off; all on the GPU.
- **Tuned**, the same on both drivers: `nvidia-powerd` running, `nvidia-smi -lgc 2055,3105`, the memory clock locked
  at its top by `-lmc`, NVML offsets +260 core / +1310 memory (NVML units +2620).

## Stock against `nvidia_rs` `[O]`
| | `nvidia_rs`, tuned | stock, tuned |
|---|---|---|
| Bolt pp512 | 3290.50 ± 105.92 | 3300.06 ± 95.75 |
| Bolt tg128 | 57.45 ± 0.05 | 57.51 ± 0.07 |
| separation, 16-bit, s | 26.0 / 26.0 / 26.1 | 25.8 / 25.8 / 25.9 |
| separation, 32-bit, s | 54.6 | 54.3 |
| draw, 32-bit pass | 106 W | 108 W |

Before the two fixes, on `master`: Bolt 2668 / 49.30 and 30.5 s / 71.2 s, 46-49 W at 2580 / 8001 MHz: `nvidia-powerd`
exits at `0x13b` and the 615 path drops the load-time offsets.

## Controls on the 615 path `[O]`
- `nvidia-smi -lgc` / `-lmc` reach GSP-RM through the gmc pass-through and work (`-lgc 1500,1500` reads 1500 MHz).
- NVML's `nvmlDeviceSetGpcClkVfOffset` / `SetMemClkVfOffset` work on `master` as they are: `0x2080_9029` (904 B),
  `0x2080_9030`, `0x2080_d031` (1544 B), status 0. The load-time `gpc_clk_offset_mhz` / `mem_clk_offset_mhz` need
  PR #1371.
- `nvidia-smi -pl` answers "not supported in current scope" and `-gtt` "not supported" before sending anything. Stock
  was not tried with either here.
- Stopping `nvidia-powerd`: stock's limit falls back to 55 W; `nvidia_rs` keeps the last Dynamic Boost limit, 135 W,
  until the module reloads. Not yet traced.

## Root's CUDA `[O]`
Without `uvm_sysfs_compat=1`, every CUDA program run as root fails at `cuInit` with 999 ("unknown error") while the
same program as a user works. As root, libcuda runs `modprobe nvidia-uvm` itself and then checks
`/sys/module/nvidia_uvm/initstate`; as a user it calls `nvidia-modprobe` and opens `/dev/nvidia-uvm` directly. With
`uvm_sysfs_compat=1` (default 0) `nvidia_rs` presents `/sys/module/nvidia_uvm` and root's `cuInit` returns 0. Worth a
line in the install docs for hosts that run CUDA services as root.

## Memory offsets fail silently first `[O]`
Core held at +260, memory stepped from +1310 by 100 MHz, each step Bolt, MiniCPM5 1B F16 and the separation, its WAV
outputs hashed against two runs at +1310.

| Memory offset | Memory clock | Bolt tg128 | MiniCPM5 1B F16 tg128 | Separation output |
|---|---|---|---|---|
| +1310 | 9311 MHz | 58.14 | 115.21 | reference, twice identical |
| +1400 | 9401 | 58.60 | 116.23 | identical |
| +1500 | 9501 | 59.11 | 117.40 | identical, three runs |
| +1600 | 9601 | 59.61 | 118.55 | **differs, three runs of three** |

- At +1600 the 32-bit pass differs from the reference and between runs: 1 to 62 samples per file, each off by one
  16-bit step. No Xid, no kernel line, no crash, and the speed still rose.
- In PyTorch's deterministic mode (`use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) +1310
  reproduces the reference exactly and +1600 still differs, so the order of float additions is not the cause: data
  errors get through.
- So on this card a falling speed is no warning: output checks are the only guard. The load-time offset is applied
  without any check of its own.

## Rough edges
- The 615.71.09 export table lists none of `0x2080_9029`, `0x2080_9030`, `0x2080_d031`, which is why the size check
  dropped the load-time offsets (PR #1371).
- `tools/dev_reload.sh` calls `sudo`; on a `doas` host it runs with a shim that only runs its arguments.
