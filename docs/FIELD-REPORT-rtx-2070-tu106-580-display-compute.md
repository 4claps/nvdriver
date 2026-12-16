# Field report: single GeForce RTX 2070 (TU106, 8 GiB, 256 MiB BAR1), Debian 13 Linux 6.12.121: `580.178.04` GSP-RM, standalone `C57D`/`C57E` display, Vulkan 1.4 / OpenGL 4.6, CUDA & production media/LLM audit

Status: **observed on physical silicon, 2026-12-12.** This is field evidence measured on a stacked Turing integration branch (`fc485e85`), **not** on bare `origin/master` alone (bare `master` does not yet reproduce these results until the upstream PR stack below lands).

- **Core, Compute, VMM & Media (`fc485e85`):** Single-GPU bare-metal Debian 13 host (`Linux 6.12.121+deb13-amd64`) running an NVIDIA GeForce RTX 2070 (`TU106`, `10de:1f02`, 8 GiB GDDR6, 256 MiB BAR1, PCIe Gen3 x8) with `580.178.04` GSP-RM (`gsp_tu10x.bin`, `1,450 ms` boot) and active `COPY2` (`0xc5b5`) async CE VRAM scrubber (`0` leaked/non-zero words across `1 GiB` + 2× `7.65 GiB` `SIGKILL` tests and 3× `8.12 GB` sweeps). Across 25 paired compute/API/VMM/production metrics compared against the same card on installed Stock `550.163.01`, the stacked `nvidia_rs` build matches or beats Stock on **`20 / 25` (`80.0%`)** and lands within `>= 98%` on **`21 / 25` (`84.0%`)**, including `8,606.7 GFLOP/s` FP32 FMA (`+35.6%`), `61.30–62.83 tok/s` warm `Ollama qwen3:8b` (`+13%..+27%`), `422.94 GB/s` VMM STREAM Triad, and `301–317 fps` (`10.0–10.5×` RT) 4K HDR10 `tonemap_cuda -> h264_nvenc` transcoding (`0` Xids, `0` kernel oops/warnings).
- **Standalone Turing Display (`C570`/`C57D`/`C57E`) & 3D Graphics:** Standalone `nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko` (`modeset=1 fbdev=0`) driving a physical DisplayPort monitor (`DP-4`, LG `27GL850`, 256-byte EDID v1.3, 40 modes) across both Head 0 (`1920x1080@120Hz`, `2560x1440@100Hz`) and Head 1 (`1920x1080@120Hz`) with exact vblank cadence, `64x64`/`256x256` HW cursor sweeps, dynamic VRR toggle (`0 -> 1 -> 0`), `CTM`/`GAMMA_LUT`/`DEGAMMA_LUT` color management, isolated `Xorg :2` (`modesetting` DDX), bit-exact Vulkan 1.4.312 3D renderpass + X11 WSI (`vkcube` 60 FIFO + 120 IMMEDIATE frames), and bit-exact OpenGL 4.6.0 / EGL 1.5 GBM 3D renderpass + PRIME `dma-buf` exports.
- **Open / Caveats:**
  - Stock reference numbers on this card were collected against the host's installed Stock **`550.163.01`** driver (whereas `nvidia_rs` ran with **`580.178.04`** GSP-RM and userspace).
  - Four of 25 paired metrics trailed Stock `550.163.01` by `> 2%`: `cuCtxCreate` reuse (`77.35` vs `62.89 ms`, `81.3%`), kernel launch enqueue/stream (`2.09`/`1.966` vs `1.95`/`1.89 µs`, `93.3%`/`96.1%`), and Jellyfin 150-frame 4K HDR10 mean (`0.75 s` [`0.72–0.78 s`] vs `0.73 s`, `97.3%`). Fresh-allocation `1 GiB` `COPY2` CE scrub took `24.52 ms` (104× faster than early-`master` `2,550 ms` BAR0 zeroing; no separate fresh-allocation stock measurement was recorded), while clean reuse-pool `1 GiB` allocation took `89.5 µs` (`1.81×` faster than the `162 µs` stock reuse-pool result).
  - Tight back-to-back `SETCRTC DISABLE` transitions logged 6 transient ratelimited `head 0 disable commit failed (-16)` retries while waiting for a pending flip latch before cleanly disabling with `0` subsequent flip errors.

### Reproducibility & PR Stack Scope

The tested build (`fc485e85`) is a local Turing integration branch combining `origin/master` with the open upstream PR stack listed in [Upstream Pull Requests](#upstream-pull-requests) — specifically `#1204`, `#1205`, `#1227`, `#1230`, `#1232`, `#1233`, `#1241`, `#1309`, Turing NvDisplay v04_00 **`#1421`**, CE Scrubber draft **`#932`** (plus local small-BAR1 scrub wait), and local D3 desktop WSI / explicit-sync integration. Because this PR is a docs-only PR, bare `origin/master` (or this PR's HEAD) will **not** reproduce these results directly; reproducing on `master` requires landing the listed upstream PR stack (and remaining scrubber/WSI follow-ups) and running with `580.178.04` GSP-RM (`gsp_tu10x.bin`) and userspace.

Tags: `[O]` observed on physical hardware, `[R]` verified in source / offline build & module gate.
Host identifiers are redacted (hostnames, user names, LAN IPs, local paths, GPU UUID, monitor serial numbers, private service names).

![RTX 2070 TU106 25-metric performance vs Stock 550.163.01](assets/rtx2070-tu106-580-vs-stock550.svg)

---

## Environment & Methodology `[O]`

| Item | Value |
|---|---|
| GPU | 1× `NVIDIA GeForce RTX 2070 (TU106)`, `10de:1f02`, 36 SMs (`sm_75`), `8 GiB` GDDR6, `256 MiB` BAR1, non-ECC, non-MIG |
| PCIe Link | PCIe Gen3 x8 (Max x16) |
| OS / Kernel | Debian 13, `Linux 6.12.121+deb13-amd64`, `x86_64` |
| Stock reference | Host-installed Stock NVIDIA `550.163.01` (same physical RTX 2070) |
| `nvidia_rs` build | Stacked Turing integration branch (`fc485e85`), `580.178.04` userspace + `gsp_tu10x.bin` |
| Loaded modules | `nvidia_rs.ko` + `nvidia_rs_modeset.ko` (`virtual_display=1`) + `nvidia_rs_drm.ko` (`modeset=1 fbdev=0`) |
| Physical Display | `card0-DP-4`: LG `27GL850` (256-byte EDID v1.3, 40 modes, `2560x1440@100Hz`/`144Hz`, `1920x1080@120Hz`); other 4 ports (`HDMI-A-1`, `DP-1..3`) disconnected |

### Native Debian 13 `6.12.121` Build & Module Gate `[R]`
- `make -j$(nproc) modules`: **PASS** (`0` new C warnings; built `nvidia_rs.ko`, `nvidia_rs_modeset.ko`, `nvidia_rs_drm.ko`, `nvidia_rs_peermem.ko`).
- `python3 tools/check_kernel_module.py`: **`passed: true`** (`largest_stack: 1016 <= 1024 B`, `ibt_gate_enforced: true`, `841` data relocations to code with `0` without `endbr64`, `0` GOT relocations, `0` `memcpy`/`memset`/`memmove`, `0` SIMD/x87, `0` unwind sections, `0` PCI aliases).

### Live-Found TU106 Bugs Caught on First Deploy (`6e13059d`) & Fixed in `fc485e85` `[O]`
1. **CE Scrubber `-EINVAL` (`ga10x_scrub.rs`):** Initial deploy (`6e13059d`) logged `CE scrubber disabled, falling back to CPU zero (errno=-22)` because `vas_kernel_side` passed `object=0` after `#1227`'s signature update. Fixing the argument tuple to `(SCRUB_CLIENT, SCRUB_DEVICE, SCRUB_VAS, 0)` brought `COPY2` (`0xc5b5`, `TURING_DMA_COPY_A`, `chid=1`) live with zero errors.
2. **TU106 `C57D`/`C57E` Head 0 Disable Stall (`nvidia_rs_modeset.c`, upstreamed in [#1421](https://github.com/nvdriver/nvdriver/pull/1421)):** Initial deploy (`6e13059d`) wrote `WIN_SET_CTRL = 0x0f` (`OWNER_NONE`) while Window 0 still had `ISO0 != 0` armed, triggering a `C57D` Core `STATE_ERROR` and stalling all subsequent flips (`head 0 flip commit failed (-16)`). Switching head detach to NVKMS `BlankHeadEvo` (sequential Window NULL flip + Window ARMED BAR0 `ISO0==0` confirmation first, then Core detach without `OWNER_NONE`) resolved the stall across repeated modeset/flip/disable cycles and `Xorg :2`.

---

## Paired Benchmarks vs. Stock `550.163.01` & Prior Compute-Only Build (`v3`) `[O]`

Note: `v3` (`b5f61368`, compute-only with `580.178.04` userspace) is included to show the Wave 13 `#1309` VMM/HostReg speedup and to verify that loading standalone `nvidia_rs_modeset` + `nvidia_rs_drm` incurred no compute/media regression.

### Compute, Bandwidth, API, VMM & Production Comparison (`25` Paired Metrics)

| # | Group | Metric | Stock `550.163.01` | `nvidia_rs` `v3` | `nvidia_rs` `v4` (`fc485e85`) | Unit | Dir | Perf vs. Stock |
|---:|---|---|---:|---:|---:|---|---|---:|
| 1 | Compute | `Peak FP32 FMA (36 SMs)` | `6,345.0` | — | `8,606.7` | `GFLOP/s` | ↑ | **135.65%** |
| 2 | Bandwidth | `VRAM D2D Copy (rd+wr)` | `388.0` | `390.3` | `388.5` | `GB/s` | ↑ | **100.13%** |
| 3 | Bandwidth | `VRAM Stream Triad (VMM Case A)` | `423.0` | `423.53` | `422.94` | `GB/s` | ↑ | 99.99% (near) |
| 4 | Bandwidth | `PCIe H2D Pinned Sync (Gen3 x8)` | `6.70` | `6.70` | `6.70` | `GB/s` | ↑ | **100.00%** |
| 5 | Bandwidth | `PCIe D2H Pinned Sync (Gen3 x8)` | `6.60` | `6.80` | `6.80` | `GB/s` | ↑ | **103.03%** |
| 6 | Bandwidth | `SM Zero-Copy D2H Write` | `6.60` | `6.80` | `6.80` | `GB/s` | ↑ | **103.03%** |
| 7 | CUDA API | `cuInit + First Context (reuse)` | `664.0` | `159.1` | `121.0` | `ms` | ↓ | **548.76%** |
| 8 | CUDA API | `cuInit + First Context (fresh)` | `756.0` | `205.3` | `157.0` | `ms` | ↓ | **481.53%** |
| 9 | CUDA API | `cuCtxCreate (reuse)` | `62.89` | — | `77.35` | `ms` | ↓ | 81.31% (below) |
| 10 | CUDA API | `cuMemAlloc 4 KiB (reuse)` | `76.3` | `17.7` | `20.3` | `µs` | ↓ | **375.86%** |
| 11 | CUDA API | `cuMemAlloc 1 MiB (reuse)` | `75.6` | — | `20.2` | `µs` | ↓ | **374.26%** |
| 12 | CUDA API | `cuMemAlloc 1 GiB (clean reuse pool)` | `162.0` | `76.3` | `89.5` | `µs` | ↓ | **181.01%** |
| 13 | CUDA API | `cuMemFree 1 GiB` | `687.0` | `51.4` | `65.9` | `µs` | ↓ | **1042.5%** |
| 14 | CUDA API | `cuMemHostRegister 64 MiB` | `2,854.0` | `9,621.0` | `2,041.6` | `µs` | ↓ | **139.79%** |
| 15 | CUDA API | `cuMemHostUnregister 64 MiB` | `2,700.0` | `2,046.0` | `631.7` | `µs` | ↓ | **427.42%** |
| 16 | Launch | `Kernel Launch Enqueue` | `1.95` | — | `2.09` | `µs` | ↓ | 93.30% (below) |
| 17 | Launch | `Kernel Launch Stream` | `1.89` | — | `1.966` | `µs` | ↓ | 96.13% (below) |
| 18 | Launch | `Kernel Launch + Sync` | `4.90` | — | `4.428` | `µs` | ↓ | **110.66%** |
| 19 | Launch | `Blocking Ctx Launch+Sync (MSI)` | `20.7` | `17.9` | `18.4` | `µs` | ↓ | **112.50%** |
| 20 | VMM | `VMM Case B1 Map (pt_wc=true)` | `5.2` | `3.5` | `3.7` | `µs` | ↓ | **140.54%** |
| 21 | Managed | `Managed GPU Touch (256 MiB)` | `3.11` | — | `6.77` | `GB/s` | ↑ | **217.68%** |
| 22 | Managed | `Managed GPU Retouch (256 MiB)` | `3.26` | — | `6.77` | `GB/s` | ↑ | **207.67%** |
| 23 | Managed | `Managed CPU Full Write (256 MiB)` | `15.14` | — | `25.00` | `GB/s` | ↑ | **165.13%** |
| 24 | Production | `Ollama qwen3:8b Q4_K_M` (warm, 37/37 GPU) | `52.45` (`49.5–55.4`) | `62.72` | `62.07` (`61.30–62.83`) | `tok/s` | ↑ | **118.34%** |
| 25 | Production | `Jellyfin 4K HDR10 tonemap_cuda -> h264_nvenc` (150f) | `0.73` | `0.715` | `0.75` (`0.72–0.78`) | `s` | ↓ | 97.33% (below) |

### Additional `v4` (`fc485e85`) Compute, VMM, Media & Stress Observations `[O]`

| Workload / Metric | Observed on `fc485e85` | Notes |
|---|---|---|
| `cuMemAlloc 1 GiB` (fresh `COPY2` CE scrub) | `24.52 ms` (vs `28.05 ms` `v3`; no fresh-allocation stock ref) | 104× faster than early-`master` `2,550 ms` BAR0 zeroing |
| `VMM Case B2` 2M-Chunk TLB Walk | `21,138.41 Mpages/s` (`0.047 ns/p`) | `3.4×` faster than `v3` (`6,217 Mpages/s`) via `#1309` |
| `VMM Case C` 128-Island Scatter Create | `26.5 µs` (`414.66 GB/s`) | `190×` faster than `v3` (`5,022.9 µs`) via `#1309` |
| `VMM Case E` HostReg Pin / Unpin (64 MiB) | `5,044.1 µs` / `704.1 µs` | `2.5×` / `4.2×` faster than `v3` (`12,631.2` / `2,991.3 µs`) |
| `FP32` Tiled GEMM (`2048×2048`) | `21.46 ms` (`0.80 TFLOP/s`, `0` errs) | Bit-exact verification |
| `FP16` Tensor Core WMMA GEMM (`sm_75`, `4096×4096`) | `33.74 ms` (`4.07 TFLOP/s`, `0` errs) | `m16n16k16` WMMA, `0` errs |
| CUDA Managed Memory (`16 / 64 / 128 / 256 MiB`) | `11.64 / 11.78 / 11.82 / 11.84 GB/s` GPU R+W | `cuMemAdvise` + `cuMemPrefetchAsync(GPU/CPU/GPU)`, `0` errs |
| Jellyfin 4K HDR10 `tonemap_cuda -> h264_nvenc` (600f) | `301–317 fps` (`1.89–1.99 s`, `10.0–10.5×` RT) | `+7,151` MSI IRQs cleanly rearmed, `rc=0` |
| Jellyfin 4K HDR10 10-bit `p010le` `hevc_nvenc` (150f) | `51 fps` (`1.65×` RT, wall `3.365 s`) | `bt2020/smpte2084`, `rc=0` |
| `cuMemGetInfo` usable VRAM | `7,899.4 MiB` total / `7,803.1 MiB` free | Dynamic 66 MiB GR0 reserve (`+182 MiB` vs early `master`) |
| `cuModuleLoadData` (small cached PTX in `api_bench`) | `38.1 µs` | Excluded from paired chart (cached vs uncached JIT) |

---

## Standalone Turing `C57D`/`C57E` Display & 3D Graphics Verification `[O]`

| Subsystem / Test | Result | Observed Details `[O]` |
|---|---|---|
| DRM Capabilities (`/dev/dri/card0`) | **PASS** | `nvidia-drm 1.0.0`, `crtcs=4 conns=5 encs=5 planes=8`, `max=16384x16384`, `DUMB_BUFFER=1`, `VBLANK_HIGH_CRTC=1`, `PRIME=3`, `ASYNC_PAGE_FLIP=1`, `SYNCOBJ=1`, `ATOMIC_ASYNC_PAGE_FLIP=1`, `UNIVERSAL_PLANES=OK`, `ATOMIC=OK` |
| KMS Head 0 (`1920x1080@120Hz` on `DP-4`) | **PASS** | `SETCRTC` `42.49 ms`; 4× `PAGE_FLIP` with `DRM_MODE_PAGE_FLIP_EVENT` (`15.89 / 8.31 / 8.28 / 8.30 ms` — exact 120 Hz); `SETCRTC DISABLE` `47.29 ms`; `PRIME` roundtrip PASS |
| KMS Head 0 (`2560x1440@100Hz` on `DP-4`) | **PASS** | Re-enable `SETCRTC` `31.80 ms` (warm `10.93 ms`); 4× `PAGE_FLIP` with vblank events (`19.30 / 8.41 / 10.00 / 9.97 ms` — exact 100 Hz); `SETCRTC DISABLE` `40.58 ms`; `SYNCOBJ` create/destroy PASS |
| KMS Head 1 (`CRTC 45`, `1920x1080@120Hz`) | **PASS** | Multi-head modeset `44.79 ms` + 3× vblank flips (`8.24 / 8.25 ms`) + clean disable (`DP-4 enabled=disabled`); all 5 connectors reprobed cleanly |
| HW Cursor Sweep | **PASS** | `64x64` & `256x256` `ARGB8888` atomic sweeps across 9 positions (`x=100..2400` + screen edges, `90.0 ms` each at exact 100 Hz) + legacy `DRM_IOCTL_MODE_CURSOR2` set/move + clean atomic disable (`FB_ID=0`, `CRTC_ID=0`) |
| Dynamic VRR Toggle | **PASS** | CRTC 0 `VRR_ENABLED` toggled `0 -> 1 -> 0` with atomic readback and `9.71–10.14 ms` flips (`0` Xid; monitor EDID `48–144 Hz` `flags=0x00` accurately parsed as `vrr_capable=0`) |
| Color Management (`C57D`/`C57E`) | **PASS** | Non-identity 3×3 `S31.32` `CTM` + 1024-entry `GAMMA_LUT` + 1024-entry `DEGAMMA_LUT` atomic commit, active flips, and clean `0/0/0` restore (`0` Xid) |
| Isolated `Xorg :2` (`modesetting` DDX) | **PASS** | Started cleanly on `/dev/dri/card0` (`DP-4 connected 2560x1440+0+0`, full EDID + modes in `xrandr`), `vulkaninfo` under `DISPLAY=:2` enumerated `RTX 2070` (`1.4.312`), clean shutdown, `0` flip commit errors |
| Vulkan 1.4.312 3D RenderPass & Compute | **PASS** | `vk_3d_render` (SPIR-V vertex+fragment triangle + `vkCmdCopyImageToBuffer` + `VkFence`): bit-exact `8,192` tri + `57,344` bg pixels (`rc=0`); `vulkan_smoke.c` Fill/Copy/SPIR-V compute `VK_SMOKE_PASS` (`rc=0`) |
| Vulkan 1.4.312 X11 WSI Swapchain | **PASS** | `vkcube` on isolated `Xorg :2` (`xcb` WSI, `NVIDIA GeForce RTX 2070`): 60 `FIFO` + 120 `IMMEDIATE` frames presented cleanly (`rc=0`) |
| OpenGL 4.6.0 + EGL 1.5 GBM 3D + PRIME | **PASS** | `EGL 1.5 NVIDIA`, `OpenGL 4.6.0` / `GLES 3.2 NVIDIA 580.178.04` on both GBM and Surfaceless platforms; GLSL 460 FBO triangle bit-exact (`8,192` tri + `57,344` bg pixels); both `GBM_BO_NO_SCANOUT` (`mod=0x300000000e08014`) and `GBM_BO_SCANOUT` (`mod=0x300000000606014`) PRIME `dma-buf` exports PASS |

---

## Stability, Multi-Process Concurrency & Security Hygiene `[O]`

- **VRAM Zeroing / Scrub-on-Free (`vram_leak`):** `0` non-zero / `0` leaked words across `1 GiB` default test, 2× `7.65 GiB` `SIGKILL` (`fill kill -> read`), and 3× `8.12 GB` full-VRAM sweeps (`COPY2` `0xc5b5` active).
- **Context Churn (`ctx_churn`):** `100 / 100` rounds (`150.5 ms/round`, free VRAM `7,803 -> 7,801 MiB`, `0` failures).
- **Multi-Process Concurrency Stress:** Simultaneous CUDA GEMM (3×) + Vulkan 3D & OpenGL 4.6 (5×) + 1080p60 `h264_nvenc` transcode + `nvidia-smi` polling (12×) all exited `rc=0`, followed by a clean `8.12 GB` `vram_leak` sweep.
- **Production Services & Telemetry:** `nvidia-smi -q -x` returned `827` lines with `0` stderr (`<display_attached>Yes</display_attached>`, Gen3 x8/x16); all `6/6` containerized GPU services remained `running (healthy)` with `restarts=0`, and monitoring checks reported `5/5 OK` (Util/Temp/Power/Mem/EncDec).
- **Kernel Journal:** `tainted=12289` (`1 + 4096 + 8192`; oops bit `128` = `0`), `0` `D`-state tasks, `0` Oops, `0` BUG, `0` kernel WARNING, `0` Xid, `0` MMU fault, `0` CE scrubber errors.

---

## Upstream Pull Requests

Reproducing these measurements on `master` depends on the following upstream PR stack (plus local CE-scrubber small-BAR1 wait and D3 desktop WSI follow-ups):

| Scope | PR |
|---|---|
| Turing TU106 NvDisplay v04_00 (`C57D`/`C57E`) usage bounds & sequential `BlankHeadEvo` detach | [#1421](https://github.com/nvdriver/nvdriver/pull/1421) |
| Ada/Turing display `readonly_probe`, NVKMS/`ALLOC_MEMORY` ABI, LUT, flip & PRIME scanout | [#1241](https://github.com/nvdriver/nvdriver/pull/1241) |
| Explicit-sync ioctls (`0x1d`/`0x1e`), color management & VRR properties | [#1233](https://github.com/nvdriver/nvdriver/pull/1233) |
| UVM batched 64 KiB dual-PDE sysmem PTEs, 2M/4K external maps & `O(1)` policy | [#1309](https://github.com/nvdriver/nvdriver/pull/1309) |
| Pure UVM pushbuffer encoders & managed memory state machine (`S1`–`S6`) | [#1230](https://github.com/nvdriver/nvdriver/pull/1230), [#1232](https://github.com/nvdriver/nvdriver/pull/1232) |
| GSP-RM channel/device/retained-root teardown hardening | [#1227](https://github.com/nvdriver/nvdriver/pull/1227) |
| Stage 3 `CONVERT_TO_V2` bounds & `NVA06F` host channel controls | [#1204](https://github.com/nvdriver/nvdriver/pull/1204), [#1205](https://github.com/nvdriver/nvdriver/pull/1205) |
| Async Copy Engine VRAM scrub-on-free (draft) | [#932](https://github.com/nvdriver/nvdriver/pull/932) |
