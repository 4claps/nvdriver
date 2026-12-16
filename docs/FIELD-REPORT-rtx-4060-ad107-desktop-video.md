# Field Report: GeForce RTX 4060 (`AD107`) Standalone Stage 2 Desktop, Video & Audio (`580.196.07` / Linux `7.3.0-15-generic`)

- **Date:** 2026-12-15
- **Hardware:** NVIDIA GeForce RTX 4060 (`AD107`, `10de:2882`, rev `a1`, `PMC_BOOT_0=0x197000a1`, 8 GiB VRAM, 8 GiB BAR1 / ReBAR enabled) + AD107 HDA Audio (`10de:22be`) in IOMMU group 16 (`0000:2b:00.0` + `0000:2b:00.1`), connected via `HDMI-A-2` to `LG ULTRAWIDE` (`3440x1440`, 256-byte EDID, 23 modes).
- **Host / Guest OS:** Ubuntu 26.10, Linux `7.3.0-15-generic`, userspace `libnvidia-*-580-server` `580.196.07`, GSP-RM `580.196.07`.
- **Execution environment (`[O]`):** Disposable QEMU/KVM VFIO guest (`tools/vm/run_vfio_guest.py --bdf 0000:2b:00.0 --driver rust --rombar-off --pass-audio`, with `--pass-audio` merged in PR #1665 / `865ae8f8`) driving the real physical RTX 4060, HDA audio function, and physical HDMI monitor. (Bare-metal host has UEFI Secure Boot enabled; bare-metal boot requires signing the built modules with the enrolled MOK key and was not run here.)
- **Driver stack tested:** Standalone Stage 2 (`nvidia_rs.ko` + `nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko modeset=1 fbdev=1`) with the 7 desktop-video branches stacked on `ac1dd0bb`.

## `[O]` Verbatim Physical-Silicon Results (VFIO Guest)

### 1. Boot, Display Session, Clocks & Clean Unload
- GSP-RM `580.196.07` booted in `0x39e` ms (`ga10x: GSP-RM up`, `CE scrubber active (0xc7b5)`).
- Core/Window/Cursor display session initialized in `18 ms` with **0 Xid 56 `0x0208` errors** (`core-channel-alloc` bound `NV_KMS_H_SYNC_PB_CTX` `0x0041` before `NVDISP_CORE_SET_CONTEXT_DMA_NOTIFIER`) and **0 Linux 7.3 `deprecated workqueue` warnings**.
- Tuned module parameters (`disable_cuda_p2=1 unlock_nvenc_sessions=1 gpc_clk_offset_mhz=100 mem_clk_offset_mhz=300`):
  ```text
  NVIDIA GeForce RTX 4060, 580.196.07, P0, 2475 MHz, 3195 MHz, 8650 MHz, 8651 MHz, 34
  ```
- Unload audit (`busybox rmmod nvidia_rs_drm nvidia_rs_modeset` followed by harness `rmmod nvidia_rs`):
  - `KERNEL_WARN_COUNT=0`, `FLIP_TIMEOUT_COUNT=0`, `WQ_WARN_COUNT=0`
  - `teardown client free rc=0x0 tries=0`, `fwsec-sb: result, status 0`, `booter-unload: result, WPR2 lo, hi 0`
  - `rmmod_ok=true`, `clean_unload=true`

### 2. HDMI Audio ELD & ALSA PCM Playback
- `nvidia_rs_modeset: head 0 HDMI audio ELD programmed (dpy=0x800 max_freq=3)`
- `/proc/asound/card0/eld#0.0`:
  ```text
  monitor_present		1
  eld_valid		1
  monitor_name		LG ULTRAWIDE
  connection_type		HDMI
  port_id			0x800
  speakers		[0x1] FL/FR
  sad_count		1
  sad0_coding_type	[0x1] LPCM
  sad0_channels		2
  sad0_rates		[0xe0] 32000 44100 48000
  sad0_bits		[0xe] 16 20 24
  ```
- `aplay -D plughw:0,3 /root/test-media/test_48k_stereo.wav`: **`APLAY_HDMI=PASS`** (48 kHz 16-bit stereo PCM).

### 3. Wayland Compositor, 3D Graphics & Hardware Video Playback (Before vs. After `0x00da` SemSurf RM Waiters)

Before wiring standalone `nvidia_rs_modeset.c` semaphore surface waiters (`0x00da_0003` / `0x00da_0004` / `0x00da_0005`) to `nvidia_rs.ko`'s GPU-IRQ kernel callbacks, explicit-sync `dma_fence` objects waited until the 3–5 s software timeout. Wiring `0x00da` waiters unlocked full GPU speed on standalone Stage 2:

| Workload | Before (`ac1dd0bb` + local stub) | After (`0x00da` RM waiters + tuning) |
|---|---:|---:|
| `kmscube -D /dev/dri/card0 -c 60` (`3440x1440`) | 0 FPS (timeout) | `49.98 fps` (`59 frames in 1.18s`, full 50 Hz panel rate) |
| `glmark2-wayland` (OpenGL `4.6.0`, `build` / `texture`) | — | `5,326` / `7,040 FPS` (Score `6,182`) |
| `glmark2-es2-wayland` (GLES `3.2`, `build` / `texture` / `shading`) | `1 FPS` (`3609 ms`) / hung | `6,877` / `6,854` / `6,088 FPS` (Score `6,605`) |
| `vkmark` (Vulkan `1.4.312`, `vertex` / `texture`) | `0 FPS` | `11,225` / `11,560 FPS` (Score `11,392`) |
| `mpv --vo=gpu --gpu-context=wayland --hwdec=nvdec` (4K60) | ~0.1 FPS (timeout) | 60/60 frames clean EOF (`cuda[nv12]`) |
| `mpv --vo=gpu --gpu-context=wayland --hwdec=vaapi` (1080p60) | failed | 60/60 frames clean EOF (`nvidia-vaapi-driver` direct) |
| `ffmpeg` 1080p60 H.264 NVDEC | — | `226 fps` (`3.75x` realtime, `0.53s` / 120 frames) |
| `ffmpeg` 4K60 H.264 NVDEC | — | `154 fps` (`2.53x` realtime, `0.78s` / 120 frames) |
| `ffmpeg` 4K60 H.264 NVDEC → 4K60 AV1 NVENC | — | `87 fps` (`1.44x` realtime, `1.38s` / 120 frames) |
| `vainfo` (`LIBVA_DRIVER_NAME=nvidia NVD_BACKEND=direct`) | — | PASS (MPEG2, VC1, H.264, HEVC Main/10/12/444, VP8, VP9 P0/2, AV1 P0) |

### 4. CursorImm PIO Fastpath & Async Tearing Page Flip
- `DRM_CAP_ASYNC_PAGE_FLIP=1`, `DRM_CAP_ATOMIC_ASYNC_PAGE_FLIP=1`
- Hardware cursor (`200` `drmModeMoveCursor` calls): `200/200` in `1.11 ms` (**`5.6 µs/move`** via CursorImm PIO)
- Vsynced flips (`3440x1440@50`): `20/20` at `51.6 fps` (`387.89 ms`)
- Async tearing flips (`DRM_MODE_PAGE_FLIP_ASYNC`): `100/100` (`err=0`) at `102.1 fps` (`979.49 ms`, 2× panel refresh rate)

### 5. Known Open Items Observed (Tracked Separately)
- Head-detach on active-FB teardown (`drmModeRmFB` while scanning out / `nv_rs_crtc_atomic_disable`) still triggers `Xid 56 CMDre 00000000 00000200 00000001 00000005 00000043` and `head 0 disable commit failed (-16)` (tracked in upstream PR #1421 `BlankHeadEvo`).
- `desktop-drm-smoke` passes 17/19 checks (`crtc_crc32` and `NVKMS_IOCTL_NOTIFY_VBLANK` stage 84 remain open).
