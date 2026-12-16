# Field report: single GeForce RTX 4090 (AD102), Void Linux, kernel 7.3.1: GMCAPI path with the installed 615.71.09 stack, compute, and a Stage 1 desktop

Status: **observed on physical silicon, 2026-12-09 and 2026-12-10.** This is field evidence, not a parity claim.

- **Compute:** a trial with the installed 615.71.09 userspace passed the CUDA parity suite, and every digest equals
  stock 615.
- **Desktop:** Stage 1 runs a desktop: `nvidia_rs`, the modeset bridge, and the unmodified stock 615.71.09
  `nvidia-modeset.ko`/`nvidia-drm.ko`, Xorg with the stock DDX, three monitors, OpenGL, and Vulkan.
- **Open:** CUDA in the desktop configuration, VDPAU, and one Vulkan client (below).

Tags: `[O]` observed on the card, `[A]` derived from the open-gpu-kernel-modules (OGKM) sources of the named release.
Host identifiers are redacted (hostname, user names, GPU UUID, serial number).

## Environment

| Item | Value |
|---|---|
| GPU | 1× GeForce RTX 4090 (AD102), 24564 MiB, at `0000:0d:00.0`; the only GPU and the display GPU |
| Monitors | three DisplayPort monitors, 1920×1080 at 144 Hz each (5760×1080 MetaMode) |
| OS / kernel | Void Linux (runit), kernel `7.3.1_1`, `CONFIG_X86_KERNEL_IBT=y`, `CONFIG_MODVERSIONS` off, Secure Boot off |
| Installed NVIDIA stack | 615.71.09: userspace (`nvidia-smi`, `libcuda`, GL/Vulkan ICDs), Xorg DDX `nvidia_drv` 615.71.09, stock `nvidia-modeset.ko` and `nvidia-drm.ko` 615.71.09 |
| Display manager / session | sddm, Openbox, X11 |
| Boot path | `ga10x` GMCAPI path, GSP-RM 615.71.09 (`GSP_RM=615` in the trial; the Stage 1 scripts pick 615.71.09 from the installed stock `nvidia-modeset.ko`) |

## Tree under test

The runs used an integration branch: `master` up to `7f9cbe7d` (#1221) plus the open PRs below. The compute trial
ran before the Stage 1 PRs existed. Every later run used the then-current integration head, which contained all the
fixes listed for it.

| Needed for | PR |
|---|---|
| GMCAPI review fixes (NV2082, firmware check on 7.x) | #863 |
| GSP RPC per release, events | #964 |
| FB probe opens the device node before `ATTACH_IDS` (trial `fb_stats`) | #1248 |
| `SET_INTERLEAVE_LEVEL` → `NOT_SUPPORTED` when GSP-RM refuses it, as stock | #1245 |
| `/sys/module/nvidia` with `compat_chardev_major=1` (`nvidia-modprobe`, NVML, DDX) | #1197 |
| Channel `subDeviceId` checked with `DRF_MASK`, as 615 `kchannelConstruct` | #1198 |
| Modeset bridge for the stock 615.71.09 `nvidia-modeset.ko` | #1199 |
| Stage 1 desktop scripts for 615.71.09, runit/Void | #1200 |
| `RS_SHARE_TYPE_CLIENT` + COMPOSE (non-root OpenGL) | #1206 |
| Reason for a refused GA10x channel alloc in the trace | #1246 |
| `NV9010_VBLANK_CALLBACK` handled CPU-side (vsync) | branch `pr/gmc-vblank-trace`, PR pending |
| hwmon from the RUSD buffer in GMCAPI mode | #1244 |
| Other upstream PRs in the tree | #390, #980, #1006, #1011, #1025, #1081, #1096, #1122, #1205, #1215, #1217, #1218 |

On every build, `make modules` passed `tools/check_kernel_module.py` on the user's kernel (IBT enforced, largest stack
1016 bytes, no `memcpy`/`memset`/`memmove`, no GOT relocations). `make modeset-bridge NV_RS_MODESET_RELEASE=615.71.09`
passed the symbol check against stock 615.71.09: `nvidia_get_rm_ops` is exported, 9 Rust FFI handlers are linked, and
MODVERSIONS is off. The kernel taint stayed at 12288 (`O`+`E`, out-of-tree and unsigned modules, also set by the
stock driver) before and after every run below.

## What worked `[O]`

### 1. Compute trial with the installed 615 userspace (`run-20261209-135225`)

Command, in the test boot: `sudo GSP_RM=615 bash tools/ada_single_gpu_trial.sh run`. Module sha256 prefix
`46791da3`. The script's header describes the steps before that: `prepare` in a normal boot, and the test boot's
kernel command line. It also describes that `run` restarts the machine through sysrq at the end; `NO_REBOOT=1` skips
that, but a kernel panic still restarts through `panic=30`.

- GSP-RM 615.71.09 booted (`GSP_INIT` `NV_STATUS 0`, `NVIDIA GeForce RTX 4090`).
- `nvidia-smi -L` and `-q` worked.
- `cuda_basic`: the host↔device roundtrip was correct.
- Parity suite: `passed`, and **every digest equals stock 615.71.09**.
- Throughput from the trial's `perf` steps (stock values are from the same card under the stock driver):

  | Measure | Stock | `nvidia_rs` |
  |---|---|---|
  | D2D copy | 806–828 GB/s | 918 GB/s |
  | FP16 GEMM | 170–173 TFLOPS | 169.7–172.4 TFLOPS |
  | FP32 | 55–56 TFLOPS | 60.3–60.9 TFLOPS |
  | PCIe H2D / D2H | 23–24 GB/s | 24.4–25.0 / 25.8–27.0 GB/s |

  The deltas are reported as measured, not claimed as a driver speedup.
- Health: taint unchanged, no hung tasks.
- The trial reported `result=fail` only because the FB statistics probe did not open the device node (`fb_stats rc=1`).
  #1248 fixes the probe.

The same commit in 580 mode (`run-20261209-134213`, `gsp_abi=580`, extracted 580.178.04 userspace) passed every step
with `result=pass`, with throughput in the same range.

### 2. Replayable faults on AD10x (`run-20261209-155907`, `ga10x_replayable_faults=1`)

- The fault buffer was registered with GSP-RM: status 0, 0x54000 bytes.
- One fault batch was serviced: raw 128, mapped 1, replays 1.
- `uvm_managed_ok` was true, and all parity digests equal stock 615.

### 3. Stage 1 desktop on the 615.71.09 stack

The stack is `nvidia_rs` with `compat_chardev_major=1`, the modeset bridge, and the stock 615.71.09
`nvidia-modeset.ko` and `nvidia-drm.ko`. It was loaded through `reload_stage1.sh` from #1200.

- **Console:** `nvidia-drm` initialised, and fbcon ran on `nvidia-drmdrmfb`.
- **`nvidia-smi` 615.71.09:** `rc=0`, RTX 4090, 427 MiB used.
- **Xorg with the stock 615 DDX** set "DP-0/DP-4/DP-2 1920x1080_144" (5760×1080 with ForceCompositionPipeline). DRI2,
  DRI3, GLX and NV-GLX initialised, with no `(EE)` lines. X exits cleanly ("Server terminated successfully (0)"), and
  every channel is freed with status 0.
- **OpenGL as a normal user:** `glxinfo -B` reports OpenGL 4.6.0 / ES 3.2, NVIDIA 615.71.09, direct rendering, the
  same as root. The trace shows 82 `NV_ESC_RM_SHARE` calls, all with status 0, and no refused dup.
- **Vsync:** with vsync, `glxgears` ran at 144.3 and 143.9 FPS; before the `NV9010_VBLANK_CALLBACK` fix it drew 3
  frames in 13.8 s.
  - The trace shows the stock NVKMS registering three callbacks through class `0x9010` at each X start (heads 1–3).
  - The vblank interrupt is enabled (EN `3f0060` → `3f0062`).
  - Dispatches arrive at about 432/s, which is 3 heads × 144 Hz.
  - Unhandled and masked DISP counts stay 0. All three callbacks are removed, and the interrupt is disabled, when X
    exits.
- **sddm and session:** the greeter appeared on all three monitors, login worked, and the Openbox session ran
  Chromium.
  - sddm logged "Greeter session started successfully", "Authentication … successful" and "Session started true".
  - Xorg logged no `(EE)`. The kernel log had no oops, no refusal and no RM error.
- **Stress (partial):**
  - `glmark2` score 26009 on a full run (the run without vsync was stopped by the user).
  - `vulkaninfo` reports RTX 4090, driver 615.71.9.0, Vulkan 1.4.351.
  - `vkcube` ran for 20 s.
  - 10 consecutive X restarts were clean, with identical `glxinfo` output each time.
  - Maximum 58 °C and 157 W. No kernel errors.
- **Game:** Magic: The Gathering Arena under Steam/Proton (Direct3D → Vulkan) ran for about 30 minutes without a
  crash or hang. The kernel log after the session showed no oops, no Xid and no task in state `D`. `nvidia-smi`
  showed 54 °C, P8, 1661 MiB, and Xorg, Steam and Chromium as graphics processes.
- **hwmon** (#1244, before its later review rounds): `sensors` showed `nvdriver-pci-0d00` at +52.5 °C, 19.58 W and a
  500 W cap, matching `nvidia-smi`. `temp1_max`, `temp1_crit` and `in0_input` return `-ENODATA`: the RUSD buffer has
  no section for them in GMCAPI mode.

## What did not work, and how it was fixed `[O]` + `[A]`

Each Stage 1 attempt stopped at a different point. Every fix is in a PR from the table above.

1. **`insmod nvidia-drm.ko`: "Unknown symbol in module".** The stock modules' dependencies were not loaded. Fixed in
   the scripts (#1200).
2. **`nvidia-smi` "GPU access blocked by the operating system" (rc 17), and the DDX "Failed to initialize the NVIDIA
   kernel module".** No open ever reached `nvidia_rs`.
   - `nvidia-modprobe` checks `access("/sys/module/nvidia/initstate")`.
   - `nvidia_rs` created that link only with the default node registration, not with `compat_chardev_major=1`.
   - Fixed by #1197.
3. **DDX "Push buffer object allocation failed: 0x1f".** The trace from #1246 showed `channel refused:
   subDeviceId 1`.
   - `[A]` 615 `kchannelConstruct_IMPL` (`kernel_channel.c:180`) checks `~DRF_MASK(NVA06F_DMA_SUBDEVICE_MASK)`, and
     `DRF_MASK(15:4)` is the unshifted 0xfff (`nvmisc.h:223`).
   - `nvidia_rs` used the shifted mask, 0xfff0.
   - Fixed by #1198.
4. **The sddm greeter, running as a normal user, failed `X_GLXMakeCurrent` with `BadAlloc`.** The X server shares
   its objects with `RS_SHARE_TYPE_CLIENT` and COMPOSE (type 3, action 4), and `nvidia_rs` answered `0x56`.
   - `[A]` 615 `clientShareResource_IMPL`.
   - Fixed by #1206.
5. **Vsync: 3 frames in 13.8 s.** The stock NVKMS registers vblank callbacks only through a `NV9010_VBLANK_CALLBACK`
   allocation (`nvRmAddVBlankCallback`, 615 `nvkms-rm.c:5300`).
   - `[A]` Stock CPU-RM builds that object itself and calls the callback from its vblank handling
     (`vblcbConstruct_IMPL`, 615 `vblank_callback.c`).
   - `nvidia_rs` forwarded the allocation to GSP-RM. Once handled CPU-side, it still refused the allocation, because
     the stock NVKMS leaves `paramsSize` at 0 in NVOS64 (`nvkms-rmapi-dgpu.c:37-45`). `[A]` Stock RM takes the size
     from the class (`rmapiParamsCopyInit`, 615 `alloc_free.c:138`).
   - Fixed on `pr/gmc-vblank-trace`.

## Still open `[O]`

- **CUDA in the Stage 1 configuration:** `cuInit` returns 999 (`cuda_basic`, parity suite), although the same
  userspace passed in the compute trial. `/dev/nvidia-uvm` exists. The load parameters match the trial except
  `enable_resizable_bar=0` and `ga10x_replayable_faults`. Not yet root-caused.
- **VDPAU** falls back to software decode.
- **mpv/libplacebo:** `vkCreateDevice` returns `VK_ERROR_INITIALIZATION_FAILED`, while `vkcube` and Proton work.
- **Non-zero RM/UVM answers** seen during the desktop and game session. None caused a visible failure; stock answers
  are not yet confirmed.

  | Call | Answer |
  |---|---|
  | `UVM_MM_INITIALIZE` | `0x10006` (`WARN_NOTHING_TO_DO`); HMM is not implemented, so pageable memory access is 0 |
  | `0x20800146` | `0x63` (`STATE_IN_USE`), 6 times |
  | `0x2080a0a4` / `0x12a` | `0x56` |
  | `0x90960101` `SET_ZBC_COLOR_CLEAR` | `0x80` (`INSUFFICIENT_ZBC_ENTRY`), once |
  | `0x2080014b` `GET_INFOROM_OBJECT_VERSION` | `0x57` |
  | `0x20801357` | `0x56` (GeForce without InfoROM) |
- **Not tested:** hotplug, suspend/resume, and a formal desktop trial.

## Notes for other Void/runit users

- Stage 1 is started from a separate GRUB entry:
  - the stock `nvidia`, `nvidia_uvm` and nouveau are blocked with `module_blacklist=`;
  - `nvidia_drm` and `nvidia_modeset` are blocked only with `modprobe.blacklist=`, because `module_blacklist=` also
    blocks the later `insmod` of the stock modules;
  - the entry is chosen in the GRUB menu (no `grub-reboot`, because `/boot` is on f2fs).
- Without an enrolled MOK key, `reload_stage1.sh` needs `NV_RS_ALLOW_UNSIGNED=1`. This is accepted only on a kernel
  without `module.sig_enforce`, lockdown or Secure Boot, and only when no nvidia_rs GRUB entry passes either of them
  to the kernel (its linux line is read as GRUB evaluates it; a line with a GRUB variable is refused).
- Monitor detection in the 615 DDX takes about 9 s.
