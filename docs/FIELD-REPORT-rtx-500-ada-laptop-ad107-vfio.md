# Field report: RTX 500 Ada Generation Laptop GPU (AD107GLM, 4 GiB) in a VFIO guest on a laptop host, Ubuntu 24.04 kernel 6.8: GSP-RM `580.196.07` (and `615.71.09`)

Status: **observed on physical silicon, 2026-12-14**, on bare `master` `d801036d` with no PRs stacked unless a section says otherwise. There is no stock-driver baseline on this card in this report.

`[O]` = observed on this hardware, `[A]` = derived from source or arithmetic, not measured.

Redacted: hostnames, user names, LAN addresses, local paths, GPU UUID, filesystem UUIDs, serial numbers and service tags. No firmware or VBIOS contents are included, only file names and the extraction command.

### GPU, PCI ID & VRAM
- NVIDIA RTX 500 Ada Generation Laptop GPU (AD107GLM, `10de:28ba`), `PMC_BOOT_0 197000a1`, 4094 MiB (`FB length ffe00000`).
- In a Dell Precision 3591 laptop. Every display connector (internal eDP, DP and HDMI) is wired to the Intel iGPU, and the firmware setup has no MUX or hybrid/discrete option. The dGPU has no display outputs, so it is compute and encode only; nothing about display or modeset can be tested on it.
- The BAR1 window maps all 4 GiB of VRAM 1:1 (`BAR1 window: VRAM 1:1 ... 100000000`).

### Test environment
- **Host:** the laptop itself, Ubuntu, kernel `7.0.0-44-generic`, no IOMMU options on the kernel command line. The dGPU is bound to `vfio-pci` from boot and no NVIDIA, nouveau or nvdriver module is allowed to bind it on the host (setup below). The host's root port reports "ASPM not supported"; PCI-PM L1.1/L1.2 are enabled.
- **Guest:** QEMU/KVM with the GPU passed through as its only NVIDIA device, started by a host systemd unit.
- nvdriver reports `ga10x: sysinfo (hypervisor, passthru, fhb vid:did, up_aspm_dis) 3 1 ... 0` (detected automatically).

### Distro, kernel, stock userspace & nvdriver commit
- Guest: Ubuntu 24.04, kernel `6.8.0-155-generic`.
- nvdriver: bare `master` **`d801036d`**, no PRs stacked (except the 615 PR #1408 run noted below).
- Userspace: NVIDIA `.run` **580.196.07** (CUDA 13.0), stock libraries and `nvidia-smi`.
- GSP-RM: `gsp_ga10x.bin` 580.196.07, selected automatically (`GSP-RM release (580.196.07 = 1, ...) 1`).
- AD10x boot ucode: extracted from the 580.196.07 `.run`'s open-kernel object with the repo's extractor (below).

### Setup

**Host: keep the dGPU on `vfio-pci` from boot.** A `modprobe.d` file (the device ID is this card's; use your own):
```
options vfio-pci ids=10de:28ba disable_vga=1
softdep nouveau pre: vfio-pci
softdep nvidia pre: vfio-pci
softdep nvidiafb pre: vfio-pci
softdep nvidia_drm pre: vfio-pci
blacklist nouveau
blacklist nvidia
blacklist nvidia_rs
install nouveau /bin/false
install nvidia /bin/false
install nvidia_rs /bin/false
```
(the real file also blacklists and blocks `nvidiafb`, `nvidia_drm`, `nvidia_modeset` and `nvidia_uvm`), plus a dracut drop-in so `vfio-pci` claims the card from the initramfs:
```
force_drivers+=" vfio vfio_iommu_type1 vfio_pci "
```
Rebuild the initramfs afterwards. The guest is a plain QEMU/KVM VM with the GPU as a `vfio-pci` device, for example:
```
qemu-system-x86_64 -machine q35,accel=kvm -cpu host -m 8G \
    -device vfio-pci,host=0000:01:00.0 ...
```
(an illustration, not the exact command line used). The host's systemd unit for the VM sets `LimitMEMLOCK=infinity`.

**Guest: Ada boot ucode.** nvidia_rs requests `nvidia/ad102/gsp/{bootloader,booter_load,booter_unload,scrubber}-580.bin` for every AD10x chip, AD107 included. Extract them from the open-kernel object of the same 580.x `.run` as the userspace:
```sh
sh NVIDIA-Linux-x86_64-580.196.07.run --extract-only --target <pkg>
python3 tools/extract_gsp_boot_ucode.py \
    --rm-object <pkg>/kernel-open/nvidia/nv-kernel.o_binary \
    --chip ad102 --out-dir <dir>
sudo install -D -m 0644 <dir>/ad102/gsp/*.bin -t /lib/firmware/nvidia/ad102/gsp/
```

**Guest: device nodes.** Loading the module is not enough for `nvidia-smi`: without the pieces `./install.sh` sets up, `/dev/nvidiactl` and `/dev/nvidia0` do not exist, `nvidia-smi -L` fails, and `tools/dev_reload.sh` reports it as a possibly wedged GSP-RM although the kernel log shows GSP-RM up. What was needed:
- `/etc/udev/rules.d/70-nvdriver.rules`,
- the `alias char-major-195-* nvidia_rs` line in `/etc/modprobe.d/nvdriver.conf`,
- `nvdriver-devnodes.service` (or `sudo bash tools/bind_dev_nodes.sh --bind` once per load).

**Guest: CUDA on sm_89.** The parity suite's `native_hello.sm70.cubin` cannot run on sm_89 (an sm_70 cubin has no Ada SASS); pass the suite the PTX from `write_ptx` in `tools/ada_single_gpu_trial.sh` instead, which the CUDA driver JIT-compiles for sm_89.

### Milestones reached
- [x] Module loads and binds the GPU (`pci_target=0000:01:00.0`).
- [x] GSP-RM 580.196.07 boots: GSP-RM up 1049 ms after booter-load.
- [x] `nvidia-smi` and `nvidia-smi -q`.
- [x] CUDA parity suite and smoke pass.
- [x] NVENC (H.264, HEVC, AV1).
- [x] Clean unbind + `rmmod` (`booter-unload` result 0, WPR2 hi 0), 10/10 reload cycles.

### Bring-up (580.196.07) `[O]`
```
ga10x: GSP-RM release (580.196.07 = 1, else 580.178.04) 1 0 0 0
ga10x: PMC_BOOT_0, GFW boot, WPR2 hi, GSP debug fuse 197000a1 3ff 0 0
ga10x: sysinfo (hypervisor, passthru, fhb vid:did, up_aspm_dis) 3 1 808629c0 0
ga10x: fwsec-frts (halted, mbox0, mbox1, falcon) 1 0 0 110000
ga10x: fwsec-frts: result, error, WPR2 lo, hi 0 0 ffc000 ffce00
ga10x: booter-load (halted, mbox0, mbox1, falcon) 1 0 0 840000
ga10x: GSP-RM up: ms after booter-load, result 419 0 0 0
ga10x: static info: FB length, heap base, limit, BAR1 root ffe00000 1040000 ede8ffff ...
ga10x: heap split: user video memory from, to, kernel-side from, to 1040000 e8dfffff e8e00000 ede00000
ga10x: BAR1 check: window->BAR1, BAR1->window (want 6a102b1a, 51de0ba1) 6a102b1a 51de0ba1 0 0
ga10x: BAR1 window: VRAM 1:1 (bytes, PD1, PD0, root) 100000000 ...
...
ga10x: booter-unload (halted, mbox0, mbox1, falcon) 1 0 ff 840000
ga10x: booter-unload: result, WPR2 lo, hi 0 1ffffe00 0 0
```

### What works `[O]`
- **`nvidia-smi`**: lists `NVIDIA RTX 500 Ada Generation Laptop GPU`; `-q` reports 580.196.07 / CUDA 13.0 and power readings (about 12 W idle, GPU power limit 35 W default, 5–45 W range).
- **CUDA parity suite** passes, including cuBLAS (tensor), cuFFT, cuSPARSE, cuSOLVER, NVRTC, VMM and IPC; the smoke test passes.
- **Reloads**: 10/10 unload/reload cycles with `tools/dev_reload.sh`, about 4.6 s each, every one with a full `booter-unload` (result 0, WPR2 hi 0) and a clean next boot. The AD107 reload failure in #720 (next `booter-load` timing out after unload) did not reproduce.
- **NVENC**: 12/12 concurrent sessions, twice; H.264, HEVC and AV1 encode through ffmpeg work.
- **Event stress**: 600 processes running a random mix of CUDA fault kernels and kills: 0 `BUG:` / `WARNING:` lines in the guest kernel log, and device memory back to its starting value (the `trap`/`brkpt`/misaligned processes hang on `master`, see Known issues).
- **GSP-RM 615.71.09** (`ga10x_gsp_rm=615.71.09`) also boots and runs CUDA, on `master` and with PR #1408. On that profile the driver turns power/clock telemetry off (`gmc: telemetry (PMGR/CLK/PERF/thermal controls) off: their GMCAPI-release layouts are not verified`), so those readings are not available there.

### Known issues `[O]`
- **First power sample.** The first `nvidia-smi` power reading after each module load is 590.01 W; the next ones read about 12 W. Stock reports the same first sample on AD107GLM (NVIDIA/open-gpu-kernel-modules#1237), so this is not nvdriver-specific.
- **Power limit**: `nvidia-smi --query-gpu=power.limit` reads `[N/A]`, while `enforced.power.limit` reads 35 W and `power.max_limit` 45 W. In `nvidia-smi -q` the GPU Power Readings block is complete (limit 35 W, range 5–45 W), but the GPU Memory and Module Power Readings blocks, limits included, read N/A. Not compared with stock on this card.
- **Vulkan**: the stock 580.196.07 Vulkan ICD fails with `VK_ERROR_INCOMPATIBLE_DRIVER`.
- **CUDA fault kernels**: a kernel that executes `trap` or `brkpt`, or makes a misaligned global load, hangs in `cuCtxSynchronize` on `master`; with PR #1542 they return 719, 719 and 716 as on TU117. Out-of-range shared stores and illegal addresses return 700 on `master` (`GSP-RM: RC triggered ... 1f deadbe0000` for the latter).
- **Setup**: missing `/dev/nvidiactl` / `/dev/nvidia0` look like a wedged GSP-RM to `tools/dev_reload.sh` (see Setup).

### Limitations
- VFIO only, one guest, one card. No stock-driver baseline, so no parity numbers against stock and no performance comparison.
- No display, modeset or graphics tests: the dGPU has no display outputs on this laptop, and Vulkan does not start.
- Not tested: bare metal on the laptop, suspend/resume, containers. (CUDA as a non-root user works: the probe runs as uid 1000.)
