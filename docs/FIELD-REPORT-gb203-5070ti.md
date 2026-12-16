# Field report: GSP-RM boots on a GeForce RTX 5070 Ti (GB203)

Status: **observed on physical silicon, 2026-12-10**. Not parity. The initial
bring-up exercised neither CUDA compute nor NVML nor KMS; a later clean-state run
exercised NVML queries and the libcuda client path (see the NVML section).

This report documents the first successful `nvidia_rs` GSP-RM boot on a consumer
Blackwell GB203 card and the exact gaps that remain before the card is usable.
It is field evidence, not a parity claim, and not a statement about the merged
GB205 work in #416.

## Host

| Item | Value |
|---|---|
| OS / kernel | Nobara 43, `7.0.5-200.nobara.fc43.x86_64` |
| GPU | `10de:2c05` GeForce RTX 5070 Ti, VBIOS `98.03.58.00.94`, 16 GB, ReBAR enabled |
| Stock driver | `590.48.01` (DKMS), loaded before and after the test |
| Secure Boot | off |
| Session | KDE Wayland behind `plasmalogin.service` |
| CPU / RAM | 11 CPUs, 31 GiB |
| Disk | btrfs on `/dev/sdb3`; `/dev/sda`, `/dev/sdc`, `/dev/sdd` are Windows disks and were not touched |

## What was run

1. `make modules` on `7.0.5`: `nvidia_rs.ko` links; `check_kernel_module.py` passes
   (IBT enforced, largest stack 1008 bytes, 597 data relocations, 0 unresolved).
2. `tools/validate_all.sh --offline`: no failures. `live` is skipped by `--offline`;
   `test_native_compute` skips when the open-gpu-doc compute headers are absent
   (`OPEN_GPU_DOC_COMPUTE`, default
   `${NV_RS_ANALYSIS_ROOT:-/home/geodd/nvidia-driver/analysis-580.178.04}/reference/open-gpu-doc/classes/compute`);
   set `OPEN_GPU_DOC_COMPUTE` or `NV_RS_ANALYSIS_ROOT` to run it.
   Finding: `test_file_cleanup` needs the sanitizer runtimes (`libasan.so.8`,
   `libubsan.so.1`); they are not pulled in by the build dependencies on this
   distro. After `dnf install --nogpgcheck libasan libubsan` the step is green.
3. Live gate (`tools/run_live_control.py` via `validate_all.sh`, run before the
   takeover): PASS — module loaded with an empty `pci_target`, 32- and 64-bit RM
   control roundtrips on `/dev/nvidia-rsctl`, clean unload, card untouched.
4. Graphical session ended (kwin/plasmashell/Xwayland terminated; the login
   manager was stopped), stock modules unloaded, `0000:05:00.0` unbound from
   `nvidia`, bound to `nvidia_rs`.
5. Firmware staged (see below), module loaded as
   `insmod nvidia_rs.ko pci_target=0000:05:00.0 gsp_abi=580`, then
   `/dev/nvidia-rs-rmapi-gpu0` opened once to arm bring-up.

## Firmware

Two boot paths exist and the report must not conflate them:

- **Default (`ga10x_gsp=1`):** the ga10x runtime boots GSP-RM release 580
  (`gsp_ga10x.bin`, `0x4783000` bytes reported by the loader) and logs that it
  does not read `gsp_abi`:
  `ga10x: GSP-RM 580 (gsp_abi is for gsp_bringup's path, not this one; driver_version picks 580.178.04 or 580.196.07)`.
  Every run below used this path, and the image was the same regardless of the
  `gsp_abi` value passed to `insmod`.
- **`ga10x_gsp=0`:** the `gsp_bringup` path resolves per-chip firmware. Its
  first attempt, with only the 580 image set extracted, stopped with `-ENOENT`
  on `nvidia/gb202/gsp/bootloader-580.bin`; after staging the FSP/FMC files it
  has what it asks for, but the path was not exercised further.

The FSP/FMC files are the booter stage for the GB20x layout; `gsp_ga10x.bin` is
the image for the ga10x layout. All files came from
`NVIDIA-Linux-x86_64-580.178.04.run`:

- `/lib/firmware/nvidia/580.178.04/gsp_ga10x.bin` (75028464 bytes, from the .run)
- `/lib/firmware/nvidia/580.178.04/gsp_tu10x.bin` (30483544 bytes, from the .run)
- `/lib/firmware/nvidia/gb202/gsp/bootloader-580.bin` (217196 bytes,
  sha256 `462a0e0941f151a1…`), extracted with

  The RM object comes from the 580.178.04 open modules; extract it first:

  ```sh
  NV_WORK=$(mktemp -d) &&
  curl -fsSLo "$NV_WORK/NVIDIA-Linux-x86_64-580.178.04.run" \
      https://us.download.nvidia.com/XFree86/Linux-x86_64/580.178.04/NVIDIA-Linux-x86_64-580.178.04.run &&
  sh "$NV_WORK/NVIDIA-Linux-x86_64-580.178.04.run" -x --target "$NV_WORK/nv580"
  ```

  Run the extractor from the repository root, so `tools/extract_gsp_boot_ucode.py`
  resolves, and not from `/tmp`; `NV_WORK` must be the variable set above.

  ```sh
  sudo python3 tools/extract_gsp_boot_ucode.py \
      --rm-object "$NV_WORK/nv580/kernel-open/nvidia/nv-kernel.o_binary" \
      --chip gb202 --out-dir /lib/firmware/nvidia
  ```

  The extractor stages only the GB20x booter files; the ga10x images are copied
  from the same unpacked tree:

  ```sh
  sudo install -D -m 0644 "$(find "$NV_WORK/nv580" -name gsp_ga10x.bin | head -1)" \
      /lib/firmware/nvidia/580.178.04/gsp_ga10x.bin
  sudo install -D -m 0644 "$(find "$NV_WORK/nv580" -name gsp_tu10x.bin | head -1)" \
      /lib/firmware/nvidia/580.178.04/gsp_tu10x.bin
  ```

  (the extractor writes directly under `/lib/firmware/nvidia`; extracting to a
  private directory first and copying the files in with `sudo` also works.)

- `/lib/firmware/nvidia/gb202/gsp/fmc-580.bin` (216204 bytes,
  sha256 `343dd4e5e9eb7ed8…`, same command)

## Result

Bring-up reaches and boots GSP-RM on GB203 over the ga10x GSP runtime:

```
ga10x: GSP-RM up: ms after booter-load, result 50a 0 0 0
ga10x: static info: FB length, heap base, limit, BAR1 root 3faf00000 0 3e5f1ffff 3ebf84000
ga10x: static info: internal client, device, subdevice, engineCaps[0] c2000005 abcd0080 abcd2080 30086202
ga10x: BAR1 window: VRAM 1:1 (bytes, PD1, PD0, root) 10000000 3c6c00000 3c6c03000 3ebf84000
ga10x: GR0 context buffers: main, PM, patch, FECS event 359000 16d00 9000 10000
ga10x: runlists: GR0, CE2, NVDEC0, NVENC0 0 0 9 ffffffffffffffff
ga10x: RUSD buffer linked (DMA address, status, default poll interval ms, 620 shadow) b67e3000 0 1f4 1
```

Open and close of `/dev/nvidia-rs-rmapi-gpu0` succeed; unload halts GSP cleanly
(`GSP halted, RISCV_CPUCTL, mailbox 0`). Retries across the session reported
1290, 1286, 1291 and 1288 ms after booter-load (printed as `50a`, `506`, `50b`
and `508` in hex) with result 0 and no failure line. The
complete bring-up and teardown trail of the last run is in Appendix A,
copied verbatim from dmesg.

Stock driver was restored afterwards, each module loaded separately:

```sh
sudo modprobe nvidia_drm
sudo modprobe nvidia_modeset
sudo modprobe nvidia_uvm
sudo modprobe nvidia
```

Binding returned to `nvidia` and `nvidia-smi -L` reported the card. At the end of
the session the card was on stock 590.48.01.

## Gaps

1. **Which boot path GB203 should use.** With `ga10x_gsp=1` the runtime boots
   the 580 ga10x image and ignores `gsp_abi`, but on GB203 that path still goes
   through the GB20x booter stage: `bootloader_load` reads
   `nvidia/gb202/gsp/bootloader-580.bin` and `fsp_boot` sends the FMC boot
   message from `nvidia/gb202/gsp/fmc-580.bin`, so the default run needs both
   files as well. The `-ENOENT` below was seen on the `gsp_bringup` path before
   they were staged. Which path stock 580.178.04 uses for GB203 needs REA
   evidence, not a default.
2. **NVML.** With `compat_chardev_major=Y` and the stock modules unloaded,
   `/proc/driver/nvidia` exists (including `capabilities/mig/{config,monitor}`,
   which the stock 590 driver also exposes on this card) and NVML opens
   `/dev/nvidiactl` and both `nvidia-caps` nodes. It then issues
   `NV_ESC_RM_ALLOC` (`_IOC(0x46, 0x2b, 0x30)`) on descriptor `-1`, gets
   `EBADF`, and reports `Failed to initialize NVML: GPU access blocked by the
   operating system`. One prerequisite was fixable and is fixed on the test
   host only: the stale `/dev/nvidia-caps/nvidia-cap{1,2}` nodes pointed at
   major 238 while the driver registers 239; after recreating them NVML gets
   past the capability probes and fails as above. The next step is the
   `/dev/nvidia0` open/alloc sequence, not the procfs tree. This remains open
   for the `compat_chardev_major` configuration. A later run on the same card
   without that parameter, with the stock modules removed and the stock
   major-195 nodes in place, answered `nvidia-smi -L`/`--query-gpu` and the
   libcuda client path (context, 1 MiB alloc/free) under 590.48.01 userspace;
   see [#1255](https://github.com/nvdriver/nvdriver/pull/1255). The `EBADF`
   above therefore belongs to the synthetic chardev and the stale
   `nvidia-caps` nodes, not to the NVML client path as such.
3. **Not tried by the initial bring-up:** CUDA compute, UVM, DRM/KMS, Vulkan,
   suspend/resume, power management. The later clean-state run only created a
   libcuda context and did one 1 MiB allocation/free; it did not exercise a
   CUDA kernel, and nothing here supports a compute or parity claim.

## Reproduction outline

Rust setup is `docs/INSTALL.md` Step 2: the pinned `1.100.0` toolchain with
`rustfmt`, `clippy` and the `x86_64-unknown-none` target (the offline gate runs
`cargo fmt`, `cargo clippy --workspace --all-targets` and `cargo test`).

```sh
# deps: gcc make clang llvm kernel-devel elfutils-libelf-devel openssl-devel bc
# offline gate also needs busybox, cpio and qemu-system-x86_64 for the guest
# images; sanitizer runtimes: libasan libubsan
NV_RS_SKIP_LIVE=0 make modules && NV_RS_SKIP_LIVE=0 sh tools/validate_all.sh
# require the "PASS live" step before the takeover below, not just a zero exit.
# That step runs `sudo -n python3 tools/run_live_control.py`: it succeeds with a
# passwordless sudo rule for the command (for example /etc/sudoers.d/nvdriver-rs)
# or with a still-valid cached sudo credential; otherwise it fails and the run
# must stop.
# stage firmware from the 580.178.04 .run (see above)
sudo systemctl stop plasmalogin
# wait until this prints nothing (a stopped login manager needs a moment).
# Resolve the target's DRM nodes (card and render) from its PCI address; other
# GPUs' nodes do not block this takeover:
gpu=/sys/bus/pci/devices/0000:05:00.0/drm
nodes=$(ls -d "$gpu"/card[0-9]* "$gpu"/renderD* 2>/dev/null \
    | xargs -r -n1 basename | sed 's|^|/dev/dri/|')
sudo fuser /dev/nvidia* $nodes
# on a multi-GPU host /dev/nvidia* matches every card's nodes, so this wait also
# requires other GPUs' clients to stop; to keep another GPU serving workloads,
# read the target's "Device Minor" from
# /proc/driver/nvidia/gpus/0000:05:00.0/information and pass only /dev/nvidia<N>
sudo udevadm settle --timeout=10
sudo udevadm control --stop-exec-queue
# detach the stock module without unloading it; udev must not re-bind it
echo 0000:05:00.0 | sudo tee /sys/bus/pci/drivers/nvidia/unbind
sudo insmod kernel-open/nvidia_rs.ko pci_target=0000:05:00.0 gsp_abi=620
# arm the first open; a timeout cannot release a task stuck in uninterruptible
# kernel sleep, so if this hangs, stop GPU work and power cycle the host
timeout 20 sudo python3 -c 'import os; os.close(os.open("/dev/nvidia-rs-rmapi-gpu0", os.O_RDWR))'
sudo dmesg | tail -40
# restore
sudo rmmod nvidia_rs
echo 0000:05:00.0 | sudo tee /sys/bus/pci/drivers/nvidia/bind
sudo udevadm control --start-exec-queue
sudo systemctl start plasmalogin
```


## Appendix A: full bring-up and teardown trail (last run, `ga10x_gsp=1`)

```
nvidia_rs: /proc/driver/nvidia already exists; skipping procfs tree
nvidia_rs: 0000:05:00.0: skipping BAR1 ReBAR expansion on SR-IOV PF/target device to preserve VF BAR1/BAR3 bridge windows
nvidia_rs 0000:05:00.0: nvidia_rs: SR-IOV VF BARs already assigned; keeping firmware BAR1 size
nvidia_rs 0000:05:00.0: Rust PCI/DMA preparation complete; runtime engines armed for first open
nvidia_rs: /dev/nvidia-rsctl protocol 2 (runtime_engines=1)
nvidia_rs 0000:05:00.0: bringup note 47530002 00000009
nvidia_rs 0000:05:00.0: bringup note 47530001 00000001
nvidia_rs 0000:05:00.0: ga10x: GSP-RM 580 (gsp_abi is for gsp_bringup's path, not this one; driver_version picks 580.178.04 or 580.196.07) 0 0 0 0
nvidia_rs 0000:05:00.0: streaming DMA mask raised to 47 bits (DMA leases and the coherent mask stay at 32)
nvidia_rs 0000:05:00.0: ga10x: GSP-RM release (580.196.07 = 1, else 580.178.04) 0 0 0 0
nvidia_rs 0000:05:00.0: ga10x: PMC_BOOT_0, GFW boot, WPR2 hi, GSP debug fuse 1b3000a1 0 0 0
nvidia_rs 0000:05:00.0: ga10x: sysmem flush buffer programmed (dma, hi, lo) b37bf000 0 b37bf0 0
nvidia_rs 0000:05:00.0: ga10x: gsp_ga10x.bin: .fwimage bytes, pages, runs, signature bytes 4783000 4783 24 1000
nvidia_rs 0000:05:00.0: ga10x: LibOS args, queues (dma, PTEs, entries) b7edf000 bb700000 81 3f
nvidia_rs 0000:05:00.0: ga10x: sysinfo (hypervisor, passthru, fhb vid:did, up_aspm_dis) 4 0 10221480 0
nvidia_rs 0000:05:00.0: ga10x: ACPI sysinfo: primary=1 dod=ffff(n=0) jt=ffff(caps=0) opt=ffff(caps=0)
nvidia_rs 0000:05:00.0: ga10x: WPR2: start, heap, ELF, FRTS 3ee600000 3ee700000 3f6720000 3faee0000
nvidia_rs 0000:05:00.0: ga10x: boot msg (function, length, w0, w1) 100c 18 f3d72200 10
nvidia_rs 0000:05:00.0: ga10x: boot msg (function, length, w0, w1) 100c 20 f3d72200 18
nvidia_rs 0000:05:00.0: ga10x: GSP-RM up: ms after booter-load, result 50b 0 0 0
nvidia_rs 0000:05:00.0: ga10x: static info: FB length, heap base, limit, BAR1 root 3faf00000 0 3e5f1ffff 3ebf84000
nvidia_rs 0000:05:00.0: ga10x: static info: internal client, device, subdevice, engineCaps[0] c2000005 abcd0080 abcd2080 30086202
nvidia_rs 0000:05:00.0: ga10x: heap split: user video memory to, kernel-side from, to, stock CPU-RM heap size (GMCAPI release) 3c6bfffff 3c6c00000 3e5e00000 0
nvidia_rs 0000:05:00.0: ga10x: BAR1 check: window->BAR1, BAR1->window (want 6a102b1a, 51de0ba1) 6a102b1a 51de0ba1 0 0
nvidia_rs 0000:05:00.0: ga10x: BAR1 window: VRAM 1:1 (bytes, PD1, PD0, root) 10000000 3c6c00000 3c6c03000 3ebf84000
nvidia_rs 0000:05:00.0: ga10x: GR0 context buffers: main, PM, patch, FECS event 359000 16d00 9000 10000
nvidia_rs 0000:05:00.0: ga10x: GR0 global buffers: bundle CB, pagepool, attribute CB, RTV CB 3000 20000 3258000 80000
nvidia_rs 0000:05:00.0: ga10x: runlists: GR0, CE2, NVDEC0, NVENC0 0 0 9 ffffffffffffffff
nvidia_rs 0000:05:00.0: ga10x: display instmem: pa, size, rc 3ca000000 10000 0 0
nvidia_rs 0000:05:00.0: ga10x: CE class DB (stubbed CE mask, status, error), engineCaps[0] 2 0 0 30086202
nvidia_rs 0000:05:00.0: ga10x: runlists COPY0, COPY1, COPY4; copy engines not exposed (mask) 0 1 d 2
nvidia_rs 0000:05:00.0: ga10x: events: GR0, CE2, CE3 non-stall vectors, leaf registers 0 ffffffff ffffffff 3
nvidia_rs 0000:05:00.0: ga10x: events: GSP, DISP_LOW stall vectors 9b b2 0 0
nvidia_rs 0000:05:00.0: ga10x: RUSD buffer linked (DMA address, status, default poll interval ms, 620 shadow) b3463000 0 1f4 1
nvidia_rs 0000:05:00.0: ga10x: events: stopped (interrupts, GR0 seen, posts, busy retries) 0 0 0 0
nvidia_rs 0000:05:00.0: ga10x: events: stopped (GSP seen, DISP seen, unhandled GSP, unhandled DISP) 0 0 0 0
nvidia_rs 0000:05:00.0: ga10x: kernel-side video memory: peak, in use at teardown, reserved 3410000 5000 1f200000 0
nvidia_rs 0000:05:00.0: ga10x: boot msg (function, length, w0, w1) 100c 28 f3d72200 20
nvidia_rs 0000:05:00.0: ga10x: unload: GSP halted, RISCV_CPUCTL, mailbox 0, 1 1 410 80000000 0
```
