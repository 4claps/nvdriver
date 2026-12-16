# GeForce RTX 50 series (Blackwell 2) — per-model status

This page records what has actually been observed on GB20x silicon. The README
table only shows the highest milestone reached on any model of the series; a
model missing from this page is untested, not unsupported, and a dial does not
mean every model of the series reached it. Evidence column links the report or PR.

| Model | Die | Observed on silicon | Not yet observed | Evidence |
|---|---|---|---|---|
| RTX 5090 / 5090 D | GB202 | — | everything | Blackwell 2 offline wiring only |
| RTX 5080 | GB203 (`10de:2c02`) | 2× cards, bare metal: master `vkCreateDevice` → `VK_ERROR_DEVICE_LOST`; Vulkan smoke and `ga10x_cuda_smoke` pass once PR #991 is stacked | display, PyTorch/NCCL | [#991](https://github.com/nvdriver/nvdriver/issues/991) comments (2× RTX 5080, GB203) |
| RTX 5070 Ti | GB203 (`10de:2c05`) | CUDA smoke pass in a VFIO guest with 620.73.04 userspace + 580 GSP-RM, `driver_version=auto` and `=620.73.04` ([#896](https://github.com/nvdriver/nvdriver/issues/896)); Vulkan 5/5 transfer+compute with #417 applied in a VFIO guest ([#991](https://github.com/nvdriver/nvdriver/issues/991)), and a bare-metal Vulkan smoke pass with #857+#417+#991 ([#991](https://github.com/nvdriver/nvdriver/issues/991) comment); fbcon visible on both monitors (HDMI + DP) with [#857](https://github.com/nvdriver/nvdriver/pull/857); GSP-RM 580 boot, open/close, clean unload; with the stock modules removed and the stock major-195 nodes in place, `nvidia-smi -L`/`--query-gpu` and the libcuda client path (`cuInit`, `cuCtxCreate`, 1 MiB `cuMemAlloc`/`cuMemFree`, `cuCtxDestroy`) answer under 590.48.01 userspace ([#1255](https://github.com/nvdriver/nvdriver/pull/1255)); with `compat_chardev_major=Y`, the same userspace stopped at `NV_ESC_RM_ALLOC` → `EBADF`, which the report attributes to the synthetic chardev and the stale `nvidia-caps` nodes, not to the client path ([#1242](https://github.com/nvdriver/nvdriver/pull/1242)) | desktop compositor parity, PyTorch/NCCL | [#896](https://github.com/nvdriver/nvdriver/issues/896), [#991](https://github.com/nvdriver/nvdriver/issues/991), [#1242](https://github.com/nvdriver/nvdriver/pull/1242) |
| RTX 5070 | GB205 (`10de:2f04`) | Vulkan in a VFIO guest: 20/20 smoke processes with #417+#991 stacked (`vulkaninfo` 1.4.312), plus CUDA smoke/matmul; PR #417's own head reported `DEVICE_LOST` | Vulkan drawing | [#991](https://github.com/nvdriver/nvdriver/issues/991) comments, [#417](https://github.com/nvdriver/nvdriver/pull/417) |
| RTX 5060 Ti | GB206 (`10de:2d04`) | bare metal on master since [#776](https://github.com/nvdriver/nvdriver/pull/776) (stock `pciConfigMirrorBase/Size` `0x92000`/`0x1000`): GSP-RM 580 boot with `gsp_passthru` left at auto, BAR1 check and clean unload on three cards, where the stock driver also took the card back without a reboot; on a Thunderbolt eGPU, the same auto-mode boot and a clean `rmmod` (that retest did not report a BAR1 check, and the Thunderbolt link dropped from Gen4 x4 to Gen1 x1 during the GSP session or unload and was not restored by retraining or remove/rescan); `ga10x_cuda_smoke` 7/7; `cuda_mini_parity` H2D/D2D/D2H and a 1M-element PTX kernel bit-exact with stock 595.112.07 under 595.112.07 and 580.178.04 userspace; the CUDA client path matches a stock ioctl capture step for step (547/547) under 620.85.02 userspace (all in [#548](https://github.com/nvdriver/nvdriver/issues/548)); PyTorch 2.11 bit-exact with stock 620.85.02 (cuBLAS GEMM in fp16/bf16, a cuDNN convolution forward and backward, a 300-step training loop) and llama.cpp at stock speed on a 34 GB MoE model with partial offload; prompt processing 1–6 % slower than stock on two other inference engines (Lamina, Basalt), not attributed ([#1541](https://github.com/nvdriver/nvdriver/issues/1541)). Earlier, on a contributor build in a VFIO guest: CUDA and direct PCIe P2P with 16 GiB BAR1 ([#430](https://github.com/nvdriver/nvdriver/issues/430)); with the stock 256 MiB BAR1 window the peer-enabled suites were 0/24 Qwen and 0/7 DeepSeek, 24/24 and 7/7 after the BAR1 change | Vulkan (`vkCreateDevice` → `VK_ERROR_DEVICE_LOST` on master; PR [#991](https://github.com/nvdriver/nvdriver/pull/991) pending), display, PCIe P2P and NCCL on master; `cuDeviceTotalMem` 373.75 MiB below stock (the total-memory gap of [#1136](https://github.com/nvdriver/nvdriver/issues/1136), reported there on GB202) | [#548](https://github.com/nvdriver/nvdriver/issues/548), [#776](https://github.com/nvdriver/nvdriver/pull/776), [#430](https://github.com/nvdriver/nvdriver/issues/430), [#499](https://github.com/nvdriver/nvdriver/issues/499), [#609](https://github.com/nvdriver/nvdriver/issues/609), [#1541](https://github.com/nvdriver/nvdriver/issues/1541) |
| RTX 5060 | GB206 (`10de:2d05`) | bare metal on master (ed464737), the only GPU and the desktop's display GPU: GSP-RM 580 boot with `gsp_passthru` left at auto (`primary=1`), BAR1 check with an 8 GiB window, golden context, `nvidia-smi` under 580.178.04 userspace, `ga10x_cuda_smoke` pass (vector add, atomics, pinned async, UVM, graphs, VMM, two processes), clean unload after unbinding the GPU from `nvidia_rs`, and the stock driver took the card back without a reboot ([#1540](https://github.com/nvdriver/nvdriver/issues/1540)); with PR [#857](https://github.com/nvdriver/nvdriver/pull/857) merged into master, fbcon visible on both monitors (HDMI + DP) with no GSP-RM errors, `ga10x_cuda_smoke` 7/7 with the display active, clean unload ([#857 comment](https://github.com/nvdriver/nvdriver/pull/857#issuecomment-7694493416)) | Vulkan, display on master without #857, desktop compositor, PyTorch/NCCL, P2P | [#1540](https://github.com/nvdriver/nvdriver/issues/1540), [#857](https://github.com/nvdriver/nvdriver/pull/857) |
| RTX 5050 | GB207 | level-0 first open only (`bringup=0`, `hardware_inventory=1`) | CUDA, Vulkan, display and connector bring-up ([#189](https://github.com/nvdriver/nvdriver/issues/189) is the open request for connector enumeration) | [#379](https://github.com/nvdriver/nvdriver/issues/379) |
| Laptop (5090–5050 Laptop) | GB20x mobile | — | everything | same GSP path; mobile power and display untested |
| GB10 (DGX Spark) | GB10B | — | everything | offline wiring only |

Notes:

- Two boot paths exist. Both request `nvidia/gb202/gsp/bootloader-580.bin` on
  GB20x (`bootloader_load`). The default `ga10x_gsp=1` path also requests
  `fmc-580.bin` in its FSP boot step, boots the 580 `gsp_ga10x.bin` through the
  ga10x runtime and does not read `gsp_abi` (the report logs `gsp_abi is for
  gsp_bringup's path, not this one`). The `ga10x_gsp=0` (`gsp_bringup`) attempt
  stopped with `-ENOENT` on the bootloader with only the 580 image set staged;
  after the FSP/FMC set was staged it has what it asks for, and it was not
  exercised further. Report #1242 records both paths.
- The 5070 Ti runs unbound the card from the stock driver through the sysfs
  `unbind` and removed the stock `nvidia`, `nvidia_drm`, `nvidia_modeset` and
  `nvidia_uvm` modules before loading `nvidia_rs.ko` with `pci_target`, which
  binds it; the stock driver was restored with `modprobe` afterwards
  ([#1242](https://github.com/nvdriver/nvdriver/pull/1242)). An earlier attempt
  that unloaded the stock stack while `plasmalogin` still held the card
  livelocked `modprobe`, so the runs above stop the login manager and wait
  until `sudo fuser /dev/nvidia* /dev/dri/card0` reports no processes, treating
  a scan error as a stop signal, before unloading
  ([#1243](https://github.com/nvdriver/nvdriver/pull/1243)).
- "Observed" means the listed step completed on physical hardware. It does not
  imply CUDA or display parity with stock; check `docs/PARITY_AND_UNLOCKS.md`.
