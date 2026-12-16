# Field report: two Tesla P40 (GP102) on a consumer Z170 board, bare metal, #545

Status: **CUDA is bit-exact on both cards and two-card teardown is clean, with one unexplained failure**: after one of
32 two-card loads, CUDA enumerated only one of the two GPUs. Written 2026-12-16 against the head of #545,
`fd1cabd454fbdf32edd330425b00465a695d7f99`. This is **not** a report on `master`.

All results are live silicon runs on the machine described, except the offline gate. The runs were scripted and this
report was written with Claude (AI). Corrections are welcome.

## Environment

- **GPU:** 2x Tesla P40 (`10de:1b38`, VBIOS `86.02.23.00.01`), 32 GiB BAR1 each, no display attached.
  - `01:00.0`: CPU slot, Gen3 x16.
  - `08:00.0`: chipset (PCH) slot, Gen3 x4.
- **Host:** ASUS Z170-K, BIOS 3805, Core i5-6400, 45 GiB usable RAM. Bare metal, no VM.
- **OS:** Ubuntu 26.04.1, kernel `7.0.0-48-generic`, gcc 15.2.0, Secure Boot disabled, IOMMU default domain
  `Translated`.
- **Userspace:** 580.178.04 `libcuda`, `libnvidia-ml` and `nvidia-smi`, taken from the extracted installer and used
  through `tools/rmapi_namespace_launcher.py`.
- **Stock baseline:** proprietary 580.196.07, kernel module and userspace.
- **Firmware:** `gp10x.fw`, `gp107-acr.fw`, `gp107-pmu.fw` and `gp107-nvenc.fw` extracted from the 580.178.04
  `nv-kernel.o_binary`, plus the distribution's `linux-firmware` `gp102` images.
- **Load options:** `pci_target=0000:01:00.0,0000:08:00.0 runtime_engines=1 gp107_pmu_runtime_clock_control=0
  driver_version=580.178.04`

Offline gate at this head: `make modules` and `tools/check_kernel_module.py` pass (`largest_stack` 1016), and
`cargo test --workspace --lib` gives 2,786 passed, 0 failed, 173 ignored. The rest of the local validation gate was
not run.

## Getting two 32 GiB BARs mapped on this board

This part is independent of nvdriver. Stock needs it too.

- **"Above 4G Decoding" enabled:** with both cards installed the board did not finish POST and the screen stayed
  black.
- **"Above 4G Decoding" disabled:** the board boots, but the firmware gives the kernel no 64-bit PCI window. BAR1
  cannot be assigned, and stock reports `BAR1 is 0M @ 0x0`.

On this BIOS, `_CRS` of the host bridge takes its 64-bit window from two firmware variables, `M64B` (base) and `M64L`
(length), and drops the window when `M64L` is zero. Both are declared in the `SaSsdt` SSDT. The workaround, with
Above 4G Decoding left **disabled**:

1. Dump and disassemble the board's own tables (`acpidump`, `iasl -d`).
2. In the `SaSsdt` source, rename the two 64-bit fields so that they no longer supply those names, and define
   constants in their place. Raise the table's OEM revision so that the kernel accepts the override:

   ```
   Name (M64B, 0x0000001000000000)   // base: 64 GiB, above the end of RAM on this host
   Name (M64L, 0x0000003000000000)   // length: 192 GiB
   ```

3. Compile it and place it in an uncompressed early cpio as `kernel/firmware/acpi/<name>.aml`, loaded before the
   normal initrd (on GRUB, `GRUB_EARLY_INITRD_LINUX_CUSTOM`).

After a reboot the kernel log shows the window and both BARs:

```
ACPI: Table Upgrade: override [SSDT-SaSsdt- SaSsdt ]
pci_bus 0000:00: root bus resource [mem 0x1000000000-0x3fffffffff window]
pci 0000:01:00.0: BAR 1 [mem 0x1000000000-0x17ffffffff 64bit pref]: assigned
pci 0000:08:00.0: BAR 1 [mem 0x2000000000-0x27ffffffff 64bit pref]: assigned
```

Notes for anyone trying this:

- The table is specific to a board and BIOS version. Build it from your own dump, never from someone else's.
- The window must lie above the end of RAM and inside the CPU's physical address range.
- Test it from a one-time boot entry first, so that a bad table does not block the next boot.
- `pci=nocrs,realloc` is not a substitute here. Both attempts with it left this host unreachable until a hard reset.

## Results

### Bring-up and CUDA

The CUDA check copies a random buffer to each GPU, runs an integer PTX kernel on every GPU before waiting for any of
them, copies the result back and compares it with a CPU result.

| Check | Result |
|---|---|
| `08:00.0` alone, `bringup=0 runtime_engines=0` | `EOPNOTSUPP` on open, as documented; clean unload |
| `08:00.0` alone, runtime | `nvidia-smi` works; CUDA bit-exact |
| Both cards, each alone and both at once | bit-exact, same digest as stock |
| Total memory reported by CUDA, per card | 22,528 MiB (stock: 22,905 MiB) |

The first `cuInit` after a two-card load takes about 19.1 s. Bring-up runs on first open, one card after the other.

### Two-card teardown

The module was loaded with both cards 32 times, and all 32 unloads were clean. Each card was unbound in turn
(`08:00.0` in about 7.3 s, `01:00.0` in about 5.6 s) and `rmmod` returned 0. Every unbind logged
`4c470035 00000001`. There was no `50540001`, "retirement failed", Xid, Oops or warning. Stock loaded afterwards
without a reboot each time it was restored.

### LLM across both cards

`llama-server` (the build shipped with Ollama, CUDA 12 backend) with a Qwen4 GGUF, default layer split over both
cards, `-ngl 99 -c 16384 -np 1`, a 2,154-token prompt and 200 greedy tokens. Two runs on stock, ten on #545
(five loads).

| | Prompt tok/s | Generation tok/s |
|---|---|---|
| Stock 580.196.07 | 984 / 1,074 | 42.9 / 43.6 |
| #545 | 197.6 to 199.5 | 7.03 to 7.04 |

The generated text is identical in all twelve runs. Clock control was off and memory clocks were not measured
independently. The gap is consistent with the P40 memory-clock issue in #1186, but this test does not isolate it.

### `kill -9` during generation

`llama-server` was killed with SIGKILL after 21 streamed tokens, with the model split over both cards.

- Three kills within one load, in five loads: after each of the 15 kills, both GPUs showed 0 % and 0 MiB, and the CUDA
  check passed on both.
- Five loads with one kill each: the unload was clean and the next load passed, 5 of 5.

This is a layer split, so it does not exercise the peer-to-peer tensor-parallel workload in #996.

## Open problem: one GPU missing after a reload

This happened once, on the reload after the first three-kill load. The unload before it was clean. On the next load,
`cuInit` returned 0 after the usual 19.1 s, but `cuDeviceGetCount` returned **1**. Only `01:00.0` was listed, and
`cuDeviceGet(1)` returned 101.

- Both device nodes existed and were presented to the process exactly as in the passing runs.
- `08:00.0` completed bring-up: `gp102 events: on (...) 800 14e0 1000 0`.
- `streaming DMA mask raised to 47 bits` was logged for `01:00.0` but not for `08:00.0`. In a passing run it appears
  for both.
- No Xid or warning was logged. The only error status in the log, `rt UVM cmd=0x4b rmStatus=0x10006`, also appears in
  passing loads.
- The unload after it was clean, and stock then found both cards.

| Sequence | Reloads that found both GPUs |
|---|---|
| Plain load/unload cycles | 10 of 10 |
| One kill, unload, reload | 5 of 5 |
| Benchmark and three kills in one load, unload, reload | 4 of 5 |

The cause is unknown. The exact sequence was repeated four times and did not reproduce it, so one occurrence in 32 loads
does not show that the kills are involved. The repeats recorded the ioctls of the reload check, so captures of four
passing runs exist, but none of the failure. It was not checked whether a second
process in the same load would have found both GPUs.

## Where the first-open and unload time goes

The first open takes about 9.5 s per card. Counting `nv_rs_pci_read32` and `nv_rs_pci_write32` with the ftrace function
profiler, one card at a time, shows that most of it is uncached 4-byte PRAMIN access:

- **First open:** before bring-up writes anything substantial, about 4.54 million reads (17.3 MiB) are made at a steady
  rate. This matches `read_snapshot` in `src/nvidia/kernel/gp107_firmware.rs`, which saves the VRAM range that the
  runtime is about to use. The whole open makes 6.96 million reads.
- **Unbind:** 4.54 million writes, then 4.54 million reads. This matches `restore_acr_transaction` writing the saved
  range back and checking it.
- A read took about 1.2 to 1.3 us in the profile, which includes the profiler's own overhead. From the unprofiled kernel
  log, the initial read phase takes about 5 s on the x16 card and 6 to 7 s on the x4 card.

The functions were identified by reading the code and matching the counts, not by tracing them directly.

## Not tested

Peer-to-peer copies, tensor-parallel workloads, NVENC/NVDEC, a near-full VRAM fill, long runs, clock control, and
`master`.
