# Field report: GeForce GTX 1650 (TU117, 4 GiB, 256 MiB BAR1) in a VFIO guest, Ubuntu 24.04 kernel 6.8: GSP-RM `580.178.04` and `580.196.07`, nvdriver vs stock on the same VM

Status: **observed on physical silicon, 2026-12-13/14.** The main results are on bare `master` `c27a1d48` with no PRs stacked. The #932 A/B section uses that PR's head and base, as stated there.

Every result below is from the same card in the same VM, with nvdriver and the stock open kernel module run one after the other on both GSP-RM releases. `[O]` = observed on this hardware, `[A]` = derived from source or arithmetic, not measured. `F-0xx` are my local reference numbers, kept so follow-up comments can point back here.

Redacted: hostnames, user names, LAN addresses, local paths, GPU UUID, filesystem UUIDs, kernel pointers.

### GPU, PCI ID, VBIOS & VRAM
GeForce GTX 1650 (TU117, `10de:1f82`, subsystem `19da:1556`, rev a1), 4 GiB GDDR5, VBIOS `90.17.2A.00.7E`, `PMC_BOOT_0 167000a1`, GSP debug fuse 1 (prod). BAR0 16 MiB, **BAR1 256 MiB** (largest size the card offers: 64/128/256 MiB), BAR3 32 MiB. PCIe Gen3 x16 in the guest.

### Test environment
- A VFIO VM on an i7-6700 host: Proxmox VE 9.3, host kernel 7.0.14-pve, `intel_iommu=on iommu=pt`. GPU and its HDA function alone in their IOMMU group, bound to `vfio-pci` from host boot. The host never loaded `nvidia.ko` after the cold power-on that preceded the first nvdriver run.
- Guest: q35, OVMF (Secure Boot off), 4 vCPU, 8 GiB, `hostpci ... pcie=1,rombar=0`, emulated VGA as the boot display (no monitor on the GPU, headless).
- The card advertises FLR; the host's `reset_method` is `flr bus`.
- nvdriver reports `ga10x: sysinfo (hypervisor, passthru, ...) 3 1 ...` (detected automatically).

### Distro, kernel, rustc, stock userspace & nvdriver commit
- Guest: Ubuntu 24.04, kernel `6.8.0-155-generic`, gcc 13.3.0, rustc 1.100.0 (from `rust-toolchain.toml`).
- nvdriver: bare `master` **`c27a1d48`** (2026-12-13), no PRs stacked. Results are directly comparable on master.
  - `nvidia_rs.ko` sha256 `2725b6590c250b7954718230489cc73948f74a739f72d8dde9e65cd801e45ec9` (srcversion `1293257DC2687D17370FE09`). The same `.ko` was used for both GSP-RM releases.
  - Clean build: the build tree is at `c27a1d48` with no tracked source changes. The only modified tracked files are the `reports/*.json`/`*.log` outputs that `make modules` and the validation tools rewrite.
- GSP-RM firmware: `gsp_tu10x.bin` from the NVIDIA `.run` files.
  - 580.178.04: sha256 `369602eb3c63a398c0532052317938389a3d29e0f5660179dd15b47cda177df2`.
  - 580.196.07: sha256 `92dcc3062da0f452cddbeba97cab1ab89f4b8aec90a5df704d5fdea73665aab9`.
- Userspace: NVIDIA `.run` 580.178.04, later 580.196.07 (CUDA 13.0). Installed with `./install.sh`, so plain `nvidia-smi` works without the launcher.
- Stock baseline: NVIDIA **open** kernel modules 580.178.04 and 580.196.07, same VM, same card, same tools.
- Run order: nvdriver 580.178.04, then stock 580.178.04, then nvdriver 580.196.07, then stock 580.196.07, then extra nvdriver tests on 580.196.07.
- `origin/master` has since moved on (`ed464737` at the time of writing). None of the new commits changes the paths behind the findings below (ga10x BAR1/USERD placement, alloc-time zeroing under the RM lock, GSP-path Xid printing, FB reservation): `cb9e2f66` is GV100 HBM work and adds one short `nv_rs_rmapi_lock` hold on GPU remove, and `ed464737` (#1513) prints Xids for GV100's own PGRAPH path. I have **not** re-run the silicon tests on them.

### Milestones reached
- [x] Offline gate: `sh tools/validate_all.sh --offline`. Result: 55 PASS, 4 optional SKIP, `tests passed 2630 failed 0`. The first run had 4 FAILs from my build environment, and those passed on rerun.
- [x] Module loads and binds the GPU (`pci_target=0000:01:00.0`).
- [x] First-open bring-up completes on a card with no GSP boot since power-on.
- [x] `nvidia-smi` and live telemetry (hwmon, `nvidia-smi -q`).
- [x] `cuInit(0)` / CUDA parity suite and `ga10x_cuda_smoke` pass.
- [x] Clean unbind + `rmmod` (`booter-unload` result 0, WPR2 hi 0) every time; stock module loads afterwards.

### Bring-up (cold, 580.178.04; 580.196.07 identical apart from the noted values) `[O]`
```
ga10x: PMC_BOOT_0, GFW boot, WPR2 hi, GSP debug fuse 167000a1 3ff 0 1
ga10x: fwsec-frts (halted, mbox0, mbox1, falcon) 1 0 0 110000
ga10x: fwsec-frts: result, error, WPR2 lo, hi 0 0 ffe000 ffee00
ga10x: booter-load (halted, mbox0, mbox1, falcon) 1 0 0 840000
ga10x: GSP-RM up: ms after booter-load, result 459 0 0 0          (warm reloads, both releases: 4aa-4e4)
ga10x: BAR1 check: window->BAR1, BAR1->window (want 6a102b1a, 51de0ba1) 6a102b1a 51de0ba1 0 0
ga10x: heap split: user video memory from, to, kernel-side from, to 4000000 f3e6ffff 1000000 4000000
ga10x: BAR1 window: VRAM 1:1 (bytes, PD1, PD0, root) 10000000 3ffe000 3ffd000 f7434000
...
ga10x: booter-unload: result, WPR2 lo, hi 0 1ffffe00 0 0
```
- 580.196.07 logs `GSP-RM release (580.196.07 = 1, ...) 1` and WPR2 ELF base `fe0e0000` (178.04: `fe0f0000`). #771 (TU102) also reports 580.196.07 working on Turing.
- Timing: insmod 0.07 s, first open plus checks 1.6 s, unbind 0.24 s, rmmod 0.05 s.

### Parity table: nvdriver vs stock, both GSP-RM releases `[O]`

| | nvdriver 580.178.04 | nvdriver 580.196.07 | stock 580.178.04 | stock 580.196.07 |
|---|---|---|---|---|
| CUDA parity suite | PASS | PASS | PASS | PASS |
| parity JSON vs stock (same release) | 104/106 fields equal, **25/25 digests equal**; diffs: `total_mem` (F-017), `pageable_memory_access` (F-016) | same: 104/106, 25/25 | – | – |
| NVENC/NVDEC bitstream h264 + hevc | PASS | PASS | PASS | PASS |
| NVENC: 4 `h264_nvenc` started at once | 1–3 of 4 OK (F-007) | 1/4 | 4/4 | 4/4 |
| NVENC: 12 started in one batch | 6–7/12 (F-007) | 7/12, 6/12 | 8/12 (GeForce session cap, F-015) | 8/12 |
| single encoder + 100 MiB CUDA filler (F-007 E2) | FAIL | FAIL | OK | OK |
| `cuMemAlloc` 3 GiB, fresh VRAM (F-009) | 44 s | 44.2 s | 52.9 ms | 52.9 ms |
| 3rd/4th `cuCtxCreate` in one process (F-010) | rc=1 | rc=1 | OK | OK |
| soak-fault lifecycle (5 rounds) / rc-recovery / mt-stress | PASS | PASS | PASS | PASS |
| `NVRM: Xid` lines for the 2 injected MMU faults (F-013) | 0 | 0 | 2 | 2 |
| `total_mem` / NVML FB reserved (F-017) | 4024893440 / 258 MiB | same | 3895132160 / 382 MiB | same |
| idle P8 | not logged | 7.39–7.68 W from a fresh boot (30 min); 7.4–7.6 W after a workload | 7.6 W (persistence on) | 7.6 W (persistence on) |

Every nvdriver-vs-stock difference above is the same on both GSP-RM releases, and stock 178.04 vs stock 196.07 is identical on every row.

### What works `[O]`
- **Cold bring-up and teardown.** No GSP boot since power-on (only OVMF had run the card's GOP), VBIOS `90.17.2A`: booter-load `1 0 0 840000` and the BAR1 check pass. No #1252-style `mbox0 = 0xb`.
- **Warm reloads.** 10/10 with `tools/dev_reload.sh`, 5.5–5.8 s each. Every reload shows `booter-unload 0 ... 0`, and parity passes with identical digests each time.
- **No leak trend** over 6 reloads plus parity runs: Slab, SUnreclaim, Vmalloc and Percpu show no trend (Slab moves between −704 and +328 kB around its baseline).
- **Guest lifecycle.** Guest reboots and a VM stop/start with `install.sh` autoload. Every boot I logged shows WPR2 hi 0 at attach and GSP-RM up in 0x455–0x476 ms.
- **Hard stop** (`qm stop` with GSP-RM up and `cuda-mt-stress-parity` running) is recovered by the vfio FLR.
  - Host log: `vfio-pci ... resetting ... reset done`, no AER/DMAR, link back at 8GT/s x16.
  - Next start: `GFW boot 3ff, WPR2 hi 0`, GSP-RM up 0x4a1 ms, parity and smoke PASS.
- **Abrupt client death with a dangling `REGISTER_FD` (#1227 scenario).** 5× `_exit(0)` and 5× SIGSEGV with in-flight async work.
  - A fresh-process ctx, alloc, memset and sync after each set: rc 0.
  - No `RC triggered` / MMU fault in the guest. (I didn't save the host log for this test.)
  - Parity and smoke PASS afterwards.
- **CUDA.** All core digests match stock. `ga10x_cuda_smoke` passes (UVM, graphs, VMM, 2 processes). The golden context is built lazily on the first context.
- **Media.** First TU117 NVENC/NVDEC result I know of: the bitstream parity tool passes H.264 and HEVC encode+decode. ffmpeg lists `h264_nvenc`, `hevc_nvenc` and `av1_nvenc`, exactly as stock does; I did not try AV1 on this NVENC generation.
- **Telemetry.** `nvidia-smi`, `nvidia-smi -q` and hwmon work. Idle settles to P8 300/405 MHz, about 7.5 W, within 1–2 min of load (right after load: P0 1485 MHz, 15–20 W). Stock in the same VM with persistence mode shows P8 7.6 W.
- **`unlock_nvenc_sessions` (#1059) on a non-Ada card.** Staggered 12/12 sessions succeed, while stock stops at 8 (`incompatible client key (21)` from the 9th). This is the intended difference, not a bug (F-015).

### What fails

**F-007 / F-010: CPU maps of vidmem above the 256 MiB BAR1 identity window are refused (`RM_MAP_MEMORY` 0x1f). Same class as #562 and #1163; new trigger: NVENC.** `[O]`
- Two `cuCtxCreate` in one process work. The 3rd and 4th fail with rc=1 after `rt RM_MAP_MEMORY ... status=0x1f` (F-010, the #562 symptom).
- Several `h264_nvenc` sessions started at the same instant: between 1 and 3 of 4 fail, varying per run, with `InitializeEncoder failed: generic error (20)`. Pairs, serial and staggered starts all pass.
- It is not a race. A **single** encoder fails deterministically while another process holds a 100 MiB `cuMemAlloc`:

| filler MiB | single `h264_nvenc` | highest NVENC USERD offset | USERD ≥ 0x10000000 | `RM_MAP_MEMORY` 0x1f |
|---|---|---|---|---|
| 0 | 3/3 OK | 0x0ac10000 | 0 | 0 |
| 50 | 3/3 OK | 0x0de10000 | 0 | 0 |
| 100 | 3/3 FAIL (`InitializeEncoder ... (20)`) | 0x11000000 | 1 | 1 |
| 150–250 | 3/3 FAIL earlier, at ffmpeg's `cuCtxCreate` | – | 0 | 1 (2 MiB context buffer, the #562 path) |

- Stock on the same VM passes all filler sizes on both releases, up to 2.5 GiB on 178.04.
- A local debug build adds two `pr_info`s in `nv_rs_rmapi_os_map_video` (not a proposed change).
  - Over a filler sweep plus 3× N=4 runs, it logged **47 successful maps, all below 0x10000000, and 10 refusals**.
  - Each refusal matches one `rt ... 0x1f` line, and every refused offset is ≥ 0x10000000.
  - The refused objects are NVENC channel USERD maps (len 0x200) and a 2 MiB vidmem map during `cuCtxCreate`.
- Refusing check `[O]` + source: `validate_bar1_map` (`src/nvidia/src/rmapi/alloc_registry.rs:3156`), called from `nv_rs_rmapi_os_map_video` (`kernel-open/nvidia/rmapi_node.c:7443`), returns `NV_RS_STATUS_INVALID_ARGUMENT`.
- Why NVENC hits it `[A]`:
  - The user heap starts at 0x4000000, so only 192 MiB of it is CPU-mappable.
  - Placement is first-fit bottom-up.
  - One ffmpeg+NVENC process already uses about 110 MiB of that before it allocates its USERDs.
- Dynamic BAR1 (#1272) is GV100-only today (`init_dynamic_bar1` requires `VoltaGv100`), so on Turing everything above the 256 MiB window stays unmappable.
- Effect in a 30-min mixed soak (3 concurrent processes, 580.178.04): encode failed 2/205, mt 10/191, parity 44/207, with 28× map 0x1f. No BUG, no hang.
- Stock, same 30-min soak `[O]` (580.196.07): encode 0/300 failed, mt 0/539, parity 26/616, no map refusals. Stock gets through about 2.4× the iterations in the same 30 minutes, mostly because nvdriver's fresh allocations are slow (F-009).
  - The parity failures under concurrent load are partly a race in the test itself: `meminfo_64m_ok` (`tools/cuda_parity_suite.c:813`) needs free memory to drop by at least 64 MiB across its own allocation, which fails when another process frees memory in between. A capture run with every parity JSON kept (40 parity runs under the same NVENC + mt-stress load) gives:
    - stock: 1/40 failed, `meminfo_64m_ok` only.
    - nvdriver: 10/40 failed. 8 are the same `meminfo_64m_ok` race; its window is much wider here because a 64 MiB fresh alloc takes about 10 ms instead of 0.1 ms. The other 2 match F-007: once the suite's own `cuCtxCreate` fails with status 1, and once its multi-process sub-test fails (`mp_ok: false`). The kernel log shows 10 `RM_MAP_MEMORY` 0x1f refusals during the run.

**F-009: fresh `cuMemAlloc` about 14 s/GiB (≈0.07 GiB/s); stock about 50 ms for 3 GiB. Known as #839.** `[O]`

| size | nvdriver 580.196.07 alloc | stock 580.196.07 alloc | nvdriver memset | stock memset |
|---|---:|---:|---:|---:|
| 64 MiB | 10 ms | 0.1 ms | 0.6 ms | 0.6 ms |
| 256 MiB | 1.78 s | 0.1 ms | 2.4 ms | 2.8 ms |
| 512 MiB | 5.64 s | 0.1 ms | 4.7 ms | 6.8 ms |
| 1 GiB | 13.3 s | 0.1 ms | 9.2 ms | 13.6 ms |
| 2 GiB | 28.7 s | 26.6 ms | 23.1 ms | 18.3 ms |
| 3 GiB | 44.2 s | 52.9 ms | 32.3 ms | 27.4 ms |

On 580.178.04, allocations of 512 MiB and up are within 1.4 % of these on both drivers. The small allocations and the memsets vary more between runs.

**F-021: the global RM API lock is held for the whole slow alloc, so every other client on the GPU stalls (the #1498 mechanism, single GPU).** `[O]`
- While one process runs `cuMemAlloc(3 GiB)` (44.2 s):
  - `cuCtxCreate` in a fresh process takes **39.5 s**, against 204 ms at baseline.
  - `nvidia-smi` takes **38.6 s**, against 35 ms at baseline.
  - All three return together at t=44.6 s.
- With stock, the same alloc takes 53 ms. I didn't run the parallel test on stock.
- No `hung_task` here, because the stall stays below 120 s.
- Where it is held (`c27a1d48`): `nv_rs_rmapi_ioctl` takes `nv_rs_rmapi_lock` at `rmapi_node.c:9204` and releases it at `:9247`. In between, `RM_ALLOC` of the vidmem object zeroes every granted extent synchronously (`gpu.rs:8179-8199`, before the handle is published). Above the 256 MiB BAR1 window that zeroing is `nv_rs_pci_bar0_fill32` (`pci_adapter.c:1884`), one uncached 4-byte store at a time, about 66 MiB/s. `cond_resched()` in the loop yields the CPU but not the lock.
- With #932's CE scrubber the hold becomes short enough not to matter; see the next section.

**#932 (CE scrubber) A/B on this card.** `[O]` PR head `cf08d0e` against its base `28e7f956`, 580.196.07 userspace and GSP-RM (only the 580.196.07 firmware is installed, so `driver_version=auto` falls back to it), loaded with `tools/dev_reload.sh`. The scrubber comes up on the first VRAM allocation with the Turing copy class:
```
ga10x: CE scrubber active (engine, class, chid, token) b c5b5 8 80008
```
Order base, PR, PR, base, with the module reloaded between legs. `cuMemAlloc` is a fresh allocation, freed between sizes, 3 runs per leg:

| cuMemAlloc | stock 580.196.07 | base `28e7f956` | #932 `cf08d0e` |
|---|---:|---:|---:|
| 64 MiB | 0.1 ms | 8.9–10.3 ms | 1.3–1.7 ms |
| 256 MiB | 0.1 ms | 1.04–1.11 s | 5.1–6.6 ms |
| 1 GiB | 0.1 ms | 12.5–12.9 s | 19.9–25.9 ms |
| 2 GiB | 26.6 ms | 27.9–28.1 s | 39.8–51.7 ms |
| 3 GiB | 52.9 ms | 43.2–43.4 s | 59.7–59.8 ms |

- About 20 ms/GiB with the PR. At 3 GiB that is within 15 % of stock.
- Zero checks pass on all four legs:
  - Same process: for 256 MiB, 1 GiB and 2 GiB, fill with 0xA5 and read back, free, allocate the same size again, and read into a host buffer prefilled with 0x5A. 0 non-zero bytes.
  - Cross process: one process fills 1 GiB with 0xC3 and exits without freeing; the next allocates 1 GiB and reads it back. 0 non-zero bytes, 0 marker bytes.
- Lock stall, same parallel test as above: A's 3 GiB alloc takes 77 ms instead of 43.4 s, B's `cuCtxCreate` 152–156 ms instead of 38.7 s, and `nvidia-smi` returns at once.
- CUDA parity and smoke pass on every leg. No Xid, MMU fault, `BUG:` or `WARNING:` in the guest log.

**F-013: no stock-format `NVRM: Xid` line on the GSP path.** `[O]`
- The soak and rc-recovery tools inject an MMU fault (Xid 31). Stock logs:
  ```
  NVRM: Xid (PCI:0000:01:00): 31, pid=..., name=cuda-soak-fault, channel 0x0000000a, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC1 GPCCLIENT_T1_0 faulted @ 0xde_adbe0000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_WRITE
  ```
- nvdriver logs only:
  ```
  ga10x: GSP-RM: MMU fault queued 0 0 0 0
  ga10x: GSP-RM: RC triggered (engine, chid, type, fault address) 1 8 1f deadbe0000
  ```
- Recovery works on both drivers. But anything that alerts on `NVRM: Xid` (journal rules, DCGM, `nvidia-bug-report`) does not see GPU faults.
- The older Xid helper `nv_rs_rmapi_handle_rc_fault()` (its format differs from stock's) (`rmapi_node.c:10850` on `1f37320d`) has no callers.
- Related: #1513 (merged) adds Xid lines for GV100's own PGRAPH path only, and #659 proposes deleting the old helper as dead code.
- A local fix tested on this card `[O]`: sending `RmLogonRC = 1` in the GSP registry (stock sends it; `/proc/driver/nvidia/params` already claims it) makes GSP-RM send its `EVENT_OS_ERROR_LOG`, and printing that gives stock's exact line, with pid and process name, once per fault:
  ```
  NVRM: Xid (PCI:0000:01:00): 31, pid=..., name=cuda-soak-fault, channel 0x00000008, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC1 GPCCLIENT_T1_0 faulted @ 0xde_adbe0000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_WRITE
  ```

**F-017: nvdriver exposes 123.75 MiB more VRAM than stock on Turing.** `[O]` numbers, `[A]` cause.
- `total_mem`: nvdriver 4024893440, stock 3895132160.
- NVML FB reserved: 258 MiB on nvdriver, 382 MiB on stock.
- `tools/probe_fb_stats.py` under stock shows a 172.25 MiB driver carve at the top of the region, against nvdriver's 48.5 MiB kernel pool at the bottom.
- Likely cause `[A]`: stock CPU-RM adds 120 MiB of GR-context reserve on chips without ctx-buf-in-PMA (pre-GA100, `memmgrGetMaxContextSize_GV100`).
  - Upstream's `fb_heap_gmc::reserved_heap` model gives 51.31 MiB (`0x3350000`) for this card's region. Adding the 120 MiB (`0x7800000`) gives 171.31 MiB (`0xab50000`), against stock's observed 172.25 MiB carve (`0xac40000`).
  - The remaining 0.94 MiB (`0xF0000`) is Turing-specific: 64 KiB instead of 128 KiB big-page PTEs (`0x3d000`), the priv access map (`0x80000`, size assumed), 64 KiB rounding (`0x3000`) and CPU-RM reserved memory (`0x30000`).
  - With those terms, a model of the 580.178.04 sources reproduces stock's `total_mem` to the byte on this card and on the RTX 2060 from #436.
  - The gap to nvdriver is then 172.25 − 48.5 = 123.75 MiB.
- #1418 (open) brings the GMCAPI 615 reserved heap to stock's layout (64 KiB big pages, the user register access map), which is the AD10x path. `[A]` On the 580 path that Turing uses there is no stock-heap model (`pma_total()` is 0), so it doesn't change this card.

### Minor findings (report only)
- **Idle power is at stock level** `[O]`: after a 5-minute NVENC + CUDA soak, nvdriver drops to P8 within 10 s, reads 7.6–8.0 W for the first few minutes and then 7.4–7.6 W (memory clock 405 MHz), the same as a fresh boot and stock. Two earlier 10.6 W P8 readings right after the full suite did not reproduce.
- **F-002.** hwmon `power1_average` reads exactly `1000000` (1 W) before the first RUSD power sample (`RUSD shadow refresh ... avg power ts lo 0`). It should probably be `-ENODATA` until a sample exists (cf. #231, #484). Values are correct after that.
- **F-018.** `ga10x_gsp_rm=615` on TU117 is refused cleanly before anything touches the card (`gmc: a GMCAPI driver profile is for AD10x only (PMC_BOOT_0) 167000a1`), and the next boot has WPR2 hi 0.
  - But the module still loads and binds, and the refusal is logged again on every open (5× in about 1 s).
  - The load-time line only says the 615 firmware is not installed.
  - Suggestion: refuse at probe, or log once with "not supported on this GPU".
- **F-019.** A manual Stage 3b `insmod` after `install.sh` races with autoload.
  - `install.sh` writes `alias char-major-195-* nvidia_rs`, and `nvdriver-devnodes` bind-mounts `/dev/nvidia*`.
  - After `rmmod`, any `/dev/nvidia*` open, even `nvidia-smi --version`, modprobes `nvidia_rs` again with the default options. The next `insmod ... driver_version=X` then fails with `File exists`, and the test silently runs on default parameters. Two of my runs were invalid because of this.
  - Workaround: a temporary `install nvidia_rs /bin/false` in modprobe.d (insmod is unaffected), then check `/sys/module/nvidia_rs/parameters` after insmod.
  - Could be a note in `GPU_BRINGUP_GUIDE.md` or `dev_reload.sh`.
- **F-011.** `tools/vm/run_guest.py` hides launch failures. With qemu missing, or `sudo -n -u <user> -g kvm` refused by stock Ubuntu sudoers, the gate prints only `expected one MSI and one INTx result` / `guest_results: []`. The sudo half is item 4 of #79; the missing-stderr half is new.
- Already known, listed only for completeness:
  - `gsp_ga10x.bin` label on Turing (#436/#799).
  - `RM_CONTROL 0x20800146 -> 0x63` at teardown (#436).
  - `pageable_memory_access` 0 vs 1 (#436/#1136).

### Checked and identical to stock `[O]`
- ACPI `_DSM: Argument #4 type mismatch` warning on first open (QEMU q35 root port): stock prints the same line.
- After an ILLEGAL_ADDRESS fault, `cuCtxCreate` in the same process returns 700 and a fresh process works. Stock behaves the same (sticky error).
- CUDA attribute sweep `[O]` (`cuDeviceGetAttribute` 1..200, 580.196.07, same VM): only two attributes differ from stock, the same two as #1305 on AD102.
  - 88 `PAGEABLE_MEMORY_ACCESS`: stock 1, nvdriver 0 (no HMM).
  - 113 `READ_ONLY_HOST_REGISTER_SUPPORTED`: stock 0, nvdriver 1. Stock rejects `cuMemHostRegister(..., CU_MEMHOSTREGISTER_READ_ONLY)` with 801 (not supported), as its attribute says. On nvdriver the call succeeds, H2D copies from the buffer are correct, and the read-only flag is honoured: with `READ_ONLY|DEVICEMAP`, `cuMemsetD8` and `cuMemcpyDtoD` into the device alias both return 1 and the host bytes stay unchanged, while the same writes land with `DEVICEMAP` alone. So it's a working feature that stock doesn't offer in this VM, not an over-report. (Enforcement seen at the API level; I did not test a kernel storing through the pointer.)

### Performance
`tools/perf_bench.py` from the repo plus ffmpeg NVENC/NVDEC. 580.196.07 userspace on both; same VM, binaries and card. Median of 3 runs per driver. The two drivers ran about 90 minutes apart, not interleaved, so treat differences under about 3 % as noise.

| | nvdriver `c27a1d48` | stock 580.196.07 | nvdriver / stock |
|---|---:|---:|---:|
| D2D bandwidth | 110.8 GB/s | 111.3 GB/s | 1.00 |
| STREAM triad | 109.9 GB/s | 110.8 GB/s | 0.99 |
| H2D / D2H | 12.4 / 12.3 GB/s | 12.4 / 12.7 GB/s | 1.00 / 0.97 |
| FP32 GEMM | 0.83 TFLOPS | 0.86 TFLOPS | 0.97 |
| FP16 GEMM | 0.36 TFLOPS | 0.37 TFLOPS | 0.97 |
| eager launch | 7.09 µs | 6.64 µs | 1.07 (slower) |
| CUDA graph, 50 ops | 51.4 µs | 46.7 µs | 1.10 (slower) |
| LayerNorm+GELU | 17.79 ms | 17.76 ms | 1.00 |
| transformer fwd+bwd | 1868 ms | 1877 ms | 1.00 |
| NVDEC 1200×1080p h264 | 1.68 s | 1.91 s | |
| NVENC h264 p4, 1200×1080p | 3.35 s | 4.67 s | |
| NVENC hevc p4, 1200×1080p | 2.80 s | 4.18 s | |

- Memory bandwidth and the transformer/LayerNorm workloads are at parity.
- Launch latency is 7–10 % higher on nvdriver. For the CUDA graph the run ranges don't overlap (50.6–51.9 vs 46.0–47.3 µs); for eager launch they overlap slightly.
- FP32 GEMM (−3.5 %) and D2H (−3 %) are just past my 3 % noise line. I wouldn't read anything into them without an interleaved run.
- The NVENC rows are **not** a faster encoder. ffmpeg's `-benchmark` shows the same user time on both (about 3.3 s), but stock spends about 1.5 s in the kernel against 0.2 s on nvdriver (h264 medians: `stime` 1.57 vs 0.22 s), which is the whole gap. Frames come from `testsrc2` on the CPU, so this is the upload path in a VFIO guest, not the NVENC engine. I haven't looked into where stock spends that time.
- NVDEC is 12 % quicker on nvdriver, with the same user and system time on both. I have no explanation for that one, so it's only a number.

### Suggested support-matrix update (for the maintainers to decide)
The "GeForce GTX 16 Series" row of the README support matrix still rates Core 50% and CUDA 50%, based only on the GTX 1660 SUPER (TU116, PR #845), with a note that the guest CUDA math libraries were unavailable there. The RTX 20 row got 75%/75% for one live GSP-RM boot (RTX 2060, #436) plus 25/25 CUDA parity digests matching stock 580.178.04.

This report meets the same bar on TU117:
- live GSP-RM boot on both 580.178.04 and 580.196.07, including from a cold card;
- 25/25 CUDA parity digests matching stock on the same card and VM, for both releases;
- warm reloads and hard-stop recovery;
- NVENC/NVDEC bitstream parity;
- soak and fault recovery.

#637 (bare-metal GTX 1650, bit-exact CUDA) is a second TU117 data point.

A possible edit:
- Core 50% → 75%: "Verified live GSP-RM 580.178.04/580.196.07 boot on GTX 1650 (TU117, #637 and this report)".
- CUDA 50% → 75%: "25/25 CUDA Parity Suite digests matching stock 580.178.04 and 580.196.07 on GTX 1650 (TU117, this report)".
- Add "*1650 verified*" to the series name cell.
- Graphics and Display stay as they are. This was a headless VFIO guest with no monitor on the GPU, so I tested neither.

Caveat for the laptop and MX parts: `MX450`/`MX550` and the TU117M laptop GPUs may be affected by the open #1252 (cold `booter-load` halts with `mbox0 = 0xb`, reported on TU117M/TU116/TU106M). This report says nothing about them, so a "Desktop & Laptop" claim has to rest on other reports.

This PR does not change the matrix itself.

### Related work
- #637 (same chip, bare metal, gdevenyi): this adds VFIO, a same-VM stock baseline, 580.196.07, and media results.
  On idle power: the re-tests there read P0 at about 36 W. Here the card is at P0 (15–20 W) right after load and then
  settles to P8 300/405 MHz, about 7.5 W, within 1–2 minutes, the same as stock with persistence mode. If those 36 W
  readings were taken right after load, a re-read after a few minutes idle may differ. This is a hint only; I haven't
  measured bare metal.
- gdevenyi also re-tests open PRs on a bare-metal TU117 (#1188, #1227, #1309, #1450, #1510). Their #1188 numbers match mine: about 3,839 MiB `cuDeviceTotalMem` with a 48 MiB kernel pool. This report adds the VFIO side, NVENC/NVDEC, the #932 scrubber A/B and a same-VM stock baseline.
- NVENC init failures were also seen on GB203 with a 256 MiB BAR1 (#895), but with GSP-RM MMU faults rather than refused `RM_MAP_MEMORY` maps, and that case was fixed by other PRs there. F-007 here has no MMU fault.
- #1136 (GB202) already reports `pageable_memory_access` 0 vs stock 1.
- #562 / #1163: F-007/F-010. #839 / #932 / #1264: F-009. #1498: F-021. #1188: F-017. #1510 / #1485: shutdown path (reboot A/B in a comment on #1510). #1252: this desktop card boots cold where the TU117M there halts. #1059: F-015.

### Limitations
- VFIO only. Not tested: bare-metal warm reboot, display/modeset (no monitor), Vulkan/graphics, non-root CUDA, containers, suspend/resume, multi-GPU.
- Each NVENC concurrency case is a small number of runs (3–10); the E2 filler sweep is 3 trials per size.
- GMCAPI 615/620 profiles do not apply to Turing (F-018).

### Raw data
Sanitized run folders (dmesg/journal from module load, parity JSONs, alloc and lock-stall JSONs, the serial reboot logs, the F-007 debug diff, and the small probe scripts) are available on request.
