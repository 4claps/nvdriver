# Field report: single GeForce RTX 4090 (AD102), Linux 7.3.6: Wave 19 R13.2 zero-load paired parity vs. Stock `620.85.02`, cold-boot default, and `6/6` dual-display verification

Status: **observed on physical silicon, 2026-12-14.** This is field evidence measured on the stacked Wave 19 R13.2 integration tree (`feat/wave13-r13-perf` @ `bdc95f85`), **not** on bare `origin/master` alone (bare `master` does not reproduce these numbers until the remaining open prerequisite PRs and Wave 19 R13.2 follow-up PRs below land). This report supersedes the earlier single-sample Wave 13 R9 baseline ([`docs/FIELD-REPORT-rtx-4090-ad102-620-parity.md`](FIELD-REPORT-rtx-4090-ad102-620-parity.md)) with a **fresh-boot, zero-load, 3×-per-arm same-session paired** comparison against Stock `620.85.02` (`Run 097`).

- **Zero-Load Paired Compute, Vulkan & Media (`Run 097`):** Fresh cold boot straight into `nvidia_rs` Wave 19 R13.2 (`bdc95f85`, `unlock_ada_tensor=0`, `gsp_abi=620`, `fbdev=0`), followed by a symmetric same-session paired swap to Stock `620.85.02` (`unlock_ada_tensor=0` / no `gpu_unlock`, `fbdev=0`), enforcing `0` compile processes, `1m load <= 0.35`, and **no** `drop_caches=3` before every sample:
  - **Paired 61-Metric Scorecard (`3×` median R13.2 vs. `3×` median Paired Stock `620.85.02`):** **`45 / 61 >= 100%`** (`73.8%`; per-sample hits `[44, 49, 42]`, `45` strictly faster, `0` ties, `16` slower), **`52 / 61 >= 98%`** (`85.2%`), **`9` metrics `> 2%` slower**; **geometric mean `127.69%`** of Paired Stock (**`131.32%`** excluding 2 zero-ioctl userspace `libcuda.so` create/destroy loops), **median ratio `101.53%`**.
  - **Cross-Reference vs. Archived `Run 083` Stock & R12.1 (`Run 091`):** Against the archived `Run 083` Stock baseline, R13.2 scores **`52 / 61 >= 100%`** (`132.96%` geomean, `110.00%` median — matching standalone quiet `Run 095`), while Paired Stock `620.85.02` itself scores **`49 / 61 >= 100%`** against `083` Stock (confirming same-session pairing removes cross-boot drift). Directly against R12.1 (`Run 091`), R13.2 is **`38` faster / `2` ties / `21` slower** (`40 / 61 >= 100%`, `100.57%` median ratio).
  - **Subsystem Clean Sweeps vs. Paired Stock:** **`8/8`** Vulkan + NVENC + NVDEC, **`6/6`** UVM / Managed Memory (`managed_gpu_touch 184.40%`, `managed_cpu_full_write 167.51%`), **`11/11`** Alloc / HostReg / Context Lifecycle (`memalloc_64m 48.2×`, `memalloc_1g 30.1×`, `memalloc_4k 4.01×`, `memfree_4k 2.19×`, `ctx_create 157.33%`, `ctx_churn_50 149.45%`, `hostalloc_64m 104.47%`), and **`6/6`** small pinned H2D/D2H latencies (`4 B`–`64 KiB`).
  - **4-Profile Kernel Ioctl Total (`ioctl_time.so`):** **`2,239.393 ms`** vs. **`3,169.448 ms`** Paired Stock (**`-930.055 ms`**, **`-29.34%`**, `70.66%` of Stock time / **`1.415×` faster** across `12,243` vs. `12,251` calls), beating Stock on all four profiles (`vk_full 1.624×`, `api_bench 1.452×`, `ctx_churn3 1.427×`, `bench_quick 1.144×`).
- **Cold-Boot Default, DRM Refcount Fix & `6/6` Live Dual-Display Verification:** Cold-booted directly onto `nvidia_rs.ko` + `nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko` (`NVRS_BOOT_OK`, `/dev/nvidia-modeset c 195 254`, `/dev/nvidia-caps 0755`, `/sys/module/nvidia_modeset -> nvidia_rs_modeset`), with the DRM semaphore-surface refcount fix proven live (`nvidia_rs_drm refcnt=0, holders=0` on iteration 1 after desktop stop and after display verification). Post-swap `live_display_verify --bonus-2c` passed **`6 / 6`** (`DP-5` `3840x2160@239.99Hz` `10bpc` DP 1.4a DSC `2Heads1OR` + `DP-3` `2560x1440@144.00Hz`, including CRTC 0 hardware head relocation, full DPMS `D3 -> D0` wake with DSC re-latch, in-place `8 -> 10 -> 8bpc`, and Order-B simultaneous atomic commit). Full `1,110`-line `kernel.log` audit recorded **`0` Xid**, **`0` BUG/Oops/WARNING/PAT**, **`0` `-EBUSY`**, **`0` `D`-state tasks**, and **`tainted=12288`** unchanged.
- **Open / Below-100% Summary (All `16 / 61` Listed Explicitly Below):** `7` of the `16` metrics `< 100%` Paired Stock land within `98.98%–99.98%` (`<= 1.02%` noise). The `9` metrics `> 2%` slower than Paired Stock are: `2` zero-ioctl userspace `libcuda.so` object-pool loops (`stream_create_destroy`, `event_create_destroy`, both tying Stock exactly on Sample 3), `pytorch/d2h_pageable_gbs` (`8.53` vs. `9.86 GB/s`, `86.51%`, where Sample 3 hit `10.25 GB/s > Stock`, while `h2d_pageable_gbs` beat Stock at `110.47%`; `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS` remains `0` vs. Stock `1`), `4` `cuda_bw` pinned transfer medians (`94.90%–97.27%`, depressed by a Sample 3 dip while PyTorch pinned H2D/D2H and `cuda_bw` WC async beat Stock), and `2` event-sync latencies (`blocking_event_launch_sync` `10.9` vs. `10.1 us` and `event_record_sync` `4.29` vs. `4.08 us`).

### Reproducibility & PR Stack Scope

`feat/wave13-r13-perf` (`bdc95f85`) is a local integration branch combining `origin/master` (which already contains merged Wave 13 and Stage 3/4 PRs `#1204`, `#1212`–`#1214`, `#1224`–`#1226`, `#1231`, `#1234`, `#1236`, `#1305`, `#1306`, `#1308`, `#1310`, `#1311`) with the remaining open prerequisite PRs (`#1205`, `#1227`, `#1230`, `#1232`, `#1233`, `#1241`, `#1309`), the R12.1 + Run 092 display/context-heap commits (`fbbf3d39`, `e7a4ddf7`, `23273432`), and the Wave 19 R13.2 optimization, DRM refcount-leak fix, and hardirq event-delivery commit (`bdc95f85`, currently being split into focused upstream PRs listed in [Upstream Pull Requests](#upstream-pull-requests)). Because this PR is docs-only, bare `origin/master` alone will not reproduce Run `097` directly; reproducing on `master` requires landing the remaining open prerequisite and Wave 19 R13.2 PRs and running the paired `620.85.02` benchmark protocol with `unlock_ada_tensor=0`, `gsp_abi=620`, and `fbdev=0`.

Evidence tags: `[O]` observed on physical hardware (Stock `620.85.02` observations and `nvidia_rs` replacement silicon runs are reported separately side by side), `[A]` derived from offline code/diagnostic analysis, `[R]` verified in the offline build/unit/module gate.
Host identifiers are redacted (hostnames, user names, LAN IPs, local paths, boot/GPU UUIDs, monitor serial numbers, private service names).

---

## Environment & Methodology `[O]`

| Item | Value |
|---|---|
| GPU | 1× `NVIDIA GeForce RTX 4090 (AD102)`, `10de:2684`, `24564 MiB` VRAM, `450 W` TDP, PCIe Gen4 x16 |
| Host CPU | `AMD Ryzen 7 5800X` |
| OS / Kernel | Linux `7.3.6-17-omarchy`, `x86_64` |
| Userspace Stack | NVIDIA `620.85.02`, CUDA `13.2`, PyTorch `2.15.0+cu132`, Vulkan API `1.4.357` (loader `1.4.363`, `292` extensions, `6` queue families) |
| Stock Baseline (`[O]`) | Stock NVIDIA `620.85.02` (`nvidia`, `nvidia_uvm`, `nvidia_modeset`, `nvidia_drm modeset=1 fbdev=0`), no `gpu_unlock` (`unlock_ada_tensor=0` equivalent) |
| `nvidia_rs` Build (`[O]`) | Wave 19 R13.2 (`feat/wave13-r13-perf` @ `bdc95f85`), `nvidia_rs.ko` + `nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko` (`modeset=1 fbdev=0`), `unlock_ada_tensor=0`, `gsp_abi=620`, `ga10x_gsp_rm=620`, `pat_page_pool_mb=160`, `uvm_managed=4`, `uvm_managed_sys2m=1`, `uvm_r620_faults=3`, `uvm_r620_fault_irq=1`, `uvm_r620_kchan=2`, `ga10x_events=1`, `ga10x_scrub_on_free=1` |
| Physical Displays | `DP-3`: `2560x1440@144.00Hz` (`pclk=568.72 MHz`); `DP-5`: `3840x2160@239.99Hz` (`pclk=2,331.75 MHz`, `10bpc` DP 1.4a DSC `2Heads1OR`, `4` lanes, `bw=0x1e`) |

### Zero-Load Fresh-Boot Paired Protocol (`097-r13.2-zeroload-paired`)

1. **Phase 0 (Cold-Boot R13.2 Verification):** Fresh cold boot straight into installed R13.2 modules (`NVRS_BOOT_OK`, matched ELF Build IDs across `nvidia_rs.ko`, `nvidia_rs_modeset.ko`, `nvidia_rs_drm.ko`, `/dev/nvidia-modeset c 195 254`, `/dev/nvidia-caps 0755`, `DP-3` & `DP-5` active, `tainted=12288`, `0` `D`-state tasks).
2. **Phase 1 (Headless Quiet Parity Setup):** Display manager, fan daemon, and user desktop GPU services stopped cleanly (`nvidia_rs_drm refcnt=0, holders=0` on iteration 1; both `DP-3` and `DP-5` `disabled / dpms=Off`). **No** `echo 3 > /proc/sys/vm/drop_caches` was run at any point (avoiding the cold-ELF disk-read artifacts observed in Run `094`).
3. **Zero-Load & Thermal Gate (Enforced Before All 6 Samples):** Before each individual sample (`R13.2 S1..S3` and `Stock S1..S3`), the harness verified `0` active compile processes (`rustc`/`cargo`/`cc1`/`clang`/`make`), waited until `1m load <= 0.35`, recorded `/proc/loadavg` and `/proc/buddyinfo`, performed symmetric thermal equalization (`target <= 39.5 °C`, capped at `90 s`, followed by `P0` wake), and used a fresh per-sample `CUDA_CACHE_PATH` and `XDG_CACHE_HOME`.
4. **Phase 2 (Part A — 3× `nvidia_rs` R13.2, `fbdev=0` Headless):** Three complete executions of the 61-metric suite (PyTorch/cuBLAS/cuDNN, CUDA bandwidth, CUDA launch latency, 50-context churn, CUDA Driver API & Managed Memory, Vulkan compute/full/info, NVENC H.264/HEVC/AV1, NVDEC H.264/HEVC) plus all four `ioctl_time.so` profiles (`vk_full`, `ctx_churn3`, `api_bench`, `bench_quick`).
5. **Phase 3 (Clean Swap to Stock `620.85.02` & Part B — 3× Paired Stock, `fbdev=0` Headless):** Clean unload of R13.2 (`nvidia_rs_drm refcnt=0`), single clean PCI FLR on the clean-unloaded GPU, `modprobe` of Stock `620.85.02` with explicit `nvidia_drm modeset=1 fbdev=0` (`fbdev=N` verified in sysfs, all connectors `disabled`), and three identical executions under the same zero-load and thermal gates.
6. **Phase 4 (Return to R13.2, `6/6` Display Verify, Replay & Desktop Restore):** Clean Stock unload, single clean PCI FLR, reload of R13.2, `live_display_verify --card /dev/dri/card0 --bonus-2c` (`6/6 PASS`, `drm_refcnt=0`), `tools/ioctl_capture/replay_live.sh`, Wayland desktop restore (`DP-3` & `DP-5` `connected / enabled / On`), and full `kernel.log` / taint / SHA-256 integrity audit.

---

## Thermal, Memory (`buddyinfo`), and Zero-Load Symmetry `[O]`

Zero compile processes (`compile_procs=0`) were verified before every sample, and `1m load` started `<= 0.35` on all 6 samples (eliminating the background compilation contention present in `Run 096`, where `1m load` sat at `2.98–3.76` during R13.2 and `2.10 -> 0.78` during Stock, lifting the paired win count from `39/61` to `45/61`). Both drivers ran at PCIe Gen4 x16 (`24564 MiB`), woke to `P0` (`2610`/`2715 MHz` GPC, `10501 MHz` memory), and peaked identically at `2715 MHz` GPC / `10501 MHz` memory:

| Sample | `1m load` (gate / pre-bench / post) | Pre GPU (`Pstate` / `°C` / `W` / `Gr/Mem MHz`) | Post GPU (`°C` / `W` / `Gr MHz`) | Thermal Wait | Pre `DMA32` (`o8/o9/o10`) | Pre `Normal` (`o8/o9/o10`) |
|---|---|---|---:|---:|---:|---:|
| **R13.2 S1** | `0.28 / 0.28 / 0.60` | `P0` / `38.16 °C` / `22.08 W` / `2610 / 10501` | `42.36 °C` / `81.13 W` / `2715` | `0 s` | `10 / 11 / 780` | `133 / 112 / 1008` |
| **R13.2 S2** | `0.35 / 0.35 / 0.64` | `P0` / `39.99 °C` / `23.22 W` / `2610 / 10501` | `44.07 °C` / `82.17 W` / `2715` | `0 s` | `20 / 7 / 771` | `207 / 152 / 420` |
| **R13.2 S3** | `0.35 / 0.08 / 0.54` | `P0` / `40.76 °C` / `21.29 W` / `2610 / 10501` | `44.82 °C` / `81.34 W` / `2715` | `90 s` | `21 / 7 / 772` | `418 / 293 / 285` |
| **Stock S1** | `0.27 / 0.25 / 0.67` | `P0` / `40.79 °C` / `25.30 W` / `2610 / 10501` | `44.22 °C` / `81.68 W` / `2715` | `4 s` | `64 / 43 / 708` | `366 / 288 / 194` |
| **Stock S2** | `0.34 / 0.09 / 0.60` | `P0` / `42.73 °C` / `27.45 W` / `2715 / 10501` | `45.59 °C` / `83.51 W` / `2715` | `91 s` | `70 / 40 / 703` | `437 / 285 / 98` |
| **Stock S3** | `0.34 / 0.23 / 0.61` | `P0` / `42.82 °C` / `25.98 W` / `2610 / 10501` | `45.99 °C` / `83.86 W` / `2715` | `91 s` | `54 / 55 / 715` | `458 / 322 / 102` |

Note on `buddyinfo` & temperatures: Because `drop_caches=3` was intentionally omitted, `Zone Normal` order-10 blocks naturally declined across the 6 consecutive runs (`1008 -> 420 -> 285` across R13.2 S1–S3 and `194 -> 98 -> 102` across Stock S1–S3) while `DMA32` order-10 remained abundant (`703–780`). Stock started slightly warmer (`40.79–42.82 °C` vs. `38.16–40.76 °C`) after the R13.2 phase warmed the chassis, hitting the `90 s` cool-down cap on S2/S3; both arms reached the same steady `2715 MHz` boost clock and `81–84 W` post-suite power draw.

---

## Wave 13 R9 to Wave 19 R13.2 Progression `[O]`

Comparisons against the archived single-sample `Run 083` Stock baseline and same-session paired Stock `620.85.02` are listed in separate columns because `Run 083` Stock was captured on an earlier boot (`37.82 °C`, single sample) — in `Run 097`, Paired Stock `620.85.02` itself beats `Run 083` Stock on `49 / 61` metrics:

| Round | Run ID | Commit / Build ID | Protocol / Ambient | `>= 083` Stock | `>= Paired` Stock | 4-Profile `ioctl_time.so` | Key Changes |
|---|---|---|---|---:|---:|---:|---|
| **Wave 13 R9** | `083` | `0f8fbb32` | Paired 1×, cold `<= 38.5 °C` | `49/61` (`80.3%`) | `49/61` (`80.3%`) | `2,478.482 ms` | Single-sg DMA, `O(1)` `shared_range`, lockless `0x2f` ([`#1305`](FIELD-REPORT-rtx-4090-ad102-620-parity.md)) |
| **R12.1** | `091` | `7aaa35c0` | Headless 3× vs. `083` Stock | `54/61` (`88.5%`) | — | `2,469.040 ms` | Main RM heap GR/Falcon ctx buffers (`fbbf3d39`), AD102 TSG/chan limits (`e7a4ddf7`), display channel rework |
| **Wave 19 R13** | `093` | `build-id eb033f4d` | Warm swap (5h uptime, frag. RAM) | `44/61` (`72.1%`) | — | `2,327.315 ms` | O1–O9 (`_PAGE_DIRTY`, batched DMA sync, ZBC, `RmCtrlCache`, O6 `ROOTS`, O7 `160 MiB` UC- PAT pool, O8 CE fault pipeline, O9 BIF) |
| **Wave 19 R13.1** | `094` | `build-id e02c66f1` | Fresh boot 3× (had `drop_caches=3`) | `53/61` (`86.9%`) | — | `2,232.160 ms` | O(1) `RM_FREE`, `{9..4,0}` CPU chunk ladder, oldest-first O8a drain, lock-free O8d detach, DRM refcount fix (`2` cold-ELF artifacts) |
| **Wave 19 R13.2** | `095` | `bdc95f85` | Zero-FLR warm swap, no `drop_caches=3` | `52/61` (`85.2%`) | — | `2,270.964 ms` | Hardirq `fast_post_nonstall` alongside async waiters, AD102 single-MSI mask skip, `poll_wait` `smp_mb()` + `EPOLLPRI`; live desktop `blocking_event` `10.2 us` |
| **Wave 19 R13.2** | `096` | `bdc95f85` | Paired 3× vs. Stock (CPU-contended `load 3.0–3.8`) | `42/61` (`68.9%`) | `39/61` (`63.9%`) | `2,326.358 ms` | Same-session paired validation overlapped by background `cargo`/`make` worker (`129.07%` geomean, `1.38×` ioctl speedup) |
| **Wave 19 R13.2** | **`097`** | **`bdc95f85`** | **Fresh-boot, zero-load (`load <= 0.35`), paired 3×, `fbdev=0`, no `drop_caches=3`** | **`52/61` (`85.2%`)** | **`45/61` (`73.8%`)** | **`2,239.393 ms`** | **Spotless zero-load paired reference: `127.69%` geomean (`131.32%` excl. 2 userspace loops), `101.53%` median, `1.415×` ioctl speedup, `6/6` display PASS** |
| *Paired Stock* | `097` | `620.85.02` | Same-session zero-load paired 3× (`fbdev=0`) | `49/61` (`80.3%`) | — | `3,169.448 ms` | Stock `620.85.02` baseline (`083` Stock total was `3,233.386 ms`) |

---

## Headline Summary & Subsystem Clean Sweeps (`Run 097`) `[O]`

- **vs. Same-Session Paired Stock `620.85.02` (`3×` median vs. `3×` median):**
  - **`45 / 61 >= 100%`** (`73.8%`, per-sample R13.2 hits vs. Paired Stock median: **`[44, 49, 42]`**; `45` strictly faster, `0` ties, `16` slower).
  - **`52 / 61 >= 98%`** (`85.2%`); `7` metrics in `98.98%–99.98%`, `9` metrics `> 2%` slower.
  - **Geometric mean:** **`127.69%`** across all 61 metrics (**`131.32%`** excluding the 2 zero-ioctl userspace `stream_create_destroy` / `event_create_destroy` loops); **median ratio: `101.53%`**.
- **vs. Archived `Run 083` Stock `620.85.02`:** R13.2 scores **`52 / 61 >= 100%`** (`57 / 61 >= 98%`, geomean **`132.96%`**, median **`110.00%`**); Paired Stock `620.85.02` itself scores **`49 / 61 >= 100%`** against `083` Stock.
- **vs. R12.1 (`Run 091`):** **`38` faster / `2` ties / `21` slower** (`40 / 61 >= 100%`, median **`100.57%`**, geomean `99.61%` / `101.59%` excl. the 2 zero-ioctl userspace loops).
- **Clean Subsystem Sweeps vs. Paired Stock `620.85.02`:**
  - **Vulkan + NVENC + NVDEC (`8 / 8`):** `vk_compute_probe` `141` vs. `166 ms` (`117.73%`), `vk_full_probe` `139` vs. `169 ms` (`121.58%`), `vulkaninfo` `130` vs. `293 ms` (`225.38%`); NVENC H.264 `348.03` vs. `312.17 fps` (`+11.5%`), HEVC `335.57` vs. `305.50 fps` (`+9.8%`), AV1 `342.86` vs. `310.56 fps` (`+10.4%`); NVDEC H.264 `549.45` vs. `480.77 fps` (`+14.3%`), HEVC `824.18` vs. `657.89 fps` (`+25.3%`).
  - **UVM / Managed Memory (`6 / 6`):** `managed_gpu_touch` `17.85` vs. `9.68 GB/s` (`184.40%`), `managed_cpu_full_write` `25.06` vs. `14.96 GB/s` (`167.51%`), `managed_alloc_256m` `24.7` vs. `26.9 us` (`108.91%`), `managed_cpu_touch` `411.56` vs. `407.06 GB/s` (`101.11%`), `managed_gpu_retouch` `1,002.14` vs. `994.07 GB/s` (`100.81%`), `managed_cpu_full_read` `22.44` vs. `22.32 GB/s` (`100.54%`).
  - **Allocation, Host Pinning & Context Lifecycle (`11 / 11`):** `memalloc_64m` `23.0` vs. `1,108.9 us` (`48.2×`), `memalloc_1g` `54.6` vs. `1,641.4 us` (`30.1×`), `memalloc_4k` `10.9` vs. `43.7 us` (`4.01×`), `memalloc_1m` `11.0` vs. `43.4 us` (`3.95×`), `hostalloc_4k` `730.3` vs. `1,866.9 us` (`2.56×`), `memfree_4k` `14.9` vs. `32.6 us` (`2.19×`), `ctx_create` `34.36` vs. `54.06 ms` (`157.33%`), `ctx_churn_50` `4,083` vs. `6,102 ms` (`149.45%`), `init_plus_first_ctx` `121.5` vs. `153.8 ms` (`126.58%`), `hostregister_64m` `2,750.6` vs. `3,144.5 us` (`114.32%`), `hostalloc_64m` `24,618.0` vs. `25,718.1 us` (`104.47%`).
  - **Small Pinned H2D / D2H Latencies (`6 / 6`):** `h2d_4b` (`100.77%`), `d2h_4b` (`100.77%`), `h2d_4k` (`101.20%`), `d2h_4k` (`101.79%`), `h2d_64k` (`101.86%`), `d2h_64k` (`100.32%`).
  - **PyTorch Launch, Compute & Pinned Transfers:** `launch_us` `3.90` vs. `4.19 us` (`107.44%`), `launch_sync_us` `7.87` vs. `7.93 us` (`100.76%`), `blocking_ctx_launch_sync` `10.1` vs. `10.7 us` (`105.94%`), `h2d_pageable_gbs` `19.73` vs. `17.86 GB/s` (`110.47%`), `h2d_pinned_gbs` `25.69` vs. `25.07 GB/s` (`102.47%`), `d2h_pinned_gbs` `26.21` vs. `25.57 GB/s` (`102.50%`), `matmul_fp16` `160.99` vs. `159.64 TFLOPS` (`100.85%`), `vram_copy` `907.80` vs. `904.51 GB/s` (`100.36%`), `convnet_train` `1,090.58` vs. `1,088.80 img/s` (`100.16%`), `matmul_tf32` `86.87` vs. `86.85 TFLOPS` (`100.02%`).

---

## Complete 61-Metric Paired Results (`Run 097`) `[O]`

Every cell lists the `3×` median followed by the three individual sample values `[S1, S2, S3]`. `vs. Paired Stock` is computed as `R13.2 / Stock` for higher-is-better (`↑`) metrics and `Stock / R13.2` for lower-is-better (`↓`) metrics; `vs. R12.1` compares R13.2 against the `Run 091` `3×` median (`7aaa35c0`, separate boot). All 61 workloads exited `rc=0` on every sample on both drivers:

| # | Group | Metric | Paired Stock `620.85.02` `[S1, S2, S3]` | `nvidia_rs` R13.2 `[S1, S2, S3]` | Unit | Dir | vs. Paired Stock | vs. R12.1 |
|---:|---|---|---:|---:|---|---|---:|---:|
| 1 | `pytorch` | `matmul_fp32_tflops` | `54.43` [54.43, 54.58, 54.31] | `54.30` [54.53, 53.74, 54.30] | `TFLOPS` | ↑ | 99.76% (near) | 100.57% |
| 2 | `pytorch` | `matmul_tf32_tflops` | `86.85` [86.22, 86.86, 86.85] | `86.87` [87.04, 86.87, 86.76] | `TFLOPS` | ↑ | **100.02%** | 100.15% |
| 3 | `pytorch` | `matmul_fp16_tflops` | `159.64` [159.75, 159.34, 159.64] | `160.99` [160.73, 163.21, 160.99] | `TFLOPS` | ↑ | **100.85%** | 100.90% |
| 4 | `pytorch` | `matmul_bf16_tflops` | `165.38` [166.14, 165.38, 163.31] | `165.25` [165.25, 164.42, 165.60] | `TFLOPS` | ↑ | 99.92% (near) | 100.78% |
| 5 | `pytorch` | `vram_copy_gbs` | `904.51` [907.80, 904.51, 904.34] | `907.80` [907.80, 908.59, 907.62] | `GB/s` | ↑ | **100.36%** | 100.01% |
| 6 | `pytorch` | `h2d_pinned_gbs` | `25.07` [25.05, 25.18, 25.07] | `25.69` [26.45, 25.69, 21.75] | `GB/s` | ↑ | **102.47%** | 101.22% |
| 7 | `pytorch` | `d2h_pinned_gbs` | `25.57` [25.58, 25.45, 25.57] | `26.21` [26.92, 26.21, 22.18] | `GB/s` | ↑ | **102.50%** | 102.66% |
| 8 | `pytorch` | `h2d_pageable_gbs` | `17.86` [19.93, 15.67, 17.86] | `19.73` [19.77, 19.73, 11.48] | `GB/s` | ↑ | **110.47%** | 99.75% |
| 9 | `pytorch` | `d2h_pageable_gbs` | `9.86` [10.54, 9.86, 9.27] | `8.53` [8.53, 7.58, 10.25] | `GB/s` | ↑ | 86.51% (below) | 82.50% |
| 10 | `pytorch` | `launch_us` | `4.19` [4.18, 4.19, 4.22] | `3.90` [4.53, 3.87, 3.90] | `us` | ↓ | **107.44%** | 103.08% |
| 11 | `pytorch` | `launch_sync_us` | `7.93` [7.94, 7.93, 7.59] | `7.87` [7.96, 7.84, 7.87] | `us` | ↓ | **100.76%** | 100.25% |
| 12 | `pytorch` | `transformer_train_tokens_per_s` | `164,849.17` [165,225.02, 164,849.17, 164,823.19] | `164,821.34` [164,821.34, 164,882.88, 164,802.41] | `tok/s` | ↑ | 99.98% (near) | 100.02% |
| 13 | `pytorch` | `convnet_train_images_per_s` | `1,088.80` [1,091.34, 1,088.80, 1,088.73] | `1,090.58` [1,090.64, 1,090.58, 1,089.64] | `img/s` | ↑ | **100.16%** | 100.03% |
| 14 | `cuda_bw` | `h2d pinned sync` | `25.5` [25.6, 25.5, 25.3] | `24.2` [24.2, 25.0, 22.2] | `GB/s` | ↑ | 94.90% (below) | 94.90% |
| 15 | `cuda_bw` | `d2h pinned sync` | `25.7` [25.9, 25.7, 25.6] | `24.9` [24.9, 25.6, 23.1] | `GB/s` | ↑ | 96.89% (below) | 96.51% |
| 16 | `cuda_bw` | `h2d pinned async` | `25.5` [25.6, 25.5, 25.3] | `24.3` [24.3, 25.0, 22.2] | `GB/s` | ↑ | 95.29% (below) | 95.29% |
| 17 | `cuda_bw` | `d2h pinned async` | `25.6` [25.9, 24.6, 25.6] | `24.9` [24.9, 25.6, 23.1] | `GB/s` | ↑ | 97.27% (below) | 96.51% |
| 18 | `cuda_bw` | `h2d wc async` | `25.5` [25.5, 24.7, 25.8] | `26.3` [26.7, 26.3, 25.6] | `GB/s` | ↑ | **103.14%** | 99.25% |
| 19 | `cuda_bw` | `d2h wc async` | `26.2` [26.2, 24.0, 26.2] | `26.6` [27.0, 26.6, 25.7] | `GB/s` | ↑ | **101.53%** | 99.25% |
| 20 | `cuda_bw` | `d2h SM zero-copy write` | `21.8` [22.4, 19.1, 21.8] | `22.1` [22.1, 23.2, 19.8] | `GB/s` | ↑ | **101.38%** | 104.25% |
| 21 | `cuda_launch` | `enqueue_us` | `1.466` [1.466, 1.456, 1.469] | `1.476` [1.465, 1.476, 1.518] | `us` | ↓ | 99.32% (near) | 100.95% |
| 22 | `cuda_launch` | `stream_us` | `1.452` [1.460, 1.452, 1.451] | `1.467` [1.467, 1.466, 1.519] | `us` | ↓ | 98.98% (near) | 101.36% |
| 23 | `cuda_launch` | `sync_us` | `3.959` [3.959, 3.956, 3.995] | `3.922` [3.919, 3.922, 3.928] | `us` | ↓ | **100.94%** | 99.87% |
| 24 | `cuda_churn` | `ctx_churn_50_wall_ms` | `6,102` [6,104, 6,095, 6,102] | `4,083` [4,091, 4,083, 4,073] | `ms` | ↓ | **149.45%** | 111.12% |
| 25 | `cuda_api` | `init_plus_first_ctx` | `153.8` [150.0, 153.8, 156.2] | `121.5` [114.6, 121.5, 125.0] | `ms` | ↓ | **126.58%** | 102.30% |
| 26 | `cuda_api` | `ctx_create` | `54.06` [54.06, 54.49, 53.75] | `34.36` [34.34, 34.36, 34.52] | `ms` | ↓ | **157.33%** | 117.26% |
| 27 | `cuda_api` | `memalloc_4k` | `43.7` [43.8, 43.7, 43.4] | `10.9` [10.8, 10.9, 11.2] | `us` | ↓ | **400.92%** | 102.75% |
| 28 | `cuda_api` | `memfree_4k` | `32.6` [32.6, 32.7, 32.6] | `14.9` [14.8, 14.9, 15.0] | `us` | ↓ | **218.79%** | 117.45% |
| 29 | `cuda_api` | `memalloc_1m` | `43.4` [43.5, 43.4, 43.2] | `11.0` [11.0, 11.0, 11.2] | `us` | ↓ | **394.55%** | 102.73% |
| 30 | `cuda_api` | `memalloc_64m` | `1,108.9` [1,108.9, 1,108.9, 1,108.8] | `23.0` [19.0, 23.0, 23.2] | `us` | ↓ | **4821.30%** | 98.26% |
| 31 | `cuda_api` | `memalloc_1g` | `1,641.4` [1,622.0, 1,641.4, 1,643.6] | `54.6` [61.6, 48.4, 54.6] | `us` | ↓ | **3006.23%** | 87.73% |
| 32 | `cuda_api` | `hostalloc_4k` | `1,866.9` [1,866.9, 1,864.9, 1,870.7] | `730.3` [730.3, 724.4, 733.3] | `us` | ↓ | **255.63%** | 101.57% |
| 33 | `cuda_api` | `hostalloc_64m` | `25,718.1` [25,624.4, 25,718.1, 25,872.2] | `24,618.0` [24,618.0, 24,391.2, 25,056.8] | `us` | ↓ | **104.47%** | 110.30% |
| 34 | `cuda_api` | `hostregister_64m` | `3,144.5` [3,120.0, 3,188.7, 3,144.5] | `2,750.6` [2,750.6, 2,808.3, 2,745.1] | `us` | ↓ | **114.32%** | 104.72% |
| 35 | `cuda_api` | `h2d_4b` | `3.91` [3.91, 3.91, 3.91] | `3.88` [3.91, 3.88, 3.88] | `us` | ↓ | **100.77%** | 100.77% |
| 36 | `cuda_api` | `d2h_4b` | `3.91` [3.92, 3.91, 3.91] | `3.88` [3.88, 3.86, 3.91] | `us` | ↓ | **100.77%** | 99.74% |
| 37 | `cuda_api` | `h2d_4k` | `4.20` [4.19, 4.20, 4.23] | `4.15` [4.17, 4.15, 4.15] | `us` | ↓ | **101.20%** | 100.48% |
| 38 | `cuda_api` | `d2h_4k` | `3.98` [4.02, 3.97, 3.98] | `3.91` [3.91, 3.91, 3.91] | `us` | ↓ | **101.79%** | 100.00% |
| 39 | `cuda_api` | `h2d_64k` | `7.11` [6.85, 7.11, 7.15] | `6.98` [6.98, 6.98, 6.98] | `us` | ↓ | **101.86%** | 96.28% |
| 40 | `cuda_api` | `d2h_64k` | `6.27` [6.26, 6.27, 6.28] | `6.25` [6.26, 6.24, 6.25] | `us` | ↓ | **100.32%** | 97.76% |
| 41 | `cuda_api` | `h2d_pageable_4k` | `3.79` [3.82, 3.78, 3.79] | `3.80` [3.80, 3.75, 3.81] | `us` | ↓ | 99.74% (near) | 99.74% |
| 42 | `cuda_api` | `managed_alloc_256m` | `26.9` [26.9, 27.8, 26.3] | `24.7` [24.7, 24.5, 25.6] | `us` | ↓ | **108.91%** | 99.19% |
| 43 | `cuda_api` | `managed_gpu_touch` | `9.68` [9.68, 9.59, 9.75] | `17.85` [18.02, 17.85, 17.24] | `GB/s` | ↑ | **184.40%** | 104.45% |
| 44 | `cuda_api` | `managed_gpu_retouch` | `994.07` [994.07, 994.99, 993.80] | `1,002.14` [1,002.14, 1,002.70, 1,001.05] | `GB/s` | ↑ | **100.81%** | 100.23% |
| 45 | `cuda_api` | `managed_cpu_touch` | `407.06` [412.95, 407.06, 406.83] | `411.56` [411.56, 411.34, 411.85] | `GB/s` | ↑ | **101.11%** | 101.43% |
| 46 | `cuda_api` | `managed_cpu_full_read` | `22.32` [22.59, 22.32, 22.28] | `22.44` [22.54, 22.44, 21.88] | `GB/s` | ↑ | **100.54%** | 99.42% |
| 47 | `cuda_api` | `managed_cpu_full_write` | `14.96` [14.99, 14.96, 14.94] | `25.06` [25.34, 25.06, 24.52] | `GB/s` | ↑ | **167.51%** | 167.51% |
| 48 | `cuda_api` | `event_create_destroy` | `0.12` [0.12, 0.12, 0.12] | `0.21` [0.21, 0.21, 0.12] | `us` | ↓ | 57.14% (below) | 57.14% |
| 49 | `cuda_api` | `event_record_sync` | `4.08` [4.04, 4.08, 4.08] | `4.29` [4.31, 4.29, 4.13] | `us` | ↓ | 95.10% (below) | 95.34% |
| 50 | `cuda_api` | `stream_create_destroy` | `0.6` [0.6, 0.6, 0.6] | `1.1` [1.1, 1.1, 0.6] | `us` | ↓ | 54.55% (below) | 54.55% |
| 51 | `cuda_api` | `module_load` | `15.9` [15.9, 16.1, 15.8] | `16.0` [16.1, 15.8, 16.0] | `us` | ↓ | 99.38% (near) | 106.88% |
| 52 | `cuda_api` | `blocking_ctx_launch_sync` | `10.7` [11.9, 10.7, 10.2] | `10.1` [10.2, 10.1, 10.1] | `us` | ↓ | **105.94%** | 100.00% |
| 53 | `cuda_api` | `blocking_event_launch_sync` | `10.1` [11.8, 10.1, 10.0] | `10.9` [11.1, 10.9, 10.5] | `us` | ↓ | 92.66% (below) | 91.74% |
| 54 | `vulkan` | `vk_compute_probe_wall_ms` | `166` [274, 164, 166] | `141` [184, 141, 135] | `ms` | ↓ | **117.73%** | 102.13% |
| 55 | `vulkan` | `vk_full_probe_wall_ms` | `169` [172, 167, 169] | `139` [141, 137, 139] | `ms` | ↓ | **121.58%** | 103.60% |
| 56 | `vulkan` | `vulkaninfo_wall_ms` | `293` [293, 295, 289] | `130` [131, 130, 126] | `ms` | ↓ | **225.38%** | 100.77% |
| 57 | `nvenc` | `nvenc_h264_nvenc_fps` | `312.17` [311.20, 317.12, 312.17] | `348.03` [346.42, 349.65, 348.03] | `fps` | ↑ | **111.49%** | 101.74% |
| 58 | `nvenc` | `nvenc_hevc_nvenc_fps` | `305.50` [299.70, 305.50, 306.44] | `335.57` [336.32, 335.57, 335.57] | `fps` | ↑ | **109.84%** | 102.12% |
| 59 | `nvenc` | `nvenc_av1_nvenc_fps` | `310.56` [309.28, 314.80, 310.56] | `342.86` [343.64, 342.86, 342.08] | `fps` | ↑ | **110.40%** | 102.74% |
| 60 | `nvdec` | `nvdec_h264_cuvid_fps` | `480.77` [480.77, 473.93, 492.61] | `549.45` [540.54, 549.45, 552.49] | `fps` | ↑ | **114.29%** | 102.38% |
| 61 | `nvdec` | `nvdec_hevc_cuvid_fps` | `657.89` [642.40, 657.89, 692.84] | `824.18` [828.73, 808.63, 824.18] | `fps` | ↑ | **125.28%** | 104.40% |

---

## Complete 4-Profile Kernel Ioctl Comparison (`ioctl_time.so`) `[O]`

Across all four instrumented `ioctl_time.so` profiles (`3×` medians), `nvidia_rs` Wave 19 R13.2 cut aggregate kernel ioctl time by **`-930.055 ms` (`-29.34%`, `70.66%` of Paired Stock time / `1.415×` faster)** while issuing nearly identical ioctl counts (`12,243` vs. `12,251` calls), improving on both Wave 13 R9 (`2,478.482 ms`) and R12.1 (`2,469.040 ms`) and matching standalone R13.1 Run `094` (`2,232.160 ms`) within `0.32%`:

| Profile | Paired Stock `620.85.02` `[S1, S2, S3]` | `nvidia_rs` R13.2 `[S1, S2, S3]` | Delta | `%` Stock Time / Speedup | `083` Stock / R12.1 (`091`) | Top Per-Ioctl Drivers (Median Sample) |
|---|---:|---:|---:|---:|---:|---|
| **`vk_full`** | `125.030 ms` (`1,450`) [125.030, 125.055, 120.106] | **`77.009 ms`** (`1,437`) [77.009, 79.204, 76.449] | **`-48.021 ms`** (`-38.41%`) | **`61.59%` / `1.624×`** | `118.469` / `82.806 ms` | `nvidiactl 0x2a` `-32.678 ms`, `0x29` `-5.459 ms`, `0x2b` `-3.816 ms`, `0x4a` `-3.463 ms` |
| **`ctx_churn3`** | `365.643 ms` (`1,551`) [365.643, 371.310, 365.240] | **`256.201 ms`** (`1,552`) [258.121, 255.555, 256.201] | **`-109.442 ms`** (`-29.93%`) | **`70.07%` / `1.427×`** | `358.420` / `273.497 ms` | `uvm 0x1b` `-23.236 ms`, `uvm 0x1c` `-22.495 ms`, `nvidiactl 0x2b` `-22.377 ms`, `uvm 0x22` `-18.364 ms`, `nvidiactl 0x29` `-13.086 ms` |
| **`api_bench`** | `2,349.614 ms` (`8,653`) [2,349.614, 2,334.672, 2,365.838] | **`1,618.367 ms`** (`8,652`) [1,606.412, 1,618.367, 1,626.363] | **`-731.247 ms`** (`-31.12%`) | **`68.88%` / `1.452×`** | `2,402.100` / `1,815.696 ms` | `uvm 0x1b` `-160.214 ms`, `uvm 0x22` `-148.337 ms`, `uvm 0x1c` `-110.833 ms`, `nvidiactl 0x2b` `-101.617 ms`, `nvidiactl 0x29` `-66.190 ms`, `uvm 0x21` `-64.719 ms` |
| **`bench_quick`** | `329.161 ms` (`597`) [334.643, 329.161, 326.500] | **`287.816 ms`** (`602`) [283.768, 289.948, 287.816] | **`-41.345 ms`** (`-12.56%`) | **`87.44%` / `1.144×`** | `354.397` / `297.041 ms` | `nvidiactl 0x2b` `-8.495 ms`, `uvm 0x1b` `-7.908 ms`, `uvm 0x25` `-7.230 ms`, `nvidia0 0x27` `-7.124 ms`, `nvidiactl 0x2a` `-5.070 ms` |
| **Total (4 profiles)** | **`3,169.448 ms`** (`12,251` calls) | **`2,239.393 ms`** (`12,243` calls) | **`-930.055 ms`** (`-29.34%`) | **`70.66%` / `1.415×`** | `3,233.386` / `2,469.040 ms` | `-229.647 ms` vs. R12.1 (`091`), `-993.993 ms` (`69.26%`) vs. `083` Stock |

---

## All 16 Metrics `< 100%` Paired Stock (`Run 097`) `[O]` + `[A]`

Every single metric where R13.2's `3×` median trailed Paired Stock `620.85.02` is listed below in ascending order of ratio:

| # | Metric | R13.2 Median `[S1, S2, S3]` | Paired Stock Median `[S1, S2, S3]` | vs. Paired Stock | Category / Analysis |
|---:|---|---:|---:|---:|---|
| 1 | `cuda_api/stream_create_destroy` | `1.1` [1.1, 1.1, 0.6] `us` | `0.6` [0.6, 0.6, 0.6] `us` | `54.55%` | **Zero-ioctl userspace loop `[A]`:** Pure `libcuda.so` object-pool timing with no kernel transition; exact `0.6 us` tie with Stock on Sample 3 (CPU frequency / boost state variance on S1–S2). |
| 2 | `cuda_api/event_create_destroy` | `0.21` [0.21, 0.21, 0.12] `us` | `0.12` [0.12, 0.12, 0.12] `us` | `57.14%` | **Zero-ioctl userspace loop `[A]`:** Same pure `libcuda.so` userspace pool timing; exact `0.12 us` tie with Stock on Sample 3. |
| 3 | `pytorch/d2h_pageable_gbs` | `8.53` [8.53, 7.58, 10.25] `GB/s` | `9.86` [10.54, 9.86, 9.27] `GB/s` | `86.51%` | **Pageable staging / `attr 88` `[O]`+`[A]`:** High sample-to-sample variance tied to host pageable staging and `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS` (`attr 88 = 0` vs. Stock `1`, Linux HMM/SVM gap). R13.2 S3 (`10.25 GB/s`) beat Stock's median (`9.86 GB/s`), and `pytorch/h2d_pageable_gbs` beat Stock (`19.73` vs. `17.86 GB/s`, `110.47%`). |
| 4 | `cuda_api/blocking_event_launch_sync` | `10.9` [11.1, 10.9, 10.5] `us` | `10.1` [11.8, 10.1, 10.0] `us` | `92.66%` | **Event-sync latency (`+0.80 us`) `[O]`:** Headless median trailed Stock by `0.80 us` (both drivers overlap in spread: R13.2 `10.5–11.1` vs. Stock `10.0–11.8 us`; in live-desktop Run `095`, R13.2's hardirq fast-path dropped desktop-active `blocking_event_launch_sync` from `12.2–13.1 us` on R13.1 down to `10.2 us`). Meanwhile `blocking_ctx_launch_sync` beat Stock (`10.1` vs. `10.7 us`, `105.94%`). |
| 5 | `cuda_bw/h2d pinned sync` | `24.2` [24.2, 25.0, 22.2] `GB/s` | `25.5` [25.6, 25.5, 25.3] `GB/s` | `94.90%` | **Pinned PCIe sample variance (`-1.3 GB/s`) `[O]`:** R13.2 reached `25.0 GB/s` on S2 and dipped to `22.2 GB/s` on S3 (same S3 dip seen in PyTorch pinned); remains `113.62%` of archived `083` Stock (`21.3 GB/s`), while PyTorch `h2d_pinned_gbs` (`25.69` vs. `25.07 GB/s`) and `cuda_bw/h2d wc async` (`26.3` vs. `25.5 GB/s`) beat Paired Stock. |
| 6 | `cuda_api/event_record_sync` | `4.29` [4.31, 4.29, 4.13] `us` | `4.08` [4.04, 4.08, 4.08] `us` | `95.10%` | **Event poll-sync (`+0.21 us`) `[O]`:** Within `0.21 us` of Stock (`4.13 us` on S3). |
| 7 | `cuda_bw/h2d pinned async` | `24.3` [24.3, 25.0, 22.2] `GB/s` | `25.5` [25.6, 25.5, 25.3] `GB/s` | `95.29%` | **Pinned PCIe sample variance (`-1.2 GB/s`) `[O]`:** Mirrors `h2d pinned sync` (`114.08%` of archived `083` Stock). |
| 8 | `cuda_bw/d2h pinned sync` | `24.9` [24.9, 25.6, 23.1] `GB/s` | `25.7` [25.9, 25.7, 25.6] `GB/s` | `96.89%` | **Pinned PCIe sample variance (`-0.8 GB/s`) `[O]`:** Reached `25.6 GB/s` on S2 (`110.34%` of archived `083` Stock's `23.2 GB/s`; `24.9 GB/s` median is `107.33%` of `083` Stock), while PyTorch `d2h_pinned_gbs` (`26.21` vs. `25.57 GB/s`) and `cuda_bw/d2h wc async` (`26.6` vs. `26.2 GB/s`) beat Paired Stock. |
| 9 | `cuda_bw/d2h pinned async` | `24.9` [24.9, 25.6, 23.1] `GB/s` | `25.6` [25.9, 24.6, 25.6] `GB/s` | `97.27%` | **Pinned PCIe sample variance (`-0.7 GB/s`) `[O]`:** Mirrors `d2h pinned sync` (`107.33%` of `083` Stock). |
| 10 | `cuda_launch/stream_us` | `1.467` [1.467, 1.466, 1.519] `us` | `1.452` [1.460, 1.452, 1.451] `us` | `98.98%` | **Near parity (`+0.015 us`) `[O]`:** Within `1.02%`; faster than R12.1 (`101.36%`) and `083` Stock (`103.95%`). |
| 11 | `cuda_launch/enqueue_us` | `1.476` [1.465, 1.476, 1.518] `us` | `1.466` [1.466, 1.456, 1.469] `us` | `99.32%` | **Near parity (`+0.010 us`) `[O]`:** Within `0.68%`; S1 (`1.465 us`) beat Stock median. |
| 12 | `cuda_api/module_load` | `16.0` [16.1, 15.8, 16.0] `us` | `15.9` [15.9, 16.1, 15.8] `us` | `99.38%` | **Near parity (`+0.1 us`) `[O]`:** Identical range `[15.8, 16.1]` on both drivers; beats `083` Stock (`16.1 us`) and R12.1 (`17.1 us`, `+6.88%`). |
| 13 | `cuda_api/h2d_pageable_4k` | `3.80` [3.80, 3.75, 3.81] `us` | `3.79` [3.82, 3.78, 3.79] `us` | `99.74%` | **Near parity (`+0.01 us`) `[O]`:** Within `0.26%`; S2 (`3.75 us`) faster than all Stock samples. |
| 14 | `pytorch/matmul_fp32_tflops` | `54.30` [54.53, 53.74, 54.30] `TFLOPS` | `54.43` [54.43, 54.58, 54.31] `TFLOPS` | `99.76%` | **Near parity (`-0.24%`) `[O]`:** Overlapping sample distributions; faster than R12.1 (`100.57%`). |
| 15 | `pytorch/matmul_bf16_tflops` | `165.25` [165.25, 164.42, 165.60] `TFLOPS` | `165.38` [166.14, 165.38, 163.31] `TFLOPS` | `99.92%` | **Near parity (`-0.08%`) `[O]`:** Overlapping sample distributions; faster than R12.1 (`100.78%`). |
| 16 | `pytorch/transformer_train_tokens_per_s` | `164,821.34` [164,821.34, 164,882.88, 164,802.41] `tok/s` | `164,849.17` [165,225.02, 164,849.17, 164,823.19] `tok/s` | `99.98%` | **Near parity (`-0.02%`) `[O]`:** Noise floor (`28 tok/s` out of `164.8k`). |

---

## Cold-Boot, Live Dual-Display (`6/6`), Replay & Kernel Health Audit `[O]`

### Cold-Boot Default & DRM Refcount-Leak Fix Verification

- **Fresh Cold Boot (`Phase 0`):** Boot activation loaded the three installed R13.2 modules directly before the display manager (`NVRS_BOOT_OK`, `LOAD_HEALTH xid=0 warn=0 tainted=12288 modeset_link=nvidia_rs_modeset`), with all three loaded ELF Build IDs matching their on-disk binaries (`nvidia_rs.ko` `5f8e81c4...`, `nvidia_rs_modeset.ko` `e9ef70d1...`, `nvidia_rs_drm.ko` `25886948...`) and all 8 package SHA-256 checksums intact before and after the entire round-trip.
- **Character Device & Sysfs Parity:** `/dev/nvidia-modeset` (`c 195 254`), `/dev/nvidia-caps` (`0755 root:root`, `nvidia-cap1/2/4323`), `/dev/nvidia0` (`c 195 0`), `/dev/nvidiactl` (`c 195 255`), `/dev/nvidia-uvm`, `/dev/dri/card0`, and `/sys/module/nvidia_modeset -> nvidia_rs_modeset` were verified both at cold boot and after returning from Stock `620.85.02`.
- **DRM Module Refcount Fix Proven Live:** Stopping the Wayland desktop in `Phase 1` dropped `nvidia_rs_drm` to **`refcnt=0, holders=0` on iteration 1** (consistent with `Run 095`, where a zero-FLR warm swap from R13.1 to R13.2 dropped `nvidia_rs_drm` to `refcnt=0` on iteration 1 after 40+ minutes of live Wayland desktop use), and `Phase 4` `live_display_verify` likewise exited with `nvidia_rs_drm refcnt=0`.

### Live Dual-Display Verification (`live_display_verify --card /dev/dri/card0 --bonus-2c`: `6 / 6 PASS`)

Executed immediately after reloading R13.2 from Stock `620.85.02` in `Phase 4` (with `DP-5` `3840x2160@239.99Hz` `2Heads1OR` DP 1.4a DSC and `DP-3` `2560x1440@144.00Hz`):

| Test | Scenario | Result | Observed Hardware / DPCD / Vblank Details `[O]` |
|---|---|---|---|
| **Test 1** | Cold / Post-D3 dual-head bring-up without FLR | **PASS** | `DP-3` (CRTC 0 -> `hw0=0x0800`, `bw=0x14`, `4` lanes, `st200=[41,00,77,77,01,01]`, `144.01 Hz` over 24 waits) + `DP-5` (CRTC 1 -> `2Heads1OR` `hw2=0x2000, hw3=0x2000`, `bw=0x1e`, `dsc160=0x01`, `fec120=0x01`, `239.96 Hz` over 30 waits); `rc=0`. |
| **Test 2** | Single-head DP mode switch (`1440p@144 -> 1080p@60 -> 1440p@144`) while `DP-5` active at `4K@240` | **PASS** | `2A`: `DP-3` switched to `bw=0x06` (`59.94 Hz`), `DP-5` held `239.99 Hz` undisturbed. `2B`: `DP-3` restored to `bw=0x14` (`143.69 Hz`), `DP-5` held `239.97 Hz`; `rc=0`. |
| **Bonus 2C** | In-place `8bpc -> 10bpc (XBGR2101010) -> 8bpc (XRGB8888)` on `DP-3` | **PASS** | `10bpc`: `143.96 Hz` (`dt=6.94–6.96 ms`); `8bpc`: `144.00 Hz` (`dt=6.94–6.95 ms`); `DPCD` healthy throughout, `rc=0`. |
| **Test 3** | CRTC 0 (`DP-3`) reconnect while CRTC 1 (`DP-5`) holds `2Heads1OR` `(hw0, hw1)` | **PASS** | `3B`: `DP-5` claimed `[hw0=0x2000, hw1=0x2000]` (`239.98 Hz`). `3C`: `DP-3` dynamically relocated to `hw2` (`[0x2000, 0x2000, 0x0800, 0]`, `DP-3` `144.01 Hz`, `DP-5` `239.61 Hz`, `0 -EBUSY`). `3D`: CRTC 0 disabled cleanly (`[0x2000, 0x2000, 0, 0]`, `DP-5` `239.99 Hz`). |
| **Test 4** | Full DPMS Off (`D3`) -> Wake (`D0`) on both monitors | **PASS** | `4A`: Both sinks entered `DPCD pwr600=0x02 (D3)` (`hw0..3=0`). `4B`: Both woke to `pwr600=0x01 (D0)` with `DP-5` DSC re-latched (`dsc160=0x01`, `fec120=0x01`, `239.97 Hz`) and `DP-3` relocked (`143.99 Hz`), `rc=0`. |
| **Test 5** | Simultaneous Order-B atomic commit (`CRTC 0` single + `CRTC 1` `2Heads1OR`) | **PASS** | Single atomic commit activated `[hw0=0x2000, hw1=0x2000, hw2=0x0800, hw3=0]`; `DP-5` `239.97 Hz` (`dt=4.16–4.18 ms`), `DP-3` `144.02 Hz` (`dt=6.55–7.32 ms`), `rc=0`. |

### Live Ioctl Replay (`replay_live.sh`) & Kernel Health Audit

- **`replay_live.sh` Parity (against repository `620.73.04` stock transcripts on `620.85.02` userspace):**
  - `nvidia-smi-L`: `40` stock steps vs. `41` `nvidia_rs` steps (`97.5%` status, `2` divergences on SMC session classes `0xc639`/`0xc640`, `0`-diff vs. Run `095`).
  - `cuda-basic`: `551` stock steps vs. `563` `nvidia_rs` steps (`99.82%` status, `15` divergences, `0`-diff vs. Run `095`).
  - `nvidia-smi`: `100` stock steps vs. `93` `nvidia_rs` steps (`93.1%` status, `25` divergences — captured desktop-active, so NVML queried active Wayland compositor GPU processes via `0x2080018e` vs. idle `0x73010c` in the `620.73.04` capture).
- **Context Churn & Vulkan Parity:** `ctx_churn` passed `50 / 50` rounds on every sample (`22,667 -> 22,665 MiB` free VRAM delta `2 MiB` on R13.2; `23,728 -> 23,728 MiB` on Stock; `0` failures). Vulkan `vk_full_probe` reported identical `1.4.357` (`292` extensions, `6` queue families) and passed `compute_fill_copy`, `compute_spirv_dispatch`, and bit-exact `64x64` `graphics_offscreen_render` (`4096/4096`) on both drivers.
- **Full `kernel.log` & Taint Audit (`1,110` lines across cold boot, all 6 samples, Stock swap, display suite, and Wayland desktop restore):**
  - **`0`** Xids, **`0`** GSP `0x1006`, **`0`** `IO_PAGE_FAULT`, **`0`** RC errors, **`0`** `x86/PAT` errors, **`0`** BUG/Oops/WARNING, **`0`** flip/disable errors, **`0`** `-EBUSY`, **`0`** `D`-state tasks.
  - **`tainted=12288`** (`4096 + 8192`, oops bit `128` = `0`) unchanged from cold boot through final desktop restore (`DP-3` and `DP-5` `connected / enabled / On`).

---

## Summary of Key Wave 19 R13.2 Engineering Changes (`bdc95f85`) `[A]` + `[R]`

Built on top of the R12.1 + Run `092` display/context-heap baseline (`fbbf3d39` main RM heap GR/Falcon context buffers, `e7a4ddf7` AD102 TSG/channel/mirror caps, `23273432` Run 092 live-verified display fixes):

- **Wave 19 R13 (`O1`–`O9`):**
  - **O1 (UVM CPU PTEs):** Set x86 `_PAGE_DIRTY` on writable managed CPU PTEs, lifting `managed_cpu_full_write` by `+67.5%` (`167.51%` of Paired Stock).
  - **O2 (Sysmem DMA Batching):** Batched `SysmemPageTree` GPU PTE DMA syncs (`hostalloc_64m 104.47%`, `hostregister_64m 114.32%` of Paired Stock).
  - **O3 (Per-Client ZBC Tracking):** Eliminated redundant ZBC RM work on Vulkan startup (`vk_full` ioctl total down to `77.009 ms`, `1.624×` faster than Stock).
  - **O4 (`RmCtrlCache` Fixes & Static Controls):** Fixed `RmCtrlCache` store-drop behavior and extended static v1 caps/info caching (`nvidiactl 0x2a` cut by `-32.678 ms` in `vk_full`).
  - **O5 (`UVM_REGISTER_GPU` Log Gate):** Gated `0x25` `printk` spam on process registration (`-7.2 to -7.6 ms` per process in `bench_quick` / `ctx_churn3`).
  - **O6 + R13.1 (`O(1)` `ROOTS` & `RM_FREE`):** `O(1)` `ROOTS`/`chan_mem` with hi-water bounds and `O(1)` `RM_FREE 0x29` fast paths (`memfree_4k 14.9 us`, `218.79%` of Stock with zero uptime creep).
  - **O7 (Unified `UC-` PAT Sysmem Pool):** Shrinker-backed `160 MiB` unified `UC-` PAT pool (`NV_RS_PAT_MIN_ORDER=5`) with WC `vmap` scrubbing (`ctx_create 34.36 ms`, `157.33%` of Stock; `ctx_churn_50 4,083 ms`, `149.45%` of Stock).
  - **O8 + R13.1 (`O8a`/`O8b`/`O8d` UVM Fault Pipeline & Order Ladder):** Two-stage CE fault-batch pipeline, fused `RevokeGpuVid + WFI + CeCopyToCpu`, remote SYS `KIND=0x06`, `{9..4, 0}` contiguous CPU chunk order ladder (`ChunkOrderMap`), oldest-first `O8a` `-EBUSY` pool drain, lock-free `O8d` `DETACHED_FLUSH_FAILED_TREES` subtable detach, and `r620_faults.rs` LTO `memcpy`/stack fix (`managed_gpu_touch 184.40%` of Stock, `6/6` UVM sweep).
  - **O9 (GMC/BIF System Info Parity):** `system_info_gmc()` PCIe/CoreLogic/BIF parity (`ga10x_adapter.c`, `ga10x_gsp.rs`, `gpu.rs`).
- **DRM Semaphore-Surface Refcount-Leak Fix (`nvidia_rs_drm.c`):** Tracks pending `semsurf` fence waits (`nv_rs_pending_waits`), retains `in_fence`, cancels pending waits on `nv_rs_gem_close_object`, and cleans up stranded `post_wait_queue` entries on `!queued`, eliminating the module refcount leak so `nvidia_rs_drm` drops to `refcnt=0` immediately on compositor exit without a reboot.
- **Wave 19 R13.2 Hardirq Non-Stall Event Delivery (`rmapi_node.c`, `gsp_route.rs`, `chip_arch.rs`):** Keeps hardirq `fast_post_nonstall` active alongside `has_async_waiters` (syncing the fast non-stall table on `0x2080_0301`), skips redundant AD102 single-MSI `TOP_EN_CLEAR/SET` writes, and enforces an unconditional `smp_mb()` after `poll_wait()` with `EPOLLPRI|EPOLLIN` wakeups.
- **Offline Build & Validation Gate `[R]`:** `44 / 44` `validate_all` gates passing, `2,545 / 2,545` Rust unit tests, `73 / 73` kernel unit tests, `38 / 38` display/DRM tests, `0` GOT relocations, `0` `memcpy`/`memset`/`memmove`, `0` SIMD/x87, `largest_stack <= 1,024 B`, IBT enforced.

---

## Upstream Pull Requests

### Already Merged on `origin/master`

| Scope | PR |
|---|---|
| Stage 3/4 R620 `CONVERT_TO_V2` bounds, NVML telemetry, SMC session, R620 display P0, GMC continuation/cmds, `open_items: 0`, UVM fault/IRQ codecs, shared kernel CE channel, DP 1.4a DSC planner | [#1204](https://github.com/nvdriver/nvdriver/pull/1204), [#1212](https://github.com/nvdriver/nvdriver/pull/1212), [#1213](https://github.com/nvdriver/nvdriver/pull/1213), [#1214](https://github.com/nvdriver/nvdriver/pull/1214), [#1224](https://github.com/nvdriver/nvdriver/pull/1224), [#1225](https://github.com/nvdriver/nvdriver/pull/1225), [#1226](https://github.com/nvdriver/nvdriver/pull/1226), [#1231](https://github.com/nvdriver/nvdriver/pull/1231), [#1234](https://github.com/nvdriver/nvdriver/pull/1234), [#1236](https://github.com/nvdriver/nvdriver/pull/1236) |
| Wave 13 sysmem/DMA fast-paths, static RM control cache & GMC RPC spin-poll, lockless leaf-0 non-stall IRQ fast-path, `/sys/module/nvidia_modeset` sysfs compat, and Run `083` R9 field report | [#1305](https://github.com/nvdriver/nvdriver/pull/1305), [#1306](https://github.com/nvdriver/nvdriver/pull/1306), [#1308](https://github.com/nvdriver/nvdriver/pull/1308), [#1310](https://github.com/nvdriver/nvdriver/pull/1310), [#1311](https://github.com/nvdriver/nvdriver/pull/1311) |

### Open Prerequisite PRs Stacked in Tested Build

| Scope | Branch | PR |
|---|---|---|
| `NVA06F` host-side `GET_CONTEXT_ID` and `SET_ERROR_NOTIFIER` controls | `pr/s3-8-nva06f-cpu-channel-controls` | [#1205](https://github.com/nvdriver/nvdriver/pull/1205) |
| Free GSP-RM channels and devices before unmapping client DMA | `pr/fix-gsp-channel-teardown` | [#1227](https://github.com/nvdriver/nvdriver/pull/1227) |
| Pure UVM pushbuffer encoders and managed memory state machine (`S1`–`S6`) | `pr/s4b-1-uvm-push-encoders`, `pr/s4c-1-uvm-managed-core` | [#1230](https://github.com/nvdriver/nvdriver/pull/1230), [#1232](https://github.com/nvdriver/nvdriver/pull/1232) |
| R620 explicit-sync ioctls (`0x1d`/`0x1e`), color management & VRR properties | `pr/ada-display-d2-wayland` | [#1233](https://github.com/nvdriver/nvdriver/pull/1233) |
| Ada `D0b` `readonly_probe`, 620 NVKMS/`ALLOC_MEMORY` ABI, `C67E` FP16 LUT, flip & PRIME scanout | `pr/ada-display-d1` | [#1241](https://github.com/nvdriver/nvdriver/pull/1241) |
| UVM batched 64 KiB dual-PDE sysmem PTEs, lockless `0x2f` & `O(1)` policy span | `pr/wave13-uvm-64k-ptes-policy` | [#1309](https://github.com/nvdriver/nvdriver/pull/1309) |

### Wave 19 R13.2 Changes Under Extraction from `feat/wave13-r13-perf` (`bdc95f85`)

The Wave 19 R13.2 code measured in Run `097` (on top of `origin/master` + the open PRs above and R12.1/Run `092` baseline `23273432`) is being submitted as focused, self-contained PRs:
1. DRM `semsurf` pending-wait cancellation & module refcount-leak fix (`nvidia_rs_drm.c`).
2. Hardirq `fast_post_nonstall` retention alongside async waiters, AD102 single-MSI mask skip, and `poll_wait` `smp_mb()` + `EPOLLPRI`.
3. RM/GSP per-client ZBC tracking, `RmCtrlCache` store-drop fix, `O(1)` `ROOTS` / `RM_FREE`, and `system_info_gmc()` BIF parity (`O3`/`O4`/`O6`/`O9`/`R13.1`).
4. Shrinker-backed unified `UC-` PAT sysmem pool with WC `vmap` scrub (`O7`).
5. UVM x86 `_PAGE_DIRTY` writable CPU PTEs, batched `SysmemPageTree` DMA syncs, gated `0x25` `printk` (`O1`/`O2`/`O5`), and R620 pipelined fault batches + `{9..4, 0}` CPU chunk order ladder + lock-free subtable detach (`O8`/`O8a`/`O8b`/`O8d`).
