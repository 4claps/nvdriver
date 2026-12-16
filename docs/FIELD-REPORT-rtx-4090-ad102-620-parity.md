# Field report: single GeForce RTX 4090 (AD102), Linux 7.3.6: Wave 13 R9 parity vs. True Locked-Stock `620.85.02` and standalone Ada `D2b-v5` `4K@240Hz` display

Status: **observed on physical silicon, 2026-12-10 and 2026-12-11.** This is field evidence measured on the stacked Wave 13 integration tree (`feat/wave13-full-parity` @ `0f8fbb32`), **not** on bare `origin/master` alone (bare `master` does not yet reproduce these numbers until the upstream PR stack below lands).

- **Compute, Vulkan & Media (`Run 083`):** Paired idle headless benchmark comparing **True Locked-Stock `620.85.02`** (`ss0=0x0`, no userspace unlock patches) against **`nvidia_rs` Wave 13 R9** (`feat/wave13-full-parity` @ `0f8fbb32`, `unlock_ada_tensor=0`) under identical thermal pre-conditioning (`<= 38.5 °C`): **`49 / 61` metrics `>= Stock` (`80.3%`)**, **`54 / 61 >= 98%`**, only **`7` metrics `> 2%` slower**, and **`-754.904 ms` (`-23.3%`)** total kernel time across four `ioctl_time.so` profiles (`0` Xid, `0` `x86/PAT` errors, `0` hung tasks).
- **Standalone Ada Display (`D2b-v5`):** Standalone `nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko` driving dual DisplayPort monitors (`2560x1440@144Hz` on `DP-3` and `3840x2160@239.99Hz` `2Heads1OR` DP 1.4a DSC on `DP-5`) with `10bpc` HDR10, dynamic VRR, HW cursor across split heads, and Wayland compositor desktop restore (`0` flip failures, `0` Xids).
- **Open:** Pageable H2D/D2H throughput (`11.66` vs `14.05 GB/s` H2D, `7.17` vs `8.69 GB/s` D2H) due to `CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS` (`attr 88` = `0` vs stock `1`, Linux HMM/SVM gap), plus 5 other metrics `> 2%` slower (including two 0-ioctl sub-microsecond userspace timings).

### Reproducibility & PR Stack Scope

`feat/wave13-full-parity` (`0f8fbb32`) is a local integration branch combining `master` with the open upstream PR stack listed in [Upstream Pull Requests](#upstream-pull-requests) (`#1241`, `#1233`, `#1236`, `#1226`, `#1227`, `#1230`, `#1231`, `#1232`, `#1234`, `#1306`, `#1308`, `#1309`, `#1310`, `#1311`, plus `#1204`, `#1205`, `#1212`, `#1213`) and unsubmitted local Wave 11/12 display/UVM integration work. Because `#1305` is a docs-only PR, bare `origin/master` (or this PR's HEAD) will not reproduce Run `083` directly; reproduction on `master` requires merging the listed upstream PR stack (and remaining display/UVM follow-ups) and re-running the paired `620.85.02` benchmark suite with `unlock_ada_tensor=0` and `gsp_abi=620`.

Tags: `[O]` observed on physical hardware, `[A]` derived from offline analysis / diagnostics (`diag_r9`, `smaps`, `pat_memtype_list`, `gdb` PC sampling).
Host identifiers are redacted (hostnames, user names, LAN IPs, local paths, GPU UUID, monitor serial numbers).

![RTX 4090 61-metric performance vs True Locked-Stock 620.85.02](assets/rtx4090-620-wave13-parity.svg)

---

## Environment & Methodology `[O]`

| Item | Value |
|---|---|
| GPU | 1× `NVIDIA GeForce RTX 4090 (AD102)`, `24564 MiB` VRAM, PCIe Gen4 x16 |
| Host CPU | `AMD Ryzen 7 5800X` |
| OS / Kernel | Linux `7.3.6`, `x86_64` |
| Stock baseline | True Locked-Stock `620.85.02` (`gpu_unlock` removed, `ss0=0x0`) |
| `nvidia_rs` build | Wave 13 R9 (`feat/wave13-full-parity` @ `0f8fbb32`), `unlock_ada_tensor=0`, `gsp_abi=620` |
| Displays (`D2b-v5` restore) | `DP-3`: `2560x1440@144Hz`; `DP-5`: `3840x2160@239.99Hz` (`pclk=2,331.75 MHz`, `2Heads1OR` DP 1.4a DSC) |

### Paired Benchmark Protocol (`083-wave13-r9-parity`)
1. Pre-flight health check (`tainted == 12288`, zero `D`-state tasks), desktop and fan daemon stopped during both timed phases.
2. Clean PCI FLR and symmetric thermal equalization (`<= 38.5 °C`, up to `60 s`) before both Stock (`37.82 °C`) and `nvidia_rs` Wave 13 R9 (`40.33 °C -> 38.05 °C` over `12 s`).
3. Identical 61-metric suite (PyTorch/cuBLAS/cuDNN, CUDA bandwidth, CUDA launch latency, 50-ctx churn, CUDA Driver API & Managed Memory, Vulkan compute/full/startup, NVENC H.264/HEVC/AV1, NVDEC H.264/HEVC) plus 4 `ioctl_time.so` profiles (`vk_full`, `ctx_churn3`, `api_bench`, `bench_quick`).
4. Post-suite read-only `diag_r9` captured strictly **after** all timed benchmarks in both phases so diagnostics never perturb timed measurements.
5. Restored to live Wave 13 R9 standalone desktop (`nvidia_rs.ko` + `nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko` + `nvidia_rs_peermem.ko`, `fbdev=0`, zero boot persistence), verifying `DP-3` and `DP-5` active (`link-status=0`, `tainted` unchanged at `12288`).

---

## Wave 13 R1..R9 Progression `[O]`

Each round ran the identical 61-metric paired RTX 4090 benchmark against True Locked-Stock `620.85.02`:

| Round | Run ID | Commit | `>= Stock` | `>= 98%` | `> 2%` Worse | 4-Profile `ioctl_time.so` | Key Changes |
|---|---|---|---:|---:|---:|---:|---|
| **R1** | `075` | `51dbd8ad` | `40/61` (`65.6%`) | `48/61` | `13` | `3,081.997 ms` | Baseline Wave 13 integration tree |
| **R2** | `076` | `a89f58cd` | `42/61` (`68.9%`) | `47/61` | `14` | `2,994.109 ms` | Clean-first VRAM prescrub, initial RM cache, `O(1)` lazy policy, async CE/PTE overlap |
| **R3** | `077` | `5ef8b297` | `24/61` (`39.3%`) | `34/61` | `27` | `n/a` | Experimental UC sysmem pool + WB retention (regressed) |
| **R4** | `078` | `bcb1cc05` | `38/61` (`62.3%`) | `44/61` | `17` | `2,965.448 ms` | Reverted UC pool/retention, `system_dfl_wq` Linux 7.3+ compat, 2M fault promotion |
| **R5** | `079` | `ccda398a` | `43/61` (`70.5%`) | `50/61` | `11` | `2,559.469 ms` | R620 RPC adaptive spin-poll, UVM NR wakeup fix, top-down TSG ID allocation |
| **R6** | `080` | `a2bed7aa` | `43/61` (`70.5%`) | `52/61` | `9` | `2,498.080 ms` | Compound high-order sysmem alloc/free, `0x2a` RM cache, leaf-0 IRQ fast-path, UVM ioctl stack buf |
| **R7** | `081` | `fcd9cd11` | `42/61` (`68.9%`) | `45/61` | `16` | `2,503.366 ms` | `rem0 != 0 -> IRQ_WAKE_THREAD` fix, batched `release_pages`, modeset sysfs compat |
| **R8** | `082` | `1d57261d` | `47/61` (`77.0%`) | `53/61` | `8` | `2,497.595 ms` | Batched 64 KiB dual-PDE sysmem PTEs per 2M window, `hostalloc`/`dma_batch`/`pin_scan`, local `KernelWatchdog` |
| **R9** | `083` | `0f8fbb32` | **`49/61` (`80.3%`)** | **`54/61`** | **`7`** | **`2,478.482 ms`** | Single-sg DMA fast-path, `O(1)` `shared_range`, local `0x0080_0280`/`0x2080_0119`, lockless `0x2f`, transition-only policy backend |
| *Stock* | `083` | `620.85.02` | — | — | — | `3,233.386 ms` | True Locked-Stock baseline (`ss0=0x0`) |

---

## Complete 61-Metric Results (`Run 083`) `[O]`

- **Scorecard:** `49 / 61 >= Stock` (`80.3%`), `54 / 61 >= 98%`, `12` worse than stock (`7 > 2%` slower).
- **Round 9 breakthroughs:**
  - `managed_alloc_256m` beats Stock (`25.0` vs `27.7 us`, `110.80%`; policy ioctls `0x2b`/`0x2d`/`0x2f` dropped from `200 us` to `44 us` vs Stock `49 us`).
  - `hostalloc_64m` beats Stock (`26,706.6` vs `27,648.0 us`, `103.52%`) and `hostregister_64m` reaches `2,886.9` vs `3,262.8 us` (`113.02%`).
  - All `3/3` `cuda_launch` microbenchmarks, `7/7` `cuda_bw` PCIe pinned/zero-copy paths, `3/3` Vulkan probes, and `5/5` NVENC/NVDEC media codecs beat Stock.
  - Telemetry & health: both Stock and Wave 13 R9 boosted identically to `2715 MHz` GPC / `10501 MHz` memory (`41.02 °C` / `76.86 W` vs `42.48 °C` / `74.99 W`), `ctx_churn` passed with `0 MiB` / `2 MiB` delta, Vulkan reported `1.4.357` (`292` extensions, `6` queue families) on both, and all audits recorded `0` Xid, `0` `gsp1006`, `0` RC, `0` IOMMU, `0` `x86/PAT`, `0` `kwarn`, `0` `modeset_unk`, and `tainted` unchanged at `12288`.

| # | Group | Metric | Stock `620.85.02` | `nvidia_rs` Wave 13 R9 | Unit | Dir | Perf vs. Stock | Status |
|---:|---|---|---:|---:|---|---|---:|---|
| 1 | `pytorch` | `matmul_fp32_tflops` | `54.42` | `54.22` | `TFLOPS` | ↑ | 99.63% (near) | PASS |
| 2 | `pytorch` | `matmul_tf32_tflops` | `85.57` | `87.03` | `TFLOPS` | ↑ | **101.71%** | PASS |
| 3 | `pytorch` | `matmul_fp16_tflops` | `163.68` | `162.61` | `TFLOPS` | ↑ | 99.35% (near) | PASS |
| 4 | `pytorch` | `matmul_bf16_tflops` | `165.11` | `165.79` | `TFLOPS` | ↑ | **100.41%** | PASS |
| 5 | `pytorch` | `vram_copy_gbs` | `899.78` | `908.03` | `GB/s` | ↑ | **100.92%** | PASS |
| 6 | `pytorch` | `h2d_pinned_gbs` | `21.5` | `22.64` | `GB/s` | ↑ | **105.30%** | PASS |
| 7 | `pytorch` | `d2h_pinned_gbs` | `23.39` | `23.66` | `GB/s` | ↑ | **101.15%** | PASS |
| 8 | `pytorch` | `h2d_pageable_gbs` | `14.05` | `11.66` | `GB/s` | ↑ | 82.99% (below) | PASS |
| 9 | `pytorch` | `d2h_pageable_gbs` | `8.69` | `7.17` | `GB/s` | ↑ | 82.51% (below) | PASS |
| 10 | `pytorch` | `launch_us` | `4.29` | `4.06` | `us` | ↓ | **105.67%** | PASS |
| 11 | `pytorch` | `launch_sync_us` | `8.12` | `7.94` | `us` | ↓ | **102.27%** | PASS |
| 12 | `pytorch` | `transformer_train_tokens_per_s` | `164,827.37` | `164,968.52` | `tok/s` | ↑ | **100.09%** | PASS |
| 13 | `pytorch` | `convnet_train_images_per_s` | `1,088.04` | `1,091.15` | `img/s` | ↑ | **100.29%** | PASS |
| 14 | `cuda_bw` | `h2d pinned sync` | `21.3` | `24.1` | `GB/s` | ↑ | **113.15%** | PASS |
| 15 | `cuda_bw` | `d2h pinned sync` | `23.2` | `24.5` | `GB/s` | ↑ | **105.60%** | PASS |
| 16 | `cuda_bw` | `h2d pinned async` | `21.3` | `24.1` | `GB/s` | ↑ | **113.15%** | PASS |
| 17 | `cuda_bw` | `d2h pinned async` | `23.2` | `24.5` | `GB/s` | ↑ | **105.60%** | PASS |
| 18 | `cuda_bw` | `h2d wc async` | `18.4` | `24.4` | `GB/s` | ↑ | **132.61%** | PASS |
| 19 | `cuda_bw` | `d2h wc async` | `22.0` | `24.3` | `GB/s` | ↑ | **110.45%** | PASS |
| 20 | `cuda_bw` | `d2h SM zero-copy write` | `17.7` | `18.7` | `GB/s` | ↑ | **105.65%** | PASS |
| 21 | `cuda_launch` | `enqueue_us` | `1.551` | `1.507` | `us` | ↓ | **102.92%** | PASS |
| 22 | `cuda_launch` | `stream_us` | `1.525` | `1.483` | `us` | ↓ | **102.83%** | PASS |
| 23 | `cuda_launch` | `sync_us` | `3.954` | `3.924` | `us` | ↓ | **100.76%** | PASS |
| 24 | `cuda_churn` | `ctx_churn_50_wall_ms` | `6,118` | `4,605` | `ms` | ↓ | **132.86%** | PASS |
| 25 | `cuda_api` | `init_plus_first_ctx` | `161.4` | `127.8` | `ms` | ↓ | **126.29%** | PASS |
| 26 | `cuda_api` | `ctx_create` | `54.94` | `41.4` | `ms` | ↓ | **132.71%** | PASS |
| 27 | `cuda_api` | `memalloc_4k` | `43.8` | `11.2` | `us` | ↓ | **391.07%** | PASS |
| 28 | `cuda_api` | `memfree_4k` | `32.5` | `15.6` | `us` | ↓ | **208.33%** | PASS |
| 29 | `cuda_api` | `memalloc_1m` | `43.1` | `11.2` | `us` | ↓ | **384.82%** | PASS |
| 30 | `cuda_api` | `memalloc_64m` | `1,109.20` | `59.9` | `us` | ↓ | **1851.75%** | PASS |
| 31 | `cuda_api` | `memalloc_1g` | `1,649.70` | `82.0` | `us` | ↓ | **2011.83%** | PASS |
| 32 | `cuda_api` | `hostalloc_4k` | `1,862.50` | `737.2` | `us` | ↓ | **252.65%** | PASS |
| 33 | `cuda_api` | `hostalloc_64m` | `27,648` | `26,706.60` | `us` | ↓ | **103.52%** | PASS |
| 34 | `cuda_api` | `hostregister_64m` | `3,262.80` | `2,886.90` | `us` | ↓ | **113.02%** | PASS |
| 35 | `cuda_api` | `h2d_4b` | `3.91` | `3.91` | `us` | ↓ | **100.00%** | PASS |
| 36 | `cuda_api` | `d2h_4b` | `3.92` | `3.89` | `us` | ↓ | **100.77%** | PASS |
| 37 | `cuda_api` | `h2d_4k` | `4.18` | `4.18` | `us` | ↓ | **100.00%** | PASS |
| 38 | `cuda_api` | `d2h_4k` | `4.0` | `3.91` | `us` | ↓ | **102.30%** | PASS |
| 39 | `cuda_api` | `h2d_64k` | `7.09` | `6.97` | `us` | ↓ | **101.72%** | PASS |
| 40 | `cuda_api` | `d2h_64k` | `6.43` | `6.26` | `us` | ↓ | **102.72%** | PASS |
| 41 | `cuda_api` | `h2d_pageable_4k` | `3.8` | `3.75` | `us` | ↓ | **101.33%** | PASS |
| 42 | `cuda_api` | `managed_alloc_256m` | `27.7` | `25.0` | `us` | ↓ | **110.80%** | PASS |
| 43 | `cuda_api` | `managed_gpu_touch` | `9.53` | `16.38` | `GB/s` | ↑ | **171.88%** | PASS |
| 44 | `cuda_api` | `managed_gpu_retouch` | `1,001.83` | `1,000.63` | `GB/s` | ↑ | 99.88% (near) | PASS |
| 45 | `cuda_api` | `managed_cpu_touch` | `415.65` | `411.31` | `GB/s` | ↑ | 98.96% (near) | PASS |
| 46 | `cuda_api` | `managed_cpu_full_read` | `21.7` | `21.76` | `GB/s` | ↑ | **100.28%** | PASS |
| 47 | `cuda_api` | `managed_cpu_full_write` | `14.91` | `14.89` | `GB/s` | ↑ | 99.87% (near) | PASS |
| 48 | `cuda_api` | `event_create_destroy` | `0.12` | `0.2` | `us` | ↓ | 60.00% (below) | PASS |
| 49 | `cuda_api` | `event_record_sync` | `4.1` | `4.32` | `us` | ↓ | 94.91% (below) | PASS |
| 50 | `cuda_api` | `stream_create_destroy` | `0.6` | `1.1` | `us` | ↓ | 54.55% (below) | PASS |
| 51 | `cuda_api` | `module_load` | `16.1` | `16.5` | `us` | ↓ | 97.58% (below) | PASS |
| 52 | `cuda_api` | `blocking_ctx_launch_sync` | `10.7` | `9.9` | `us` | ↓ | **108.08%** | PASS |
| 53 | `cuda_api` | `blocking_event_launch_sync` | `10.1` | `10.7` | `us` | ↓ | 94.39% (below) | PASS |
| 54 | `vulkan` | `vk_compute_probe_wall_ms` | `187` | `147` | `ms` | ↓ | **127.21%** | PASS |
| 55 | `vulkan` | `vk_full_probe_wall_ms` | `190` | `145` | `ms` | ↓ | **131.03%** | PASS |
| 56 | `vulkan` | `vulkaninfo_wall_ms` | `285` | `139` | `ms` | ↓ | **205.04%** | PASS |
| 57 | `nvenc` | `nvenc_h264_nvenc_fps` | `311.53` | `337.84` | `fps` | ↑ | **108.45%** | PASS |
| 58 | `nvenc` | `nvenc_hevc_nvenc_fps` | `301.2` | `327.15` | `fps` | ↑ | **108.62%** | PASS |
| 59 | `nvenc` | `nvenc_av1_nvenc_fps` | `304.57` | `334.82` | `fps` | ↑ | **109.93%** | PASS |
| 60 | `nvdec` | `nvdec_h264_cuvid_fps` | `487.01` | `531.91` | `fps` | ↑ | **109.22%** | PASS |
| 61 | `nvdec` | `nvdec_hevc_cuvid_fps` | `696.06` | `808.63` | `fps` | ↑ | **116.17%** | PASS |

### Remaining Metrics `> 2%` Below Stock (`7 / 61`) `[O]` + `[A]`
1. **`stream_create_destroy` (`1.1` vs `0.6 us`) & `event_create_destroy` (`0.20` vs `0.12 us`):** Sub-microsecond 0-ioctl userspace object pool timings inside `libcuda.so`.
2. **`h2d_pageable_gbs` (`11.66` vs `14.05 GB/s`) & `d2h_pageable_gbs` (`7.17` vs `8.69 GB/s`):** Explained by `diag_r9` `attr 88` (`1` stock vs `0` `nvidia_rs`; see below).
3. **`blocking_event_launch_sync` (`10.7` vs `10.1 us`), `event_record_sync` (`4.32` vs `4.10 us`), `module_load` (`16.5` vs `16.1 us`):** Within `0.22–0.60 us` of stock.

---

## Kernel Ioctl Profiles (`ioctl_time.so`) `[O]`

Across all four instrumented `ioctl_time.so` workloads, `nvidia_rs` Wave 13 R9 reduced aggregate kernel ioctl time by **`-754.904 ms` (`-23.3%`)** while executing virtually identical ioctl counts (`12,243` vs `12,251` calls):

| Profile | Stock `620.85.02` | `nvidia_rs` Wave 13 R9 | Delta | Key Drivers |
|---|---:|---:|---:|---|
| **`vk_full`** | `118.469 ms` (`1,450` calls) | `88.771 ms` (`1,437` calls) | **`-29.698 ms` (`-25.1%`)** | `nvidiactl 0x2a` `-17.041 ms`, `0x29` `-3.740 ms`, `0x2b` `-3.329 ms`, `0x4a` `-2.865 ms` |
| **`ctx_churn3`** | `358.420 ms` (`1,551` calls) | `279.017 ms` (`1,552` calls) | **`-79.403 ms` (`-22.2%`)** | `nvidia-uvm 0x1c` `-21.406 ms`, `nvidia-uvm 0x25` `-7.185 ms`, `nvidiactl 0x29` `-4.327 ms` |
| **`api_bench`** | `2,402.100 ms` (`8,653` calls) | `1,812.534 ms` (`8,652` calls) | **`-589.566 ms` (`-24.5%`)** | `nvidia-uvm 0x1b` `-156.367 ms`, `nvidia-uvm 0x1c` `-116.064 ms`, `nvidia0 0x27` `-79.907 ms`, `nvidiactl 0x29` `-17.929 ms` |
| **`bench_quick`** | `354.397 ms` (`597` calls) | `298.160 ms` (`602` calls) | **`-56.237 ms` (`-15.9%`)** | `nvidia0 0x27` `-24.665 ms`, `nvidiactl 0x2a` `-9.752 ms`, `nvidia-uvm 0x1b` `-7.707 ms`, `nvidia-uvm 0x25` `-7.546 ms` |
| **Total (4 profiles)** | **`3,233.386 ms`** (`12,251` calls) | **`2,478.482 ms`** (`12,243` calls) | **`-754.904 ms` (`-23.3%`)** | Zero slow `0x2a` outliers in `vk_full` / `bench_quick` |

---

## Post-Suite `diag_r9` Diagnostics `[O]` + `[A]`

Captured strictly after all timed runs in both phases:

1. **`cuDeviceGetAttribute(1..145)` (`143 / 145` bit-exact):**
   - Only two attributes differed out of 145:
     - **`attr 88` (`CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS`):** `1` on Stock `620.85.02` vs `0` on `nvidia_rs` Wave 13 R9. Because Linux HMM/SVM is not yet enabled on the GMCAPI/UVM path, PyTorch falls back on pageable `H2D`/`D2H` transfers (`11.66` vs `14.05 GB/s` H2D; `7.17` vs `8.69 GB/s` D2H).
     - **`attr 113`:** `0` on Stock vs `1` on `nvidia_rs`.
2. **Doorbell `64 KiB` `/dev/nvidia0` VMA & PAT (`100%` bit-exact):**
   - Both Stock and `nvidia_rs` map the `64 KiB` `-w-s` `/dev/nvidia0` doorbell VMA over `[0xfbbb0000-0xfbbc0000]` in `/sys/kernel/debug/x86/pat_memtype_list` with `uncached-minus` (`UC-`).
   - `/dev/nvidiactl` `2048 kB` sysmem staging VMAs match across both drivers (`0.22–0.33 GB/s` CPU read on uncached/WC staging buffers vs `29.6–55.5 GB/s` on WB sysmem pools).
3. **Synchronous 512 MiB `cuMemcpyHtoD_v2` / `cuMemcpyDtoH_v2` (`98.9%` parity):**
   - `H2D_512M_written`: `69.392 ms` (`7.74 GB/s`) on `nvidia_rs` vs `68.588 ms` (`7.83 GB/s`) on Stock (`98.9%` parity).
   - `H2D_512M_unwritten`: `111.424 ms` (`4.82 GB/s`) on `nvidia_rs` vs `112.067 ms` (`4.79 GB/s`) on Stock (`100.6%`).
   - `D2H_512M_written`: `69.467 ms` (`7.73 GB/s`) on `nvidia_rs` vs `66.159 ms` (`8.11 GB/s`) on Stock (`95.2%`).
   - `gdb -batch` PC sampling during the `cuMemcpyHtoD_v2(512M)` loop confirmed `[A]` both drivers execute the identical `libcuda.so` `movaps` + `movntps` non-temporal streaming loop targeting a `2048 kB` `/dev/nvidiactl` staging VMA.

---

## Standalone Ada Display (`D2b-v5`) & `4K@239.99Hz` `2Heads1OR` Summary `[O]`

Using standalone `nvidia_rs.ko` + `nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko` + `nvidia_rs_peermem.ko` (`fbdev=0`, zero stock display modules):

- **Desktop restore after Run `083`:** Dual-head DP active on `DP-3` (`2560x1440@144Hz`, `enabled`, `dpms=On`, `link-status=0`) and `DP-5` (`3840x2160@239.99Hz`, `enabled`, `dpms=On`, `link-status=0`); DP 1.4a DSC on `head=2` (`10bpc`, `bpp=10.6250`, `8` slices, `4` lanes, `bw=0x1e`, `tu=64`, `wm=23`); Wayland session + `lactd` active, `/sys/module/nvidia_modeset` symlinked to `nvidia_rs_modeset` (`initstate=live`), `0` Xid, `0` `x86/PAT`, `0` `flip_fail`, `0` `modeset_unk`, `tainted` unchanged at `12288`.
- **Hardware verification (`D4 2Heads1OR 4K@240Hz` probe, `072c` / `072e`):**
  - `3840x2160@239.99Hz` (`pclk=2,331.75 MHz > 2.0 GHz` `2Heads1OR` threshold) 8bpc SDR DSC modeset + initial flip event passed.
  - HW cursor sweep across left and right `2Heads1OR` halves passed (`6/6`).
  - Dynamic VRR `0 -> 1 -> 0` on active `4K@240Hz` `2Heads1OR` passed (`10/10` flips).
  - `4K@240Hz` `10bpc` HDR10 (`ST2084` + `BT2020_RGB`) `2Heads1OR` DSC + `30/30` flips (`121.9 ms`, `246.1 Hz`, `link-status=0`) passed.
  - Dual-head simultaneous `DP-3` (`1440p@144Hz`, `15/15` flips) + `DP-5` (`4K@240Hz` HDR10 on hardware head pair `(2,3)`, `20/20` flips) passed.

---

## Upstream Pull Requests

### Wave 13 Performance & Kernel Compatibility PRs (from Run `083`)

| Scope | Branch | PR |
|---|---|---|
| Sysmem high-order alloc/free, `os_lock_user_pages`, single-sg/batched DMA & x86 CPU cache info | `pr/wave13-sysmem-dma-fastpaths` | [#1306](https://github.com/nvdriver/nvdriver/pull/1306) |
| Static RM control cache, local CPU-RM controls & R620 GMC RPC spin-poll | `pr/wave13-rm-ctrl-cache-rpc` | [#1308](https://github.com/nvdriver/nvdriver/pull/1308) |
| UVM batched 64 KiB dual-PDE sysmem PTEs, 2M/4K external/sempool maps, lockless `0x2f` & `O(1)` policy | `pr/wave13-uvm-64k-ptes-policy` | [#1309](https://github.com/nvdriver/nvdriver/pull/1309) |
| Lockless leaf-0 non-stall IRQ fast-path, `rem0` wakeup fix & Linux 7.3+ `system_dfl_wq` | `pr/wave13-nonstall-irq-fastpath` | [#1310](https://github.com/nvdriver/nvdriver/pull/1310) |
| `/sys/module/nvidia_modeset` sysfs compat symlink | `pr/wave13-modeset-sysfs-compat` | [#1311](https://github.com/nvdriver/nvdriver/pull/1311) |
| RTX 4090 Run `083` visual benchmark chart & field report | `pr/field-report-rtx4090-620-parity` | [#1305](https://github.com/nvdriver/nvdriver/pull/1305) |

### Existing Open Ada Display & Stage 3/4 PRs Referenced

| Scope | Branch | PR |
|---|---|---|
| Ada `D0b` `readonly_probe`, 620 NVKMS/`ALLOC_MEMORY` ABI, `C67E` FP16 LUT, flip & PRIME scanout | `pr/ada-display-d1` | [#1241](https://github.com/nvdriver/nvdriver/pull/1241) |
| Stock-exact DP 1.4a DSC planner, PPS encoder & EVO3/EVO4 modeset wiring | `pr/ada-display-d2-dsc` | [#1236](https://github.com/nvdriver/nvdriver/pull/1236) |
| R620 explicit-sync ioctls (`0x1d`/`0x1e`), color mgmt & VRR properties | `pr/ada-display-d2-wayland` | [#1233](https://github.com/nvdriver/nvdriver/pull/1233) |
| Shared kernel CE channel constructor for R580 and GMCAPI | `pr/s4b-2-kernel-ce-channel` | [#1234](https://github.com/nvdriver/nvdriver/pull/1234) |
| Pure UVM pushbuffer encoders, fault/IRQ codecs & managed memory state machine (`S1`–`S6`) | `pr/s4b-1-uvm-push-encoders`, `pr/s4c-2-uvm-fault-irq-codecs`, `pr/s4c-1-uvm-managed-core` | [#1230](https://github.com/nvdriver/nvdriver/pull/1230), [#1231](https://github.com/nvdriver/nvdriver/pull/1231), [#1232](https://github.com/nvdriver/nvdriver/pull/1232) |
| Close remaining `620.85.02` RM controls & free GSP-RM channels before unmapping client DMA | `pr/s4a-3-620-open-items-zero`, `pr/fix-gsp-channel-teardown` | [#1226](https://github.com/nvdriver/nvdriver/pull/1226), [#1227](https://github.com/nvdriver/nvdriver/pull/1227) |
| Stage 3 R620 `CONVERT_TO_V2` bounds, `NVA06F` host controls, NVML telemetry & SMC session parity | `pr/s3-4a-v1-convert-bounds`, `pr/s3-8-nva06f-cpu-channel-controls`, `pr/nvml-telemetry-parity`, `pr/rmapi-smc-session-parity` | [#1204](https://github.com/nvdriver/nvdriver/pull/1204), [#1205](https://github.com/nvdriver/nvdriver/pull/1205), [#1212](https://github.com/nvdriver/nvdriver/pull/1212), [#1213](https://github.com/nvdriver/nvdriver/pull/1213) |
