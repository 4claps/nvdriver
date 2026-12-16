# Field report: single GeForce GTX 1080 FE (GP104, `10de:1b80`, 8 GB GDDR5X), Arch-based Linux 7.3.7 — signed-PMU runtime, `gp10x_mclk_p0=3` (`4513 MHz`), GDDR5X VRAM SDC gate, `llama-bench` parity, and architecture audit

Status: **working on live silicon (warm handoff)** (signed-PMU CUDA runtime, `gp10x_mclk_p0=3` (`4513 MHz` observed via `hwmon`, `4509 MHz` hardware counter `4c4701d1`), NVML/`nvidia-smi`, `hwmon`, full `7168 MiB x 3` GDDR5X VRAM silent-data-corruption gate with 0 bit-flips, `llama-bench` throughput parity, and clean rollback to stock `580.196.11`).
Written 2026-12-15 against branch `feat/gp104-gtx1080-gddr5x-qualification` at base commit `aaeb3499` (Pascal signed-PMU + GTX 1080 MCLK P0 + FLL params stack, module `0.2.0`). Note on branch provenance: `aaeb3499` sits **107 commits ahead / 634 commits behind** `origin/master` (`ac1dd0bb`), so `v0.3.2` security fixes (`2294243b`) and `tools/test_kernel_unit.sh` are not present on this branch.
Evidence categories are tagged `[O]` (observed on live silicon), `[A]` (static analysis of repository sources), and `[E]` (executed offline against the local GTX 1080 FE VBIOS ROM dump).

Host identifiers are redacted (hostname, GPU UUID, serial number, local user paths).

---

## Environment

- **GPU:** 1x NVIDIA GeForce GTX 1080 Founders Edition (`GP104`, `10de:1b80`, subsys `10de:119e`), 8 GiB GDDR5X (`8107 MiB` usable in CUDA under stock vs `7680 MiB` under `nvidia_rs`), compute capability 6.1, VBIOS `86.04.17.00.01`, headless.
- **OS / Toolchain:** Arch-based Linux, kernel `7.3.7-arch1-1`, x86_64, userspace NVIDIA `580.196.11`, pinned `rustc 1.100.0`.
- **nvdriver:** `aaeb3499` (`0.2.0` Pascal stack), `make modules` against kernel `7.3.7-arch1-1`.
  `tools/check_kernel_module.py` passed (`"passed": true`, `largest_conservative_function_stack_bytes: 1016`, `ibt_gate_enforced: true`, `data_relocations_to_code: 336`, `data_relocation_targets_without_endbr: 0`, `no_SIMD_x87_registers: true`, `no_unsupported_GOT_relocations: true`, `no_Rust_object_calls_to_memcpy_memset_memmove: true`).
- **Module parameters for `nvidia_rs.ko` live run:** `runtime_engines=1 pci_target=0000:01:00.0 driver_version=580.196.11 gp107_pmu_runtime_clock_control=1 gp104_runtime_boost=1 gp10x_mclk_p0=3`.

---

## Offline Validation Gate (`rustc 1.100.0`)

| Check | Result | Notes |
|---|---|---|
| `cargo fmt --all -- --check` | PASS | Clean formatting across workspace |
| `cargo clippy --workspace --all-targets -- -D warnings` | PASS | Zero warnings |
| `cargo test --workspace` | PASS | `nv-rs-abi`: 2 passed; `nv-rs-core`: 2008 passed, 3 ignored (GV100 oracle tests) |
| `make modules` | PASS | Built `kernel-open/nvidia_rs.ko` for `7.3.7-arch1-1` |
| `python3 tools/check_kernel_module.py` | PASS | `largest_stack: 1016 B`, `IBT: enforced`, 0 `memcpy`/`memset`/`memmove`, 0 SIMD |
| `NV_RS_KERNEL_IBT=1 python3 -m unittest discover -s tests/kernel-module-gate -v` | PASS | 37/37 tests OK |
| `tools/test_kernel_unit.sh` | N/A | Absent on this `0.2.0` branch (introduced later on `origin/master`) |
| `tools/gddr5x_vram_gate.py --self-test` + `tests/offline/test_gddr5x_vram_gate.py` | PASS | `addr_xor` 256 MiB filled in `0.440 s`; 22/22 unit tests OK |

---

## VRAM SDC Gate & Stock vs `nvidia_rs` Benchmarks `[O]`

### 1. GDDR5X VRAM Silent-Data-Corruption Gate (`tools/gddr5x_vram_gate.py`) `[O]`

Command: `python3 tools/gddr5x_vram_gate.py --size-mib 7168 --chunk-mib 256 --passes 3 --d2d-iters 20 --check-multi-ctx`
Patterns: `zero`, `ones`, `aa55`, `55aa`, `addr_xor`. Host transfers use page-locked `cuMemHostAlloc` buffers. D2D bandwidth follows the `2x_read_plus_write_decimal_gbps` convention (`2 * nbytes / elapsed / 1e9`), covering all 28 chunks (`28 * 256 MiB = 7168 MiB`) per pass.

| Metric | Stock `580.196.11` | `nvidia_rs.ko` (`aaeb3499`, `mclk_p0=3`) | Delta |
|---|---:|---:|---:|
| Usable CUDA VRAM | `8107 MiB` | `7680 MiB` | `-427 MiB` |
| Tested VRAM / D2D Chunks Covered | `7168 MiB` (`28/28`) | `7168 MiB` (`28/28`) | Parity |
| `alloc_ms` (28 x 256 MiB) | `2.21 ms` | `0.87 ms` | `-60.6%` |
| `h2d_gbps` (pinned host) | `12.23 GB/s` | `11.71 GB/s` | `-4.3%` |
| `d2h_gbps` (pinned host) | `12.46 GB/s` | `12.20 GB/s` | `-2.1%` |
| `d2d_gbps_median` (`2x` read+write) | `236.41 GB/s` | `237.91 GB/s` | `+0.6%` |
| `d2d_gbps_p10` (`2x` read+write) | `235.05 GB/s` | `236.80 GB/s` | `+0.7%` |
| `d2d_payload_gbps_median` (`1x`) | `118.21 GB/s` | `118.96 GB/s` | `+0.6%` |
| `bit_flips_detected` | `0` | `0` | PASS |
| `--check-multi-ctx` | PASS | PASS | PASS |
| Measured wall time | `106.77 s` | *(within 180 s timeout)* | — |

### 2. `llama-bench` (`qwen35 2B Q8_0`, `-p 512 -n 128 -r 3 -o json`) `[O]`

Note: On 2026-12-15, the stock driver ran with an active `power.limit` of `130.00 W` (host `nvidia-powerlimit.service`), whereas an earlier stock baseline recorded on 2026-12-14 ran at the card's `180.00 W` rated TGP. Under `nvidia_rs.ko`, `gp104_boost3_in_scope` currently excludes `0x1b80_10de`, so the GPU runs at its fixed rated boost clock (`1733 MHz` GPC reported by `hwmon`) rather than Boost 3.0 dynamic bins (`1860 MHz` observed on stock).

| Configuration | Active Clocks / Power Limit | `pp512` (t/s) | `tg128` (t/s) |
|---|---|---:|---:|
| Stock `580.196.11` (2026-12-15, current run) | `P0`, `1860 MHz` GPC / `5005 MHz` MEM, `130.00 W` cap | `3256.64 +/- 4.79` | `85.41 +/- 0.05` |
| Stock `580.196.11` (2026-12-14, prior baseline) | `P0`, `5005 MHz` MEM, `180.00 W` TGP | `3590.75 +/- 8.44` | `86.40 +/- 0.03` |
| `nvidia_rs.ko` (`aaeb3499`, `mclk_p0=3`, `boost=1`) | `1733 MHz` GPC (`hwmon`), `4513 MHz` MEM (`hwmon`, `4509 MHz` counter `4c4701d1`) | `3455.44 +/- 8.29` | `84.50 +/- 0.19` |

### 3. Live `hwmon` & `nvidia-smi` Telemetry Gaps Under `nvidia_rs` `[O]`

- **`hwmon` (`0000:01:00.0`) during VRAM gate & post-`llama-bench`:**
  - `temp1_input`: `42000` mC (`42.0 C`) before VRAM gate -> `61000` mC (`61.0 C`) after VRAM gate -> `66000` mC (`66.0 C`) after `llama-bench`.
  - `in0_input`: `943` mV; `gpc_clock_mhz`: `1733`; `mem_clock_mhz`: `4513`; `gpu_util_pct`: `0` (idle) / `48` (post-`llama-bench`); `mem_util_pct`: `0`.
  - `power1_average`, `power1_cap`, `temp1_max`, `temp1_crit`, `pstate`: `-ENODATA` (`null`) because INA3221 PMGR telemetry is gated behind `gp104_boost3_in_scope`.
  - Note (`[O]` + `[A]`):
    - `[O]` Hardware MCLK counter bringup note `4c4701d1` moved from `0x00062a00` (`404 MHz`, P8) to `0x0044cd3c` (`4509 MHz`, consistent with `hwmon mem_clock_mhz = 4513`), with final PLL registers `0x132024 = 0x00063a01` and `0x132004 = 0x00011101` (`4c4701d2` / `4c4701d5`).
    - `[A]` In `src/nvidia/src/gpu/gp104_mclk.rs`, `SEQ_1080_P8_TO_P0_A` (lines 1195-1198) programs `0x132024 = 0x00053301` (`N=51, PL=5, SDM=-843`) + `0x132004 = 0x00011201` (`N=18`, ~`5000 MHz` P0), and `SEQ_1080_P8_TO_P0_B` (lines 1233-1236) then switches to `0x132024 = 0x00063a01` (`N=58, PL=6, SDM=+3130`) + `0x132004 = 0x00011101` (`N=17`, ~`4509-4513 MHz`), matching NVIDIA's stock GeForce CUDA P2 memory clock (`4513 MHz` / `9.0 Gbps` GDDR5X) entered during the original 15 s CUDA mmiotrace. The counter agrees with `hwmon` on `nvidia_rs`. The VRAM gate recorded similar D2D throughput (`237.91` vs `236.41 GB/s`) but no stock memory clock. The `5005 MHz` stock reading is from `llama-bench`. Neither the stock P-state during the gate nor additional D2D bandwidth can be inferred from these measurements.
- **`nvidia-smi` (inside mount namespace):** `NVIDIA GeForce GTX 1080, 580.196.11, P0, 1480 MHz, 1251 MHz, 300.00 W, [N/A], 40` (clocks, power draw, and power limit reported through NVML remain placeholder/unwired for `0x1b80`).

---

## GP104 (`10de:1b80`) Architectural Findings `[A]` & `[E]`

### 1. `gddr5x_timing_profile` (`#171`) is dead code on signed-PMU and conflicts with `gp104_mclk` `[A]`

1. **Early-return bypass (`src/nvidia/kernel/adapter_start.rs`):**
   - Lines `3026-3031` (`boot_maxwell_pascal_pre_gsp_inner`): when `runtime` (`runtime_engines=1`) is active on `ChipId::Gp102 | ChipId::Gp104 | ChipId::Gp106 | ChipId::Gp107`, `try_gp107_signed_runtime_with_pcie(lease, profile)` returns `Ok(true)` and exits via **`return Ok(())` at line `3030`**.
   - Lines `3133-3154`: `apply_opt_in_gddr5x_timings(pci, &mut guard)` sits after that `return`, so `gddr5x_timing_profile` / `gddr5x_timing_map` never execute on any live CUDA/signed-PMU Pascal boot.
2. **Direct register overwrite in PMU MCLK scripts (`0x009a029c` `FBPA_CONFIG3`, `0x009a02a0` `FBPA_CONFIG4`):**
   Even if called earlier during adapter start, every MCLK P-state transition script unconditionally rewrites `FBPA_CONFIG3` (`t0` in bits `[16:9]`) and `FBPA_CONFIG4` (`t1` in bits `[20:15]`):

| Symbol | Target Board | Line(s) | `0x009a029c` (`CONFIG3`) | Decoded `t0` | `0x009a02a0` (`CONFIG4`) | Decoded `t1` |
|---|---|---:|---:|---:|---:|---:|
| `gp104_mclk::SEQ_P8_TO_P0` | GTX 1070 Ti (`1b82`, GDDR5) | 340-341 | `0x2300_40ec` | `32` | `0xd584_0032` | `8` |
| `gp104_mclk::SEQ_P2_TO_P5_A` | GTX 1070 Ti (`1b82`, GDDR5) | 409 | `0x2200_18ac` | `12` | `0xd361_8032` | `3` |
| `gp104_mclk::SEQ_P5_TO_P8` | GTX 1070 Ti (`1b82`, GDDR5) | 474 | `0x2200_18ec` | `12` | *(unchanged)* | — |
| `gp104_mclk::SEQ_COLD_P8_TO_P0` | GTX 1070 Ti (`1b82`, GDDR5) | 738 | `0x2300_40ec` | `32` | `0xd584_0032` | `8` |
| `gp104_mclk::SEQ_1080_P8_TO_P0_A` | GTX 1080 (`1b80`, GDDR5X) | 1206 | `0x2200_294a` | `20` | `0x6d83_0032` | `6` |
| `gp104_mclk::SEQ_1080_P0_TO_P5` | GTX 1080 (`1b80`, GDDR5X) | 1272-1273 | `0x2200_194a` | `12` | `0xd361_8032` | `3` |
| `gp104_mclk::SEQ_1080_COLD_P8_TO_P0` | GTX 1080 (`1b80`, GDDR5X) | 1557 | `0x2200_294a` | `20` | `0x6d83_0032` | `6` |
| `gp10x_mclk_p0::build_seq2_p8_to_p0` | GTX 1080 Ti (`1b06`, GDDR5X) | 627-628 | `0x2200_314a` | `24` | `0x6d83_0032` | `6` |
| `gp10x_mclk_p0::build_seq3_p0_to_p5` | GTX 1080 Ti (`1b06`, GDDR5X) | 795-796 | `0x2200_194a` | `12` | `0xd361_8032` | `3` |

3. **Safe upstream fix design `[A]`:**
   - Leave P8/P5/P0 MCLK PMU scripts intact so `405 MHz`/`810 MHz` strap timings stay untouched.
   - Apply `apply_opt_in_gddr5x_timings()` **after** MCLK P0 transition (`SEQ_1080_P8_TO_P0_B` / `build_seq2_p8_to_p0`) completes and training passes, under the register/MCLK lock, snapshotting the post-SEQ P0 `(CONFIG3, CONFIG4)` baseline.
   - Restore the factory P0 snapshot via `restore_baseline()` before executing `DOWN_P0_TO_P8` (step-down or runtime teardown).

### 2. Offline Evaluation of `Boost3VbiosConfig::from_rom()` on GTX 1080 FE ROM `[E]` + `[A]`

Evaluated offline against the local GTX 1080 FE ROM dump (`86.04.17.00.01`, `131,584` bytes = `0x20200`) using `nv_rs_core`:
- `gp10x_boost3::gp104_boost3_in_scope(0x1340_00a1, 0x1b80_10de)` returns **`false`** (`gp10x_boost3.rs:613` only admits `PCI_ID_GTX_1070_TI` `0x1b82_10de`), so `Boost3VbiosConfig::from_rom` fails immediately with `Err(Boost3Refusal::UnsupportedDevice)` `[E]`.
- **ROM image structure discovery `[E]`:** the `0x20200` file is a PCI Expansion ROM dump containing `img[0]` (`0x0000..0xf200`, `code_type = 0x0`, `PCIR ind = 0x00`, `NPDE ind = 0x00`) and `img[1]` (`0xf200..0x20200`, `code_type = 0x3` EFI GOP, `PCIR ind = 0x80`, `NPDE ind = 0x00`). Because the `0xe0` NVGI/BIT-extended image beyond `0x20200` is absent from a PCI `/rom` dump, `gp107_voltage::assemble_prom_image` returns `Err(NvStatus(31))` (`0x1f`).
- **Image 0 tables (`< 0xf200`) verified `[E]`:**
  - `BIT 'P'` v2 at `0x2ee` (`0x9c` bytes).
  - `VoltRail` (`P+0x68` at `0x4e35`): `ver = 0x10`, `VoltRail[0].rel_vfe = 0`.
  - `gp107_voltage::serialize_groups` succeeds (`Ok`, `56` nonzero bytes).
  - `DCB 4.1` (`0x546d`) -> `I2C` (`0x5510`) -> `EXTDEV` (`0x55e9`): `ext[0]` is **INA3221 (`0x4e`)** at 7-bit address **`0x40`**, `bus_sel = 0`, `ccb_idx = 2`, **`drive_port = 2`** — matching GTX 1070 Ti and GTX 1080 Ti I2C topology.
- **Remaining prerequisites to admit `0x1b80_10de` `[A]`:**
  1. A full ROM alone does not change the device check. Offline validation requires a test-only harness that admits `0x1b80_10de` for this fixture while production still returns `UnsupportedDevice`. The harness needs to exercise `Boost3VbiosConfig::from_rom`, `ClockDomains::from_rom`, `ClockPrograms::from_rom`, `ClockVfe::from_rom`, and `Boost3Ladder::populate_from_curve` on a full `NV_PROM_DATA` dump (`> 0x20200`) so the `0xe0`-resident tables (`PStates 0x19c55`, `ClockDomains 0x1b288`, `ClockPrograms 0x1b2a7`, `FLL 0x1b344`, `ICCSENSE 0x1c2b5`, `PowerPolicy 0x1c6a3`, `ThermalPolicy 0x1ccb7`, `FactoryOC 0x1cde9`) are validated offline.
  2. Update `power_policy_bounds(pci_id)` (`gp10x_boost3.rs:103`) and `gp104_boost3_in_scope` (`gp10x_boost3.rs:613`) once the `PowerPolicy` (`P+0x2c`) bounds and INA3221 shunts (`P+0x28`) are verified on live `0x1b80_10de` PMU `PMGR_LOAD` / channel status RPCs.

### 3. Cold-Boot Gates Excluding `0x1b80` `[A]`

1. `src/nvidia/kernel/adapter_start.rs:2926-2937, 3058-3072`: `gp102_devinit::post_if_cold()` is restricted to `ChipId::Gp102` (6 FBPs / 11 GiB GDDR5X); `GP104` (4 FBPs / 8 GiB) exits with `-6` (`ENXIO`) if `NV_PTOP_SCRATCH0` is unposted.
2. `src/nvidia/kernel/devinit_bringup.rs:816-820`: `gp104_runtime_vram()` only accepts `TESLA_P4 (0x1bb3) | GTX_1070 (0x1b81)` and returns `Ok(None)` for `0x1b80`.

---

## `RM_CONTROL` Inventory & Diff `[O]`

- **Stock `580.196.11` golden transcript (`replay_diff.py golden`):**
  - `stock_cuda_basic`: `610` total steps (`168` controls across `61` unique commands; `94` allocs across `15` unique classes).
  - `stock_nvidia_smi`: `177` total steps (`156` controls across `85` unique commands; `7` allocs across `7` unique classes).
- **Diff vs `nvidia_rs.ko` (`replay_diff.py diff`):**
  - `cuda_basic.py`: `610` stock vs `614` `nvidia_rs` (**0 missing steps, 0 status mismatches**; 4 extra `status=0` steps: `alloc class=0x503c`, `control 0x503c0102/04/05`).
  - `nvidia-smi`: `177` stock (`nvidia-smi -q` full query) vs `55` `nvidia_rs` (`--query-gpu=... --format=csv` query — divergence includes the narrower CLI query flag set).
- **Kernel `dmesg` during `nvidia_rs` workloads:** MCLK P0 transitions logged clean `4c470250 00010310` and `4c470241 00000000..0000000f..0000ffff`; only two unsupported RM controls appeared (`0x2080a613 status=0x56`, `0x2080012f status=0x56`), with zero Xids and zero DMAR/IOMMU faults.

---

## Rollback & Host-Poller Hazard Note `[O]`

- **Verified rollback:** `30-rollback.sh` cleanly unbound/unloaded `nvidia_rs`, removed `/etc/modprobe.d/zz-nvdriver-test-block.conf`, reloaded stock `nvidia` / `nvidia_drm` / `nvidia_uvm`, restored `nvidia-persistenced` and `nvidia-powerlimit.service`, and passed `nvidia-smi -L` plus `cuda_basic.py` (`roundtrip_match True`, `rc=0`). Kernel `tainted` remained unchanged (`12805` before and after) with zero `D`-state processes.
- **Host-poller hazard:** Even with `/etc/modprobe.d/zz-nvdriver-test-block.conf` in place, a periodic host poller invoked `modprobe` during the live `nvidia_rs` session, emitting `WARNING: fs/proc/generic.c:405 at proc_register` and `NVRM: failed to initialize procfs.` in `dmesg`. Because `/proc/driver/nvidia` was already registered, stock `nvidia.ko` aborted initialization cleanly without disrupting `nvidia_rs`, confirming why manual `insmod`/`rmmod` without the `modprobe.d` block and harness lifecycle must never be used.
