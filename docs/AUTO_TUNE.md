# Automatic Per-GPU Calibration & Fault Ratchet (`nvdriver-tune`)

`nvdriver-tune` is a pure-Rust, zero-dependency companion binary (`src/tools/nvdriver-tune`) installed alongside `nvidia_rs` by `./install.sh` (disable with `AUTO_TUNE=0 ./install.sh`).

## How it works without hampering UX

1. **Instant boot (0 ms delay):**
   - Known GPUs have their saved per-card ceilings applied immediately to `/sys/module/nvidia_rs/parameters/*_ndiv_map` at service start.
   - New/unprofiled GPUs start at the kernel's safe all-bin defaults (`877.5 MHz` HBM / `1290 MHz` core on V100) so workloads can run right away.
2. **Idle-only, yield-on-use calibration (~10–15 s once per physical card):**
   - Identifies each card by hardware **PCIe Device Serial Number (DSN)** (falling back to GPU UUID / BDF), so profiles stay attached to the physical silicon even if cards move across PCIe slots.
   - Only calibrates a GPU when **zero active workload processes** hold `/dev/nvidia<N>` open (`nvidia-persistenced` is ignored as idle), GPU utilization is `<= 5%`, and temperature is `< 80 °C`.
   - Embeds two PTX 6.0 microkernels (loaded via `dlopen("libcuda.so.1")` with zero link-time CUDA or `nvcc` dependency):
     - **HBM streaming write+verify (`hbm_stream_verify`):** steps down the family HBM ladder (e.g. GV100 `82 → 78 → 74 → 70 → 67 → 65`), checking data integrity, NVML ECC deltas (when `libnvidia-ml.so.1` is present), and `/dev/kmsg` Xid/backoff events.
     - **SM LRF + FMA stress (`sm_lrf_fma_stress`):** steps down the P0 GPC ladder (e.g. GV100 `190 → 184 → 180 → 172` when `v100_pmu_volt=1`, capped at `172` when `v100_pmu_volt=0`), catching marginal SM register-file silicon before real workloads hit it.
   - Yields immediately between ~100 ms slices if any user process opens the GPU or temperature reaches `80 °C`, restoring the last safe clock without blacklisting the rung and retrying on the next idle window.
3. **Crash-safe breadcrumb state machine:**
   - Before raising a clock rung during calibration, `nvdriver-tune` atomically writes (`write` + `fsync` + `rename`) `testing_domain` and `testing_ndiv` to `/var/lib/nvdriver/profiles.conf`.
   - If a severely marginal card causes a panic/reset mid-probe, on the next boot `nvdriver-tune` reconciles the breadcrumb, permanently blacklists that rung and above for that DSN, and drops to the next lower safe rung.
4. **Live `/dev/kmsg` fault ratchet:**
   - In `watch` mode (run by `nvdriver-tune.service` at `Nice=19` / `IOSchedulingClass=idle`), `nvdriver-tune` tails `/dev/kmsg` for `NVRM: Xid` (`13`, `48`, `63`, `64`, `94`, `95`) and `GV100 HBM2 adaptive backoff` / PLL lock failures.
   - If a GPU faults under a real workload, it steps that specific card down one rung live via sysfs and persists the demotion to `/var/lib/nvdriver/profiles.conf`.
5. **Respects manual overrides:**
   - Explicit non-default settings in `/etc/modprobe.d/*.conf` (e.g. `v100_hbm_ndiv=80`, `v100_p0_gpc_ndiv=172`, or per-BDF `*_map=...`) are detected and left untouched.
   - Set `NVDRIVER_AUTO_TUNE=0` in the environment (or `AUTO_TUNE=0 ./install.sh`) to opt out completely.

## CLI commands

```sh
nvdriver-tune status                        # Inspect discovered GPUs, live telemetry, and saved profiles
sudo nvdriver-tune apply                    # Apply saved profiles to live sysfs maps immediately
sudo nvdriver-tune calibrate [--gpu BDF]    # Calibrate unprofiled idle GPU(s) (add --force to re-bin)
sudo nvdriver-tune watch                    # Daemon mode (used by nvdriver-tune.service)
sudo nvdriver-tune reset [--gpu BDF|ID]     # Clear saved profile(s) to re-run calibration
```
