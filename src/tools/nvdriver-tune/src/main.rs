//! CLI entry point for `nvdriver-tune`.

use std::env;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use nvdriver_tune::calibrate::{
    calibrate_gpus, reconcile_and_apply, run_watch_loop, LinuxBackend, TuneBackend,
};
use nvdriver_tune::gpu::normalize_bdf;
use nvdriver_tune::profile::{ProfileStore, StateLock, DEFAULT_STATE_PATH};

fn print_usage() {
    eprintln!(
        "Usage: nvdriver-tune <command> [options]\n\
         \n\
         Commands:\n\
           apply      Reconcile crash breadcrumbs and apply saved per-GPU ceilings to sysfs\n\
           calibrate  Apply saved profiles and calibrate unprofiled idle GPUs\n\
           watch      Apply saved profiles, calibrate idle GPUs, and live-ratchet on /dev/kmsg faults\n\
           status     Show discovered GPUs, live telemetry, and saved profiles\n\
           reset      Remove saved profile(s) so calibration re-runs on next idle window\n\
         \n\
         Options:\n\
           --state-file <path>  Override profile store path (default: {DEFAULT_STATE_PATH})\n\
           --gpu <bdf|id>       Filter to a single GPU (e.g. 0000:81:00.0 or dsn:...)\n\
           --force              Re-calibrate even if a GPU already has a saved profile\n\
           --dry-run            Log sysfs writes without modifying kernel parameters\n\
           -h, --help           Show this help\n\
         \n\
         Environment:\n\
           NVDRIVER_AUTO_TUNE=0 Disable automatic tuning cleanly (no-op exit 0)\n\
           NVDRIVER_TUNE_STATE  Default profile store path override"
    );
}

fn auto_tune_disabled() -> bool {
    matches!(
        env::var("NVDRIVER_AUTO_TUNE").ok().as_deref(),
        Some("0" | "false" | "FALSE" | "no" | "NO")
    )
}

fn cmd_status(state_path: &Path) -> ExitCode {
    let backend = LinuxBackend::new(true);
    let gpus = backend.discover_gpus();
    let store = match ProfileStore::load(state_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!(
                "nvdriver-tune: failed to read {}: {e}",
                state_path.display()
            );
            return ExitCode::FAILURE;
        }
    };
    let pmu_volt = backend.v100_pmu_volt_enabled();
    println!(
        "state_file={} v100_pmu_volt={} discovered_gpus={} stored_profiles={}",
        state_path.display(),
        pmu_volt,
        gpus.len(),
        store.profiles.len()
    );
    for gpu in &gpus {
        let hw = backend.read_hwmon(&gpu.bdf);
        let busy = backend.is_gpu_busy(gpu);
        let prof = store.profiles.get(&gpu.id);
        let status = prof.map_or("unprofiled", |p| p.status.as_str());
        let hbm_ndiv = prof.map_or(0, |p| p.hbm_ndiv);
        let gpc_ndiv = prof.map_or(0, |p| p.gpc_ndiv);
        let demotions = prof.map_or(0, |p| p.demotions);
        println!(
            "{} id={} family={} dev=0x{:04x} status={} busy={} hbm_ndiv={} gpc_ndiv={} demotions={} gpc_mhz={} mem_mhz={} temp_c={}",
            gpu.bdf,
            gpu.id,
            gpu.family.as_str(),
            gpu.pci_device,
            status,
            busy,
            hbm_ndiv,
            gpc_ndiv,
            demotions,
            hw.gpc_clock_mhz.map_or("-".into(), |v| v.to_string()),
            hw.mem_clock_mhz.map_or("-".into(), |v| v.to_string()),
            hw.temp_c.map_or("-".into(), |v| v.to_string()),
        );
    }
    ExitCode::SUCCESS
}

fn cmd_reset(state_path: &Path, filter: Option<&str>) -> ExitCode {
    let _lock = match StateLock::acquire(state_path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("nvdriver-tune: lock failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut store = match ProfileStore::load(state_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("nvdriver-tune: load failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let before = store.profiles.len();
    if let Some(target) = filter {
        let norm_bdf = normalize_bdf(target);
        store
            .profiles
            .retain(|id, p| id != target && norm_bdf.as_deref().is_none_or(|b| p.last_bdf != b));
    } else {
        store.profiles.clear();
    }
    if let Err(e) = store.save_atomic(state_path) {
        eprintln!("nvdriver-tune: save failed: {e}");
        return ExitCode::FAILURE;
    }
    println!(
        "nvdriver-tune: cleared {} profile(s) from {}",
        before.saturating_sub(store.profiles.len()),
        state_path.display()
    );
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let mut args = env::args().skip(1);
    let Some(cmd) = args.next() else {
        print_usage();
        return ExitCode::from(2);
    };
    if cmd == "-h" || cmd == "--help" {
        print_usage();
        return ExitCode::SUCCESS;
    }

    let mut state_path = env::var("NVDRIVER_TUNE_STATE")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_STATE_PATH));
    let mut filter_gpu: Option<String> = None;
    let mut force = false;
    let mut dry_run = false;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--state-file" => {
                let Some(p) = args.next() else {
                    eprintln!("nvdriver-tune: --state-file requires a path");
                    return ExitCode::from(2);
                };
                state_path = PathBuf::from(p);
            }
            "--gpu" => {
                let Some(g) = args.next() else {
                    eprintln!("nvdriver-tune: --gpu requires a BDF or GPU ID");
                    return ExitCode::from(2);
                };
                filter_gpu = Some(normalize_bdf(&g).unwrap_or(g));
            }
            "--force" => force = true,
            "--dry-run" => dry_run = true,
            "-h" | "--help" => {
                print_usage();
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("nvdriver-tune: unknown argument: {other}");
                print_usage();
                return ExitCode::from(2);
            }
        }
    }

    if auto_tune_disabled() && matches!(cmd.as_str(), "apply" | "calibrate" | "watch") {
        eprintln!("nvdriver-tune: disabled via NVDRIVER_AUTO_TUNE=0");
        return ExitCode::SUCCESS;
    }

    match cmd.as_str() {
        "status" => cmd_status(&state_path),
        "reset" => cmd_reset(&state_path, filter_gpu.as_deref()),
        "apply" => {
            let _lock = match StateLock::acquire(&state_path) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("nvdriver-tune: lock failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut store = match ProfileStore::load(&state_path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("nvdriver-tune: load failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut backend = LinuxBackend::new(dry_run);
            match reconcile_and_apply(&mut backend, &mut store, Some(&state_path)) {
                Ok(rep) => {
                    eprintln!(
                        "nvdriver-tune: applied profiles for {} GPU(s) (reconciled {} crash breadcrumb(s))",
                        rep.applied_gpus, rep.reconciled_crashes
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("nvdriver-tune: apply failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "calibrate" => {
            let _lock = match StateLock::acquire(&state_path) {
                Ok(l) => l,
                Err(e) => {
                    eprintln!("nvdriver-tune: lock failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut store = match ProfileStore::load(&state_path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("nvdriver-tune: load failed: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let mut backend = LinuxBackend::new(dry_run);
            match calibrate_gpus(
                &mut backend,
                &mut store,
                Some(&state_path),
                filter_gpu.as_deref(),
                force,
            ) {
                Ok(rep) => {
                    eprintln!(
                        "nvdriver-tune: calibrated {} GPU(s), skipped {} busy, reconciled {} crash(es)",
                        rep.calibrated_gpus, rep.skipped_busy, rep.reconciled_crashes
                    );
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("nvdriver-tune: calibrate failed: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        "watch" => match run_watch_loop(&state_path, dry_run) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("nvdriver-tune: watch failed: {e}");
                ExitCode::FAILURE
            }
        },
        other => {
            eprintln!("nvdriver-tune: unknown command: {other}");
            print_usage();
            ExitCode::from(2)
        }
    }
}
