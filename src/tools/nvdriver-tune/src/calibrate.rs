//! Orchestrator for profile application, idle-only calibration, and live fault ratcheting.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use crate::bench::{self, ProbeOutcome};
use crate::gpu::{discover_gpus_in, read_hwmon_sample, DiscoveredGpu, GpuFamily, HwmonSample};
use crate::kmsg::{FaultEvent, FaultKind, KmsgTail};
use crate::profile::{now_epoch, ClockDomain, GpuProfile, ProfileStatus, ProfileStore, StateLock};
use crate::sys;
use crate::sysfs::{
    format_bdf_map, is_gpu_open_by_other_process, load_modprobe_overrides, parse_bdf_map,
    read_param, read_v100_pmu_volt, write_param, ManualOverrides, MODPROBE_DIR, SYSFS_PARAMS_DIR,
};

pub const MAX_PROBE_TEMP_C: u32 = 80;
pub const MAX_IDLE_UTIL_PCT: u32 = 5;

/// Injectable system/hardware backend so every calibration & ratchet path is 100% unit-testable.
pub trait TuneBackend {
    fn discover_gpus(&self) -> Vec<DiscoveredGpu>;
    fn manual_overrides(&self) -> ManualOverrides;
    fn v100_pmu_volt_enabled(&self) -> bool;
    fn read_hwmon(&self, bdf: &str) -> HwmonSample;
    fn is_gpu_busy(&self, gpu: &DiscoveredGpu) -> bool;
    fn read_sysfs_map(&self, param: &str) -> BTreeMap<String, u16>;
    fn write_sysfs_map(&mut self, param: &str, entries: &BTreeMap<String, u16>) -> io::Result<()>;
    fn drain_kmsg_events(&mut self) -> Vec<FaultEvent>;
    fn settle_clock_change(&mut self);
    fn probe_hbm(&mut self, gpu: &DiscoveredGpu, ndiv: u16) -> ProbeOutcome;
    fn probe_gpc(&mut self, gpu: &DiscoveredGpu, ndiv: u16) -> ProbeOutcome;
}

/// Real Linux backend backed by sysfs, procfs, `/dev/kmsg`, and dynamic `libcuda.so.1`.
pub struct LinuxBackend {
    pub sys_pci_root: PathBuf,
    pub proc_root: PathBuf,
    pub params_dir: PathBuf,
    pub modprobe_dir: PathBuf,
    pub dry_run: bool,
    pub hbm_probe_duration: Duration,
    pub sm_probe_duration: Duration,
    pub settle_duration: Duration,
    kmsg: Option<KmsgTail>,
    my_pid: u32,
}

impl LinuxBackend {
    pub fn new(dry_run: bool) -> Self {
        Self {
            sys_pci_root: PathBuf::from("/sys/bus/pci/devices"),
            proc_root: PathBuf::from("/proc"),
            params_dir: PathBuf::from(SYSFS_PARAMS_DIR),
            modprobe_dir: PathBuf::from(MODPROBE_DIR),
            dry_run,
            hbm_probe_duration: Duration::from_millis(1500),
            sm_probe_duration: Duration::from_millis(2000),
            settle_duration: Duration::from_millis(1200),
            kmsg: KmsgTail::open_at_end().ok(),
            my_pid: sys::current_pid(),
        }
    }

    fn check_gpu_fault(&mut self, bdf: &str, domain: ClockDomain) -> Option<String> {
        let events = self.drain_kmsg_events();
        for ev in events {
            if ev.bdf.as_deref().is_some_and(|b| b != bdf) {
                continue;
            }
            match ev.kind {
                FaultKind::SmFault { xid } => {
                    return Some(format!("kernel Xid {xid} (SM fault) during probe"));
                }
                FaultKind::HbmEccXid { xid } => {
                    return Some(format!("kernel Xid {xid} (HBM ECC) during probe"));
                }
                FaultKind::HbmAdaptiveBackoff { from_ndiv, to_ndiv }
                    if domain == ClockDomain::Hbm =>
                {
                    return Some(format!(
                        "kernel HBM adaptive backoff ({from_ndiv} -> {to_ndiv})"
                    ));
                }
                FaultKind::HbmLockFailed { ndiv } if domain == ClockDomain::Hbm => {
                    return Some(format!("kernel HBM PLL lock failed at NDIV {ndiv}"));
                }
                _ => {}
            }
        }
        None
    }
}

impl TuneBackend for LinuxBackend {
    fn discover_gpus(&self) -> Vec<DiscoveredGpu> {
        discover_gpus_in(
            &self.sys_pci_root,
            &self.proc_root.join("driver/nvidia/gpus"),
        )
    }

    fn manual_overrides(&self) -> ManualOverrides {
        load_modprobe_overrides(&self.modprobe_dir)
    }

    fn v100_pmu_volt_enabled(&self) -> bool {
        read_v100_pmu_volt(&self.params_dir)
    }

    fn read_hwmon(&self, bdf: &str) -> HwmonSample {
        read_hwmon_sample(&self.sys_pci_root, bdf)
    }

    fn is_gpu_busy(&self, gpu: &DiscoveredGpu) -> bool {
        if let Some(minor) = gpu.minor {
            if is_gpu_open_by_other_process(&self.proc_root, minor, self.my_pid) {
                return true;
            }
        }
        let hw = self.read_hwmon(&gpu.bdf);
        if hw.gpu_util_pct.is_some_and(|u| u > MAX_IDLE_UTIL_PCT) {
            return true;
        }
        if hw.temp_c.is_some_and(|t| t >= MAX_PROBE_TEMP_C) {
            return true;
        }
        false
    }

    fn read_sysfs_map(&self, param: &str) -> BTreeMap<String, u16> {
        read_param(&self.params_dir, param)
            .map(|s| parse_bdf_map(&s))
            .unwrap_or_default()
    }

    fn write_sysfs_map(&mut self, param: &str, entries: &BTreeMap<String, u16>) -> io::Result<()> {
        let formatted = format_bdf_map(entries);
        if self.dry_run {
            eprintln!("nvdriver-tune [dry-run]: {param} = \"{formatted}\"");
            return Ok(());
        }
        write_param(&self.params_dir, param, &formatted)
    }

    fn drain_kmsg_events(&mut self) -> Vec<FaultEvent> {
        self.kmsg
            .as_mut()
            .map(KmsgTail::drain_events)
            .unwrap_or_default()
    }

    fn settle_clock_change(&mut self) {
        if !self.dry_run && !self.settle_duration.is_zero() {
            thread::sleep(self.settle_duration);
        }
    }

    fn probe_hbm(&mut self, gpu: &DiscoveredGpu, _ndiv: u16) -> ProbeOutcome {
        if self.dry_run {
            return ProbeOutcome::Passed { metric: 0.0 };
        }
        // Drain pre-existing kmsg lines before launching the probe.
        let _ = self.drain_kmsg_events();
        let sys_pci = self.sys_pci_root.clone();
        let proc_root = self.proc_root.clone();
        let minor = gpu.minor;
        let my_pid = self.my_pid;
        let bdf = gpu.bdf.clone();
        let dur = self.hbm_probe_duration;
        bench::run_hbm_probe(
            &bdf,
            dur,
            || {
                minor.is_some_and(|m| is_gpu_open_by_other_process(&proc_root, m, my_pid))
                    || read_hwmon_sample(&sys_pci, &bdf)
                        .temp_c
                        .is_some_and(|t| t >= MAX_PROBE_TEMP_C)
            },
            || self.check_gpu_fault(&bdf, ClockDomain::Hbm),
        )
    }

    fn probe_gpc(&mut self, gpu: &DiscoveredGpu, _ndiv: u16) -> ProbeOutcome {
        if self.dry_run {
            return ProbeOutcome::Passed { metric: 0.0 };
        }
        let _ = self.drain_kmsg_events();
        let sys_pci = self.sys_pci_root.clone();
        let proc_root = self.proc_root.clone();
        let minor = gpu.minor;
        let my_pid = self.my_pid;
        let bdf = gpu.bdf.clone();
        let dur = self.sm_probe_duration;
        bench::run_sm_probe(
            &bdf,
            dur,
            || {
                minor.is_some_and(|m| is_gpu_open_by_other_process(&proc_root, m, my_pid))
                    || read_hwmon_sample(&sys_pci, &bdf)
                        .temp_c
                        .is_some_and(|t| t >= MAX_PROBE_TEMP_C)
            },
            || self.check_gpu_fault(&bdf, ClockDomain::Gpc),
        )
    }
}

/// Summary of actions taken by an apply / calibrate / watch cycle.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunReport {
    pub reconciled_crashes: usize,
    pub applied_gpus: usize,
    pub calibrated_gpus: usize,
    pub skipped_busy: usize,
    pub demotions: usize,
}

/// Reconciles any crash breadcrumbs left from an interrupted probe, updates metadata for all
/// discovered GPUs, and applies saved per-GPU ceilings to live sysfs `*_map` parameters.
pub fn reconcile_and_apply<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
) -> io::Result<RunReport> {
    let mut report = RunReport::default();
    let gpus = backend.discover_gpus();
    let overrides = backend.manual_overrides();
    let pmu_volt = backend.v100_pmu_volt_enabled();

    let mut dirty = false;
    for prof in store.profiles.values_mut() {
        if prof.reconcile_crash_breadcrumb(pmu_volt) {
            report.reconciled_crashes += 1;
            dirty = true;
            eprintln!(
                "nvdriver-tune: recovered crash breadcrumb for {} (hbm_ndiv={}, gpc_ndiv={})",
                prof.id, prof.hbm_ndiv, prof.gpc_ndiv
            );
        }
    }

    for gpu in &gpus {
        let entry = store.profiles.entry(gpu.id.clone()).or_insert_with(|| {
            dirty = true;
            GpuProfile::new_for_gpu(gpu)
        });
        if entry.last_bdf != gpu.bdf || entry.pci_device != gpu.pci_device {
            entry.touch_metadata(gpu);
            dirty = true;
        }
    }

    if dirty {
        if let Some(p) = state_path {
            store.save_atomic(p)?;
        }
    }

    apply_profiles_to_sysfs(backend, store, &gpus, &overrides, pmu_volt)?;
    report.applied_gpus = gpus.len();
    Ok(report)
}

/// Writes the active saved ceilings of all currently discovered GPUs into the corresponding
/// sysfs `*_ndiv_map` parameters while respecting manual `/etc/modprobe.d` overrides.
pub fn apply_profiles_to_sysfs<B: TuneBackend>(
    backend: &mut B,
    store: &ProfileStore,
    gpus: &[DiscoveredGpu],
    overrides: &ManualOverrides,
    pmu_volt_enabled: bool,
) -> io::Result<()> {
    let mut pending_maps: BTreeMap<&'static str, BTreeMap<String, u16>> = BTreeMap::new();

    for gpu in gpus {
        let Some(prof) = store.profiles.get(&gpu.id) else {
            continue;
        };
        if let Some(hbm_param) = gpu.family.hbm_map_param() {
            if prof.hbm_ndiv != 0
                && !overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf)
            {
                let map = pending_maps
                    .entry(hbm_param)
                    .or_insert_with(|| backend.read_sysfs_map(hbm_param));
                map.insert(gpu.bdf.clone(), prof.hbm_ndiv);
            }
        }
        if let Some(gpc_param) = gpu.family.gpc_map_param() {
            if prof.gpc_ndiv != 0
                && !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &gpu.bdf)
            {
                let capped = if !pmu_volt_enabled {
                    prof.gpc_ndiv.min(gpu.family.safe_gpc_ndiv())
                } else {
                    prof.gpc_ndiv
                };
                let map = pending_maps
                    .entry(gpc_param)
                    .or_insert_with(|| backend.read_sysfs_map(gpc_param));
                map.insert(gpu.bdf.clone(), capped);
            }
        }
    }

    for (param, map) in pending_maps {
        backend.write_sysfs_map(param, &map)?;
    }
    Ok(())
}

fn set_single_gpu_param<B: TuneBackend>(
    backend: &mut B,
    param: &str,
    bdf: &str,
    val: u16,
) -> io::Result<()> {
    let mut map = backend.read_sysfs_map(param);
    map.insert(bdf.to_string(), val);
    backend.write_sysfs_map(param, &map)
}

enum LadderResult {
    Completed,
    YieldedBusy,
    Unavailable,
}

#[allow(clippy::too_many_arguments)]
fn probe_domain_ladder<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    gpu: &DiscoveredGpu,
    domain: ClockDomain,
    param: &str,
    ladder: &[u16],
    floor: u16,
    pmu_volt: bool,
) -> io::Result<LadderResult> {
    let mut chosen = floor;
    let mut chosen_metric = 0.0f32;
    for &ndiv in ladder {
        let allowed = store.profiles.get(&gpu.id).is_none_or(|p| match domain {
            ClockDomain::Hbm => p.is_hbm_allowed(ndiv),
            ClockDomain::Gpc => p.is_gpc_allowed(ndiv),
            ClockDomain::None => true,
        });
        if !allowed && ndiv > floor {
            continue;
        }
        if backend.is_gpu_busy(gpu) {
            restore_after_interrupt(backend, store, state_path, gpu, domain, param, floor)?;
            return Ok(LadderResult::YieldedBusy);
        }

        // Persist crash breadcrumb BEFORE applying the candidate clock rung.
        if let Some(prof) = store.profiles.get_mut(&gpu.id) {
            prof.status = ProfileStatus::Probing;
            prof.testing_domain = domain;
            prof.testing_ndiv = ndiv;
            prof.updated_epoch = now_epoch();
        }
        if let Some(p) = state_path {
            store.save_atomic(p)?;
        }

        set_single_gpu_param(backend, param, &gpu.bdf, ndiv)?;
        backend.settle_clock_change();

        let outcome = match domain {
            ClockDomain::Hbm => backend.probe_hbm(gpu, ndiv),
            ClockDomain::Gpc => backend.probe_gpc(gpu, ndiv),
            ClockDomain::None => ProbeOutcome::Unavailable,
        };
        match outcome {
            ProbeOutcome::Passed { metric } => {
                chosen = ndiv;
                chosen_metric = metric;
                if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                    prof.testing_domain = ClockDomain::None;
                    prof.testing_ndiv = 0;
                    match domain {
                        ClockDomain::Hbm => {
                            prof.hbm_ndiv = chosen;
                            prof.hbm_bw_gbps = chosen_metric;
                        }
                        ClockDomain::Gpc => {
                            prof.gpc_ndiv = chosen;
                            prof.sm_gflops = chosen_metric;
                        }
                        ClockDomain::None => {}
                    }
                    prof.updated_epoch = now_epoch();
                }
                if let Some(p) = state_path {
                    store.save_atomic(p)?;
                }
                break;
            }
            ProbeOutcome::Failed { reason } => {
                let mhz = match domain {
                    ClockDomain::Hbm => gpu.family.hbm_ndiv_to_mhz(ndiv),
                    ClockDomain::Gpc => gpu.family.gpc_ndiv_to_mhz(ndiv),
                    ClockDomain::None => 0.0,
                };
                eprintln!(
                    "nvdriver-tune: {} {} NDIV {} ({:.1} MHz) failed: {reason}",
                    gpu.bdf,
                    domain.as_str().to_ascii_uppercase(),
                    ndiv,
                    mhz
                );
                if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                    prof.testing_domain = ClockDomain::None;
                    prof.testing_ndiv = 0;
                    match domain {
                        ClockDomain::Hbm => {
                            if ndiv > floor {
                                prof.record_bad_hbm(ndiv);
                            }
                            prof.hbm_ndiv = gpu.family.next_lower_hbm(ndiv).unwrap_or(floor);
                        }
                        ClockDomain::Gpc => {
                            if ndiv > floor {
                                prof.record_bad_gpc(ndiv);
                            }
                            prof.gpc_ndiv =
                                gpu.family.next_lower_gpc(ndiv, pmu_volt).unwrap_or(floor);
                        }
                        ClockDomain::None => {}
                    }
                    prof.updated_epoch = now_epoch();
                }
                if let Some(p) = state_path {
                    store.save_atomic(p)?;
                }
            }
            ProbeOutcome::YieldedBusy => {
                restore_after_interrupt(backend, store, state_path, gpu, domain, param, floor)?;
                return Ok(LadderResult::YieldedBusy);
            }
            ProbeOutcome::Unavailable => {
                restore_after_interrupt(backend, store, state_path, gpu, domain, param, floor)?;
                return Ok(LadderResult::Unavailable);
            }
        }
    }

    let _ = set_single_gpu_param(backend, param, &gpu.bdf, chosen);
    if let Some(prof) = store.profiles.get_mut(&gpu.id) {
        match domain {
            ClockDomain::Hbm => {
                prof.hbm_ndiv = chosen;
                if chosen_metric > 0.0 {
                    prof.hbm_bw_gbps = chosen_metric;
                }
            }
            ClockDomain::Gpc => {
                prof.gpc_ndiv = chosen;
                if chosen_metric > 0.0 {
                    prof.sm_gflops = chosen_metric;
                }
            }
            ClockDomain::None => {}
        }
    }
    Ok(LadderResult::Completed)
}

fn restore_after_interrupt<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    gpu: &DiscoveredGpu,
    domain: ClockDomain,
    param: &str,
    floor: u16,
) -> io::Result<()> {
    let safe = store
        .profiles
        .get(&gpu.id)
        .map(|p| {
            let cur = match domain {
                ClockDomain::Hbm => p.hbm_ndiv,
                ClockDomain::Gpc => p.gpc_ndiv,
                ClockDomain::None => 0,
            };
            if cur != 0 {
                cur
            } else {
                floor
            }
        })
        .unwrap_or(floor);
    let _ = set_single_gpu_param(backend, param, &gpu.bdf, safe);
    if let Some(prof) = store.profiles.get_mut(&gpu.id) {
        prof.testing_domain = ClockDomain::None;
        prof.testing_ndiv = 0;
        prof.status = ProfileStatus::Unprofiled;
    }
    if let Some(p) = state_path {
        store.save_atomic(p)?;
    }
    Ok(())
}

/// Calibrates unprofiled (or `force`d) idle GPUs one by one, persisting crash breadcrumbs before
/// each probe step and yielding immediately if a user opens a GPU mid-probe.
pub fn calibrate_gpus<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    filter_bdf: Option<&str>,
    force: bool,
) -> io::Result<RunReport> {
    let mut report = reconcile_and_apply(backend, store, state_path)?;
    let gpus = backend.discover_gpus();
    let overrides = backend.manual_overrides();
    let pmu_volt = backend.v100_pmu_volt_enabled();

    for gpu in &gpus {
        if let Some(target) = filter_bdf {
            if gpu.bdf != target {
                continue;
            }
        }
        if gpu.family == GpuFamily::Other {
            if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                if prof.status == ProfileStatus::Unprofiled {
                    prof.status = ProfileStatus::Calibrated;
                    prof.updated_epoch = now_epoch();
                    if let Some(p) = state_path {
                        store.save_atomic(p)?;
                    }
                }
            }
            continue;
        }
        let needs_cal = store
            .profiles
            .get(&gpu.id)
            .is_none_or(|p| force || p.status == ProfileStatus::Unprofiled);
        if !needs_cal {
            continue;
        }
        if backend.is_gpu_busy(gpu) {
            report.skipped_busy += 1;
            continue;
        }

        // If `force`, clear previous blacklists so the user explicitly re-tests the full ladder.
        if force {
            if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                prof.hbm_min_bad_ndiv = 0;
                prof.gpc_min_bad_ndiv = 0;
            }
        }

        // Hold GPC at safe baseline while probing HBM so memory and core stability stay isolated.
        if let Some(gpc_param) = gpu.family.gpc_map_param() {
            if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &gpu.bdf) {
                let _ =
                    set_single_gpu_param(backend, gpc_param, &gpu.bdf, gpu.family.safe_gpc_ndiv());
            }
        }

        // --- Stage 1: HBM ladder ---
        if let Some(hbm_param) = gpu.family.hbm_map_param() {
            if !overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                match probe_domain_ladder(
                    backend,
                    store,
                    state_path,
                    gpu,
                    ClockDomain::Hbm,
                    hbm_param,
                    gpu.family.hbm_ladder(),
                    gpu.family.stock_hbm_ndiv(),
                    pmu_volt,
                )? {
                    LadderResult::Completed => {}
                    LadderResult::YieldedBusy => {
                        report.skipped_busy += 1;
                        continue;
                    }
                    LadderResult::Unavailable => continue,
                }
            }
        }

        // --- Stage 2: P0 GPC / SM LRF ladder ---
        if let Some(gpc_param) = gpu.family.gpc_map_param() {
            if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &gpu.bdf) {
                match probe_domain_ladder(
                    backend,
                    store,
                    state_path,
                    gpu,
                    ClockDomain::Gpc,
                    gpc_param,
                    gpu.family.gpc_ladder(pmu_volt),
                    gpu.family.safe_gpc_ndiv(),
                    pmu_volt,
                )? {
                    LadderResult::Completed => {}
                    LadderResult::YieldedBusy => {
                        report.skipped_busy += 1;
                        continue;
                    }
                    LadderResult::Unavailable => continue,
                }
            }
        }

        if let Some(prof) = store.profiles.get_mut(&gpu.id) {
            prof.status = ProfileStatus::Calibrated;
            prof.testing_domain = ClockDomain::None;
            prof.testing_ndiv = 0;
            prof.updated_epoch = now_epoch();
            eprintln!(
                "nvdriver-tune: calibrated {} ({}) -> HBM NDIV {} ({:.1} MHz, {:.1} GB/s), GPC NDIV {} ({:.1} MHz, {:.1} GFLOPS)",
                gpu.bdf,
                gpu.id,
                prof.hbm_ndiv,
                gpu.family.hbm_ndiv_to_mhz(prof.hbm_ndiv),
                prof.hbm_bw_gbps,
                prof.gpc_ndiv,
                gpu.family.gpc_ndiv_to_mhz(prof.gpc_ndiv),
                prof.sm_gflops,
            );
        }
        if let Some(p) = state_path {
            store.save_atomic(p)?;
        }
        report.calibrated_gpus += 1;
    }

    Ok(report)
}

/// Processes a single live `/dev/kmsg` fault event, stepping down the affected GPU's ceiling
/// live via sysfs and persisting the demotion to `profiles.conf`.
pub fn handle_fault_event<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    event: &FaultEvent,
) -> io::Result<bool> {
    let gpus = backend.discover_gpus();
    let overrides = backend.manual_overrides();
    let pmu_volt = backend.v100_pmu_volt_enabled();
    let mut changed = false;

    match event.kind {
        FaultKind::SmFault { xid } => {
            if let Some(ref bdf) = event.bdf {
                if let Some(gpu) = gpus.iter().find(|g| &g.bdf == bdf) {
                    if let Some(gpc_param) = gpu.family.gpc_map_param() {
                        if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), bdf) {
                            let prof = store
                                .profiles
                                .entry(gpu.id.clone())
                                .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                            if let Some(next) = prof.demote_gpc(pmu_volt) {
                                eprintln!(
                                    "nvdriver-tune: live Xid {xid} on {bdf} -> demoting GPC NDIV to {next} ({:.1} MHz)",
                                    gpu.family.gpc_ndiv_to_mhz(next)
                                );
                                set_single_gpu_param(backend, gpc_param, bdf, next)?;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        FaultKind::HbmEccXid { xid } => {
            if let Some(ref bdf) = event.bdf {
                if let Some(gpu) = gpus.iter().find(|g| &g.bdf == bdf) {
                    if let Some(hbm_param) = gpu.family.hbm_map_param() {
                        if !overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), bdf)
                        {
                            let prof = store
                                .profiles
                                .entry(gpu.id.clone())
                                .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                            if let Some(next) = prof.demote_hbm(None, None) {
                                eprintln!(
                                    "nvdriver-tune: live HBM Xid {xid} on {bdf} -> demoting HBM NDIV to {next} ({:.1} MHz)",
                                    gpu.family.hbm_ndiv_to_mhz(next)
                                );
                                set_single_gpu_param(backend, hbm_param, bdf, next)?;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        FaultKind::HbmAdaptiveBackoff { from_ndiv, to_ndiv } => {
            // Kernel log line omits BDF; in multi-GPU rigs prefer GPUs whose live hwmon
            // `mem_clock_mhz` matches `to_ndiv` (~13.5 MHz/step, ±15 MHz tolerance), falling
            // back to a sole GV100 when hwmon is unavailable.
            let gv100s: Vec<&DiscoveredGpu> = gpus
                .iter()
                .filter(|g| g.family == GpuFamily::Gv100)
                .collect();
            let target_mhz = GpuFamily::Gv100.hbm_ndiv_to_mhz(to_ndiv) as i32;
            let hwmon_matched: Vec<&DiscoveredGpu> = gv100s
                .iter()
                .copied()
                .filter(|g| {
                    backend
                        .read_hwmon(&g.bdf)
                        .mem_clock_mhz
                        .is_some_and(|m| (m as i32 - target_mhz).abs() <= 15)
                })
                .collect();
            let candidates: Vec<&DiscoveredGpu> = if !hwmon_matched.is_empty() {
                hwmon_matched
            } else if gv100s.len() == 1 {
                gv100s
            } else {
                Vec::new()
            };
            for gpu in candidates {
                let Some(hbm_param) = gpu.family.hbm_map_param() else {
                    continue;
                };
                if overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                    continue;
                }
                let prof = store
                    .profiles
                    .entry(gpu.id.clone())
                    .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                if prof.hbm_ndiv == from_ndiv || prof.hbm_ndiv == 0 || prof.hbm_ndiv > to_ndiv {
                    if let Some(next) = prof.demote_hbm(Some(from_ndiv), Some(to_ndiv)) {
                        eprintln!(
                            "nvdriver-tune: persisting kernel HBM backoff on {} ({from_ndiv} -> {next})",
                            gpu.bdf
                        );
                        set_single_gpu_param(backend, hbm_param, &gpu.bdf, next)?;
                        changed = true;
                    }
                }
            }
        }
        FaultKind::HbmLockFailed { ndiv } => {
            for gpu in gpus.iter().filter(|g| g.family == GpuFamily::Gv100) {
                let Some(hbm_param) = gpu.family.hbm_map_param() else {
                    continue;
                };
                if overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                    continue;
                }
                let prof = store
                    .profiles
                    .entry(gpu.id.clone())
                    .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                if prof.hbm_ndiv == ndiv || prof.hbm_ndiv == 0 {
                    if let Some(next) = prof.demote_hbm(Some(ndiv), None) {
                        set_single_gpu_param(backend, hbm_param, &gpu.bdf, next)?;
                        changed = true;
                    }
                }
            }
        }
    }

    if changed {
        if let Some(p) = state_path {
            store.save_atomic(p)?;
        }
    }
    Ok(changed)
}

/// Long-running low-overhead watcher (`nvdriver-tune watch`):
/// 1. Reconciles crash breadcrumbs and applies saved profiles immediately on startup.
/// 2. Periodically checks for newly discovered or previously-busy unprofiled GPUs and calibrates
///    them only when idle.
/// 3. Continuously drains `/dev/kmsg` fault events and ratchets down any GPU that faults under
///    real workloads.
pub fn run_watch_loop(state_path: &Path, dry_run: bool) -> io::Result<()> {
    let mut backend = LinuxBackend::new(dry_run);
    let mut last_cal_attempt = Instant::now() - Duration::from_secs(600);
    let cal_interval = Duration::from_secs(30);

    loop {
        if last_cal_attempt.elapsed() >= cal_interval {
            let _lock = StateLock::acquire(state_path)?;
            let mut store = ProfileStore::load(state_path)?;
            let _ = calibrate_gpus(&mut backend, &mut store, Some(state_path), None, false)?;
            last_cal_attempt = Instant::now();
        }

        let events = backend.drain_kmsg_events();
        if !events.is_empty() {
            let _lock = StateLock::acquire(state_path)?;
            let mut store = ProfileStore::load(state_path)?;
            for ev in &events {
                let _ = handle_fault_event(&mut backend, &mut store, Some(state_path), ev)?;
            }
        }

        thread::sleep(Duration::from_secs(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        gpus: Vec<DiscoveredGpu>,
        overrides: ManualOverrides,
        pmu_volt: bool,
        busy_bdfs: Vec<String>,
        maps: BTreeMap<String, BTreeMap<String, u16>>,
        hwmon: BTreeMap<String, HwmonSample>,
        /// Max passing HBM NDIV per BDF (anything strictly above fails).
        max_good_hbm: BTreeMap<String, u16>,
        /// Max passing GPC NDIV per BDF (anything strictly above fails).
        max_good_gpc: BTreeMap<String, u16>,
        /// If true, next `probe_hbm` yields busy.
        yield_on_hbm: bool,
        kmsg: Vec<FaultEvent>,
    }

    impl MockBackend {
        fn with_v100(bdf: &str, dsn: u64, max_hbm: u16, max_gpc: u16) -> Self {
            let mut max_good_hbm = BTreeMap::new();
            max_good_hbm.insert(bdf.to_string(), max_hbm);
            let mut max_good_gpc = BTreeMap::new();
            max_good_gpc.insert(bdf.to_string(), max_gpc);
            Self {
                gpus: vec![DiscoveredGpu {
                    bdf: bdf.to_string(),
                    id: format!("dsn:{dsn:016x}"),
                    dsn: Some(dsn),
                    uuid: None,
                    minor: Some(0),
                    pci_device: 0x1db5,
                    family: GpuFamily::Gv100,
                }],
                overrides: ManualOverrides::default(),
                pmu_volt: true,
                busy_bdfs: Vec::new(),
                maps: BTreeMap::new(),
                hwmon: BTreeMap::new(),
                max_good_hbm,
                max_good_gpc,
                yield_on_hbm: false,
                kmsg: Vec::new(),
            }
        }
    }

    impl TuneBackend for MockBackend {
        fn discover_gpus(&self) -> Vec<DiscoveredGpu> {
            self.gpus.clone()
        }
        fn manual_overrides(&self) -> ManualOverrides {
            self.overrides.clone()
        }
        fn v100_pmu_volt_enabled(&self) -> bool {
            self.pmu_volt
        }
        fn read_hwmon(&self, bdf: &str) -> HwmonSample {
            self.hwmon.get(bdf).copied().unwrap_or_default()
        }
        fn is_gpu_busy(&self, gpu: &DiscoveredGpu) -> bool {
            self.busy_bdfs.iter().any(|b| b == &gpu.bdf)
        }
        fn read_sysfs_map(&self, param: &str) -> BTreeMap<String, u16> {
            self.maps.get(param).cloned().unwrap_or_default()
        }
        fn write_sysfs_map(
            &mut self,
            param: &str,
            entries: &BTreeMap<String, u16>,
        ) -> io::Result<()> {
            self.maps.insert(param.to_string(), entries.clone());
            Ok(())
        }
        fn drain_kmsg_events(&mut self) -> Vec<FaultEvent> {
            std::mem::take(&mut self.kmsg)
        }
        fn settle_clock_change(&mut self) {}
        fn probe_hbm(&mut self, gpu: &DiscoveredGpu, ndiv: u16) -> ProbeOutcome {
            if self.yield_on_hbm {
                return ProbeOutcome::YieldedBusy;
            }
            let ceiling = self.max_good_hbm.get(&gpu.bdf).copied().unwrap_or(65);
            if ndiv <= ceiling {
                ProbeOutcome::Passed {
                    metric: f32::from(ndiv) * 11.5,
                }
            } else {
                ProbeOutcome::Failed {
                    reason: format!("ECC delta at NDIV {ndiv}"),
                }
            }
        }
        fn probe_gpc(&mut self, gpu: &DiscoveredGpu, ndiv: u16) -> ProbeOutcome {
            let ceiling = self.max_good_gpc.get(&gpu.bdf).copied().unwrap_or(172);
            if ndiv <= ceiling {
                ProbeOutcome::Passed {
                    metric: f32::from(ndiv) * 75.0,
                }
            } else {
                ProbeOutcome::Failed {
                    reason: format!("SM LRF Xid 48 at NDIV {ndiv}"),
                }
            }
        }
    }

    #[test]
    fn marginal_v100_bins_down_to_stock_hbm_and_1290_core() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0xdead_beef_0001, 65, 172);
        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 1);

        let prof = store.profiles.get("dsn:0000deadbeef0001").unwrap();
        assert_eq!(prof.status, ProfileStatus::Calibrated);
        assert_eq!(prof.hbm_ndiv, 65);
        assert_eq!(prof.hbm_min_bad_ndiv, 67);
        assert_eq!(prof.gpc_ndiv, 172);
        assert_eq!(prof.gpc_min_bad_ndiv, 180);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.get("0000:81:00.0")),
            Some(&65)
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.get("0000:81:00.0")),
            Some(&172)
        );
    }

    #[test]
    fn golden_v100_unlocks_to_1107_hbm_and_1425_core_and_follows_slot_move() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0xaaaa_bbbb_0002, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        let prof = store.profiles.get("dsn:0000aaaabbbb0002").unwrap();
        assert_eq!(prof.hbm_ndiv, 82);
        assert_eq!(prof.gpc_ndiv, 190);

        // Move the physical GPU to a different PCIe slot (`0000:b3:00.0`) on next boot:
        // saved profile follows the DSN automatically without re-benchmarking!
        backend.gpus[0].bdf = "0000:b3:00.0".into();
        backend.maps.clear();
        let rep = reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert_eq!(rep.applied_gpus, 1);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.get("0000:b3:00.0")),
            Some(&82)
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.get("0000:b3:00.0")),
            Some(&190)
        );
    }

    #[test]
    fn yield_on_user_open_does_not_blacklist_rung() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1111_2222_3333, 82, 190);
        backend.yield_on_hbm = true;
        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 0);
        assert_eq!(rep.skipped_busy, 1);

        let prof = store.profiles.get("dsn:0000111122223333").unwrap();
        assert_eq!(prof.status, ProfileStatus::Unprofiled);
        assert_eq!(prof.hbm_min_bad_ndiv, 0);
        assert_eq!(prof.testing_domain, ClockDomain::None);

        // Once user finishes and GPU goes idle, calibration succeeds at full 82/190.
        backend.yield_on_hbm = false;
        let rep2 = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep2.calibrated_gpus, 1);
        let prof2 = store.profiles.get("dsn:0000111122223333").unwrap();
        assert_eq!(prof2.hbm_ndiv, 82);
        assert_eq!(prof2.gpc_ndiv, 190);
    }

    #[test]
    fn live_xid_and_backoff_events_demote_and_persist() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x4444_5555_6666, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        // Live SM Xid 48 demotes GPC 190 -> 184 immediately.
        let sm_ev = FaultEvent {
            bdf: Some("0000:81:00.0".into()),
            kind: FaultKind::SmFault { xid: 48 },
        };
        assert!(handle_fault_event(&mut backend, &mut store, None, &sm_ev).unwrap());
        let prof = store.profiles.get("dsn:0000444455556666").unwrap();
        assert_eq!(prof.gpc_ndiv, 184);
        assert_eq!(prof.gpc_min_bad_ndiv, 190);
        assert_eq!(prof.demotions, 1);

        // Live kernel HBM adaptive backoff 82 -> 78 persists 78.
        let hbm_ev = FaultEvent {
            bdf: None,
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        };
        assert!(handle_fault_event(&mut backend, &mut store, None, &hbm_ev).unwrap());
        let prof = store.profiles.get("dsn:0000444455556666").unwrap();
        assert_eq!(prof.hbm_ndiv, 78);
        assert_eq!(prof.hbm_min_bad_ndiv, 82);
        assert_eq!(prof.demotions, 2);
    }

    #[test]
    fn respects_manual_modprobe_overrides_and_pmu_volt_cap() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x7777_8888_9999, 82, 190);
        backend.pmu_volt = false;
        backend.overrides.global_params.push("v100_hbm_ndiv".into());
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        // HBM map untouched because admin pinned `v100_hbm_ndiv`; GPC capped at 172 because `v100_pmu_volt=0`.
        assert!(!backend.maps.contains_key("v100_hbm_ndiv_map"));
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.get("0000:81:00.0")),
            Some(&172)
        );
    }

    #[test]
    fn multi_gpu_hbm_backoff_demotes_only_matching_hwmon_gpu() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1001, 82, 190);
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001002".into(),
            dsn: Some(0x1002),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        backend.max_good_hbm.insert("0000:82:00.0".into(), 82);
        backend.max_good_gpc.insert("0000:82:00.0".into(), 190);

        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        // GPU 0 stays at 1107 MHz (NDIV 82); GPU 1 backed off to 1053 MHz (NDIV 78).
        backend.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(1107),
                ..Default::default()
            },
        );
        backend.hwmon.insert(
            "0000:82:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(1053),
                ..Default::default()
            },
        );

        let ev = FaultEvent {
            bdf: None,
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        };
        assert!(handle_fault_event(&mut backend, &mut store, None, &ev).unwrap());
        assert_eq!(
            store.profiles.get("dsn:0000000000001001").unwrap().hbm_ndiv,
            82
        );
        assert_eq!(
            store.profiles.get("dsn:0000000000001002").unwrap().hbm_ndiv,
            78
        );
    }
}
