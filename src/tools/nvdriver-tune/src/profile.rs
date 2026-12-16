//! Atomic persistent per-GPU silicon profile store with crash-breadcrumb recovery.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::gpu::{DiscoveredGpu, GpuFamily};
use crate::sys;

pub const DEFAULT_STATE_PATH: &str = "/var/lib/nvdriver/profiles.conf";
pub const SCHEMA_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileStatus {
    Unprofiled,
    Probing,
    Calibrated,
    Demoted,
}

impl ProfileStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unprofiled => "unprofiled",
            Self::Probing => "probing",
            Self::Calibrated => "calibrated",
            Self::Demoted => "demoted",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "probing" => Self::Probing,
            "calibrated" => Self::Calibrated,
            "demoted" => Self::Demoted,
            _ => Self::Unprofiled,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockDomain {
    None,
    Hbm,
    Gpc,
}

impl ClockDomain {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Hbm => "hbm",
            Self::Gpc => "gpc",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "hbm" => Self::Hbm,
            "gpc" => Self::Gpc,
            _ => Self::None,
        }
    }
}

/// Persisted capability record for one physical GPU (keyed by hardware DSN/UUID).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuProfile {
    pub id: String,
    pub family: GpuFamily,
    pub pci_device: u16,
    pub last_bdf: String,
    pub uuid: Option<String>,
    pub status: ProfileStatus,
    /// Selected stable HBM NDIV (0 = stock / unset).
    pub hbm_ndiv: u16,
    /// Lowest HBM NDIV known to be unstable (0 = none known). Never probe >= this value.
    pub hbm_min_bad_ndiv: u16,
    /// Selected stable P0 GPC NDIV (0 = safe driver default / unset).
    pub gpc_ndiv: u16,
    /// Lowest GPC NDIV known to be unstable (0 = none known). Never probe >= this value.
    pub gpc_min_bad_ndiv: u16,
    /// Measured HBM streaming verify bandwidth in GB/s (0.0 if not measured).
    pub hbm_bw_gbps: f32,
    /// Measured SM LRF/FMA throughput in GFLOPS (0.0 if not measured).
    pub sm_gflops: f32,
    /// Crash breadcrumb written before probing a higher rung; cleared once the rung finishes.
    pub testing_domain: ClockDomain,
    pub testing_ndiv: u16,
    /// Total runtime demotions (crash breadcrumbs or live Xid/ECC ratchets).
    pub demotions: u32,
    pub updated_epoch: u64,
}

impl GpuProfile {
    pub fn new_for_gpu(gpu: &DiscoveredGpu) -> Self {
        Self {
            id: gpu.id.clone(),
            family: gpu.family,
            pci_device: gpu.pci_device,
            last_bdf: gpu.bdf.clone(),
            uuid: gpu.uuid.clone(),
            status: ProfileStatus::Unprofiled,
            hbm_ndiv: 0,
            hbm_min_bad_ndiv: 0,
            gpc_ndiv: 0,
            gpc_min_bad_ndiv: 0,
            hbm_bw_gbps: 0.0,
            sm_gflops: 0.0,
            testing_domain: ClockDomain::None,
            testing_ndiv: 0,
            demotions: 0,
            updated_epoch: now_epoch(),
        }
    }

    pub fn touch_metadata(&mut self, gpu: &DiscoveredGpu) {
        self.family = gpu.family;
        self.pci_device = gpu.pci_device;
        self.last_bdf = gpu.bdf.clone();
        if gpu.uuid.is_some() {
            self.uuid = gpu.uuid.clone();
        }
    }

    /// True if `ndiv` is strictly below any previously failed HBM rung.
    pub fn is_hbm_allowed(&self, ndiv: u16) -> bool {
        self.hbm_min_bad_ndiv == 0 || ndiv < self.hbm_min_bad_ndiv
    }

    /// True if `ndiv` is strictly below any previously failed GPC rung.
    pub fn is_gpc_allowed(&self, ndiv: u16) -> bool {
        self.gpc_min_bad_ndiv == 0 || ndiv < self.gpc_min_bad_ndiv
    }

    /// Records a bad HBM NDIV (lowering `hbm_min_bad_ndiv` monotonically).
    pub fn record_bad_hbm(&mut self, bad_ndiv: u16) {
        if bad_ndiv == 0 {
            return;
        }
        if self.hbm_min_bad_ndiv == 0 || bad_ndiv < self.hbm_min_bad_ndiv {
            self.hbm_min_bad_ndiv = bad_ndiv;
        }
    }

    /// Records a bad GPC NDIV (lowering `gpc_min_bad_ndiv` monotonically).
    pub fn record_bad_gpc(&mut self, bad_ndiv: u16) {
        if bad_ndiv == 0 {
            return;
        }
        if self.gpc_min_bad_ndiv == 0 || bad_ndiv < self.gpc_min_bad_ndiv {
            self.gpc_min_bad_ndiv = bad_ndiv;
        }
    }

    /// Reconciles an interrupted probe breadcrumb (e.g. kernel panic / reset mid-benchmark):
    /// blacklists `testing_ndiv` and steps down to the next safe rung below it.
    pub fn reconcile_crash_breadcrumb(&mut self, pmu_volt_enabled: bool) -> bool {
        if self.testing_domain == ClockDomain::None || self.testing_ndiv == 0 {
            return false;
        }
        let bad = self.testing_ndiv;
        match self.testing_domain {
            ClockDomain::Hbm => {
                self.record_bad_hbm(bad);
                if self.hbm_ndiv == 0 || self.hbm_ndiv >= bad {
                    self.hbm_ndiv = self
                        .family
                        .next_lower_hbm(bad)
                        .unwrap_or_else(|| self.family.stock_hbm_ndiv());
                }
            }
            ClockDomain::Gpc => {
                self.record_bad_gpc(bad);
                if self.gpc_ndiv == 0 || self.gpc_ndiv >= bad {
                    self.gpc_ndiv = self
                        .family
                        .next_lower_gpc(bad, pmu_volt_enabled)
                        .unwrap_or_else(|| self.family.safe_gpc_ndiv());
                }
            }
            ClockDomain::None => {}
        }
        self.testing_domain = ClockDomain::None;
        self.testing_ndiv = 0;
        self.status = ProfileStatus::Demoted;
        self.demotions = self.demotions.saturating_add(1);
        self.updated_epoch = now_epoch();
        true
    }

    /// Steps HBM down one rung in response to a live ECC/Xid/backoff fault.
    /// Returns `Some(new_ndiv)` if the stored ceiling changed.
    pub fn demote_hbm(
        &mut self,
        observed_bad: Option<u16>,
        explicit_target: Option<u16>,
    ) -> Option<u16> {
        let floor = self.family.stock_hbm_ndiv();
        let current = if self.hbm_ndiv != 0 {
            self.hbm_ndiv
        } else {
            observed_bad.unwrap_or(floor)
        };
        if let Some(bad) = observed_bad {
            if bad > floor {
                self.record_bad_hbm(bad);
            }
        } else if current > floor {
            self.record_bad_hbm(current);
        }
        let next = if let Some(target) = explicit_target {
            target.max(floor).min(current)
        } else {
            self.family.next_lower_hbm(current).unwrap_or(floor)
        };
        if next >= current && self.hbm_ndiv != 0 {
            return None;
        }
        self.hbm_ndiv = next;
        self.status = ProfileStatus::Demoted;
        self.demotions = self.demotions.saturating_add(1);
        self.updated_epoch = now_epoch();
        Some(next)
    }

    /// Steps P0 GPC down one rung in response to a live SM ECC / Xid 13 / Xid 48 fault.
    /// Returns `Some(new_ndiv)` if the stored ceiling changed.
    pub fn demote_gpc(&mut self, pmu_volt_enabled: bool) -> Option<u16> {
        let floor = self.family.safe_gpc_ndiv();
        if floor == 0 {
            return None;
        }
        let current = if self.gpc_ndiv != 0 {
            self.gpc_ndiv
        } else {
            // If unprofiled/defaulted and faulted, cap at safe floor.
            floor
        };
        if current > floor {
            self.record_bad_gpc(current);
        }
        let next = self
            .family
            .next_lower_gpc(current, pmu_volt_enabled)
            .unwrap_or(floor);
        if next >= current && self.gpc_ndiv == floor {
            return None;
        }
        self.gpc_ndiv = next;
        self.status = ProfileStatus::Demoted;
        self.demotions = self.demotions.saturating_add(1);
        self.updated_epoch = now_epoch();
        Some(next)
    }
}

/// Collection of per-GPU profiles persisted in `profiles.conf`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProfileStore {
    pub schema_version: u32,
    pub profiles: BTreeMap<String, GpuProfile>,
}

impl ProfileStore {
    pub fn new() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            profiles: BTreeMap::new(),
        }
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        match fs::read_to_string(path) {
            Ok(text) => Ok(Self::parse(&text)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::new()),
            Err(e) => Err(e),
        }
    }

    pub fn parse(text: &str) -> Self {
        let mut store = Self::new();
        let mut cur_id: Option<String> = None;
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(sec) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
                let id = sec.trim().to_string();
                if !id.is_empty() {
                    store
                        .profiles
                        .entry(id.clone())
                        .or_insert_with(|| GpuProfile {
                            id: id.clone(),
                            family: GpuFamily::Other,
                            pci_device: 0,
                            last_bdf: String::new(),
                            uuid: None,
                            status: ProfileStatus::Unprofiled,
                            hbm_ndiv: 0,
                            hbm_min_bad_ndiv: 0,
                            gpc_ndiv: 0,
                            gpc_min_bad_ndiv: 0,
                            hbm_bw_gbps: 0.0,
                            sm_gflops: 0.0,
                            testing_domain: ClockDomain::None,
                            testing_ndiv: 0,
                            demotions: 0,
                            updated_epoch: 0,
                        });
                    cur_id = Some(id);
                }
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            if cur_id.is_none() {
                if key == "schema_version" {
                    if let Ok(v) = val.parse::<u32>() {
                        store.schema_version = v;
                    }
                }
                continue;
            }
            let Some(prof) = cur_id.as_ref().and_then(|id| store.profiles.get_mut(id)) else {
                continue;
            };
            match key {
                "family" => prof.family = GpuFamily::parse(val),
                "pci_device" => {
                    let hex = val.strip_prefix("0x").unwrap_or(val);
                    if let Ok(d) = u16::from_str_radix(hex, 16) {
                        prof.pci_device = d;
                    }
                }
                "last_bdf" => prof.last_bdf = val.to_string(),
                "uuid" => {
                    prof.uuid = if val.is_empty() {
                        None
                    } else {
                        Some(val.to_string())
                    };
                }
                "status" => prof.status = ProfileStatus::parse(val),
                "hbm_ndiv" => {
                    if let Ok(n) = val.parse::<u16>() {
                        prof.hbm_ndiv = n;
                    }
                }
                "hbm_min_bad_ndiv" => {
                    if let Ok(n) = val.parse::<u16>() {
                        prof.hbm_min_bad_ndiv = n;
                    }
                }
                "gpc_ndiv" => {
                    if let Ok(n) = val.parse::<u16>() {
                        prof.gpc_ndiv = n;
                    }
                }
                "gpc_min_bad_ndiv" => {
                    if let Ok(n) = val.parse::<u16>() {
                        prof.gpc_min_bad_ndiv = n;
                    }
                }
                "hbm_bw_gbps" => {
                    if let Ok(n) = val.parse::<f32>() {
                        prof.hbm_bw_gbps = n;
                    }
                }
                "sm_gflops" => {
                    if let Ok(n) = val.parse::<f32>() {
                        prof.sm_gflops = n;
                    }
                }
                "testing_domain" => prof.testing_domain = ClockDomain::parse(val),
                "testing_ndiv" => {
                    if let Ok(n) = val.parse::<u16>() {
                        prof.testing_ndiv = n;
                    }
                }
                "demotions" => {
                    if let Ok(n) = val.parse::<u32>() {
                        prof.demotions = n;
                    }
                }
                "updated_epoch" => {
                    if let Ok(n) = val.parse::<u64>() {
                        prof.updated_epoch = n;
                    }
                }
                _ => {}
            }
        }
        store
    }

    pub fn serialize(&self) -> String {
        let mut out = String::new();
        out.push_str("# Managed by nvdriver-tune (per-GPU silicon capability store)\n");
        out.push_str(&format!("schema_version = {}\n", SCHEMA_VERSION));
        for p in self.profiles.values() {
            out.push('\n');
            out.push_str(&format!("[{}]\n", p.id));
            out.push_str(&format!("family = {}\n", p.family.as_str()));
            out.push_str(&format!("pci_device = 0x{:04x}\n", p.pci_device));
            out.push_str(&format!("last_bdf = {}\n", p.last_bdf));
            if let Some(u) = &p.uuid {
                out.push_str(&format!("uuid = {u}\n"));
            }
            out.push_str(&format!("status = {}\n", p.status.as_str()));
            out.push_str(&format!("hbm_ndiv = {}\n", p.hbm_ndiv));
            out.push_str(&format!("hbm_min_bad_ndiv = {}\n", p.hbm_min_bad_ndiv));
            out.push_str(&format!("gpc_ndiv = {}\n", p.gpc_ndiv));
            out.push_str(&format!("gpc_min_bad_ndiv = {}\n", p.gpc_min_bad_ndiv));
            out.push_str(&format!("hbm_bw_gbps = {:.1}\n", p.hbm_bw_gbps));
            out.push_str(&format!("sm_gflops = {:.1}\n", p.sm_gflops));
            out.push_str(&format!("testing_domain = {}\n", p.testing_domain.as_str()));
            out.push_str(&format!("testing_ndiv = {}\n", p.testing_ndiv));
            out.push_str(&format!("demotions = {}\n", p.demotions));
            out.push_str(&format!("updated_epoch = {}\n", p.updated_epoch));
        }
        out
    }

    /// Writes `profiles.conf` durably (`write` -> `sync_all` -> atomic `rename` -> dir `sync_all`).
    pub fn save_atomic(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp = tmp_path(path);
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp)?;
            f.write_all(self.serialize().as_bytes())?;
            f.sync_all()?;
        }
        fs::rename(&tmp, path)?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                if let Ok(dir) = File::open(parent) {
                    let _ = dir.sync_all();
                }
            }
        }
        Ok(())
    }

    /// Finds a mutable profile by its current/last PCI BDF.
    pub fn find_by_bdf_mut(&mut self, bdf: &str) -> Option<&mut GpuProfile> {
        self.profiles.values_mut().find(|p| p.last_bdf == bdf)
    }
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(format!(".tmp.{}", sys::current_pid()));
    PathBuf::from(s)
}

/// Exclusive advisory `flock` guard protecting `profiles.conf` across concurrent invocations.
pub struct StateLock {
    file: File,
}

impl StateLock {
    pub fn acquire(state_path: &Path) -> io::Result<Self> {
        if let Some(parent) = state_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut lock_os = state_path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(PathBuf::from(lock_os))?;
        let rc = unsafe { sys::flock(file.as_raw_fd(), sys::LOCK_EX) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { file })
    }
}

impl Drop for StateLock {
    fn drop(&mut self) {
        unsafe {
            let _ = sys::flock(self.file.as_raw_fd(), sys::LOCK_UN);
        }
    }
}

pub fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_gpu() -> DiscoveredGpu {
        DiscoveredGpu {
            bdf: "0000:81:00.0".into(),
            id: "dsn:0123456789abcdef".into(),
            dsn: Some(0x0123_4567_89ab_cdef),
            uuid: Some("GPU-11223344-5566-7788-99aa-bbccddeeff00".into()),
            minor: Some(0),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        }
    }

    #[test]
    fn round_trip_serialize_and_parse() {
        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&sample_gpu());
        prof.status = ProfileStatus::Calibrated;
        prof.hbm_ndiv = 78;
        prof.hbm_min_bad_ndiv = 82;
        prof.gpc_ndiv = 184;
        prof.gpc_min_bad_ndiv = 190;
        prof.hbm_bw_gbps = 912.5;
        prof.sm_gflops = 14123.4;
        prof.demotions = 2;
        store.profiles.insert(prof.id.clone(), prof.clone());

        let text = store.serialize();
        let parsed = ProfileStore::parse(&text);
        assert_eq!(parsed.schema_version, SCHEMA_VERSION);
        let p2 = parsed.profiles.get(&prof.id).unwrap();
        assert_eq!(p2.hbm_ndiv, 78);
        assert_eq!(p2.hbm_min_bad_ndiv, 82);
        assert_eq!(p2.gpc_ndiv, 184);
        assert_eq!(p2.gpc_min_bad_ndiv, 190);
        assert_eq!(p2.status, ProfileStatus::Calibrated);
        assert_eq!(p2.demotions, 2);
    }

    #[test]
    fn crash_breadcrumb_blacklists_failed_rung_and_steps_down() {
        let mut prof = GpuProfile::new_for_gpu(&sample_gpu());
        prof.testing_domain = ClockDomain::Gpc;
        prof.testing_ndiv = 190;
        prof.status = ProfileStatus::Probing;

        assert!(prof.reconcile_crash_breadcrumb(true));
        assert_eq!(prof.testing_domain, ClockDomain::None);
        assert_eq!(prof.testing_ndiv, 0);
        assert_eq!(prof.gpc_min_bad_ndiv, 190);
        assert_eq!(prof.gpc_ndiv, 184);
        assert_eq!(prof.status, ProfileStatus::Demoted);
        assert_eq!(prof.demotions, 1);
        assert!(!prof.is_gpc_allowed(190));
        assert!(prof.is_gpc_allowed(184));
    }

    #[test]
    fn demote_hbm_and_gpc_step_down_to_floor() {
        let mut prof = GpuProfile::new_for_gpu(&sample_gpu());
        prof.hbm_ndiv = 82;
        assert_eq!(prof.demote_hbm(Some(82), None), Some(78));
        assert_eq!(prof.hbm_min_bad_ndiv, 82);
        assert_eq!(prof.demote_hbm(Some(78), Some(65)), Some(65));
        assert_eq!(prof.demote_hbm(Some(65), None), None);

        prof.gpc_ndiv = 190;
        assert_eq!(prof.demote_gpc(true), Some(184));
        assert_eq!(prof.demote_gpc(true), Some(180));
        assert_eq!(prof.demote_gpc(true), Some(172));
        assert_eq!(prof.demote_gpc(true), None);
    }
}
