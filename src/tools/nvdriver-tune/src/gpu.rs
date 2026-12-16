//! Hardware discovery, PCIe Device Serial Number (DSN) extraction, and per-family clock ladders.

use std::fs;
use std::path::{Path, PathBuf};

/// Tunable GPU silicon families supported by `nvdriver-tune`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuFamily {
    /// GV100 (Tesla V100 / Quadro GV100 / CMP 100-210).
    Gv100,
    /// GP100 (Tesla P100 / CMP 100-100).
    Gp100,
    /// GA100 (A100 / CMP 170HX).
    Ga100,
    /// Any other NVIDIA GPU bound to `nvidia_rs` (inventoried without clock overrides).
    Other,
}

impl GpuFamily {
    /// Classifies an NVIDIA PCI device ID into its tuning family.
    pub const fn from_pci_device(device_id: u16) -> Self {
        match device_id {
            0x1d81 | 0x1db1..=0x1db8 | 0x1dba | 0x1df0 | 0x1df2 | 0x1df5 | 0x1df6 => Self::Gv100,
            0x15f7..=0x15f9 => Self::Gp100,
            0x20b0 | 0x20b2 | 0x20b5 | 0x20b9 => Self::Ga100,
            _ => Self::Other,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Gv100 => "gv100",
            Self::Gp100 => "gp100",
            Self::Ga100 => "ga100",
            Self::Other => "other",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "gv100" => Self::Gv100,
            "gp100" => Self::Gp100,
            "ga100" => Self::Ga100,
            _ => Self::Other,
        }
    }

    /// Descending HBM2/HBM2e NDIV ladder (highest unlock -> stock baseline).
    /// Matches `hbm_clock::HBM_BACKOFF_LADDER` on GV100.
    pub const fn hbm_ladder(self) -> &'static [u16] {
        match self {
            Self::Gv100 => &[82, 78, 74, 70, 67, 65],
            Self::Gp100 => &[62, 58, 56, 53],
            Self::Ga100 => &[56, 52, 48, 45],
            Self::Other => &[],
        }
    }

    /// Stock/safe HBM NDIV floor (0 = leave at stock).
    pub const fn stock_hbm_ndiv(self) -> u16 {
        match self {
            Self::Gv100 => 65,
            Self::Gp100 => 53,
            Self::Ga100 => 45,
            Self::Other => 0,
        }
    }

    /// Sysfs parameter name under `/sys/module/nvidia_rs/parameters/` for per-BDF HBM overrides.
    pub const fn hbm_map_param(self) -> Option<&'static str> {
        match self {
            Self::Gv100 => Some("v100_hbm_ndiv_map"),
            Self::Gp100 => Some("p100_hbm_ndiv_map"),
            Self::Ga100 => Some("ga100_hbm_ndiv_map"),
            Self::Other => None,
        }
    }

    /// Sysfs global parameter name for HBM overrides.
    pub const fn hbm_global_param(self) -> Option<&'static str> {
        match self {
            Self::Gv100 => Some("v100_hbm_ndiv"),
            Self::Gp100 => Some("p100_hbm_ndiv"),
            Self::Ga100 => Some("ga100_hbm_ndiv"),
            Self::Other => None,
        }
    }

    /// Descending P0 GPC NDIV ladder (highest tested boost -> safe all-bin baseline).
    /// When `pmu_volt_enabled` is false on GV100, the kernel holds boot voltage (~718.75 mV)
    /// and caps open-loop clocks at 1290 MHz (`172`).
    pub const fn gpc_ladder(self, pmu_volt_enabled: bool) -> &'static [u16] {
        match self {
            Self::Gv100 if pmu_volt_enabled => &[190, 184, 180, 172],
            Self::Gv100 => &[172],
            _ => &[],
        }
    }

    /// Safe all-bin P0 GPC NDIV baseline.
    pub const fn safe_gpc_ndiv(self) -> u16 {
        match self {
            Self::Gv100 => 172,
            _ => 0,
        }
    }

    /// Sysfs parameter name under `/sys/module/nvidia_rs/parameters/` for per-BDF GPC overrides.
    pub const fn gpc_map_param(self) -> Option<&'static str> {
        match self {
            Self::Gv100 => Some("v100_p0_gpc_ndiv_map"),
            _ => None,
        }
    }

    /// Converts an HBM NDIV to approximate MHz for display/logging.
    pub const fn hbm_ndiv_to_mhz(self, ndiv: u16) -> f32 {
        match self {
            Self::Gv100 | Self::Gp100 => (ndiv as f32) * 13.5,
            Self::Ga100 => (ndiv as f32) * 27.0,
            Self::Other => 0.0,
        }
    }

    /// Converts a GV100 GPC NDIV to MHz (`7.5 MHz` per step).
    pub const fn gpc_ndiv_to_mhz(self, ndiv: u16) -> f32 {
        match self {
            Self::Gv100 => (ndiv as f32) * 7.5,
            _ => 0.0,
        }
    }

    /// Returns the next lower HBM rung strictly below `current`, or `None` if already at floor.
    pub const fn next_lower_hbm(self, current: u16) -> Option<u16> {
        let ladder = self.hbm_ladder();
        let mut i = 0;
        while i < ladder.len() {
            if ladder[i] < current {
                return Some(ladder[i]);
            }
            i += 1;
        }
        None
    }

    /// Returns the next lower GPC rung strictly below `current`, or `None` if already at floor.
    pub const fn next_lower_gpc(self, current: u16, pmu_volt_enabled: bool) -> Option<u16> {
        let ladder = self.gpc_ladder(pmu_volt_enabled);
        let mut i = 0;
        while i < ladder.len() {
            if ladder[i] < current {
                return Some(ladder[i]);
            }
            i += 1;
        }
        None
    }
}

/// Live hwmon telemetry snapshot for a GPU (read without opening `/dev/nvidia*`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HwmonSample {
    pub gpc_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub gpu_util_pct: Option<u32>,
    pub mem_util_pct: Option<u32>,
    pub temp_c: Option<u32>,
    pub power_mw: Option<u32>,
}

/// Discovered NVIDIA GPU bound to `nvidia_rs`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredGpu {
    /// Canonical PCI BDF, e.g. `"0000:81:00.0"`.
    pub bdf: String,
    /// Stable hardware key: `"dsn:<16-hex>"`, `"uuid:<GPU-...>"`, or `"bdf:<bdf>"`.
    pub id: String,
    /// Optional PCIe Device Serial Number (64-bit).
    pub dsn: Option<u64>,
    /// Optional GPU UUID from `/proc/driver/nvidia/gpus/<bdf>/information`.
    pub uuid: Option<String>,
    /// Optional `/dev/nvidia<minor>` device minor.
    pub minor: Option<u32>,
    /// PCI device ID (e.g. `0x1db5`).
    pub pci_device: u16,
    pub family: GpuFamily,
}

/// Normalizes a PCI BDF string to lowercase `"dddd:bb:dd.f"` (assuming domain 0 if omitted).
pub fn normalize_bdf(raw: &str) -> Option<String> {
    let s = raw.trim().to_ascii_lowercase();
    let parts: Vec<&str> = s.split(':').collect();
    let (dom, bus, devfn) = match parts.as_slice() {
        [d, b, df] => (*d, *b, *df),
        [b, df] => ("0000", *b, *df),
        _ => return None,
    };
    let (dev, func) = devfn.split_once('.')?;
    let dom = u16::from_str_radix(dom, 16).ok()?;
    let bus = u8::from_str_radix(bus, 16).ok()?;
    let dev = u8::from_str_radix(dev, 16).ok()?;
    let func = u8::from_str_radix(func, 16).ok()?;
    if dev > 31 || func > 7 {
        return None;
    }
    Some(format!("{dom:04x}:{bus:02x}:{dev:02x}.{func:x}"))
}

/// Compact domain-0 BDF form (`"bb:dd.f"`) for dense sysfs `*_map` strings; full form otherwise.
pub fn compact_bdf(bdf: &str) -> &str {
    bdf.strip_prefix("0000:").unwrap_or(bdf)
}

/// Extracts the 64-bit PCIe Device Serial Number from PCIe Extended Capability `0x0003`
/// inside raw PCI configuration space (`>= 256` bytes).
pub fn parse_pcie_dsn(config: &[u8]) -> Option<u64> {
    if config.len() < 0x104 {
        return None;
    }
    let mut off = 0x100usize;
    let mut visited = 0usize;
    while off >= 0x100 && off + 4 <= config.len() && visited < 64 {
        let hdr = u32::from_le_bytes(config[off..off + 4].try_into().ok()?);
        if hdr == 0 || hdr == u32::MAX {
            return None;
        }
        let cap_id = (hdr & 0xffff) as u16;
        let next = ((hdr >> 20) & 0xfff) as usize;
        if cap_id == 0x0003 {
            if off + 12 > config.len() {
                return None;
            }
            let lo = u32::from_le_bytes(config[off + 4..off + 8].try_into().ok()?);
            let hi = u32::from_le_bytes(config[off + 8..off + 12].try_into().ok()?);
            let dsn = (u64::from(hi) << 32) | u64::from(lo);
            return if dsn != 0 && dsn != u64::MAX {
                Some(dsn)
            } else {
                None
            };
        }
        if next == 0 || next == off {
            break;
        }
        off = next;
        visited += 1;
    }
    None
}

/// Parses `GPU UUID:` and `Device Minor:` from `/proc/driver/nvidia/gpus/<bdf>/information`.
pub fn parse_proc_gpu_info(text: &str) -> (Option<String>, Option<u32>) {
    let mut uuid = None;
    let mut minor = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("GPU UUID:") {
            let val = rest.trim();
            if val.starts_with("GPU-") && !val.contains('?') {
                uuid = Some(val.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("Device Minor:") {
            if let Ok(m) = rest.trim().parse::<u32>() {
                minor = Some(m);
            }
        }
    }
    (uuid, minor)
}

/// Builds the canonical hardware identity string for a GPU.
pub fn build_gpu_id(dsn: Option<u64>, uuid: Option<&str>, bdf: &str) -> String {
    if let Some(d) = dsn {
        format!("dsn:{d:016x}")
    } else if let Some(u) = uuid {
        format!("uuid:{u}")
    } else {
        format!("bdf:{bdf}")
    }
}

fn read_hex_u16(path: &Path) -> Option<u16> {
    let s = fs::read_to_string(path).ok()?;
    let trimmed = s.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    u16::from_str_radix(hex, 16).ok()
}

fn read_u32_file(path: &Path) -> Option<u32> {
    fs::read_to_string(path).ok()?.trim().parse::<u32>().ok()
}

/// Discovers all NVIDIA GPUs currently bound to `nvidia_rs` under `sys_pci_root`
/// (typically `/sys/bus/pci/devices`) and enriches them from `proc_gpus_root`
/// (typically `/proc/driver/nvidia/gpus`).
pub fn discover_gpus_in(sys_pci_root: &Path, proc_gpus_root: &Path) -> Vec<DiscoveredGpu> {
    let Ok(entries) = fs::read_dir(sys_pci_root) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        let Some(name) = entry.file_name().to_str().map(str::to_string) else {
            continue;
        };
        let Some(bdf) = normalize_bdf(&name) else {
            continue;
        };
        // Only touch devices bound to `nvidia_rs`.
        let Ok(driver_target) = fs::read_link(dir.join("driver")) else {
            continue;
        };
        if driver_target.file_name().and_then(|n| n.to_str()) != Some("nvidia_rs") {
            continue;
        }
        if read_hex_u16(&dir.join("vendor")) != Some(0x10de) {
            continue;
        }
        let Some(pci_device) = read_hex_u16(&dir.join("device")) else {
            continue;
        };
        let dsn = fs::read(dir.join("config"))
            .ok()
            .and_then(|cfg| parse_pcie_dsn(&cfg));
        let (uuid, minor) = fs::read_to_string(proc_gpus_root.join(&bdf).join("information"))
            .ok()
            .map(|t| parse_proc_gpu_info(&t))
            .unwrap_or((None, None));
        let id = build_gpu_id(dsn, uuid.as_deref(), &bdf);
        out.push(DiscoveredGpu {
            bdf,
            id,
            dsn,
            uuid,
            minor,
            pci_device,
            family: GpuFamily::from_pci_device(pci_device),
        });
    }
    out.sort_by(|a, b| a.bdf.cmp(&b.bdf));
    out
}

/// Reads live hwmon telemetry for `bdf` under `sys_pci_root` without opening `/dev/nvidia*`.
pub fn read_hwmon_sample(sys_pci_root: &Path, bdf: &str) -> HwmonSample {
    let hwmon_root = sys_pci_root.join(bdf).join("hwmon");
    let Ok(entries) = fs::read_dir(&hwmon_root) else {
        return HwmonSample::default();
    };
    let mut hwmon_dir: Option<PathBuf> = None;
    for e in entries.flatten() {
        if e.file_name()
            .to_str()
            .is_some_and(|n| n.starts_with("hwmon"))
        {
            hwmon_dir = Some(e.path());
            break;
        }
    }
    let Some(dir) = hwmon_dir else {
        return HwmonSample::default();
    };
    HwmonSample {
        gpc_clock_mhz: read_u32_file(&dir.join("gpc_clock_mhz")),
        mem_clock_mhz: read_u32_file(&dir.join("mem_clock_mhz")),
        gpu_util_pct: read_u32_file(&dir.join("gpu_util_pct")),
        mem_util_pct: read_u32_file(&dir.join("mem_util_pct")),
        temp_c: read_u32_file(&dir.join("temp1_input")).map(|mc| mc / 1000),
        power_mw: read_u32_file(&dir.join("power1_average")).map(|uw| uw / 1000),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_pcie_dsn_walks_ext_cap_chain() {
        let mut cfg = vec![0u8; 0x200];
        // ExtCap at 0x100: cap_id=0x0001 (AER), next=0x140
        cfg[0x100..0x104].copy_from_slice(&(0x0001u32 | (0x140u32 << 20)).to_le_bytes());
        // ExtCap at 0x140: cap_id=0x0003 (DSN), next=0x000
        cfg[0x140..0x144].copy_from_slice(&0x0003u32.to_le_bytes());
        cfg[0x144..0x148].copy_from_slice(&0x89ab_cdefu32.to_le_bytes());
        cfg[0x148..0x14c].copy_from_slice(&0x0123_4567u32.to_le_bytes());
        assert_eq!(parse_pcie_dsn(&cfg), Some(0x0123_4567_89ab_cdef));
    }

    #[test]
    fn parse_pcie_dsn_handles_cycles_and_missing_cap() {
        let mut cfg = vec![0u8; 0x120];
        cfg[0x100..0x104].copy_from_slice(&(0x0001u32 | (0x100u32 << 20)).to_le_bytes());
        assert_eq!(parse_pcie_dsn(&cfg), None);
    }

    #[test]
    fn normalize_bdf_and_ladders() {
        assert_eq!(normalize_bdf("81:00.0").as_deref(), Some("0000:81:00.0"));
        assert_eq!(
            normalize_bdf("0000:B3:00.0").as_deref(),
            Some("0000:b3:00.0")
        );
        assert_eq!(normalize_bdf("bad"), None);
        assert_eq!(GpuFamily::from_pci_device(0x1db5), GpuFamily::Gv100);
        assert_eq!(GpuFamily::Gv100.next_lower_hbm(82), Some(78));
        assert_eq!(GpuFamily::Gv100.next_lower_hbm(65), None);
        assert_eq!(GpuFamily::Gv100.next_lower_gpc(190, true), Some(184));
        assert_eq!(GpuFamily::Gv100.next_lower_gpc(172, true), None);
        assert_eq!(GpuFamily::Gv100.gpc_ladder(false), &[172]);
    }

    #[test]
    fn parse_proc_info_extracts_uuid_and_minor() {
        let txt = "Model: \t\t NVIDIA GPU (0x1db5)\n\
                   GPU UUID: \t GPU-11223344-5566-7788-99aa-bbccddeeff00\n\
                   Device Minor: \t 3\n";
        let (uuid, minor) = parse_proc_gpu_info(txt);
        assert_eq!(
            uuid.as_deref(),
            Some("GPU-11223344-5566-7788-99aa-bbccddeeff00")
        );
        assert_eq!(minor, Some(3));
    }
}
