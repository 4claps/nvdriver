//! Sysfs module-parameter map I/O, modprobe override detection, and idle-GPU checks.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::Path;

use crate::gpu::{compact_bdf, normalize_bdf};

pub const SYSFS_PARAMS_DIR: &str = "/sys/module/nvidia_rs/parameters";
pub const MODPROBE_DIR: &str = "/etc/modprobe.d";
/// Kernel `module_param_string(..., 256)` max payload length (excluding NUL).
pub const MAX_MAP_BYTES: usize = 255;

/// Parses a kernel `*_ndiv_map` string like `"0000:81:00.0=82,82:00.0=65"` into canonical BDF -> value.
pub fn parse_bdf_map(raw: &str) -> BTreeMap<String, u16> {
    let mut out = BTreeMap::new();
    for token in raw.trim().split([',', ' ', '\t', '\n']) {
        let tok = token.trim();
        if tok.is_empty() {
            continue;
        }
        let Some((k, v)) = tok.split_once('=') else {
            continue;
        };
        let Some(bdf) = normalize_bdf(k) else {
            continue;
        };
        if let Ok(val) = v.trim().parse::<u16>() {
            out.insert(bdf, val);
        }
    }
    out
}

/// Formats a canonical BDF -> value map into a kernel-compatible string `<= 255` bytes.
/// Uses full `dddd:bb:dd.f=val` when it fits, falling back to compact `bb:dd.f=val` for domain 0.
pub fn format_bdf_map(entries: &BTreeMap<String, u16>) -> String {
    let full: Vec<String> = entries.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let joined = full.join(",");
    if joined.len() <= MAX_MAP_BYTES {
        return joined;
    }
    let mut out = String::new();
    for (k, v) in entries {
        let piece = format!("{}={v}", compact_bdf(k));
        let sep = usize::from(!out.is_empty());
        if out.len() + sep + piece.len() > MAX_MAP_BYTES {
            break;
        }
        if !out.is_empty() {
            out.push(',');
        }
        out.push_str(&piece);
    }
    out
}

/// Manual user overrides discovered in `/etc/modprobe.d/*.conf`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ManualOverrides {
    /// Set of parameter names explicitly configured by the administrator (e.g. `"v100_hbm_ndiv"`).
    pub global_params: Vec<String>,
    /// Per-parameter explicit BDF locks from `*_map=` options.
    pub mapped_bdfs: BTreeMap<String, BTreeMap<String, u16>>,
}

impl ManualOverrides {
    /// True if the administrator explicitly pinned `param` globally or for `bdf`.
    pub fn is_locked(
        &self,
        global_param: Option<&str>,
        map_param: Option<&str>,
        bdf: &str,
    ) -> bool {
        if let Some(gp) = global_param {
            if self.global_params.iter().any(|p| p == gp) {
                return true;
            }
        }
        if let Some(mp) = map_param {
            if self
                .mapped_bdfs
                .get(mp)
                .is_some_and(|m| m.contains_key(bdf))
            {
                return true;
            }
        }
        false
    }
}

/// Parses `options nvidia_rs ...` lines from a modprobe config snippet.
pub fn parse_modprobe_overrides(text: &str) -> ManualOverrides {
    let mut out = ManualOverrides::default();
    let mut logical = String::new();
    for raw in text.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if let Some(cont) = line.strip_suffix('\\') {
            logical.push_str(cont);
            logical.push(' ');
            continue;
        }
        logical.push_str(line);
        parse_modprobe_logical_line(&logical, &mut out);
        logical.clear();
    }
    if !logical.is_empty() {
        parse_modprobe_logical_line(&logical, &mut out);
    }
    out
}

fn parse_modprobe_logical_line(line: &str, out: &mut ManualOverrides) {
    let mut tokens = line.split_whitespace();
    if tokens.next() != Some("options") {
        return;
    }
    let Some(module) = tokens.next() else {
        return;
    };
    if module != "nvidia_rs" && module != "nvidia-rs" {
        return;
    }
    for tok in tokens {
        let Some((key, raw_val)) = tok.split_once('=') else {
            continue;
        };
        let val = raw_val.trim_matches(['"', '\'']);
        match key {
            "v100_hbm_ndiv" | "p100_hbm_ndiv" | "ga100_hbm_ndiv" => {
                // `0` is the stock/default unset value; treat non-zero as explicit admin override.
                if val.parse::<u32>().is_ok_and(|n| n > 0)
                    && !out.global_params.iter().any(|p| p == key)
                {
                    out.global_params.push(key.to_string());
                }
            }
            "v100_p0_gpc_ndiv" => {
                // `511` (auto) and `0` are defaults; any explicit concrete NDIV locks GPC tuning.
                if val.parse::<u32>().is_ok_and(|n| n > 0 && n != 511)
                    && !out.global_params.iter().any(|p| p == key)
                {
                    out.global_params.push(key.to_string());
                }
            }
            "v100_hbm_ndiv_map"
            | "v100_p0_gpc_ndiv_map"
            | "p100_hbm_ndiv_map"
            | "ga100_hbm_ndiv_map" => {
                let parsed = parse_bdf_map(val);
                if !parsed.is_empty() {
                    out.mapped_bdfs
                        .entry(key.to_string())
                        .or_default()
                        .extend(parsed);
                }
            }
            _ => {}
        }
    }
}

/// Loads all manual `nvidia_rs` parameter overrides from `modprobe_dir` (`/etc/modprobe.d`).
pub fn load_modprobe_overrides(modprobe_dir: &Path) -> ManualOverrides {
    let mut combined = ManualOverrides::default();
    let Ok(entries) = fs::read_dir(modprobe_dir) else {
        return combined;
    };
    let mut paths: Vec<_> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("conf"))
        .collect();
    paths.sort();
    for path in paths {
        if let Ok(text) = fs::read_to_string(&path) {
            let parsed = parse_modprobe_overrides(&text);
            for p in parsed.global_params {
                if !combined.global_params.iter().any(|x| x == &p) {
                    combined.global_params.push(p);
                }
            }
            for (k, v) in parsed.mapped_bdfs {
                combined.mapped_bdfs.entry(k).or_default().extend(v);
            }
        }
    }
    combined
}

/// Reads a sysfs parameter string under `params_dir`.
pub fn read_param(params_dir: &Path, name: &str) -> Option<String> {
    fs::read_to_string(params_dir.join(name))
        .ok()
        .map(|s| s.trim().to_string())
}

/// Writes a sysfs parameter string under `params_dir`.
pub fn write_param(params_dir: &Path, name: &str, value: &str) -> io::Result<()> {
    fs::write(params_dir.join(name), value)
}

/// Reads the boolean `v100_pmu_volt` module parameter (defaults to `true` if absent).
pub fn read_v100_pmu_volt(params_dir: &Path) -> bool {
    !matches!(
        read_param(params_dir, "v100_pmu_volt").as_deref(),
        Some("0" | "N" | "n" | "false" | "False")
    )
}

/// Scans `/proc/<pid>/fd/*` to see if any active workload process (excluding `ignore_pid`
/// and idle persistence daemons like `nvidia-persistenced`) currently holds `/dev/nvidia<minor>`
/// or `/dev/nvidia-rs-rmapi-gpu<minor>` open.
pub fn is_gpu_open_by_other_process(proc_root: &Path, minor: u32, ignore_pid: u32) -> bool {
    let target_compat = format!("/dev/nvidia{minor}");
    let target_native = format!("/dev/nvidia-rs-rmapi-gpu{minor}");
    let Ok(entries) = fs::read_dir(proc_root) else {
        return false;
    };
    for entry in entries.flatten() {
        let Some(pid) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<u32>().ok())
        else {
            continue;
        };
        if pid == ignore_pid {
            continue;
        }
        // `nvidia-persistenced` holds device nodes open solely to keep driver state loaded
        // while GPUs are idle; do not treat it as an active user workload.
        if let Ok(comm) = fs::read_to_string(entry.path().join("comm")) {
            if comm.trim() == "nvidia-persistenced" {
                continue;
            }
        }
        let Ok(fds) = fs::read_dir(entry.path().join("fd")) else {
            continue;
        };
        for fd in fds.flatten() {
            let Ok(link) = fs::read_link(fd.path()) else {
                continue;
            };
            if let Some(s) = link.to_str() {
                if s == target_compat || s == target_native {
                    return true;
                }
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bdf_map_parse_format_and_compaction() {
        let parsed = parse_bdf_map("81:00.0=82, 0000:B3:00.0=65");
        assert_eq!(parsed.get("0000:81:00.0"), Some(&82));
        assert_eq!(parsed.get("0000:b3:00.0"), Some(&65));
        assert_eq!(format_bdf_map(&parsed), "0000:81:00.0=82,0000:b3:00.0=65");

        // 20 domain-0 GPUs exceed 255 bytes in full format -> compact `bb:dd.f=val` fits!
        let mut big = BTreeMap::new();
        for bus in 0x10u8..0x24u8 {
            big.insert(format!("0000:{bus:02x}:00.0"), 78);
        }
        let formatted = format_bdf_map(&big);
        assert!(formatted.len() <= MAX_MAP_BYTES);
        assert_eq!(parse_bdf_map(&formatted).len(), big.len());
    }

    #[test]
    fn modprobe_overrides_detect_explicit_admin_locks() {
        let conf = r#"
# Admin config
options nvidia_rs runtime_engines=1 v100_hbm_ndiv=0 \
    v100_p0_gpc_ndiv=511 v100_hbm_ndiv_map="0000:81:00.0=74"
"#;
        let ov = parse_modprobe_overrides(conf);
        assert!(ov.global_params.is_empty());
        assert!(ov.is_locked(
            Some("v100_hbm_ndiv"),
            Some("v100_hbm_ndiv_map"),
            "0000:81:00.0"
        ));
        assert!(!ov.is_locked(
            Some("v100_hbm_ndiv"),
            Some("v100_hbm_ndiv_map"),
            "0000:82:00.0"
        ));

        let conf2 = "options nvidia_rs v100_hbm_ndiv=80 v100_p0_gpc_ndiv=172\n";
        let ov2 = parse_modprobe_overrides(conf2);
        assert!(ov2.is_locked(Some("v100_hbm_ndiv"), None, "0000:82:00.0"));
        assert!(ov2.is_locked(Some("v100_p0_gpc_ndiv"), None, "0000:82:00.0"));
    }
}
