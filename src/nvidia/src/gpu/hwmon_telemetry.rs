//! Pure `no_std` 580.178.04 GSP-RM telemetry codec for Linux `/sys/class/hwmon`.
//!
//! Encodes request payloads and decodes live replies for both:
//! 1. Active TTL-cached GSP-RM polling from `hwmon_adapter.c` (making `/sys/class/hwmon`
//!    standalone for `lm-sensors` / `btop` / `nvtop` without any NVML daemon running).
//! 2. Zero-extra-RPC reply mirroring when an NVML client already queries these controls
//!    through `gsp_route.rs`.

/// `NV2080_CTRL_CMD_THERMAL_CHANNEL_GET_INFO` (1456 B).
pub const CMD_THERMAL_CHANNEL_GET_INFO: u32 = 0x2080_853a;
pub const LEN_THERMAL_CHANNEL_GET_INFO: usize = 1456;

/// `NV2080_CTRL_CMD_THERMAL_CHANNEL_GET_STATUS` (1832 B).
pub const CMD_THERMAL_CHANNEL_GET_STATUS: u32 = 0x2080_853b;
pub const LEN_THERMAL_CHANNEL_GET_STATUS: usize = 1832;

/// `NV2080_CTRL_CMD_THERMAL_EVENT_TEMP` (24 B).
pub const CMD_THERMAL_EVENT_TEMP: u32 = 0x2080_8546;
pub const LEN_THERMAL_EVENT_TEMP: usize = 24;
pub const THERMAL_EVENT_SLOWDOWN: u8 = 0x0d;
pub const THERMAL_EVENT_SHUTDOWN: u8 = 0x16;

/// `NV2080_CTRL_CMD_THERMAL_POLICY_GET_INFO` (1784 B). Ada GSP-RM answers `0x2080_8546`
/// with `NV_ERR_NOT_SUPPORTED`; libnvidia-ml then derives the limits from this policy pair.
pub const CMD_THERMAL_POLICY_GET_INFO: u32 = 0x2080_852a;
pub const LEN_THERMAL_POLICY_GET_INFO: usize = 1784;

/// `NV2080_CTRL_CMD_THERMAL_POLICY_GET_CONTROL` (1440 B).
pub const CMD_THERMAL_POLICY_GET_CONTROL: u32 = 0x2080_852c;
pub const LEN_THERMAL_POLICY_GET_CONTROL: usize = 1440;

/// `NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_INFO` (11680 B).
pub const CMD_PMGR_PWR_MONITOR_GET_INFO: u32 = 0x2080_a612;
pub const LEN_PMGR_PWR_MONITOR_GET_INFO: usize = 11680;

/// `NV2080_CTRL_CMD_PMGR_PWR_MONITOR_GET_STATUS` (16916 B).
pub const CMD_PMGR_PWR_MONITOR_GET_STATUS: u32 = 0x2080_a613;
pub const LEN_PMGR_PWR_MONITOR_GET_STATUS: usize = 16916;

/// `NV2080_CTRL_CMD_PMGR_PWR_POLICY_GET_INFO` (8620 B).
pub const CMD_PMGR_PWR_POLICY_GET_INFO: u32 = 0x2080_a618;
pub const LEN_PMGR_PWR_POLICY_GET_INFO: usize = 8620;

/// `NV2080_CTRL_CMD_PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET` (8 B).
pub const CMD_PMGR_PWR_POLICY_LIMIT_GET: u32 = 0x2080_a61f;
pub const LEN_PMGR_PWR_POLICY_LIMIT_GET: usize = 8;

/// `NV2080_CTRL_CMD_CLK_GET_INFO_V2` (1544 B).
pub const CMD_CLK_GET_INFO_V2: u32 = 0x2080_9004;
pub const LEN_CLK_GET_INFO_V2: usize = 1544;
pub const CLK_DOMAIN_GPCCLK: u32 = 0x0000_0001;
pub const CLK_DOMAIN_MCLK: u32 = 0x0000_0010;

/// `NV2080_CTRL_CMD_PERF_GET_UTILIZATION_V2` (1168 B).
pub const CMD_PERF_GET_UTILIZATION_V2: u32 = 0x2080_a097;
pub const LEN_PERF_GET_UTILIZATION_V2: usize = 1168;
pub const UTIL_DOMAIN_GR: u32 = 0x0000_0001;
pub const UTIL_DOMAIN_FB: u32 = 0x0000_0010;

/// `NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE` (4 B).
pub const CMD_PERF_GET_CURRENT_PSTATE: u32 = 0x2080_2068;
pub const LEN_PERF_GET_CURRENT_PSTATE: usize = 4;

/// `NV2080_CTRL_CMD_VOLT_RAILS_GET_INFO` (2188 B).
pub const CMD_VOLT_RAILS_GET_INFO: u32 = 0x2080_b201;
pub const LEN_VOLT_RAILS_GET_INFO: usize = 2188;

/// `NV2080_CTRL_CMD_VOLT_RAILS_GET_STATUS` (3232 B).
pub const CMD_VOLT_RAILS_GET_STATUS: u32 = 0x2080_b202;
pub const LEN_VOLT_RAILS_GET_STATUS: usize = 3232;
pub const VOLT_RAIL_DOMAIN_LOGIC: u8 = 1;

/// `HwmonSample::valid_mask` bits.
pub const VALID_TEMP: u32 = 1 << 0;
pub const VALID_TEMP_MAX: u32 = 1 << 1;
pub const VALID_TEMP_CRIT: u32 = 1 << 2;
pub const VALID_POWER: u32 = 1 << 3;
pub const VALID_POWER_CAP: u32 = 1 << 4;
pub const VALID_VOLT: u32 = 1 << 5;
pub const VALID_GPC_CLK: u32 = 1 << 6;
pub const VALID_MEM_CLK: u32 = 1 << 7;
pub const VALID_GPU_UTIL: u32 = 1 << 8;
pub const VALID_MEM_UTIL: u32 = 1 << 9;
pub const VALID_PSTATE: u32 = 1 << 10;

/// C-ABI telemetry snapshot shared between Rust GSP-RM polling and `hwmon_adapter.c`.
/// Must stay layout-identical to `struct nv_rs_hwmon_sample` in `hwmon_adapter.h`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HwmonSample {
    pub valid_mask: u32,
    pub temp_mc: i32,
    pub temp_max_mc: i32,
    pub temp_crit_mc: i32,
    pub power_uw: u64,
    pub power_cap_uw: u64,
    pub volt_mv: u32,
    pub gpc_mhz: u32,
    pub mem_mhz: u32,
    pub gpu_util_pct: u32,
    pub mem_util_pct: u32,
    pub pstate: u32,
}

impl HwmonSample {
    /// Builds a field-masked snapshot containing ONLY measurements that actually
    /// arrived from a live poll. Unavailable (`None`) fields keep their `valid_mask`
    /// bit cleared so `/sys/class/hwmon` returns `-ENODATA` instead of publishing
    /// cached fallback defaults (such as 30 C / 830 mV).
    pub fn from_optional_readings(
        temp_c: Option<u32>,
        power_mw: Option<u32>,
        gpc_khz: Option<u32>,
        mclk_khz: Option<u32>,
        gpu_util_pct: Option<u32>,
        mem_util_pct: Option<u32>,
    ) -> Self {
        let mut s = Self::default();
        if let Some(c) = temp_c {
            if c > 0 && c <= 150 {
                s.temp_mc = (c * 1000) as i32;
                s.valid_mask |= VALID_TEMP;
            }
        }
        if let Some(mw) = power_mw {
            if mw > 0 {
                s.power_uw = u64::from(mw) * 1000;
                s.valid_mask |= VALID_POWER;
            }
        }
        if let Some(khz) = gpc_khz {
            let mhz = khz / 1000;
            if mhz > 0 {
                s.gpc_mhz = mhz.min(i32::MAX as u32);
                s.valid_mask |= VALID_GPC_CLK;
            }
        }
        if let Some(khz) = mclk_khz {
            let mhz = khz / 1000;
            if mhz > 0 {
                s.mem_mhz = mhz.min(i32::MAX as u32);
                s.valid_mask |= VALID_MEM_CLK;
            }
        }
        if let Some(pct) = gpu_util_pct {
            s.gpu_util_pct = pct.min(100);
            s.valid_mask |= VALID_GPU_UTIL;
        }
        if let Some(pct) = mem_util_pct {
            s.mem_util_pct = pct.min(100);
            s.valid_mask |= VALID_MEM_UTIL;
        }
        s
    }

    /// Adds rail voltage in millivolts from a microvolt reading when `>= 1 mV`.
    pub fn with_volt_uv(mut self, volt_uv: u32) -> Self {
        if volt_uv >= 1000 {
            self.volt_mv = (volt_uv / 1000).min(i32::MAX as u32);
            self.valid_mask |= VALID_VOLT;
        }
        self
    }

    /// Adds a performance state index (`0..=15`, e.g. `0` for `P0`, `8` for `P8`).
    pub fn with_pstate(mut self, pstate: u32) -> Self {
        if pstate <= 15 {
            self.pstate = pstate;
            self.valid_mask |= VALID_PSTATE;
        }
        self
    }
}

use crate::le::{get::u32 as rd32, set::u32 as wr32};

/// Converts NVIDIA S24.8 fixed-point Celsius to millidegrees Celsius in `i64`
/// so callers can validate range before narrowing to `i32`.
#[inline(always)]
pub fn fxp24_8_to_millic_i64(raw: i32) -> i64 {
    (i64::from(raw) * 1000) >> 8
}

/// Converts NVIDIA S24.8 fixed-point Celsius to millidegrees Celsius, saturating on overflow.
#[inline(always)]
pub fn fxp24_8_to_millic(raw: i32) -> i32 {
    fxp24_8_to_millic_i64(raw).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
}

/// Extracts the primary GPU thermal channel index from a `0x2080_853a` reply.
pub fn parse_thermal_channel_info(buf: &[u8]) -> Option<u8> {
    if buf.len() < 0x28 {
        return None;
    }
    let pri_gpu_avg = buf[0x24];
    if pri_gpu_avg < 32 {
        return Some(pri_gpu_avg);
    }
    let pri_gpu_max = buf[0x25];
    if pri_gpu_max < 32 {
        return Some(pri_gpu_max);
    }
    let mask = rd32(buf, 0x04)?;
    if mask != 0 {
        Some(mask.trailing_zeros() as u8)
    } else {
        None
    }
}

/// Encodes a `0x2080_853b` (`THERMAL_CHANNEL_GET_STATUS`) request for channel `ch`.
pub fn encode_thermal_channel_status_req(buf: &mut [u8], ch: u8) -> bool {
    if buf.len() < LEN_THERMAL_CHANNEL_GET_STATUS || ch >= 32 {
        return false;
    }
    wr32(buf, 0x00, 1);
    wr32(buf, 0x04, 1u32 << ch);
    true
}

/// Decodes GPU temperature in millidegrees Celsius from a `0x2080_853b` reply.
pub fn decode_thermal_channel_status(buf: &[u8], ch: Option<u8>) -> Option<i32> {
    if buf.len() < 0x28 + 0x38 {
        return None;
    }
    let mask = rd32(buf, 0x04)?;
    let idx = match ch {
        Some(c) => {
            if c < 32 && (mask == 0 || (mask & (1u32 << c)) != 0) {
                c as usize
            } else {
                return None;
            }
        }
        None if mask != 0 => mask.trailing_zeros() as usize,
        None => return None,
    };
    let base = 0x28 + idx * 0x38;
    let raw = rd32(buf, base + 4)? as i32;
    let mc = fxp24_8_to_millic_i64(raw);
    if (-40_000..=150_000).contains(&mc) && mc != 0 {
        Some(mc as i32)
    } else {
        None
    }
}

/// Encodes a `0x2080_8546` (`THERMAL_EVENT_TEMP`) request for `event_id`.
pub fn encode_thermal_event_temp_req(buf: &mut [u8], event_id: u8) -> bool {
    if buf.len() < LEN_THERMAL_EVENT_TEMP {
        return false;
    }
    buf[0] = event_id;
    true
}

/// Decodes a thermal limit (m°C) from a `0x2080_8546` reply.
pub fn decode_thermal_event_temp(buf: &[u8]) -> Option<i32> {
    if buf.len() < 8 {
        return None;
    }
    let raw = rd32(buf, 0x04)? as i32;
    let mc = fxp24_8_to_millic_i64(raw);
    if (30_000..=150_000).contains(&mc) {
        Some(mc as i32)
    } else {
        None
    }
}

/// Extracts `(objMask, gpuMaxIdx)` from a `0x2080_852a` reply (libnvidia-ml `0xb6240`):
/// `objMask` at `+0x08`, `policyIdxs[3]` (GPU max operating temp policy) at `+0x13`.
pub fn parse_thermal_policy_info(buf: &[u8]) -> Option<(u32, u8)> {
    let mask = rd32(buf, 0x08)?;
    let idx = *buf.get(0x13)?;
    (mask != 0 && idx < 16 && mask & (1 << idx) != 0).then_some((mask, idx))
}

/// Encodes a `0x2080_852c` request: `objMask` at `+0x08` (libnvidia-ml `0xb70a4`).
pub fn encode_thermal_policy_control_req(buf: &mut [u8], mask: u32) -> bool {
    if buf.len() < LEN_THERMAL_POLICY_GET_CONTROL || mask == 0 {
        return false;
    }
    wr32(buf, 0x08, mask);
    true
}

/// Decodes `(slowdown_mc, shutdown_mc)` from a `0x2080_852c` reply (`0x2080_852a` supplied
/// `gpu_max_idx`). The GPU max operating temp is the S24.8 value at `0x24 + 88 * idx`; the
/// header holds two T.Limit offsets (`+0x18`, `+0x1c`, S24.8 C, `0xff00` = unset) relative to
/// it (`T.Limit = max_op - T`), so the absolute threshold is `max_op - offset`. The offsets are
/// not labelled in the header, so the lower threshold is slowdown and the higher is shutdown.
pub fn decode_thermal_policy_limits(buf: &[u8], gpu_max_idx: u8) -> Option<(i32, i32)> {
    let max_mc = fxp24_8_to_millic_i64(rd32(buf, 0x24 + 88 * usize::from(gpu_max_idx))? as i32);
    if !(30_000..=150_000).contains(&max_mc) {
        return None;
    }
    let abs = |off: usize| -> Option<i64> {
        let raw = rd32(buf, off)? as i32;
        (raw != 0xff00).then_some(max_mc - fxp24_8_to_millic_i64(raw))
    };
    let (a, b) = (abs(0x18)?, abs(0x1c)?);
    let (lo, hi) = (a.min(b), a.max(b));
    ((30_000..=150_000).contains(&lo) && hi <= 150_000 && lo != hi)
        .then_some((lo as i32, hi as i32))
}

/// Extracts the power monitor channel mask from a `0x2080_a612` reply.
/// `NV2080_CTRL_PMGR_PWR_MONITOR_GET_INFO_PARAMS`: `channelMask` is at `+0x08`
/// (`super.objMask` after the 8-byte header).
pub fn parse_pwr_monitor_info(buf: &[u8]) -> Option<u32> {
    let mask8 = rd32(buf, 0x08).unwrap_or(0);
    if mask8 != 0 {
        return Some(mask8);
    }
    let mask4 = rd32(buf, 0x04).unwrap_or(0);
    (mask4 != 0).then_some(mask4)
}

/// Encodes a `0x2080_a613` (`PMGR_PWR_MONITOR_GET_STATUS`) request.
pub fn encode_pwr_monitor_status_req(buf: &mut [u8], channel_mask: u32) -> bool {
    if buf.len() < LEN_PMGR_PWR_MONITOR_GET_STATUS || channel_mask == 0 {
        return false;
    }
    wr32(buf, 0x00, 0xff);
    wr32(buf, 0x04, channel_mask);
    true
}

/// Decodes total GPU board power in microwatts from a `0x2080_a613` reply.
pub fn decode_pwr_monitor_status(buf: &[u8]) -> Option<u64> {
    let mw = rd32(buf, 0x08)?;
    if (1..=2_000_000).contains(&mw) {
        Some(u64::from(mw) * 1000)
    } else {
        None
    }
}

/// Selects the `0x2080_a61f` request index the way libnvidia-ml 580.178.04 does
/// (`nvmlDeviceGetPowerManagementLimit`, `0xfee25`): `1` when `policyIdxs[0]` (`+0x28`) is
/// present, else `8` when `policyIdxs[2]` (`+0x2a`) is present, else `3` when
/// `policyIdxMap[3]` (`+0x47`) is present (`0xff` = absent). All are literal semantic indices.
pub fn parse_pwr_policy_info(buf: &[u8]) -> Option<u8> {
    if buf.len() < 0x30 {
        return None;
    }
    if buf[0x28] != 0xff {
        Some(0x01)
    } else if buf[0x2a] != 0xff {
        Some(0x08)
    } else if buf.len() > 0x47 && buf[0x47] != 0xff {
        Some(0x03)
    } else {
        None
    }
}

/// Encodes a `0x2080_a61f` (`PMGR_PWR_POLICY_IDX_LIMIT_ARB_OUTPUT_GET`) request.
pub fn encode_pwr_policy_limit_req(buf: &mut [u8], policy_idx: u8) -> bool {
    if buf.len() < LEN_PMGR_PWR_POLICY_LIMIT_GET || policy_idx >= 32 {
        return false;
    }
    buf[0] = policy_idx;
    true
}

/// Decodes active GPU power cap in microwatts from a `0x2080_a61f` reply.
pub fn decode_pwr_policy_limit(buf: &[u8]) -> Option<u64> {
    let mw = rd32(buf, 0x04)?;
    if (1_000..=2_000_000).contains(&mw) {
        Some(u64::from(mw) * 1000)
    } else {
        None
    }
}

/// Encodes a `0x2080_9004` (`CLK_GET_INFO_V2`) request for GPCCLK and MCLK.
pub fn encode_clk_get_info_v2_req(buf: &mut [u8]) -> bool {
    if buf.len() < LEN_CLK_GET_INFO_V2 {
        return false;
    }
    wr32(buf, 0x00, 0);
    wr32(buf, 0x04, 2);
    wr32(buf, 8 + 4, CLK_DOMAIN_GPCCLK);
    wr32(buf, 8 + 48 + 4, CLK_DOMAIN_MCLK);
    true
}

/// Decodes `(gpc_mhz, mem_mhz)` from a `0x2080_9004` reply (`None` if domain absent/zero).
pub fn decode_clk_get_info_v2(buf: &[u8]) -> (Option<u32>, Option<u32>) {
    let Some(count) = rd32(buf, 0x04) else {
        return (None, None);
    };
    let count = (count as usize).min(32);
    let mut gpc = None;
    let mut mem = None;
    for i in 0..count {
        let base = 8 + i * 48;
        if base + 12 > buf.len() {
            break;
        }
        let dom = rd32(buf, base + 4).unwrap_or(0);
        let khz = rd32(buf, base + 8).unwrap_or(0);
        if khz == 0 {
            continue;
        }
        let mhz = khz / 1000;
        if dom == CLK_DOMAIN_GPCCLK && mhz > 0 {
            gpc = Some(mhz);
        } else if dom == CLK_DOMAIN_MCLK && mhz > 0 {
            mem = Some(mhz);
        }
    }
    (gpc, mem)
}

/// Encodes a `0x2080_a097` (`PERF_GET_UTILIZATION_V2`) request for GR and FB utilization.
pub fn encode_perf_util_v2_req(buf: &mut [u8]) -> bool {
    if buf.len() < LEN_PERF_GET_UTILIZATION_V2 {
        return false;
    }
    wr32(buf, 0x00, 2);
    wr32(buf, 0x04, UTIL_DOMAIN_GR);
    wr32(buf, 0x14, UTIL_DOMAIN_FB);
    true
}

/// Decodes `(gpu_util_pct, mem_util_pct)` from a `0x2080_a097` reply.
///
/// Both `GP100` stock 580.178.04 and `AD106M` GSP-RM 580.178.04 return a populated
/// `samplingPeriodUs` (`+0x488`, e.g. `167_000` / `200_000`) with `bValid` (`+0x48c`) set
/// to `0`, while `nvdriver`'s native handler sets `+0x48c = 1`. Reject only when both
/// trailing words are zero (untouched request buffer).
pub fn decode_perf_util_v2(buf: &[u8]) -> (Option<u32>, Option<u32>) {
    if rd32(buf, 0x488).unwrap_or(0) == 0 && rd32(buf, 0x48c).unwrap_or(0) == 0 {
        return (None, None);
    }
    let Some(n) = rd32(buf, 0x00) else {
        return (None, None);
    };
    let n = (n as usize).min(32);
    let mut gpu = None;
    let mut mem = None;
    for i in 0..n {
        let base = 4 + i * 16;
        if base + 8 > buf.len() {
            break;
        }
        let dom = rd32(buf, base).unwrap_or(0);
        let pct = rd32(buf, base + 4).unwrap_or(0).min(100);
        if dom == UTIL_DOMAIN_GR {
            gpu = Some(pct);
        } else if dom == UTIL_DOMAIN_FB {
            mem = Some(pct);
        }
    }
    (gpu, mem)
}

/// Decodes current P-state index (`0..=15`) from a `0x2080_2068` bitmask reply.
pub fn decode_current_pstate(buf: &[u8]) -> Option<u32> {
    let mask = rd32(buf, 0x00)?;
    if mask == 0 {
        return None;
    }
    let idx = mask.trailing_zeros();
    (idx <= 15).then_some(idx)
}

/// Extracts `(rail_mask, primary_rail_idx)` from a `0x2080_b201` (`VOLT_RAILS_GET_INFO`) reply.
///
/// Prefers the first rail whose `voltDomain` (`+0x3f + idx * 0x44`) equals
/// [`VOLT_RAIL_DOMAIN_LOGIC`], falling back to the lowest set bit in `railMask` (`+0x04`).
pub fn parse_volt_rails_info(buf: &[u8]) -> Option<(u32, u8)> {
    if buf.len() < LEN_VOLT_RAILS_GET_INFO {
        return None;
    }
    let mask = rd32(buf, 0x04)?;
    if mask == 0 {
        return None;
    }
    for idx in 0..32usize {
        if (mask & (1u32 << idx)) != 0 && buf[0x3f + idx * 0x44] == VOLT_RAIL_DOMAIN_LOGIC {
            return Some((mask, idx as u8));
        }
    }
    Some((mask, mask.trailing_zeros() as u8))
}

/// Encodes a `0x2080_b202` (`VOLT_RAILS_GET_STATUS`) request for `rail_mask`.
pub fn encode_volt_rails_status_req(buf: &mut [u8], rail_mask: u32) -> bool {
    if buf.len() < LEN_VOLT_RAILS_GET_STATUS || rail_mask == 0 {
        return false;
    }
    wr32(buf, 0x00, 0xff);
    wr32(buf, 0x04, rail_mask);
    true
}

/// Decodes GPU core voltage in millivolts from a `0x2080_b202` reply.
pub fn decode_volt_rails_status_mv(buf: &[u8], rail_idx: Option<u8>) -> Option<u32> {
    if buf.len() < LEN_VOLT_RAILS_GET_STATUS {
        return None;
    }
    let mask = rd32(buf, 0x04).unwrap_or(0);
    let idx = match rail_idx {
        Some(c) => {
            if c < 32 && (mask == 0 || (mask & (1u32 << c)) != 0) {
                c as usize
            } else {
                return None;
            }
        }
        None if mask != 0 => mask.trailing_zeros() as usize,
        None => return None,
    };
    let uv = rd32(buf, 0x24 + idx * 0x64)?;
    if (100_000..=2_500_000).contains(&uv) {
        Some(uv / 1000)
    } else {
        None
    }
}

/// Zero-extra-RPC reply sniffer: extracts any hwmon telemetry from a successful GSP-RM
/// `RM_CONTROL` reply already issued by an NVML/CUDA client.
///
/// For `CMD_THERMAL_CHANNEL_GET_STATUS` (`0x2080_853b`), only mirrors temperature when
/// `primary_therm_ch` is known (`Some(ch)`) and present in the reply's channel mask so
/// non-GPU thermal channels (e.g. VRAM/memory channel 28) never overwrite `temp1_input`.
#[inline(never)]
pub fn mirror_control_reply(
    cmd: u32,
    params: &[u8],
    primary_therm_ch: Option<u8>,
    out: &mut HwmonSample,
) -> bool {
    mirror_control_reply_with_volt(cmd, params, primary_therm_ch, None, out)
}

/// Variant of [`mirror_control_reply`] that also mirrors `0x2080_b202` (`VOLT_RAILS_GET_STATUS`)
/// using the discovered primary logic voltage rail index.
#[inline(never)]
pub fn mirror_control_reply_with_volt(
    cmd: u32,
    params: &[u8],
    primary_therm_ch: Option<u8>,
    primary_volt_rail: Option<u8>,
    out: &mut HwmonSample,
) -> bool {
    match cmd {
        CMD_THERMAL_CHANNEL_GET_STATUS => {
            if let Some(ch) = primary_therm_ch {
                if let Some(mc) = decode_thermal_channel_status(params, Some(ch)) {
                    out.temp_mc = mc;
                    out.valid_mask |= VALID_TEMP;
                    return true;
                }
            }
        }
        CMD_PMGR_PWR_MONITOR_GET_STATUS => {
            if let Some(uw) = decode_pwr_monitor_status(params) {
                out.power_uw = uw;
                out.valid_mask |= VALID_POWER;
                return true;
            }
        }
        CMD_PMGR_PWR_POLICY_LIMIT_GET => {
            if let Some(uw) = decode_pwr_policy_limit(params) {
                out.power_cap_uw = uw;
                out.valid_mask |= VALID_POWER_CAP;
                return true;
            }
        }
        CMD_CLK_GET_INFO_V2 => {
            let (gpc, mem) = decode_clk_get_info_v2(params);
            let mut hit = false;
            if let Some(m) = gpc {
                out.gpc_mhz = m;
                out.valid_mask |= VALID_GPC_CLK;
                hit = true;
            }
            if let Some(m) = mem {
                out.mem_mhz = m;
                out.valid_mask |= VALID_MEM_CLK;
                hit = true;
            }
            return hit;
        }
        CMD_PERF_GET_UTILIZATION_V2 => {
            let (gpu, mem) = decode_perf_util_v2(params);
            let mut hit = false;
            if let Some(p) = gpu {
                out.gpu_util_pct = p;
                out.valid_mask |= VALID_GPU_UTIL;
                hit = true;
            }
            if let Some(p) = mem {
                out.mem_util_pct = p;
                out.valid_mask |= VALID_MEM_UTIL;
                hit = true;
            }
            return hit;
        }
        CMD_PERF_GET_CURRENT_PSTATE => {
            if let Some(ps) = decode_current_pstate(params) {
                out.pstate = ps;
                out.valid_mask |= VALID_PSTATE;
                return true;
            }
        }
        CMD_VOLT_RAILS_GET_STATUS => {
            if let Some(mv) = decode_volt_rails_status_mv(params, primary_volt_rail) {
                out.volt_mv = mv;
                out.valid_mask |= VALID_VOLT;
                return true;
            }
        }
        _ => {}
    }
    false
}

/// Discovery state for one static hwmon sensor metadata query (all-zero = `PROBE_PENDING`).
pub const PROBE_PENDING: u8 = 0;
pub const PROBE_READY: u8 = 1;
pub const PROBE_UNSUPPORTED: u8 = 2;

const MAX_PROBE_BACKOFF: u8 = 32;

/// Returns `true` for RM status codes indicating a control command or sub-object is permanently
/// unsupported on this GPU/VBIOS (as opposed to a transient RPC/transport/OOM/busy failure).
/// Values verified against NVIDIA 580.178.04 `common/inc/nvstatuscodes.h`.
pub const fn is_permanent_unsupported_rm_status(status: u32) -> bool {
    matches!(
        status,
        0x24 // NV_ERR_INVALID_COMMAND
        | 0x54 // NV_ERR_NOT_COMPATIBLE
        | 0x56 // NV_ERR_NOT_SUPPORTED
        | 0x57 // NV_ERR_OBJECT_NOT_FOUND
    )
}

/// Per-GPU static hwmon discovery state machine (valid all-zero).
///
/// Tracks each static query (`thermal_ch`, `temp_max`, `temp_crit`, `pwr_mon`, `pwr_policy`)
/// independently so a transient failure on one RPC never discards already-discovered sensors
/// or permanently disables discovery. Permanent unsupported responses are cached separately
/// and never retried; remaining transient failures retry with exponential backoff (1, 2, 4,
/// 8, 16, 32 polls).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct HwmonDiscovery {
    pub therm_ch_state: u8,
    pub temp_max_state: u8,
    pub temp_crit_state: u8,
    /// `0x2080_852a`/`0x2080_852c` fallback for chips whose `0x2080_8546` is unsupported.
    pub therm_pol_state: u8,
    pub pwr_mon_state: u8,
    pub pwr_pol_info_state: u8,
    pub pwr_pol_limit_state: u8,
    pub volt_rail_state: u8,
    pub backoff: u8,
    pub skip_remaining: u8,
}

impl HwmonDiscovery {
    pub const fn has_pending(&self) -> bool {
        self.therm_ch_state == PROBE_PENDING
            || self.temp_max_state == PROBE_PENDING
            || self.temp_crit_state == PROBE_PENDING
            || self.therm_pol_state == PROBE_PENDING
            || self.pwr_mon_state == PROBE_PENDING
            || self.pwr_pol_info_state == PROBE_PENDING
            || self.pwr_pol_limit_state == PROBE_PENDING
            || self.volt_rail_state == PROBE_PENDING
    }

    /// Returns `true` if a poll cycle should attempt still-pending static discovery queries now.
    pub fn should_probe(&mut self) -> bool {
        if !self.has_pending() {
            return false;
        }
        if self.skip_remaining > 0 {
            self.skip_remaining -= 1;
            return false;
        }
        true
    }

    /// Updates retry backoff after a discovery pass.
    pub fn finish_probe(&mut self, made_progress: bool) {
        if !self.has_pending() {
            self.backoff = 0;
            self.skip_remaining = 0;
            return;
        }
        if made_progress {
            self.backoff = 1;
            self.skip_remaining = 0;
        } else {
            let next = if self.backoff == 0 {
                1
            } else {
                self.backoff.saturating_mul(2).min(MAX_PROBE_BACKOFF)
            };
            self.backoff = next;
            self.skip_remaining = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec;

    #[test]
    fn thermal_info_status_and_event_limits_roundtrip() {
        let mut info = vec![0u8; LEN_THERMAL_CHANNEL_GET_INFO];
        info[0x24] = 2; // priChIdx[0] = 2
        assert_eq!(parse_thermal_channel_info(&info), Some(2));
        info[0x24] = 0xff;
        info[0x25] = 0xff;
        wr32(&mut info, 0x04, 0x10); // bit 4 fallback
        assert_eq!(parse_thermal_channel_info(&info), Some(4));

        let mut st = vec![0u8; LEN_THERMAL_CHANNEL_GET_STATUS];
        assert!(encode_thermal_channel_status_req(&mut st, 2));
        assert_eq!(rd32(&st, 0x04), Some(1 << 2));
        // 42.5 C = (42 << 8) + 128 = 0x2a80 -> 42500 mC
        wr32(&mut st, 0x28 + 2 * 0x38 + 4, 0x2a80);
        assert_eq!(decode_thermal_channel_status(&st, Some(2)), Some(42_500));
        assert_eq!(decode_thermal_channel_status(&st, None), Some(42_500));

        let mut ev = [0u8; LEN_THERMAL_EVENT_TEMP];
        assert!(encode_thermal_event_temp_req(
            &mut ev,
            THERMAL_EVENT_SLOWDOWN
        ));
        assert_eq!(ev[0], 0x0d);
        wr32(&mut ev, 0x04, 87 << 8);
        assert_eq!(decode_thermal_event_temp(&ev), Some(87_000));
    }

    #[test]
    fn thermal_policy_limits_ad106m() {
        let mut info = vec![0u8; LEN_THERMAL_POLICY_GET_INFO];
        wr32(&mut info, 0x08, 0x3);
        info[0x13] = 1;
        assert_eq!(parse_thermal_policy_info(&info), Some((3, 1)));
        info[0x13] = 5; // not in objMask
        assert_eq!(parse_thermal_policy_info(&info), None);

        let mut req = vec![0u8; LEN_THERMAL_POLICY_GET_CONTROL];
        assert!(encode_thermal_policy_control_req(&mut req, 3));
        assert_eq!(rd32(&req, 8), Some(3));

        // AD106M: max op 87 C, T.Limit offsets -2 (slowdown) and -12 (shutdown).
        let mut rsp = vec![0u8; LEN_THERMAL_POLICY_GET_CONTROL];
        wr32(&mut rsp, 0x24 + 88, 87 << 8);
        wr32(&mut rsp, 0x18, (-12i32 * 256) as u32);
        wr32(&mut rsp, 0x1c, (-2i32 * 256) as u32);
        assert_eq!(
            decode_thermal_policy_limits(&rsp, 1),
            Some((89_000, 99_000))
        );
        wr32(&mut rsp, 0x1c, 0xff00); // unset offset
        assert_eq!(decode_thermal_policy_limits(&rsp, 1), None);
        assert_eq!(decode_thermal_policy_limits(&rsp, 0), None); // max op 0
    }

    /// `power1_cap` stays read-only: hwmon only sees the a61f arbitrated output,
    /// so the decoder's plausibility window is the whole contract for the value.
    #[test]
    fn pwr_policy_limit_decode_bounds() {
        let mut cap = [0u8; LEN_PMGR_PWR_POLICY_LIMIT_GET];
        assert!(!encode_pwr_policy_limit_req(&mut cap, 32));
        assert!(!encode_pwr_policy_limit_req(&mut cap[..7], 1));
        for (mw, uw) in [
            (999, None),
            (1_000, Some(1_000_000)),
            (60_000, Some(60_000_000)),
            (2_000_000, Some(2_000_000_000)),
            (2_000_001, None),
        ] {
            wr32(&mut cap, 0x04, mw);
            assert_eq!(decode_pwr_policy_limit(&cap), uw, "{mw} mW");
        }
        assert_eq!(decode_pwr_policy_limit(&cap[..7]), None);
    }

    #[test]
    fn power_clocks_util_pstate_and_mirror_reply() {
        let mut mon_info = vec![0u8; 0x20];
        wr32(&mut mon_info, 0x08, 0x83);
        assert_eq!(parse_pwr_monitor_info(&mon_info), Some(0x83));

        let mut pol_info = vec![0xffu8; 0x58];
        assert_eq!(parse_pwr_policy_info(&pol_info), None);
        pol_info[0x47] = 2; // policyIdxMap[3] present -> semantic fallback 3
        assert_eq!(parse_pwr_policy_info(&pol_info), Some(3));
        pol_info[0x2a] = 4; // policyIdxs[2] present -> stock sends literal 8
        assert_eq!(parse_pwr_policy_info(&pol_info), Some(8));
        pol_info[0x28] = 7; // policyIdxs[0] present -> stock sends literal 1
        assert_eq!(parse_pwr_policy_info(&pol_info), Some(1));

        let mut pwr = vec![0u8; LEN_PMGR_PWR_MONITOR_GET_STATUS];
        assert!(encode_pwr_monitor_status_req(&mut pwr, 0x83));
        wr32(&mut pwr, 0x08, 45_250); // 45.25 W
        let mut sample = HwmonSample::default();
        assert!(mirror_control_reply(
            CMD_PMGR_PWR_MONITOR_GET_STATUS,
            &pwr,
            Some(2),
            &mut sample
        ));
        assert_eq!(sample.valid_mask & VALID_POWER, VALID_POWER);
        assert_eq!(sample.power_uw, 45_250_000);

        // Thermal channel mirroring must accept only the discovered primary GPU channel (2)
        // and ignore other channels such as memory channel 28 or an undiscovered channel.
        let mut mem_th = vec![0u8; LEN_THERMAL_CHANNEL_GET_STATUS];
        assert!(encode_thermal_channel_status_req(&mut mem_th, 28));
        wr32(&mut mem_th, 0x28 + 28 * 0x38 + 4, 88 << 8); // 88 C memory temp
        assert!(!mirror_control_reply(
            CMD_THERMAL_CHANNEL_GET_STATUS,
            &mem_th,
            Some(2),
            &mut sample
        ));
        assert!(!mirror_control_reply(
            CMD_THERMAL_CHANNEL_GET_STATUS,
            &mem_th,
            None,
            &mut sample
        ));
        assert_eq!(sample.valid_mask & VALID_TEMP, 0);
        let mut gpu_th = vec![0u8; LEN_THERMAL_CHANNEL_GET_STATUS];
        assert!(encode_thermal_channel_status_req(&mut gpu_th, 2));
        wr32(&mut gpu_th, 0x28 + 2 * 0x38 + 4, 54 << 8); // 54 C GPU temp
        assert!(mirror_control_reply(
            CMD_THERMAL_CHANNEL_GET_STATUS,
            &gpu_th,
            Some(2),
            &mut sample
        ));
        assert_eq!(sample.valid_mask & VALID_TEMP, VALID_TEMP);
        assert_eq!(sample.temp_mc, 54_000);

        let mut cap = [0u8; LEN_PMGR_PWR_POLICY_LIMIT_GET];
        assert!(encode_pwr_policy_limit_req(&mut cap, 0x12));
        wr32(&mut cap, 0x04, 60_000); // 60 W laptop TGP
        assert!(mirror_control_reply(
            CMD_PMGR_PWR_POLICY_LIMIT_GET,
            &cap,
            Some(2),
            &mut sample
        ));
        assert_eq!(sample.power_cap_uw, 60_000_000);

        let mut clk = vec![0u8; LEN_CLK_GET_INFO_V2];
        assert!(encode_clk_get_info_v2_req(&mut clk));
        wr32(&mut clk, 8 + 8, 1_500_000); // 1500 MHz GPC
        wr32(&mut clk, 8 + 48 + 8, 6_001_000); // 6001 MHz MCLK
        assert!(mirror_control_reply(
            CMD_CLK_GET_INFO_V2,
            &clk,
            Some(2),
            &mut sample
        ));
        assert_eq!((sample.gpc_mhz, sample.mem_mhz), (1500, 6001));

        let mut util = vec![0u8; LEN_PERF_GET_UTILIZATION_V2];
        assert!(encode_perf_util_v2_req(&mut util));
        wr32(&mut util, 0x48c, 1); // validity word non-zero
        wr32(&mut util, 8, 73);
        wr32(&mut util, 24, 41);
        assert!(mirror_control_reply(
            CMD_PERF_GET_UTILIZATION_V2,
            &util,
            Some(2),
            &mut sample
        ));
        assert_eq!((sample.gpu_util_pct, sample.mem_util_pct), (73, 41));

        // Zero validity word at 0x48c must reject echoed selectors even with 0% values.
        let mut util_invalid = vec![0u8; LEN_PERF_GET_UTILIZATION_V2];
        assert!(encode_perf_util_v2_req(&mut util_invalid));
        assert_eq!(decode_perf_util_v2(&util_invalid), (None, None));
        let mut s_invalid = HwmonSample::default();
        assert!(!mirror_control_reply(
            CMD_PERF_GET_UTILIZATION_V2,
            &util_invalid,
            Some(2),
            &mut s_invalid
        ));
        assert_eq!(s_invalid.valid_mask, 0);

        // Non-zero validity word or samplingPeriodUs with 0% utilization must report Some(0).
        wr32(&mut util_invalid, 0x48c, 1);
        assert_eq!(decode_perf_util_v2(&util_invalid), (Some(0), Some(0)));
        wr32(&mut util_invalid, 0x48c, 0);
        wr32(&mut util_invalid, 0x488, 200_000);
        wr32(&mut util_invalid, 8, 27);
        wr32(&mut util_invalid, 24, 11);
        assert_eq!(decode_perf_util_v2(&util_invalid), (Some(27), Some(11)));

        let mut ps = [0u8; LEN_PERF_GET_CURRENT_PSTATE];
        wr32(&mut ps, 0, 1 << 8); // P8
        assert!(mirror_control_reply(
            CMD_PERF_GET_CURRENT_PSTATE,
            &ps,
            Some(2),
            &mut sample
        ));
        assert_eq!(sample.pstate, 8);
        assert_ne!(sample.valid_mask & VALID_PSTATE, 0);
    }

    #[test]
    fn rejects_invalid_or_out_of_range_payloads() {
        let mut sample = HwmonSample::default();
        assert!(!mirror_control_reply(
            CMD_PMGR_PWR_MONITOR_GET_STATUS,
            &[0u8; 4],
            Some(2),
            &mut sample
        ));
        assert!(!mirror_control_reply(
            CMD_PERF_GET_CURRENT_PSTATE,
            &[0u8; 4],
            Some(2),
            &mut sample
        ));
        assert_eq!(sample.valid_mask, 0);
        let mut pwr = vec![0u8; 16];
        wr32(&mut pwr, 0x08, 0xffff_ffff); // bus-lost sentinel
        assert_eq!(decode_pwr_monitor_status(&pwr), None);

        // Raw S24.8 value that would wrap around i32 into a plausible ~32.7 C reading must be rejected.
        let overflow_raw = 1_099_520_000i32 as u32;
        let mut st = vec![0u8; LEN_THERMAL_CHANNEL_GET_STATUS];
        assert!(encode_thermal_channel_status_req(&mut st, 0));
        wr32(&mut st, 0x28 + 4, overflow_raw);
        assert_eq!(decode_thermal_channel_status(&st, Some(0)), None);
        let mut ev = [0u8; LEN_THERMAL_EVENT_TEMP];
        assert!(encode_thermal_event_temp_req(
            &mut ev,
            THERMAL_EVENT_SLOWDOWN
        ));
        wr32(&mut ev, 0x04, overflow_raw);
        assert_eq!(decode_thermal_event_temp(&ev), None);
    }

    #[test]
    fn clock_decoder_reads_slot_31_when_count_is_32() {
        let mut clk = vec![0u8; LEN_CLK_GET_INFO_V2];
        wr32(&mut clk, 0x04, 32);
        wr32(&mut clk, 8 + 4, CLK_DOMAIN_GPCCLK);
        wr32(&mut clk, 8 + 8, 1_800_000);
        let slot31 = 8 + 31 * 48;
        wr32(&mut clk, slot31 + 4, CLK_DOMAIN_MCLK);
        wr32(&mut clk, slot31 + 8, 7_000_000);
        assert_eq!(decode_clk_get_info_v2(&clk), (Some(1800), Some(7000)));
        // Counts > 32 clamp to 32 without out-of-bounds.
        wr32(&mut clk, 0x04, 99);
        assert_eq!(decode_clk_get_info_v2(&clk), (Some(1800), Some(7000)));
    }

    #[test]
    fn discovery_retries_transient_with_backoff_and_caches_permanent() {
        let mut d = HwmonDiscovery::default();
        assert!(d.has_pending());
        // Poll 1: total transient failure -> backoff becomes 1 (skip next 1 poll).
        assert!(d.should_probe());
        d.finish_probe(false);
        assert_eq!((d.backoff, d.skip_remaining), (1, 1));
        assert!(!d.should_probe()); // skipped
        assert!(d.should_probe()); // retried
                                   // Poll 2: still failing -> backoff doubles to 2.
        d.finish_probe(false);
        assert_eq!((d.backoff, d.skip_remaining), (2, 2));
        assert!(!d.should_probe());
        assert!(!d.should_probe());
        assert!(d.should_probe());
        // Poll 3: partial progress (thermal ready, temp limits unsupported; power still pending).
        d.therm_ch_state = PROBE_READY;
        d.temp_max_state = PROBE_UNSUPPORTED;
        d.temp_crit_state = PROBE_UNSUPPORTED;
        d.therm_pol_state = PROBE_UNSUPPORTED;
        d.finish_probe(true);
        assert_eq!((d.backoff, d.skip_remaining), (1, 0));
        assert!(d.has_pending());
        // Poll 4: remaining power slots resolve -> discovery completes and never runs again.
        assert!(d.should_probe());
        d.pwr_mon_state = PROBE_READY;
        d.pwr_pol_info_state = PROBE_UNSUPPORTED;
        d.pwr_pol_limit_state = PROBE_UNSUPPORTED;
        d.volt_rail_state = PROBE_READY;
        d.finish_probe(true);
        assert!(!d.has_pending());
        assert!(!d.should_probe());
        assert!(is_permanent_unsupported_rm_status(0x24)); // NV_ERR_INVALID_COMMAND
        assert!(is_permanent_unsupported_rm_status(0x54)); // NV_ERR_NOT_COMPATIBLE
        assert!(is_permanent_unsupported_rm_status(0x56)); // NV_ERR_NOT_SUPPORTED
        assert!(is_permanent_unsupported_rm_status(0x57)); // NV_ERR_OBJECT_NOT_FOUND
        assert!(!is_permanent_unsupported_rm_status(0x51)); // NV_ERR_NO_MEMORY (transient)
        assert!(!is_permanent_unsupported_rm_status(0x40)); // NV_ERR_GENERIC (transient)
    }

    #[test]
    fn from_optional_readings_masks_only_available_measurements() {
        // Clock-only poll must never fabricate temp, power, voltage, or utilization.
        let clk_only = HwmonSample::from_optional_readings(
            None,
            None,
            Some(1_800_000),
            Some(7_000_000),
            None,
            None,
        );
        assert_eq!(clk_only.valid_mask, VALID_GPC_CLK | VALID_MEM_CLK);
        assert_eq!(clk_only.gpc_mhz, 1800);
        assert_eq!(clk_only.mem_mhz, 7000);
        assert_eq!(clk_only.temp_mc, 0);
        assert_eq!(clk_only.power_uw, 0);
        assert_eq!(clk_only.volt_mv, 0);
        assert_eq!(
            clk_only.valid_mask & (VALID_TEMP | VALID_POWER | VALID_VOLT),
            0
        );

        // Zero util is valid when present; out-of-range temp/util clamp or reject safely.
        let full = HwmonSample::from_optional_readings(
            Some(62),
            Some(185_000),
            Some(2_100_000),
            None,
            Some(0),
            Some(150),
        );
        assert_eq!(
            full.valid_mask,
            VALID_TEMP | VALID_POWER | VALID_GPC_CLK | VALID_GPU_UTIL | VALID_MEM_UTIL
        );
        assert_eq!(full.temp_mc, 62_000);
        assert_eq!(full.power_uw, 185_000_000);
        assert_eq!(full.gpc_mhz, 2100);
        assert_eq!(full.gpu_util_pct, 0);
        assert_eq!(full.mem_util_pct, 100);
        assert_eq!(full.valid_mask & VALID_VOLT, 0);
    }

    #[test]
    fn volt_rails_info_status_and_mirror_roundtrip() {
        let mut info = vec![0u8; LEN_VOLT_RAILS_GET_INFO];
        wr32(&mut info, 0x00, 0xff);
        wr32(&mut info, 0x04, 0b11);
        info[0x3f + 0x44] = VOLT_RAIL_DOMAIN_LOGIC;
        assert_eq!(parse_volt_rails_info(&info), Some((0b11, 1)));

        let mut st = vec![0u8; LEN_VOLT_RAILS_GET_STATUS];
        assert!(encode_volt_rails_status_req(&mut st, 0b11));
        wr32(&mut st, 0x24 + 0x64, 670_000);
        assert_eq!(decode_volt_rails_status_mv(&st, Some(1)), Some(670));

        let mut sample = HwmonSample::default();
        assert!(mirror_control_reply_with_volt(
            CMD_VOLT_RAILS_GET_STATUS,
            &st,
            Some(0),
            Some(1),
            &mut sample,
        ));
        assert_eq!(sample.volt_mv, 670);
        assert_ne!(sample.valid_mask & VALID_VOLT, 0);

        // Out-of-range / zero voltage is rejected safely.
        wr32(&mut st, 0x24 + 0x64, 0);
        assert_eq!(decode_volt_rails_status_mv(&st, Some(1)), None);
        wr32(&mut st, 0x24 + 0x64, 5_000_000);
        assert_eq!(decode_volt_rails_status_mv(&st, Some(1)), None);
    }

    #[test]
    fn with_volt_uv_and_with_pstate_validate_and_mask_channels() {
        let base = HwmonSample::from_optional_readings(
            Some(54),
            Some(120_000),
            Some(1_835_000),
            Some(4_104_000),
            Some(42),
            Some(17),
        );
        // Sub-millivolt readings and out-of-range pstate indices stay masked out.
        let rejected = base.with_volt_uv(999).with_pstate(16);
        assert_eq!(rejected.valid_mask & (VALID_VOLT | VALID_PSTATE), 0);
        assert_eq!(rejected.volt_mv, 0);
        assert_eq!(rejected.pstate, 0);

        // Valid microvolts and P0/P8/P15 set their masks and converted values.
        let p0 = base.with_volt_uv(1_050_000).with_pstate(0);
        assert_eq!(
            p0.valid_mask,
            VALID_TEMP
                | VALID_POWER
                | VALID_VOLT
                | VALID_GPC_CLK
                | VALID_MEM_CLK
                | VALID_GPU_UTIL
                | VALID_MEM_UTIL
                | VALID_PSTATE
        );
        assert_eq!(p0.volt_mv, 1050);
        assert_eq!(p0.pstate, 0);

        let p8 = HwmonSample::default().with_volt_uv(u32::MAX).with_pstate(8);
        assert_eq!(p8.valid_mask, VALID_VOLT | VALID_PSTATE);
        assert_eq!(p8.volt_mv, u32::MAX / 1000);
        assert_eq!(p8.pstate, 8);

        let p15 = HwmonSample::default().with_pstate(15);
        assert_eq!(p15.valid_mask, VALID_PSTATE);
        assert_eq!(p15.pstate, 15);
    }
}
