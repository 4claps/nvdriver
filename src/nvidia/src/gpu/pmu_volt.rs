//! GV100 PMU `RM_PMU_UNIT_VOLT` (`0x0e`) Level-3 HS dynamic voltage scaling.
//!
//! All unit IDs, RPC function IDs, super-surface offsets, and packed BOARDOBJGRP layouts
//! are recovered verbatim from proprietary 580.178.04 `nv-kernel.o_binary`:
//! - `RM_PMU_UNIT_VOLT = 0x0e`:
//!   - `BOARDOBJ_GRP_CMD` (`func = 0`, `_nv012207rm` `0x6ab1490`)
//!   - `VOLT_SET_VOLTAGE` (`func = 2`, `_nv060974rm` `0x6b35730`, `rpc_size = 0xd8`)
//!   - `VOLT_LOAD` (`func = 3`, `_nv060702rm` `0x6b46a30`, `rpc_size = 0x10`)
//!   - `VOLT_RAIL_GET_VOLTAGE` (`func = 4`, `_nv060955rm` `0x6b3b340`, `rpc_size = 0x18`)
//!   - `VOLT_SANITY_CHECK` (`func = 5`, `_nv060973rm` `0x6b35870`, `rpc_size = 0xd8`)
//! - Super-surface `CMD_SET` regions (GV100 `0x20_7a00`):
//!   - `VOLT_DEVICE` (`classId = 0x13`, `_nv060941rm` `0x6b3fb50`): `off=0x1e4b50, hdr=0x10, entry=0x40, fb=0x810`
//!   - `VOLT_RAIL` (`classId = 0x12`, `_nv060968rm` `0x6b3a6b0`): `off=0x1e5770, hdr=0x20, entry=0x50, fb=0xa20`
//!   - `VOLT_POLICY` (`classId = 0x14`, `_nv060945rm` `0x6b43c20`): `off=0x1e5360, hdr=0x10, entry=0x20, fb=0x410`
//! - Upload order (`_nv060700rm` `0x6b464a0` -> `_nv060702rm` `0x6b46a30`):
//!   1. `VOLT_DEVICE` (`classId = 0x13`)
//!   2. `VOLT_RAIL` (`classId = 0x12`)
//!   3. `VOLT_POLICY` (`classId = 0x14`)
//!   4. `VOLT_LOAD` (`unit = 0x0e, func = 3`)
use crate::gpu::pmu_pmgr::write_boardobjgrp_e32_header;
use crate::le;

/// `RM_PMU_UNIT_THERM` (`0x14`, `_nv059036rm` `0xa78e18`, `_nv058901rm` `0xa74a3b`),
/// required before `VOLT_LOAD` whenever `PWR_DEVICE_BA14HW` + `PWR_EQUATION_LEAKAGE`
/// are loaded (PMU `0x196de` -> `0x258bf` -> `0x19b72` reads `Therm.thermChannels`).
pub const UNIT_THERM: u8 = 0x14;
pub const CLASS_THERM_DEVICE: u8 = 0x22;
pub const CLASS_THERM_CHANNEL: u8 = 0x23;

/// GV100 super-surface offsets & layouts for `THERM_DEVICE` / `THERM_CHANNEL` `CMD_SET`
/// (`_nv059036rm` `0xa78e0d`, `_nv058901rm` `0xa74a30`, PMU `0x08d80` / `0x08e5a`).
pub const SS_OFF_THERM_DEVICE_SET: u32 = 0x0003_c4b0;
pub const SS_SIZE_THERM_DEVICE_SET: u32 = 0x0410;
pub const THERM_DEVICE_HDR_BYTES: usize = 0x10;
pub const THERM_DEVICE_ENTRY_BYTES: usize = 0x20;

pub const SS_OFF_THERM_CHANNEL_SET: u32 = 0x0003_94b0;
pub const SS_SIZE_THERM_CHANNEL_SET: u32 = 0x3000;
pub const THERM_CHANNEL_HDR_BYTES: usize = 0x30;
pub const THERM_CHANNEL_ENTRY_BYTES: usize = 0x30;
/// Number of `THERM_CHANNEL` slots (`0..16`) populated with internal GPU TSENSE
/// (`THERM_DEVICE[0]`) so any VBIOS `PWR_EQUATION_LEAKAGE` `thermChannelIdx` resolves.
pub const THERM_CHANNEL_SLOTS: usize = 16;

/// `RM_PMU_UNIT_VOLT` (`0x0e`).
pub const UNIT_VOLT: u8 = 0x0e;
pub const FUNC_BOARDOBJ_GRP_CMD: u8 = 0x00;
pub const FUNC_VOLT_SET_VOLTAGE: u8 = 0x02;
pub const FUNC_VOLT_LOAD: u8 = 0x03;
pub const FUNC_VOLT_RAIL_GET_VOLTAGE: u8 = 0x04;
pub const FUNC_VOLT_SANITY_CHECK: u8 = 0x05;

/// BOARDOBJGRP class IDs for `RM_PMU_UNIT_VOLT`.
pub const CLASS_VOLT_RAIL: u8 = 0x12;
pub const CLASS_VOLT_DEVICE: u8 = 0x13;
pub const CLASS_VOLT_POLICY: u8 = 0x14;

/// GV100 super-surface offsets & sizes (`CMD_SET`).
pub const SS_OFF_VOLT_DEVICE_SET: u32 = 0x001e_4b50;
pub const SS_SIZE_VOLT_DEVICE_SET: u32 = 0x0810;
pub const VOLT_DEVICE_HDR_BYTES: usize = 0x10;
pub const VOLT_DEVICE_ENTRY_BYTES: usize = 0x40;

pub const SS_OFF_VOLT_POLICY_SET: u32 = 0x001e_5360;
pub const SS_SIZE_VOLT_POLICY_SET: u32 = 0x0410;
pub const VOLT_POLICY_HDR_BYTES: usize = 0x10;
pub const VOLT_POLICY_ENTRY_BYTES: usize = 0x20;

pub const SS_OFF_VOLT_RAIL_SET: u32 = 0x001e_5770;
pub const SS_SIZE_VOLT_RAIL_SET: u32 = 0x0a20;
pub const VOLT_RAIL_HDR_BYTES: usize = 0x20;
pub const VOLT_RAIL_ENTRY_BYTES: usize = 0x50;

/// GV100 super-surface offset & layout for `VOLT_RAIL` `CMD_GET_STATUS` (`bCopyOut = 1`,
/// `_nv060968rm` `0x9cafa3` and PMU ucode `0x24d8c` -> `0x2499a`).
pub const SS_OFF_VOLT_RAIL_GET_STATUS: u32 = 0x001e_6da0;
pub const SS_SIZE_VOLT_RAIL_GET_STATUS: u32 = 0x0c10;
pub const VOLT_RAIL_STATUS_HDR_BYTES: usize = 0x10;
pub const VOLT_RAIL_STATUS_ENTRY_BYTES: usize = 0x60;

/// Exact RPC buffer sizes from 580.178.04.
pub const RPC_SIZE_BOARDOBJGRP_CMD: usize = 0x14;
pub const RPC_SIZE_VOLT_LOAD: usize = 0x10;
pub const RPC_SIZE_VOLT_RAIL_GET_VOLTAGE: usize = 0x18;
pub const RPC_SIZE_VOLT_SET_VOLTAGE: usize = 0xd8;

/// Exact GV100 `VOLT_DEVICE_PWM` (`0x2080b205`) single-PWM-count voltage quantum
/// (`1_000_000 uV / 160 = 6_250 uV`, verified live on stock 580.196.07 `0000:08:00.0`).
pub const VOLT_STEP_UV: u32 = 6_250;

/// Strict silicon voltage safety limits (microvolts) for Tesla V100 (GV100).
/// `MIN_SAFE_VOLT_UV` covers all GV100 silicon boot bins (`0x3b..0x43` = `668.75..718.75 mV`)
/// so live `VOLT_RAIL_GET_VOLTAGE` reads and teardown rollbacks accept the hardware boot rail.
pub const MIN_SAFE_VOLT_UV: u32 = 650_000; // 0.65 V
/// Safe low-power P8 idle LOGIC rail target (`0.650 V`, right beside stock V100 idle `643.75 mV`).
pub const IDLE_VOLT_UV: u32 = MIN_SAFE_VOLT_UV;
pub const BOOT_VOLT_UV: u32 = 750_000; // 0.75 V (1290 MHz reference ceiling, +31.25 mV over 0x43 boot rail)
pub const MAX_SAFE_VOLT_UV: u32 = 1_050_000; // 1.05 V hard compile-time ceiling
pub const MAX_VOLT_STEP_UV: u32 = 25_000; // 25 mV max step per RPC

/// `NV2080_CTRL_VOLT_VOLT_POLICY_CLIENT_PERF_CORE_VF_SEQ` (`0x01`).
pub const VOLT_CLIENT_PERF_CORE_VF_SEQ: u8 = 0x01;

/// Hard-clamps any requested microvolt target to `[MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV]`.
#[inline]
pub const fn clamp_safe_volt_uv(uv: u32) -> u32 {
    if uv < MIN_SAFE_VOLT_UV {
        MIN_SAFE_VOLT_UV
    } else if uv > MAX_SAFE_VOLT_UV {
        MAX_SAFE_VOLT_UV
    } else {
        uv
    }
}

/// Calibrated GV100 (Tesla V100-SXM2) target LOGIC rail voltage (uV) for a given GPC NDIV
/// under rigid open-loop `SW_OVERRIDE_NDIV` (no hardware NAFLL ADC/LUT `di/dt` droop
/// scaling), anchored to live stock `580.196.07` (`0x2080b202`) V/F telemetry and validated
/// across all 4 V100-SXM2 silicon bins under dense SM70 Tensor Core GEMMs (`ninfer-serve` /
/// `llama.cpp`), rounded to exact `VOLT_STEP_UV` (`6_250 uV`) PWM quanta:
///
/// - `NDIV <= 172 (1290.0 MHz)` -> `750_000 uV` (0.7500 V, `duty = 0x48`)
/// - `NDIV  = 190 (1425.0 MHz)` -> `837_500 uV` (0.8375 V, `duty = 0x56`, +43.75 mV droop margin)
/// - `NDIV  = 204 (1530.0 MHz)` -> `900_000 uV` (0.9000 V, `duty = 0x60`)
#[inline]
pub const fn target_volt_uv_for_ndiv(ndiv: u16) -> u32 {
    if ndiv <= 172 {
        return BOOT_VOLT_UV;
    }
    if ndiv >= 204 {
        return 900_000;
    }
    // Linear ramp from (172 -> 750.0 mV) to (190 -> 837.5 mV) to (204 -> 900.0 mV).
    let uv = if ndiv <= 190 {
        let d = (ndiv - 172) as u32;
        BOOT_VOLT_UV + (d * 87_500) / 18
    } else {
        let d = (ndiv - 190) as u32;
        837_500 + (d * 62_500) / 14
    };
    // Round to exact 6,250 uV (`VOLT_STEP_UV`) PWM step resolution matching stock 0x2080b205.
    let rounded = ((uv + VOLT_STEP_UV / 2) / VOLT_STEP_UV) * VOLT_STEP_UV;
    clamp_safe_volt_uv(rounded)
}

/// Computes the target LOGIC rail voltage (uV) for `ndiv` bounded by the card's own VBIOS
/// `[vbios_min_uv, vbios_max_uv]` envelope (itself clamped inside `[MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV]`).
#[inline]
pub const fn target_volt_uv_for_ndiv_bounded(
    ndiv: u16,
    vbios_min_uv: u32,
    vbios_max_uv: u32,
) -> u32 {
    let lo = clamp_safe_volt_uv(vbios_min_uv);
    let hi = clamp_safe_volt_uv(vbios_max_uv);
    let eff_hi = if hi < lo { MAX_SAFE_VOLT_UV } else { hi };
    let v = target_volt_uv_for_ndiv(ndiv);
    if v < lo {
        lo
    } else if v > eff_hi {
        eff_hi
    } else {
        v
    }
}

/// Returns the highest safe GPC NDIV `<= requested_ndiv` (at or above `74` / 555 MHz)
/// whose calibrated V/F voltage requirement fits within `vbios_max_uv`, or `None` if even
/// the minimum P0 floor (`74`) exceeds `vbios_max_uv`. Preserves explicit `requested_ndiv == 0`
/// (leave boot clocks untouched).
#[inline]
pub const fn max_ndiv_for_volt_ceiling(requested_ndiv: u16, vbios_max_uv: u32) -> Option<u16> {
    if requested_ndiv == 0 {
        return Some(0);
    }
    let ceiling = clamp_safe_volt_uv(vbios_max_uv);
    let floor = crate::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV;
    let max_safe = crate::gpu::gv100_p0_boost::MAX_SAFE_GPC_NDIV;
    if requested_ndiv < floor || requested_ndiv > max_safe {
        return None;
    }
    let mut ndiv = requested_ndiv;
    while ndiv > floor && target_volt_uv_for_ndiv(ndiv) > ceiling {
        ndiv -= 1;
    }
    if target_volt_uv_for_ndiv(ndiv) > ceiling {
        None
    } else {
        Some(ndiv)
    }
}

/// Returns the required LOGIC rail voltage (uV) to safely authorize `ndiv` within the
/// `[vbios_min_uv, vbios_max_uv]` envelope, or `None` if the envelope is inverted (`max < min`)
/// or `vbios_max_uv` is below `ndiv`'s calibrated voltage requirement.
#[inline]
pub const fn required_volt_uv_for_ndiv(
    ndiv: u16,
    vbios_min_uv: u32,
    vbios_max_uv: u32,
) -> Option<u32> {
    let lo = clamp_safe_volt_uv(vbios_min_uv);
    let hi = clamp_safe_volt_uv(vbios_max_uv);
    if hi < lo {
        return None;
    }
    let v = target_volt_uv_for_ndiv(ndiv);
    if v > hi {
        None
    } else if v < lo {
        Some(lo)
    } else {
        Some(v)
    }
}

/// Computes the next safe voltage step from `current_uv` toward `target_uv` in EITHER direction
/// (downward from P0 boost or upward from P8 idle) while enforcing
/// `0 < |current_uv - encoded_uv| <= MAX_VOLT_STEP_UV`.
#[inline]
pub const fn next_safe_restore_step_uv(current_uv: u32, target_uv: u32) -> Option<u32> {
    let clamped_target = clamp_safe_volt_uv(target_uv);
    if current_uv == clamped_target {
        return None;
    }
    let encoded_uv = clamp_safe_volt_uv(next_volt_step_uv(current_uv, clamped_target));
    if encoded_uv == current_uv {
        return None;
    }
    let delta = current_uv.abs_diff(encoded_uv);
    if delta == 0 || delta > MAX_VOLT_STEP_UV {
        None
    } else {
        Some(encoded_uv)
    }
}

/// Computes the next safe voltage step from `current_uv` toward `target_uv` (`<= 25 mV` delta).
#[inline]
pub const fn next_volt_step_uv(current_uv: u32, target_uv: u32) -> u32 {
    let clamped_target = clamp_safe_volt_uv(target_uv);
    if current_uv < clamped_target {
        let next = current_uv.saturating_add(MAX_VOLT_STEP_UV);
        if next > clamped_target {
            clamped_target
        } else {
            next
        }
    } else if current_uv > clamped_target {
        let next = current_uv.saturating_sub(MAX_VOLT_STEP_UV);
        if next < clamped_target {
            clamped_target
        } else {
            next
        }
    } else {
        clamped_target
    }
}

/// Computes the next downward rollback voltage actually encodable by
/// `init_volt_set_voltage_rpc` (after `clamp_safe_volt_uv`) while enforcing
/// `0 < current_uv - encoded_uv <= MAX_VOLT_STEP_UV`.
///
/// Returns `None` if `current_uv <= clamp_safe_volt_uv(target_uv)` or if clamping
/// to `[MIN_SAFE_VOLT_UV, MAX_SAFE_VOLT_UV]` would cause a downward jump larger
/// than `MAX_VOLT_STEP_UV` (e.g. `current_uv > MAX_SAFE_VOLT_UV + MAX_VOLT_STEP_UV`).
#[inline]
pub const fn next_safe_rollback_step_uv(current_uv: u32, target_uv: u32) -> Option<u32> {
    let clamped_target = clamp_safe_volt_uv(target_uv);
    if current_uv <= clamped_target {
        return None;
    }
    let encoded_uv = clamp_safe_volt_uv(next_volt_step_uv(current_uv, clamped_target));
    if encoded_uv >= current_uv || current_uv - encoded_uv > MAX_VOLT_STEP_UV {
        None
    } else {
        Some(encoded_uv)
    }
}

/// Outcome of GV100 PMU `RM_PMU_UNIT_VOLT` startup initialization and upward voltage
/// stepping, keeping the upper-bound rollback estimate distinct from the last verified
/// live voltage reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PmuVoltInitResult {
    pub raised: bool,
    pub volt_ambig_or_changed: bool,
    /// Last voltage confirmed by the PMU (`measured_boot_uv`, updated only after a
    /// `VOLT_SET_VOLTAGE` RPC returns `NvStatus::OK`), or `None` if no live PMU
    /// reading was obtained. Safe to publish to live hwmon telemetry.
    pub verified_uv: Option<u32>,
    /// Upper-bound rail voltage estimate for rollback/recovery (`cur_uv.max(last_submitted_uv)`
    /// when any `VOLT_SET_VOLTAGE` RPC was published to the FBQ, else `boot_uv`).
    /// Never published to hwmon when a SET outcome is unknown.
    pub rollback_uv: u32,
    /// Baseline voltage (`boot_uv`) used as the rollback target if no prior pending
    /// target was inherited.
    pub orig_uv: u32,
    /// Whether `VOLT_LOAD` succeeded during this startup pass.
    pub loaded: bool,
}

/// Builds a [`PmuVoltInitResult`] separating the last verified rail voltage (`verified_uv`)
/// from the conservative upper-bound rollback estimate (`rollback_uv`).
#[inline]
pub const fn build_pmu_volt_init_result(
    volt_loaded: bool,
    measured_boot_uv: Option<u32>,
    cur_uv: u32,
    last_submitted_uv: u32,
    set_submitted: bool,
    set_st: u32,
    pwm_increased: bool,
) -> PmuVoltInitResult {
    let (has_boot, boot_uv) = match measured_boot_uv {
        Some(uv) => (true, uv),
        None => (false, BOOT_VOLT_UV),
    };
    let raised = volt_loaded && has_boot && set_st == 0 && pwm_increased;
    let volt_ambig_or_changed =
        volt_loaded && has_boot && (set_submitted || cur_uv > boot_uv || pwm_increased);
    let verified_uv = if volt_loaded && has_boot {
        Some(cur_uv)
    } else {
        None
    };
    let rollback_uv = if volt_loaded && has_boot && set_submitted {
        if cur_uv > last_submitted_uv {
            cur_uv
        } else {
            last_submitted_uv
        }
    } else {
        boot_uv
    };
    PmuVoltInitResult {
        raised,
        volt_ambig_or_changed,
        verified_uv,
        rollback_uv,
        orig_uv: boot_uv,
        loaded: volt_loaded,
    }
}

/// Chooses the voltage (in µV) safe to publish to live hwmon telemetry at startup:
/// always prefer a live PMU-verified reading; otherwise publish nominal `BOOT_VOLT_UV`
/// only when no pending rollback estimate is active (leaving hwmon untouched if a
/// pending recovery record exists so an unverified rollback estimate is never reported).
#[inline]
pub const fn startup_hwmon_volt_uv(
    verified_uv: Option<u32>,
    has_pending_volt: bool,
) -> Option<u32> {
    match verified_uv {
        Some(uv) => Some(uv),
        None if has_pending_volt => None,
        None => Some(BOOT_VOLT_UV),
    }
}

/// Parsed VBIOS `BIT 'P'` `P[20]` `VOLT_DEVICE` entry (v1.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosVoltDevice {
    pub index: u8,
    pub dev_type: u8,
    pub pwm_period_raw: u32,
    pub volt_step_uv: u32,
    pub min_uv: u32,
    pub max_uv: u32,
}

/// Parses active `VOLT_DEVICE` entries from VBIOS `BIT 'P'` `P[20]` (v1.0, `esz = 28`).
pub fn parse_vbios_volt_devices(table: &[u8], out: &mut [VbiosVoltDevice; 4]) -> usize {
    if table.len() < 4 || (table[0] & 0xf0) != 0x10 {
        return 0;
    }
    let hsz = usize::from(table[1]);
    let esz = usize::from(table[2]);
    let ecnt = usize::from(table[3]);
    if esz < 24 || hsz > table.len() {
        return 0;
    }
    let mut n = 0usize;
    for idx in 0..ecnt.min(32) {
        let Some(off) = idx.checked_mul(esz).and_then(|d| hsz.checked_add(d)) else {
            break;
        };
        let Some(end) = off.checked_add(esz) else {
            break;
        };
        let Some(e) = table.get(off..end) else {
            break;
        };
        let dev_type = e[0];
        if dev_type == 0 || dev_type == 0xff {
            continue;
        }
        if n >= out.len() {
            break;
        }
        // On GV100 P[20] (28-byte entry): step_uv is at +24..+26 (`0x1388` = 5,000 uV).
        let step_uv = if esz >= 26 {
            u32::from(le::u16(e, 24))
        } else {
            5_000
        };
        out[n] = VbiosVoltDevice {
            index: idx as u8,
            dev_type,
            pwm_period_raw: 0x00a0,
            volt_step_uv: if step_uv == 0 { 5_000 } else { step_uv },
            min_uv: MIN_SAFE_VOLT_UV,
            max_uv: MAX_SAFE_VOLT_UV,
        };
        n += 1;
    }
    n
}

fn write_volt_e32_grp_hdr(buf: &mut [u8], class_id: u8, obj_mask: u32) {
    le::idx::zero(buf);
    let slots = (32 - obj_mask.leading_zeros()) as u8;
    write_boardobjgrp_e32_header(buf, class_id, slots, obj_mask);
}

/// Serializes the GV100 `THERM_DEVICE` BOARDOBJGRP header (`0x10` bytes, PMU `0x08d80`).
pub fn write_therm_device_grp_hdr(buf: &mut [u8; THERM_DEVICE_HDR_BYTES], obj_mask: u32) {
    write_volt_e32_grp_hdr(buf, CLASS_THERM_DEVICE, obj_mask);
}

/// Serializes GV100 `RM_PMU_THERM_THERM_DEVICE_GPU_BOARDOBJ_SET` (`0x20` bytes,
/// PMU `0x08cee` -> `0x08dcb` -> `0x08dc5` -> `0x08d7a`: internal GPU TSENSE, type `0x01`).
pub fn write_therm_device_gpu_entry(buf: &mut [u8; THERM_DEVICE_ENTRY_BYTES]) {
    le::idx::zero(buf);
    buf[0x00] = 0x01; // NV2080_CTRL_THERMAL_THERM_DEVICE_CLASS_GPU
}

/// Serializes the GV100 `THERM_CHANNEL` BOARDOBJGRP header (`0x30` bytes, PMU `0x08e5a`).
/// PMU `0x08ea6..0x08eae` requires `hdr[0] == 0x02` (`BOARDOBJGRP_TYPE_E255`) and rewrites
/// it to `0x01` (`E32`) before calling `boardObjGrpHdrSet_E32` (`0x17a0f`).
pub fn write_therm_channel_grp_hdr(buf: &mut [u8; THERM_CHANNEL_HDR_BYTES], obj_mask: u32) {
    write_volt_e32_grp_hdr(buf, CLASS_THERM_CHANNEL, obj_mask);
    buf[0x00] = 0x02; // RM_PMU_BOARDOBJGRP_TYPE_E255 (required by PMU 0x08ea8)
}

/// Serializes GV100 `RM_PMU_THERM_THERM_CHANNEL_DEVICE_BOARDOBJ_SET` (`0x30` bytes,
/// PMU `0x08def` -> `0x08ec2` -> `0x08e0c`), binding the channel to `therm_dev_idx`
/// provider 0 (raw internal GPU TSENSE via `0x02de1`).
pub fn write_therm_channel_device_entry(
    buf: &mut [u8; THERM_CHANNEL_ENTRY_BYTES],
    therm_dev_idx: u8,
) {
    le::idx::zero(buf);
    buf[0x00] = 0x01; // NV2080_CTRL_THERMAL_THERM_CHANNEL_CLASS_DEVICE
    le::set::u32(buf, 0x10, 125 << 8); // maxTemp = 125.0 C (FXPS24.8)
    buf[0x24] = therm_dev_idx; // thermDevIdx (PMU 0x08ed2)
    buf[0x25] = 0x00; // thermDevProvIdx = GPU_PROV_TSENSE (PMU 0x08ef2)
}

/// Serializes the minimal GV100 `VOLT_DEVICE` BOARDOBJGRP header (`0x10` bytes) for PWM VID0.
pub fn write_volt_device_grp_hdr(buf: &mut [u8; VOLT_DEVICE_HDR_BYTES], obj_mask: u32) {
    write_volt_e32_grp_hdr(buf, CLASS_VOLT_DEVICE, obj_mask);
}

/// Serializes GV100 `RM_PMU_VOLT_VOLT_DEVICE_PWM_BOARDOBJ_SET` (`0x40` bytes,
/// `_nv018080rm` + `_nv060674rm` + `_nv016576rm` `pmuDataInit`, cross-checked
/// byte-for-byte against GV100 PMU ucode `0x25d8a` / `0x25e4f`).
///
/// Sets `voltageMinuV = MIN_SAFE_VOLT_UV` (`650 mV`) and `voltageMaxuV = MAX_SAFE_VOLT_UV`
/// (`1050 mV`) while keeping the hardware PWM base/scale (`300 mV` / `1000 mV`), so
/// `voltDevicePwmDutyCycleCalc` (`0x24ff8`) produces exact hardware duty counts while
/// `voltDeviceRoundVoltage` (`0x22783`) physically refuses to drive the core rail outside
/// `[0.65 V, 1.05 V]` even if a rail limit clamp ever underflows.
pub fn write_volt_device_pwm_entry(
    buf: &mut [u8; VOLT_DEVICE_ENTRY_BYTES],
    raw_period: u32,
    volt_base_uv: i32,
    volt_offset_scale_uv: i32,
) {
    le::idx::zero(buf);
    buf[0x00] = 0x03; // super.type = VOLT_DEVICE_TYPE_PWM (_nv018080rm)
                      // VOLT_DEVICE_SUPER (_nv060674rm): +0x08 switchDelayus, +0x0c voltageMinuV,
                      // +0x10 voltageMaxuV, +0x14 voltStepuV, +0x18/+0x1a u16 overrides (0).
    le::set::u32(buf, 0x08, 128);
    le::set::u32(buf, 0x0c, MIN_SAFE_VOLT_UV);
    le::set::u32(buf, 0x10, MAX_SAFE_VOLT_UV);
    le::set::u32(buf, 0x14, VOLT_STEP_UV);
    // VOLT_DEVICE_PWM (_nv016576rm): +0x1c rawPeriod, +0x20 voltageBaseuV,
    // +0x24 voltageOffsetScaleuV, +0x28 source (THERM_VID_PWM_0 = 4), +0x2c gpioPin,
    // +0x30 hiOffset, +0x34 sourceLo, +0x38 bTrigger, +0x3c reserved.
    le::set::u32(buf, 0x1c, raw_period);
    le::set::u32(buf, 0x20, volt_base_uv as u32);
    le::set::u32(buf, 0x24, volt_offset_scale_uv as u32);
    le::set::u32(buf, 0x28, 0x04);
    buf[0x2c] = 0xff; // gpioPin = INVALID
    le::set::u32(buf, 0x30, 0xffff_ffff); // hiOffset = INVALID (non-IPC)
    le::set::u32(buf, 0x34, 0x0000_0000); // sourceLo
    buf[0x38] = 0x00; // bTrigger = false
}

/// Serializes the GV100 `VOLT_RAIL` BOARDOBJGRP header (`0x20` bytes, `_nv060777rm` `0x6b3c750`).
pub fn write_volt_rail_grp_hdr(
    buf: &mut [u8; VOLT_RAIL_HDR_BYTES],
    obj_mask: u32,
    volt_domain_hal: u8,
) {
    write_volt_e32_grp_hdr(buf, CLASS_VOLT_RAIL, obj_mask);
    buf[0x0c] = volt_domain_hal;
    le::set::u32(buf, 0x10, obj_mask);
}

/// Serializes the GV100 `VOLT_RAIL` `CMD_GET_STATUS` BOARDOBJGRP header (`0x10` bytes,
/// `_nv060968rm` `0x9cafa3` and PMU ucode `0x24d8c` -> `0x178b1`).
pub fn write_volt_rail_status_grp_hdr(buf: &mut [u8; VOLT_RAIL_STATUS_HDR_BYTES], obj_mask: u32) {
    write_volt_e32_grp_hdr(buf, CLASS_VOLT_RAIL, obj_mask);
}

/// Serializes GV100 `RM_PMU_VOLT_VOLT_RAIL_BOARDOBJ_SET` (`0x50` bytes,
/// `_nv018080rm` + `_nv060754rm` + `_nv060752rm` `pmuDataInit`, cross-checked
/// byte-for-byte against GV100 PMU ucode `0x25b92`) for rail 0 (`LOGIC`).
pub fn write_volt_rail_logic_entry(buf: &mut [u8; VOLT_RAIL_ENTRY_BYTES], boot_uv: u32) {
    le::idx::zero(buf);
    buf[0x00] = 0x02; // super.type = VOLT_RAIL (0x02 accepted by PMU 0x25c82)
                      // Five u16 VFE equation indices (+0x06..+0x0f): INVALID (0xffff).
                      // PMU ucode 0x25ba0..0x25c16 halts if any of these is > 0xff and != 0xffff.
    le::set::u16(buf, 0x06, 0xffff); // relLimitVfeEquIdx
    le::set::u16(buf, 0x08, 0xffff); // altRelLimitVfeEquIdx
    le::set::u16(buf, 0x0a, 0xffff); // ovLimitVfeEquIdx
    le::set::u16(buf, 0x0c, 0xffff); // vminLimitVfeEquIdx
    le::set::u16(buf, 0x0e, 0xffff); // voltMarginLimitVfeEquIdx
    buf[0x10] = 0x00; // voltDevIdxDefault = 0 ([obj + 0x09])
    buf[0x11] = 0x00; // voltDevIdxBoot = 0 ([obj + 0x0b], looked up by VOLT_LOAD 0x24d34)
    buf[0x12] = 0xff; // voltDevIdxIpcVmin = INVALID ([obj + 0x0c])
    buf[0x13] = 0xff; // leakagePwrEquIdx = INVALID ([obj + 0x0a])
                      // _nv060754rm (`0x9cebf4..0x9cec40`) + PMU `voltRailConstruct_0x25b92` (`0x25c1d`):
                      // +0x14 clkDomainsProgMask = 0, +0x18 voltDevMask = bit 0 (imported into [pRail+0x10]),
                      // +0x1c clkDomainsMask = 0, +0x20..+0x38 voltDeltauV[6] = 0.
    le::set::u32(buf, 0x18, 0x0000_0001); // voltDevMask = bit 0
    le::set::u32(buf, 0x38, boot_uv); // bootVoltageuV
    buf[0x3c] = 0x01; // voltDomain = LOGIC
    buf[0x3d] = 0x00; // voltDevIdx = 0
    buf[0x3e] = 0x00;
    // VOLT_RAIL_3X (_nv060752rm): +0x44/+0x48 masks = 0, +0x4c adcDevIdx = INVALID.
    le::set::u16(buf, 0x4c, 0xffff);
}

/// Serializes the GV100 `VOLT_POLICY` BOARDOBJGRP header (`0x10` bytes, `_nv016606rm`).
pub fn write_volt_policy_grp_hdr(
    buf: &mut [u8; VOLT_POLICY_HDR_BYTES],
    obj_mask: u32,
    perf_core_vf_seq_policy_idx: u8,
) {
    write_volt_e32_grp_hdr(buf, CLASS_VOLT_POLICY, obj_mask);
    buf[0x0c] = perf_core_vf_seq_policy_idx;
}

/// Serializes GV100 `RM_PMU_VOLT_VOLT_POLICY_SINGLE_RAIL_BOARDOBJ_SET` (`0x20` bytes,
/// `_nv018080rm` + `_nv060723rm` + `_nv060721rm` `pmuDataInit`, cross-checked
/// byte-for-byte against GV100 PMU ucode `0x25f37`).
pub fn write_volt_policy_single_rail_entry(buf: &mut [u8; VOLT_POLICY_ENTRY_BYTES], rail_idx: u8) {
    le::idx::zero(buf);
    buf[0x00] = 0x01; // super.type = VOLT_POLICY_TYPE_SINGLE_RAIL (_nv018080rm)
    buf[0x06] = rail_idx; // railIdx (_nv060721rm: 0x6(%r12), PMU 0x25f39: ld.b [r13 + 6])
}

/// Builds a `BOARDOBJ_GRP_CMD` RPC (`_nv012207rm`, `0x14` bytes) for any PMU unit
/// (`UNIT_VOLT = 0x0e`, `UNIT_THERM = 0x14`, etc.).
pub fn build_unit_boardobjgrp_rpc(
    unit_id: u8,
    class_id: u8,
    copy_out: bool,
) -> [u8; RPC_SIZE_BOARDOBJGRP_CMD] {
    let mut rpc = [0u8; RPC_SIZE_BOARDOBJGRP_CMD];
    rpc[0] = 0x00;
    rpc[1] = unit_id;
    rpc[2] = FUNC_BOARDOBJ_GRP_CMD;
    rpc[0x10] = class_id;
    rpc[0x11] = u8::from(copy_out);
    rpc
}

/// Builds a `RM_PMU_UNIT_VOLT` `BOARDOBJ_GRP_CMD` RPC (`_nv012207rm`, `0x14` bytes).
pub fn build_volt_boardobjgrp_rpc(class_id: u8, copy_out: bool) -> [u8; RPC_SIZE_BOARDOBJGRP_CMD] {
    build_unit_boardobjgrp_rpc(UNIT_VOLT, class_id, copy_out)
}

/// Builds a `RM_PMU_UNIT_VOLT` `BOARDOBJ_GRP_CMD` `CMD_SET` RPC (`bCopyOut = false`).
pub fn build_volt_boardobjgrp_set_rpc(class_id: u8) -> [u8; RPC_SIZE_BOARDOBJGRP_CMD] {
    build_volt_boardobjgrp_rpc(class_id, false)
}

/// Builds a `RM_PMU_UNIT_VOLT` `BOARDOBJ_GRP_CMD` `CMD_GET_STATUS` RPC (`bCopyOut = true`).
pub fn build_volt_boardobjgrp_get_status_rpc(class_id: u8) -> [u8; RPC_SIZE_BOARDOBJGRP_CMD] {
    build_volt_boardobjgrp_rpc(class_id, true)
}

/// Parsed `RM_PMU_VOLT_VOLT_RAIL_BOARDOBJ_GET_STATUS` entry (`0x60` bytes, PMU ucode `0x2499a`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoltRailStatus {
    pub cur_uv: u32,
    pub rel_limit_uv: u32,
    pub alt_rel_limit_uv: u32,
    pub ov_limit_uv: u32,
    /// `[pRail + 0x3c]` (`voltMaxLimituV`) — the exact ceiling read by
    /// `voltPolicySetVoltage_SINGLE_RAIL` (`0x254fe` -> `0x24498`).
    pub max_limit_uv: u32,
    pub vmin_limit_uv: u32,
    pub margin_limit_uv: u32,
}

/// Extracts fields from a `VOLT_RAIL` `GET_STATUS` entry (`0x60` bytes at `0x1e6da0 + 0x10`).
pub fn parse_volt_rail_status_entry(entry: &[u8; VOLT_RAIL_STATUS_ENTRY_BYTES]) -> VoltRailStatus {
    VoltRailStatus {
        cur_uv: le::u32(entry, 0x0c),
        rel_limit_uv: le::u32(entry, 0x14),
        alt_rel_limit_uv: le::u32(entry, 0x18),
        ov_limit_uv: le::u32(entry, 0x1c),
        max_limit_uv: le::u32(entry, 0x20),
        vmin_limit_uv: le::u32(entry, 0x24),
        margin_limit_uv: le::u32(entry, 0x28),
    }
}

/// Returns `true` iff the PMU rail's live `maxLimituV` (`[pRail + 0x3c]`) allows
/// `VOLT_SET_VOLTAGE` for `target_uv` without clamping down below the safe target.
#[inline]
pub const fn volt_rail_max_limit_allows(max_limit_uv: u32, target_uv: u32) -> bool {
    let clamped = clamp_safe_volt_uv(target_uv);
    max_limit_uv >= MIN_SAFE_VOLT_UV && max_limit_uv >= clamped
}

/// Builds a `RM_PMU_RPC_ID_VOLT_LOAD` RPC (`_nv060702rm` `0x6b46a30`, `0x10` bytes).
pub fn build_volt_load_rpc() -> [u8; RPC_SIZE_VOLT_LOAD] {
    let mut rpc = [0u8; RPC_SIZE_VOLT_LOAD];
    rpc[0] = 0x00;
    rpc[1] = UNIT_VOLT;
    rpc[2] = FUNC_VOLT_LOAD;
    rpc
}

/// Builds a `RM_PMU_RPC_ID_VOLT_VOLT_RAIL_GET_VOLTAGE` RPC (`_nv060955rm` `0x6b3b340`, `0x18` bytes).
pub fn build_volt_rail_get_voltage_rpc(rail_idx: u8) -> [u8; RPC_SIZE_VOLT_RAIL_GET_VOLTAGE] {
    let mut rpc = [0u8; RPC_SIZE_VOLT_RAIL_GET_VOLTAGE];
    rpc[0] = 0x00;
    rpc[1] = UNIT_VOLT;
    rpc[2] = FUNC_VOLT_RAIL_GET_VOLTAGE;
    rpc[0x14] = rail_idx;
    rpc
}

/// Extracts `voltageuV` from a completed `VOLT_RAIL_GET_VOLTAGE` RPC reply (`+0x10`).
pub fn parse_volt_rail_get_voltage_reply(rpc: &[u8; RPC_SIZE_VOLT_RAIL_GET_VOLTAGE]) -> u32 {
    le::u32(rpc, 0x10)
}

/// Initializes a `RM_PMU_RPC_ID_VOLT_VOLT_SET_VOLTAGE` RPC (`_nv060974rm` `0x6b35730`, `0xd8` bytes)
/// targeting a single rail (`rail_idx = 0` for `LOGIC`) with strict safety clamping.
pub fn init_volt_set_voltage_rpc(
    rpc: &mut [u8; RPC_SIZE_VOLT_SET_VOLTAGE],
    client_id: u8,
    rail_idx: u8,
    target_uv: u32,
) {
    le::idx::zero(rpc);
    let clamped_uv = clamp_safe_volt_uv(target_uv);
    rpc[1] = UNIT_VOLT;
    rpc[2] = FUNC_VOLT_SET_VOLTAGE;
    rpc[0x10] = client_id;
    rpc[0x14] = 1;
    rpc[0x18] = rail_idx;
    le::set::u32(rpc, 0x1c, clamped_uv);
    le::set::u32(rpc, 0x20, clamped_uv);
}

/// VBIOS `BIT 'P'` (`0x50`) Performance Table pointers parsed from a GPU's VBIOS ROM
/// (`_nv060700rm` / `_nv016598rm`, `GPU_PREREQ` 6/7 V/F init).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitPerfTables {
    pub pstate_ptr: u32,
    pub vfe_var_ptr: u32,
    pub vfe_equ_ptr: u32,
    pub volt_rail_ptr: u32,
    pub volt_device_ptr: u32,
    pub volt_policy_ptr: u32,
    pub clk_domain_ptr: u32,
    pub clk_prog_ptr: u32,
    pub clk_vf_point_ptr: u32,
}

impl BitPerfTables {
    /// Parses a VBIOS `BIT 'P'` (`0x50`) token payload (v2, >= 0x64 bytes) to extract
    /// the ROM offsets of the VOLT, VFE, and CLK BOARDOBJGRP tables.
    pub fn parse_bit_p_token(token: &[u8]) -> Option<Self> {
        if token.len() < 0x5c {
            return None;
        }
        let rd32 = |off: usize| -> u32 { le::get::u32(token, off).unwrap_or(0) };
        Some(Self {
            pstate_ptr: rd32(0x00),
            vfe_var_ptr: rd32(0x40),
            vfe_equ_ptr: rd32(0x44),
            volt_rail_ptr: rd32(0x4c),
            volt_device_ptr: rd32(0x50),
            volt_policy_ptr: rd32(0x54),
            clk_domain_ptr: rd32(0x28),
            clk_prog_ptr: rd32(0x2c),
            clk_vf_point_ptr: rd32(0x30),
        })
    }
}

/// Ordered PMU `BOARDOBJGRP` + `LOAD` RPC initialization steps matching 580.178.04
/// `_nv060700rm` & `_nv016598rm` (`GPU_PREREQ` 6/7) for safe all-bin GV100 V/F boost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VfInitStep {
    pub unit_id: u8,
    pub func_id: u8,
    pub class_id: u8,
}

/// Exact 580.178.04 PMU V/F BOARDOBJGRP + LOAD sequence (`VFE -> THERM -> VOLT -> CLK -> PERF`).
pub const GV100_VF_INIT_SEQUENCE: [VfInitStep; 10] = [
    VfInitStep {
        unit_id: 0x0b,
        func_id: 0x00,
        class_id: 0x01,
    }, // PERF VFE_VAR
    VfInitStep {
        unit_id: 0x0b,
        func_id: 0x00,
        class_id: 0x02,
    }, // PERF VFE_EQU
    VfInitStep {
        unit_id: 0x08,
        func_id: 0x00,
        class_id: 0x01,
    }, // THERM_DEVICE
    VfInitStep {
        unit_id: UNIT_VOLT,
        func_id: FUNC_BOARDOBJ_GRP_CMD,
        class_id: CLASS_VOLT_DEVICE,
    },
    VfInitStep {
        unit_id: UNIT_VOLT,
        func_id: FUNC_BOARDOBJ_GRP_CMD,
        class_id: CLASS_VOLT_RAIL,
    },
    VfInitStep {
        unit_id: UNIT_VOLT,
        func_id: FUNC_BOARDOBJ_GRP_CMD,
        class_id: CLASS_VOLT_POLICY,
    },
    VfInitStep {
        unit_id: UNIT_VOLT,
        func_id: FUNC_VOLT_LOAD,
        class_id: 0,
    },
    VfInitStep {
        unit_id: 0x0c,
        func_id: 0x00,
        class_id: 0x01,
    }, // CLK_DOMAIN
    VfInitStep {
        unit_id: 0x0c,
        func_id: 0x00,
        class_id: 0x02,
    }, // CLK_PROG
    VfInitStep {
        unit_id: 0x0c,
        func_id: 0x00,
        class_id: 0x03,
    }, // CLK_VF_POINT
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voltage_clamps_and_vf_curve_are_safe() {
        assert_eq!(clamp_safe_volt_uv(500_000), MIN_SAFE_VOLT_UV);
        assert_eq!(clamp_safe_volt_uv(1_500_000), MAX_SAFE_VOLT_UV);
        assert_eq!(target_volt_uv_for_ndiv(172), 750_000);
        assert_eq!(target_volt_uv_for_ndiv(190), 837_500);
        assert_eq!(target_volt_uv_for_ndiv(204), 900_000);
        for ndiv in 172..=204 {
            assert_eq!(target_volt_uv_for_ndiv(ndiv) % VOLT_STEP_UV, 0);
        }
        assert!(target_volt_uv_for_ndiv(250) <= MAX_SAFE_VOLT_UV);
    }

    #[test]
    fn voltage_stepping_respects_25mv_cap() {
        let mut cur = 830_000;
        let target = 950_000;
        let mut steps = 0;
        while cur != target {
            let next = next_volt_step_uv(cur, target);
            assert!(next - cur <= MAX_VOLT_STEP_UV);
            cur = next;
            steps += 1;
        }
        assert_eq!(steps, 5); // 830 -> 855 -> 880 -> 905 -> 930 -> 950
    }

    #[test]
    fn rollback_step_enforces_limit_on_encoded_voltage() {
        // Out-of-range live GET reading whose clamped RPC payload would drop > 25 mV
        // (e.g. 1_125_000 -> clamp(1_100_000) = 1_050_000, a 75 mV drop) must be rejected.
        assert_eq!(next_safe_rollback_step_uv(1_125_000, 950_000), None);
        assert_eq!(
            next_safe_rollback_step_uv(MAX_SAFE_VOLT_UV + MAX_VOLT_STEP_UV + 1, 950_000),
            None
        );
        // Boundary reading exactly MAX_VOLT_STEP_UV above MAX_SAFE_VOLT_UV steps cleanly to 1.05 V.
        assert_eq!(
            next_safe_rollback_step_uv(MAX_SAFE_VOLT_UV + MAX_VOLT_STEP_UV, 950_000),
            Some(MAX_SAFE_VOLT_UV)
        );
        // In-range rollback steps match next_volt_step_uv down to target_uv.
        let mut cur = 950_000;
        let target = 830_000;
        let mut steps = 0;
        while cur > target {
            let next = next_safe_rollback_step_uv(cur, target).expect("in-range step");
            assert!(cur - next <= MAX_VOLT_STEP_UV);
            assert_eq!(next, clamp_safe_volt_uv(next));
            cur = next;
            steps += 1;
        }
        assert_eq!(cur, target);
        assert_eq!(steps, 5);
        assert_eq!(next_safe_rollback_step_uv(830_000, 830_000), None);
        assert_eq!(next_safe_rollback_step_uv(750_000, 830_000), None);
    }

    #[test]
    fn parses_live_v100_sxm2_volt_device_fixture() {
        // Exact header + 2 active entries from 0000:1a:00.0 PROM 0x348a8 (BIT P[20]).
        let mut tbl = [0u8; 10 + 4 * 28];
        tbl[..10].copy_from_slice(&[0x10, 0x0a, 0x1c, 0x04, 0xff, 0xff, 0x01, 0xe0, 0x01, 0x00]);
        let e0 = 10;
        tbl[e0] = 0x01;
        tbl[e0 + 24..e0 + 26].copy_from_slice(&5_000u16.to_le_bytes());
        let e1 = 10 + 28;
        tbl[e1] = 0x01;
        tbl[e1 + 24..e1 + 26].copy_from_slice(&5_000u16.to_le_bytes());

        let mut out = [VbiosVoltDevice {
            index: 0,
            dev_type: 0,
            pwm_period_raw: 0,
            volt_step_uv: 0,
            min_uv: 0,
            max_uv: 0,
        }; 4];
        let n = parse_vbios_volt_devices(&tbl, &mut out);
        assert_eq!(n, 2);
        assert_eq!(out[0].volt_step_uv, 5_000);
        assert_eq!(out[1].index, 1);
    }

    #[test]
    fn parses_active_volt_devices_past_disabled_leading_slots() {
        // 8 slots: slots 0..4 disabled (0x00/0xff), slots 4 and 6 active.
        let mut tbl = [0u8; 10 + 8 * 28];
        tbl[..10].copy_from_slice(&[0x10, 0x0a, 0x1c, 0x08, 0xff, 0xff, 0x01, 0xe0, 0x01, 0x00]);
        for i in 0..4 {
            tbl[10 + i * 28] = if i % 2 == 0 { 0x00 } else { 0xff };
        }
        let e4 = 10 + 4 * 28;
        tbl[e4] = 0x03;
        tbl[e4 + 24..e4 + 26].copy_from_slice(&6_250u16.to_le_bytes());
        let e6 = 10 + 6 * 28;
        tbl[e6] = 0x01;
        tbl[e6 + 24..e6 + 26].copy_from_slice(&5_000u16.to_le_bytes());

        let mut out = [VbiosVoltDevice {
            index: 0,
            dev_type: 0,
            pwm_period_raw: 0,
            volt_step_uv: 0,
            min_uv: 0,
            max_uv: 0,
        }; 4];
        let n = parse_vbios_volt_devices(&tbl, &mut out);
        assert_eq!(n, 2);
        assert_eq!(out[0].index, 4);
        assert_eq!(out[0].dev_type, 0x03);
        assert_eq!(out[0].volt_step_uv, 6_250);
        assert_eq!(out[1].index, 6);
        assert_eq!(out[1].dev_type, 0x01);
    }

    #[test]
    fn volt_boardobjgrp_headers_match_580_e32_magic() {
        let mut dev_hdr = [0u8; VOLT_DEVICE_HDR_BYTES];
        write_volt_device_grp_hdr(&mut dev_hdr, 0x01);
        assert_eq!(&dev_hdr[0..4], &[0x01, 0xff, CLASS_VOLT_DEVICE, 0x00]);
        assert_eq!(u16::from_le_bytes([dev_hdr[4], dev_hdr[5]]), 1);
        assert_eq!(
            u32::from_le_bytes([dev_hdr[8], dev_hdr[9], dev_hdr[10], dev_hdr[11]]),
            1
        );

        let mut rail_hdr = [0u8; VOLT_RAIL_HDR_BYTES];
        write_volt_rail_grp_hdr(&mut rail_hdr, 0x01, 0x01);
        assert_eq!(&rail_hdr[0..4], &[0x01, 0xff, CLASS_VOLT_RAIL, 0x00]);

        let mut pol_hdr = [0u8; VOLT_POLICY_HDR_BYTES];
        write_volt_policy_grp_hdr(&mut pol_hdr, 0x01, 0x00);
        assert_eq!(&pol_hdr[0..4], &[0x01, 0xff, CLASS_VOLT_POLICY, 0x00]);
    }

    #[test]
    fn volt_boardobj_entries_match_580_pmu_data_init() {
        // VOLT_DEVICE_PWM: _nv060674rm + _nv016576rm (PMU 0x25d8a + 0x25e4f).
        let mut dev = [0u8; VOLT_DEVICE_ENTRY_BYTES];
        write_volt_device_pwm_entry(&mut dev, 0x00a0, 300_000, 1_000_000);
        assert_eq!(dev[0x00], 0x03);
        assert_eq!(le::u32(&dev, 0x08), 128);
        assert_eq!(le::u32(&dev, 0x0c), MIN_SAFE_VOLT_UV);
        assert_eq!(le::u32(&dev, 0x10), MAX_SAFE_VOLT_UV);
        assert_eq!(le::u32(&dev, 0x14), VOLT_STEP_UV);
        assert_eq!(le::u32(&dev, 0x1c), 0x00a0);
        assert_eq!(le::u32(&dev, 0x20), 300_000);
        assert_eq!(le::u32(&dev, 0x24), 1_000_000);
        assert_eq!(le::u32(&dev, 0x28), 0x04);
        assert_eq!(dev[0x2c], 0xff);
        assert_eq!(le::u32(&dev, 0x30), 0xffff_ffff);
        assert_eq!(dev[0x38], 0x00);

        // VOLT_RAIL_3X: _nv060754rm + _nv060752rm (PMU 0x25b92 / 0x25c82).
        let mut rail = [0u8; VOLT_RAIL_ENTRY_BYTES];
        write_volt_rail_logic_entry(&mut rail, 718_750);
        assert_eq!(rail[0x00], 0x02);
        for off in [0x06usize, 0x08, 0x0a, 0x0c, 0x0e, 0x4c] {
            assert_eq!(le::u16(&rail, off), 0xffff);
        }
        assert_eq!(rail[0x10], 0x00);
        assert_eq!(rail[0x11], 0x00);
        assert_eq!(rail[0x12], 0xff);
        assert_eq!(rail[0x13], 0xff);
        assert_eq!(le::u32(&rail, 0x14), 0x0000_0000);
        assert_eq!(le::u32(&rail, 0x18), 0x0000_0001);
        assert_eq!(le::u32(&rail, 0x1c), 0x0000_0000);
        assert_eq!(le::u32(&rail, 0x38), 718_750);
        assert_eq!(rail[0x3c], 0x01);
        assert_eq!(rail[0x3d], 0x00);

        // VOLT_POLICY_SINGLE_RAIL: _nv060723rm + _nv060721rm (PMU 0x25f37).
        let mut pol = [0u8; VOLT_POLICY_ENTRY_BYTES];
        write_volt_policy_single_rail_entry(&mut pol, 0x00);
        assert_eq!(pol[0x00], 0x01);
        assert_eq!(pol[0x06], 0x00);
    }

    #[test]
    fn volt_set_voltage_rpc_matches_580_178_04_layout() {
        let mut rpc = [0u8; RPC_SIZE_VOLT_SET_VOLTAGE];
        init_volt_set_voltage_rpc(&mut rpc, VOLT_CLIENT_PERF_CORE_VF_SEQ, 0, 950_000);
        assert_eq!(rpc[1], UNIT_VOLT);
        assert_eq!(rpc[2], FUNC_VOLT_SET_VOLTAGE);
        assert_eq!(rpc[0x10], VOLT_CLIENT_PERF_CORE_VF_SEQ);
        assert_eq!(u32::from_le_bytes(rpc[0x14..0x18].try_into().unwrap()), 1);
        assert_eq!(rpc[0x18], 0);
        assert_eq!(
            u32::from_le_bytes(rpc[0x1c..0x20].try_into().unwrap()),
            950_000
        );
        // Verify overvolt request is hard-clamped to 1.05 V.
        init_volt_set_voltage_rpc(&mut rpc, VOLT_CLIENT_PERF_CORE_VF_SEQ, 0, 1_400_000);
        assert_eq!(
            u32::from_le_bytes(rpc[0x1c..0x20].try_into().unwrap()),
            MAX_SAFE_VOLT_UV
        );
    }

    #[test]
    fn bit_p_perf_table_parser_and_vf_init_sequence_match_580_rea() {
        let mut token = [0u8; 0x64];
        token[0x28..0x2c].copy_from_slice(&0x1000u32.to_le_bytes());
        token[0x40..0x44].copy_from_slice(&0x2000u32.to_le_bytes());
        token[0x4c..0x50].copy_from_slice(&0x3000u32.to_le_bytes());
        token[0x50..0x54].copy_from_slice(&0x3100u32.to_le_bytes());
        token[0x54..0x58].copy_from_slice(&0x3200u32.to_le_bytes());
        let parsed = BitPerfTables::parse_bit_p_token(&token).unwrap();
        assert_eq!(parsed.clk_domain_ptr, 0x1000);
        assert_eq!(parsed.vfe_var_ptr, 0x2000);
        assert_eq!(parsed.volt_rail_ptr, 0x3000);
        assert_eq!(parsed.volt_device_ptr, 0x3100);
        assert_eq!(parsed.volt_policy_ptr, 0x3200);
        assert_eq!(GV100_VF_INIT_SEQUENCE.len(), 10);
        assert_eq!(GV100_VF_INIT_SEQUENCE[6].func_id, FUNC_VOLT_LOAD);
    }

    #[test]
    fn first_set_timeout_keeps_rollback_estimate_out_of_verified_telemetry() {
        // Boot rail verified at 830 mV; first SET requested 855 mV and timed out
        // after FBQ publication, so `cur_uv` stayed at 830 mV while `last_submitted_uv`
        // recorded 855 mV.
        let outcome = build_pmu_volt_init_result(
            true,
            Some(830_000),
            830_000,
            855_000,
            true,
            0x29, // timeout
            false,
        );
        assert!(!outcome.raised);
        assert!(outcome.volt_ambig_or_changed);
        assert_eq!(outcome.verified_uv, Some(830_000));
        assert_eq!(outcome.rollback_uv, 855_000);
        assert_eq!(outcome.orig_uv, 830_000);
        assert!(outcome.loaded);
        assert_eq!(
            startup_hwmon_volt_uv(outcome.verified_uv, outcome.volt_ambig_or_changed),
            Some(830_000)
        );
    }

    #[test]
    fn later_set_timeout_publishes_last_verified_step_and_retains_submitted_for_recovery() {
        // Step 1 (855 mV) returned OK -> `cur_uv = 855_000`; Step 2 (880 mV) timed out
        // after publication -> `last_submitted_uv = 880_000`.
        let outcome =
            build_pmu_volt_init_result(true, Some(830_000), 855_000, 880_000, true, 0x29, true);
        assert!(!outcome.raised);
        assert!(outcome.volt_ambig_or_changed);
        assert_eq!(outcome.verified_uv, Some(855_000));
        assert_eq!(outcome.rollback_uv, 880_000);
        assert_eq!(
            startup_hwmon_volt_uv(outcome.verified_uv, outcome.volt_ambig_or_changed),
            Some(855_000)
        );
    }

    #[test]
    fn verified_ramp_publishes_reached_voltage_and_matches_rollback_estimate() {
        let outcome =
            build_pmu_volt_init_result(true, Some(830_000), 900_000, 900_000, true, 0, true);
        assert!(outcome.raised);
        assert!(outcome.volt_ambig_or_changed);
        assert_eq!(outcome.verified_uv, Some(900_000));
        assert_eq!(outcome.rollback_uv, 900_000);
        assert_eq!(
            startup_hwmon_volt_uv(outcome.verified_uv, outcome.volt_ambig_or_changed),
            Some(900_000)
        );
    }

    #[test]
    fn inherited_pending_rollback_without_live_read_does_not_publish_estimate() {
        // Without a verified PMU read on this startup pass, an inherited pending
        // rollback keeps hwmon untouched (`None`) instead of publishing the
        // retained rollback estimate or clobbering with `BOOT_VOLT_UV`.
        let failed_load = build_pmu_volt_init_result(
            false,
            None,
            BOOT_VOLT_UV,
            BOOT_VOLT_UV,
            false,
            0xffff,
            false,
        );
        assert_eq!(failed_load.verified_uv, None);
        assert_eq!(startup_hwmon_volt_uv(failed_load.verified_uv, true), None);
        assert_eq!(
            startup_hwmon_volt_uv(failed_load.verified_uv, false),
            Some(BOOT_VOLT_UV)
        );
        assert_eq!(startup_hwmon_volt_uv(None, true), None);
        assert_eq!(startup_hwmon_volt_uv(None, false), Some(BOOT_VOLT_UV));
    }

    #[test]
    fn volt_rail_get_status_header_rpc_and_max_limit_gate_match_580_pmu() {
        let mut hdr = [0u8; VOLT_RAIL_STATUS_HDR_BYTES];
        write_volt_rail_status_grp_hdr(&mut hdr, 0x01);
        assert_eq!(&hdr[0..4], &[0x01, 0xff, CLASS_VOLT_RAIL, 0x00]);
        assert_eq!(le::u16(&hdr, 0x04), 1);
        assert_eq!(le::u32(&hdr, 0x08), 1);

        let rpc = build_volt_boardobjgrp_get_status_rpc(CLASS_VOLT_RAIL);
        assert_eq!(rpc[1], UNIT_VOLT);
        assert_eq!(rpc[2], FUNC_BOARDOBJ_GRP_CMD);
        assert_eq!(rpc[0x10], CLASS_VOLT_RAIL);
        assert_eq!(rpc[0x11], 0x01);

        let mut entry = [0u8; VOLT_RAIL_STATUS_ENTRY_BYTES];
        le::set::u32(&mut entry, 0x0c, 718_750);
        le::set::u32(&mut entry, 0x14, 1_068_750);
        le::set::u32(&mut entry, 0x20, 0xffff_ffff);
        le::set::u32(&mut entry, 0x24, 625_000);
        let parsed = parse_volt_rail_status_entry(&entry);
        assert_eq!(parsed.cur_uv, 718_750);
        assert_eq!(parsed.rel_limit_uv, 1_068_750);
        assert_eq!(parsed.max_limit_uv, 0xffff_ffff);
        assert_eq!(parsed.vmin_limit_uv, 625_000);

        // Uninitialized `[pRail + 0x3c] == 0` MUST be rejected before VOLT_SET_VOLTAGE.
        assert!(!volt_rail_max_limit_allows(0, 850_000));
        assert!(!volt_rail_max_limit_allows(800_000, 850_000));
        assert!(volt_rail_max_limit_allows(850_000, 850_000));
        assert!(volt_rail_max_limit_allows(0xffff_ffff, 862_500));

        // THERM_DEVICE[0] (GPU TSENSE) and THERM_CHANNEL[0..16] prerequisite tables.
        let mut td_hdr = [0u8; THERM_DEVICE_HDR_BYTES];
        write_therm_device_grp_hdr(&mut td_hdr, 0x01);
        assert_eq!(&td_hdr[0..4], &[0x01, 0xff, CLASS_THERM_DEVICE, 0x00]);
        let mut td_ent = [0u8; THERM_DEVICE_ENTRY_BYTES];
        write_therm_device_gpu_entry(&mut td_ent);
        assert_eq!(td_ent[0x00], 0x01);

        let mut tc_hdr = [0u8; THERM_CHANNEL_HDR_BYTES];
        write_therm_channel_grp_hdr(&mut tc_hdr, (1u32 << THERM_CHANNEL_SLOTS) - 1);
        assert_eq!(&tc_hdr[0..4], &[0x02, 0xff, CLASS_THERM_CHANNEL, 0x00]);
        assert_eq!(le::u16(&tc_hdr, 0x04), THERM_CHANNEL_SLOTS as u16);
        assert_eq!(le::u32(&tc_hdr, 0x08), 0x0000_ffff);

        let mut tc_ent = [0u8; THERM_CHANNEL_ENTRY_BYTES];
        write_therm_channel_device_entry(&mut tc_ent, 0);
        assert_eq!(tc_ent[0x00], 0x01);
        assert_eq!(le::u32(&tc_ent, 0x10), 125 << 8);
        assert_eq!(tc_ent[0x24], 0x00);
        assert_eq!(tc_ent[0x25], 0x00);

        let tc_rpc = build_unit_boardobjgrp_rpc(UNIT_THERM, CLASS_THERM_CHANNEL, false);
        assert_eq!(tc_rpc[1], UNIT_THERM);
        assert_eq!(tc_rpc[0x10], CLASS_THERM_CHANNEL);
        assert_eq!(tc_rpc[0x11], 0x00);
    }
    #[test]
    fn volt_ceiling_reduces_ndiv_and_rejects_undervolted_request() {
        // Explicit NDIV 0 (boot clocks untouched) bypasses the positive-NDIV search.
        assert_eq!(max_ndiv_for_volt_ceiling(0, 950_000), Some(0));
        assert_eq!(max_ndiv_for_volt_ceiling(0, 650_000), Some(0));
        assert_eq!(max_ndiv_for_volt_ceiling(73, 950_000), None);
        assert_eq!(max_ndiv_for_volt_ceiling(74, 950_000), Some(74));
        // 800 mV ceiling cannot authorize NDIV 190 (837.5 mV required).
        assert_eq!(required_volt_uv_for_ndiv(190, 625_000, 800_000), None);
        let capped = max_ndiv_for_volt_ceiling(190, 800_000).expect("800 mV supports reduced NDIV");
        assert!((172..190).contains(&capped));
        assert!(target_volt_uv_for_ndiv(capped) <= 800_000);
        assert!(required_volt_uv_for_ndiv(capped, 625_000, 800_000).is_some());
        // Ceiling below floor (725 mV < 750 mV required at NDIV 74) returns None.
        assert_eq!(max_ndiv_for_volt_ceiling(190, 725_000), None);
        // Inverted [min, max] envelope is rejected instead of widening to 1.05 V.
        assert_eq!(required_volt_uv_for_ndiv(172, 825_000, 800_000), None);
        // Full ceiling preserves NDIV 190 and authorizes 837.5 mV.
        assert_eq!(max_ndiv_for_volt_ceiling(190, 950_000), Some(190));
        assert_eq!(
            required_volt_uv_for_ndiv(190, 625_000, 950_000),
            Some(837_500)
        );
    }
}
