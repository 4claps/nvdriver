//! GV100 PMU `RM_PMU_UNIT_PMGR` (`0x18`) power monitor & hardware PMU idle-counter telemetry.
//!
//! All unit IDs, RPC function IDs, super-surface offsets, and register offsets are recovered
//! verbatim from proprietary 580.178.04 `nv-kernel.o_binary`:
//! - `RM_PMU_UNIT_PMGR = 0x18`:
//!   - `BOARDOBJ_GRP_CMD` (`func = 0`, `_nv012207rm` `0x6ab1490`)
//!   - `PMGR_LOAD` (`func = 2`, `_nv051627rm` `0x6abe2a0`, `rpc_size = 0x14`)
//!   - `PWR_MONITOR_GET_STATUS` (`func = 8`, `_nv051622rm` `0x6abe7e0`, `rpc_size = 0x294`)
//!   - Super-surface `CMD_SET` regions (GV100 `0x20_7a00`):
//!     - `PWR_DEVICE` (`classId = 0x28`, `_nv051697rm` `0x6ac4a60`): `off=0x0203b0, hdr=0x30, entry=0x150, fb=0x3240`
//!     - `PWR_CHANNEL` (`classId = 0x29`, `_nv053485rm` `0x6acb430`): `off=0x01bcf0, hdr=0xa0, entry=0x1e0, fb=0x46c0`
//!     - `PWR_EQUATION` (`classId = 0x26`, `_nv053467rm` `0x6ac44d0`): `off=0x01b0d0, hdr=0x10, entry=0x30, fb=0x0610`
//!     - `PWR_POLICY` (`classId = 0x27`, `_nv053437rm` `0x6ac3260`): `off=0x0132b0, hdr=0x20, entry=0x3f0, fb=0x7e20`
//! - Hardware GPU & Memory utilization counters (`_nv050960rm` `0x6a5c670`, `_nv050374rm` `0x6a5c190`):
//!   - `NV_PPWR_PMU_IDLE_MASK(i)  = 0x10a504 + i * 0x10`
//!   - `NV_PPWR_PMU_IDLE_COUNT(i) = 0x10a508 + i * 0x10` (read `& 0x7fff_ffff`, write `0x8000_0000` to reset)
//!   - `NV_PPWR_PMU_IDLE_CTRL(i)  = 0x10a50c + i * 0x10` (`1` = busy, `3` = always)
use crate::gpu::registers::RegisterIo;

/// `RM_PMU_UNIT_PMGR` (`0x18`).
pub const UNIT_PMGR: u8 = 0x18;
/// `RM_PMU_RPC_ID_PMGR_BOARD_OBJ_GRP_CMD`.
pub const FUNC_BOARDOBJ_GRP_CMD: u8 = 0x00;
/// `RM_PMU_RPC_ID_PMGR_LOAD` (`_nv051627rm` `0x6abe2a0`).
pub const FUNC_PMGR_LOAD: u8 = 0x02;
/// `RM_PMU_RPC_ID_PMGR_PWR_MONITOR_GET_STATUS` (`_nv051622rm` `0x6abe7e0`).
pub const FUNC_PWR_MONITOR_GET_STATUS: u8 = 0x08;

/// BOARDOBJGRP class IDs for `RM_PMU_UNIT_PMGR`.
pub const CLASS_PWR_EQUATION: u8 = 0x26;
pub const CLASS_PWR_POLICY: u8 = 0x27;
pub const CLASS_PWR_DEVICE: u8 = 0x28;
pub const CLASS_PWR_CHANNEL: u8 = 0x29;

/// GV100 super-surface offsets & sizes for `PMGR` BOARDOBJGRPs (`CMD_SET`).
pub const SS_OFF_PWR_DEVICE_SET: u32 = 0x0002_03b0;
pub const SS_SIZE_PWR_DEVICE_SET: u32 = 0x3240;
pub const PWR_DEVICE_HDR_BYTES: usize = 0x30;
pub const PWR_DEVICE_ENTRY_BYTES: usize = 0x150;

pub const SS_OFF_PWR_CHANNEL_SET: u32 = 0x0001_bcf0;
pub const SS_SIZE_PWR_CHANNEL_SET: u32 = 0x46c0;
pub const PWR_CHANNEL_HDR_BYTES: usize = 0xa0;
pub const PWR_CHANNEL_ENTRY_BYTES: usize = 0x1e0;

/// Exact RPC buffer sizes (`_nv051627rm` = `0x14`, `_nv051622rm` = `0x294`).
pub const RPC_SIZE_BOARDOBJGRP_CMD: usize = 0x14;
pub const RPC_SIZE_PMGR_LOAD: usize = 0x14;
pub const RPC_SIZE_PWR_MONITOR_GET_STATUS: usize = 0x294;
pub const PWR_MONITOR_MAX_CHANNELS: usize = 32;
pub const PWR_CHANNEL_STATUS_BYTES: usize = 20;

/// Hardware PMU idle counter registers (`_nv050960rm` `0x6a5c670`, `_nv050374rm` `0x6a5c190`).
pub const PMU_IDLE_STATUS: u32 = 0x0010_a500;
pub const PMU_IDLE_MASK_BASE: u32 = 0x0010_a504;
pub const PMU_IDLE_COUNT_BASE: u32 = 0x0010_a508;
pub const PMU_IDLE_CTRL_BASE: u32 = 0x0010_a50c;
pub const PMU_IDLE_STRIDE: u32 = 0x10;
pub const PMU_IDLE_COUNT_RESET: u32 = 0x8000_0000;
pub const PMU_IDLE_COUNT_MASK: u32 = 0x7fff_ffff;
pub const PMU_IDLE_CTRL_IDLE: u32 = 0x0000_0001;
pub const PMU_IDLE_CTRL_BUSY: u32 = 0x0000_0002;
pub const PMU_IDLE_CTRL_ALWAYS: u32 = 0x0000_0003;

/// Exact GV100 `IDLE_MASK` bits from `_nv050374rm` (`0x6a5c190`):
/// - bit 0 (`0x0000_0001`): GR / Compute busy
/// - bit 7 (`0x0000_0080`) | bit 29 (`0x2000_0000`): FB / LTC memory busy
pub const IDLE_MASK_GR: u32 = 0x0000_0001;
pub const IDLE_MASK_FB: u32 = 0x2000_0080;

/// Parsed summary of a single VBIOS `BIT 'P'` `P[10]` Power Device entry (v2.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosPwrDevice {
    pub index: u8,
    pub dev_type: u8,
    pub i2c_dev_idx: u8,
    pub param0: u32,
}

/// Parsed summary of a single VBIOS `BIT 'P'` `P[15]` Power Channel entry (v2.0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VbiosPwrChannel {
    pub index: u8,
    pub chan_type: u8,
    pub pwr_rail: u8,
    pub pwr_dev_idx: u8,
}

/// Decoded `PWR_MONITOR_GET_STATUS` channel reading (`20` bytes per channel in `_nv051622rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PwrChannelReading {
    pub pwr_avg_mw: u32,
    pub volt_avg_uv: u32,
    pub curr_avg_ma: u32,
}

/// Parses active `PWR_DEVICE` entries from a VBIOS `BIT 'P'` `P[10]` table (v2.0).
pub fn parse_vbios_pwr_devices(table: &[u8], out: &mut [VbiosPwrDevice; 8]) -> usize {
    if table.len() < 4 || table[0] < 0x20 {
        return 0;
    }
    let hsz = usize::from(table[1]);
    let esz = usize::from(table[2]);
    let ecnt = usize::from(table[3]);
    if esz < 8 || hsz > table.len() {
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
        if n < out.len() {
            let param0 = u32::from_le_bytes([e[2], e[3], e[4], e[5]]);
            out[n] = VbiosPwrDevice {
                index: idx as u8,
                dev_type,
                i2c_dev_idx: e[1],
                param0,
            };
            n += 1;
        }
    }
    n
}

/// Parses active `PWR_CHANNEL` entries from a VBIOS `BIT 'P'` `P[15]` table (v2.0).
pub fn parse_vbios_pwr_channels(table: &[u8], out: &mut [VbiosPwrChannel; 16]) -> usize {
    if table.len() < 4 || table[0] < 0x20 {
        return 0;
    }
    let hsz = usize::from(table[1]);
    let esz = usize::from(table[2]);
    let ecnt = usize::from(table[3]);
    if esz < 16 || hsz > table.len() {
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
        let chan_type = e[0];
        if chan_type == 0 || chan_type == 0xff {
            continue;
        }
        if n < out.len() {
            out[n] = VbiosPwrChannel {
                index: idx as u8,
                chan_type,
                pwr_rail: e[1],
                pwr_dev_idx: e[14],
            };
            n += 1;
        }
    }
    n
}

/// Built-in headless idle P-state governor (`#169`, `nvidia-pstated` in-kernel).
///
/// Tracks consecutive idle 1 Hz ticks (`gpu_util_pct == 0`) and transitions `Active -> LowPower`
/// after `delay_secs`, waking back to `Active` immediately on any activity (`gpu_util_pct > 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdlePstateMode {
    Active,
    LowPower,
}

/// Default GV100 low-power idle GPC NAFLL NDIV (`74 * 7.5 MHz = 555 MHz`, boot clock).
pub const IDLE_PSTATE_DEFAULT_NDIV: u16 = crate::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV;
/// Safe lower/upper bounds for `idle_pstate_gpc_khz` -> GV100 GPC NAFLL NDIV (`555..=1290 MHz`),
/// aligned with `gv100_p0_boost::MIN_SAFE_GPC_NDIV` so every clamped idle NDIV is accepted.
pub const IDLE_PSTATE_MIN_NDIV: u16 = crate::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV;
pub const IDLE_PSTATE_MAX_NDIV: u16 = 172;

/// Converts `idle_pstate_gpc_khz` (`0` = safe architecture default) into a clamped
/// GV100 GPC NAFLL NDIV (`7.5 MHz` per NDIV step).
#[inline]
pub const fn idle_gpc_ndiv_for_khz(khz: u32) -> u16 {
    if khz == 0 {
        return IDLE_PSTATE_DEFAULT_NDIV;
    }
    let ndiv = khz.saturating_add(3_750) / 7_500;
    if ndiv < IDLE_PSTATE_MIN_NDIV as u32 {
        IDLE_PSTATE_MIN_NDIV
    } else if ndiv > IDLE_PSTATE_MAX_NDIV as u32 {
        IDLE_PSTATE_MAX_NDIV
    } else {
        ndiv as u16
    }
}

/// Converts `idle_pstate_gpc_khz` when dynamic PMU V/F is active: defaults to P8 `300 MHz`
/// (`DEFAULT_IDLE_P8_GPC_NDIV = 40`) and allows down to `135 MHz` (`MIN_IDLE_GPC_NDIV = 18`);
/// when V/F is inactive, preserves the boot-rail `555 MHz` (`74`) floor.
#[inline]
pub const fn idle_gpc_ndiv_for_khz_with_vf(khz: u32, vf_active: bool) -> u16 {
    if !vf_active {
        return idle_gpc_ndiv_for_khz(khz);
    }
    if khz == 0 {
        return crate::gpu::gv100_p0_boost::DEFAULT_IDLE_P8_GPC_NDIV;
    }
    let min_ndiv = crate::gpu::gv100_p0_boost::MIN_IDLE_GPC_NDIV;
    let ndiv = khz.saturating_add(3_750) / 7_500;
    if ndiv < min_ndiv as u32 {
        min_ndiv
    } else if ndiv > IDLE_PSTATE_MAX_NDIV as u32 {
        IDLE_PSTATE_MAX_NDIV
    } else {
        ndiv as u16
    }
}

/// Returns the safe LOGIC rail voltage (uV) for an idle target `target_ndiv`:
/// - When `target_ndiv <= MIN_SAFE_GPC_NDIV` (verified P8 low-power idle clocks where
///   `XBAR/NVD/SYS` are also stepped down to `555 MHz` via `set_gv100_idle_clocks`),
///   returns `IDLE_VOLT_UV` (`650 mV`, respecting `vbios_min_uv`).
/// - When an explicit `idle_pstate_gpc_khz` override exceeds `MIN_SAFE_GPC_NDIV`
///   (e.g. `1290 MHz` / NDIV `172` with P0 fabric clocks), returns the calibrated
///   V/F voltage for `target_ndiv` instead of dropping the rail to `650 mV`.
#[inline]
pub const fn idle_target_volt_uv(target_ndiv: u16, vbios_min_uv: u32, vbios_max_uv: u32) -> u32 {
    if target_ndiv <= crate::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV {
        let lo = crate::gpu::pmu_volt::clamp_safe_volt_uv(vbios_min_uv);
        let idle = crate::gpu::pmu_volt::IDLE_VOLT_UV;
        if idle < lo {
            lo
        } else {
            idle
        }
    } else {
        crate::gpu::pmu_volt::target_volt_uv_for_ndiv_bounded(
            target_ndiv,
            vbios_min_uv,
            vbios_max_uv,
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IdlePstateGovernor {
    mode: IdlePstateMode,
    idle_secs: u32,
    transitions: u64,
    total_idle_secs: u64,
    applied_idle_ndiv: Option<u16>,
}

impl IdlePstateGovernor {
    pub const fn new() -> Self {
        Self {
            mode: IdlePstateMode::Active,
            idle_secs: 0,
            transitions: 0,
            total_idle_secs: 0,
            applied_idle_ndiv: None,
        }
    }

    pub const fn mode(&self) -> IdlePstateMode {
        self.mode
    }

    pub const fn transitions(&self) -> u64 {
        self.transitions
    }

    pub const fn total_idle_secs(&self) -> u64 {
        self.total_idle_secs
    }

    pub const fn current_idle_secs(&self) -> u32 {
        self.idle_secs
    }

    pub const fn applied_idle_ndiv(&self) -> Option<u16> {
        self.applied_idle_ndiv
    }

    /// Advances the governor by one 1 Hz tick; returns `Some(new_mode)` on state transitions.
    pub fn tick(
        &mut self,
        enabled: bool,
        delay_secs: u32,
        gpu_util_pct: u32,
    ) -> Option<IdlePstateMode> {
        self.tick_with_activity(enabled, delay_secs, gpu_util_pct, false)
    }

    /// Advances the governor by one 1 Hz tick while also honoring immediate channel/RM
    /// `activity_seen` wake notifications so bursts of work restore P0 without waiting
    /// for a non-zero hardware utilization sample.
    pub fn tick_with_activity(
        &mut self,
        enabled: bool,
        delay_secs: u32,
        gpu_util_pct: u32,
        activity_seen: bool,
    ) -> Option<IdlePstateMode> {
        self.tick_with_clock(
            enabled,
            delay_secs,
            gpu_util_pct,
            activity_seen,
            IDLE_PSTATE_DEFAULT_NDIV,
            IDLE_PSTATE_DEFAULT_NDIV,
            |_, _| true,
        )
    }

    /// Transactional 1 Hz tick: invokes `apply_clock(target_mode, target_ndiv)` before
    /// committing any `Active <-> LowPower` transition, and re-applies `idle_ndiv` live if
    /// `idle_pstate_gpc_khz` changes while already in `LowPower`.
    #[allow(clippy::too_many_arguments)]
    pub fn tick_with_clock<F: FnMut(IdlePstateMode, u16) -> bool>(
        &mut self,
        enabled: bool,
        delay_secs: u32,
        gpu_util_pct: u32,
        activity_seen: bool,
        idle_ndiv: u16,
        active_ndiv: u16,
        apply_clock: F,
    ) -> Option<IdlePstateMode> {
        self.tick_with_clock_paced(
            enabled,
            delay_secs,
            gpu_util_pct,
            activity_seen,
            idle_ndiv,
            active_ndiv,
            true,
            apply_clock,
        )
    }

    /// Variant of [`Self::tick_with_clock`] that separates immediate lock/wake reconciliation
    /// from 1 Hz elapsed-second accounting. When `advance_elapsed_sec` is `false` (e.g. an
    /// out-of-cadence clock-lock update on a 200 ms tick), wakes from `LowPower` and live
    /// `idle_ndiv` updates while already in `LowPower` apply immediately, but `idle_secs`
    /// and `total_idle_secs` do not advance and an `Active` GPU does not enter `LowPower` early.
    #[allow(clippy::too_many_arguments)]
    pub fn tick_with_clock_paced<F: FnMut(IdlePstateMode, u16) -> bool>(
        &mut self,
        enabled: bool,
        delay_secs: u32,
        gpu_util_pct: u32,
        activity_seen: bool,
        idle_ndiv: u16,
        active_ndiv: u16,
        advance_elapsed_sec: bool,
        mut apply_clock: F,
    ) -> Option<IdlePstateMode> {
        if !enabled || gpu_util_pct > 0 || activity_seen {
            self.idle_secs = 0;
            if self.mode != IdlePstateMode::Active {
                if !apply_clock(IdlePstateMode::Active, active_ndiv) {
                    return None;
                }
                self.mode = IdlePstateMode::Active;
                self.applied_idle_ndiv = None;
                self.transitions = self.transitions.saturating_add(1);
                return Some(IdlePstateMode::Active);
            }
            return None;
        }
        if self.mode == IdlePstateMode::LowPower {
            if advance_elapsed_sec {
                self.idle_secs = self.idle_secs.saturating_add(1);
                self.total_idle_secs = self.total_idle_secs.saturating_add(1);
            }
            if self.applied_idle_ndiv != Some(idle_ndiv) {
                if apply_clock(IdlePstateMode::LowPower, idle_ndiv) {
                    self.applied_idle_ndiv = Some(idle_ndiv);
                } else {
                    // A failed live reconfiguration may have partially mutated hardware
                    // (e.g. rail or fabric clocks before GPC readback failed); clear the
                    // cached NDIV so even reverting to the previous target reapplies.
                    self.applied_idle_ndiv = None;
                }
            }
            return None;
        }
        if !advance_elapsed_sec {
            return None;
        }
        let threshold = if delay_secs == 0 { 1 } else { delay_secs };
        self.idle_secs = self.idle_secs.saturating_add(1);
        if self.idle_secs >= threshold {
            if !apply_clock(IdlePstateMode::LowPower, idle_ndiv) {
                return None;
            }
            self.mode = IdlePstateMode::LowPower;
            self.applied_idle_ndiv = Some(idle_ndiv);
            self.transitions = self.transitions.saturating_add(1);
            self.total_idle_secs = self.total_idle_secs.saturating_add(1);
            return Some(IdlePstateMode::LowPower);
        }
        None
    }

    /// [`Self::tick_with_clock`] that also stores every NDIV `apply_clock` wrote
    /// successfully in `live_ndiv` (`SavedP0State::cur_gpc_ndiv`): entering `LowPower`,
    /// re-applying a changed `idle_ndiv` while already in `LowPower`, and waking to
    /// `Active`. A failed write leaves it unchanged. This keeps reports of the clock in
    /// effect, such as the capped-request notice, from naming the active clock while the
    /// GPU idles at the floor (#367). It never touches the GPC retune baseline.
    #[allow(clippy::too_many_arguments)]
    pub fn tick_tracking_live_ndiv<F: FnMut(IdlePstateMode, u16) -> bool>(
        &mut self,
        enabled: bool,
        delay_secs: u32,
        gpu_util_pct: u32,
        activity_seen: bool,
        idle_ndiv: u16,
        active_ndiv: u16,
        live_ndiv: Option<&mut u16>,
        apply_clock: F,
    ) -> Option<IdlePstateMode> {
        self.tick_tracking_live_ndiv_paced(
            enabled,
            delay_secs,
            gpu_util_pct,
            activity_seen,
            idle_ndiv,
            active_ndiv,
            true,
            live_ndiv,
            apply_clock,
        )
    }

    /// [`Self::tick_tracking_live_ndiv`] with explicit 1 Hz elapsed-second pacing
    /// (`advance_elapsed_sec`), delegating to [`Self::tick_with_clock_paced`].
    #[allow(clippy::too_many_arguments)]
    pub fn tick_tracking_live_ndiv_paced<F: FnMut(IdlePstateMode, u16) -> bool>(
        &mut self,
        enabled: bool,
        delay_secs: u32,
        gpu_util_pct: u32,
        activity_seen: bool,
        idle_ndiv: u16,
        active_ndiv: u16,
        advance_elapsed_sec: bool,
        live_ndiv: Option<&mut u16>,
        mut apply_clock: F,
    ) -> Option<IdlePstateMode> {
        let mut written = None;
        let transition = self.tick_with_clock_paced(
            enabled,
            delay_secs,
            gpu_util_pct,
            activity_seen,
            idle_ndiv,
            active_ndiv,
            advance_elapsed_sec,
            |mode, ndiv| {
                let ok = apply_clock(mode, ndiv);
                if ok {
                    written = Some(ndiv);
                }
                ok
            },
        );
        if let (Some(ndiv), Some(live)) = (written, live_ndiv) {
            *live = ndiv;
        }
        transition
    }
}

impl Default for IdlePstateGovernor {
    fn default() -> Self {
        Self::new()
    }
}

/// Writes the 12-byte `RM_PMU_BOARDOBJGRP_E32` super-header (`_nv017941rm` / `_nv017939rm`).
/// Stock 580.178.04 writes `[0x01, 0xff, class_id, 0x00]` at `+0..+4` (verified in
/// `gv100_pmu_tables::e32_header`; writing `32` at `+1` caused PMU `EXCI 0x11` halt `#353`).
pub fn write_boardobjgrp_e32_header(buf: &mut [u8], class_id: u8, obj_slots: u8, obj_mask: u32) {
    if buf.len() < 12 {
        return;
    }
    buf[0] = 0x01; // RM_PMU_BOARDOBJGRP_TYPE_E32
    buf[1] = 0xff; // NV2080_CTRL_BOARDOBJGRP_CLASS_ID_INVALID (stock 580.178.04)
    buf[2] = class_id;
    buf[3] = 0x00;
    let slots16 = u16::from(obj_slots).to_le_bytes();
    buf[4] = slots16[0];
    buf[5] = slots16[1];
    buf[6] = 0x00; // flags (0 = full CMD_SET)
    buf[7] = 0x00;
    let mask = obj_mask.to_le_bytes();
    buf[8] = mask[0];
    buf[9] = mask[1];
    buf[10] = mask[2];
    buf[11] = mask[3];
}

/// Builds a `RM_PMU_UNIT_PMGR` `BOARDOBJ_GRP_CMD` RPC (`_nv012207rm`, `0x14` bytes).
pub fn build_boardobjgrp_set_rpc(class_id: u8) -> [u8; RPC_SIZE_BOARDOBJGRP_CMD] {
    let mut rpc = [0u8; RPC_SIZE_BOARDOBJGRP_CMD];
    rpc[0] = 0x00;
    rpc[1] = UNIT_PMGR;
    rpc[2] = FUNC_BOARDOBJ_GRP_CMD;
    rpc[0x10] = class_id;
    rpc[0x11] = 0x00; // bCopyOut = false (CMD_SET)
    rpc
}

/// Builds a `RM_PMU_RPC_ID_PMGR_LOAD` RPC (`_nv051627rm` `0x6abe2a0`, `0x14` bytes).
pub fn build_pmgr_load_rpc(patch_mask: u32) -> [u8; RPC_SIZE_PMGR_LOAD] {
    let mut rpc = [0u8; RPC_SIZE_PMGR_LOAD];
    rpc[0] = 0x00;
    rpc[1] = UNIT_PMGR;
    rpc[2] = FUNC_PMGR_LOAD;
    let b = patch_mask.to_le_bytes();
    rpc[0x10..0x14].copy_from_slice(&b);
    rpc
}

/// Initializes a `PWR_MONITOR_GET_STATUS` RPC buffer (`_nv051622rm` `0x6abe7e0`, `0x294` bytes).
///
/// Caller supplies a heap/struct-backed buffer to keep kernel stack usage well below 1,024 bytes.
pub fn init_pwr_monitor_status_rpc(
    rpc: &mut [u8; RPC_SIZE_PWR_MONITOR_GET_STATUS],
    chan_mask: u32,
) {
    let zero = core::hint::black_box(0u8);
    for b in rpc.iter_mut() {
        *b = core::hint::black_box(zero);
    }
    rpc[0] = 0x00;
    rpc[1] = UNIT_PMGR;
    rpc[2] = FUNC_PWR_MONITOR_GET_STATUS;
    let m = chan_mask.to_le_bytes();
    for j in 0..4 {
        rpc[0x10 + j] = core::hint::black_box(m[j]);
    }
}

/// Decodes channel `channel_idx` (0..32) from a completed `PWR_MONITOR_GET_STATUS` reply buffer.
pub fn parse_pwr_channel_status(
    rpc: &[u8; RPC_SIZE_PWR_MONITOR_GET_STATUS],
    channel_idx: usize,
) -> Option<PwrChannelReading> {
    if channel_idx >= PWR_MONITOR_MAX_CHANNELS {
        return None;
    }
    let off = 0x14 + channel_idx * PWR_CHANNEL_STATUS_BYTES;
    if off + 12 > rpc.len() {
        return None;
    }
    let pwr_avg_mw = u32::from_le_bytes([rpc[off], rpc[off + 1], rpc[off + 2], rpc[off + 3]]);
    let volt_avg_uv = u32::from_le_bytes([rpc[off + 4], rpc[off + 5], rpc[off + 6], rpc[off + 7]]);
    let curr_avg_ma =
        u32::from_le_bytes([rpc[off + 8], rpc[off + 9], rpc[off + 10], rpc[off + 11]]);
    Some(PwrChannelReading {
        pwr_avg_mw,
        volt_avg_uv,
        curr_avg_ma,
    })
}

/// Configures GV100 hardware PMU idle counters 0 (total), 1 (GR/compute), and 2 (FB/memory).
///
/// Matches `_nv050374rm` (`0x6a5c190`) and `_nv050960rm` (`0x6a5c670`) exactly.
pub fn init_hw_idle_counters<R: RegisterIo>(regs: &mut R) {
    // Counter 0: total reference cycles (always counting).
    let _ = regs.write32(PMU_IDLE_MASK_BASE, 0);
    let _ = regs.write32(PMU_IDLE_CTRL_BASE, PMU_IDLE_CTRL_ALWAYS);
    let _ = regs.write32(PMU_IDLE_COUNT_BASE, PMU_IDLE_COUNT_RESET);

    // Counter 1: GR / Compute busy cycles.
    let _ = regs.write32(PMU_IDLE_MASK_BASE + PMU_IDLE_STRIDE, IDLE_MASK_GR);
    let _ = regs.write32(PMU_IDLE_CTRL_BASE + PMU_IDLE_STRIDE, PMU_IDLE_CTRL_BUSY);
    let _ = regs.write32(PMU_IDLE_COUNT_BASE + PMU_IDLE_STRIDE, PMU_IDLE_COUNT_RESET);

    // Counter 2: FB / LTC memory busy cycles.
    let _ = regs.write32(PMU_IDLE_MASK_BASE + 2 * PMU_IDLE_STRIDE, IDLE_MASK_FB);
    let _ = regs.write32(PMU_IDLE_CTRL_BASE + 2 * PMU_IDLE_STRIDE, PMU_IDLE_CTRL_BUSY);
    let _ = regs.write32(
        PMU_IDLE_COUNT_BASE + 2 * PMU_IDLE_STRIDE,
        PMU_IDLE_COUNT_RESET,
    );
}

#[inline]
const fn is_bad_read(val: u32) -> bool {
    val == u32::MAX || (val & 0xfff0_0000) == 0xbad0_0000
}

/// Raw + percentage sample of GV100 hardware PMU idle counters 0 (total), 1 (GR), and 2 (FB).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HwIdleSample {
    pub gpu_pct: u32,
    pub mem_pct: u32,
    pub raw_gr_busy: u32,
    pub raw_fb_busy: u32,
}

impl HwIdleSample {
    /// True only when both raw hardware busy cycle counters were strictly zero across the
    /// entire sampling window (never relying on `< 1%` integer truncation).
    #[inline]
    pub const fn is_strictly_idle(self) -> bool {
        self.raw_gr_busy == 0 && self.raw_fb_busy == 0
    }
}

/// Reads GV100 hardware PMU idle counters (raw busy counts and rounded percentages)
/// **without** resetting them. Callers performing a quiescence-gated operation can defer
/// [`reset_hw_idle_counters`] until after the gated write so no busy cycles are lost in
/// a read-to-reset blind window.
pub fn peek_hw_idle_counters<R: RegisterIo>(regs: &mut R) -> Option<HwIdleSample> {
    let raw_total = regs.read32(PMU_IDLE_COUNT_BASE).ok()?;
    let raw_gr = regs.read32(PMU_IDLE_COUNT_BASE + PMU_IDLE_STRIDE).ok()?;
    let raw_fb = regs
        .read32(PMU_IDLE_COUNT_BASE + 2 * PMU_IDLE_STRIDE)
        .ok()?;
    if is_bad_read(raw_total) || is_bad_read(raw_gr) || is_bad_read(raw_fb) {
        return None;
    }
    let total = raw_total & PMU_IDLE_COUNT_MASK;
    let denom = total / 100;
    if denom == 0 {
        return None;
    }
    let raw_gr_busy = raw_gr & PMU_IDLE_COUNT_MASK;
    let raw_fb_busy = raw_fb & PMU_IDLE_COUNT_MASK;
    let gpu_pct = (raw_gr_busy / denom).min(100);
    let mem_pct = (raw_fb_busy / denom).min(100);
    Some(HwIdleSample {
        gpu_pct,
        mem_pct,
        raw_gr_busy,
        raw_fb_busy,
    })
}

/// Resets GV100 hardware PMU idle counters 0 (total), 1 (GR), and 2 (FB) for the next 1 Hz window.
pub fn reset_hw_idle_counters<R: RegisterIo>(regs: &mut R) {
    let _ = regs.write32(PMU_IDLE_COUNT_BASE, PMU_IDLE_COUNT_RESET);
    let _ = regs.write32(PMU_IDLE_COUNT_BASE + PMU_IDLE_STRIDE, PMU_IDLE_COUNT_RESET);
    let _ = regs.write32(
        PMU_IDLE_COUNT_BASE + 2 * PMU_IDLE_STRIDE,
        PMU_IDLE_COUNT_RESET,
    );
}

/// Samples GV100 hardware PMU idle counters (both raw busy counts and rounded percentages)
/// and resets them for the next interval.
///
/// Returns `None` if counters are uninitialized/inaccessible or total cycles `< 100`.
pub fn sample_hw_idle_counters<R: RegisterIo>(regs: &mut R) -> Option<HwIdleSample> {
    let sample = peek_hw_idle_counters(regs)?;
    reset_hw_idle_counters(regs);
    Some(sample)
}

/// Non-destructive check that both live GR and FB/LTC hardware busy counters have recorded
/// zero busy cycles since the last counter reset.
pub fn hw_idle_counters_zero<R: RegisterIo>(regs: &mut R) -> bool {
    let Ok(raw_gr) = regs.read32(PMU_IDLE_COUNT_BASE + PMU_IDLE_STRIDE) else {
        return false;
    };
    let Ok(raw_fb) = regs.read32(PMU_IDLE_COUNT_BASE + 2 * PMU_IDLE_STRIDE) else {
        return false;
    };
    if is_bad_read(raw_gr) || is_bad_read(raw_fb) {
        return false;
    }
    (raw_gr & PMU_IDLE_COUNT_MASK) == 0 && (raw_fb & PMU_IDLE_COUNT_MASK) == 0
}

/// Samples GV100 hardware PMU idle counters and resets them for the next interval.
///
/// Returns `Some((gpu_util_pct, mem_util_pct))` in `0..=100` when the total reference counter
/// has advanced (`>= 100` cycles), or `None` if counters are uninitialized/inaccessible.
pub fn sample_hw_idle_utilization<R: RegisterIo>(regs: &mut R) -> Option<(u32, u32)> {
    sample_hw_idle_counters(regs).map(|s| (s.gpu_pct, s.mem_pct))
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use nv_rs_abi::NvStatus;
    use std::collections::BTreeMap;

    struct MockRegs {
        map: BTreeMap<u32, u32>,
    }

    impl RegisterIo for MockRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(*self.map.get(&offset).unwrap_or(&0))
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.map.insert(offset, value);
            Ok(())
        }
    }

    #[test]
    fn parses_live_v100_sxm2_pwr_devices_fixture() {
        // Exact bytes from 0000:1a:00.0 PROM 0x33e04 (BIT P[10], ver=0x20, hsz=8, esz=21, ecnt=7).
        let mut tbl = [0u8; 8 + 7 * 21];
        tbl[..8].copy_from_slice(&[0x20, 0x08, 0x15, 0x07, 0, 0, 0, 0]);
        // Entry 0: type=0x01, i2c=0x00, param0=0x00000001
        tbl[8..14].copy_from_slice(&[0x01, 0x00, 0x01, 0x00, 0x00, 0x00]);
        // Entry 6: type=0x02 (BA), i2c=0x09, param0=0x0f000001
        let e6 = 8 + 6 * 21;
        tbl[e6..e6 + 6].copy_from_slice(&[0x02, 0x09, 0x01, 0x00, 0x00, 0x0f]);

        let mut out = [VbiosPwrDevice {
            index: 0,
            dev_type: 0,
            i2c_dev_idx: 0,
            param0: 0,
        }; 8];
        let n = parse_vbios_pwr_devices(&tbl, &mut out);
        assert_eq!(n, 2);
        assert_eq!(out[0].index, 0);
        assert_eq!(out[0].dev_type, 0x01);
        assert_eq!(out[1].index, 6);
        assert_eq!(out[1].dev_type, 0x02);
    }

    #[test]
    fn parses_pwr_monitor_get_status_rpc_reply() {
        let mut rpc = [0u8; RPC_SIZE_PWR_MONITOR_GET_STATUS];
        init_pwr_monitor_status_rpc(&mut rpc, 0x81);
        assert_eq!(rpc[1], UNIT_PMGR);
        assert_eq!(rpc[2], FUNC_PWR_MONITOR_GET_STATUS);
        assert_eq!(
            u32::from_le_bytes(rpc[0x10..0x14].try_into().unwrap()),
            0x81
        );

        // Populate channel 7 (TOTAL_BOARD): 245,500 mW, 12,000,000 uV, 20,458 mA.
        let ch7 = 0x14 + 7 * PWR_CHANNEL_STATUS_BYTES;
        rpc[ch7..ch7 + 4].copy_from_slice(&245_500u32.to_le_bytes());
        rpc[ch7 + 4..ch7 + 8].copy_from_slice(&12_000_000u32.to_le_bytes());
        rpc[ch7 + 8..ch7 + 12].copy_from_slice(&20_458u32.to_le_bytes());

        let r = parse_pwr_channel_status(&rpc, 7).unwrap();
        assert_eq!(r.pwr_avg_mw, 245_500);
        assert_eq!(r.volt_avg_uv, 12_000_000);
        assert_eq!(r.curr_avg_ma, 20_458);
    }

    #[test]
    fn hw_idle_counters_compute_exact_gpu_and_mem_pct() {
        let mut regs = MockRegs {
            map: BTreeMap::new(),
        };
        init_hw_idle_counters(&mut regs);
        assert_eq!(regs.map[&PMU_IDLE_CTRL_BASE], PMU_IDLE_CTRL_ALWAYS);
        assert_eq!(
            regs.map[&(PMU_IDLE_MASK_BASE + PMU_IDLE_STRIDE)],
            IDLE_MASK_GR
        );
        assert_eq!(
            regs.map[&(PMU_IDLE_MASK_BASE + 2 * PMU_IDLE_STRIDE)],
            IDLE_MASK_FB
        );

        // Simulate 1,000,000 total cycles, 870,000 GR busy, 620,000 FB busy.
        regs.map.insert(PMU_IDLE_COUNT_BASE, 1_000_000);
        regs.map
            .insert(PMU_IDLE_COUNT_BASE + PMU_IDLE_STRIDE, 870_000);
        regs.map
            .insert(PMU_IDLE_COUNT_BASE + 2 * PMU_IDLE_STRIDE, 620_000);

        let (gpu, mem) = sample_hw_idle_utilization(&mut regs).unwrap();
        assert_eq!(gpu, 87);
        assert_eq!(mem, 62);
        // Verify all three counters were reset with bit 31.
        assert_eq!(regs.map[&PMU_IDLE_COUNT_BASE], PMU_IDLE_COUNT_RESET);
        assert_eq!(
            regs.map[&(PMU_IDLE_COUNT_BASE + PMU_IDLE_STRIDE)],
            PMU_IDLE_COUNT_RESET
        );
        assert_eq!(
            regs.map[&(PMU_IDLE_COUNT_BASE + 2 * PMU_IDLE_STRIDE)],
            PMU_IDLE_COUNT_RESET
        );
    }

    #[test]
    fn idle_pstate_governor_steps_down_after_delay_and_wakes_immediately() {
        let mut gov = IdlePstateGovernor::new();
        assert_eq!(gov.mode(), IdlePstateMode::Active);
        assert_eq!(gov.tick(false, 2, 0), None);
        assert_eq!(gov.tick(true, 3, 0), None);
        assert_eq!(gov.tick(true, 3, 0), None);
        assert_eq!(gov.tick(true, 3, 0), Some(IdlePstateMode::LowPower));
        assert_eq!(gov.mode(), IdlePstateMode::LowPower);
        // Any activity wakes immediately back to Active.
        assert_eq!(gov.tick(true, 3, 1), Some(IdlePstateMode::Active));
        assert_eq!(gov.mode(), IdlePstateMode::Active);
        assert_eq!(gov.transitions(), 2);
        assert_eq!(gov.total_idle_secs(), 1);
    }

    #[test]
    fn idle_pstate_governor_stress_120_cycles_activity_wake_and_gpc_clamp() {
        assert_eq!(idle_gpc_ndiv_for_khz(0), IDLE_PSTATE_DEFAULT_NDIV);
        assert_eq!(idle_gpc_ndiv_for_khz(100_000), IDLE_PSTATE_MIN_NDIV);
        assert_eq!(idle_gpc_ndiv_for_khz(405_000), IDLE_PSTATE_MIN_NDIV);
        assert_eq!(
            IDLE_PSTATE_MIN_NDIV,
            crate::gpu::gv100_p0_boost::MIN_SAFE_GPC_NDIV
        );
        assert_eq!(idle_gpc_ndiv_for_khz(555_000), 74);
        assert_eq!(idle_gpc_ndiv_for_khz(900_000), 120);
        assert_eq!(idle_gpc_ndiv_for_khz(3_000_000), IDLE_PSTATE_MAX_NDIV);
        assert_eq!(idle_gpc_ndiv_for_khz(u32::MAX), IDLE_PSTATE_MAX_NDIV);

        let mut gov = IdlePstateGovernor::new();
        for _ in 0..120 {
            // delay_secs == 0 clamps to 1 tick.
            assert_eq!(
                gov.tick_with_activity(true, 0, 0, false),
                Some(IdlePstateMode::LowPower)
            );
            // Extra idle second increments total_idle_secs without re-emitting transition.
            assert_eq!(gov.tick_with_activity(true, 0, 0, false), None);
            // Immediate wake via channel/RM activity even when hw_util == 0.
            assert_eq!(
                gov.tick_with_activity(true, 0, 0, true),
                Some(IdlePstateMode::Active)
            );
        }
        assert_eq!(gov.transitions(), 240);
        assert_eq!(gov.total_idle_secs(), 240);
        assert_eq!(gov.current_idle_secs(), 0);

        // Disabling idle_pstate while in LowPower restores Active immediately.
        assert_eq!(
            gov.tick_with_activity(true, 1, 0, false),
            Some(IdlePstateMode::LowPower)
        );
        assert_eq!(
            gov.tick_with_activity(false, 1, 0, false),
            Some(IdlePstateMode::Active)
        );
        assert_eq!(gov.mode(), IdlePstateMode::Active);

        // Failed clock programming must NOT commit LowPower; once it succeeds,
        // live changes to idle_pstate_gpc_khz apply while staying in LowPower.
        let mut tx = IdlePstateGovernor::new();
        let mut applied = std::vec::Vec::new();
        assert_eq!(
            tx.tick_with_clock(true, 1, 0, false, 74, 172, |_, _| false),
            None
        );
        assert_eq!(tx.mode(), IdlePstateMode::Active);
        assert_eq!(tx.transitions(), 0);
        assert_eq!(
            tx.tick_with_clock(true, 1, 0, false, 74, 172, |m, n| {
                applied.push((m, n));
                true
            }),
            Some(IdlePstateMode::LowPower)
        );
        assert_eq!(tx.mode(), IdlePstateMode::LowPower);
        assert_eq!(tx.applied_idle_ndiv(), Some(74));
        // Updating idle floor to 100 while already in LowPower re-applies immediately.
        assert_eq!(
            tx.tick_with_clock(true, 1, 0, false, 100, 172, |m, n| {
                applied.push((m, n));
                true
            }),
            None
        );
        assert_eq!(tx.applied_idle_ndiv(), Some(100));
        // Same idle floor on subsequent tick does not reprogram clock.
        assert_eq!(
            tx.tick_with_clock(true, 1, 0, false, 100, 172, |m, n| {
                applied.push((m, n));
                true
            }),
            None
        );
        assert_eq!(
            applied.as_slice(),
            &[
                (IdlePstateMode::LowPower, 74),
                (IdlePstateMode::LowPower, 100)
            ]
        );
    }

    #[test]
    fn idle_target_volt_uses_p8_only_for_p8_clocks() {
        // Default 300 MHz (40) and 555 MHz (74) use 650 mV P8 rail.
        assert_eq!(idle_target_volt_uv(40, 625_000, 950_000), 650_000);
        assert_eq!(idle_target_volt_uv(74, 625_000, 950_000), 650_000);
        // High explicit idle override (1290 MHz / 172) keeps its calibrated 750 mV rail.
        assert_eq!(idle_target_volt_uv(172, 625_000, 950_000), 750_000);
    }

    #[test]
    fn lock_reconcile_without_elapsed_second_does_not_inflate_idle_counters() {
        let mut gov = IdlePstateGovernor::new();
        let mut live = 190u16;
        let mut applied = std::vec::Vec::new();

        // Repeated out-of-cadence lock updates while Active must NOT advance idle_secs or enter LowPower.
        for _ in 0..10 {
            assert_eq!(
                gov.tick_tracking_live_ndiv_paced(
                    true,
                    5,
                    0,
                    false,
                    40,
                    190,
                    false,
                    Some(&mut live),
                    |m, n| {
                        applied.push((m, n));
                        true
                    },
                ),
                None
            );
        }
        assert_eq!(gov.mode(), IdlePstateMode::Active);
        assert_eq!(gov.current_idle_secs(), 0);
        assert_eq!(gov.total_idle_secs(), 0);
        assert!(applied.is_empty());

        // True 1 Hz ticks enter LowPower after 5 seconds.
        for s in 1..=5 {
            let res = gov.tick_tracking_live_ndiv_paced(
                true,
                5,
                0,
                false,
                40,
                190,
                true,
                Some(&mut live),
                |m, n| {
                    applied.push((m, n));
                    true
                },
            );
            assert_eq!(
                res,
                if s == 5 {
                    Some(IdlePstateMode::LowPower)
                } else {
                    None
                }
            );
        }
        assert_eq!(gov.mode(), IdlePstateMode::LowPower);
        assert_eq!(gov.total_idle_secs(), 1);
        assert_eq!(live, 40);

        // Out-of-cadence lock updates in LowPower re-apply changed idle_ndiv without inflating counters.
        for target in [60u16, 48, 60] {
            assert_eq!(
                gov.tick_tracking_live_ndiv_paced(
                    true,
                    5,
                    0,
                    false,
                    target,
                    190,
                    false,
                    Some(&mut live),
                    |m, n| {
                        applied.push((m, n));
                        true
                    },
                ),
                None
            );
        }
        assert_eq!(gov.total_idle_secs(), 1);
        assert_eq!(gov.current_idle_secs(), 5);
        assert_eq!(live, 60);

        // A high-floor lock (`enabled = false`) still wakes immediately off-cadence.
        assert_eq!(
            gov.tick_tracking_live_ndiv_paced(
                false,
                5,
                0,
                false,
                60,
                160,
                false,
                Some(&mut live),
                |m, n| {
                    applied.push((m, n));
                    true
                },
            ),
            Some(IdlePstateMode::Active)
        );
        assert_eq!(gov.mode(), IdlePstateMode::Active);
        assert_eq!(gov.current_idle_secs(), 0);
        assert_eq!(live, 160);
        assert_eq!(
            applied.as_slice(),
            &[
                (IdlePstateMode::LowPower, 40),
                (IdlePstateMode::LowPower, 60),
                (IdlePstateMode::LowPower, 48),
                (IdlePstateMode::LowPower, 60),
                (IdlePstateMode::Active, 160),
            ]
        );
    }
}
