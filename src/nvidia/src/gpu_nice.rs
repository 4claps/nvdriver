//! Clean-room GPU process priority (`nice`/`renice`) and desktop/graphics protection.
//!
//! Maps standard Linux `nice` values (`-20..=19`) and interactive desktop/compositor
//! context onto NVIDIA TSG (`KEPLER_CHANNEL_GROUP_A`, `0xa06c`) runlist interleave
//! levels, timeslices, and context-switch preemption modes (`GFXP`/`CILP`).
//!
//! Pure `#![no_std]` with `#![forbid(unsafe_code)]`, fixed-capacity bounded tables,
//! integer-only arithmetic, and no heap allocations or large stack temporaries.

/// Minimum valid POSIX/Linux nice value (highest priority).
pub const NICE_MIN: i8 = -20;
/// Maximum valid POSIX/Linux nice value (lowest priority).
pub const NICE_MAX: i8 = 19;

/// Maximum simultaneously tracked GPU processes.
pub const MAX_TRACKED_PIDS: usize = 64;
/// Maximum simultaneously tracked override-only PIDs (`active_tsgs == 0`), reserving at least
/// `MAX_TRACKED_PIDS - MAX_OVERRIDE_ONLY_PIDS` slots for active GPU workloads.
pub const MAX_OVERRIDE_ONLY_PIDS: usize = 16;
/// Maximum simultaneously tracked active TSGs (`0xa06c`).
pub const MAX_TRACKED_TSGS: usize = 256;
/// Maximum simultaneously tracked channel handles across active TSGs: one per channel ID of a GPU.
pub const MAX_TRACKED_CHANNELS: usize = 2048;
/// Maximum runtime-configurable extra desktop/compositor comm names.
pub const MAX_CUSTOM_DESKTOP_COMMS: usize = 16;
/// Maximum simultaneously tracked GPUs for kernel-verified DRM Master tracking.
pub const MAX_DRM_MASTERS: usize = 32;
/// Number of periodic poller ticks (~250ms each) to back off after an ambiguous/timed-out
/// `CMD_TSG_PREEMPT` before issuing a bounded-wait completion preempt.
pub const PREEMPT_AMBIGUOUS_BACKOFF: u8 = 4;

/// Default TSG timeslice in microseconds (`128 << 3` from `kfifoChannelGroupGetDefaultTimeslice_GV100`).
pub const DEFAULT_TIMESLICE_US: u64 = 1024;

/// RM control command IDs verified against `ctrla06c.h`, `ctrla06fgpfifo.h`, and `ctrl2080gr.h`.
pub const CMD_TSG_SET_TIMESLICE: u32 = 0xa06c_0103;
pub const CMD_TSG_GET_TIMESLICE: u32 = 0xa06c_0104;
pub const CMD_TSG_PREEMPT: u32 = 0xa06c_0105;
pub const CMD_TSG_SET_INTERLEAVE_LEVEL: u32 = 0xa06c_0107;
pub const CMD_TSG_GET_INTERLEAVE_LEVEL: u32 = 0xa06c_0108;
pub const CMD_CHANNEL_SET_INTERLEAVE_LEVEL: u32 = 0xa06f_0109;
pub const CMD_GR_SET_CTXSW_PREEMPTION_MODE: u32 = 0x2080_1210;

/// Validated Linux/GPU nice value in `-20..=19`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(transparent)]
pub struct GpuNice(i8);

impl GpuNice {
    pub const ZERO: Self = Self(0);
    pub const MIN_VAL: Self = Self(NICE_MIN);
    pub const MAX_VAL: Self = Self(NICE_MAX);

    /// Validates an integer nice value (`-20..=19`), returning `None` if out of range.
    pub const fn new(val: i32) -> Option<Self> {
        if val >= NICE_MIN as i32 && val <= NICE_MAX as i32 {
            Some(Self(val as i8))
        } else {
            None
        }
    }

    /// Clamps an arbitrary integer nice value into `-20..=19`.
    pub const fn clamp(val: i32) -> Self {
        if val < NICE_MIN as i32 {
            Self(NICE_MIN)
        } else if val > NICE_MAX as i32 {
            Self(NICE_MAX)
        } else {
            Self(val as i8)
        }
    }

    pub const fn as_i8(self) -> i8 {
        self.0
    }

    pub const fn as_i32(self) -> i32 {
        self.0 as i32
    }
}

/// High-level GPU scheduling tier derived from effective nice & desktop classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum GpuPrioClass {
    Realtime = 0,
    Desktop = 1,
    Normal = 2,
    Background = 3,
    Idle = 4,
}

impl GpuPrioClass {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Realtime => "rt",
            Self::Desktop => "desktop",
            Self::Normal => "normal",
            Self::Background => "bg",
            Self::Idle => "idle",
        }
    }
}

/// Runlist interleave level (`NVA06C_CTRL_INTERLEAVE_LEVEL_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u32)]
pub enum InterleaveLevel {
    Low = 0,
    Medium = 1,
    High = 2,
}

impl InterleaveLevel {
    pub const fn from_u32(val: u32) -> Option<Self> {
        match val {
            0 => Some(Self::Low),
            1 => Some(Self::Medium),
            2 => Some(Self::High),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "LOW",
            Self::Medium => "MED",
            Self::High => "HIGH",
        }
    }
}

/// Returns `true` when the active RM control table still gates `cmd` behind `RS_ACCESS_NICE`
/// or `RMCTRL_FLAGS_PRIVILEGED_IF_RS_ACCESS_DISABLED` (`0x20`).
///
/// In 580.178.04 and 615.71.09, `0xa06c_0107` and `0xa06f_0109` carry `(flags=0x10028, acc=2)`;
/// in 620.85.02+, both flags were dropped (`flags=0x10008, acc=0`) and access control moved into
/// kfifoValidateInterleaveLevelAccess_IMPL (kernel_fifo.c:4408-4449).
pub fn interleave_table_requires_nice(cmd: u32) -> bool {
    crate::rmapi::server::control_info(cmd)
        .is_none_or(|m| m.access_right != 0 || (m.flags & 0x20) != 0)
}

/// Returns `true` when a `SET_INTERLEAVE_LEVEL` (`0xa06c_0107` / `0xa06f_0109`) request is
/// permitted for the calling task.
///
/// - When `table_requires_nice` is `true` (580.178.04, 615.71.09), unprivileged callers are
///   denied unless `gpu_desktop_boost` permits `HIGH` (`eff_level == 2 && can_unpriv_high`).
/// - When `table_requires_nice` is `false` (620.85.02+), matching stock
///   kfifoValidateInterleaveLevelAccess_IMPL, unprivileged callers may set `LOW` (`0`) or
///   `MEDIUM` (`1`), while requesting or applying `HIGH` (`2`) still requires `CAP_SYS_NICE`
///   or `can_unpriv_high`.
pub const fn interleave_level_permitted(
    table_requires_nice: bool,
    req_level: u32,
    eff_level: u32,
    has_nice_cap: bool,
    can_unpriv_high: bool,
) -> bool {
    if req_level > 2 || eff_level > 2 {
        return false;
    }
    if has_nice_cap {
        return true;
    }
    if table_requires_nice {
        eff_level == 2 && can_unpriv_high
    } else {
        (req_level != 2 && eff_level != 2) || can_unpriv_high
    }
}

/// Returns the status for `SET_INTERLEAVE_LEVEL` (`0xa06c_0107` / `0xa06f_0109`) when `level > 2`.
///
/// - When `table_requires_nice` is `true` (580.178.04, 615.71.09): CPU-RM sends the RPC to GSP-RM
///   first and converts any non-OK RPC status (`INVALID_ARGUMENT` from `kchangrpSetInterleaveLevel`)
///   to `NOT_SUPPORTED` via `NV_CHECK_OR_RETURN(LEVEL_INFO, status == NV_OK, NV_ERR_NOT_SUPPORTED)`.
/// - When `table_requires_nice` is `false` (620.73.04+): `kchangrpapiCtrlCmdSetInterleaveLevel_IMPL`
///   (`kernel_channel_group_api.c:1408-1413`) and `kchannelCtrlCmdSetInterleaveLevel_IMPL`
///   (`kernel_channel.c:3264-3269`) call `kfifoValidateInterleaveLevelAccess_IMPL`
///   (`kernel_fifo.c:4408-4419`) before `NV_RM_RPC_CONTROL`, returning `INVALID_ARGUMENT`.
pub const fn interleave_invalid_level_status(table_requires_nice: bool) -> nv_rs_abi::NvStatus {
    if table_requires_nice {
        crate::rmapi::status::NOT_SUPPORTED
    } else {
        crate::rmapi::status::INVALID_ARGUMENT
    }
}

/// Maps a non-OK `SET_INTERLEAVE_LEVEL` GSP-RM RPC status to the CPU-RM return status.
///
/// - When `table_requires_nice` is `true` (580.178.04, 615.71.09):
///   `NV_CHECK_OR_RETURN(LEVEL_INFO, status == NV_OK, NV_ERR_NOT_SUPPORTED)` collapses RPC errors
///   to `NOT_SUPPORTED`.
/// - When `table_requires_nice` is `false` (620.73.04+): `NV_CHECK_OK_OR_RETURN(LEVEL_INFO, status)`
///   propagates `rpc_status` directly.
pub const fn interleave_rpc_error_status(
    table_requires_nice: bool,
    rpc_status: nv_rs_abi::NvStatus,
) -> nv_rs_abi::NvStatus {
    if table_requires_nice {
        crate::rmapi::status::NOT_SUPPORTED
    } else {
        rpc_status
    }
}

/// Graphics context-switch preemption mode (`NV2080_CTRL_SET_CTXSW_PREEMPTION_MODE_GFX_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GfxPreemptMode {
    Wfi = 0,
    Gfxp = 1,
    GfxpPool = 2,
}

impl GfxPreemptMode {
    pub const fn from_u32(val: u32) -> Option<Self> {
        match val {
            0 => Some(Self::Wfi),
            1 => Some(Self::Gfxp),
            2 => Some(Self::GfxpPool),
            _ => None,
        }
    }
}

/// Compute context-switch preemption mode (`NV2080_CTRL_SET_CTXSW_PREEMPTION_MODE_COMPUTE_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ComputePreemptMode {
    Wfi = 0,
    Cta = 1,
    Cilp = 2,
}

impl ComputePreemptMode {
    pub const fn from_u32(val: u32) -> Option<Self> {
        match val {
            0 => Some(Self::Wfi),
            1 => Some(Self::Cta),
            2 => Some(Self::Cilp),
            _ => None,
        }
    }
}

/// Returns `true` when `0x2080_1210` must be emitted to transition a channel's compute preemption
/// mode from `applied` (`None` = hardware default `Wfi`) to `desired`.
///
/// Explicitly emits `Wfi` when moving from `Cilp`/`Cta` back to `Wfi` (e.g., realtime nice `-15`),
/// while skipping redundant writes when `applied == Some(desired)` or `None -> Wfi`.
pub const fn needs_compute_preempt_write(
    applied: Option<ComputePreemptMode>,
    desired: ComputePreemptMode,
) -> bool {
    match applied {
        Some(cur) => (cur as u32) != (desired as u32),
        None => !matches!(desired, ComputePreemptMode::Wfi),
    }
}

/// Returns `true` when `0x2080_1210` must be emitted to transition a channel's graphics preemption
/// mode from `applied` (`None` = hardware default `Wfi`) to `desired`.
pub const fn needs_gfx_preempt_write(
    applied: Option<GfxPreemptMode>,
    desired: GfxPreemptMode,
) -> bool {
    match applied {
        Some(cur) => (cur as u32) != (desired as u32),
        None => !matches!(desired, GfxPreemptMode::Wfi),
    }
}

/// Decodes the selected fields from a direct `0x2080_1210` (`CMD_GR_SET_CTXSW_PREEMPTION_MODE`)
/// request, preserving explicit `Wfi` (`0`) values and leaving unselected fields as `None`.
pub const fn direct_ctxsw_preempt_observation(
    flags: u32,
    gfxp_mode: u32,
    cilp_mode: u32,
) -> (Option<GfxPreemptMode>, Option<ComputePreemptMode>) {
    let obs_gfx = if (flags & 2) != 0 {
        GfxPreemptMode::from_u32(gfxp_mode)
    } else {
        None
    };
    let obs_compute = if (flags & 1) != 0 {
        ComputePreemptMode::from_u32(cilp_mode)
    } else {
        None
    };
    (obs_gfx, obs_compute)
}

/// Combined preemption hint for a TSG.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreemptionHint {
    pub gfx: GfxPreemptMode,
    pub compute: ComputePreemptMode,
}

impl PreemptionHint {
    pub const WFI: Self = Self {
        gfx: GfxPreemptMode::Wfi,
        compute: ComputePreemptMode::Wfi,
    };

    pub const FINE_GRAINED: Self = Self {
        gfx: GfxPreemptMode::Gfxp,
        compute: ComputePreemptMode::Cilp,
    };

    pub const fn as_str(self) -> &'static str {
        match (self.gfx, self.compute) {
            (GfxPreemptMode::Wfi, ComputePreemptMode::Wfi) => "WFI",
            (GfxPreemptMode::Gfxp | GfxPreemptMode::GfxpPool, ComputePreemptMode::Cilp) => {
                "GFXP/CILP"
            }
            (GfxPreemptMode::Gfxp | GfxPreemptMode::GfxpPool, ComputePreemptMode::Cta) => {
                "GFXP/CTA"
            }
            (GfxPreemptMode::Gfxp | GfxPreemptMode::GfxpPool, ComputePreemptMode::Wfi) => {
                "GFXP/WFI"
            }
            (GfxPreemptMode::Wfi, ComputePreemptMode::Cilp) => "WFI/CILP",
            (GfxPreemptMode::Wfi, ComputePreemptMode::Cta) => "WFI/CTA",
        }
    }
}

/// Coarse hardware engine classification from `NV2080_ENGINE_TYPE_*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EngineKind {
    Graphics = 0,
    Copy = 1,
    Media = 2,
    Other = 3,
}

impl EngineKind {
    /// Classifies an `NV2080_ENGINE_TYPE_*` value (`cl2080_notification.h`).
    pub const fn from_nv2080_engine_type(engine_type: u32) -> Self {
        if engine_type == 0 || (engine_type >= 1 && engine_type <= 8) {
            // 0 = default (GR0 on pre-per-runlist-chram), 1..=8 = GR0..GR7
            Self::Graphics
        } else if (engine_type >= 9 && engine_type <= 18)
            || (engine_type >= 0x34 && engine_type <= 0x3d)
        {
            // COPY0..COPY9 (9..=18), COPY10..COPY19 (0x34..=0x3d)
            Self::Copy
        } else if (engine_type >= 0x13 && engine_type <= 0x22)
            || (engine_type >= 0x24 && engine_type <= 0x33)
        {
            // NVDEC, NVENC, NVJPG, OFA
            Self::Media
        } else {
            Self::Other
        }
    }
}

/// Complete scheduling policy applied to a TSG.
#[derive(Clone, Copy, Debug, Eq)]
pub struct TsgSchedulePolicy {
    pub class: GpuPrioClass,
    pub effective_nice: GpuNice,
    pub interleave: InterleaveLevel,
    pub timeslice_us: u64,
    pub preempt_on_demote: bool,
    pub gfx_preempt_mode: GfxPreemptMode,
    pub compute_preempt_mode: ComputePreemptMode,
}

impl PartialEq for TsgSchedulePolicy {
    #[inline(never)]
    fn eq(&self, other: &Self) -> bool {
        if core::hint::black_box(self.timeslice_us) != core::hint::black_box(other.timeslice_us) {
            return false;
        }
        if core::hint::black_box(self.effective_nice.0)
            != core::hint::black_box(other.effective_nice.0)
        {
            return false;
        }
        if (self.interleave as u32) != (other.interleave as u32) {
            return false;
        }
        if (self.class as u8) != (other.class as u8) {
            return false;
        }
        if self.preempt_on_demote != other.preempt_on_demote {
            return false;
        }
        if (self.gfx_preempt_mode as u32) != (other.gfx_preempt_mode as u32) {
            return false;
        }
        (self.compute_preempt_mode as u32) == (other.compute_preempt_mode as u32)
    }
}

impl TsgSchedulePolicy {
    pub const fn default_normal() -> Self {
        Self {
            class: GpuPrioClass::Normal,
            effective_nice: GpuNice::ZERO,
            interleave: InterleaveLevel::Medium,
            timeslice_us: DEFAULT_TIMESLICE_US,
            preempt_on_demote: false,
            gfx_preempt_mode: GfxPreemptMode::Gfxp,
            compute_preempt_mode: ComputePreemptMode::Cilp,
        }
    }

    pub const fn preemption_hint(self) -> PreemptionHint {
        PreemptionHint {
            gfx: self.gfx_preempt_mode,
            compute: self.compute_preempt_mode,
        }
    }
}

/// Global runtime-tunable policy knobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GlobalPolicyConfig {
    pub auto_nice: bool,
    pub desktop_boost: bool,
    pub preempt_policy: bool,
}

impl GlobalPolicyConfig {
    pub const fn default_enabled() -> Self {
        Self {
            auto_nice: true,
            desktop_boost: true,
            preempt_policy: true,
        }
    }
}

/// Built-in Wayland/X11 compositor and interactive display server names (`task->comm`).
const BUILTIN_DESKTOP_COMMS: [&[u8]; 18] = [
    b"kwin_wayland",
    b"kwin_x11",
    b"gnome-shell",
    b"mutter",
    b"Hyprland",
    b"sway",
    b"Xorg",
    b"Xwayland",
    b"gamescope",
    b"weston",
    b"niri",
    b"river",
    b"labwc",
    b"wayfire",
    b"picom",
    b"compiz",
    b"cage",
    b"cosmic-comp",
];

/// Trims a NUL-terminated or whitespace-padded comm byte slice.
pub fn trim_comm(raw: &[u8]) -> &[u8] {
    let mut end = 0usize;
    while end < raw.len() && raw[end] != 0 {
        end += 1;
    }
    while end > 0 && (raw[end - 1] == b' ' || raw[end - 1] == b'\n' || raw[end - 1] == b'\r') {
        end -= 1;
    }
    &raw[..end]
}

use crate::le::idx::eq as eq_bytes;

/// Returns `true` if `comm` matches a known interactive compositor / display server.
pub fn is_builtin_desktop_comm(comm: &[u8]) -> bool {
    let trimmed = trim_comm(comm);
    if trimmed.is_empty() {
        return false;
    }
    let mut idx = 0usize;
    while idx < BUILTIN_DESKTOP_COMMS.len() {
        if eq_bytes(trimmed, BUILTIN_DESKTOP_COMMS[idx]) {
            return true;
        }
        idx += 1;
    }
    false
}

/// Computes the deterministic GPU TSG scheduling policy for the given inputs.
///
/// Design goals:
/// - Background/idle jobs (`nice >= +5`) drop to `LOW` interleave with short timeslices
///   (`256..=632 us`) and fine-grained `GFXP`/`CILP` preemption so they yield promptly.
/// - Interactive desktop compositors (`is_desktop == true` with `desktop_boost` enabled)
///   are boosted to at least `Desktop` (`nice -5`, `HIGH` interleave, `4000 us` timeslice) for
///   Linux nice `-4..=4` unless explicitly demoted by the user (`explicit_override` or Linux
///   `nice >= 5`), keeping timeslice/interleave monotonically non-increasing across `-20..=19`.
/// - Copy Engine (`EngineKind::Copy`) TSGs obey the same interleave/timeslice curve so
///   heavy H2D/D2D/D2H transfers from `nice +19` jobs stay chunked in `256 us` slices and
///   do not starve desktop swaps.
pub fn policy_for(
    linux_nice: i32,
    is_desktop: bool,
    is_compute_heavy: bool,
    explicit_override: Option<GpuNice>,
    engine_kind: EngineKind,
    cfg: GlobalPolicyConfig,
) -> TsgSchedulePolicy {
    let base_nice = match explicit_override {
        Some(ov) => ov,
        None if cfg.auto_nice => GpuNice::clamp(linux_nice),
        None => GpuNice::ZERO,
    };

    // Protect desktop/compositor processes at normal/moderately-elevated Linux nice (-4..=4)
    // with a -5 floor unless explicitly demoted (via override or `renice >= 5`), so nice 0..=4
    // never receives a longer timeslice than nice -1.
    let eff_val = if explicit_override.is_none()
        && cfg.desktop_boost
        && is_desktop
        && base_nice.as_i32() > -5
        && base_nice.as_i32() <= 4
    {
        -5
    } else {
        base_nice.as_i32()
    };
    let effective_nice = GpuNice::clamp(eff_val);

    let (class, interleave, timeslice_us) = if eff_val <= -15 {
        let ts = if eff_val <= -19 {
            8000u64
        } else {
            6000u64 + ((-15 - eff_val) as u64) * 500u64
        };
        (GpuPrioClass::Realtime, InterleaveLevel::High, ts)
    } else if eff_val <= -1 {
        let ts = if eff_val <= -5 {
            4000u64 + ((-5 - eff_val) as u64) * 200u64
        } else {
            4000u64 - ((eff_val + 5) as u64) * 400u64
        };
        (GpuPrioClass::Desktop, InterleaveLevel::High, ts)
    } else if eff_val <= 4 {
        let ts = 1024u64 - (eff_val as u64) * 96u64;
        (GpuPrioClass::Normal, InterleaveLevel::Medium, ts)
    } else if eff_val <= 14 {
        let ts = if eff_val <= 10 {
            512u64 + ((10 - eff_val) as u64) * 24u64
        } else {
            512u64 - ((eff_val - 10) as u64) * 32u64
        };
        (GpuPrioClass::Background, InterleaveLevel::Low, ts)
    } else {
        let ts = 256u64 + ((19 - eff_val) as u64) * 24u64;
        (GpuPrioClass::Idle, InterleaveLevel::Low, ts)
    };

    let preempt_on_demote = matches!(class, GpuPrioClass::Background | GpuPrioClass::Idle);

    let (gfx_preempt_mode, compute_preempt_mode) = if !cfg.preempt_policy {
        (GfxPreemptMode::Wfi, ComputePreemptMode::Wfi)
    } else if matches!(class, GpuPrioClass::Realtime) {
        // Realtime TSGs keep WFI so they are never needlessly preempted (`ctrla06c.h:386`).
        (GfxPreemptMode::Wfi, ComputePreemptMode::Wfi)
    } else if matches!(engine_kind, EngineKind::Graphics) || is_compute_heavy || preempt_on_demote {
        (GfxPreemptMode::Gfxp, ComputePreemptMode::Cilp)
    } else {
        (GfxPreemptMode::Wfi, ComputePreemptMode::Wfi)
    };

    TsgSchedulePolicy {
        class,
        effective_nice,
        interleave,
        timeslice_us,
        preempt_on_demote,
        gfx_preempt_mode,
        compute_preempt_mode,
    }
}

/// Returns `true` when transitioning from `prev` to `next` represents a priority demotion
/// (lower interleave level or shorter timeslice) requiring immediate TSG preemption.
pub const fn transition_needs_preempt(prev: TsgSchedulePolicy, next: TsgSchedulePolicy) -> bool {
    (next.interleave as u32) < (prev.interleave as u32) || next.timeslice_us < prev.timeslice_us
}

const fn max_hw_scheduling(a: TsgSchedulePolicy, b: TsgSchedulePolicy) -> TsgSchedulePolicy {
    let interleave = if (a.interleave as u32) >= (b.interleave as u32) {
        a.interleave
    } else {
        b.interleave
    };
    let timeslice_us = if a.timeslice_us >= b.timeslice_us {
        a.timeslice_us
    } else {
        b.timeslice_us
    };
    TsgSchedulePolicy {
        effective_nice: a.effective_nice,
        class: a.class,
        interleave,
        timeslice_us,
        gfx_preempt_mode: a.gfx_preempt_mode,
        compute_preempt_mode: a.compute_preempt_mode,
        preempt_on_demote: a.preempt_on_demote || b.preempt_on_demote,
    }
}

#[derive(Clone, Copy)]
struct PidEntry {
    pid: u32,
    start_time: u64,
    uid: u32,
    comm: [u8; 16],
    linux_nice: i8,
    has_override: bool,
    override_nice: i8,
    /// Non-authorizing `task->comm` hint matching the desktop compositor allowlist.
    is_desktop_comm: bool,
    /// Trusted kernel credential (`CAP_SYS_NICE` or `CAP_SYS_ADMIN` in `init_user_ns`).
    has_desktop_cap: bool,
    /// Explicit administrator desktop-eligibility grant via `/proc/driver/nvidia/gpu-prio`.
    admin_desktop: bool,
    /// Kernel-verified active DRM Master on at least one GPU (`nvidia_rs_drm`).
    drm_master: bool,
    requested_high: bool,
    active_tsgs: u16,
    /// Monotonic touch sequence used for deterministic eviction of excess inactive overrides.
    seq: u64,
}

impl PidEntry {
    const fn empty() -> Self {
        Self {
            pid: 0,
            start_time: 0,
            uid: 0,
            comm: [0; 16],
            linux_nice: 0,
            has_override: false,
            override_nice: 0,
            is_desktop_comm: false,
            has_desktop_cap: false,
            admin_desktop: false,
            drm_master: false,
            requested_high: false,
            active_tsgs: 0,
            seq: 0,
        }
    }

    const fn override_val(&self) -> Option<GpuNice> {
        if self.has_override {
            Some(GpuNice(self.override_nice))
        } else {
            None
        }
    }

    const fn is_desktop(&self) -> bool {
        (self.requested_high && self.has_desktop_cap)
            || self.admin_desktop
            || self.drm_master
            || (self.has_desktop_cap && self.is_desktop_comm)
    }

    const fn same_instance(&self, start_time: u64) -> bool {
        self.start_time == 0 || start_time == 0 || self.start_time == start_time
    }
}

/// Outcome of a single channel preemption-mode control (`0x2080_1210`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelModeWriteResult<M> {
    /// Firmware confirmed the requested preemption mode `M`.
    Applied(M),
    /// Firmware explicitly rejected the control without mutating hardware;
    /// the previously recorded `applied_*` mode remains valid.
    Rejected,
    /// Post-publication transport failure or timeout (`0x65` / `ETIMEDOUT`);
    /// hardware state is unknown, so the next sync must emit the latest desired mode.
    Unknown,
}

impl<M> ChannelModeWriteResult<M> {
    pub const fn is_failed(&self) -> bool {
        !matches!(self, Self::Applied(_))
    }
}

/// Per-channel context-switch preemption state tracked by `GpuNiceTable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelPreemptState {
    pub channel_handle: u32,
    pub has_gr_object: bool,
    pub applied_gfx: Option<GfxPreemptMode>,
    pub applied_compute: Option<ComputePreemptMode>,
    pub gfx_unknown: bool,
    pub compute_unknown: bool,
    pub preempt_needs_sync: bool,
}

impl ChannelPreemptState {
    pub const fn empty() -> Self {
        Self {
            channel_handle: 0,
            has_gr_object: false,
            applied_gfx: None,
            applied_compute: None,
            gfx_unknown: false,
            compute_unknown: false,
            preempt_needs_sync: false,
        }
    }
}

#[derive(Clone, Copy)]
struct ChannelEntry {
    active: bool,
    /// GPU the parent TSG was created on.  A channel handle is meaningless without it: the numeric
    /// client can belong to another session on another GPU.
    gpu: u32,
    client: u32,
    tsg_handle: u32,
    channel_handle: u32,
    has_gr_object: bool,
    applied_gfx: Option<GfxPreemptMode>,
    applied_compute: Option<ComputePreemptMode>,
    gfx_unknown: bool,
    compute_unknown: bool,
    preempt_needs_sync: bool,
}

impl ChannelEntry {
    const fn empty() -> Self {
        Self {
            active: false,
            gpu: 0,
            client: 0,
            tsg_handle: 0,
            channel_handle: 0,
            has_gr_object: false,
            applied_gfx: None,
            applied_compute: None,
            gfx_unknown: false,
            compute_unknown: false,
            preempt_needs_sync: false,
        }
    }
}

#[derive(Clone, Copy)]
struct TsgEntry {
    active: bool,
    pid: u32,
    start_time: u64,
    gpu_id: u32,
    client: u32,
    handle: u32,
    subdevice_handle: u32,
    engine_type: u32,
    engine_kind: EngineKind,
    is_compute_heavy: bool,
    /// Scheduling policy confirmed on the device/GSP-RM (`None` until initial apply succeeds).
    applied_policy: Option<TsgSchedulePolicy>,
    /// Last confirmed scheduling policy used as the baseline for demotion preemption checks
    /// across `PartialUnknown` retries.
    baseline_policy: Option<TsgSchedulePolicy>,
    needs_sync: bool,
    /// True if a demotion transition still requires `CMD_TSG_PREEMPT` (`0xa06c_0105`).
    preempt_needed: bool,
    /// Desired scheduling policy that owns `preempt_needed`, kept separate from
    /// `baseline_policy` so direct ioctl writes do not clear a pending preempt as a promotion.
    preempt_owner_policy: Option<TsgSchedulePolicy>,
    /// True when a prior `CMD_TSG_PREEMPT` timed out or had an ambiguous transport error,
    /// meaning firmware may already have a nonblocking preempt in flight.
    preempt_ambiguous: bool,
    /// Remaining periodic poller ticks before retrying an ambiguous `CMD_TSG_PREEMPT`.
    preempt_backoff: u8,
    /// True when a `FREE` RPC on this TSG or its ancestor had an unknown post-publication
    /// outcome; scheduling writes are deferred until GSP-RM confirms the TSG is still live.
    free_pending: bool,
    /// True when the backend supports per-channel `0x2080_1210` preemption mode controls.
    channel_preempt_supported: bool,
    /// True when runlist capacity forced an unweighted uniform interleave fallback on hardware.
    interleave_fallback: bool,
}

impl TsgEntry {
    const fn empty() -> Self {
        Self {
            active: false,
            pid: 0,
            start_time: 0,
            gpu_id: 0,
            client: 0,
            handle: 0,
            subdevice_handle: 0,
            engine_type: 0,
            engine_kind: EngineKind::Graphics,
            is_compute_heavy: false,
            applied_policy: None,
            baseline_policy: None,
            needs_sync: false,
            preempt_needed: false,
            preempt_owner_policy: None,
            preempt_ambiguous: false,
            preempt_backoff: 0,
            free_pending: false,
            channel_preempt_supported: true,
            interleave_fallback: false,
        }
    }
}

/// Outcome of applying TSG preemption (`CMD_TSG_PREEMPT` `0xa06c_0105`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreemptSyncOutcome {
    /// Preemption succeeded (or was not requested).
    Applied,
    /// Firmware/hardware explicitly rejected preemption without starting one.
    Rejected,
    /// Post-publication timeout or ambiguous transport error; firmware may have
    /// accepted the preemption, so back off and retry with `bWait = true`.
    AmbiguousTimeout,
}

/// Outcome of applying TSG scheduling parameters (`SET_INTERLEAVE_LEVEL` + `SET_TIMESLICE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchedSyncOutcome {
    /// Both scheduling controls (or none needed) succeeded with the requested interleave weights.
    Applied,
    /// Scheduling controls succeeded, but runlist capacity forced unweighted uniform interleave.
    AppliedUnweightedFallback,
    /// Failed before mutating hardware state; `prev_applied_policy` remains valid.
    UnchangedFailed,
    /// Partial write or post-publish timeout; hardware state is unknown (`applied_policy = None`).
    PartialUnknown,
}

#[inline]
const fn same_hw_scheduling(a: TsgSchedulePolicy, b: TsgSchedulePolicy) -> bool {
    (a.interleave as u32) == (b.interleave as u32) && a.timeslice_us == b.timeslice_us
}

/// Pending GSP-RM / bare-metal hardware update popped from `GpuNiceTable`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TsgSyncAction {
    pub gpu_id: u32,
    pub client: u32,
    pub handle: u32,
    pub subdevice_handle: u32,
    pub engine_kind: EngineKind,
    pub prev_applied_policy: Option<TsgSchedulePolicy>,
    pub prev_policy: TsgSchedulePolicy,
    pub prev_preempt_needed: bool,
    pub prev_preempt_owner_policy: Option<TsgSchedulePolicy>,
    pub prev_preempt_ambiguous: bool,
    pub prev_preempt_backoff: u8,
    pub free_pending: bool,
    pub policy: TsgSchedulePolicy,
    pub sched_now: bool,
    pub preempt_now: bool,
    /// When `true`, `CMD_TSG_PREEMPT` must use bounded `bWait = true` to avoid issuing
    /// another nonblocking preempt while a previously timed-out preempt may be in flight.
    pub preempt_wait: bool,
    pub channel_preempt_now: bool,
}

/// Per-PID summary snapshot for `/proc/driver/nvidia/gpu-prio`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PidSummary {
    pub pid: u32,
    pub start_time: u64,
    pub uid: u32,
    pub comm: [u8; 16],
    pub linux_nice: i8,
    pub effective_nice: i8,
    pub has_override: bool,
    pub is_desktop: bool,
    pub policy: TsgSchedulePolicy,
    pub applied_preempt: PreemptionHint,
    pub interleave_fallback: bool,
    pub ambiguous_pid: bool,
    pub gr_tsgs: u16,
    pub ce_tsgs: u16,
    pub other_tsgs: u16,
}

#[derive(Clone, Copy)]
struct DrmMasterSlot {
    active: bool,
    gpu_id: u32,
    pid: u32,
    start_time: u64,
}

impl DrmMasterSlot {
    const fn empty() -> Self {
        Self {
            active: false,
            gpu_id: 0,
            pid: 0,
            start_time: 0,
        }
    }
}

/// Bounded `#![no_std]` tracking table for active GPU processes and their `0xa06c` TSGs.
pub struct GpuNiceTable {
    pids: [PidEntry; MAX_TRACKED_PIDS],
    tsgs: [TsgEntry; MAX_TRACKED_TSGS],
    channels: [ChannelEntry; MAX_TRACKED_CHANNELS],
    drm_masters: [DrmMasterSlot; MAX_DRM_MASTERS],
    custom_desktop_comms: [[u8; 16]; MAX_CUSTOM_DESKTOP_COMMS],
    config: GlobalPolicyConfig,
    next_pid_seq: u64,
    drain_cursor: usize,
}

impl Default for GpuNiceTable {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn zero_comm_buf(dst: &mut [u8; 16]) {
    let mut i = 0usize;
    while i < 16 {
        dst[i] = core::hint::black_box(0);
        i += 1;
    }
}

#[inline]
fn copy_comm_buf(dst: &mut [u8; 16], src: &[u8]) {
    let mut i = 0usize;
    while i < 15 && i < src.len() && src[i] != 0 {
        dst[i] = core::hint::black_box(src[i]);
        i += 1;
    }
    while i < 16 {
        dst[i] = core::hint::black_box(0);
        i += 1;
    }
}

impl GpuNiceTable {
    pub const fn new() -> Self {
        Self {
            pids: [const { PidEntry::empty() }; MAX_TRACKED_PIDS],
            tsgs: [const { TsgEntry::empty() }; MAX_TRACKED_TSGS],
            channels: [const { ChannelEntry::empty() }; MAX_TRACKED_CHANNELS],
            drm_masters: [const { DrmMasterSlot::empty() }; MAX_DRM_MASTERS],
            custom_desktop_comms: [[0u8; 16]; MAX_CUSTOM_DESKTOP_COMMS],
            config: GlobalPolicyConfig::default_enabled(),
            next_pid_seq: 1,
            drain_cursor: 0,
        }
    }

    pub const fn drain_cursor(&self) -> usize {
        self.drain_cursor
    }

    pub fn set_drain_cursor(&mut self, cursor: usize) {
        self.drain_cursor = cursor % MAX_TRACKED_TSGS;
    }

    fn alloc_pid_seq(&mut self) -> u64 {
        let s = self.next_pid_seq;
        self.next_pid_seq = self.next_pid_seq.saturating_add(1);
        s
    }

    pub const fn config(&self) -> GlobalPolicyConfig {
        self.config
    }

    pub fn set_config(&mut self, cfg: GlobalPolicyConfig) {
        if self.config != cfg {
            self.config = cfg;
            self.mark_all_dirty();
        }
    }

    fn is_desktop_comm_name(&self, comm: &[u8]) -> bool {
        if is_builtin_desktop_comm(comm) {
            return true;
        }
        let trimmed = trim_comm(comm);
        if trimmed.is_empty() {
            return false;
        }
        let mut i = 0usize;
        while i < MAX_CUSTOM_DESKTOP_COMMS {
            let entry = trim_comm(&self.custom_desktop_comms[i]);
            if !entry.is_empty() && eq_bytes(trimmed, entry) {
                return true;
            }
            i += 1;
        }
        false
    }

    /// Adds a custom desktop/compositor comm name to the runtime allowlist.
    pub fn add_desktop_comm(&mut self, name: &[u8]) -> bool {
        let trimmed = trim_comm(name);
        if trimmed.is_empty() || trimmed.len() > 15 {
            return false;
        }
        let mut k = 0usize;
        while k < trimmed.len() {
            let b = trimmed[k];
            if b <= 0x20 || b >= 0x7f || b == b',' || b == b'\\' {
                return false;
            }
            k += 1;
        }
        let mut i = 0usize;
        let mut free_idx = None;
        while i < MAX_CUSTOM_DESKTOP_COMMS {
            let cur = trim_comm(&self.custom_desktop_comms[i]);
            if eq_bytes(cur, trimmed) {
                return true;
            }
            if cur.is_empty() && free_idx.is_none() {
                free_idx = Some(i);
            }
            i += 1;
        }
        let Some(slot) = free_idx else {
            return false;
        };
        copy_comm_buf(&mut self.custom_desktop_comms[slot], trimmed);
        self.refresh_desktop_flags();
        self.mark_all_dirty();
        true
    }

    /// Removes a custom desktop/compositor comm name from the runtime allowlist.
    pub fn del_desktop_comm(&mut self, name: &[u8]) -> bool {
        let trimmed = trim_comm(name);
        if trimmed.is_empty() {
            return false;
        }
        let mut removed = false;
        let mut i = 0usize;
        while i < MAX_CUSTOM_DESKTOP_COMMS {
            let cur = trim_comm(&self.custom_desktop_comms[i]);
            if !cur.is_empty() && eq_bytes(cur, trimmed) {
                zero_comm_buf(&mut self.custom_desktop_comms[i]);
                removed = true;
            }
            i += 1;
        }
        if removed {
            self.refresh_desktop_flags();
            self.mark_all_dirty();
        }
        removed
    }

    fn refresh_desktop_flags(&mut self) {
        let mut i = 0usize;
        while i < MAX_TRACKED_PIDS {
            if self.pids[i].pid != 0 {
                let comm = self.pids[i].comm;
                self.pids[i].is_desktop_comm = self.is_desktop_comm_name(&comm);
            }
            i += 1;
        }
    }

    fn count_pid_instances(&self, pid: u32) -> usize {
        if pid == 0 {
            return 0;
        }
        let mut count = 0usize;
        let mut i = 0usize;
        while i < MAX_TRACKED_PIDS {
            if self.pids[i].pid == pid {
                count += 1;
            }
            i += 1;
        }
        count
    }

    fn find_pid_instance_idx(&self, pid: u32, start_time: u64) -> Option<usize> {
        if pid == 0 {
            return None;
        }
        if start_time != 0 {
            let mut i = 0usize;
            while i < MAX_TRACKED_PIDS {
                if self.pids[i].pid == pid && self.pids[i].start_time == start_time {
                    return Some(i);
                }
                i += 1;
            }
            let mut j = 0usize;
            while j < MAX_TRACKED_PIDS {
                if self.pids[j].pid == pid && self.pids[j].start_time == 0 {
                    return Some(j);
                }
                j += 1;
            }
            return None;
        }
        // No-live-task path (`start_time == 0`): accept only when `pid` uniquely
        // identifies one retained instance; reject ambiguous matches across multiple
        // retired instances of the same PID.
        let mut matched = None;
        let mut i = 0usize;
        while i < MAX_TRACKED_PIDS {
            if self.pids[i].pid == pid {
                if matched.is_some() {
                    return None;
                }
                matched = Some(i);
            }
            i += 1;
        }
        matched
    }

    fn clear_pid_slot(&mut self, idx: usize) {
        self.pids[idx].pid = 0;
        self.pids[idx].start_time = 0;
        self.pids[idx].uid = 0;
        self.pids[idx].linux_nice = 0;
        self.pids[idx].has_override = false;
        self.pids[idx].override_nice = 0;
        self.pids[idx].is_desktop_comm = false;
        self.pids[idx].has_desktop_cap = false;
        self.pids[idx].admin_desktop = false;
        self.pids[idx].drm_master = false;
        self.pids[idx].requested_high = false;
        self.pids[idx].active_tsgs = 0;
        self.pids[idx].seq = 0;
        zero_comm_buf(&mut self.pids[idx].comm);
    }

    fn backfill_tsg_start_time(&mut self, pid: u32, start_time: u64) {
        if pid == 0 || start_time == 0 {
            return;
        }
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active && self.tsgs[t].pid == pid && self.tsgs[t].start_time == 0 {
                self.tsgs[t].start_time = start_time;
            }
            t += 1;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn reset_pid_entry(
        &mut self,
        idx: usize,
        pid: u32,
        start_time: u64,
        uid: u32,
        comm: &[u8],
        has_desktop_cap: bool,
        linux_nice: i32,
    ) {
        let seq = self.alloc_pid_seq();
        let clamped_nice = GpuNice::clamp(linux_nice).as_i8();
        let trimmed = trim_comm(comm);
        let is_desktop = self.is_desktop_comm_name(trimmed);
        let is_drm_master = self.is_active_drm_master(pid, start_time);
        let slot = &mut self.pids[idx];
        slot.pid = pid;
        slot.start_time = start_time;
        slot.uid = uid;
        slot.linux_nice = clamped_nice;
        slot.has_override = false;
        slot.override_nice = 0;
        slot.has_desktop_cap = has_desktop_cap;
        slot.admin_desktop = false;
        slot.drm_master = is_drm_master;
        slot.requested_high = false;
        slot.seq = seq;
        copy_comm_buf(&mut slot.comm, trimmed);
        slot.is_desktop_comm = is_desktop;
    }

    fn is_active_drm_master(&self, pid: u32, start_time: u64) -> bool {
        if pid == 0 {
            return false;
        }
        let mut i = 0usize;
        while i < MAX_DRM_MASTERS {
            let s = &self.drm_masters[i];
            if s.active
                && s.pid == pid
                && (s.start_time == 0 || start_time == 0 || s.start_time == start_time)
            {
                return true;
            }
            i += 1;
        }
        false
    }

    fn sync_pid_drm_master_flags(&mut self, pid: u32) -> usize {
        if pid == 0 {
            return 0;
        }
        let mut dirty = 0usize;
        let mut i = 0usize;
        while i < MAX_TRACKED_PIDS {
            if self.pids[i].pid == pid {
                let want = self.is_active_drm_master(pid, self.pids[i].start_time);
                if self.pids[i].drm_master != want {
                    let old_desktop = self.pids[i].is_desktop();
                    self.pids[i].drm_master = want;
                    if self.pids[i].is_desktop() != old_desktop {
                        dirty += self.mark_pid_dirty(i);
                    }
                }
            }
            i += 1;
        }
        dirty
    }

    /// Sets (or clears when `pid == 0`) the active kernel-verified DRM Master for `gpu_id`,
    /// reconciling `drm_master` across affected PIDs (keeping a process boosted if it remains
    /// DRM Master on another GPU) and marking affected TSGs dirty for immediate sync.
    /// Returns the number of TSGs marked dirty.
    pub fn set_drm_master(&mut self, gpu_id: u32, pid: u32, start_time: u64) -> usize {
        let mut existing_idx = None;
        let mut free_idx = None;
        let mut i = 0usize;
        while i < MAX_DRM_MASTERS {
            if self.drm_masters[i].active && self.drm_masters[i].gpu_id == gpu_id {
                existing_idx = Some(i);
                break;
            }
            if !self.drm_masters[i].active && free_idx.is_none() {
                free_idx = Some(i);
            }
            i += 1;
        }
        let prev =
            existing_idx.map(|idx| (self.drm_masters[idx].pid, self.drm_masters[idx].start_time));
        if pid == 0 {
            if let Some(idx) = existing_idx {
                self.drm_masters[idx] = DrmMasterSlot::empty();
            }
        } else {
            self.retire_if_stale_pid(pid, start_time);
            let target = existing_idx.or(free_idx);
            if let Some(idx) = target {
                self.drm_masters[idx] = DrmMasterSlot {
                    active: true,
                    gpu_id,
                    pid,
                    start_time,
                };
            }
        }
        let mut dirty = 0usize;
        if let Some((prev_pid, _)) = prev {
            if prev_pid != 0 {
                dirty += self.sync_pid_drm_master_flags(prev_pid);
            }
        }
        if pid != 0 && prev.is_none_or(|(prev_pid, _)| prev_pid != pid) {
            dirty += self.sync_pid_drm_master_flags(pid);
        } else if pid != 0 {
            // Same PID with possibly updated `start_time` (or backfilled `start_time == 0`).
            dirty += self.sync_pid_drm_master_flags(pid);
        }
        dirty
    }

    fn override_only_pid_count(&self) -> usize {
        let mut n = 0usize;
        let mut i = 0usize;
        while i < MAX_TRACKED_PIDS {
            if self.pids[i].pid != 0 && self.pids[i].active_tsgs == 0 {
                n += 1;
            }
            i += 1;
        }
        n
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_pid_idx(
        &mut self,
        pid: u32,
        start_time: u64,
        uid: u32,
        comm: Option<&[u8]>,
        has_desktop_cap: Option<bool>,
        linux_nice: i32,
        for_active_gpu: bool,
    ) -> Option<usize> {
        if pid == 0 {
            return None;
        }
        if start_time == 0 && self.count_pid_instances(pid) > 1 {
            return None;
        }
        self.retire_if_stale_pid(pid, start_time);
        let clamped_nice = GpuNice::clamp(linux_nice).as_i8();
        if let Some(idx) = self.find_pid_instance_idx(pid, start_time) {
            let old_desktop = self.pids[idx].is_desktop();
            if self.pids[idx].start_time == 0 && start_time != 0 {
                self.pids[idx].start_time = start_time;
                self.backfill_tsg_start_time(pid, start_time);
                self.pids[idx].drm_master = self.is_active_drm_master(pid, start_time);
            }
            let old_nice = self.pids[idx].linux_nice;
            self.pids[idx].uid = uid;
            self.pids[idx].linux_nice = clamped_nice;
            if let Some(cap) = has_desktop_cap {
                self.pids[idx].has_desktop_cap = cap;
            }
            if let Some(c) = comm {
                let trimmed = trim_comm(c);
                if !eq_bytes(trim_comm(&self.pids[idx].comm), trimmed) {
                    copy_comm_buf(&mut self.pids[idx].comm, trimmed);
                    self.pids[idx].is_desktop_comm = self.is_desktop_comm_name(trimmed);
                } else if trimmed.is_empty() && self.pids[idx].is_desktop_comm {
                    self.pids[idx].is_desktop_comm = false;
                }
            }
            if self.pids[idx].active_tsgs > 0
                && (self.pids[idx].linux_nice != old_nice
                    || self.pids[idx].is_desktop() != old_desktop)
            {
                let _ = self.mark_pid_dirty(idx);
            }
            return Some(idx);
        }
        if !for_active_gpu && self.override_only_pid_count() >= MAX_OVERRIDE_ONLY_PIDS {
            return None;
        }
        let mut i = 0usize;
        while i < MAX_TRACKED_PIDS {
            if self.pids[i].pid == 0 {
                self.pids[i].active_tsgs = 0;
                self.reset_pid_entry(
                    i,
                    pid,
                    start_time,
                    uid,
                    comm.unwrap_or(&[]),
                    has_desktop_cap.unwrap_or(false),
                    linux_nice,
                );
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn recompute_pid_tsg_counts(&mut self) {
        let mut p = 0usize;
        while p < MAX_TRACKED_PIDS {
            self.pids[p].active_tsgs = 0;
            p += 1;
        }
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active {
                if let Some(pidx) =
                    self.find_pid_instance_idx(self.tsgs[t].pid, self.tsgs[t].start_time)
                {
                    self.pids[pidx].active_tsgs = self.pids[pidx].active_tsgs.saturating_add(1);
                }
            }
            t += 1;
        }
        let mut p = 0usize;
        while p < MAX_TRACKED_PIDS {
            if self.pids[p].pid != 0
                && self.pids[p].active_tsgs == 0
                && !self.pids[p].has_override
                && !self.pids[p].admin_desktop
            {
                self.clear_pid_slot(p);
            }
            p += 1;
        }
        // Enforce the override-only PID reserve (`MAX_OVERRIDE_ONLY_PIDS`) even when active
        // processes with overrides close their last TSG, evicting the oldest inactive entries
        // so active GPU workloads always keep `MAX_TRACKED_PIDS - MAX_OVERRIDE_ONLY_PIDS` slots.
        while self.override_only_pid_count() > MAX_OVERRIDE_ONLY_PIDS {
            let mut oldest_idx = None;
            let mut oldest_seq = u64::MAX;
            let mut idx = 0usize;
            while idx < MAX_TRACKED_PIDS {
                if self.pids[idx].pid != 0
                    && self.pids[idx].active_tsgs == 0
                    && self.pids[idx].seq <= oldest_seq
                {
                    oldest_seq = self.pids[idx].seq;
                    oldest_idx = Some(idx);
                }
                idx += 1;
            }
            let Some(evict) = oldest_idx else {
                break;
            };
            self.clear_pid_slot(evict);
        }
    }

    fn compute_tsg_policy(&self, pid_entry: &PidEntry, tsg: &TsgEntry) -> TsgSchedulePolicy {
        policy_for(
            i32::from(pid_entry.linux_nice),
            pid_entry.is_desktop(),
            tsg.is_compute_heavy,
            pid_entry.override_val(),
            tsg.engine_kind,
            self.config,
        )
    }

    /// Registers a newly allocated `0xa06c` TSG and returns its initial scheduling policy.
    #[allow(clippy::too_many_arguments)]
    pub fn register_tsg(
        &mut self,
        pid: u32,
        start_time: u64,
        uid: u32,
        comm: &[u8],
        has_desktop_cap: bool,
        linux_nice: i32,
        gpu_id: u32,
        client: u32,
        handle: u32,
        subdevice_handle: u32,
        engine_type: u32,
    ) -> Option<TsgSchedulePolicy> {
        if pid == 0 || client == 0 || handle == 0 {
            return None;
        }
        let pid_idx = self.ensure_pid_idx(
            pid,
            start_time,
            uid,
            Some(comm),
            Some(has_desktop_cap),
            linux_nice,
            true,
        )?;
        let bound_start_time = self.pids[pid_idx].start_time;
        let engine_kind = EngineKind::from_nv2080_engine_type(engine_type);

        let mut target_slot = None;
        let mut i = 0usize;
        while i < MAX_TRACKED_TSGS {
            if self.tsgs[i].active && self.tsgs[i].client == client && self.tsgs[i].handle == handle
            {
                target_slot = Some(i);
                break;
            }
            if !self.tsgs[i].active && target_slot.is_none() {
                target_slot = Some(i);
            }
            i += 1;
        }
        let slot = match target_slot {
            Some(s) => s,
            None => {
                self.recompute_pid_tsg_counts();
                return None;
            }
        };

        let policy = policy_for(
            i32::from(self.pids[pid_idx].linux_nice),
            self.pids[pid_idx].is_desktop(),
            false,
            self.pids[pid_idx].override_val(),
            engine_kind,
            self.config,
        );
        let tsg_slot = &mut self.tsgs[slot];
        tsg_slot.active = true;
        tsg_slot.pid = pid;
        tsg_slot.start_time = bound_start_time;
        tsg_slot.gpu_id = gpu_id;
        tsg_slot.client = client;
        tsg_slot.handle = handle;
        tsg_slot.subdevice_handle = subdevice_handle;
        tsg_slot.engine_type = engine_type;
        tsg_slot.engine_kind = engine_kind;
        tsg_slot.is_compute_heavy = false;
        tsg_slot.needs_sync = true;
        tsg_slot.applied_policy = None;
        tsg_slot.baseline_policy = None;
        tsg_slot.preempt_needed = false;
        tsg_slot.preempt_owner_policy = None;
        tsg_slot.preempt_ambiguous = false;
        tsg_slot.preempt_backoff = 0;
        tsg_slot.free_pending = false;
        tsg_slot.channel_preempt_supported = true;
        tsg_slot.interleave_fallback = false;
        self.recompute_pid_tsg_counts();
        Some(policy)
    }

    /// Sets whether `(client, handle)` supports per-channel `0x2080_1210` mode writes.
    pub fn set_tsg_channel_preempt_supported(&mut self, client: u32, handle: u32, supported: bool) {
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active && self.tsgs[t].client == client && self.tsgs[t].handle == handle
            {
                self.tsgs[t].channel_preempt_supported = supported;
                if let Some(pidx) =
                    self.find_pid_instance_idx(self.tsgs[t].pid, self.tsgs[t].start_time)
                {
                    let _ = self.refresh_tsg_dirty_state(t, pidx);
                }
                return;
            }
            t += 1;
        }
    }

    /// Updates (or clears when `0`) the cached `subdevice_handle` on `(client, handle)`.
    pub fn set_tsg_subdevice(&mut self, client: u32, handle: u32, subdevice_handle: u32) {
        if client == 0 || handle == 0 {
            return;
        }
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active && self.tsgs[t].client == client && self.tsgs[t].handle == handle
            {
                self.tsgs[t].subdevice_handle = subdevice_handle;
                return;
            }
            t += 1;
        }
    }

    /// Returns `(gpu_id, tsg_handle)` for a tracked channel handle, if present.
    pub fn tsg_for_channel(&self, client: u32, channel_handle: u32) -> Option<(u32, u32)> {
        let tsg_handle = self.find_channel_tsg(client, channel_handle)?;
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active
                && self.tsgs[t].client == client
                && self.tsgs[t].handle == tsg_handle
            {
                return Some((self.tsgs[t].gpu_id, tsg_handle));
            }
            t += 1;
        }
        None
    }

    fn record_channel_membership(
        &mut self,
        client: u32,
        gpu: u32,
        tsg_handle: u32,
        channel_handle: u32,
        has_gr_object: bool,
    ) -> bool {
        let mut free_slot = None;
        let mut i = 0usize;
        while i < MAX_TRACKED_CHANNELS {
            if self.channels[i].active
                && self.channels[i].client == client
                && self.channels[i].channel_handle == channel_handle
            {
                self.channels[i].gpu = gpu;
                self.channels[i].tsg_handle = tsg_handle;
                if has_gr_object {
                    self.channels[i].has_gr_object = true;
                }
                return true;
            }
            if !self.channels[i].active && free_slot.is_none() {
                free_slot = Some(i);
            }
            i += 1;
        }
        if let Some(slot) = free_slot {
            self.channels[slot] = ChannelEntry {
                active: true,
                gpu,
                client,
                tsg_handle,
                channel_handle,
                has_gr_object,
                applied_gfx: None,
                applied_compute: None,
                gfx_unknown: false,
                compute_unknown: false,
                preempt_needs_sync: false,
            };
            return true;
        }
        false
    }

    fn find_channel_tsg(&self, client: u32, channel_handle: u32) -> Option<u32> {
        let mut i = 0usize;
        while i < MAX_TRACKED_CHANNELS {
            if self.channels[i].active
                && self.channels[i].client == client
                && self.channels[i].channel_handle == channel_handle
            {
                return Some(self.channels[i].tsg_handle);
            }
            i += 1;
        }
        None
    }

    /// Attaches a channel handle (and optional compute-heavy flag) to a tracked TSG.
    ///
    /// Returns `(subdevice_handle, channel_handle, desired_policy)` without marking the
    /// desired scheduling policy as already applied on the device.
    pub fn attach_channel(
        &mut self,
        client: u32,
        tsg_handle: u32,
        channel_handle: u32,
        is_compute_heavy: bool,
    ) -> Option<(u32, u32, TsgSchedulePolicy)> {
        self.attach_channel_with_gr(
            client,
            tsg_handle,
            channel_handle,
            is_compute_heavy,
            is_compute_heavy,
        )
    }

    /// Attaches a GR/3D/compute object's parent channel to a tracked TSG, marking
    /// `has_gr_object = true` unconditionally while setting `is_compute_heavy` only when
    /// `is_compute_heavy` is `true`.
    pub fn attach_gr_object(
        &mut self,
        client: u32,
        tsg_handle: u32,
        channel_handle: u32,
        is_compute_heavy: bool,
    ) -> Option<(u32, u32, TsgSchedulePolicy)> {
        self.attach_channel_with_gr(client, tsg_handle, channel_handle, true, is_compute_heavy)
    }

    fn attach_channel_with_gr(
        &mut self,
        client: u32,
        tsg_handle: u32,
        channel_handle: u32,
        has_gr_object: bool,
        is_compute_heavy: bool,
    ) -> Option<(u32, u32, TsgSchedulePolicy)> {
        if client == 0 || tsg_handle == 0 || channel_handle == 0 {
            return None;
        }
        let mut i = 0usize;
        while i < MAX_TRACKED_TSGS {
            if self.tsgs[i].active
                && self.tsgs[i].client == client
                && self.tsgs[i].handle == tsg_handle
            {
                if !self.record_channel_membership(
                    client,
                    self.tsgs[i].gpu_id,
                    tsg_handle,
                    channel_handle,
                    has_gr_object,
                ) {
                    return None;
                }
                if is_compute_heavy && !self.tsgs[i].is_compute_heavy {
                    self.tsgs[i].is_compute_heavy = true;
                }
                let desired = if let Some(pidx) =
                    self.find_pid_instance_idx(self.tsgs[i].pid, self.tsgs[i].start_time)
                {
                    self.compute_tsg_policy(&self.pids[pidx], &self.tsgs[i])
                } else {
                    self.tsgs[i]
                        .applied_policy
                        .unwrap_or_else(TsgSchedulePolicy::default_normal)
                };
                if self.tsgs[i].applied_policy != Some(desired)
                    || self.tsg_has_pending_channel_preempt(i, desired)
                {
                    self.tsgs[i].needs_sync = true;
                }
                return Some((self.tsgs[i].subdevice_handle, channel_handle, desired));
            }
            i += 1;
        }
        None
    }

    /// Marks an already-attached channel handle (and its parent TSG) as owning a GR object
    /// (and compute-heavy when `is_compute_heavy` is `true`), returning
    /// `(subdevice_handle, channel_handle, desired_policy)` if tracked.
    pub fn attach_channel_by_handle(
        &mut self,
        client: u32,
        channel_handle: u32,
        is_compute_heavy: bool,
    ) -> Option<(u32, u32, TsgSchedulePolicy)> {
        let tsg_handle = self.find_channel_tsg(client, channel_handle)?;
        self.attach_gr_object(client, tsg_handle, channel_handle, is_compute_heavy)
    }

    /// Collects active channel handles belonging to `(client, tsg_handle)` into `out`.
    pub fn tsg_channels(&self, client: u32, tsg_handle: u32, out: &mut [u32]) -> usize {
        let mut count = 0usize;
        let mut i = 0usize;
        while i < MAX_TRACKED_CHANNELS && count < out.len() {
            if self.channels[i].active
                && self.channels[i].client == client
                && self.channels[i].tsg_handle == tsg_handle
            {
                out[count] = self.channels[i].channel_handle;
                count += 1;
            }
            i += 1;
        }
        count
    }

    /// Collects active channel preemption states belonging to `(client, tsg_handle)` starting at
    /// `start_slot`, returning `(count_written, next_slot)` for bounded pagination.
    pub fn tsg_channel_states_from(
        &self,
        client: u32,
        tsg_handle: u32,
        start_slot: usize,
        out: &mut [ChannelPreemptState],
    ) -> (usize, usize) {
        let mut count = 0usize;
        let mut i = start_slot;
        while i < MAX_TRACKED_CHANNELS && count < out.len() {
            if self.channels[i].active
                && self.channels[i].client == client
                && self.channels[i].tsg_handle == tsg_handle
            {
                out[count] = ChannelPreemptState {
                    channel_handle: self.channels[i].channel_handle,
                    has_gr_object: self.channels[i].has_gr_object,
                    applied_gfx: self.channels[i].applied_gfx,
                    applied_compute: self.channels[i].applied_compute,
                    gfx_unknown: self.channels[i].gfx_unknown,
                    compute_unknown: self.channels[i].compute_unknown,
                    preempt_needs_sync: self.channels[i].preempt_needs_sync,
                };
                count += 1;
            }
            i += 1;
        }
        (count, i)
    }

    /// Collects active channel preemption states belonging to `(client, tsg_handle)` into `out`.
    pub fn tsg_channel_states(
        &self,
        client: u32,
        tsg_handle: u32,
        out: &mut [ChannelPreemptState],
    ) -> usize {
        self.tsg_channel_states_from(client, tsg_handle, 0, out).0
    }

    /// Returns the tracked preemption state for `(client, channel_handle)`.
    pub fn channel_preempt_state(
        &self,
        client: u32,
        channel_handle: u32,
    ) -> Option<ChannelPreemptState> {
        let mut i = 0usize;
        while i < MAX_TRACKED_CHANNELS {
            if self.channels[i].active
                && self.channels[i].client == client
                && self.channels[i].channel_handle == channel_handle
            {
                return Some(ChannelPreemptState {
                    channel_handle: self.channels[i].channel_handle,
                    has_gr_object: self.channels[i].has_gr_object,
                    applied_gfx: self.channels[i].applied_gfx,
                    applied_compute: self.channels[i].applied_compute,
                    gfx_unknown: self.channels[i].gfx_unknown,
                    compute_unknown: self.channels[i].compute_unknown,
                    preempt_needs_sync: self.channels[i].preempt_needs_sync,
                });
            }
            i += 1;
        }
        None
    }

    /// Records the outcome of applying `0x2080_1210` preemption modes to a channel.
    ///
    /// On confirmed rejection (`Rejected`), leaves the corresponding `applied_*` field unchanged
    /// and sets `preempt_needs_sync = true`. On post-publication ambiguity (`Unknown`), marks the
    /// mode unknown (`*_unknown = true`) so the next sync emits the latest desired mode even if
    /// it matches the stale `applied_*` value (including `Wfi`). Marks the parent TSG dirty on any
    /// failure, or refreshes its dirty state on full success.
    pub fn record_channel_preempt_result(
        &mut self,
        client: u32,
        channel_handle: u32,
        gfx_result: Option<ChannelModeWriteResult<GfxPreemptMode>>,
        compute_result: Option<ChannelModeWriteResult<ComputePreemptMode>>,
    ) {
        let mut tsg_handle = 0u32;
        let mut failed = false;
        let mut i = 0usize;
        while i < MAX_TRACKED_CHANNELS {
            if self.channels[i].active
                && self.channels[i].client == client
                && self.channels[i].channel_handle == channel_handle
            {
                tsg_handle = self.channels[i].tsg_handle;
                match gfx_result {
                    Some(ChannelModeWriteResult::Applied(mode)) => {
                        self.channels[i].applied_gfx = Some(mode);
                        self.channels[i].gfx_unknown = false;
                    }
                    Some(ChannelModeWriteResult::Rejected) => failed = true,
                    Some(ChannelModeWriteResult::Unknown) => {
                        self.channels[i].gfx_unknown = true;
                        failed = true;
                    }
                    None => {}
                }
                match compute_result {
                    Some(ChannelModeWriteResult::Applied(mode)) => {
                        self.channels[i].applied_compute = Some(mode);
                        self.channels[i].compute_unknown = false;
                    }
                    Some(ChannelModeWriteResult::Rejected) => failed = true,
                    Some(ChannelModeWriteResult::Unknown) => {
                        self.channels[i].compute_unknown = true;
                        failed = true;
                    }
                    None => {}
                }
                self.channels[i].preempt_needs_sync =
                    failed || self.channels[i].gfx_unknown || self.channels[i].compute_unknown;
                break;
            }
            i += 1;
        }
        if tsg_handle != 0 {
            if failed {
                self.mark_tsg_needs_sync(client, tsg_handle);
            } else {
                let mut t = 0usize;
                while t < MAX_TRACKED_TSGS {
                    if self.tsgs[t].active
                        && self.tsgs[t].client == client
                        && self.tsgs[t].handle == tsg_handle
                    {
                        if let Some(pidx) =
                            self.find_pid_instance_idx(self.tsgs[t].pid, self.tsgs[t].start_time)
                        {
                            let _ = self.refresh_tsg_dirty_state(t, pidx);
                        }
                        break;
                    }
                    t += 1;
                }
            }
        }
    }

    /// Updates a channel's observed preemption modes after a userspace `0x2080_1210` succeeds.
    pub fn observe_channel_preempt_ioctl(
        &mut self,
        client: u32,
        channel_handle: u32,
        gfx: Option<GfxPreemptMode>,
        compute: Option<ComputePreemptMode>,
    ) {
        let mut i = 0usize;
        while i < MAX_TRACKED_CHANNELS {
            if self.channels[i].active
                && self.channels[i].client == client
                && self.channels[i].channel_handle == channel_handle
            {
                self.channels[i].has_gr_object = true;
                if let Some(g) = gfx {
                    self.channels[i].applied_gfx = Some(g);
                    self.channels[i].gfx_unknown = false;
                }
                if let Some(c) = compute {
                    self.channels[i].applied_compute = Some(c);
                    self.channels[i].compute_unknown = false;
                }
                return;
            }
            i += 1;
        }
    }

    /// Marks all active channels of `(client, tsg_handle)` as synced to `policy` (used by
    /// backends that do not issue per-channel `0x2080_1210` controls).
    pub fn mark_tsg_channels_preempt_synced(
        &mut self,
        client: u32,
        tsg_handle: u32,
        gfx: GfxPreemptMode,
        compute: ComputePreemptMode,
    ) {
        let mut i = 0usize;
        while i < MAX_TRACKED_CHANNELS {
            if self.channels[i].active
                && self.channels[i].client == client
                && self.channels[i].tsg_handle == tsg_handle
            {
                self.channels[i].applied_gfx = Some(gfx);
                self.channels[i].applied_compute = Some(compute);
                self.channels[i].gfx_unknown = false;
                self.channels[i].compute_unknown = false;
                self.channels[i].preempt_needs_sync = false;
            }
            i += 1;
        }
    }

    /// Returns `true` when an unprivileged caller (`!CAP_SYS_NICE && !CAP_SYS_ADMIN`) is permitted
    /// to request `HIGH` interleave: `desktop_boost` is enabled, an administrator explicitly marked
    /// the process instance as desktop-trusted (`admin_desktop`), and the caller is not
    /// backgrounded (`effective_nice <= 4`).
    pub fn can_unpriv_high_interleave(&self, pid: u32, start_time: u64) -> bool {
        if !self.config.desktop_boost {
            return false;
        }
        let Some(pidx) = self.find_pid_instance_idx(pid, start_time) else {
            return false;
        };
        if !(self.pids[pidx].admin_desktop || self.pids[pidx].drm_master) {
            return false;
        }
        let eff = policy_for(
            i32::from(self.pids[pidx].linux_nice),
            true,
            false,
            self.pids[pidx].override_val(),
            EngineKind::Graphics,
            self.config,
        )
        .effective_nice
        .as_i32();
        eff <= 4
    }

    /// Evaluates a userspace `SET_INTERLEAVE_LEVEL` (`0xa06c0107` or `0xa06f0109`) request.
    ///
    /// When `desktop_boost` is enabled and the caller is not backgrounded (`effective_nice <= 4`),
    /// a `HIGH` (`2`) request from an admin-trusted desktop process or a `privileged` caller with
    /// `CAP_SYS_NICE`/`CAP_SYS_ADMIN` marks the matching PID instance for desktop scheduling and
    /// queues a full policy sync on all TSGs bound to that process instance. Unprivileged
    /// processes without an explicit admin trust grant cannot self-boost to `HIGH`, and
    /// background jobs (`effective_nice > 4`) remain clamped to `LOW`.
    pub fn evaluate_interleave_request(
        &mut self,
        pid: u32,
        start_time: u64,
        client: u32,
        tsg_or_chan_handle: u32,
        requested_level: InterleaveLevel,
        privileged: bool,
    ) -> InterleaveLevel {
        let resolved_tsg = self.find_channel_tsg(client, tsg_or_chan_handle);
        let mut matched_tsg_idx = None;
        let mut i = 0usize;
        while i < MAX_TRACKED_TSGS {
            if self.tsgs[i].active
                && self.tsgs[i].client == client
                && (self.tsgs[i].handle == tsg_or_chan_handle
                    || resolved_tsg == Some(self.tsgs[i].handle))
            {
                matched_tsg_idx = Some(i);
                break;
            }
            i += 1;
        }

        let Some(pidx) = (if let Some(tidx) = matched_tsg_idx {
            self.find_pid_instance_idx(self.tsgs[tidx].pid, self.tsgs[tidx].start_time)
        } else {
            self.find_pid_instance_idx(pid, start_time)
        }) else {
            return requested_level;
        };

        let caller_matches_instance =
            self.pids[pidx].pid == pid && self.pids[pidx].same_instance(start_time);

        let cur_eff = if let Some(ov) = self.pids[pidx].override_val() {
            ov.as_i32()
        } else if self.config.auto_nice {
            i32::from(self.pids[pidx].linux_nice)
        } else {
            0
        };

        if requested_level == InterleaveLevel::High
            && cur_eff <= 4
            && (privileged
                || (self.config.desktop_boost
                    && (self.pids[pidx].admin_desktop || self.pids[pidx].drm_master)))
        {
            if privileged
                && caller_matches_instance
                && self.config.desktop_boost
                && self.pids[pidx].override_val().is_none()
            {
                if !self.pids[pidx].requested_high {
                    self.pids[pidx].requested_high = true;
                    let _ = self.mark_pid_dirty(pidx);
                }
            }
            if privileged {
                return InterleaveLevel::High;
            }
        }

        if let Some(tidx) = matched_tsg_idx {
            let pol = self.compute_tsg_policy(&self.pids[pidx], &self.tsgs[tidx]);
            if self.tsgs[tidx].applied_policy != Some(pol) {
                self.tsgs[tidx].needs_sync = true;
            }
            pol.interleave
        } else {
            let pol = policy_for(
                i32::from(self.pids[pidx].linux_nice),
                self.pids[pidx].is_desktop(),
                false,
                self.pids[pidx].override_val(),
                EngineKind::Graphics,
                self.config,
            );
            pol.interleave
        }
    }

    /// Invalidates `applied_policy` (`None`) and queues sync for the TSG matching `(client, handle)`
    /// (either a TSG handle or a member channel handle) when a direct interleave control times out,
    /// retaining any higher `attempted_level` in `baseline_policy` so a subsequent sync restoring a
    /// lower level still triggers preemption.
    pub fn invalidate_tsg_by_obj(
        &mut self,
        client: u32,
        tsg_or_chan_handle: u32,
        attempted_level: Option<InterleaveLevel>,
    ) {
        self.invalidate_tsg_attempt(client, tsg_or_chan_handle, |cand| match attempted_level {
            Some(lvl) => {
                cand.interleave = lvl;
                true
            }
            None => false,
        });
    }

    /// Invalidates `applied_policy` (`None`) and queues sync for the TSG matching `(client, handle)`
    /// when a direct `SET_TIMESLICE` (`0xa06c0103`) RPC times out, retaining any larger
    /// `attempted_timeslice_us` in `baseline_policy` for demotion preemption checks.
    pub fn invalidate_tsg_timeslice_by_obj(
        &mut self,
        client: u32,
        tsg_or_chan_handle: u32,
        attempted_timeslice_us: Option<u64>,
    ) {
        self.invalidate_tsg_attempt(
            client,
            tsg_or_chan_handle,
            |cand| match attempted_timeslice_us {
                Some(us) => {
                    cand.timeslice_us = us;
                    true
                }
                None => false,
            },
        );
    }

    /// The shared body of [`Self::invalidate_tsg_by_obj`] and [`Self::invalidate_tsg_timeslice_by_obj`]: on the
    /// first active TSG of `client` named by `tsg_or_chan_handle` (or owning that channel), `attempt` applies the
    /// attempted setting to a copy of the baseline (false: nothing was attempted); a candidate is kept as baseline
    /// through `max_hw_scheduling`, then the applied policy is dropped and a sync queued.
    fn invalidate_tsg_attempt(
        &mut self,
        client: u32,
        tsg_or_chan_handle: u32,
        attempt: impl FnOnce(&mut TsgSchedulePolicy) -> bool,
    ) {
        let resolved_tsg = self.find_channel_tsg(client, tsg_or_chan_handle);
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active
                && self.tsgs[t].client == client
                && (self.tsgs[t].handle == tsg_or_chan_handle
                    || resolved_tsg == Some(self.tsgs[t].handle))
            {
                let base = self.tsgs[t]
                    .baseline_policy
                    .or(self.tsgs[t].applied_policy)
                    .unwrap_or_else(TsgSchedulePolicy::default_normal);
                let mut cand = base;
                if attempt(&mut cand) {
                    self.tsgs[t].baseline_policy = Some(max_hw_scheduling(base, cand));
                }
                self.tsgs[t].applied_policy = None;
                self.tsgs[t].needs_sync = true;
                return;
            }
            t += 1;
        }
    }

    /// Reconciles tracked TSG scheduling state after a direct `SET_INTERLEAVE_LEVEL`
    /// (`0xa06c0107` / `0xa06f0109`) RPC succeeded with `written_level`.
    ///
    /// Automatic `gpu_nice` policy remains authoritative: if the tracked TSG's `applied_policy`
    /// had a different interleave level, updates the confirmed interleave (and demotion baseline)
    /// to `written_level` and refreshes dirty state so `drain` reconciles hardware back to the
    /// authoritative policy.
    pub fn reconcile_direct_interleave_write(
        &mut self,
        client: u32,
        tsg_or_chan_handle: u32,
        written_level: InterleaveLevel,
    ) {
        let resolved_tsg = self.find_channel_tsg(client, tsg_or_chan_handle);
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active
                && self.tsgs[t].client == client
                && (self.tsgs[t].handle == tsg_or_chan_handle
                    || resolved_tsg == Some(self.tsgs[t].handle))
            {
                if let Some(mut applied) = self.tsgs[t].applied_policy {
                    if (applied.interleave as u32) != (written_level as u32) {
                        applied.interleave = written_level;
                        self.tsgs[t].applied_policy = Some(applied);
                        self.tsgs[t].baseline_policy = Some(applied);
                    }
                } else {
                    let base = self.tsgs[t]
                        .baseline_policy
                        .unwrap_or_else(TsgSchedulePolicy::default_normal);
                    let mut cand = base;
                    cand.interleave = written_level;
                    self.tsgs[t].baseline_policy = Some(max_hw_scheduling(base, cand));
                }
                if let Some(pidx) =
                    self.find_pid_instance_idx(self.tsgs[t].pid, self.tsgs[t].start_time)
                {
                    let _ = self.refresh_tsg_dirty_state(t, pidx);
                } else {
                    self.tsgs[t].needs_sync = true;
                }
                return;
            }
            t += 1;
        }
    }

    /// Reconciles tracked TSG scheduling state after a direct `NVA06C_CTRL_CMD_SET_TIMESLICE`
    /// (`0xa06c0103`) RPC succeeded with `written_us`.
    ///
    /// Automatic `gpu_nice` policy remains authoritative: records `written_us` in
    /// `applied_policy` / `baseline_policy` and refreshes dirty state so `drain` restores the
    /// nice-derived timeslice (and preempts when `written_us` exceeded the authoritative slice).
    pub fn reconcile_direct_timeslice_write(
        &mut self,
        client: u32,
        tsg_handle: u32,
        written_us: u64,
    ) {
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active
                && self.tsgs[t].client == client
                && self.tsgs[t].handle == tsg_handle
            {
                if let Some(mut applied) = self.tsgs[t].applied_policy {
                    if applied.timeslice_us != written_us {
                        applied.timeslice_us = written_us;
                        self.tsgs[t].applied_policy = Some(applied);
                        self.tsgs[t].baseline_policy = Some(applied);
                    }
                } else {
                    let base = self.tsgs[t]
                        .baseline_policy
                        .unwrap_or_else(TsgSchedulePolicy::default_normal);
                    let mut cand = base;
                    cand.timeslice_us = written_us;
                    self.tsgs[t].baseline_policy = Some(max_hw_scheduling(base, cand));
                }
                if let Some(pidx) =
                    self.find_pid_instance_idx(self.tsgs[t].pid, self.tsgs[t].start_time)
                {
                    let _ = self.refresh_tsg_dirty_state(t, pidx);
                } else {
                    self.tsgs[t].needs_sync = true;
                }
                return;
            }
            t += 1;
        }
    }

    /// Returns the active preemption hint for a channel (used when intercepting `0x2080_1210`).
    pub fn channel_policy(&self, client: u32, channel_handle: u32) -> Option<TsgSchedulePolicy> {
        let tsg_handle = self.find_channel_tsg(client, channel_handle)?;
        let mut i = 0usize;
        while i < MAX_TRACKED_TSGS {
            if self.tsgs[i].active
                && self.tsgs[i].client == client
                && self.tsgs[i].handle == tsg_handle
            {
                if let Some(pidx) =
                    self.find_pid_instance_idx(self.tsgs[i].pid, self.tsgs[i].start_time)
                {
                    return Some(self.compute_tsg_policy(&self.pids[pidx], &self.tsgs[i]));
                }
                return Some(
                    self.tsgs[i]
                        .applied_policy
                        .unwrap_or_else(TsgSchedulePolicy::default_normal),
                );
            }
            i += 1;
        }
        None
    }

    /// Removes a single channel membership on channel free.
    pub fn remove_channel(&mut self, client: u32, channel_handle: u32) {
        if client == 0 || channel_handle == 0 {
            return;
        }
        let mut i = 0usize;
        while i < MAX_TRACKED_CHANNELS {
            if self.channels[i].active
                && self.channels[i].client == client
                && self.channels[i].channel_handle == channel_handle
            {
                self.channels[i] = ChannelEntry::empty();
            }
            i += 1;
        }
    }

    /// Clears a freed subdevice handle cached on any active TSGs of `client`.
    pub fn clear_subdevice(&mut self, client: u32, subdevice_handle: u32) {
        if client == 0 || subdevice_handle == 0 {
            return;
        }
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active
                && self.tsgs[t].client == client
                && self.tsgs[t].subdevice_handle == subdevice_handle
            {
                self.tsgs[t].subdevice_handle = 0;
            }
            t += 1;
        }
    }

    /// Removes a freed TSG, channel, or subdevice object from tracking.
    pub fn remove_object(&mut self, client: u32, object_handle: u32) {
        self.remove_tsg(client, object_handle);
        self.remove_channel(client, object_handle);
        self.clear_subdevice(client, object_handle);
    }

    /// Removes a single TSG on `0x29` free (along with all channels attached to it).
    pub fn remove_tsg(&mut self, client: u32, handle: u32) {
        let mut changed = false;
        let mut i = 0usize;
        while i < MAX_TRACKED_TSGS {
            if self.tsgs[i].active && self.tsgs[i].client == client && self.tsgs[i].handle == handle
            {
                self.tsgs[i] = TsgEntry::empty();
                changed = true;
            }
            i += 1;
        }
        if changed {
            let mut c = 0usize;
            while c < MAX_TRACKED_CHANNELS {
                if self.channels[c].active
                    && self.channels[c].client == client
                    && self.channels[c].tsg_handle == handle
                {
                    self.channels[c] = ChannelEntry::empty();
                }
                c += 1;
            }
            self.recompute_pid_tsg_counts();
        }
    }

    /// Removes all TSGs and channels belonging to `client`.
    ///
    /// Kept for the callers that have no GPU authorization to narrow by; the free path uses
    /// [`Self::remove_client_scoped`] instead.
    pub fn remove_client(&mut self, client: u32) {
        self.remove_client_scoped(client, None);
    }

    /// Removes the TSGs and channels of `client` that belong to one of `authorized`.
    ///
    /// A client handle is a per-file name, not an identity: after a refused firmware free the same
    /// number can already belong to another session on another GPU, whose records must survive the
    /// retry.  `None` keeps the historical behaviour and matches every GPU that tracks the number.
    pub fn remove_client_scoped(&mut self, client: u32, authorized: Option<&[u32]>) {
        if client == 0 {
            return;
        }
        let mut changed = false;
        let mut i = 0usize;
        while i < MAX_TRACKED_TSGS {
            if self.tsgs[i].active
                && self.tsgs[i].client == client
                && Self::gpu_is_authorized(authorized, self.tsgs[i].gpu_id)
            {
                self.tsgs[i] = TsgEntry::empty();
                changed = true;
            }
            i += 1;
        }
        let mut c = 0usize;
        while c < MAX_TRACKED_CHANNELS {
            if self.channels[c].active
                && self.channels[c].client == client
                && Self::gpu_is_authorized(authorized, self.channels[c].gpu)
            {
                self.channels[c] = ChannelEntry::empty();
            }
            c += 1;
        }
        if changed {
            self.recompute_pid_tsg_counts();
        }
    }

    fn gpu_is_authorized(authorized: Option<&[u32]>, gpu: u32) -> bool {
        match authorized {
            None => true,
            Some(list) => list.contains(&gpu),
        }
    }

    /// Removes any TSG/channel of `client` that is no longer present according to `is_live`.
    pub fn prune_client_tsgs(&mut self, client: u32, mut is_live: impl FnMut(u32) -> bool) {
        if client == 0 {
            return;
        }
        let mut changed = false;
        let mut i = 0usize;
        while i < MAX_TRACKED_TSGS {
            if self.tsgs[i].active && self.tsgs[i].client == client && !is_live(self.tsgs[i].handle)
            {
                let handle = self.tsgs[i].handle;
                self.tsgs[i] = TsgEntry::empty();
                let mut c = 0usize;
                while c < MAX_TRACKED_CHANNELS {
                    if self.channels[c].active
                        && self.channels[c].client == client
                        && self.channels[c].tsg_handle == handle
                    {
                        self.channels[c] = ChannelEntry::empty();
                    }
                    c += 1;
                }
                changed = true;
            }
            i += 1;
        }
        let mut c = 0usize;
        while c < MAX_TRACKED_CHANNELS {
            if self.channels[c].active
                && self.channels[c].client == client
                && !is_live(self.channels[c].channel_handle)
            {
                self.channels[c] = ChannelEntry::empty();
            }
            c += 1;
        }
        if changed {
            self.recompute_pid_tsg_counts();
        }
    }

    /// Removes all TSGs and channels belonging to `gpu_id` while preserving DRM master
    /// ownership (used across temporary GSP teardown such as suspend/resume).
    pub fn clear_gpu_scheduling(&mut self, gpu_id: u32) {
        let mut changed = false;
        let mut i = 0usize;
        while i < MAX_TRACKED_TSGS {
            if self.tsgs[i].active && self.tsgs[i].gpu_id == gpu_id {
                let c_id = self.tsgs[i].client;
                let h_id = self.tsgs[i].handle;
                self.tsgs[i] = TsgEntry::empty();
                let mut c = 0usize;
                while c < MAX_TRACKED_CHANNELS {
                    if self.channels[c].active
                        && self.channels[c].client == c_id
                        && self.channels[c].tsg_handle == h_id
                    {
                        self.channels[c] = ChannelEntry::empty();
                    }
                    c += 1;
                }
                changed = true;
            }
            i += 1;
        }
        if changed {
            self.recompute_pid_tsg_counts();
        }
    }

    /// Removes all TSGs belonging to `gpu_id` and clears its DRM master ownership record
    /// (used for physical GPU removal / full detach).
    pub fn remove_gpu(&mut self, gpu_id: u32) {
        self.clear_gpu_scheduling(gpu_id);
        let _ = self.set_drm_master(gpu_id, 0, 0);
    }

    fn revoke_dead_instance_cap(&mut self, idx: usize) {
        if self.pids[idx].has_desktop_cap || self.pids[idx].drm_master {
            let old_desktop = self.pids[idx].is_desktop();
            self.pids[idx].has_desktop_cap = false;
            self.pids[idx].drm_master = false;
            if self.pids[idx].is_desktop() != old_desktop {
                let _ = self.mark_pid_dirty(idx);
            }
        }
    }

    /// Retires any PID entry for `pid` that has no active TSGs, or revokes capability-based
    /// desktop priority while keeping identity binding and explicit admin grants when active
    /// TSGs outlive the exited process instance.
    pub fn retire_dead_pid(&mut self, pid: u32) {
        if pid == 0 {
            return;
        }
        let mut m = 0usize;
        while m < MAX_DRM_MASTERS {
            if self.drm_masters[m].active && self.drm_masters[m].pid == pid {
                self.drm_masters[m] = DrmMasterSlot::empty();
            }
            m += 1;
        }
        let mut i = 0usize;
        while i < MAX_TRACKED_PIDS {
            if self.pids[i].pid == pid {
                if self.pids[i].active_tsgs == 0 {
                    self.clear_pid_slot(i);
                } else {
                    self.revoke_dead_instance_cap(i);
                }
            }
            i += 1;
        }
    }

    /// Retires any PID entry for `pid` with a different `start_time` and no active TSGs
    /// (PID reuse after exit). Entries that still have `active_tsgs > 0` keep their original
    /// process-instance binding and explicit admin grants, while revoking cached capability-based
    /// desktop priority and queuing any resulting demotion.
    pub fn retire_if_stale_pid(&mut self, pid: u32, live_start_time: u64) {
        if pid == 0 {
            return;
        }
        if live_start_time != 0 {
            let mut m = 0usize;
            while m < MAX_DRM_MASTERS {
                if self.drm_masters[m].active
                    && self.drm_masters[m].pid == pid
                    && self.drm_masters[m].start_time != 0
                    && self.drm_masters[m].start_time != live_start_time
                {
                    self.drm_masters[m] = DrmMasterSlot::empty();
                }
                m += 1;
            }
        }
        let mut i = 0usize;
        while i < MAX_TRACKED_PIDS {
            if self.pids[i].pid == pid && !self.pids[i].same_instance(live_start_time) {
                if self.pids[i].active_tsgs == 0 {
                    self.clear_pid_slot(i);
                } else {
                    self.revoke_dead_instance_cap(i);
                }
            }
            i += 1;
        }
    }

    /// Updates a tracked PID instance's observed Linux `nice` value (e.g. after `renice(1)` /
    /// `setpriority(2)`), optionally refreshing `uid`, `comm`, and `has_desktop_cap`.
    /// Returns the number of TSGs whose effective scheduling policy changed and now need sync.
    pub fn update_linux_nice_with_sample(
        &mut self,
        pid: u32,
        start_time: u64,
        uid: Option<u32>,
        linux_nice: i32,
        comm: Option<&[u8]>,
        has_desktop_cap: Option<bool>,
    ) -> usize {
        self.retire_if_stale_pid(pid, start_time);
        let Some(pidx) = self.find_pid_instance_idx(pid, start_time) else {
            return 0;
        };
        let old_desktop = self.pids[pidx].is_desktop();
        if self.pids[pidx].start_time == 0 && start_time != 0 {
            self.pids[pidx].start_time = start_time;
            self.backfill_tsg_start_time(pid, start_time);
            self.pids[pidx].drm_master = self.is_active_drm_master(pid, start_time);
        }
        if let Some(u) = uid {
            self.pids[pidx].uid = u;
        }
        let clamped = GpuNice::clamp(linux_nice).as_i8();
        let mut meta_changed = self.pids[pidx].linux_nice != clamped;
        self.pids[pidx].linux_nice = clamped;
        if let Some(cap) = has_desktop_cap {
            if self.pids[pidx].has_desktop_cap != cap {
                self.pids[pidx].has_desktop_cap = cap;
            }
        }
        if let Some(c) = comm {
            let trimmed = trim_comm(c);
            if !eq_bytes(trim_comm(&self.pids[pidx].comm), trimmed) {
                copy_comm_buf(&mut self.pids[pidx].comm, trimmed);
                self.pids[pidx].is_desktop_comm = self.is_desktop_comm_name(trimmed);
                meta_changed = true;
            } else if trimmed.is_empty() && self.pids[pidx].is_desktop_comm {
                self.pids[pidx].is_desktop_comm = false;
                meta_changed = true;
            }
        }
        if self.pids[pidx].is_desktop() != old_desktop {
            meta_changed = true;
        }
        if !meta_changed {
            return 0;
        }
        self.mark_pid_dirty(pidx)
    }

    /// Updates a tracked PID instance's observed Linux `nice` value, optionally refreshing `uid`.
    pub fn update_linux_nice_with_uid(
        &mut self,
        pid: u32,
        start_time: u64,
        uid: Option<u32>,
        linux_nice: i32,
        comm: Option<&[u8]>,
    ) -> usize {
        self.update_linux_nice_with_sample(pid, start_time, uid, linux_nice, comm, None)
    }

    /// Updates a tracked PID's observed Linux `nice` value (e.g. after `renice(1)` / `setpriority(2)`).
    /// Returns the number of TSGs whose effective scheduling policy changed and now need sync.
    pub fn update_linux_nice(
        &mut self,
        pid: u32,
        start_time: u64,
        linux_nice: i32,
        comm: Option<&[u8]>,
    ) -> usize {
        self.update_linux_nice_with_sample(pid, start_time, None, linux_nice, comm, None)
    }

    /// Sets or clears (`ov == None` -> `auto`) an explicit GPU-only nice override or admin
    /// desktop-trust grant for `(pid, start_time)`. Preserves cached `comm` when `comm == None`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_override_with_sample(
        &mut self,
        pid: u32,
        start_time: u64,
        uid: u32,
        comm: Option<&[u8]>,
        has_desktop_cap: Option<bool>,
        linux_nice: i32,
        ov: Option<GpuNice>,
        admin_desktop: Option<bool>,
    ) -> Result<usize, i32> {
        self.retire_if_stale_pid(pid, start_time);
        let pidx = match self.find_pid_instance_idx(pid, start_time) {
            Some(idx) => {
                if self.pids[idx].start_time == 0 && start_time != 0 {
                    self.pids[idx].start_time = start_time;
                    self.backfill_tsg_start_time(pid, start_time);
                }
                self.pids[idx].uid = uid;
                self.pids[idx].linux_nice = GpuNice::clamp(linux_nice).as_i8();
                if let Some(cap) = has_desktop_cap {
                    self.pids[idx].has_desktop_cap = cap;
                }
                if let Some(c) = comm {
                    let trimmed = trim_comm(c);
                    if !eq_bytes(trim_comm(&self.pids[idx].comm), trimmed) {
                        copy_comm_buf(&mut self.pids[idx].comm, trimmed);
                        self.pids[idx].is_desktop_comm = self.is_desktop_comm_name(trimmed);
                    } else if trimmed.is_empty() && self.pids[idx].is_desktop_comm {
                        self.pids[idx].is_desktop_comm = false;
                    }
                }
                idx
            }
            None => {
                if start_time == 0 && self.count_pid_instances(pid) > 1 {
                    return Err(-3); // -ESRCH: ambiguous retired PID instances
                }
                if ov.is_none() && admin_desktop != Some(true) {
                    return Ok(0);
                }
                self.ensure_pid_idx(
                    pid,
                    start_time,
                    uid,
                    comm,
                    has_desktop_cap,
                    linux_nice,
                    false,
                )
                .ok_or(-12)? // -ENOMEM / table full
            }
        };

        match ov {
            Some(v) => {
                self.pids[pidx].has_override = true;
                self.pids[pidx].override_nice = v.as_i8();
            }
            None => {
                self.pids[pidx].has_override = false;
                self.pids[pidx].override_nice = 0;
            }
        }
        if let Some(adm) = admin_desktop {
            self.pids[pidx].admin_desktop = adm;
        }
        if ov.is_some() || admin_desktop == Some(true) {
            self.pids[pidx].seq = self.alloc_pid_seq();
        }
        let dirty = self.mark_pid_dirty(pidx);
        self.recompute_pid_tsg_counts();
        Ok(dirty)
    }

    /// Sets or clears (`ov == None` -> `auto`) an explicit GPU-only nice override for `pid`.
    /// Returns the number of TSGs marked dirty for hardware sync.
    pub fn set_override(
        &mut self,
        pid: u32,
        start_time: u64,
        uid: u32,
        comm: &[u8],
        linux_nice: i32,
        ov: Option<GpuNice>,
    ) -> Result<usize, i32> {
        self.set_override_with_sample(
            pid,
            start_time,
            uid,
            Some(comm),
            None,
            linux_nice,
            ov,
            ov.is_none().then_some(false),
        )
    }

    fn tsg_has_pending_channel_preempt(&self, tsg_idx: usize, desired: TsgSchedulePolicy) -> bool {
        let tsg = &self.tsgs[tsg_idx];
        if !tsg.channel_preempt_supported {
            return false;
        }
        let mut c = 0usize;
        while c < MAX_TRACKED_CHANNELS {
            let ch = &self.channels[c];
            if ch.active && ch.client == tsg.client && ch.tsg_handle == tsg.handle {
                if ch.preempt_needs_sync || ch.gfx_unknown || ch.compute_unknown {
                    return true;
                }
                if tsg.engine_kind == EngineKind::Graphics || ch.has_gr_object {
                    if needs_gfx_preempt_write(ch.applied_gfx, desired.gfx_preempt_mode)
                        || needs_compute_preempt_write(
                            ch.applied_compute,
                            desired.compute_preempt_mode,
                        )
                    {
                        return true;
                    }
                }
            }
            c += 1;
        }
        false
    }

    fn refresh_tsg_dirty_state(&mut self, t: usize, pidx: usize) -> bool {
        let new_pol = self.compute_tsg_policy(&self.pids[pidx], &self.tsgs[t]);
        let sched_pending = self.tsgs[t].applied_policy != Some(new_pol);
        let chan_pending = self.tsg_has_pending_channel_preempt(t, new_pol);
        let preempt_pending = self.tsgs[t].preempt_needed && self.tsgs[t].preempt_backoff == 0;
        let dirty = sched_pending || preempt_pending || chan_pending || self.tsgs[t].free_pending;
        self.tsgs[t].needs_sync = dirty;
        dirty
    }

    fn mark_pid_dirty(&mut self, pidx: usize) -> usize {
        let pid = self.pids[pidx].pid;
        if pid == 0 {
            return 0;
        }
        let mut count = 0usize;
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active
                && self.tsgs[t].pid == pid
                && self.pids[pidx].same_instance(self.tsgs[t].start_time)
                && self.refresh_tsg_dirty_state(t, pidx)
            {
                count += 1;
            }
            t += 1;
        }
        count
    }

    /// Marks all active TSGs whose computed policy differs from `applied_policy` (or that have
    /// pending preemption / channel-mode work) as needing sync.
    pub fn mark_all_dirty(&mut self) -> usize {
        let mut count = 0usize;
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active {
                if let Some(pidx) =
                    self.find_pid_instance_idx(self.tsgs[t].pid, self.tsgs[t].start_time)
                {
                    if self.refresh_tsg_dirty_state(t, pidx) {
                        count += 1;
                    }
                }
            }
            t += 1;
        }
        count
    }

    fn try_pop_sync_slot(
        &mut self,
        t: usize,
        allow_gpu: &mut impl FnMut(u32) -> bool,
    ) -> Option<TsgSyncAction> {
        if !(self.tsgs[t].active && self.tsgs[t].needs_sync && allow_gpu(self.tsgs[t].gpu_id)) {
            return None;
        }
        let Some(pidx) = self.find_pid_instance_idx(self.tsgs[t].pid, self.tsgs[t].start_time)
        else {
            self.tsgs[t].needs_sync = false;
            return None;
        };
        let prev_applied_policy = self.tsgs[t].applied_policy;
        let prev_policy = self.tsgs[t]
            .baseline_policy
            .or(prev_applied_policy)
            .unwrap_or_else(TsgSchedulePolicy::default_normal);
        let prev_preempt_needed = self.tsgs[t].preempt_needed;
        let prev_preempt_owner_policy = self.tsgs[t].preempt_owner_policy;
        let prev_preempt_ambiguous = self.tsgs[t].preempt_ambiguous;
        let prev_preempt_backoff = self.tsgs[t].preempt_backoff;
        let free_pending = self.tsgs[t].free_pending;
        let preempt_backoff_active = prev_preempt_backoff > 0;
        let policy = self.compute_tsg_policy(&self.pids[pidx], &self.tsgs[t]);
        let sched_now = match prev_applied_policy {
            Some(prev) => !same_hw_scheduling(prev, policy),
            None => true,
        };
        let new_demotion = sched_now && transition_needs_preempt(prev_policy, policy);
        let pending_still_applies = prev_preempt_needed
            && prev_preempt_owner_policy.is_none_or(|owner| {
                same_hw_scheduling(owner, policy) || transition_needs_preempt(owner, policy)
            });
        let want_preempt = new_demotion || pending_still_applies;
        let next_preempt_owner = if !want_preempt {
            None
        } else if new_demotion {
            Some(policy)
        } else if let Some(owner) = prev_preempt_owner_policy {
            if transition_needs_preempt(owner, policy) {
                Some(policy)
            } else {
                Some(owner)
            }
        } else {
            Some(policy)
        };
        let preempt_now = want_preempt && !preempt_backoff_active;
        let preempt_wait = preempt_now && prev_preempt_ambiguous;
        let channel_preempt_now = self.tsg_has_pending_channel_preempt(t, policy);
        let policy_changed = prev_applied_policy != Some(policy);
        if !free_pending && !sched_now && !preempt_now && !channel_preempt_now {
            if policy_changed {
                self.tsgs[t].applied_policy = Some(policy);
                self.tsgs[t].baseline_policy = Some(policy);
            }
            self.tsgs[t].needs_sync = false;
            self.tsgs[t].preempt_needed = want_preempt;
            self.tsgs[t].preempt_owner_policy = next_preempt_owner;
            return None;
        }
        self.tsgs[t].needs_sync = false;
        self.tsgs[t].applied_policy = Some(policy);
        self.tsgs[t].baseline_policy = Some(policy);
        self.tsgs[t].preempt_needed = want_preempt && preempt_backoff_active;
        self.tsgs[t].preempt_owner_policy = if want_preempt {
            next_preempt_owner
        } else {
            None
        };
        Some(TsgSyncAction {
            gpu_id: self.tsgs[t].gpu_id,
            client: self.tsgs[t].client,
            handle: self.tsgs[t].handle,
            subdevice_handle: self.tsgs[t].subdevice_handle,
            engine_kind: self.tsgs[t].engine_kind,
            prev_applied_policy,
            prev_policy,
            prev_preempt_needed,
            prev_preempt_owner_policy,
            prev_preempt_ambiguous,
            prev_preempt_backoff,
            free_pending,
            policy,
            sched_now,
            preempt_now,
            preempt_wait,
            channel_preempt_now,
        })
    }

    /// Pops the next TSG needing hardware/GSP-RM synchronization starting at slot `start`
    /// for a GPU satisfying `allow_gpu`.
    pub fn pop_next_sync_from_matching(
        &mut self,
        start: usize,
        mut allow_gpu: impl FnMut(u32) -> bool,
    ) -> Option<(usize, TsgSyncAction)> {
        let mut t = start;
        while t < MAX_TRACKED_TSGS {
            if let Some(action) = self.try_pop_sync_slot(t, &mut allow_gpu) {
                return Some((t, action));
            }
            t += 1;
        }
        None
    }

    /// Circularly pops the next TSG needing hardware/GSP-RM synchronization using `(cursor, remaining)`,
    /// wrapping modulo `MAX_TRACKED_TSGS` so a single pass scans each slot at most once even when
    /// rotated past an earlier timed-out TSG.
    pub fn pop_next_sync_circular(
        &mut self,
        cursor: &mut usize,
        remaining: &mut usize,
        mut allow_gpu: impl FnMut(u32) -> bool,
    ) -> Option<(usize, TsgSyncAction)> {
        while *remaining > 0 {
            let t = *cursor % MAX_TRACKED_TSGS;
            *cursor = (t + 1) % MAX_TRACKED_TSGS;
            *remaining -= 1;
            if let Some(action) = self.try_pop_sync_slot(t, &mut allow_gpu) {
                return Some((t, action));
            }
        }
        None
    }

    /// Advances periodic backoff timers for TSGs whose `CMD_TSG_PREEMPT` timed out ambiguously.
    /// Once a TSG's backoff expires, marks it dirty so the next drain runs a bounded `bWait = true`
    /// completion preempt.
    pub fn tick_preempt_backoffs(&mut self) {
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active && self.tsgs[t].preempt_backoff > 0 {
                self.tsgs[t].preempt_backoff -= 1;
                if self.tsgs[t].preempt_backoff == 0 && self.tsgs[t].preempt_needed {
                    self.tsgs[t].needs_sync = true;
                }
            }
            t += 1;
        }
    }

    /// Pops the next TSG needing hardware/GSP-RM synchronization starting at slot `start`.
    pub fn pop_next_sync_from(&mut self, start: usize) -> Option<(usize, TsgSyncAction)> {
        self.pop_next_sync_from_matching(start, |_| true)
    }

    /// Pops the next TSG needing hardware/GSP-RM synchronization and optimistically advances
    /// `applied_policy`.
    pub fn pop_next_sync(&mut self) -> Option<TsgSyncAction> {
        self.pop_next_sync_from(0).map(|(_, action)| action)
    }

    /// Confirms that a TSG's scheduling policy was successfully applied (e.g. at allocation time),
    /// recording whether runlist capacity forced an unweighted uniform interleave fallback.
    pub fn confirm_tsg_applied_with_fallback(
        &mut self,
        client: u32,
        handle: u32,
        policy: TsgSchedulePolicy,
        interleave_fallback: bool,
    ) {
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active && self.tsgs[t].client == client && self.tsgs[t].handle == handle
            {
                self.tsgs[t].applied_policy = Some(policy);
                self.tsgs[t].baseline_policy = Some(policy);
                self.tsgs[t].interleave_fallback = interleave_fallback;
                if let Some(pidx) =
                    self.find_pid_instance_idx(self.tsgs[t].pid, self.tsgs[t].start_time)
                {
                    let _ = self.refresh_tsg_dirty_state(t, pidx);
                } else {
                    self.tsgs[t].needs_sync = false;
                }
                return;
            }
            t += 1;
        }
    }

    /// Confirms that a TSG's scheduling policy was successfully applied (e.g. at allocation time).
    pub fn confirm_tsg_applied(&mut self, client: u32, handle: u32, policy: TsgSchedulePolicy) {
        self.confirm_tsg_applied_with_fallback(client, handle, policy, false);
    }

    /// Refreshes the `interleave_fallback` flag on active TSGs from live runlist state so a later
    /// rebuild that fits weighted interleave clears stale fallback reporting.
    pub fn sync_interleave_fallbacks(
        &mut self,
        mut is_fallback: impl FnMut(u32, u32, u32) -> bool,
    ) {
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active {
                self.tsgs[t].interleave_fallback = is_fallback(
                    self.tsgs[t].client,
                    self.tsgs[t].handle,
                    self.tsgs[t].gpu_id,
                );
            }
            t += 1;
        }
    }

    /// Finalizes a popped [`TsgSyncAction`] with independent scheduling, preemption, and channel
    /// preemption-mode outcomes.
    ///
    /// - [`SchedSyncOutcome::UnchangedFailed`]: hardware scheduling was not mutated, so
    ///   `applied_policy` is restored to `action.prev_applied_policy` and sync is requeued.
    /// - [`SchedSyncOutcome::PartialUnknown`]: a partial GSP write or post-publish timeout left
    ///   hardware state unconfirmed, so `applied_policy` is cleared to `None` and sync is requeued.
    /// - [`SchedSyncOutcome::Applied`] / [`SchedSyncOutcome::AppliedUnweightedFallback`]: keeps
    ///   `applied_policy` as `Some(action.policy)`, updates `interleave_fallback`, and handles
    ///   `preempt_outcome` (`Rejected` requeues immediately, `AmbiguousTimeout` backs off before
    ///   retrying with `bWait = true`), and requeues if `!channels_ok`.
    pub fn finish_tsg_sync_result(
        &mut self,
        action: &TsgSyncAction,
        sched_outcome: SchedSyncOutcome,
        preempt_outcome: PreemptSyncOutcome,
        channels_ok: bool,
    ) {
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active
                && self.tsgs[t].client == action.client
                && self.tsgs[t].handle == action.handle
            {
                match sched_outcome {
                    SchedSyncOutcome::Applied | SchedSyncOutcome::AppliedUnweightedFallback => {
                        self.tsgs[t].interleave_fallback =
                            sched_outcome == SchedSyncOutcome::AppliedUnweightedFallback;
                        self.tsgs[t].baseline_policy = Some(action.policy);
                        if action.preempt_now {
                            match preempt_outcome {
                                PreemptSyncOutcome::Applied => {
                                    self.tsgs[t].preempt_needed = false;
                                    self.tsgs[t].preempt_owner_policy = None;
                                    self.tsgs[t].preempt_ambiguous = false;
                                    self.tsgs[t].preempt_backoff = 0;
                                }
                                PreemptSyncOutcome::Rejected => {
                                    self.tsgs[t].preempt_needed = true;
                                    if self.tsgs[t].preempt_owner_policy.is_none() {
                                        self.tsgs[t].preempt_owner_policy = Some(action.policy);
                                    }
                                    self.tsgs[t].preempt_ambiguous = action.prev_preempt_ambiguous;
                                    self.tsgs[t].preempt_backoff = 0;
                                    self.tsgs[t].needs_sync = true;
                                }
                                PreemptSyncOutcome::AmbiguousTimeout => {
                                    self.tsgs[t].preempt_needed = true;
                                    if self.tsgs[t].preempt_owner_policy.is_none() {
                                        self.tsgs[t].preempt_owner_policy = Some(action.policy);
                                    }
                                    self.tsgs[t].preempt_ambiguous = true;
                                    self.tsgs[t].preempt_backoff = PREEMPT_AMBIGUOUS_BACKOFF;
                                }
                            }
                        } else if !self.tsgs[t].preempt_needed {
                            self.tsgs[t].preempt_owner_policy = None;
                        }
                    }
                    SchedSyncOutcome::UnchangedFailed => {
                        self.tsgs[t].applied_policy = action.prev_applied_policy;
                        self.tsgs[t].baseline_policy = Some(action.prev_policy);
                        self.tsgs[t].preempt_needed = action.prev_preempt_needed;
                        self.tsgs[t].preempt_owner_policy = action.prev_preempt_owner_policy;
                        self.tsgs[t].preempt_ambiguous = action.prev_preempt_ambiguous;
                        self.tsgs[t].preempt_backoff = action.prev_preempt_backoff;
                        self.tsgs[t].needs_sync = true;
                    }
                    SchedSyncOutcome::PartialUnknown => {
                        self.tsgs[t].applied_policy = None;
                        self.tsgs[t].baseline_policy =
                            Some(max_hw_scheduling(action.prev_policy, action.policy));
                        self.tsgs[t].interleave_fallback = false;
                        self.tsgs[t].preempt_needed = action.prev_preempt_needed;
                        self.tsgs[t].preempt_owner_policy = action.prev_preempt_owner_policy;
                        self.tsgs[t].preempt_ambiguous = action.prev_preempt_ambiguous;
                        self.tsgs[t].preempt_backoff = action.prev_preempt_backoff;
                        self.tsgs[t].needs_sync = true;
                    }
                }
                if !channels_ok || self.tsgs[t].free_pending {
                    self.tsgs[t].needs_sync = true;
                }
                return;
            }
            t += 1;
        }
    }

    /// Convenience wrapper over [`Self::finish_tsg_sync_result`] for boolean preemption status.
    pub fn finish_tsg_sync_outcome(
        &mut self,
        action: &TsgSyncAction,
        sched_outcome: SchedSyncOutcome,
        preempt_ok: bool,
        channels_ok: bool,
    ) {
        let preempt_outcome = if preempt_ok {
            PreemptSyncOutcome::Applied
        } else {
            PreemptSyncOutcome::Rejected
        };
        self.finish_tsg_sync_result(action, sched_outcome, preempt_outcome, channels_ok);
    }

    /// Convenience wrapper over [`Self::finish_tsg_sync_outcome`] for boolean scheduling status.
    pub fn finish_tsg_sync(
        &mut self,
        action: &TsgSyncAction,
        sched_ok: bool,
        preempt_ok: bool,
        channels_ok: bool,
    ) {
        let outcome = if sched_ok {
            SchedSyncOutcome::Applied
        } else {
            SchedSyncOutcome::UnchangedFailed
        };
        self.finish_tsg_sync_outcome(action, outcome, preempt_ok, channels_ok);
    }

    /// Restores `applied_policy` to `prev_applied_policy` and marks the TSG dirty for retry.
    pub fn requeue_failed_sync(
        &mut self,
        client: u32,
        handle: u32,
        prev_applied_policy: Option<TsgSchedulePolicy>,
    ) {
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active && self.tsgs[t].client == client && self.tsgs[t].handle == handle
            {
                self.tsgs[t].applied_policy = prev_applied_policy;
                self.tsgs[t].needs_sync = true;
                return;
            }
            t += 1;
        }
    }

    /// Marks an active TSG as needing sync without clobbering its confirmed `applied_policy`
    /// (preserving `None` when initial allocation-time RM control failed).
    pub fn mark_tsg_needs_sync(&mut self, client: u32, handle: u32) {
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active && self.tsgs[t].client == client && self.tsgs[t].handle == handle
            {
                self.tsgs[t].needs_sync = true;
                return;
            }
            t += 1;
        }
    }

    /// Records an ambiguous post-publication `PartialUnknown` write at allocation time: leaves
    /// `applied_policy` unconfirmed (`None`), retains a conservative `baseline_policy` including
    /// `attempted` so a subsequent demotion/promotion still triggers preemption if needed, and
    /// marks the TSG dirty for retry.
    pub fn mark_tsg_partial_unknown(
        &mut self,
        client: u32,
        handle: u32,
        attempted: TsgSchedulePolicy,
    ) {
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active && self.tsgs[t].client == client && self.tsgs[t].handle == handle
            {
                let base = self.tsgs[t]
                    .baseline_policy
                    .or(self.tsgs[t].applied_policy)
                    .unwrap_or_else(TsgSchedulePolicy::default_normal);
                self.tsgs[t].baseline_policy = Some(max_hw_scheduling(base, attempted));
                self.tsgs[t].applied_policy = None;
                self.tsgs[t].interleave_fallback = false;
                self.tsgs[t].needs_sync = true;
                return;
            }
            t += 1;
        }
    }

    /// Defers scheduling controls on `(client, object_handle)` after a published `FREE` RPC
    /// returned an unknown/timed-out outcome until liveness is confirmed.
    pub fn mark_object_free_pending(&mut self, client: u32, object_handle: u32) {
        if client == 0 || object_handle == 0 {
            return;
        }
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active
                && self.tsgs[t].client == client
                && self.tsgs[t].handle == object_handle
            {
                self.tsgs[t].free_pending = true;
                self.tsgs[t].needs_sync = true;
                return;
            }
            t += 1;
        }
    }

    /// Defers scheduling controls on all TSGs of `client` after a published root-client `FREE`
    /// timed out until liveness is confirmed.
    pub fn mark_client_free_pending(&mut self, client: u32) {
        if client == 0 {
            return;
        }
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active && self.tsgs[t].client == client {
                self.tsgs[t].free_pending = true;
                self.tsgs[t].needs_sync = true;
            }
            t += 1;
        }
    }

    /// Clears `free_pending` on `(client, tsg_handle)` after firmware confirms it is still live.
    pub fn clear_tsg_free_pending(&mut self, client: u32, tsg_handle: u32) {
        let mut t = 0usize;
        while t < MAX_TRACKED_TSGS {
            if self.tsgs[t].active
                && self.tsgs[t].client == client
                && self.tsgs[t].handle == tsg_handle
            {
                self.tsgs[t].free_pending = false;
                return;
            }
            t += 1;
        }
    }

    /// Collects unique active tracked PIDs into `out` and returns the count written.
    pub fn list_tracked_pids(&self, out: &mut [u32]) -> usize {
        let mut count = 0usize;
        let mut i = 0usize;
        while i < MAX_TRACKED_PIDS && count < out.len() {
            let pid = self.pids[i].pid;
            if pid != 0 {
                let mut seen = false;
                let mut j = 0usize;
                while j < count {
                    if out[j] == pid {
                        seen = true;
                        break;
                    }
                    j += 1;
                }
                if !seen {
                    out[count] = pid;
                    count += 1;
                }
            }
            i += 1;
        }
        count
    }

    /// Queries a tracked PID's `(uid, current_effective_nice, linux_nice, has_override)`.
    /// Returns `None` if `live_start_time` indicates PID reuse against the stored entry.
    pub fn query_pid_access(&self, pid: u32, live_start_time: u64) -> Option<(u32, i8, i8, bool)> {
        let idx = self.find_pid_instance_idx(pid, live_start_time)?;
        let p = &self.pids[idx];
        let eff = policy_for(
            i32::from(p.linux_nice),
            p.is_desktop(),
            false,
            p.override_val(),
            EngineKind::Graphics,
            self.config,
        )
        .effective_nice
        .as_i8();
        Some((p.uid, eff, p.linux_nice, p.has_override))
    }

    /// Computes the effective GPU nice a process would have (for capability/permission checks)
    /// using the exact `policy_for` rules, optionally ignoring any existing override (`auto` clear).
    pub fn preview_effective_nice(
        &self,
        pid: u32,
        live_start_time: u64,
        live_nice: i32,
        live_comm: Option<&[u8]>,
        live_has_desktop_cap: bool,
        ignore_override: bool,
    ) -> i8 {
        if let Some(idx) = self.find_pid_instance_idx(pid, live_start_time) {
            let p = &self.pids[idx];
            let effective_lnice = if live_start_time != 0 {
                live_nice
            } else {
                i32::from(p.linux_nice)
            };
            let is_desktop = if let Some(c) = live_comm {
                (p.requested_high && live_has_desktop_cap)
                    || (p.admin_desktop && !ignore_override)
                    || p.drm_master
                    || (live_has_desktop_cap && self.is_desktop_comm_name(c))
            } else {
                (p.requested_high && p.has_desktop_cap)
                    || (p.admin_desktop && !ignore_override)
                    || p.drm_master
                    || (p.has_desktop_cap && p.is_desktop_comm)
            };
            let ov = if ignore_override {
                None
            } else {
                p.override_val()
            };
            return policy_for(
                effective_lnice,
                is_desktop,
                false,
                ov,
                EngineKind::Graphics,
                self.config,
            )
            .effective_nice
            .as_i8();
        }
        let is_desktop = self.is_active_drm_master(pid, live_start_time)
            || (live_has_desktop_cap && live_comm.is_some_and(|c| self.is_desktop_comm_name(c)));
        policy_for(
            live_nice,
            is_desktop,
            false,
            None,
            EngineKind::Graphics,
            self.config,
        )
        .effective_nice
        .as_i8()
    }

    pub fn active_tsg_count(&self) -> usize {
        let mut n = 0usize;
        let mut i = 0usize;
        while i < MAX_TRACKED_TSGS {
            if self.tsgs[i].active {
                n += 1;
            }
            i += 1;
        }
        n
    }

    pub fn active_pid_count(&self) -> usize {
        let mut n = 0usize;
        let mut i = 0usize;
        while i < MAX_TRACKED_PIDS {
            if self.pids[i].pid != 0 {
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// Returns the `index`-th active `PidSummary` (0-based among non-empty slots).
    pub fn pid_summary(&self, index: usize) -> Option<PidSummary> {
        let mut seen = 0usize;
        let mut p = 0usize;
        while p < MAX_TRACKED_PIDS {
            let pe = &self.pids[p];
            if pe.pid != 0 {
                if seen == index {
                    let mut gr_tsgs = 0u16;
                    let mut ce_tsgs = 0u16;
                    let mut other_tsgs = 0u16;
                    let mut rep_policy: Option<TsgSchedulePolicy> = None;
                    let mut applied_preempt: Option<PreemptionHint> = None;
                    let mut interleave_fallback = false;
                    let mut t = 0usize;
                    while t < MAX_TRACKED_TSGS {
                        if self.tsgs[t].active
                            && self.tsgs[t].pid == pe.pid
                            && pe.same_instance(self.tsgs[t].start_time)
                        {
                            if rep_policy.is_none() {
                                rep_policy = Some(self.compute_tsg_policy(pe, &self.tsgs[t]));
                            }
                            if self.tsgs[t].channel_preempt_supported {
                                let mut c = 0usize;
                                while c < MAX_TRACKED_CHANNELS {
                                    let ch = &self.channels[c];
                                    if ch.active
                                        && ch.client == self.tsgs[t].client
                                        && ch.tsg_handle == self.tsgs[t].handle
                                        && (self.tsgs[t].engine_kind == EngineKind::Graphics
                                            || ch.has_gr_object)
                                    {
                                        let ch_gfx = ch.applied_gfx.unwrap_or(GfxPreemptMode::Wfi);
                                        let ch_compute =
                                            ch.applied_compute.unwrap_or(ComputePreemptMode::Wfi);
                                        applied_preempt = Some(match applied_preempt {
                                            None => PreemptionHint {
                                                gfx: ch_gfx,
                                                compute: ch_compute,
                                            },
                                            Some(cur) => PreemptionHint {
                                                gfx: if (cur.gfx as u32) <= (ch_gfx as u32) {
                                                    cur.gfx
                                                } else {
                                                    ch_gfx
                                                },
                                                compute: if (cur.compute as u32)
                                                    <= (ch_compute as u32)
                                                {
                                                    cur.compute
                                                } else {
                                                    ch_compute
                                                },
                                            },
                                        });
                                    }
                                    c += 1;
                                }
                            }
                            interleave_fallback |= self.tsgs[t].interleave_fallback;
                            match self.tsgs[t].engine_kind {
                                EngineKind::Graphics => gr_tsgs = gr_tsgs.saturating_add(1),
                                EngineKind::Copy => ce_tsgs = ce_tsgs.saturating_add(1),
                                EngineKind::Media | EngineKind::Other => {
                                    other_tsgs = other_tsgs.saturating_add(1)
                                }
                            }
                        }
                        t += 1;
                    }
                    let policy = rep_policy.unwrap_or_else(|| {
                        policy_for(
                            i32::from(pe.linux_nice),
                            pe.is_desktop(),
                            false,
                            pe.override_val(),
                            EngineKind::Graphics,
                            self.config,
                        )
                    });
                    return Some(PidSummary {
                        pid: pe.pid,
                        start_time: pe.start_time,
                        uid: pe.uid,
                        comm: pe.comm,
                        linux_nice: pe.linux_nice,
                        effective_nice: policy.effective_nice.as_i8(),
                        has_override: pe.has_override,
                        is_desktop: pe.is_desktop(),
                        policy,
                        applied_preempt: applied_preempt.unwrap_or(PreemptionHint::WFI),
                        interleave_fallback,
                        ambiguous_pid: self.count_pid_instances(pe.pid) > 1,
                        gr_tsgs,
                        ce_tsgs,
                        other_tsgs,
                    });
                }
                seen += 1;
            }
            p += 1;
        }
        None
    }

    /// Copies the comma-separated custom desktop comms list into `out`, returning byte length.
    pub fn copy_custom_desktop_comms(&self, out: &mut [u8]) -> usize {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut pos = 0usize;
        let mut i = 0usize;
        while i < MAX_CUSTOM_DESKTOP_COMMS {
            let cur = trim_comm(&self.custom_desktop_comms[i]);
            if !cur.is_empty() {
                if pos > 0 {
                    if pos >= out.len() {
                        break;
                    }
                    out[pos] = b',';
                    pos += 1;
                }
                let mut k = 0usize;
                while k < cur.len() {
                    let b = cur[k];
                    k += 1;
                    if b == b'\\' {
                        if pos + 2 > out.len() {
                            break;
                        }
                        out[pos] = b'\\';
                        out[pos + 1] = b'\\';
                        pos += 2;
                    } else if b <= 0x20 || b >= 0x7f || b == b',' {
                        if pos + 4 > out.len() {
                            break;
                        }
                        out[pos] = b'\\';
                        out[pos + 1] = b'x';
                        out[pos + 2] = HEX[(b >> 4) as usize];
                        out[pos + 3] = HEX[(b & 0xf) as usize];
                        pos += 4;
                    } else {
                        if pos >= out.len() {
                            break;
                        }
                        out[pos] = core::hint::black_box(b);
                        pos += 1;
                    }
                }
            }
            i += 1;
        }
        pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Source guard (kernel-open has no host test runner): the `/proc/driver/nvidia/gpu-prio`
    /// write handler (mode 0666) must decide privilege from the opener's credentials
    /// (`file->f_cred`, `file_ns_capable`), not from the writing task. With `current`'s
    /// credentials, a user's fd inherited by a setuid-root writer passed the admin checks.
    #[test]
    fn gpu_prio_write_checks_the_opener_credentials() {
        let src = include_str!("../../../kernel-open/nvidia/rmapi_node.c");
        let start = src
            .find("static ssize_t nv_rs_proc_gpu_prio_write(")
            .expect("write handler");
        let len = src[start..]
            .find("static const struct proc_ops nv_rs_proc_gpu_prio_ops")
            .expect("end of write handler");
        let body = &src[start..start + len];
        for bad in [
            "capable(CAP_",
            "current_euid()",
            "current_uid()",
            "current_cred()",
        ] {
            assert!(
                !body.replace("file_ns_capable(", "").contains(bad),
                "gpu-prio write uses the writer's credentials: {bad}"
            );
        }
        assert!(body.contains("file->f_cred->euid"));
        assert!(body.contains("file_ns_capable(file, &init_user_ns, CAP_SYS_NICE)"));
    }

    #[test]
    fn nice_validation_and_clamping() {
        assert_eq!(GpuNice::new(-21), None);
        assert_eq!(GpuNice::new(20), None);
        assert_eq!(GpuNice::new(-20).unwrap().as_i8(), -20);
        assert_eq!(GpuNice::new(19).unwrap().as_i8(), 19);
        assert_eq!(GpuNice::clamp(-100), GpuNice::MIN_VAL);
        assert_eq!(GpuNice::clamp(100), GpuNice::MAX_VAL);
        assert_eq!(GpuNice::clamp(5).as_i32(), 5);
    }

    #[test]
    fn monotonic_timeslice_and_interleave_curve() {
        let cfg = GlobalPolicyConfig::default_enabled();
        let mut prev_ts = u64::MAX;
        let mut prev_il = InterleaveLevel::High as u32;
        for n in -20..=19 {
            let p = policy_for(n, false, true, None, EngineKind::Graphics, cfg);
            assert!(
                p.timeslice_us <= prev_ts,
                "timeslice increased at nice {n}: {} > {prev_ts}",
                p.timeslice_us
            );
            assert!(
                (p.interleave as u32) <= prev_il,
                "interleave increased at nice {n}"
            );
            prev_ts = p.timeslice_us;
            prev_il = p.interleave as u32;
        }
        // Key anchor points
        let rt = policy_for(-20, false, false, None, EngineKind::Graphics, cfg);
        assert_eq!(rt.class, GpuPrioClass::Realtime);
        assert_eq!(rt.interleave, InterleaveLevel::High);
        assert_eq!(rt.timeslice_us, 8000);
        assert_eq!(rt.gfx_preempt_mode, GfxPreemptMode::Wfi);

        let desk = policy_for(-5, false, false, None, EngineKind::Graphics, cfg);
        assert_eq!(desk.class, GpuPrioClass::Desktop);
        assert_eq!(desk.interleave, InterleaveLevel::High);
        assert_eq!(desk.timeslice_us, 4000);

        let norm = policy_for(0, false, false, None, EngineKind::Graphics, cfg);
        assert_eq!(norm.class, GpuPrioClass::Normal);
        assert_eq!(norm.interleave, InterleaveLevel::Medium);
        assert_eq!(norm.timeslice_us, 1024);

        let bg = policy_for(10, false, true, None, EngineKind::Graphics, cfg);
        assert_eq!(bg.class, GpuPrioClass::Background);
        assert_eq!(bg.interleave, InterleaveLevel::Low);
        assert_eq!(bg.timeslice_us, 512);
        assert!(bg.preempt_on_demote);
        assert_eq!(bg.gfx_preempt_mode, GfxPreemptMode::Gfxp);
        assert_eq!(bg.compute_preempt_mode, ComputePreemptMode::Cilp);

        let idle = policy_for(19, false, true, None, EngineKind::Graphics, cfg);
        assert_eq!(idle.class, GpuPrioClass::Idle);
        assert_eq!(idle.interleave, InterleaveLevel::Low);
        assert_eq!(idle.timeslice_us, 256);
        assert!(idle.preempt_on_demote);
    }

    #[test]
    fn desktop_protection_vs_background_blender_and_ce() {
        let cfg = GlobalPolicyConfig::default_enabled();
        assert!(is_builtin_desktop_comm(b"kwin_wayland\0\0\0\0"));
        assert!(is_builtin_desktop_comm(b"gnome-shell"));
        assert!(is_builtin_desktop_comm(b"Hyprland"));
        assert!(!is_builtin_desktop_comm(b"blender"));

        // Compositor at Linux nice 0 is boosted to Desktop (-5, HIGH, 4000 us)
        let comp = policy_for(0, true, false, None, EngineKind::Graphics, cfg);
        assert_eq!(comp.class, GpuPrioClass::Desktop);
        assert_eq!(comp.effective_nice.as_i8(), -5);
        assert_eq!(comp.interleave, InterleaveLevel::High);
        assert_eq!(comp.timeslice_us, 4000);

        // Background Blender (GR + CE TSGs) at nice +19 gets LOW, 256 us, GFXP/CILP
        let blender_gr = policy_for(19, false, true, None, EngineKind::Graphics, cfg);
        let blender_ce = policy_for(19, false, false, None, EngineKind::Copy, cfg);
        assert_eq!(blender_gr.interleave, InterleaveLevel::Low);
        assert_eq!(blender_gr.timeslice_us, 256);
        assert_eq!(blender_ce.interleave, InterleaveLevel::Low);
        assert_eq!(blender_ce.timeslice_us, 256);

        // Explicit Linux renice >= 5 on desktop comm respects demotion
        let demoted_comp = policy_for(10, true, false, None, EngineKind::Graphics, cfg);
        assert_eq!(demoted_comp.class, GpuPrioClass::Background);
        assert_eq!(demoted_comp.interleave, InterleaveLevel::Low);
    }

    #[test]
    fn live_renice_transitions_and_preempt_on_demote() {
        let mut tbl = GpuNiceTable::new();
        let init = tbl
            .register_tsg(
                1001,
                100,
                1000,
                b"blender",
                false,
                0,
                1,
                0xc1d0_0001,
                0x10,
                0x20,
                1,
            )
            .unwrap();
        assert_eq!(init.interleave, InterleaveLevel::Medium);
        assert_eq!(init.timeslice_us, 1024);

        // Second TSG (Copy Engine) for the same PID
        let ce = tbl
            .register_tsg(
                1001,
                100,
                1000,
                b"blender",
                false,
                0,
                1,
                0xc1d0_0001,
                0x11,
                0x20,
                9,
            )
            .unwrap();
        assert_eq!(ce.interleave, InterleaveLevel::Medium);
        assert_eq!(tbl.active_tsg_count(), 2);
        assert_eq!(tbl.active_pid_count(), 1);

        // Demote via Linux `renice -n 19 -p 1001`
        assert_eq!(tbl.update_linux_nice(1001, 100, 19, None), 2);
        let s1 = tbl.pop_next_sync().unwrap();
        assert!(s1.preempt_now);
        assert_eq!(s1.policy.interleave, InterleaveLevel::Low);
        assert_eq!(s1.policy.timeslice_us, 256);
        let s2 = tbl.pop_next_sync().unwrap();
        assert!(s2.preempt_now);
        assert_eq!(s2.policy.timeslice_us, 256);
        assert!(tbl.pop_next_sync().is_none());

        // Promote back via explicit override -> no preempt_now on promotion
        assert_eq!(
            tbl.set_override(
                1001,
                100,
                1000,
                b"blender",
                19,
                Some(GpuNice::new(-5).unwrap())
            )
            .unwrap(),
            2
        );
        let p1 = tbl.pop_next_sync().unwrap();
        assert!(!p1.preempt_now);
        assert_eq!(p1.policy.interleave, InterleaveLevel::High);
        assert_eq!(p1.policy.timeslice_us, 4000);
        let _ = tbl.pop_next_sync().unwrap();

        // Revert override to `auto` -> drops back to Linux nice 19 (demotion -> preempt_now)
        assert_eq!(
            tbl.set_override(1001, 100, 1000, b"blender", 19, None)
                .unwrap(),
            2
        );
        let a1 = tbl.pop_next_sync().unwrap();
        assert!(a1.preempt_now);
        assert_eq!(a1.policy.interleave, InterleaveLevel::Low);
        assert_eq!(a1.policy.timeslice_us, 256);
        let _ = tbl.pop_next_sync().unwrap();
    }

    #[test]
    fn cleanup_and_capacity_bounds() {
        let mut tbl = GpuNiceTable::new();
        for i in 0..MAX_TRACKED_TSGS {
            let pid = 100 + (i as u32 % 16);
            assert!(tbl
                .register_tsg(
                    pid,
                    u64::from(pid) * 10,
                    1000,
                    b"python3",
                    false,
                    0,
                    1,
                    0xc1d0_0001 + (i as u32 / 16),
                    0x100 + i as u32,
                    0,
                    1,
                )
                .is_some());
        }
        // Capacity full returns None cleanly without panicking
        assert!(tbl
            .register_tsg(
                9999,
                99990,
                1000,
                b"overflow",
                false,
                0,
                1,
                0xc1d0_9999,
                0x99,
                0,
                1
            )
            .is_none());
        assert_eq!(tbl.active_tsg_count(), MAX_TRACKED_TSGS);

        // Remove single TSG, then client, then GPU
        tbl.remove_tsg(0xc1d0_0001, 0x100);
        assert_eq!(tbl.active_tsg_count(), MAX_TRACKED_TSGS - 1);
        tbl.remove_client(0xc1d0_0001);
        assert_eq!(tbl.active_tsg_count(), MAX_TRACKED_TSGS - 16);
        tbl.remove_gpu(1);
        assert_eq!(tbl.active_tsg_count(), 0);
        assert_eq!(tbl.active_pid_count(), 0);
    }

    #[test]
    fn scoped_client_cleanup_leaves_the_other_gpu_alone() {
        // A's firmware free on GPU0 was refused and is retried later.  B has meanwhile reused the
        // same numeric client handle on GPU1 and registered a TSG there, so the retry may only
        // clear the records of the GPUs it was authorized for.
        const CLIENT: u32 = 0xc1d0_0001;
        let mut tbl = GpuNiceTable::new();
        assert!(tbl
            .register_tsg(4242, 1000, 1000, b"blender", false, 0, 1, CLIENT, 0x100, 7, 0)
            .is_some());
        assert!(tbl.attach_channel(CLIENT, 0x100, 0x200, false).is_some());
        assert_eq!(tbl.active_tsg_count(), 1);

        // A's retry was authorized on GPU0 only: B's TSG and channel must stay.
        tbl.remove_client_scoped(CLIENT, Some(&[0]));
        assert_eq!(tbl.active_tsg_count(), 1);
        assert_eq!(tbl.tsg_for_channel(CLIENT, 0x200), Some((1, 0x100)));

        // B keeps taking part in the policy sync the host asked for.
        tbl.mark_tsg_needs_sync(CLIENT, 0x100);
        assert!(tbl.pop_next_sync().is_some());

        // The authorization is what narrowed the cleanup: the same call on GPU1 clears them.
        tbl.remove_client_scoped(CLIENT, Some(&[1]));
        assert_eq!(tbl.active_tsg_count(), 0);
        assert_eq!(tbl.tsg_for_channel(CLIENT, 0x200), None);
    }

    #[test]
    fn interleave_request_gating_and_full_policy_sync() {
        let mut tbl = GpuNiceTable::new();
        // Unprivileged non-compositor cannot self-boost to HIGH
        let _ = tbl.register_tsg(
            2001,
            2001,
            1000,
            b"vulkan_app",
            false,
            0,
            1,
            0xc1d0_0010,
            0x10,
            0,
            1,
        );
        let _ = tbl.attach_channel(0xc1d0_0010, 0x10, 0x20, false);
        assert_eq!(
            tbl.evaluate_interleave_request(
                2001,
                2001,
                0xc1d0_0010,
                0x10,
                InterleaveLevel::High,
                false
            ),
            InterleaveLevel::Medium
        );
        assert!(!tbl.pid_summary(0).unwrap().is_desktop);
        assert!(!tbl.can_unpriv_high_interleave(2001, 2001));

        // Privileged caller (CAP_SYS_NICE) with two graphics TSGs queues full 4000 us policy on both
        let _ = tbl.register_tsg(
            2001,
            2001,
            1000,
            b"vulkan_app",
            true,
            0,
            1,
            0xc1d0_0010,
            0x11,
            0,
            1,
        );
        assert_eq!(
            tbl.evaluate_interleave_request(
                2001,
                2001,
                0xc1d0_0010,
                0x10,
                InterleaveLevel::High,
                true
            ),
            InterleaveLevel::High
        );
        let s1 = tbl.pop_next_sync().unwrap();
        let s2 = tbl.pop_next_sync().unwrap();
        assert_eq!(s1.policy.timeslice_us, 4000);
        assert_eq!(s2.policy.timeslice_us, 4000);
        assert_eq!(s1.policy.interleave, InterleaveLevel::High);
        assert_eq!(s2.policy.interleave, InterleaveLevel::High);

        // Background job at nice +15 cannot escalate to HIGH even if privileged
        let _ = tbl.register_tsg(
            2002,
            2002,
            1000,
            b"cycles_bg",
            true,
            15,
            1,
            0xc1d0_0020,
            0x10,
            0,
            1,
        );
        assert_eq!(
            tbl.evaluate_interleave_request(
                2002,
                2002,
                0xc1d0_0020,
                0x10,
                InterleaveLevel::High,
                true
            ),
            InterleaveLevel::Low
        );
    }

    #[test]
    fn multi_channel_tracking_and_channel_free() {
        let mut tbl = GpuNiceTable::new();
        let _ = tbl.register_tsg(
            4001,
            400,
            1000,
            b"app",
            false,
            0,
            1,
            0xc1d0_0040,
            0x10,
            0x20,
            1,
        );
        let (_, c1, _) = tbl.attach_channel(0xc1d0_0040, 0x10, 0x30, false).unwrap();
        let (_, c2, _) = tbl.attach_channel(0xc1d0_0040, 0x10, 0x31, true).unwrap();
        assert_eq!(c1, 0x30);
        assert_eq!(c2, 0x31);
        assert!(tbl.channel_policy(0xc1d0_0040, 0x30).is_some());
        assert!(tbl.channel_policy(0xc1d0_0040, 0x31).is_some());

        let mut chans = [0u32; 8];
        assert_eq!(tbl.tsg_channels(0xc1d0_0040, 0x10, &mut chans), 2);

        // Free channel 0x30; 0x31 remains live and 0x30 stops resolving
        tbl.remove_object(0xc1d0_0040, 0x30);
        assert!(tbl.channel_policy(0xc1d0_0040, 0x30).is_none());
        assert!(tbl.channel_policy(0xc1d0_0040, 0x31).is_some());
        assert_eq!(tbl.tsg_channels(0xc1d0_0040, 0x10, &mut chans), 1);
        assert_eq!(chans[0], 0x31);
    }

    #[test]
    fn pid_reuse_drops_override_and_revert_before_pop_clears_preempt() {
        let mut tbl = GpuNiceTable::new();
        // Set override for PID 5001 (start_time 1111)
        tbl.set_override(
            5001,
            1111,
            1000,
            b"old_proc",
            0,
            Some(GpuNice::new(15).unwrap()),
        )
        .unwrap();
        assert!(tbl.query_pid_access(5001, 1111).is_some());
        // Replacement process with same PID 5001 (start_time 2222) must NOT inherit override
        assert!(tbl.query_pid_access(5001, 2222).is_none());
        let pol = tbl
            .register_tsg(
                5001,
                2222,
                1000,
                b"new_proc",
                false,
                0,
                1,
                0xc1d0_0050,
                0x10,
                0,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0050, 0x10, pol);
        assert_eq!(pol.effective_nice.as_i8(), 0);
        assert!(!tbl.query_pid_access(5001, 2222).unwrap().3);

        // Demote then immediately revert before pop -> no stale preempt or no-op sync
        assert_eq!(tbl.update_linux_nice(5001, 2222, 19, None), 1);
        assert_eq!(tbl.update_linux_nice(5001, 2222, 0, None), 0);
        assert!(tbl.pop_next_sync().is_none());
    }

    #[test]
    fn custom_desktop_comm_add_del_and_policy_toggles() {
        let mut tbl = GpuNiceTable::new();
        let init = tbl
            .register_tsg(
                3001,
                300,
                1000,
                b"my_compositor",
                true,
                0,
                1,
                0xc1d0_0030,
                0x10,
                0,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0030, 0x10, init);
        assert_eq!(
            tbl.pid_summary(0).unwrap().policy.class,
            GpuPrioClass::Normal
        );

        assert!(tbl.add_desktop_comm(b"my_compositor"));
        let sync = tbl.pop_next_sync().unwrap();
        assert_eq!(sync.policy.class, GpuPrioClass::Desktop);
        assert_eq!(sync.policy.interleave, InterleaveLevel::High);

        assert!(tbl.del_desktop_comm(b"my_compositor"));
        let sync2 = tbl.pop_next_sync().unwrap();
        assert_eq!(sync2.policy.class, GpuPrioClass::Normal);
        assert!(sync2.preempt_now);

        // Disable auto_nice -> nice +19 behaves as Normal (0)
        let _ = tbl.update_linux_nice(3001, 300, 19, None);
        let _ = tbl.pop_next_sync();
        tbl.set_config(GlobalPolicyConfig {
            auto_nice: false,
            desktop_boost: false,
            preempt_policy: true,
        });
        let sync3 = tbl.pop_next_sync().unwrap();
        assert_eq!(sync3.policy.class, GpuPrioClass::Normal);
        assert_eq!(sync3.policy.timeslice_us, DEFAULT_TIMESLICE_US);
    }

    #[test]
    fn failed_initial_normal_apply_retries_cleanly() {
        let mut tbl = GpuNiceTable::new();
        let init = tbl
            .register_tsg(
                6001,
                600,
                1000,
                b"cuda_app",
                false,
                0,
                1,
                0xc1d0_0060,
                0x10,
                0x20,
                1,
            )
            .unwrap();
        assert_eq!(init, TsgSchedulePolicy::default_normal());
        // Simulate allocation-time apply failure -> applied_policy remains None, needs_sync = true
        tbl.mark_tsg_needs_sync(0xc1d0_0060, 0x10);
        let retry = tbl.pop_next_sync().unwrap();
        assert!(retry.sched_now);
        assert!(!retry.preempt_now);
        assert_eq!(retry.prev_applied_policy, None);
        assert_eq!(retry.policy, TsgSchedulePolicy::default_normal());

        // If retry scheduling fails too, applied_policy stays None and retries again
        tbl.finish_tsg_sync(&retry, false, true, true);
        let retry2 = tbl.pop_next_sync().unwrap();
        assert!(retry2.sched_now);
        assert_eq!(retry2.prev_applied_policy, None);
        tbl.finish_tsg_sync(&retry2, true, true, true);
        assert!(tbl.pop_next_sync().is_none());
    }

    #[test]
    fn channel_wfi_transition_from_gfxp_cilp_and_failed_alloc_retry() {
        let mut tbl = GpuNiceTable::new();
        let pol = tbl
            .register_tsg(
                6101,
                610,
                1000,
                b"app",
                false,
                0,
                1,
                0xc1d0_0061,
                0x10,
                0x20,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0061, 0x10, pol);
        let _ = tbl.attach_channel(0xc1d0_0061, 0x10, 0x30, true).unwrap();

        // Initially WFI -> GFXP/CILP needs writes
        assert!(needs_gfx_preempt_write(None, GfxPreemptMode::Gfxp));
        assert!(needs_compute_preempt_write(None, ComputePreemptMode::Cilp));
        assert!(!needs_gfx_preempt_write(None, GfxPreemptMode::Wfi));
        assert!(!needs_compute_preempt_write(None, ComputePreemptMode::Wfi));

        // Simulate partial allocation-time 0x2080_1210 failure: CILP ok, GFXP failed
        tbl.record_channel_preempt_result(
            0xc1d0_0061,
            0x30,
            Some(ChannelModeWriteResult::Rejected),
            Some(ChannelModeWriteResult::Applied(ComputePreemptMode::Cilp)),
        );
        // TSG policy did not change, yet channel-only retry is queued with sched_now = false!
        let retry = tbl.pop_next_sync().unwrap();
        assert!(!retry.sched_now);
        assert!(!retry.preempt_now);
        assert!(retry.channel_preempt_now);
        let st = tbl.channel_preempt_state(0xc1d0_0061, 0x30).unwrap();
        assert_eq!(st.applied_gfx, None);
        assert_eq!(st.applied_compute, Some(ComputePreemptMode::Cilp));
        assert!(st.preempt_needs_sync);
        // Complete GFXP on retry
        tbl.record_channel_preempt_result(
            0xc1d0_0061,
            0x30,
            Some(ChannelModeWriteResult::Applied(GfxPreemptMode::Gfxp)),
            None,
        );
        tbl.finish_tsg_sync(&retry, true, true, true);
        assert!(tbl.pop_next_sync().is_none());

        // Renice to -15 (Realtime -> WFI): both GFXP and CILP must emit explicit WFI writes
        assert_eq!(tbl.update_linux_nice(6101, 610, -15, None), 1);
        let rt_sync = tbl.pop_next_sync().unwrap();
        assert!(rt_sync.sched_now);
        assert!(rt_sync.channel_preempt_now);
        assert_eq!(rt_sync.policy.gfx_preempt_mode, GfxPreemptMode::Wfi);
        assert_eq!(rt_sync.policy.compute_preempt_mode, ComputePreemptMode::Wfi);
        let st2 = tbl.channel_preempt_state(0xc1d0_0061, 0x30).unwrap();
        assert!(needs_gfx_preempt_write(
            st2.applied_gfx,
            rt_sync.policy.gfx_preempt_mode
        ));
        assert!(needs_compute_preempt_write(
            st2.applied_compute,
            rt_sync.policy.compute_preempt_mode
        ));

        // Once WFI is applied, further realtime change (-15 -> -20) skips redundant WFI writes
        tbl.record_channel_preempt_result(
            0xc1d0_0061,
            0x30,
            Some(ChannelModeWriteResult::Applied(GfxPreemptMode::Wfi)),
            Some(ChannelModeWriteResult::Applied(ComputePreemptMode::Wfi)),
        );
        tbl.finish_tsg_sync(&rt_sync, true, true, true);
        assert_eq!(tbl.update_linux_nice(6101, 610, -20, None), 1);
        let rt2 = tbl.pop_next_sync().unwrap();
        assert!(rt2.sched_now);
        assert!(!rt2.channel_preempt_now);
    }

    #[test]
    fn scheduling_ok_preempt_fail_preserves_applied_policy_and_avoids_duplicate_preempt() {
        let mut tbl = GpuNiceTable::new();
        let init = tbl
            .register_tsg(
                6201,
                620,
                1000,
                b"worker",
                false,
                0,
                1,
                0xc1d0_0062,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0062, 0x10, init);

        // Demote to nice +19: LOW / 256 us, preempt_now = true
        assert_eq!(tbl.update_linux_nice(6201, 620, 19, None), 1);
        let demote = tbl.pop_next_sync().unwrap();
        assert!(demote.sched_now);
        assert!(demote.preempt_now);
        assert_eq!(demote.policy.interleave, InterleaveLevel::Low);
        assert_eq!(demote.policy.timeslice_us, 256);

        // Case A: set_scheduling succeeded, preempt failed -> keeps applied_policy = LOW/256 us,
        // and keeping demotion retries ONLY preempt (sched_now = false, preempt_now = true)
        tbl.finish_tsg_sync(&demote, true, false, true);
        let retry_preempt = tbl.pop_next_sync().unwrap();
        assert!(!retry_preempt.sched_now);
        assert!(retry_preempt.preempt_now);
        assert_eq!(retry_preempt.policy.interleave, InterleaveLevel::Low);

        // Fail preempt again, then user reverts back to nice 0 -> must see applied_policy == LOW/256 us
        // and submit MED/1024 us with sched_now = true, preempt_now = false!
        tbl.finish_tsg_sync(&retry_preempt, true, false, true);
        assert_eq!(tbl.update_linux_nice(6201, 620, 0, None), 1);
        let revert = tbl.pop_next_sync().unwrap();
        assert!(revert.sched_now);
        assert!(!revert.preempt_now);
        assert_eq!(revert.prev_policy.interleave, InterleaveLevel::Low);
        assert_eq!(revert.policy.interleave, InterleaveLevel::Medium);
        assert_eq!(revert.policy.timeslice_us, DEFAULT_TIMESLICE_US);
        tbl.finish_tsg_sync(&revert, true, true, true);

        // Case B: demote where sched succeeded and preempt succeeded, but channel failed ->
        // channel retry must NOT send a second nonblocking preempt
        let _ = tbl.attach_channel(0xc1d0_0062, 0x10, 0x30, true).unwrap();
        tbl.record_channel_preempt_result(
            0xc1d0_0062,
            0x30,
            Some(ChannelModeWriteResult::Applied(GfxPreemptMode::Wfi)),
            Some(ChannelModeWriteResult::Applied(ComputePreemptMode::Wfi)),
        );
        let sync_clear = tbl.pop_next_sync().unwrap();
        tbl.finish_tsg_sync(&sync_clear, true, true, true);
        assert_eq!(tbl.update_linux_nice(6201, 620, 19, None), 1);
        let demote2 = tbl.pop_next_sync().unwrap();
        assert!(demote2.sched_now);
        assert!(demote2.preempt_now);
        tbl.record_channel_preempt_result(
            0xc1d0_0062,
            0x30,
            Some(ChannelModeWriteResult::Rejected),
            Some(ChannelModeWriteResult::Applied(ComputePreemptMode::Cilp)),
        );
        tbl.finish_tsg_sync(&demote2, true, true, false);
        let chan_retry = tbl.pop_next_sync().unwrap();
        assert!(!chan_retry.sched_now);
        assert!(!chan_retry.preempt_now);
        assert!(chan_retry.channel_preempt_now);
    }

    #[test]
    fn metadata_refresh_on_tsg_alloc_dirties_existing_tsgs_and_attach_does_not_clobber_applied() {
        let mut tbl = GpuNiceTable::new();
        // Existing CE TSG registered at nice 0
        let init = tbl
            .register_tsg(
                6301,
                630,
                1000,
                b"job",
                false,
                0,
                1,
                0xc1d0_0063,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0063, 0x10, init);

        // Attach channel with compute-heavy=true when a pending demotion hasn't been applied yet
        assert_eq!(tbl.update_linux_nice(6301, 630, 19, None), 1);
        // Simulate failed drain so applied_policy is still `init` (Normal), while desired is Idle
        let failed = tbl.pop_next_sync().unwrap();
        tbl.finish_tsg_sync(&failed, false, false, true);
        // attach_channel must NOT overwrite `applied_policy` with desired Idle policy!
        let (_, _, desired) = tbl.attach_channel(0xc1d0_0063, 0x10, 0x30, true).unwrap();
        assert_eq!(desired.interleave, InterleaveLevel::Low);
        // Drain still sees applied_policy != desired and emits sched_now = true
        let after_attach = tbl.pop_next_sync().unwrap();
        assert!(after_attach.sched_now);
        assert_eq!(after_attach.prev_policy.interleave, InterleaveLevel::Medium);
        assert_eq!(after_attach.policy.interleave, InterleaveLevel::Low);
        tbl.finish_tsg_sync(&after_attach, true, true, true);

        // Now Linux nice changes from +19 back to 0 right before a second TSG is allocated:
        // registering the second TSG must mark the existing TSG (0x10) dirty too!
        let second = tbl
            .register_tsg(
                6301,
                630,
                1000,
                b"job",
                false,
                0,
                1,
                0xc1d0_0063,
                0x11,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0063, 0x11, second);
        let existing_sync = tbl.pop_next_sync().unwrap();
        assert_eq!(existing_sync.handle, 0x10);
        assert_eq!(existing_sync.policy.interleave, InterleaveLevel::Medium);
        assert!(tbl.pop_next_sync().is_none());
    }

    #[test]
    fn tsg_channel_states_paginates_past_sixteen_channels() {
        let mut tbl = GpuNiceTable::new();
        let pol = tbl
            .register_tsg(
                7001,
                700,
                1000,
                b"multi_ch",
                false,
                0,
                1,
                0xc1d0_0070,
                0x10,
                0x20,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0070, 0x10, pol);
        for c in 0..25u32 {
            assert!(tbl
                .attach_channel(0xc1d0_0070, 0x10, 0x100 + c, true)
                .is_some());
        }
        let mut buf = [ChannelPreemptState::empty(); 16];
        let mut cursor = 0usize;
        let mut seen = [0u32; 25];
        let mut total = 0usize;
        loop {
            let (n, next) = tbl.tsg_channel_states_from(0xc1d0_0070, 0x10, cursor, &mut buf);
            if n == 0 {
                break;
            }
            cursor = next;
            for ch in &buf[..n] {
                seen[total] = ch.channel_handle;
                total += 1;
            }
        }
        assert_eq!(total, 25);
        for c in 0..25u32 {
            assert_eq!(seen[c as usize], 0x100 + c);
        }
    }

    #[test]
    fn full_channel_table_returns_none_while_existing_updates_still_work() {
        let mut tbl = GpuNiceTable::new();
        let _ = tbl
            .register_tsg(
                7101,
                710,
                1000,
                b"many_ch",
                false,
                0,
                1,
                0xc1d0_0071,
                0x10,
                0x20,
                1,
            )
            .unwrap();
        for c in 0..MAX_TRACKED_CHANNELS {
            assert!(tbl
                .attach_channel(0xc1d0_0071, 0x10, 0x1000 + c as u32, false)
                .is_some());
        }
        // 513th distinct channel must fail explicitly rather than returning Some while untracked.
        assert!(tbl
            .attach_channel(0xc1d0_0071, 0x10, 0x9999, true)
            .is_none());
        // Updating an existing channel at capacity must still succeed.
        assert!(tbl
            .attach_channel(0xc1d0_0071, 0x10, 0x1000, true)
            .is_some());
        assert!(
            tbl.channel_preempt_state(0xc1d0_0071, 0x1000)
                .unwrap()
                .has_gr_object
        );
    }

    #[test]
    fn failed_preempt_preserved_across_channel_mode_toggle_and_cleared_on_promotion() {
        let mut tbl = GpuNiceTable::new();
        let init = tbl
            .register_tsg(
                7201,
                720,
                1000,
                b"worker",
                false,
                0,
                1,
                0xc1d0_0072,
                0x10,
                0x20,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0072, 0x10, init);
        let _ = tbl.attach_channel(0xc1d0_0072, 0x10, 0x30, true).unwrap();
        tbl.record_channel_preempt_result(
            0xc1d0_0072,
            0x30,
            Some(ChannelModeWriteResult::Applied(GfxPreemptMode::Gfxp)),
            Some(ChannelModeWriteResult::Applied(ComputePreemptMode::Cilp)),
        );
        assert!(tbl.pop_next_sync().is_none());

        // Demote to nice +19; sched succeeds, preempt fails -> preempt_needed = true.
        assert_eq!(tbl.update_linux_nice(7201, 720, 19, None), 1);
        let demote = tbl.pop_next_sync().unwrap();
        assert!(demote.sched_now && demote.preempt_now);
        tbl.finish_tsg_sync_outcome(&demote, SchedSyncOutcome::Applied, false, true);

        // Toggle preempt_policy off (only channel-mode fields change; interleave/timeslice stay LOW/256):
        // must preserve preempt_needed so the pending TSG preempt still runs!
        tbl.set_config(GlobalPolicyConfig {
            auto_nice: true,
            desktop_boost: true,
            preempt_policy: false,
        });
        let after_toggle = tbl.pop_next_sync().unwrap();
        assert!(!after_toggle.sched_now);
        assert!(after_toggle.preempt_now);
        assert!(after_toggle.channel_preempt_now);
        assert_eq!(after_toggle.policy.gfx_preempt_mode, GfxPreemptMode::Wfi);

        // If preempt fails again, promoting back to nice 0 (MED/1024) cancels the retry.
        tbl.finish_tsg_sync_outcome(&after_toggle, SchedSyncOutcome::Applied, false, true);
        assert_eq!(tbl.update_linux_nice(7201, 720, 0, None), 1);
        let promote = tbl.pop_next_sync().unwrap();
        assert!(promote.sched_now);
        assert!(!promote.preempt_now);
        assert_eq!(promote.policy.interleave, InterleaveLevel::Medium);
    }

    #[test]
    fn partial_gsp_write_sets_applied_policy_unknown_so_revert_still_writes() {
        let mut tbl = GpuNiceTable::new();
        let init = tbl
            .register_tsg(
                7301,
                730,
                1000,
                b"job",
                false,
                0,
                1,
                0xc1d0_0073,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0073, 0x10, init);

        // Demote to nice +19 -> partial write (SET_INTERLEAVE ok, SET_TIMESLICE failed).
        assert_eq!(tbl.update_linux_nice(7301, 730, 19, None), 1);
        let demote = tbl.pop_next_sync().unwrap();
        tbl.finish_tsg_sync_outcome(&demote, SchedSyncOutcome::PartialUnknown, false, true);

        // User reverts back to nice 0 (MED/1024): applied_policy must be None, so update is NOT cancelled.
        assert_eq!(tbl.update_linux_nice(7301, 730, 0, None), 1);
        let revert = tbl.pop_next_sync().unwrap();
        assert!(revert.sched_now);
        assert_eq!(revert.prev_applied_policy, None);
        assert_eq!(revert.policy.interleave, InterleaveLevel::Medium);
        assert_eq!(revert.policy.timeslice_us, DEFAULT_TIMESLICE_US);
    }

    #[test]
    fn unsupported_channel_preempt_and_lazy_subdevice_cache() {
        let mut tbl = GpuNiceTable::new();
        let init = tbl
            .register_tsg(
                7401,
                740,
                1000,
                b"gv100_job",
                false,
                0,
                1,
                0xc1d0_0074,
                0x10,
                0,
                1,
            )
            .unwrap();
        tbl.set_tsg_channel_preempt_supported(0xc1d0_0074, 0x10, false);
        tbl.confirm_tsg_applied(0xc1d0_0074, 0x10, init);
        let (subdev, _, _) = tbl.attach_channel(0xc1d0_0074, 0x10, 0x30, true).unwrap();
        assert_eq!(subdev, 0);
        // Channel modes stay None and no channel_preempt_now sync is queued for unsupported local backend.
        let st = tbl.channel_preempt_state(0xc1d0_0074, 0x30).unwrap();
        assert_eq!(st.applied_gfx, None);
        assert_eq!(st.applied_compute, None);
        assert!(tbl.pop_next_sync().is_none());

        // Lazily resolved subdevice handle is cached on the TSG.
        tbl.set_tsg_subdevice(0xc1d0_0074, 0x10, 0x2080);
        assert_eq!(tbl.tsg_for_channel(0xc1d0_0074, 0x30), Some((1, 0x10)));
        let (cached_subdev, _, _) = tbl.attach_channel(0xc1d0_0074, 0x10, 0x30, true).unwrap();
        assert_eq!(cached_subdev, 0x2080);
    }

    #[test]
    fn attach_channel_queues_channel_mode_work_on_confirmed_tsg() {
        let mut tbl = GpuNiceTable::new();
        let pol = tbl
            .register_tsg(
                7501,
                750,
                1000,
                b"vulkan_app",
                false,
                0,
                1,
                0xc1d0_0075,
                0x10,
                0,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0075, 0x10, pol);
        assert!(tbl.pop_next_sync().is_none());

        // Attaching first channel to a confirmed graphics TSG (even with subdev=0) queues
        // channel_preempt_now while keeping applied_policy intact (sched_now=false).
        let (subdev, ch, desired) = tbl.attach_channel(0xc1d0_0075, 0x10, 0x30, false).unwrap();
        assert_eq!(subdev, 0);
        assert_eq!(ch, 0x30);
        assert_eq!(desired, pol);

        let sync = tbl.pop_next_sync().unwrap();
        assert!(!sync.sched_now);
        assert!(!sync.preempt_now);
        assert!(sync.channel_preempt_now);
        assert_eq!(sync.prev_applied_policy, Some(pol));

        // If allocation hook succeeds directly, no redundant sync remains queued.
        tbl.set_tsg_subdevice(0xc1d0_0075, 0x10, 0x2080);
        let _ = tbl.attach_channel(0xc1d0_0075, 0x10, 0x31, true).unwrap();
        tbl.record_channel_preempt_result(
            0xc1d0_0075,
            0x31,
            Some(ChannelModeWriteResult::Applied(GfxPreemptMode::Gfxp)),
            Some(ChannelModeWriteResult::Applied(ComputePreemptMode::Cilp)),
        );
        // Complete channel 0x30 as well -> table is clean.
        tbl.record_channel_preempt_result(
            0xc1d0_0075,
            0x30,
            Some(ChannelModeWriteResult::Applied(GfxPreemptMode::Gfxp)),
            Some(ChannelModeWriteResult::Applied(ComputePreemptMode::Cilp)),
        );
        assert!(tbl.pop_next_sync().is_none());
    }

    #[test]
    fn channel_mode_unknown_forces_wfi_write_while_rejected_preserves_none() {
        let mut tbl = GpuNiceTable::new();
        let pol = tbl
            .register_tsg(
                7601,
                760,
                1000,
                b"cuda_app",
                false,
                0,
                1,
                0xc1d0_0076,
                0x10,
                0x20,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0076, 0x10, pol);
        let _ = tbl.attach_channel(0xc1d0_0076, 0x10, 0x30, true).unwrap();

        // Ambiguous transport timeout on CILP_SET marks compute_unknown=true while keeping None.
        tbl.record_channel_preempt_result(
            0xc1d0_0076,
            0x30,
            None,
            Some(ChannelModeWriteResult::Unknown),
        );
        let st = tbl.channel_preempt_state(0xc1d0_0076, 0x30).unwrap();
        assert_eq!(st.applied_compute, None);
        assert!(st.compute_unknown);
        assert!(!st.gfx_unknown);

        // Even if desired returns to Wfi (-15), compute_unknown keeps channel_preempt_now=true
        // so the next sync emits an explicit Wfi write rather than skipping None -> Wfi.
        assert_eq!(tbl.update_linux_nice(7601, 760, -15, None), 1);
        let sync = tbl.pop_next_sync().unwrap();
        assert!(sync.channel_preempt_now);
        assert_eq!(sync.policy.compute_preempt_mode, ComputePreemptMode::Wfi);
        assert!(
            tbl.channel_preempt_state(0xc1d0_0076, 0x30)
                .unwrap()
                .compute_unknown
        );

        // Confirmed rejection clears nothing if unknown, whereas a fresh channel with Rejected
        // preserves None meaning hardware-default Wfi and skips Wfi when desired returns to Wfi.
        let _ = tbl.attach_channel(0xc1d0_0076, 0x10, 0x31, true).unwrap();
        tbl.record_channel_preempt_result(
            0xc1d0_0076,
            0x31,
            Some(ChannelModeWriteResult::Applied(GfxPreemptMode::Wfi)),
            Some(ChannelModeWriteResult::Rejected),
        );
        let st31 = tbl.channel_preempt_state(0xc1d0_0076, 0x31).unwrap();
        assert!(!st31.compute_unknown);
        assert_eq!(st31.applied_compute, None);
        assert!(!needs_compute_preempt_write(
            st31.applied_compute,
            ComputePreemptMode::Wfi
        ));
    }

    #[test]
    fn partial_write_preserves_demotion_preempt_without_inheriting_on_revert() {
        let mut tbl = GpuNiceTable::new();
        let desk = tbl
            .register_tsg(
                7701,
                770,
                1000,
                b"kwin_wayland",
                true,
                0,
                1,
                0xc1d0_0077,
                0x10,
                0,
                1,
            )
            .unwrap();
        assert_eq!(desk.interleave, InterleaveLevel::High);
        assert_eq!(desk.timeslice_us, 4000);
        tbl.confirm_tsg_applied(0xc1d0_0077, 0x10, desk);

        // Demote from HIGH/4000 to MED/1024 -> preempt_now = true.
        assert_eq!(
            tbl.set_override(
                7701,
                770,
                1000,
                b"kwin_wayland",
                0,
                Some(GpuNice::new(0).unwrap())
            )
            .unwrap(),
            1
        );
        let demote = tbl.pop_next_sync().unwrap();
        assert!(demote.sched_now);
        assert!(demote.preempt_now);
        assert_eq!(demote.policy.interleave, InterleaveLevel::Medium);
        assert_eq!(demote.policy.timeslice_us, 1024);

        // PartialUnknown (MED succeeded, timeslice failed): retry of MED/1024 must still preempt!
        tbl.finish_tsg_sync_outcome(&demote, SchedSyncOutcome::PartialUnknown, false, true);
        let retry = tbl.pop_next_sync().unwrap();
        assert!(retry.sched_now);
        assert!(retry.preempt_now);
        assert_eq!(retry.prev_applied_policy, None);
        assert_eq!(retry.policy.interleave, InterleaveLevel::Medium);
        assert_eq!(retry.policy.timeslice_us, 1024);

        // If PartialUnknown happens again and user returns to HIGH/4000, both controls still
        // write (prev_applied_policy = None), but preempt_now must NOT be inherited!
        tbl.finish_tsg_sync_outcome(&retry, SchedSyncOutcome::PartialUnknown, false, true);
        assert_eq!(
            tbl.set_override(7701, 770, 1000, b"kwin_wayland", 0, None)
                .unwrap(),
            1
        );
        let revert = tbl.pop_next_sync().unwrap();
        assert!(revert.sched_now);
        assert!(!revert.preempt_now);
        assert_eq!(revert.prev_applied_policy, None);
        assert_eq!(revert.policy.interleave, InterleaveLevel::High);
        assert_eq!(revert.policy.timeslice_us, 4000);
    }

    #[test]
    fn uid_refresh_updates_summary_without_dirtying_tsgs_and_custom_comm_rejects_bad_bytes() {
        let mut tbl = GpuNiceTable::new();
        let pol = tbl
            .register_tsg(
                7801,
                780,
                1000,
                b"app",
                false,
                0,
                1,
                0xc1d0_0078,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0078, 0x10, pol);
        assert_eq!(tbl.pid_summary(0).unwrap().uid, 1000);

        // UID-only change (including uid=0) refreshes summary without dirtying TSGs.
        assert_eq!(
            tbl.update_linux_nice_with_uid(7801, 780, Some(0), 0, Some(b"app")),
            0
        );
        assert_eq!(tbl.pid_summary(0).unwrap().uid, 0);
        assert_eq!(tbl.query_pid_access(7801, 780).unwrap().0, 0);
        assert!(tbl.pop_next_sync().is_none());

        // Custom desktop comms reject embedded newlines, commas, spaces, backslashes.
        assert!(!tbl.add_desktop_comm(b"bad\ncomp"));
        assert!(!tbl.add_desktop_comm(b"bad,comp"));
        assert!(!tbl.add_desktop_comm(b"bad comp"));
        assert!(!tbl.add_desktop_comm(b"bad\\comp"));
        assert!(tbl.add_desktop_comm(b"good_comp"));
        assert!(tbl.add_desktop_comm(b"comp-2"));
        let mut buf = [0u8; 64];
        let n = tbl.copy_custom_desktop_comms(&mut buf);
        assert_eq!(&buf[..n], b"good_comp,comp-2");
    }

    #[test]
    fn direct_interleave_write_reconciles_applied_policy_when_desktop_boost_off() {
        let mut tbl = GpuNiceTable::new();
        tbl.set_config(GlobalPolicyConfig {
            auto_nice: true,
            desktop_boost: false,
            preempt_policy: true,
        });
        let pol = tbl
            .register_tsg(
                7901,
                790,
                1000,
                b"app",
                false,
                0,
                1,
                0xc1d0_0079,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0079, 0x10, pol);
        assert_eq!(pol.interleave, InterleaveLevel::Medium);

        // Privileged HIGH request with desktop_boost off returns High.
        let eff = tbl.evaluate_interleave_request(
            7901,
            790,
            0xc1d0_0079,
            0x10,
            InterleaveLevel::High,
            true,
        );
        assert_eq!(eff, InterleaveLevel::High);

        // Reconciling after successful RPC marks the TSG dirty with applied=HIGH so drain
        // immediately writes authoritative MED/1024 back (with preempt_now=true).
        tbl.reconcile_direct_interleave_write(0xc1d0_0079, 0x10, eff);
        let sync = tbl.pop_next_sync().unwrap();
        assert!(sync.sched_now);
        assert!(sync.preempt_now);
        assert_eq!(sync.policy.interleave, InterleaveLevel::Medium);
        assert_eq!(sync.policy.timeslice_us, DEFAULT_TIMESLICE_US);
    }

    #[test]
    fn cap_allowlist_compositor_does_not_persist_after_del_desktop_comm() {
        let mut tbl = GpuNiceTable::new();
        assert!(tbl.add_desktop_comm(b"custom_comp"));
        let pol = tbl
            .register_tsg(
                8001,
                800,
                1000,
                b"custom_comp",
                true,
                0,
                1,
                0xc1d0_0080,
                0x10,
                0,
                1,
            )
            .unwrap();
        assert_eq!(pol.interleave, InterleaveLevel::High);
        assert_eq!(pol.timeslice_us, 4000);
        tbl.confirm_tsg_applied(0xc1d0_0080, 0x10, pol);

        // Unprivileged HIGH request is denied when admin_desktop is false.
        let eff = tbl.evaluate_interleave_request(
            8001,
            800,
            0xc1d0_0080,
            0x10,
            InterleaveLevel::High,
            false,
        );
        assert_eq!(eff, InterleaveLevel::High); // stays High due to cap+comm, not requested_high
        assert!(tbl.pop_next_sync().is_none());

        // Removing custom_comp from allowlist must immediately clear desktop eligibility and queue demotion.
        assert!(tbl.del_desktop_comm(b"custom_comp"));
        assert!(!tbl.pid_summary(0).unwrap().is_desktop);
        let demote = tbl.pop_next_sync().unwrap();
        assert!(demote.sched_now);
        assert!(demote.preempt_now);
        assert_eq!(demote.policy.interleave, InterleaveLevel::Medium);
        assert_eq!(demote.policy.timeslice_us, DEFAULT_TIMESLICE_US);
    }

    #[test]
    fn failed_preempt_preserved_across_med_then_low_without_pop_and_across_unchanged_fail() {
        let mut tbl = GpuNiceTable::new();
        let init = tbl
            .register_tsg(
                8101,
                810,
                1000,
                b"render",
                false,
                0,
                1,
                0xc1d0_0081,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0081, 0x10, init);

        // Demote to nice +19 (LOW/256): sched succeeds, preempt fails -> preempt_needed = true.
        assert_eq!(tbl.update_linux_nice(8101, 810, 19, None), 1);
        let demote = tbl.pop_next_sync().unwrap();
        assert!(demote.sched_now && demote.preempt_now);
        assert_eq!(demote.policy.interleave, InterleaveLevel::Low);
        assert_eq!(demote.policy.timeslice_us, 256);
        tbl.finish_tsg_sync_outcome(&demote, SchedSyncOutcome::Applied, false, true);

        // Desired policy changes to MED/1024 and returns to LOW/256 WITHOUT an intervening pop:
        // hardware is still in LOW/256 without preempt, so preempt_now must still fire!
        assert_eq!(tbl.update_linux_nice(8101, 810, 0, None), 1);
        assert_eq!(tbl.update_linux_nice(8101, 810, 19, None), 1);
        let retry = tbl.pop_next_sync().unwrap();
        assert!(!retry.sched_now);
        assert!(retry.preempt_now);
        assert_eq!(retry.policy.interleave, InterleaveLevel::Low);
        assert_eq!(retry.policy.timeslice_us, 256);

        // Also if a MED/1024 pop fails before mutating hardware (UnchangedFailed), reverting to LOW/256
        // must still retain the pending preempt retry.
        tbl.finish_tsg_sync_outcome(&retry, SchedSyncOutcome::Applied, false, true);
        assert_eq!(tbl.update_linux_nice(8101, 810, 0, None), 1);
        let med_try = tbl.pop_next_sync().unwrap();
        assert!(med_try.sched_now && !med_try.preempt_now);
        assert!(med_try.prev_preempt_needed);
        tbl.finish_tsg_sync_outcome(&med_try, SchedSyncOutcome::UnchangedFailed, false, true);
        assert_eq!(tbl.update_linux_nice(8101, 810, 19, None), 1);
        let retry2 = tbl.pop_next_sync().unwrap();
        assert!(!retry2.sched_now);
        assert!(retry2.preempt_now);

        // Once a pop delivers preempt (Applied, preempt_ok=true), nothing remains pending.
        tbl.finish_tsg_sync_outcome(&retry2, SchedSyncOutcome::Applied, true, true);
        assert!(tbl.pop_next_sync().is_none());
    }

    #[test]
    fn fallback_interleave_reported_separately_and_cleared_by_weighted_rebuild() {
        let mut tbl = GpuNiceTable::new();
        let pol = tbl
            .register_tsg(
                8201,
                820,
                1000,
                b"kwin_wayland",
                true,
                0,
                1,
                0xc1d0_0082,
                0x10,
                0x2080,
                1,
            )
            .unwrap();
        let sync = tbl.pop_next_sync().unwrap();
        tbl.finish_tsg_sync_outcome(
            &sync,
            SchedSyncOutcome::AppliedUnweightedFallback,
            true,
            true,
        );
        let sum = tbl.pid_summary(0).unwrap();
        assert_eq!(sum.policy.interleave, InterleaveLevel::High);
        assert!(sum.interleave_fallback);

        // Subdevice free clears cached subdevice_handle without dropping TSG.
        tbl.remove_object(0xc1d0_0082, 0x2080);
        let _ = tbl.attach_channel(0xc1d0_0082, 0x10, 0x30, true).unwrap();
        let ch_sync = tbl.pop_next_sync().unwrap();
        assert_eq!(ch_sync.subdevice_handle, 0);

        // Rebuilding weighted clears fallback reporting.
        tbl.sync_interleave_fallbacks(|_, _, _| false);
        assert!(!tbl.pid_summary(0).unwrap().interleave_fallback);
        assert_eq!(pol.interleave, InterleaveLevel::High);
    }

    #[test]
    fn desktop_boost_monotonic_across_all_nice_values() {
        let cfg = GlobalPolicyConfig::default_enabled();
        let mut prev_ts = u64::MAX;
        let mut prev_il = InterleaveLevel::High as u32;
        for n in -20..=19 {
            let p = policy_for(n, true, false, None, EngineKind::Graphics, cfg);
            assert!(
                p.timeslice_us <= prev_ts,
                "desktop timeslice increased at nice {n}: {} > {prev_ts}",
                p.timeslice_us
            );
            assert!(
                (p.interleave as u32) <= prev_il,
                "desktop interleave increased at nice {n}"
            );
            prev_ts = p.timeslice_us;
            prev_il = p.interleave as u32;
        }
        // Nice 0 must not exceed nice -1.
        let m1 = policy_for(-1, true, false, None, EngineKind::Graphics, cfg);
        let z0 = policy_for(0, true, false, None, EngineKind::Graphics, cfg);
        assert_eq!(m1.interleave, InterleaveLevel::High);
        assert_eq!(z0.interleave, InterleaveLevel::High);
        assert_eq!(m1.timeslice_us, 4000);
        assert_eq!(z0.timeslice_us, 4000);
        assert!(z0.timeslice_us <= m1.timeslice_us);
    }

    #[test]
    fn spoofed_comm_does_not_grant_desktop_or_high_interleave() {
        let mut tbl = GpuNiceTable::new();
        // Unprivileged process spoofs comm="kwin_wayland" -> must stay Normal (MED/1024), not Desktop!
        let spoof = tbl
            .register_tsg(
                9001,
                900,
                1000,
                b"kwin_wayland",
                false,
                0,
                1,
                0xc1d0_0090,
                0x10,
                0,
                1,
            )
            .unwrap();
        assert_eq!(spoof.class, GpuPrioClass::Normal);
        assert_eq!(spoof.interleave, InterleaveLevel::Medium);
        assert_eq!(spoof.timeslice_us, DEFAULT_TIMESLICE_US);
        assert!(!tbl.pid_summary(0).unwrap().is_desktop);
        assert!(!tbl.can_unpriv_high_interleave(9001, 900));
        assert_eq!(
            tbl.evaluate_interleave_request(
                9001,
                900,
                0xc1d0_0090,
                0x10,
                InterleaveLevel::High,
                false,
            ),
            InterleaveLevel::Medium
        );
        assert_eq!(
            tbl.preview_effective_nice(9001, 900, 0, Some(b"kwin_wayland"), false, false),
            0
        );

        // Privileged non-compositor does not automatically become desktop from cap alone.
        let priv_app = tbl
            .register_tsg(
                9002,
                901,
                0,
                b"python3",
                true,
                0,
                1,
                0xc1d0_0091,
                0x10,
                0,
                1,
            )
            .unwrap();
        assert_eq!(priv_app.class, GpuPrioClass::Normal);
        assert_eq!(priv_app.interleave, InterleaveLevel::Medium);

        // Explicit admin trust grant enables desktop boost and unprivileged HIGH interleave
        // for that compositor, and clearing to `auto` revokes it.
        assert_eq!(
            tbl.set_override_with_sample(
                9001,
                900,
                1000,
                Some(b"kwin_wayland"),
                Some(false),
                0,
                None,
                Some(true),
            )
            .unwrap(),
            1
        );
        assert!(tbl.pid_summary(0).unwrap().is_desktop);
        assert!(tbl.can_unpriv_high_interleave(9001, 900));
        let boost = tbl.pop_next_sync().unwrap();
        assert_eq!(boost.policy.class, GpuPrioClass::Desktop);
        assert_eq!(boost.policy.interleave, InterleaveLevel::High);
        assert_eq!(boost.policy.timeslice_us, 4000);
        tbl.finish_tsg_sync(&boost, true, true, true);

        assert_eq!(
            tbl.set_override(9001, 900, 1000, b"kwin_wayland", 0, None)
                .unwrap(),
            1
        );
        assert!(!tbl.pid_summary(0).unwrap().is_desktop);
        assert!(!tbl.can_unpriv_high_interleave(9001, 900));
    }

    #[test]
    fn pid_reuse_with_live_inherited_tsg_keeps_original_instance_bound() {
        let mut tbl = GpuNiceTable::new();
        // Process A (pid=5500, start_time=100) at nice 19 allocates a TSG.
        let pol_a = tbl
            .register_tsg(
                5500,
                100,
                1000,
                b"old_worker",
                false,
                19,
                1,
                0xc1d0_0055,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0055, 0x10, pol_a);
        assert_eq!(pol_a.interleave, InterleaveLevel::Low);
        assert_eq!(pol_a.timeslice_us, 256);

        // Process A exits, child keeps RM fd open (TSG 0x10 remains active), and Linux reuses
        // pid=5500 for Process B (start_time=200) at nice 0.
        // 1. Sample for Process B must NOT overwrite Process A's metadata or dirty TSG 0x10.
        assert_eq!(
            tbl.update_linux_nice_with_sample(
                5500,
                200,
                Some(1000),
                0,
                Some(b"new_app"),
                Some(false)
            ),
            0
        );
        assert!(tbl.pop_next_sync().is_none());

        // 2. Process B allocating its own TSG must get a separate PidEntry, leaving Process A's
        //    surviving TSG bound to (5500, 100) at LOW/256 us.
        let pol_b = tbl
            .register_tsg(
                5500,
                200,
                1000,
                b"new_app",
                false,
                0,
                1,
                0xc1d0_0056,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0056, 0x10, pol_b);
        assert_eq!(pol_b.interleave, InterleaveLevel::Medium);
        assert_eq!(tbl.active_pid_count(), 2);
        assert_eq!(tbl.active_tsg_count(), 2);
        assert!(tbl.pop_next_sync().is_none());

        // 3. Override on Process B (5500, 200) only affects Process B's TSG, not Process A's.
        assert_eq!(
            tbl.set_override(
                5500,
                200,
                1000,
                b"new_app",
                0,
                Some(GpuNice::new(10).unwrap())
            )
            .unwrap(),
            1
        );
        let sync_b = tbl.pop_next_sync().unwrap();
        assert_eq!(sync_b.client, 0xc1d0_0056);
        assert!(tbl.pop_next_sync().is_none());

        // Process A's surviving TSG still has nice 19 / LOW / 256 us.
        assert_eq!(tbl.query_pid_access(5500, 100).unwrap().1, 19);
        assert_eq!(tbl.query_pid_access(5500, 200).unwrap().1, 10);

        // 4. Interleave request from Process B against Process A's inherited TSG cannot hijack it.
        assert_eq!(
            tbl.evaluate_interleave_request(
                5500,
                200,
                0xc1d0_0055,
                0x10,
                InterleaveLevel::High,
                true,
            ),
            InterleaveLevel::Low
        );
        assert!(tbl.pop_next_sync().is_none());
        assert_eq!(tbl.query_pid_access(5500, 100).unwrap().1, 19);

        // Even when the exited instance (5501, 100) was at nice 0, a privileged caller on a
        // reused PID (5501, 200) must NOT set `requested_high` on the original instance.
        let pol_a2 = tbl
            .register_tsg(
                5501,
                100,
                1000,
                b"orig_app",
                false,
                0,
                1,
                0xc1d0_0057,
                0x10,
                0,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0057, 0x10, pol_a2);
        let _ = tbl.evaluate_interleave_request(
            5501,
            200,
            0xc1d0_0057,
            0x10,
            InterleaveLevel::High,
            true,
        );
        assert!(tbl.pop_next_sync().is_none());
        let sum_a2 = (0..tbl.active_pid_count())
            .filter_map(|i| tbl.pid_summary(i))
            .find(|s| s.pid == 5501)
            .unwrap();
        assert!(!sum_a2.is_desktop);
    }

    #[test]
    fn empty_and_whitespace_comm_sample_clears_desktop_eligibility() {
        let mut tbl = GpuNiceTable::new();
        let pol = tbl
            .register_tsg(
                9101,
                910,
                1000,
                b"kwin_wayland",
                true,
                0,
                1,
                0xc1d0_0092,
                0x10,
                0,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0092, 0x10, pol);
        assert!(tbl.pid_summary(0).unwrap().is_desktop);

        // No sample (None) preserves cached comm and desktop eligibility.
        assert_eq!(tbl.update_linux_nice(9101, 910, 0, None), 0);
        assert!(tbl.pid_summary(0).unwrap().is_desktop);

        // Fresh whitespace sample clears comm & desktop eligibility and queues demotion.
        assert_eq!(tbl.update_linux_nice(9101, 910, 0, Some(b"   \0")), 1);
        assert!(!tbl.pid_summary(0).unwrap().is_desktop);
        assert_eq!(trim_comm(&tbl.pid_summary(0).unwrap().comm), b"");
        let demote = tbl.pop_next_sync().unwrap();
        assert_eq!(demote.policy.interleave, InterleaveLevel::Medium);
        tbl.finish_tsg_sync(&demote, true, true, true);

        // Same distinction on allocation refresh: whitespace/empty comm clears cached desktop name.
        let pol2 = tbl
            .register_tsg(
                9102,
                911,
                1000,
                b"kwin_wayland",
                true,
                0,
                1,
                0xc1d0_0093,
                0x10,
                0,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0093, 0x10, pol2);
        let pol3 = tbl
            .register_tsg(9102, 911, 1000, b"  ", true, 0, 1, 0xc1d0_0093, 0x11, 0, 1)
            .unwrap();
        assert_eq!(pol3.interleave, InterleaveLevel::Medium);
        // Existing TSG 0x10 on the same PID must also be marked dirty for demotion.
        let sync_demote = tbl.pop_next_sync().unwrap();
        assert_eq!(sync_demote.handle, 0x10);
        assert_eq!(sync_demote.policy.interleave, InterleaveLevel::Medium);
    }

    #[test]
    fn remove_gpu_zero_does_not_clear_other_gpus() {
        let mut tbl = GpuNiceTable::new();
        let _ = tbl
            .register_tsg(9201, 920, 1000, b"g0", false, 0, 0, 0xc1d0_0094, 0x10, 0, 1)
            .unwrap();
        let _ = tbl
            .register_tsg(9202, 921, 1000, b"g1", false, 0, 1, 0xc1d0_0095, 0x10, 0, 1)
            .unwrap();
        assert_eq!(tbl.active_tsg_count(), 2);

        tbl.remove_gpu(0);
        assert_eq!(tbl.active_tsg_count(), 1);
        assert_eq!(tbl.active_pid_count(), 1);
        assert_eq!(tbl.pid_summary(0).unwrap().pid, 9202);
    }

    #[test]
    fn requested_high_requires_current_desktop_cap_and_releases_on_drop() {
        let mut tbl = GpuNiceTable::new();
        // Start without desktop cap; privileged HIGH request before first cap sample must not
        // boost until has_desktop_cap becomes true.
        let init = tbl
            .register_tsg(
                9301,
                930,
                1000,
                b"vulkan_comp",
                false,
                0,
                1,
                0xc1d0_0096,
                0x10,
                0,
                1,
            )
            .unwrap();
        assert_eq!(init.class, GpuPrioClass::Normal);
        tbl.confirm_tsg_applied(0xc1d0_0096, 0x10, init);

        let _ = tbl.evaluate_interleave_request(
            9301,
            930,
            0xc1d0_0096,
            0x10,
            InterleaveLevel::High,
            true,
        );
        assert!(!tbl.pid_summary(0).unwrap().is_desktop);
        assert_eq!(
            tbl.preview_effective_nice(9301, 930, 0, Some(b"vulkan_comp"), false, false),
            0
        );
        assert!(tbl.pop_next_sync().is_none());

        // Capability sample confirms cap -> desktop boost applies.
        assert_eq!(
            tbl.update_linux_nice_with_sample(
                9301,
                930,
                Some(1000),
                0,
                Some(b"vulkan_comp"),
                Some(true),
            ),
            1
        );
        assert!(tbl.pid_summary(0).unwrap().is_desktop);
        assert_eq!(
            tbl.preview_effective_nice(9301, 930, 0, Some(b"vulkan_comp"), true, false),
            -5
        );
        let boost = tbl.pop_next_sync().unwrap();
        assert_eq!(boost.policy.interleave, InterleaveLevel::High);
        tbl.finish_tsg_sync(&boost, true, true, true);

        // Capability dropped -> requested_high boost must stop immediately.
        assert_eq!(
            tbl.update_linux_nice_with_sample(
                9301,
                930,
                Some(1000),
                0,
                Some(b"vulkan_comp"),
                Some(false),
            ),
            1
        );
        assert!(!tbl.pid_summary(0).unwrap().is_desktop);
        assert_eq!(
            tbl.preview_effective_nice(9301, 930, 0, Some(b"vulkan_comp"), false, false),
            0
        );
        let demote = tbl.pop_next_sync().unwrap();
        assert_eq!(demote.policy.interleave, InterleaveLevel::Medium);
        assert!(demote.preempt_now);
        tbl.finish_tsg_sync(&demote, true, true, true);

        // Admin desktop grant remains independent of capability.
        assert_eq!(
            tbl.set_override_with_sample(
                9301,
                930,
                1000,
                Some(b"vulkan_comp"),
                Some(false),
                0,
                None,
                Some(true),
            )
            .unwrap(),
            1
        );
        assert!(tbl.pid_summary(0).unwrap().is_desktop);
    }

    #[test]
    fn override_only_entries_cannot_starve_active_gpu_workloads() {
        let mut tbl = GpuNiceTable::new();
        for i in 0..MAX_OVERRIDE_ONLY_PIDS {
            let pid = 10_000 + i as u32;
            let ov = GpuNice::new(15).unwrap();
            assert_eq!(
                tbl.set_override_with_sample(
                    pid,
                    pid as u64,
                    1000,
                    Some(b"pre"),
                    Some(false),
                    0,
                    Some(ov),
                    None
                )
                .unwrap(),
                0
            );
        }
        // Further override-only entry beyond MAX_OVERRIDE_ONLY_PIDS is rejected.
        assert_eq!(
            tbl.set_override_with_sample(
                20_000,
                20_000,
                1000,
                Some(b"extra"),
                Some(false),
                0,
                Some(GpuNice::new(10).unwrap()),
                None
            ),
            Err(-12)
        );
        // Active GPU workloads still have all remaining slots reserved.
        let reserved = MAX_TRACKED_PIDS - MAX_OVERRIDE_ONLY_PIDS;
        for i in 0..reserved {
            let pid = 30_000 + i as u32;
            assert!(tbl
                .register_tsg(
                    pid,
                    pid as u64,
                    1000,
                    b"worker",
                    false,
                    0,
                    1,
                    0xc1d0_1000 + i as u32,
                    0x10,
                    0,
                    1,
                )
                .is_some());
        }
        // Pre-launch override PID launching onto GPU preserves its staged override and frees an
        // override-only slot.
        let staged_pol = tbl
            .register_tsg(
                10_000,
                10_000,
                1000,
                b"pre",
                false,
                0,
                1,
                0xc1d0_2000,
                0x10,
                0,
                1,
            )
            .unwrap();
        assert_eq!(staged_pol.interleave, InterleaveLevel::Low);
        assert_eq!(staged_pol.timeslice_us, 352);
        // After an active GPU PID exits, a freed slot can accept another override-only PID.
        tbl.remove_tsg(0xc1d0_1000, 0x10);
        assert_eq!(
            tbl.set_override_with_sample(
                20_000,
                20_000,
                1000,
                Some(b"extra"),
                Some(false),
                0,
                Some(GpuNice::new(10).unwrap()),
                None
            )
            .unwrap(),
            0
        );
    }

    #[test]
    fn ambiguous_promotion_still_preempts_on_subsequent_demotion() {
        let mut tbl = GpuNiceTable::new();
        let low = tbl
            .register_tsg(
                9401,
                940,
                1000,
                b"job",
                false,
                19,
                1,
                0xc1d0_0097,
                0x10,
                0,
                1,
            )
            .unwrap();
        assert_eq!(low.interleave, InterleaveLevel::Low);
        tbl.confirm_tsg_applied(0xc1d0_0097, 0x10, low);

        // Promote to HIGH/4000 (rt/override): promotion does not preempt.
        assert_eq!(
            tbl.set_override(9401, 940, 1000, b"job", 19, Some(GpuNice::new(-5).unwrap()))
                .unwrap(),
            1
        );
        let promo = tbl.pop_next_sync().unwrap();
        assert!(promo.sched_now);
        assert!(!promo.preempt_now);
        assert_eq!(promo.policy.interleave, InterleaveLevel::High);

        // Ambiguous timeout (HIGH/4000 may have reached hardware).
        tbl.finish_tsg_sync_outcome(&promo, SchedSyncOutcome::PartialUnknown, false, true);

        // If desired policy returns to LOW/256, restore must preempt!
        assert_eq!(
            tbl.set_override(9401, 940, 1000, b"job", 19, None).unwrap(),
            1
        );
        let demote = tbl.pop_next_sync().unwrap();
        assert!(demote.sched_now);
        assert!(demote.preempt_now);
        assert_eq!(demote.policy.interleave, InterleaveLevel::Low);
        assert_eq!(demote.policy.timeslice_us, 256);
    }

    #[test]
    fn direct_timeslice_write_reconciles_applied_policy_and_restores_nice_slice() {
        let mut tbl = GpuNiceTable::new();
        let pol = tbl
            .register_tsg(
                9501,
                950,
                1000,
                b"worker",
                false,
                0,
                1,
                0xc1d0_0098,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0098, 0x10, pol);
        assert_eq!(pol.timeslice_us, DEFAULT_TIMESLICE_US);

        // Matching direct timeslice write is a clean no-op.
        tbl.reconcile_direct_timeslice_write(0xc1d0_0098, 0x10, DEFAULT_TIMESLICE_US);
        assert!(tbl.pop_next_sync().is_none());

        // Direct timeslice increase must update applied_policy and queue restoration with preempt.
        tbl.reconcile_direct_timeslice_write(0xc1d0_0098, 0x10, 8_000);
        let restore_hi = tbl.pop_next_sync().unwrap();
        assert!(restore_hi.sched_now);
        assert!(restore_hi.preempt_now);
        assert_eq!(restore_hi.policy.timeslice_us, DEFAULT_TIMESLICE_US);
        tbl.finish_tsg_sync(&restore_hi, true, true, true);
        assert!(tbl.pop_next_sync().is_none());

        // Direct timeslice decrease must also restore nice-derived timeslice (no preempt needed).
        tbl.reconcile_direct_timeslice_write(0xc1d0_0098, 0x10, 256);
        let restore_lo = tbl.pop_next_sync().unwrap();
        assert!(restore_lo.sched_now);
        assert!(!restore_lo.preempt_now);
        assert_eq!(restore_lo.policy.timeslice_us, DEFAULT_TIMESLICE_US);
    }

    #[test]
    fn direct_interleave_timeout_retains_possible_high_baseline_for_preempt() {
        let mut tbl = GpuNiceTable::new();
        tbl.set_config(GlobalPolicyConfig {
            auto_nice: true,
            desktop_boost: false,
            preempt_policy: true,
        });
        let pol = tbl
            .register_tsg(
                9601,
                960,
                1000,
                b"app",
                false,
                0,
                1,
                0xc1d0_0099,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0099, 0x10, pol);
        assert_eq!(pol.interleave, InterleaveLevel::Medium);

        // Privileged HIGH direct write times out ambiguously -> retains HIGH in baseline_policy.
        tbl.invalidate_tsg_by_obj(0xc1d0_0099, 0x10, Some(InterleaveLevel::High));
        let restore = tbl.pop_next_sync().unwrap();
        assert!(restore.sched_now);
        assert!(restore.preempt_now);
        assert_eq!(restore.policy.interleave, InterleaveLevel::Medium);
        assert_eq!(restore.policy.timeslice_us, DEFAULT_TIMESLICE_US);
    }

    #[test]
    fn ambiguous_preempt_timeout_backs_off_and_retries_with_bwait() {
        let mut tbl = GpuNiceTable::new();
        let init = tbl
            .register_tsg(
                9701,
                970,
                1000,
                b"job",
                false,
                0,
                1,
                0xc1d0_009a,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_009a, 0x10, init);

        // Demote to nice +19 -> sched_now + nonblocking preempt_now (preempt_wait = false).
        assert_eq!(tbl.update_linux_nice(9701, 970, 19, None), 1);
        let demote = tbl.pop_next_sync().unwrap();
        assert!(demote.sched_now && demote.preempt_now && !demote.preempt_wait);

        // Scheduling succeeded, but CMD_TSG_PREEMPT timed out ambiguously.
        tbl.finish_tsg_sync_result(
            &demote,
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::AmbiguousTimeout,
            true,
        );
        // Immediate drain must NOT immediately retry another nonblocking preempt.
        assert!(tbl.pop_next_sync().is_none());

        // Ticking backoff fewer than PREEMPT_AMBIGUOUS_BACKOFF times keeps it deferred.
        for _ in 0..(PREEMPT_AMBIGUOUS_BACKOFF - 1) {
            tbl.tick_preempt_backoffs();
            assert!(tbl.pop_next_sync().is_none());
        }
        // Final tick makes it ready with bounded-wait completion (`preempt_wait = true`).
        tbl.tick_preempt_backoffs();
        let retry = tbl.pop_next_sync().unwrap();
        assert!(!retry.sched_now);
        assert!(retry.preempt_now);
        assert!(retry.preempt_wait);

        // Once bounded-wait preempt succeeds, no further sync remains and future preempts use bWait=0.
        tbl.finish_tsg_sync_result(
            &retry,
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
        );
        assert!(tbl.pop_next_sync().is_none());
    }

    #[test]
    fn circular_drain_cursor_prevents_starvation_after_gpu_timeout() {
        let mut tbl = GpuNiceTable::new();
        // Register two TSGs on GPU 1 in slots 0 and 1.
        for slot_h in [0x10u32, 0x11] {
            let p = tbl
                .register_tsg(
                    9800 + slot_h,
                    980 + u64::from(slot_h),
                    1000,
                    b"job",
                    false,
                    0,
                    1,
                    0xc1d0_009b,
                    slot_h,
                    0,
                    9,
                )
                .unwrap();
            tbl.confirm_tsg_applied(0xc1d0_009b, slot_h, p);
        }
        // Mark both dirty.
        assert_eq!(tbl.update_linux_nice(9816, 996, 19, None), 1);
        assert_eq!(tbl.update_linux_nice(9817, 997, 19, None), 1);

        // Pass 1 starts at cursor 0, pops slot 0 (0x10), times out GPU 1, rotates cursor to 1.
        let mut cursor = tbl.drain_cursor();
        let mut remaining = MAX_TRACKED_TSGS;
        let mut gpu1_blocked = false;
        let (s0, a0) = tbl
            .pop_next_sync_circular(&mut cursor, &mut remaining, |_| !gpu1_blocked)
            .unwrap();
        assert_eq!(s0, 0);
        assert_eq!(a0.handle, 0x10);
        tbl.finish_tsg_sync_outcome(&a0, SchedSyncOutcome::PartialUnknown, false, true);
        gpu1_blocked = true;
        assert!(tbl
            .pop_next_sync_circular(&mut cursor, &mut remaining, |_| !gpu1_blocked)
            .is_none());
        tbl.set_drain_cursor((s0 + 1) % MAX_TRACKED_TSGS);

        // Pass 2 starts at rotated cursor 1 -> reaches slot 1 (0x11) before wrapping to slot 0!
        let mut cursor2 = tbl.drain_cursor();
        let mut remaining2 = MAX_TRACKED_TSGS;
        let (s1, a1) = tbl
            .pop_next_sync_circular(&mut cursor2, &mut remaining2, |_| true)
            .unwrap();
        assert_eq!(s1, 1);
        assert_eq!(a1.handle, 0x11);
        tbl.finish_tsg_sync_outcome(&a1, SchedSyncOutcome::Applied, true, true);
    }

    #[test]
    fn ex_tsg_overrides_respect_sixteen_entry_reserve() {
        let mut tbl = GpuNiceTable::new();
        // 64 live processes each register a TSG and set an override, then close their TSGs.
        for i in 0..MAX_TRACKED_PIDS {
            let pid = 40_000 + i as u32;
            let client = 0xc1d0_4000 + i as u32;
            assert!(tbl
                .register_tsg(pid, pid as u64, 1000, b"proc", false, 0, 1, client, 0x10, 0, 1,)
                .is_some());
            assert_eq!(
                tbl.set_override(
                    pid,
                    pid as u64,
                    1000,
                    b"proc",
                    0,
                    Some(GpuNice::new(10).unwrap())
                )
                .unwrap(),
                1
            );
        }
        assert_eq!(tbl.active_pid_count(), MAX_TRACKED_PIDS);
        for i in 0..MAX_TRACKED_PIDS {
            tbl.remove_tsg(0xc1d0_4000 + i as u32, 0x10);
        }
        assert_eq!(tbl.active_tsg_count(), 0);
        // Inactive override-only entries must be capped at MAX_OVERRIDE_ONLY_PIDS (16).
        assert_eq!(tbl.active_pid_count(), MAX_OVERRIDE_ONLY_PIDS);

        // All remaining 48 slots are available for new active GPU workloads.
        let reserved = MAX_TRACKED_PIDS - MAX_OVERRIDE_ONLY_PIDS;
        for i in 0..reserved {
            let pid = 50_000 + i as u32;
            assert!(tbl
                .register_tsg(
                    pid,
                    pid as u64,
                    1000,
                    b"new_gpu",
                    false,
                    0,
                    1,
                    0xc1d0_5000 + i as u32,
                    0x10,
                    0,
                    1,
                )
                .is_some());
        }
    }

    #[test]
    fn allocation_metadata_refresh_queues_existing_tsg_updates_only_on_policy_change() {
        let mut tbl = GpuNiceTable::new();
        let pol1 = tbl
            .register_tsg(
                6101,
                610,
                1000,
                b"blender",
                false,
                0,
                1,
                0xc1d0_6100,
                0x10,
                0x20,
                1,
            )
            .unwrap();
        assert_eq!(pol1.interleave, InterleaveLevel::Medium);
        tbl.confirm_tsg_applied(0xc1d0_6100, 0x10, pol1);
        assert!(tbl.pop_next_sync().is_none());

        // Second TSG registration with unchanged metadata must leave TSG 0x10 clean.
        let pol2 = tbl
            .register_tsg(
                6101,
                610,
                1000,
                b"blender",
                false,
                0,
                1,
                0xc1d0_6100,
                0x11,
                0x20,
                1,
            )
            .unwrap();
        assert_eq!(pol2, pol1);
        tbl.confirm_tsg_applied(0xc1d0_6100, 0x11, pol2);
        assert!(tbl.pop_next_sync().is_none());

        // Third TSG registration observes Linux nice changed 0 -> +19: new TSG gets LOW/256
        // AND existing TSGs (0x10, 0x11) must be queued for demotion with preempt_now.
        let pol3 = tbl
            .register_tsg(
                6101,
                610,
                1000,
                b"blender",
                false,
                19,
                1,
                0xc1d0_6100,
                0x12,
                0x20,
                1,
            )
            .unwrap();
        assert_eq!(pol3.interleave, InterleaveLevel::Low);
        assert_eq!(pol3.timeslice_us, 256);
        tbl.confirm_tsg_applied(0xc1d0_6100, 0x12, pol3);

        let s1 = tbl.pop_next_sync().unwrap();
        assert!(s1.handle == 0x10 || s1.handle == 0x11);
        assert!(s1.sched_now && s1.preempt_now);
        assert_eq!(s1.policy.interleave, InterleaveLevel::Low);
        assert_eq!(s1.policy.timeslice_us, 256);
        tbl.finish_tsg_sync(&s1, true, true, true);

        let s2 = tbl.pop_next_sync().unwrap();
        assert_eq!(s2.handle, if s1.handle == 0x10 { 0x11 } else { 0x10 });
        assert!(s2.sched_now && s2.preempt_now);
        tbl.finish_tsg_sync(&s2, true, true, true);
        assert!(tbl.pop_next_sync().is_none());
    }

    #[test]
    fn tsg_allocated_before_subdevice_applies_channel_preempt_after_resolution() {
        let mut tbl = GpuNiceTable::new();
        // TSG allocated on Graphics engine before any 0x2080 subdevice exists -> subdevice_handle = 0.
        let init = tbl
            .register_tsg(
                6201,
                620,
                1000,
                b"vkcube",
                false,
                0,
                1,
                0xc1d0_6200,
                0x10,
                0,
                1, // GR0
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_6200, 0x10, init);

        // Channel + 3D GR object (is_compute_heavy = false) attached while subdevice is still 0.
        assert!(tbl.attach_channel(0xc1d0_6200, 0x10, 0x30, false).is_some());
        let (sub0, chan, gr_pol) = tbl
            .attach_channel_by_handle(0xc1d0_6200, 0x30, false)
            .unwrap();
        assert_eq!(sub0, 0);
        assert_eq!(chan, 0x30);
        assert_eq!(gr_pol.gfx_preempt_mode, GfxPreemptMode::Gfxp);
        assert!(
            tbl.channel_preempt_state(0xc1d0_6200, 0x30)
                .unwrap()
                .has_gr_object
        );

        // Once subdevice 0x2080 is allocated and resolved, drain delivers channel_preempt_now.
        tbl.set_tsg_subdevice(0xc1d0_6200, 0x10, 0x2080);
        let sync = tbl.pop_next_sync().unwrap();
        assert_eq!(sync.subdevice_handle, 0x2080);
        assert!(sync.channel_preempt_now);
        assert_eq!(sync.policy.gfx_preempt_mode, GfxPreemptMode::Gfxp);
        tbl.record_channel_preempt_result(
            0xc1d0_6200,
            0x30,
            Some(ChannelModeWriteResult::Applied(GfxPreemptMode::Gfxp)),
            Some(ChannelModeWriteResult::Applied(ComputePreemptMode::Cilp)),
        );
        tbl.finish_tsg_sync(&sync, true, true, true);
        assert!(tbl.pop_next_sync().is_none());
    }

    #[test]
    fn dead_and_stale_pid_revoke_cap_desktop_priority_but_preserve_admin_grant() {
        let mut tbl = GpuNiceTable::new();
        // Compositor with CAP_SYS_NICE (`has_desktop_cap = true`) gets Desktop HIGH/4000.
        let init = tbl
            .register_tsg(
                7101,
                710,
                1000,
                b"kwin_wayland",
                true,
                0,
                1,
                0xc1d0_7100,
                0x10,
                0,
                1,
            )
            .unwrap();
        assert_eq!(init.class, GpuPrioClass::Desktop);
        assert_eq!(init.interleave, InterleaveLevel::High);
        tbl.confirm_tsg_applied(0xc1d0_7100, 0x10, init);

        // Process exits while an inherited-FD client keeps TSG 0x10 alive (`active_tsgs == 1`).
        tbl.retire_dead_pid(7101);
        // Identity binding remains, capability-based desktop priority is revoked, and demotion queues.
        assert!(tbl.query_pid_access(7101, 710).is_some());
        let demote = tbl.pop_next_sync().unwrap();
        assert_eq!(demote.policy.class, GpuPrioClass::Normal);
        assert_eq!(demote.policy.interleave, InterleaveLevel::Medium);
        assert_eq!(demote.policy.timeslice_us, DEFAULT_TIMESLICE_US);
        assert!(demote.preempt_now);
        tbl.finish_tsg_sync(&demote, true, true, true);

        // Stale PID reuse path also revokes capability-based desktop priority on surviving TSGs.
        let init2 = tbl
            .register_tsg(
                7102,
                711,
                1000,
                b"sway",
                true,
                0,
                1,
                0xc1d0_7101,
                0x11,
                0,
                1,
            )
            .unwrap();
        assert_eq!(init2.class, GpuPrioClass::Desktop);
        tbl.confirm_tsg_applied(0xc1d0_7101, 0x11, init2);
        tbl.retire_if_stale_pid(7102, 999);
        assert!(tbl.query_pid_access(7102, 711).is_some());
        let demote2 = tbl.pop_next_sync().unwrap();
        assert_eq!(demote2.handle, 0x11);
        assert_eq!(demote2.policy.class, GpuPrioClass::Normal);
        tbl.finish_tsg_sync(&demote2, true, true, true);

        // Explicit administrator `desktop` grant survives process exit/PID reuse.
        let init3 = tbl
            .register_tsg(
                7103,
                712,
                1000,
                b"custom_comp",
                true,
                0,
                1,
                0xc1d0_7102,
                0x12,
                0,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_7102, 0x12, init3);
        assert_eq!(
            tbl.set_override_with_sample(
                7103,
                712,
                1000,
                Some(b"custom_comp"),
                Some(true),
                0,
                None,
                Some(true),
            )
            .unwrap(),
            1
        );
        let boost3 = tbl.pop_next_sync().unwrap();
        assert_eq!(boost3.policy.class, GpuPrioClass::Desktop);
        tbl.finish_tsg_sync(&boost3, true, true, true);
        tbl.retire_dead_pid(7103);
        assert!(tbl.pop_next_sync().is_none());
        assert_eq!(
            tbl.pid_summary(2).unwrap().policy.class,
            GpuPrioClass::Desktop
        );
    }

    #[test]
    fn rejected_or_partial_promotion_preserves_ambiguous_preempt_backoff() {
        for outcome in [
            SchedSyncOutcome::UnchangedFailed,
            SchedSyncOutcome::PartialUnknown,
        ] {
            let mut tbl = GpuNiceTable::new();
            let init = tbl
                .register_tsg(
                    7201,
                    720,
                    1000,
                    b"job",
                    false,
                    0,
                    1,
                    0xc1d0_7200,
                    0x10,
                    0,
                    9,
                )
                .unwrap();
            tbl.confirm_tsg_applied(0xc1d0_7200, 0x10, init);

            // Demote to +19 and incur an ambiguous preempt timeout (sets backoff = 4).
            assert_eq!(tbl.update_linux_nice(7201, 720, 19, None), 1);
            let demote = tbl.pop_next_sync().unwrap();
            tbl.finish_tsg_sync_result(
                &demote,
                SchedSyncOutcome::Applied,
                PreemptSyncOutcome::AmbiguousTimeout,
                true,
            );
            assert!(tbl.pop_next_sync().is_none());

            // Advance one periodic tick (backoff = 3 remaining).
            tbl.tick_preempt_backoffs();
            assert!(tbl.pop_next_sync().is_none());

            // Promote to nice -10 -> pops promotion without preempt, then scheduling fails/partials.
            assert_eq!(tbl.update_linux_nice(7201, 720, -10, None), 1);
            let promo = tbl.pop_next_sync().unwrap();
            assert!(promo.sched_now && !promo.preempt_now);
            assert_eq!(promo.prev_preempt_backoff, PREEMPT_AMBIGUOUS_BACKOFF - 1);
            tbl.finish_tsg_sync_result(&promo, outcome, PreemptSyncOutcome::Rejected, true);

            // Desired policy returns to +19 before the remaining 3 backoff ticks elapse.
            let _ = tbl.update_linux_nice(7201, 720, 19, None);
            if outcome == SchedSyncOutcome::UnchangedFailed {
                // Applied policy is still LOW, so only the backed-off completion preempt remains
                // and must NOT fire immediately.
                assert!(tbl.pop_next_sync().is_none());
                for _ in 0..(PREEMPT_AMBIGUOUS_BACKOFF - 2) {
                    tbl.tick_preempt_backoffs();
                    assert!(tbl.pop_next_sync().is_none());
                }
                tbl.tick_preempt_backoffs();
                let retry = tbl.pop_next_sync().unwrap();
                assert!(retry.preempt_now && retry.preempt_wait);
            } else {
                // PartialUnknown rewrites scheduling to LOW (`sched_now`), while still deferring
                // the completion preempt until the remaining 3 backoff ticks elapse.
                let resync = tbl.pop_next_sync().unwrap();
                assert!(resync.sched_now);
                assert!(!resync.preempt_now);
                tbl.finish_tsg_sync_result(
                    &resync,
                    SchedSyncOutcome::Applied,
                    PreemptSyncOutcome::Applied,
                    true,
                );
                assert!(tbl.pop_next_sync().is_none());
                for _ in 0..(PREEMPT_AMBIGUOUS_BACKOFF - 2) {
                    tbl.tick_preempt_backoffs();
                    assert!(tbl.pop_next_sync().is_none());
                }
                tbl.tick_preempt_backoffs();
                let retry = tbl.pop_next_sync().unwrap();
                assert!(retry.preempt_now && retry.preempt_wait);
            }
        }
    }

    #[test]
    fn direct_ctxsw_preempt_observation_preserves_explicit_wfi_and_unselected_fields() {
        // Explicit compute WFI (flags=1, cilp_mode=0) preserves Wfi and leaves gfx unselected.
        assert_eq!(
            direct_ctxsw_preempt_observation(1, 1, 0),
            (None, Some(ComputePreemptMode::Wfi))
        );
        // Explicit gfx WFI (flags=2, gfxp_mode=0) preserves Wfi and leaves compute unselected.
        assert_eq!(
            direct_ctxsw_preempt_observation(2, 0, 2),
            (Some(GfxPreemptMode::Wfi), None)
        );
        // flags=0 selects neither field.
        assert_eq!(direct_ctxsw_preempt_observation(0, 1, 2), (None, None));
        // flags=3 selects both fields including explicit Wfi.
        assert_eq!(
            direct_ctxsw_preempt_observation(3, 0, 0),
            (Some(GfxPreemptMode::Wfi), Some(ComputePreemptMode::Wfi))
        );
    }

    #[test]
    fn manual_drain_without_tick_preserves_preempt_backoff_while_applying_other_updates() {
        let mut tbl = GpuNiceTable::new();
        let p0 = tbl
            .register_tsg(
                7301,
                730,
                1000,
                b"job1",
                false,
                0,
                1,
                0xc1d0_7300,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_7300, 0x10, p0);
        let p1 = tbl
            .register_tsg(
                7302,
                731,
                1000,
                b"job2",
                false,
                0,
                1,
                0xc1d0_7301,
                0x11,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_7301, 0x11, p1);

        // TSG 0x10 incurs an ambiguous preempt timeout -> backoff = PREEMPT_AMBIGUOUS_BACKOFF (4).
        assert_eq!(tbl.update_linux_nice(7301, 730, 19, None), 1);
        let demote = tbl.pop_next_sync().unwrap();
        tbl.finish_tsg_sync_result(
            &demote,
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::AmbiguousTimeout,
            true,
        );

        // TSG 0x11 has a ready scheduling update.
        assert_eq!(tbl.update_linux_nice(7302, 731, 10, None), 1);

        // Simulate 10 manual `sync` drains (no `tick_preempt_backoffs()`): ready update on 0x11
        // applies immediately, while 0x10's backoff never advances and never pops prematurely.
        for i in 0..10 {
            if i == 0 {
                let act = tbl.pop_next_sync().unwrap();
                assert_eq!(act.handle, 0x11);
                tbl.finish_tsg_sync(&act, true, true, true);
            } else {
                assert!(tbl.pop_next_sync().is_none());
            }
        }

        // Only PREEMPT_AMBIGUOUS_BACKOFF periodic worker ticks make 0x10 pop its bWait preempt.
        for _ in 0..(PREEMPT_AMBIGUOUS_BACKOFF - 1) {
            tbl.tick_preempt_backoffs();
            assert!(tbl.pop_next_sync().is_none());
        }
        tbl.tick_preempt_backoffs();
        let retry = tbl.pop_next_sync().unwrap();
        assert_eq!(retry.handle, 0x10);
        assert!(retry.preempt_now && retry.preempt_wait);
    }

    #[test]
    fn successful_promotion_preserves_outstanding_preempt_state() {
        // Case 1: Re-demotion while remaining backoff ticks are still active defers preempt,
        // then uses bounded-wait (bWait = true) once remaining backoff expires.
        let mut tbl = GpuNiceTable::new();
        let init = tbl
            .register_tsg(
                7301,
                730,
                1000,
                b"job",
                false,
                0,
                1,
                0xc1d0_7300,
                0x10,
                0,
                9,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_7300, 0x10, init);

        // Demote to +19 -> nonblocking preempt times out ambiguously (backoff = 4).
        assert_eq!(tbl.update_linux_nice(7301, 730, 19, None), 1);
        let demote = tbl.pop_next_sync().unwrap();
        assert!(demote.preempt_now && !demote.preempt_wait);
        tbl.finish_tsg_sync_result(
            &demote,
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::AmbiguousTimeout,
            true,
        );

        // One tick elapses (3 remaining), then promote to -10 and succeed.
        tbl.tick_preempt_backoffs();
        assert_eq!(tbl.update_linux_nice(7301, 730, -10, None), 1);
        let promo = tbl.pop_next_sync().unwrap();
        assert!(promo.sched_now && !promo.preempt_now);
        tbl.finish_tsg_sync_result(
            &promo,
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
        );
        assert!(tbl.pop_next_sync().is_none());

        // Re-demote to +19 during remaining backoff -> applies scheduling without firing another
        // nonblocking preempt.
        assert_eq!(tbl.update_linux_nice(7301, 730, 19, None), 1);
        let redemote = tbl.pop_next_sync().unwrap();
        assert!(redemote.sched_now && !redemote.preempt_now);
        tbl.finish_tsg_sync_result(
            &redemote,
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
        );
        for _ in 0..(PREEMPT_AMBIGUOUS_BACKOFF - 2) {
            tbl.tick_preempt_backoffs();
            assert!(tbl.pop_next_sync().is_none());
        }
        tbl.tick_preempt_backoffs();
        let retry = tbl.pop_next_sync().unwrap();
        assert!(!retry.sched_now && retry.preempt_now && retry.preempt_wait);

        // Case 2: Re-demotion after all backoff ticks expire while still promoted issues no preempt
        // during promotion, and uses bounded-wait (bWait = true) on the next demotion.
        let mut tbl2 = GpuNiceTable::new();
        let init2 = tbl2
            .register_tsg(
                7302,
                731,
                1000,
                b"job2",
                false,
                0,
                1,
                0xc1d0_7301,
                0x20,
                0,
                9,
            )
            .unwrap();
        tbl2.confirm_tsg_applied(0xc1d0_7301, 0x20, init2);
        assert_eq!(tbl2.update_linux_nice(7302, 731, 19, None), 1);
        let d2 = tbl2.pop_next_sync().unwrap();
        tbl2.finish_tsg_sync_result(
            &d2,
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::AmbiguousTimeout,
            true,
        );
        assert_eq!(tbl2.update_linux_nice(7302, 731, -10, None), 1);
        let p2 = tbl2.pop_next_sync().unwrap();
        assert!(!p2.preempt_now);
        tbl2.finish_tsg_sync_result(
            &p2,
            SchedSyncOutcome::Applied,
            PreemptSyncOutcome::Applied,
            true,
        );
        for _ in 0..(PREEMPT_AMBIGUOUS_BACKOFF + 2) {
            tbl2.tick_preempt_backoffs();
            assert!(tbl2.pop_next_sync().is_none());
        }
        assert_eq!(tbl2.update_linux_nice(7302, 731, 19, None), 1);
        let d3 = tbl2.pop_next_sync().unwrap();
        assert!(d3.sched_now && d3.preempt_now && d3.preempt_wait);
    }

    #[test]
    fn rejects_ambiguous_retired_pid_lookup_while_preserving_exact_start_time() {
        let mut tbl = GpuNiceTable::new();
        let _ = tbl
            .register_tsg(
                1234,
                100,
                1000,
                b"old_a",
                false,
                0,
                1,
                0xc1d0_0010,
                0x10,
                0,
                1,
            )
            .unwrap();
        let _ = tbl
            .register_tsg(
                1234,
                200,
                1000,
                b"old_b",
                false,
                19,
                1,
                0xc1d0_0020,
                0x10,
                0,
                1,
            )
            .unwrap();

        // Both instances retired (no live task -> start_time == 0): must reject ambiguous query/write.
        assert_eq!(tbl.query_pid_access(1234, 0), None);
        assert_eq!(
            tbl.set_override_with_sample(
                1234,
                0,
                1000,
                None,
                None,
                0,
                Some(GpuNice::clamp(10)),
                None
            ),
            Err(-3)
        );
        // Both summaries are flagged as ambiguous_pid.
        let s0 = tbl.pid_summary(0).unwrap();
        let s1 = tbl.pid_summary(1).unwrap();
        assert!(s0.ambiguous_pid);
        assert!(s1.ambiguous_pid);

        // Exact start_time matching still resolves the exact live/retired instance.
        assert_eq!(tbl.query_pid_access(1234, 200), Some((1000, 19, 19, false)));
        assert_eq!(
            tbl.set_override_with_sample(
                1234,
                200,
                1000,
                None,
                None,
                19,
                Some(GpuNice::clamp(5)),
                None
            ),
            Ok(1)
        );
        assert_eq!(tbl.query_pid_access(1234, 100), Some((1000, 0, 0, false)));

        // Once only one retained instance remains for that PID, start_time == 0 uniquely resolves it.
        tbl.remove_client(0xc1d0_0010);
        assert_eq!(tbl.query_pid_access(1234, 0), Some((1000, 5, 19, true)));
        assert!(!tbl.pid_summary(0).unwrap().ambiguous_pid);
    }

    #[test]
    fn direct_write_preserves_pending_preempt_until_desired_promotion_succeeds() {
        let mut tbl = GpuNiceTable::new();
        let init = tbl
            .register_tsg(
                9001,
                900,
                1000,
                b"render",
                false,
                0,
                1,
                0xc1d0_0090,
                0x10,
                0,
                1,
            )
            .unwrap();
        tbl.confirm_tsg_applied(0xc1d0_0090, 0x10, init);

        // Demote to nice +15 -> LOW / 352 us; scheduling succeeds, preempt is rejected.
        assert_eq!(tbl.update_linux_nice(9001, 900, 15, None), 1);
        let demote = tbl.pop_next_sync().unwrap();
        assert!(demote.sched_now && demote.preempt_now);
        assert_eq!(demote.policy.interleave, InterleaveLevel::Low);
        assert_eq!(demote.policy.timeslice_us, 352);
        tbl.finish_tsg_sync_outcome(&demote, SchedSyncOutcome::Applied, false, true);

        // Direct timeslice write sets 256 us (changes baseline/applied, NOT desired LOW/352 us).
        tbl.reconcile_direct_timeslice_write(0xc1d0_0090, 0x10, 256);

        // Next pop restores LOW/352 us and MUST retain preempt_now because 352 us's preempt never ran!
        let restore = tbl.pop_next_sync().unwrap();
        assert!(restore.sched_now);
        assert_eq!(restore.policy.timeslice_us, 352);
        assert!(restore.preempt_now);
        tbl.finish_tsg_sync_outcome(&restore, SchedSyncOutcome::Applied, false, true);

        // Unsuccessful promotion to MED/1024 must preserve the pending preempt.
        assert_eq!(tbl.update_linux_nice(9001, 900, 0, None), 1);
        let promote_fail = tbl.pop_next_sync().unwrap();
        assert!(promote_fail.sched_now && !promote_fail.preempt_now);
        tbl.finish_tsg_sync_outcome(
            &promote_fail,
            SchedSyncOutcome::UnchangedFailed,
            false,
            true,
        );

        // Successful promotion to MED/1024 cancels the superseded LOW/352 pending preempt.
        let promote_ok = tbl.pop_next_sync().unwrap();
        assert!(promote_ok.sched_now && !promote_ok.preempt_now);
        tbl.finish_tsg_sync_outcome(&promote_ok, SchedSyncOutcome::Applied, true, true);
        assert!(tbl.pop_next_sync().is_none());
    }

    #[test]
    fn initial_partial_unknown_retains_attempted_baseline_for_subsequent_demotion_preempt() {
        let mut tbl = GpuNiceTable::new();
        let desk = tbl
            .register_tsg(
                9002,
                902,
                1000,
                b"job",
                false,
                -5,
                1,
                0xc1d0_0091,
                0x10,
                0,
                1,
            )
            .unwrap();
        assert_eq!(desk.interleave, InterleaveLevel::High);
        assert_eq!(desk.timeslice_us, 4000);

        // Allocation-time sync hit PartialUnknown (e.g., HIGH interleave succeeded, 4000us timed out).
        tbl.mark_tsg_partial_unknown(0xc1d0_0091, 0x10, desk);

        // Process returns to nice 0 (MED/1024) before next drain: must still emit preempt_now
        // because HIGH may already be active on hardware!
        assert_eq!(tbl.update_linux_nice(9002, 902, 0, None), 1);
        let sync = tbl.pop_next_sync().unwrap();
        assert!(sync.sched_now);
        assert_eq!(sync.policy.interleave, InterleaveLevel::Medium);
        assert_eq!(sync.policy.timeslice_us, 1024);
        assert!(sync.preempt_now);
    }

    #[test]
    fn pid_summary_applied_preempt_reports_supported_and_applied_modes() {
        let mut tbl = GpuNiceTable::new();

        // 1. Local Pre-GSP graphics TSG (`channel_preempt_supported = false`) reports WFI,
        //    even though requested policy has `Gfxp` / `Cilp`.
        let local_pol = tbl
            .register_tsg(
                9101,
                911,
                1000,
                b"gv100_gl",
                false,
                0,
                1,
                0xc1d0_9101,
                0x10,
                0,
                1, // GR0
            )
            .unwrap();
        assert_eq!(local_pol.gfx_preempt_mode, GfxPreemptMode::Gfxp);
        tbl.set_tsg_channel_preempt_supported(0xc1d0_9101, 0x10, false);
        let _ = tbl.attach_channel(0xc1d0_9101, 0x10, 0x30, true).unwrap();
        let s_local = tbl.pid_summary(0).unwrap();
        assert_eq!(s_local.applied_preempt, PreemptionHint::WFI);

        // 2. Background CE-only TSG (`nice +19`, Copy engine, no GR object) reports WFI.
        let ce_pol = tbl
            .register_tsg(
                9102,
                912,
                1000,
                b"h2d_copy",
                false,
                19,
                1,
                0xc1d0_9102,
                0x11,
                0x20,
                9, // CE0
            )
            .unwrap();
        assert_eq!(ce_pol.gfx_preempt_mode, GfxPreemptMode::Gfxp);
        let _ = tbl.attach_channel(0xc1d0_9102, 0x11, 0x31, false).unwrap();
        let s_ce = tbl.pid_summary(1).unwrap();
        assert_eq!(s_ce.applied_preempt, PreemptionHint::WFI);

        // 3. GSP-RM Graphics TSG + coexisting CE TSG:
        //    - Before 0x2080_1210 succeeds -> WFI
        //    - Partial apply (GFXP rejected, CILP applied) -> WFI/CILP
        //    - Confirmed GFXP/CILP -> GFXP/CILP (and CE-only TSG does not drag it down)
        //    - Adding a second unconfirmed GR channel -> conservative WFI until confirmed
        let _ = tbl
            .register_tsg(
                9103,
                913,
                1000,
                b"kwin_wayland",
                true,
                0,
                1,
                0xc1d0_9103,
                0x12,
                0x20,
                9, // CE0 first in slot order
            )
            .unwrap();
        let _ = tbl.attach_channel(0xc1d0_9103, 0x12, 0x32, false).unwrap();
        let _ = tbl
            .register_tsg(
                9103,
                913,
                1000,
                b"kwin_wayland",
                true,
                0,
                1,
                0xc1d0_9103,
                0x13,
                0x20,
                1, // GR0
            )
            .unwrap();
        let _ = tbl.attach_channel(0xc1d0_9103, 0x13, 0x33, true).unwrap();
        assert_eq!(
            tbl.pid_summary(2).unwrap().applied_preempt,
            PreemptionHint::WFI
        );

        tbl.record_channel_preempt_result(
            0xc1d0_9103,
            0x33,
            Some(ChannelModeWriteResult::Rejected),
            Some(ChannelModeWriteResult::Applied(ComputePreemptMode::Cilp)),
        );
        assert_eq!(
            tbl.pid_summary(2).unwrap().applied_preempt,
            PreemptionHint {
                gfx: GfxPreemptMode::Wfi,
                compute: ComputePreemptMode::Cilp,
            }
        );

        tbl.record_channel_preempt_result(
            0xc1d0_9103,
            0x33,
            Some(ChannelModeWriteResult::Applied(GfxPreemptMode::Gfxp)),
            None,
        );
        assert_eq!(
            tbl.pid_summary(2).unwrap().applied_preempt,
            PreemptionHint::FINE_GRAINED
        );

        let _ = tbl.attach_channel(0xc1d0_9103, 0x13, 0x34, true).unwrap();
        assert_eq!(
            tbl.pid_summary(2).unwrap().applied_preempt,
            PreemptionHint::WFI
        );
        tbl.record_channel_preempt_result(
            0xc1d0_9103,
            0x34,
            Some(ChannelModeWriteResult::Applied(GfxPreemptMode::Gfxp)),
            Some(ChannelModeWriteResult::Applied(ComputePreemptMode::Cilp)),
        );
        assert_eq!(
            tbl.pid_summary(2).unwrap().applied_preempt,
            PreemptionHint::FINE_GRAINED
        );
    }

    #[test]
    fn interleave_level_access_matches_580_615_vs_620_tables() {
        // Out-of-range levels are always rejected.
        assert!(!interleave_level_permitted(false, 3, 1, true, true));
        assert!(!interleave_level_permitted(false, 1, 3, true, true));

        // Privileged callers (CAP_SYS_NICE / CAP_SYS_ADMIN) are always permitted for 0..=2.
        for req in 0..=2 {
            for table_nice in [true, false] {
                assert!(interleave_level_permitted(
                    table_nice, req, req, true, false
                ));
            }
        }

        // 580 / 615 (table_requires_nice = true): unprivileged LOW/MEDIUM denied, HIGH needs boost.
        assert!(!interleave_level_permitted(true, 0, 0, false, false));
        assert!(!interleave_level_permitted(true, 1, 1, false, false));
        assert!(!interleave_level_permitted(true, 2, 1, false, false));
        assert!(!interleave_level_permitted(true, 2, 2, false, false));
        assert!(interleave_level_permitted(true, 2, 2, false, true));

        // 620 / 621 (table_requires_nice = false): unprivileged LOW/MEDIUM permitted; HIGH still
        // denied unless CAP_SYS_NICE or can_unpriv_high (even if policy clamped eff_level to 1).
        assert!(interleave_level_permitted(false, 0, 0, false, false));
        assert!(interleave_level_permitted(false, 0, 1, false, false));
        assert!(interleave_level_permitted(false, 1, 1, false, false));
        assert!(!interleave_level_permitted(false, 2, 1, false, false));
        assert!(!interleave_level_permitted(false, 2, 2, false, false));
        assert!(!interleave_level_permitted(false, 1, 2, false, false));
        assert!(interleave_level_permitted(false, 2, 2, false, true));
        assert!(interleave_level_permitted(false, 1, 2, false, true));

        // Verify live control table flags and level>2 / RPC error statuses across 580, 615, 620, 621.
        assert_eq!(
            interleave_invalid_level_status(true),
            crate::rmapi::status::NOT_SUPPORTED
        );
        assert_eq!(
            interleave_invalid_level_status(false),
            crate::rmapi::status::INVALID_ARGUMENT
        );
        assert_eq!(
            interleave_rpc_error_status(true, crate::rmapi::status::INVALID_ARGUMENT),
            crate::rmapi::status::NOT_SUPPORTED
        );
        assert_eq!(
            interleave_rpc_error_status(false, crate::rmapi::status::INVALID_ARGUMENT),
            crate::rmapi::status::INVALID_ARGUMENT
        );
        for cmd in [
            CMD_TSG_SET_INTERLEAVE_LEVEL,
            CMD_CHANNEL_SET_INTERLEAVE_LEVEL,
        ] {
            crate::profile::set_thread_override(Some(None));
            assert!(interleave_table_requires_nice(cmd), "580 {cmd:#x}");

            crate::profile::set_thread_override(Some(Some(&crate::profile::v615_71_09::PROFILE)));
            assert!(interleave_table_requires_nice(cmd), "615 {cmd:#x}");

            crate::profile::set_thread_override(Some(Some(&crate::profile::v620_85_02::PROFILE)));
            assert!(!interleave_table_requires_nice(cmd), "620 {cmd:#x}");

            crate::profile::set_thread_override(Some(Some(&crate::profile::v621_73_03::PROFILE)));
            assert!(!interleave_table_requires_nice(cmd), "621 {cmd:#x}");
        }
        crate::profile::set_thread_override(None);
    }

    #[test]
    fn drm_master_boosts_unprivileged_compositor_handles_multigpu_pid_reuse_and_clear() {
        let mut tbl = GpuNiceTable::new();

        // 1. Unprivileged Hyprland (has_desktop_cap = false) starts as NORMAL/MED/1024us.
        let init_pol = tbl
            .register_tsg(
                199_440,
                100_000,
                1000,
                b"Hyprland",
                false,
                0,
                1,
                0xc1d0_1001,
                0x10,
                0x20,
                1, // GR0
            )
            .unwrap();
        assert_eq!(init_pol.class, GpuPrioClass::Normal);
        assert_eq!(init_pol.interleave, InterleaveLevel::Medium);
        assert_eq!(init_pol.timeslice_us, 1024);
        assert!(!tbl.pid_summary(0).unwrap().is_desktop);
        tbl.confirm_tsg_applied(0xc1d0_1001, 0x10, init_pol);

        // 2. Kernel DRM Master notification on GPU 1 immediately boosts Hyprland to DESKTOP/HIGH/4000us.
        assert_eq!(tbl.set_drm_master(1, 199_440, 100_000), 1);
        let row = tbl.pid_summary(0).unwrap();
        assert!(row.is_desktop);
        assert_eq!(row.policy.class, GpuPrioClass::Desktop);
        assert_eq!(row.policy.interleave, InterleaveLevel::High);
        assert_eq!(row.policy.timeslice_us, 4000);
        let act = tbl.pop_next_sync().expect("promotion sync queued");
        assert_eq!(act.policy.interleave, InterleaveLevel::High);
        assert_eq!(act.policy.timeslice_us, 4000);
        assert!(!act.preempt_now);
        tbl.finish_tsg_sync(&act, true, true, true);

        // 3. Multi-GPU: Hyprland also holds DRM Master on GPU 2. Dropping GPU 1 MUST keep boost!
        assert_eq!(tbl.set_drm_master(2, 199_440, 100_000), 0);
        assert_eq!(tbl.set_drm_master(1, 0, 0), 0);
        assert!(tbl.pid_summary(0).unwrap().is_desktop);
        assert!(tbl.pop_next_sync().is_none());

        // 4. Switching GPU 2 to another compositor (PID 200_000, registered BEFORE its TSG)
        //    clears Hyprland's boost + queues demotion/preempt, and boosts the new compositor immediately on TSG creation.
        assert_eq!(tbl.set_drm_master(2, 200_000, 200_000), 1);
        assert!(!tbl.pid_summary(0).unwrap().is_desktop);
        let demote = tbl.pop_next_sync().expect("demotion sync queued");
        assert_eq!(demote.policy.interleave, InterleaveLevel::Medium);
        assert_eq!(demote.policy.timeslice_us, 1024);
        assert!(demote.preempt_now);
        tbl.finish_tsg_sync(&demote, true, true, true);

        let comp2_pol = tbl
            .register_tsg(
                200_000,
                200_000,
                1000,
                b"sway",
                false,
                0,
                2,
                0xc1d0_2001,
                0x11,
                0x21,
                1,
            )
            .unwrap();
        assert_eq!(comp2_pol.class, GpuPrioClass::Desktop);
        assert_eq!(comp2_pol.interleave, InterleaveLevel::High);
        assert_eq!(comp2_pol.timeslice_us, 4000);
        tbl.confirm_tsg_applied(0xc1d0_2001, 0x11, comp2_pol);

        // 5. PID reuse safety: new process reusing PID 200_000 with a DIFFERENT start_time (300_000)
        //    must NEVER inherit the stale DRM Master boost!
        let reused_pol = tbl
            .register_tsg(
                200_000,
                300_000,
                1000,
                b"attacker",
                false,
                0,
                2,
                0xc1d0_3001,
                0x12,
                0x22,
                1,
            )
            .unwrap();
        assert_eq!(reused_pol.class, GpuPrioClass::Normal);
        assert_eq!(reused_pol.interleave, InterleaveLevel::Medium);

        // 6. pid=0 clear on GPU 2 cleanly drops any remaining master without error.
        assert_eq!(tbl.set_drm_master(2, 0, 0), 0);
        assert!(!tbl.can_unpriv_high_interleave(200_000, 300_000));
    }

    #[test]
    fn drm_master_survives_clear_gpu_scheduling_and_clears_on_remove_gpu() {
        let mut tbl = GpuNiceTable::new();
        assert_eq!(tbl.set_drm_master(2, 200_000, 200_000), 0);
        let initial_pol = tbl
            .register_tsg(
                200_000,
                200_000,
                1000,
                b"Hyprland",
                false,
                0,
                2,
                0xc1d0_2001,
                0x11,
                0x21,
                1,
            )
            .unwrap();
        assert_eq!(initial_pol.class, GpuPrioClass::Desktop);
        assert_eq!(initial_pol.interleave, InterleaveLevel::High);
        assert_eq!(initial_pol.timeslice_us, 4000);

        // Temporary scheduling teardown (suspend/resume) removes TSGs while preserving DRM
        // master ownership so recreated TSGs after resume keep DESKTOP priority.
        tbl.clear_gpu_scheduling(2);
        let resumed_pol = tbl
            .register_tsg(
                200_000,
                200_000,
                1000,
                b"Hyprland",
                false,
                0,
                2,
                0xc1d0_2002,
                0x13,
                0x23,
                1,
            )
            .unwrap();
        assert_eq!(resumed_pol.class, GpuPrioClass::Desktop);
        assert_eq!(resumed_pol.interleave, InterleaveLevel::High);
        assert_eq!(resumed_pol.timeslice_us, 4000);

        // Physical GPU removal clears both TSGs and the DRM master ownership record.
        tbl.remove_gpu(2);
        let after_remove_pol = tbl
            .register_tsg(
                200_000,
                200_000,
                1000,
                b"Hyprland",
                false,
                0,
                2,
                0xc1d0_2003,
                0x14,
                0x24,
                1,
            )
            .unwrap();
        assert_eq!(after_remove_pol.class, GpuPrioClass::Normal);
        assert_eq!(after_remove_pol.interleave, InterleaveLevel::Medium);
    }
}
