//! Managed Plan S7: R620 hardware fault-buffer interrupt delivery (`uvm_r620_fault_irq=1`), as pure
//! `#![forbid(unsafe_code)]` state machine and register-operation planner.
//!
//! Stock references (`open-gpu-kernel-modules 620.73.04`):
//! - `uvm_turing_fault_buffer.c:47-134`: replayable fault enable (`LEAF_EN_SET` -> `LEAF` clear ->
//!   `wmb()` -> two-step `write_get`), disable (`LEAF_EN_CLEAR` -> `wmb()` -> `LEAF` clear), two-step
//!   `GET` write (`idx`, then `idx | GETPTR_CORRUPTED_CLEAR | OVERFLOW_CLEAR`) forcing HW pulse
//!   re-evaluation when `PUT != GET`.
//! - `uvm_gpu_isr.c:86-119, 218-280, 459-525, 732-815`: top-half mask+clear, bottom-half service and
//!   unlock/rearm (NO top-level retrigger in BH!), and `isr_lock`/`isr_unlock` coordination around
//!   `flush_locked()`.
//! - `unix_intr.c:504-510`, `kernel_bif.c:876-904`, `kernel_bif_gm107.c:134-149`, `intr_tu102.c:1167-1234`:
//!   top-half-only rearm (`TOP_EN_CLEAR` -> `wmb()` -> `TOP_EN_SET`, plus `NV_PCFG + NV_XVE_CYA_2`
//!   `0x0008_8704 = 0` in single-MSI mode on TU102..AD107 where
//!   `PDB_PROP_KBIF_USE_CONFIG_SPACE_TO_REARM_MSI == NV_TRUE`).
//! - `gmcapi_table.h:286-293` & `rpc_global_enums.h:261`: non-replayable fault notification from
//!   GSP-RM via GMCAPI `MMU_FAULT_QUEUED` (`0x40001`, logged as `0x80040001`) or legacy RPC `0x1005`.
//! - `0x2080170c` (`MC_CHANGE_REPLAYABLE_FAULT_OWNERSHIP`) is 100% CPU-RM-local (`flags = 0x4u`, no
//!   `ROUTE_TO_PHYSICAL`) and is NEVER sent to GSP-RM.
#![forbid(unsafe_code)]

use super::r620_faults::{
    LeafBit, PCFG_XVE_CYA_2, VF_CPU_INTR_TOP_EN_CLEAR, VF_CPU_INTR_TOP_EN_SET, VF_FAULT_BUFFER_GET,
};
use super::replayable_faults::{GET_GETPTR_CORRUPTED_CLEAR, GET_OVERFLOW_CLEAR, PTR_MASK};
use crate::gpu::gsp_gmc::StatusRecord;
use crate::gpu::gsp_rpc::event;

/// PCI IRQ mode values matching `kernel-open/nvidia/irq_adapter.h` (`NV_RS_IRQ_*`).
pub const IRQ_MODE_MSIX: u32 = 1;
pub const IRQ_MODE_MSI: u32 = 2;
pub const IRQ_MODE_INTX: u32 = 4;

/// Maximum consecutive `service_pass` iterations inside a single BH wakeup before unmasking and
/// yielding `FaultService` so `flush_locked()` / teardown never starve (S7 W4).
pub const MAX_BH_LOOPS: u32 = 4;

/// Storm-breaker threshold: consecutive unproductive IRQ wakeups (with `flush_gen == irq_flush_gen`).
pub const CONSECUTIVE_EMPTY_IRQS: u32 = 64;

/// Storm-breaker threshold: unproductive IRQ wakeups within a single [`STORM_WINDOW_NS`] window.
pub const EMPTY_IRQS_PER_100MS: u32 = 4096;

/// Storm-breaker sliding window length: 100 ms.
pub const STORM_WINDOW_NS: u64 = 100_000_000;

/// GMCAPI `MMU_FAULT_QUEUED` (`GMCAPI_ID(MEMORY_MGMT, 0x0001)`, `gmcapi_table.h:287-288`).
pub const GMCAPI_MMU_FAULT_QUEUED: u32 = 0x0004_0001;

/// Legacy vGPU RPC event `NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED` (`rpc_global_enums.h:261`).
pub const RPC_EVENT_MMU_FAULT_QUEUED: u32 = event::MMU_FAULT_QUEUED;

/// Normalizes the `uvm_r620_fault_irq` module parameter:
/// - `0` (default): adaptive delayed-work polling (`PollOnly`).
/// - `1`: hardware IRQ delivery (`IrqActive`, with automatic fallback to adaptive polling).
/// - `2`: read-only S7a diagnostic probe (`ProbeOnly`, zero BAR0 writes, polling active).
///
/// Any other value fails safe to `0`.
pub const fn fault_irq_param(param: u32) -> u32 {
    if param <= 2 {
        param
    } else {
        0
    }
}

/// Whether an unsolicited GSP status-queue event classified by
/// [`crate::gpu::gsp_gmc::classify_status_record`] signals a newly queued non-replayable MMU fault
/// packet in the client shadow buffer (`GMCAPI MMU_FAULT_QUEUED` `0x40001` or legacy
/// `NV_VGPU_MSG_EVENT_MMU_FAULT_QUEUED` `0x1005`).
pub const fn is_nr_fault_event(record: &StatusRecord) -> bool {
    match *record {
        StatusRecord::GmcEvent { command, .. } => command == GMCAPI_MMU_FAULT_QUEUED,
        StatusRecord::RpcEvent { function, .. } => function == RPC_EVENT_MMU_FAULT_QUEUED,
        StatusRecord::Awaited | StatusRecord::OversizedGmcEvent { .. } | StatusRecord::Ignored => {
            false
        }
    }
}

/// Operating mode of the R620 fault-delivery interrupt state machine.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IrqMode {
    /// `uvm_r620_fault_irq=0` (default): adaptive polling only, no IRQ owner.
    #[default]
    PollOnly = 0,
    /// `uvm_r620_fault_irq=1`: direct hardware IRQ delivery active.
    IrqActive = 1,
    /// `uvm_r620_fault_irq=1` fell back to adaptive polling (attach failure, storm trip, or link/channel lost).
    FallbackPoll = 2,
    /// `uvm_r620_fault_irq=2`: read-only S7a probe only, adaptive polling active.
    ProbeOnly = 3,
}

impl IrqMode {
    /// Legal lifecycle mode transitions.
    pub const fn can_transition_to(self, next: Self) -> bool {
        matches!(
            (self, next),
            (
                Self::PollOnly,
                Self::PollOnly | Self::IrqActive | Self::FallbackPoll | Self::ProbeOnly
            ) | (Self::IrqActive, Self::PollOnly | Self::FallbackPoll)
                | (
                    Self::FallbackPoll,
                    Self::PollOnly | Self::IrqActive | Self::FallbackPoll
                )
                | (Self::ProbeOnly, Self::PollOnly | Self::ProbeOnly)
        )
    }

    /// Whether this mode represents a non-IRQ polling/probe state (valid target for `reset_to_poll`).
    pub const fn is_poll_mode(self) -> bool {
        !matches!(self, Self::IrqActive)
    }
}

/// Lock-free BAR0 interrupt register access + write barrier, testable without hardware.
pub trait IrqRegs {
    /// Lock-free 32-bit BAR0 read (`nv_rs_pci_read32_irq`). Returns `u32::MAX` (`0xFFFF_FFFF`) on error/removed.
    fn read32(&mut self, offset: u32) -> u32;
    /// Lock-free 32-bit BAR0 write (`nv_rs_pci_write32_irq`). Returns `true` when issued, `false` if rejected/failed.
    fn write32(&mut self, offset: u32, value: u32) -> bool;
    /// Write memory barrier (`wmb()` / `fence(SeqCst)`).
    fn wmb(&mut self);
}

/// Result of [`FaultIrqState::unmask_hw_step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmResult {
    /// All required leaf/GET/top/MSI register writes succeeded and `handling` is now `true`.
    Armed,
    /// Handler is already armed (`handling() == true`); no MMIO writes were issued.
    AlreadyArmed,
    /// State machine was not prepared in [`IrqMode::IrqActive`] with a valid leaf, or a same-registration
    /// rearm was attempted after quiesce without reconciling pending bottom-half state and supplying a fresh
    /// `cached_get` via [`FaultIrqState::finish_quiesce_drain`] (or [`FaultIrqState::reset_to_poll`] +
    /// [`FaultIrqState::prepare`]).
    Inactive,
    /// A BAR0 register write failed; `handling` remains `false`. If the leaf was already enabled before the failure,
    /// a best-effort mask+clear rollback was attempted and `rollback_ok` reports whether those rollback writes succeeded.
    Failed { rollback_ok: bool },
}

/// Top-half ISR decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TopAction {
    /// Interrupt bit was not set or handler inactive (`NV_RS_IRQ_NONE`).
    None,
    /// Leaf bit was pending, masked+cleared, and top-level retriggered (`NV_RS_IRQ_WAKE_THREAD`).
    WakeThread,
    /// `CPU_INTR_LEAF` read returned `0xFFFF_FFFF` (PCIe link/GPU lost); handler disarmed (`NV_RS_IRQ_NONE`).
    /// Hardware leaf quiescence is unconfirmed (`leaf_mask_unconfirmed() == true`).
    LinkLost,
    /// A required top-half register write (XVE MSI latch clear, leaf mask+clear, or top-level retrigger) failed.
    /// Handler has disarmed into [`IrqMode::FallbackPoll`] with [`StormReason::WriteFailed`]; caller must initiate
    /// polling/recovery.
    /// - `wake_thread`: `true` when a pending fault leaf was observed so the bottom half should still drain.
    /// - `leaf_masked`: `true` iff the posted `LEAF_EN_CLEAR` write succeeded (no BAR0 readback is issued in
    ///   hardirq, so `leaf_quiesced()` remains `false` until confirmed via [`FaultIrqState::mask_hw_step`] /
    ///   [`FaultIrqState::disable_leaf_step`] or [`FaultIrqState::confirm_hardware_quiesced`]); `false` means
    ///   the leaf may still be enabled on hardware (and top-level delivery was NOT rearmed) so the caller must
    ///   establish hardware quiescence before retiring the IRQ owner.
    WriteFailed {
        wake_thread: bool,
        leaf_masked: bool,
    },
}

/// Why the IRQ state machine exited `IrqActive` into `FallbackPoll`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StormReason {
    /// 64 consecutive empty wakeups without concurrent `flush_locked()`.
    ConsecutiveEmpty = 1,
    /// 4096 empty wakeups within 100 ms.
    RateWindow = 2,
    /// `CPU_INTR_LEAF` read `0xFFFF_FFFF` (PCIe link lost).
    LinkLost = 3,
    /// UVM kernel channel stopped taking pushes (`f.lost == true`).
    ChannelLost = 4,
    /// A required BAR0/XVE interrupt register write was rejected/failed.
    WriteFailed = 5,
}

/// Bottom-half unmask/rearm step result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BhOutcome {
    /// Leaf unmasked and two-step `write_get` issued (NO `retrigger_top` in BH).
    Rearmed,
    /// Leaf left masked because `pause_count > 0` (`flush_locked()` active).
    Paused,
    /// Handler is no longer active (`!handling`, `mode != IrqActive`, or tearing down); BH does not rearm.
    /// `leaf_masked` separates software inactivity from device-confirmed hardware quiescence: `true` iff no leaf
    /// is valid or the leaf is confirmed quiescent on the device (`leaf_quiesced() && !leaf_mask_unconfirmed()`),
    /// `false` if a prior mask failure, `LinkLost`, or an unconfirmed posted top-half mask write left device-side
    /// quiescence unconfirmed (caller may drain pending work, but MUST confirm hardware quiescence via
    /// [`FaultIrqState::mask_hw_step`] / [`FaultIrqState::disable_leaf_step`] or
    /// [`FaultIrqState::confirm_hardware_quiesced`] before retiring the IRQ owner).
    Inactive { leaf_masked: bool },
    /// Transitioned to `FallbackPoll`; leaf mask+clear and BAR0 `LEAF_EN_CLEAR` readback attempted (`leaf_masked`
    /// reports whether device-side masking was confirmed — `false` means the hardware source may still be enabled
    /// and caller must independently establish hardware quiescence before retiring the IRQ owner). When
    /// `start_poll` is true, caller must drop `FaultIntr` and `FaultService`, disarm `nr_work`, and start
    /// `fault_work`.
    FallbackToPoll {
        reason: StormReason,
        start_poll: bool,
        leaf_masked: bool,
    },
}

/// Result of [`FaultIrqState::pause_step`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauseResult {
    /// Pause succeeded (`pause_count` and `flush_gen` incremented; zero MMIO writes on nested pauses).
    Paused,
    /// `LEAF_EN_CLEAR` itself failed before masking took effect; `pause_count` and `flush_gen` are unchanged and
    /// hardware delivery was not masked by this call.
    MaskFailed,
    /// `LEAF_EN_CLEAR` succeeded (so the hardware leaf IS now masked), but the subsequent leaf status-clear write
    /// failed. `pause_count` and `flush_gen` were committed so the caller MUST either call
    /// [`FaultIrqState::resume_step`] with current `cached_get` to restore delivery or transition to fallback/teardown.
    StatusClearFailedNeedsResume,
}

/// Exact ring capacity for the 100 ms storm-breaker sliding window (`4096` timestamps, power of two).
const STORM_RING_CAP: usize = EMPTY_IRQS_PER_100MS as usize;
const _: () = assert!(STORM_RING_CAP.is_power_of_two());

/// Pure storm-breaker state machine preventing interrupt storms from hanging the host.
///
/// Tracks consecutive unexplained empty wakeups (`CONSECUTIVE_EMPTY_IRQS`) and an exact per-wakeup
/// sliding-window timestamp ring (`EMPTY_IRQS_PER_100MS` within [`STORM_WINDOW_NS`]) so expired
/// wakeups are dropped individually at nanosecond resolution with zero bucket-boundary overcount
/// or undercount.
///
/// Storage note: `timestamps` is 32 KiB; in kernel code `StormBreaker` lives inside heap-allocated
/// registration state and MUST be initialized via [`Self::init_in_place`] (O(1), zero `memset`,
/// zero kernel stack temporary).
#[derive(Clone)]
pub struct StormBreaker {
    pub empty_streak: u32,
    pub window_start_ns: u64,
    pub window_empty: u32,
    ring_head: u16,
    ring_len: u16,
    pub trips: u32,
    pub last_reason: u8,
    timestamps: [u64; STORM_RING_CAP],
}

impl Default for StormBreaker {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl core::fmt::Debug for StormBreaker {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("StormBreaker")
            .field("empty_streak", &self.empty_streak)
            .field("window_start_ns", &self.window_start_ns)
            .field("window_empty", &self.window_empty)
            .field("ring_len", &self.ring_len)
            .field("trips", &self.trips)
            .field("last_reason", &self.last_reason)
            .finish()
    }
}

impl PartialEq for StormBreaker {
    fn eq(&self, other: &Self) -> bool {
        if self.empty_streak != other.empty_streak
            || self.window_start_ns != other.window_start_ns
            || self.window_empty != other.window_empty
            || self.ring_len != other.ring_len
            || self.trips != other.trips
            || self.last_reason != other.last_reason
        {
            return false;
        }
        let mut i = 0usize;
        let len = self.ring_len as usize;
        while i < len {
            let a = self.timestamps[(self.ring_head as usize + i) & (STORM_RING_CAP - 1)];
            let b = other.timestamps[(other.ring_head as usize + i) & (STORM_RING_CAP - 1)];
            if a != b {
                return false;
            }
            i += 1;
        }
        true
    }
}

impl Eq for StormBreaker {}

impl StormBreaker {
    /// Constant initializer for static storage and host tests; kernel code MUST allocate in heap
    /// storage and call [`Self::init_in_place`].
    pub const EMPTY: Self = Self {
        empty_streak: 0,
        window_start_ns: 0,
        window_empty: 0,
        ring_head: 0,
        ring_len: 0,
        trips: 0,
        last_reason: 0,
        timestamps: [0; STORM_RING_CAP],
    };

    /// O(1) in-place reset (zero stack temporary, zero `memset`).
    pub fn init_in_place(&mut self) {
        self.empty_streak = 0;
        self.window_start_ns = 0;
        self.window_empty = 0;
        self.ring_head = 0;
        self.ring_len = 0;
        self.trips = 0;
        self.last_reason = 0;
    }

    /// Records a productive wakeup (at least one replayable or non-replayable fault serviced).
    pub fn on_productive(&mut self) {
        self.empty_streak = 0;
    }

    fn advance_rolling(&mut self, now_ns: u64) {
        let cutoff = now_ns.saturating_sub(STORM_WINDOW_NS);
        while self.ring_len > 0 {
            let head = self.ring_head as usize;
            if self.timestamps[head] < cutoff {
                self.ring_head = ((head + 1) & (STORM_RING_CAP - 1)) as u16;
                self.ring_len -= 1;
            } else {
                break;
            }
        }
        if self.ring_len as usize == STORM_RING_CAP {
            self.ring_head = ((self.ring_head as usize + 1) & (STORM_RING_CAP - 1)) as u16;
            self.ring_len -= 1;
        }
        let tail = (self.ring_head as usize + self.ring_len as usize) & (STORM_RING_CAP - 1);
        self.timestamps[tail] = now_ns;
        self.ring_len += 1;
        self.window_start_ns = self.timestamps[self.ring_head as usize];
        self.window_empty = self.ring_len as u32;
    }

    /// Records an unproductive wakeup that was NOT explained by a concurrent `flush_locked()`.
    /// Returns `Some(reason)` when the storm breaker trips.
    pub fn on_empty(&mut self, now_ns: u64) -> Option<StormReason> {
        self.empty_streak = self.empty_streak.saturating_add(1);
        self.advance_rolling(now_ns);
        if self.empty_streak >= CONSECUTIVE_EMPTY_IRQS {
            self.trips = self.trips.saturating_add(1);
            self.last_reason = StormReason::ConsecutiveEmpty as u8;
            return Some(StormReason::ConsecutiveEmpty);
        }
        if self.window_empty >= EMPTY_IRQS_PER_100MS {
            self.trips = self.trips.saturating_add(1);
            self.last_reason = StormReason::RateWindow as u8;
            return Some(StormReason::RateWindow);
        }
        None
    }
}

/// Per-registration interrupt statistics, formatted into 4 `u64` words for `note_irq()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IrqStats {
    pub irqs: u64,
    pub empty_irqs: u64,
    pub flush_raced_empty: u64,
    pub bh_runs: u64,
    pub bh_loops: u64,
    pub nr_kicks: u64,
    pub storm_trips: u32,
    pub fallback: bool,
}

impl IrqStats {
    pub const EMPTY: Self = Self {
        irqs: 0,
        empty_irqs: 0,
        flush_raced_empty: 0,
        bh_runs: 0,
        bh_loops: 0,
        nr_kicks: 0,
        storm_trips: 0,
        fallback: false,
    };

    /// Four `u64` words for `ga10x_gsp::note`:
    /// - `[0]`: `irqs`
    /// - `[1]`: `empty_irqs | (flush_raced_empty << 32)`
    /// - `[2]`: `bh_runs | (bh_loops << 32)`
    /// - `[3]`: `(storm_trips & 0xffff) | ((fallback as u64) << 16) | (nr_kicks << 32)`
    pub const fn summary(&self) -> [u64; 4] {
        [
            self.irqs,
            (self.empty_irqs & 0xffff_ffff) | (self.flush_raced_empty << 32),
            (self.bh_runs & 0xffff_ffff) | (self.bh_loops << 32),
            (self.storm_trips as u64 & 0xffff)
                | ((self.fallback as u64) << 16)
                | (self.nr_kicks << 32),
        ]
    }
}

/// Complete state protected by `FaultIntr` (`nv_rs_uvm_r620_intr_lock`, rank 11 leaf raw spinlock).
///
/// Lifecycle fields (`mode`, `handling`, `leaf`, `leaf_valid`, `leaf_mask_unconfirmed`) are private so callers
/// always advance state through checked transition methods (`prepare`, `reset_to_poll`, `mask_hw_step`,
/// `unmask_hw_step`, `disable_leaf_step`, `top_half_step`, `bh_unmask_rearm_step`).
///
/// Storage note: embeds [`StormBreaker`] (~32 KiB timestamp ring); in kernel code this struct MUST live inside
/// heap-allocated registration state and be initialized via [`Self::init_in_place`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultIrqState {
    mode: IrqMode,
    handling: bool,
    leaf: LeafBit,
    leaf_valid: bool,
    /// `true` when software stopped handling without a confirmed `LEAF_EN_CLEAR` (e.g. mask write failure,
    /// top-half XVE failure while leaf enabled, or `LinkLost`), so hardware quiescence is unconfirmed.
    leaf_mask_unconfirmed: bool,
    /// `true` when the registered leaf is confirmed quiescent on the device (not yet enabled after `prepare`,
    /// confirmed masked via `LEAF_EN_CLEAR` BAR0 readback, or acknowledged via [`Self::confirm_hardware_quiesced`]).
    /// Invalidated whenever arming/rearming enables the leaf; required by [`Self::reset_to_poll`] and [`Self::prepare`].
    leaf_quiesced: bool,
    /// Set once the current registration has been armed (`handling = true`); requires a fresh `cached_get` via
    /// [`Self::finish_quiesce_drain`] (or [`Self::reset_to_poll`] + [`Self::prepare`]) before any subsequent
    /// same-registration [`Self::unmask_hw_step`] restart after quiesce, even if the bottom half completed cleanly.
    rearm_needs_fresh_get: bool,
    /// Active PCI IRQ transport mode (`IRQ_MODE_MSI = 2`, `IRQ_MODE_MSIX = 1`, etc.).
    pub irq_mode: u32,
    /// `cached_get` snapshotted at registration, written by `unmask_hw_step` (W3).
    pub initial_get: u32,
    /// True from top-half mask until BH completes its unmask/rearm step (boolean, idempotent).
    pub bh_masked: bool,
    /// Active `flush_locked()` pause nesting count.
    pub pause_count: u32,
    /// Monotonic counter incremented on every `flush_locked()` pause and resume.
    pub flush_gen: u64,
    /// `flush_gen` snapshotted in top-half; compared in BH to avoid false storm trips (W5).
    pub irq_flush_gen: u64,
    pub storm: StormBreaker,
    pub stats: IrqStats,
}

impl FaultIrqState {
    /// Constant initializer for static storage and host tests; kernel code MUST allocate in heap
    /// storage and call [`Self::init_in_place`].
    pub const EMPTY: Self = Self {
        mode: IrqMode::PollOnly,
        handling: false,
        leaf: LeafBit {
            vector: 0,
            leaf: 0,
            bit: 0,
        },
        leaf_valid: false,
        leaf_mask_unconfirmed: false,
        leaf_quiesced: true,
        rearm_needs_fresh_get: false,
        irq_mode: 0,
        initial_get: 0,
        bh_masked: false,
        pause_count: 0,
        flush_gen: 0,
        irq_flush_gen: 0,
        storm: StormBreaker::EMPTY,
        stats: IrqStats::EMPTY,
    };

    /// O(1) in-place initializer for heap-allocated kernel state (zero stack temporary, zero `memset`).
    pub fn init_in_place(&mut self) {
        self.mode = IrqMode::PollOnly;
        self.handling = false;
        self.leaf = LeafBit {
            vector: 0,
            leaf: 0,
            bit: 0,
        };
        self.leaf_valid = false;
        self.leaf_mask_unconfirmed = false;
        self.leaf_quiesced = true;
        self.rearm_needs_fresh_get = false;
        self.irq_mode = 0;
        self.initial_get = 0;
        self.bh_masked = false;
        self.pause_count = 0;
        self.flush_gen = 0;
        self.irq_flush_gen = 0;
        self.storm.init_in_place();
        self.stats = IrqStats::EMPTY;
    }

    pub const fn mode(&self) -> IrqMode {
        self.mode
    }

    pub const fn handling(&self) -> bool {
        self.handling
    }

    pub const fn leaf(&self) -> Option<LeafBit> {
        if self.leaf_valid {
            Some(self.leaf)
        } else {
            None
        }
    }

    pub const fn leaf_valid(&self) -> bool {
        self.leaf_valid
    }

    /// Whether hardware leaf masking is unconfirmed (a required `LEAF_EN_CLEAR` failed, XVE failed while the
    /// leaf remained enabled, or `LinkLost` prevented confirming shutdown). Callers MUST establish hardware
    /// quiescence before retiring the IRQ owner whenever this is `true`.
    pub const fn leaf_mask_unconfirmed(&self) -> bool {
        self.leaf_mask_unconfirmed
    }

    /// Whether the registered leaf is confirmed quiescent on the device (safe to retire via [`Self::reset_to_poll`]
    /// or replace via [`Self::prepare`]).
    pub const fn leaf_quiesced(&self) -> bool {
        self.leaf_quiesced
    }

    /// Explicitly acknowledges that hardware quiescence has been independently established (e.g.
    /// device shutdown, PCI removal, or full GPU reset), disarming software handling and clearing
    /// [`Self::leaf_mask_unconfirmed`] so [`Self::reset_to_poll`] or [`Self::prepare`] may subsequently
    /// retire or replace the leaf.
    pub fn confirm_hardware_quiesced(&mut self) {
        self.handling = false;
        self.leaf_mask_unconfirmed = false;
        self.leaf_quiesced = true;
    }

    /// Reconciles pending bottom-half state (`bh_masked = false`) and supplies a fresh `cached_get` after
    /// `nv_rs_irq_quiesce` has confirmed device-side leaf masking AND drained/synchronized any queued IRQ thread
    /// (so no top-half or bottom-half handler for this registration can still be running).
    ///
    /// Rejects and returns `false` without mutating state while `handling()` is `true` or device-side quiescence
    /// is unconfirmed (`leaf_mask_unconfirmed() || !leaf_quiesced()`). Required before every same-registration
    /// [`Self::unmask_hw_step`] restart after quiesce (both when a bottom half was skipped and when a completed
    /// bottom half may have advanced the fault-ring consumer pointer `GET`).
    pub fn finish_quiesce_drain(&mut self, cached_get: u32) -> bool {
        if self.handling || self.leaf_mask_unconfirmed || !self.leaf_quiesced {
            return false;
        }
        self.bh_masked = false;
        self.rearm_needs_fresh_get = false;
        self.initial_get = cached_get & PTR_MASK;
        true
    }

    fn transition_mode(&mut self, next: IrqMode) -> bool {
        if !self.mode.can_transition_to(next) {
            return false;
        }
        self.mode = next;
        true
    }

    /// Publishes leaf/initial GET under `FaultIntr` BEFORE `nv_rs_irq_prepare()` (so the
    /// synchronous `ops->mask()` callback during prepare masks the real hardware leaf).
    /// Returns `false` without mutating state if `leaf` does not match [`LeafBit::of`] (rejecting invalid
    /// vectors, out-of-range leaf/bit fields, or mismatched fields), if the current mode cannot legally
    /// transition to [`IrqMode::IrqActive`] (for example while already `IrqActive` or in `ProbeOnly`), OR if a
    /// prior leaf is still armed or not confirmed quiescent (quiesce via [`Self::mask_hw_step`] /
    /// [`Self::disable_leaf_step`] or [`Self::confirm_hardware_quiesced`] first).
    pub fn prepare(&mut self, leaf: LeafBit, initial_get: u32, irq_mode: u32) -> bool {
        if LeafBit::of(leaf.vector) != Some(leaf)
            || self.handling
            || self.leaf_mask_unconfirmed
            || !self.leaf_quiesced
            || !self.transition_mode(IrqMode::IrqActive)
        {
            return false;
        }
        self.handling = false;
        self.leaf = leaf;
        self.leaf_valid = true;
        self.leaf_mask_unconfirmed = false;
        self.leaf_quiesced = true;
        self.rearm_needs_fresh_get = false;
        self.irq_mode = irq_mode;
        self.initial_get = initial_get & PTR_MASK;
        self.bh_masked = false;
        self.pause_count = 0;
        self.flush_gen = 0;
        self.irq_flush_gen = 0;
        self.storm.init_in_place();
        self.stats = IrqStats::EMPTY;
        true
    }

    /// Resets state to a non-IRQ polling/probe mode (`PollOnly`, `FallbackPoll`, or `ProbeOnly`).
    /// Rejects `IrqMode::IrqActive` and rejects discarding an armed or unquiesced leaf
    /// (`handling() || leaf_mask_unconfirmed() || !leaf_quiesced()`) without mutating state;
    /// establish device-side quiescence via [`Self::mask_hw_step`] / [`Self::disable_leaf_step`] or
    /// [`Self::confirm_hardware_quiesced`] before resetting.
    pub fn reset_to_poll(&mut self, mode: IrqMode) -> bool {
        if self.handling
            || self.leaf_mask_unconfirmed
            || !self.leaf_quiesced
            || !mode.is_poll_mode()
            || !self.transition_mode(mode)
        {
            return false;
        }
        self.handling = false;
        self.leaf_valid = false;
        self.leaf_mask_unconfirmed = false;
        self.leaf_quiesced = true;
        self.rearm_needs_fresh_get = false;
        self.irq_mode = 0;
        self.initial_get = 0;
        self.bh_masked = false;
        self.pause_count = 0;
        self.flush_gen = 0;
        self.irq_flush_gen = 0;
        true
    }

    /// Two-step `MMU_FAULT_BUFFER_GET(1)` write (`uvm_turing_fault_buffer.c:105-134`):
    /// forces AD102 MMU to re-evaluate `GET != PUT` and pulse `LEAF(leaf)` bit `bit`.
    fn write_get_two_step(regs: &mut impl IrqRegs, index: u32) -> bool {
        let get = index & PTR_MASK;
        if !regs.write32(VF_FAULT_BUFFER_GET, get) {
            return false;
        }
        regs.write32(
            VF_FAULT_BUFFER_GET,
            get | GET_GETPTR_CORRUPTED_CLEAR | GET_OVERFLOW_CLEAR,
        )
    }

    /// Masks (`LEAF_EN_CLEAR`) then, only if masking succeeded, clears (`LEAF`) the replayable fault
    /// leaf bit (`uvm_turing_fault_buffer.c:69-85`). Returns `(en_clear_ok, status_clear_ok)` so callers
    /// can distinguish a rejected mask write (never clearing status over an active leaf) from a
    /// status-clear failure after masking took effect.
    fn mask_and_clear_leaf_detail(regs: &mut impl IrqRegs, leaf: LeafBit) -> (bool, bool) {
        let mask = leaf.mask();
        if !regs.write32(leaf.leaf_en_clear_reg(), mask) {
            return (false, false);
        }
        regs.wmb();
        let status_clear_ok = regs.write32(leaf.leaf_reg(), mask);
        (true, status_clear_ok)
    }

    /// Unmasks the leaf bit, clears any stale pulse, issues `wmb()`, and executes two-step
    /// `write_get(cached_get)` (`uvm_turing_fault_buffer.c:47-67, 105-134`).
    /// CRITICAL: NEVER touches `CPU_INTR_TOP_EN_*` or `0x0008_8704` (BH-only rearm rule).
    /// Returns `(ok, leaf_enabled)` so callers know whether rollback masking is needed on failure.
    fn unmask_and_rearm_leaf(
        regs: &mut impl IrqRegs,
        leaf: LeafBit,
        cached_get: u32,
    ) -> (bool, bool) {
        let mask = leaf.mask();
        if !regs.write32(leaf.leaf_en_set_reg(), mask) {
            return (false, false);
        }
        if !regs.write32(leaf.leaf_reg(), mask) {
            return (false, true);
        }
        regs.wmb();
        (Self::write_get_two_step(regs, cached_get), true)
    }

    /// Top-half-only retrigger (`intr_tu102.c:1167-1234`, `kernel_bif_gm107.c:134-149`,
    /// `unix_intr.c:509`): `TOP_EN_CLEAR` -> `wmb()` -> `TOP_EN_SET`, plus `0x0008_8704 = 0`
    /// when single `MSI` is active on AD102. NEVER called in BH.
    fn retrigger_top(regs: &mut impl IrqRegs, irq_mode: u32, top_bit: u32) -> bool {
        let w1 = regs.write32(VF_CPU_INTR_TOP_EN_CLEAR, top_bit);
        regs.wmb();
        let w2 = regs.write32(VF_CPU_INTR_TOP_EN_SET, top_bit);
        let w3 = if irq_mode == IRQ_MODE_MSI {
            regs.write32(PCFG_XVE_CYA_2, 0)
        } else {
            true
        };
        w1 && w2 && w3
    }

    /// Flushes preceding posted BAR0 mask writes via a readback of `LEAF_EN_CLEAR` and checks that
    /// the device did not report `0xFFFF_FFFF` (link lost) and that `leaf.mask()` is clear.
    fn verify_leaf_masked_device(regs: &mut impl IrqRegs, leaf: LeafBit) -> bool {
        let val = regs.read32(leaf.leaf_en_clear_reg());
        val != u32::MAX && (val & leaf.mask()) == 0
    }

    /// Masks and clears the leaf, then flushes the posted BAR0 writes via a readback of `LEAF_EN_CLEAR`
    /// and updates `leaf_mask_unconfirmed` / `leaf_quiesced`. Returns `(device_ok, status_ok)`.
    fn mask_and_confirm_leaf(&mut self, regs: &mut impl IrqRegs) -> (bool, bool) {
        let (en_ok, status_ok) = Self::mask_and_clear_leaf_detail(regs, self.leaf);
        let device_ok = en_ok && Self::verify_leaf_masked_device(regs, self.leaf);
        self.leaf_mask_unconfirmed = !device_ok;
        self.leaf_quiesced = device_ok;
        (device_ok, status_ok)
    }

    /// Disables the leaf bit only (`before_channel_destroy` / `session_end` prior to `nv_rs_irq_quiesce`).
    /// Issues a BAR0 readback of `LEAF_EN_CLEAR` to flush posted PCI writes and confirm device-side masking;
    /// sets `leaf_mask_unconfirmed()` if either `LEAF_EN_CLEAR` or the device readback fails.
    pub fn disable_leaf_step(&mut self, regs: &mut impl IrqRegs) -> bool {
        self.handling = false;
        if self.leaf_valid {
            let (device_ok, status_ok) = self.mask_and_confirm_leaf(regs);
            device_ok && status_ok
        } else {
            self.leaf_mask_unconfirmed = false;
            self.leaf_quiesced = true;
            true
        }
    }

    /// `R620_IRQ_OPS.mask` hardware masking step (`irq_adapter.c:116, 294`).
    /// Masks & clears leaf, clears `CPU_INTR_TOP_EN_CLEAR(0) = top_bit` when `mask_top` is true (no other
    /// subtree-1 source attached), and performs a BAR0 readback of `LEAF_EN_CLEAR` to flush posted PCI writes
    /// and confirm device-side masking before returning `true`.
    ///
    /// Returns `true` iff all required leaf/top mask writes AND the device-side readback succeeded (`false`
    /// leaves `leaf_mask_unconfirmed()` set whenever device-side masking was not confirmed). `R620_IRQ_OPS.mask`
    /// bindings MUST propagate a `false` return as a non-zero error to `irq_adapter` — or independently verify
    /// hardware shutdown/removal and call [`Self::confirm_hardware_quiesced`] before acknowledging `0` — so
    /// failed-arm rollback and live quiesce never retire a handler whose interrupt source may still be enabled.
    pub fn mask_hw_step(&mut self, regs: &mut impl IrqRegs, mask_top: bool) -> bool {
        self.handling = false;
        if self.leaf_valid {
            let (en_ok, status_ok) = Self::mask_and_clear_leaf_detail(regs, self.leaf);
            let top_ok = if mask_top {
                regs.write32(VF_CPU_INTR_TOP_EN_CLEAR, self.leaf.top_bit())
            } else {
                true
            };
            let device_ok = en_ok && Self::verify_leaf_masked_device(regs, self.leaf);
            self.leaf_mask_unconfirmed = !device_ok;
            self.leaf_quiesced = device_ok;
            device_ok && status_ok && top_ok
        } else {
            self.leaf_mask_unconfirmed = false;
            self.leaf_quiesced = true;
            true
        }
    }

    fn rollback_arm(&mut self, regs: &mut impl IrqRegs, leaf_enabled: bool) -> ArmResult {
        let rollback_ok = if leaf_enabled || self.leaf_mask_unconfirmed || !self.leaf_quiesced {
            let (device_ok, status_ok) = self.mask_and_confirm_leaf(regs);
            device_ok && status_ok
        } else {
            true
        };
        ArmResult::Failed { rollback_ok }
    }

    /// `R620_IRQ_OPS.unmask` initial arming step (`nv_rs_irq_arm`, S7 §1.5(b) & W3):
    /// `LEAF_EN_SET` -> `LEAF` clear -> `wmb()` -> two-step `write_get(initial_get)` ->
    /// `TOP_EN_SET(0) = top_bit` -> (`0x0008_8704 = 0` iff `IRQ_MODE_MSI`), setting `handling = true`
    /// only after every required register write succeeds. If a later write fails after enabling the leaf
    /// (or if a prior arm attempt left `leaf_mask_unconfirmed()` set), attempts to mask, clear, and readback-verify
    /// the leaf before reporting `rollback_ok: true`. Refuses to arm (returning [`ArmResult::Inactive`]) on a
    /// same-registration restart after quiesce or if `bh_masked` is still set until the caller reconciles drain
    /// and supplies a fresh `cached_get` via [`Self::finish_quiesce_drain`] (or [`Self::reset_to_poll`] +
    /// [`Self::prepare`]). Deferred-leaf arming (`pause_count > 0`) requires confirmed device-side leaf quiescence
    /// first and refuses to arm over an unconfirmed leaf.
    pub fn unmask_hw_step(&mut self, regs: &mut impl IrqRegs) -> ArmResult {
        if !self.leaf_valid || self.mode != IrqMode::IrqActive {
            return ArmResult::Inactive;
        }
        if self.handling {
            return ArmResult::AlreadyArmed;
        }
        if self.bh_masked || self.rearm_needs_fresh_get {
            return ArmResult::Inactive;
        }
        let mut leaf_enabled = false;
        if self.pause_count == 0 {
            let (ok, enabled) = Self::unmask_and_rearm_leaf(regs, self.leaf, self.initial_get);
            leaf_enabled = enabled;
            if enabled {
                self.leaf_quiesced = false;
            }
            if !ok {
                return self.rollback_arm(regs, leaf_enabled);
            }
        } else if self.leaf_mask_unconfirmed || !self.leaf_quiesced {
            return self.rollback_arm(regs, false);
        }
        if !regs.write32(VF_CPU_INTR_TOP_EN_SET, self.leaf.top_bit()) {
            return self.rollback_arm(regs, leaf_enabled);
        }
        if self.irq_mode == IRQ_MODE_MSI && !regs.write32(PCFG_XVE_CYA_2, 0) {
            return self.rollback_arm(regs, leaf_enabled);
        }
        self.leaf_mask_unconfirmed = false;
        self.leaf_quiesced = false;
        self.rearm_needs_fresh_get = true;
        self.handling = true;
        ArmResult::Armed
    }

    fn enter_top_write_failed(&mut self, leaf_masked: bool) {
        let _ = self.transition_mode(IrqMode::FallbackPoll);
        self.handling = false;
        self.leaf_mask_unconfirmed = !leaf_masked;
        self.leaf_quiesced = false;
        self.storm.trips = self.storm.trips.saturating_add(1);
        self.storm.last_reason = StormReason::WriteFailed as u8;
        self.stats.storm_trips = self.storm.trips;
        self.stats.fallback = true;
    }

    /// Hardirq top-half step (`r620_irq_top`, S7 §1.5(c)): runs under `FaultIntr` ONLY.
    pub fn top_half_step(&mut self, regs: &mut impl IrqRegs) -> TopAction {
        if !self.handling || self.mode != IrqMode::IrqActive || !self.leaf_valid {
            return TopAction::None;
        }
        let leaf_val = regs.read32(self.leaf.leaf_reg());
        if leaf_val == u32::MAX {
            let _ = self.transition_mode(IrqMode::FallbackPoll);
            self.handling = false;
            self.leaf_mask_unconfirmed = true;
            self.leaf_quiesced = false;
            self.storm.trips = self.storm.trips.saturating_add(1);
            self.storm.last_reason = StormReason::LinkLost as u8;
            self.stats.storm_trips = self.storm.trips;
            self.stats.fallback = true;
            return TopAction::LinkLost;
        }
        if (leaf_val & self.leaf.mask()) == 0 {
            // Stock `unix_intr.c:509` -> `kbifCheckAndRearmMSI` (`kernel_bif.c:890-892`):
            // on AD102 single-MSI, XVE latches MSI on TLP transmit; if `flush_locked()` cleared
            // the leaf while an MSI was already in flight, returning without `PCFG_XVE_CYA_2 = 0`
            // would leave XVE permanently latched and block all subsequent fault MSIs.
            if self.irq_mode == IRQ_MODE_MSI && !regs.write32(PCFG_XVE_CYA_2, 0) {
                self.enter_top_write_failed(false);
                return TopAction::WriteFailed {
                    wake_thread: false,
                    leaf_masked: false,
                };
            }
            return TopAction::None;
        }
        let (en_clear_ok, status_clear_ok) = Self::mask_and_clear_leaf_detail(regs, self.leaf);
        self.irq_flush_gen = self.flush_gen;
        self.stats.irqs = self.stats.irqs.saturating_add(1);
        if !en_clear_ok {
            // LEAF_EN_CLEAR was rejected: do NOT retrigger top-level delivery as if the leaf were
            // masked! Mark hardware quiescence unconfirmed and wake BH to drain the pending fault.
            self.bh_masked = false;
            self.enter_top_write_failed(false);
            return TopAction::WriteFailed {
                wake_thread: true,
                leaf_masked: false,
            };
        }
        self.bh_masked = true;
        self.leaf_mask_unconfirmed = false;
        let retrigger_ok = Self::retrigger_top(regs, self.irq_mode, self.leaf.top_bit());
        if !status_clear_ok || !retrigger_ok {
            self.enter_top_write_failed(true);
            return TopAction::WriteFailed {
                wake_thread: true,
                leaf_masked: true,
            };
        }
        TopAction::WakeThread
    }

    /// Threaded bottom-half unmask & pulse rearm step (`r620_irq_thread`, S7 §1.5(d) & §3.5):
    /// runs under `FaultService` -> `FaultIntr`. NEVER calls `retrigger_top`.
    pub fn bh_unmask_rearm_step(
        &mut self,
        regs: &mut impl IrqRegs,
        snap_irq_flush_gen: u64,
        total_serviced: u32,
        channel_lost: bool,
        now_ns: u64,
        cached_get: u32,
    ) -> BhOutcome {
        self.bh_masked = false;
        self.stats.bh_runs = self.stats.bh_runs.saturating_add(1);
        if !self.leaf_valid || self.mode != IrqMode::IrqActive || !self.handling {
            return BhOutcome::Inactive {
                leaf_masked: !self.leaf_valid
                    || (self.leaf_quiesced && !self.leaf_mask_unconfirmed),
            };
        }
        if channel_lost {
            let (device_ok, _) = self.mask_and_confirm_leaf(regs);
            self.handling = false;
            let _ = self.transition_mode(IrqMode::FallbackPoll);
            self.storm.last_reason = StormReason::ChannelLost as u8;
            self.stats.fallback = true;
            return BhOutcome::FallbackToPoll {
                reason: StormReason::ChannelLost,
                start_poll: false,
                leaf_masked: device_ok,
            };
        }
        if total_serviced > 0 {
            self.storm.on_productive();
        } else if self.flush_gen != snap_irq_flush_gen || self.pause_count > 0 {
            self.stats.flush_raced_empty = self.stats.flush_raced_empty.saturating_add(1);
        } else {
            self.stats.empty_irqs = self.stats.empty_irqs.saturating_add(1);
            if let Some(reason) = self.storm.on_empty(now_ns) {
                let (device_ok, _) = self.mask_and_confirm_leaf(regs);
                self.handling = false;
                let _ = self.transition_mode(IrqMode::FallbackPoll);
                self.stats.storm_trips = self.storm.trips;
                self.stats.fallback = true;
                return BhOutcome::FallbackToPoll {
                    reason,
                    start_poll: true,
                    leaf_masked: device_ok,
                };
            }
        }
        if self.pause_count > 0 {
            return BhOutcome::Paused;
        }
        let (ok, enabled) = Self::unmask_and_rearm_leaf(regs, self.leaf, cached_get);
        if !ok {
            let leaf_masked = if enabled || self.leaf_mask_unconfirmed || !self.leaf_quiesced {
                let (device_ok, _) = self.mask_and_confirm_leaf(regs);
                device_ok
            } else {
                true
            };
            self.handling = false;
            let _ = self.transition_mode(IrqMode::FallbackPoll);
            self.storm.trips = self.storm.trips.saturating_add(1);
            self.storm.last_reason = StormReason::WriteFailed as u8;
            self.stats.storm_trips = self.storm.trips;
            self.stats.fallback = true;
            return BhOutcome::FallbackToPoll {
                reason: StormReason::WriteFailed,
                start_poll: true,
                leaf_masked,
            };
        }
        self.leaf_mask_unconfirmed = false;
        self.leaf_quiesced = false;
        BhOutcome::Rearmed
    }

    /// `flush_locked()` pause step (S7 §1.5(e) & W5): runs under `FaultService` -> `FaultIntr`.
    /// Distinguishes a rejected `LEAF_EN_CLEAR` (`PauseResult::MaskFailed`, leaving `pause_count`/`flush_gen`
    /// untouched) from a status-clear failure after masking took effect
    /// (`PauseResult::StatusClearFailedNeedsResume`, committing `pause_count`/`flush_gen` so the caller restores
    /// delivery via [`Self::resume_step`] or falls back cleanly). Nested pauses perform zero MMIO writes.
    pub fn pause_step(&mut self, regs: &mut impl IrqRegs) -> PauseResult {
        if !self.bh_masked
            && self.pause_count == 0
            && self.handling
            && self.mode == IrqMode::IrqActive
            && self.leaf_valid
        {
            let (en_clear_ok, status_clear_ok) = Self::mask_and_clear_leaf_detail(regs, self.leaf);
            if !en_clear_ok {
                return PauseResult::MaskFailed;
            }
            self.leaf_mask_unconfirmed = false;
            self.pause_count = self.pause_count.saturating_add(1);
            self.flush_gen = self.flush_gen.wrapping_add(1);
            return if status_clear_ok {
                PauseResult::Paused
            } else {
                PauseResult::StatusClearFailedNeedsResume
            };
        }
        self.pause_count = self.pause_count.saturating_add(1);
        self.flush_gen = self.flush_gen.wrapping_add(1);
        PauseResult::Paused
    }

    /// `flush_locked()` resume step (S7 §1.5(e) & W5): runs under `FaultService` -> `FaultIntr`.
    /// Increments `flush_gen` while unwinding an active pause (so a top-half that ran during the pause is still
    /// classified as `flush_raced_empty`), and unmasks + two-step `write_get(cached_get)` iff
    /// `!bh_masked && pause_count == 0 && handling && IrqActive`. NEVER calls `retrigger_top`.
    pub fn resume_step(&mut self, regs: &mut impl IrqRegs, cached_get: u32) -> bool {
        if self.pause_count > 0 {
            self.pause_count -= 1;
            self.flush_gen = self.flush_gen.wrapping_add(1);
        }
        if !self.bh_masked
            && self.pause_count == 0
            && self.handling
            && self.mode == IrqMode::IrqActive
            && self.leaf_valid
        {
            let (ok, enabled) = Self::unmask_and_rearm_leaf(regs, self.leaf, cached_get);
            if ok {
                self.leaf_mask_unconfirmed = false;
                self.leaf_quiesced = false;
            } else if enabled || self.leaf_mask_unconfirmed {
                let _ = self.mask_and_confirm_leaf(regs);
            }
            return ok;
        }
        true
    }
}
