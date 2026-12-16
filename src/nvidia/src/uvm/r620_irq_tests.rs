//! Offline unit, concurrency-window (W1-W5), storm-breaker, wire, and fuzz tests for
//! `nv_rs_core::uvm::r620_irq` (Managed Plan S7).
extern crate std;

use super::r620_faults::{
    LeafBit, PCFG_XVE_CYA_2, VF_CPU_INTR_TOP_EN_CLEAR, VF_CPU_INTR_TOP_EN_SET, VF_FAULT_BUFFER_GET,
};
use super::r620_irq::*;
use super::replayable_faults::{GET_GETPTR_CORRUPTED_CLEAR, GET_OVERFLOW_CLEAR, PTR_MASK};
use crate::gpu::gsp_gmc::{classify_status_record, StatusRecord};
use crate::gpu::gsp_rpc::{
    event, gmcapi_cmd, GmcApiHeader, RpcHeader, GMCAPI_HEADER_BYTES, NVDM_TYPE_GMCAPI,
    NVDM_TYPE_RM_RPC, RPC_HEADER_BYTES,
};
use std::vec;
use std::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegOp {
    Read(u32),
    Write(u32, u32),
    Wmb,
}

struct TraceRegs {
    ops: Vec<RegOp>,
    leaf_val: u32,
    fail_on_write: Option<usize>,
    fail_after_write: Option<usize>,
    write_count: usize,
}

impl TraceRegs {
    fn new(leaf_val: u32) -> Self {
        Self {
            ops: Vec::new(),
            leaf_val,
            fail_on_write: None,
            fail_after_write: None,
            write_count: 0,
        }
    }
}

impl IrqRegs for TraceRegs {
    fn read32(&mut self, offset: u32) -> u32 {
        self.ops.push(RegOp::Read(offset));
        self.leaf_val
    }

    fn write32(&mut self, offset: u32, value: u32) -> bool {
        let idx = self.write_count;
        self.write_count += 1;
        self.ops.push(RegOp::Write(offset, value));
        self.fail_on_write != Some(idx) && !self.fail_after_write.is_some_and(|limit| idx >= limit)
    }

    fn wmb(&mut self) {
        self.ops.push(RegOp::Wmb);
    }
}

fn ad102_leaf() -> LeafBit {
    let lb = LeafBit::of(0x40).unwrap();
    assert_eq!(
        (lb.leaf, lb.bit, lb.mask(), lb.subtree(), lb.top_bit()),
        (2, 0, 1, 1, 2)
    );
    lb
}

#[test]
fn param_normalization_and_stats_summary() {
    assert_eq!(fault_irq_param(0), 0);
    assert_eq!(fault_irq_param(1), 1);
    assert_eq!(fault_irq_param(2), 2);
    assert_eq!(fault_irq_param(3), 0);
    assert_eq!(fault_irq_param(u32::MAX), 0);

    let s = IrqStats {
        irqs: 0x1234_5678_9abc_def0,
        empty_irqs: 7,
        flush_raced_empty: 3,
        bh_runs: 100,
        bh_loops: 140,
        nr_kicks: 9,
        storm_trips: 1,
        fallback: true,
    };
    let w = s.summary();
    assert_eq!(w[0], 0x1234_5678_9abc_def0);
    assert_eq!(w[1], 7 | (3u64 << 32));
    assert_eq!(w[2], 100 | (140u64 << 32));
    assert_eq!(w[3], 1 | (1u64 << 16) | (9u64 << 32));
}

#[test]
fn exact_register_order_initial_enable_top_half_bh_and_disable_msi() {
    let lb = ad102_leaf();
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0x15, IRQ_MODE_MSI);

    // 1. Pre-prepare ops->mask: LEAF_EN_CLEAR -> wmb -> LEAF clear -> TOP_EN_CLEAR -> readback flush
    let mut regs = TraceRegs::new(0);
    assert!(st.mask_hw_step(&mut regs, true));
    assert!(!st.handling());
    assert!(!st.leaf_mask_unconfirmed());
    assert_eq!(
        regs.ops,
        vec![
            RegOp::Write(lb.leaf_en_clear_reg(), 1),
            RegOp::Wmb,
            RegOp::Write(lb.leaf_reg(), 1),
            RegOp::Write(VF_CPU_INTR_TOP_EN_CLEAR, 2),
            RegOp::Read(lb.leaf_en_clear_reg()),
        ]
    );

    // 2. Initial unmask (nv_rs_irq_arm): LEAF_EN_SET -> LEAF clear -> wmb -> two-step GET -> TOP_EN_SET -> 0x88704=0
    let mut regs = TraceRegs::new(0);
    assert_eq!(st.unmask_hw_step(&mut regs), ArmResult::Armed);
    assert!(st.handling());
    assert_eq!(
        regs.ops,
        vec![
            RegOp::Write(lb.leaf_en_set_reg(), 1),
            RegOp::Write(lb.leaf_reg(), 1),
            RegOp::Wmb,
            RegOp::Write(VF_FAULT_BUFFER_GET, 0x15),
            RegOp::Write(
                VF_FAULT_BUFFER_GET,
                0x15 | GET_GETPTR_CORRUPTED_CLEAR | GET_OVERFLOW_CLEAR
            ),
            RegOp::Write(VF_CPU_INTR_TOP_EN_SET, 2),
            RegOp::Write(PCFG_XVE_CYA_2, 0),
        ]
    );

    // 3. Top-half (single MSI): LEAF read -> LEAF_EN_CLEAR -> wmb -> LEAF clear -> TOP_EN_CLEAR -> wmb -> TOP_EN_SET -> 0x88704=0
    let mut regs = TraceRegs::new(1);
    assert_eq!(st.top_half_step(&mut regs), TopAction::WakeThread);
    assert!(st.bh_masked);
    assert_eq!(st.stats.irqs, 1);
    assert_eq!(
        regs.ops,
        vec![
            RegOp::Read(lb.leaf_reg()),
            RegOp::Write(lb.leaf_en_clear_reg(), 1),
            RegOp::Wmb,
            RegOp::Write(lb.leaf_reg(), 1),
            RegOp::Write(VF_CPU_INTR_TOP_EN_CLEAR, 2),
            RegOp::Wmb,
            RegOp::Write(VF_CPU_INTR_TOP_EN_SET, 2),
            RegOp::Write(PCFG_XVE_CYA_2, 0),
        ]
    );

    // 4. BH unmask + rearm: LEAF_EN_SET -> LEAF clear -> wmb -> two-step GET; ZERO TOP_EN or 0x88704 writes!
    let mut regs = TraceRegs::new(0);
    let snap = st.irq_flush_gen;
    assert_eq!(
        st.bh_unmask_rearm_step(&mut regs, snap, 4, false, 1_000, 0x19),
        BhOutcome::Rearmed
    );
    assert!(!st.bh_masked);
    assert_eq!(
        regs.ops,
        vec![
            RegOp::Write(lb.leaf_en_set_reg(), 1),
            RegOp::Write(lb.leaf_reg(), 1),
            RegOp::Wmb,
            RegOp::Write(VF_FAULT_BUFFER_GET, 0x19),
            RegOp::Write(
                VF_FAULT_BUFFER_GET,
                0x19 | GET_GETPTR_CORRUPTED_CLEAR | GET_OVERFLOW_CLEAR
            ),
        ]
    );
    assert!(!regs.ops.iter().any(|op| matches!(
        op,
        RegOp::Write(
            VF_CPU_INTR_TOP_EN_CLEAR | VF_CPU_INTR_TOP_EN_SET | PCFG_XVE_CYA_2,
            _
        )
    )));

    // 5. Disable leaf step (before_channel_destroy): LEAF_EN_CLEAR -> wmb -> LEAF clear -> readback flush
    let mut regs = TraceRegs::new(0);
    assert!(st.disable_leaf_step(&mut regs));
    assert!(!st.handling());
    assert!(!st.leaf_mask_unconfirmed());
    assert_eq!(
        regs.ops,
        vec![
            RegOp::Write(lb.leaf_en_clear_reg(), 1),
            RegOp::Wmb,
            RegOp::Write(lb.leaf_reg(), 1),
            RegOp::Read(lb.leaf_en_clear_reg()),
        ]
    );
}

#[test]
fn msix_mode_skips_pcfg_xve_cya_2_rearm() {
    let lb = ad102_leaf();
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0, IRQ_MODE_MSIX);

    let mut regs = TraceRegs::new(0);
    assert_eq!(st.unmask_hw_step(&mut regs), ArmResult::Armed);
    assert!(!regs
        .ops
        .iter()
        .any(|op| matches!(op, RegOp::Write(PCFG_XVE_CYA_2, _))));

    let mut regs = TraceRegs::new(1);
    assert_eq!(st.top_half_step(&mut regs), TopAction::WakeThread);
    assert!(!regs
        .ops
        .iter()
        .any(|op| matches!(op, RegOp::Write(PCFG_XVE_CYA_2, _))));
    assert!(regs
        .ops
        .contains(&RegOp::Write(VF_CPU_INTR_TOP_EN_CLEAR, 2)));
    assert!(regs.ops.contains(&RegOp::Write(VF_CPU_INTR_TOP_EN_SET, 2)));
}

#[test]
fn top_half_ignores_other_bits_and_disarms_on_link_lost() {
    let lb = ad102_leaf();
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0, IRQ_MODE_MSI);
    let mut regs = TraceRegs::new(0);
    st.unmask_hw_step(&mut regs);

    // Other leaf bits set, bit 0 clear -> TopAction::None, still re-arms single-MSI latch (unix_intr.c:509)
    let mut regs = TraceRegs::new(0x0000_fffe);
    assert_eq!(st.top_half_step(&mut regs), TopAction::None);
    assert_eq!(
        regs.ops,
        vec![RegOp::Read(lb.leaf_reg()), RegOp::Write(PCFG_XVE_CYA_2, 0)]
    );
    assert!(st.handling());
    assert_eq!(st.mode(), IrqMode::IrqActive);

    // PCIe link lost (0xFFFF_FFFF) -> LinkLost, disarmed, FallbackPoll
    let mut regs = TraceRegs::new(u32::MAX);
    assert_eq!(st.top_half_step(&mut regs), TopAction::LinkLost);
    assert!(!st.handling());
    assert_eq!(st.mode(), IrqMode::FallbackPoll);
    assert_eq!(st.stats.storm_trips, 1);
    assert!(st.stats.fallback);
    assert_eq!(st.storm.last_reason, StormReason::LinkLost as u8);
    // Subsequent top-half is a no-op
    let mut regs = TraceRegs::new(1);
    assert_eq!(st.top_half_step(&mut regs), TopAction::None);
    assert!(regs.ops.is_empty());
}

#[test]
fn storm_breaker_consecutive_rate_window_flush_raced_and_channel_lost() {
    let lb = ad102_leaf();

    // 1. 63 consecutive empty IRQs stay active; productive resets; 64th empty trips.
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0, IRQ_MODE_MSI);
    let mut regs = TraceRegs::new(0);
    st.unmask_hw_step(&mut regs);
    let mut now = 1_000_000u64;
    for _ in 0..(CONSECUTIVE_EMPTY_IRQS - 1) {
        let mut r = TraceRegs::new(1);
        assert_eq!(st.top_half_step(&mut r), TopAction::WakeThread);
        let snap = st.irq_flush_gen;
        let mut r2 = TraceRegs::new(0);
        assert_eq!(
            st.bh_unmask_rearm_step(&mut r2, snap, 0, false, now, 0),
            BhOutcome::Rearmed
        );
        now += 10_000_000; // spread out to avoid rate window
    }
    assert_eq!(st.mode(), IrqMode::IrqActive);
    // One productive fault resets empty_streak
    let mut r = TraceRegs::new(1);
    assert_eq!(st.top_half_step(&mut r), TopAction::WakeThread);
    let snap = st.irq_flush_gen;
    let mut r2 = TraceRegs::new(0);
    assert_eq!(
        st.bh_unmask_rearm_step(&mut r2, snap, 1, false, now, 1),
        BhOutcome::Rearmed
    );
    assert_eq!(st.storm.empty_streak, 0);

    // Concurrent flush_locked() raced empties NEVER advance empty_streak
    for _ in 0..100 {
        let mut r = TraceRegs::new(1);
        assert_eq!(st.top_half_step(&mut r), TopAction::WakeThread);
        let snap = st.irq_flush_gen;
        let mut rp = TraceRegs::new(0);
        st.pause_step(&mut rp);
        st.resume_step(&mut rp, 1);
        // resume_step MUST NOT unmask while bh_masked == true!
        assert!(rp.ops.is_empty());
        let mut r2 = TraceRegs::new(0);
        assert_eq!(
            st.bh_unmask_rearm_step(&mut r2, snap, 0, false, now, 1),
            BhOutcome::Rearmed
        );
        now += 1_000;
    }
    assert_eq!(st.mode(), IrqMode::IrqActive);
    assert_eq!(st.storm.empty_streak, 0);
    assert_eq!(st.stats.flush_raced_empty, 100);

    // Now 64 consecutive real empties trip on #64
    for i in 0..CONSECUTIVE_EMPTY_IRQS {
        let mut r = TraceRegs::new(1);
        assert_eq!(st.top_half_step(&mut r), TopAction::WakeThread);
        let snap = st.irq_flush_gen;
        let mut r2 = TraceRegs::new(0);
        let out = st.bh_unmask_rearm_step(&mut r2, snap, 0, false, now, 1);
        now += 50_000_000;
        if i + 1 < CONSECUTIVE_EMPTY_IRQS {
            assert_eq!(out, BhOutcome::Rearmed);
        } else {
            assert_eq!(
                out,
                BhOutcome::FallbackToPoll {
                    reason: StormReason::ConsecutiveEmpty,
                    start_poll: true,
                    leaf_masked: true,
                }
            );
            // Leaf masked, cleared, and readback-flushed on trip
            assert_eq!(
                r2.ops,
                vec![
                    RegOp::Write(lb.leaf_en_clear_reg(), 1),
                    RegOp::Wmb,
                    RegOp::Write(lb.leaf_reg(), 1),
                    RegOp::Read(lb.leaf_en_clear_reg()),
                ]
            );
        }
    }
    assert_eq!(st.mode(), IrqMode::FallbackPoll);
    assert!(!st.handling());
    assert_eq!(st.stats.storm_trips, 1);
    assert!(st.stats.fallback);

    // 2. Rate window: 4096 empties within 100 ms trips even if empty_streak is periodically reset.
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0, IRQ_MODE_MSI);
    let mut regs = TraceRegs::new(0);
    st.unmask_hw_step(&mut regs);
    let mut now = 10_000_000u64;
    let mut tripped = false;
    for i in 1..=EMPTY_IRQS_PER_100MS {
        let mut r = TraceRegs::new(1);
        assert_eq!(st.top_half_step(&mut r), TopAction::WakeThread);
        let snap = st.irq_flush_gen;
        let mut r2 = TraceRegs::new(0);
        let out = st.bh_unmask_rearm_step(&mut r2, snap, 0, false, now, 0);
        now += 10_000; // 10 us -> 4096 * 10 us = 40.96 ms < 100 ms
        if i == EMPTY_IRQS_PER_100MS {
            assert_eq!(
                out,
                BhOutcome::FallbackToPoll {
                    reason: StormReason::RateWindow,
                    start_poll: true,
                    leaf_masked: true,
                }
            );
            tripped = true;
            break;
        }
        assert_eq!(out, BhOutcome::Rearmed);
        if i % 32 == 0 {
            let mut rp = TraceRegs::new(1);
            assert_eq!(st.top_half_step(&mut rp), TopAction::WakeThread);
            let snap_p = st.irq_flush_gen;
            let mut r3 = TraceRegs::new(0);
            assert_eq!(
                st.bh_unmask_rearm_step(&mut r3, snap_p, 1, false, now, 0),
                BhOutcome::Rearmed
            );
        }
    }
    assert!(tripped);

    // 3. Channel lost masks leaf without starting poller and without incrementing storm_trips.
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0, IRQ_MODE_MSI);
    let mut regs = TraceRegs::new(0);
    st.unmask_hw_step(&mut regs);
    let mut r = TraceRegs::new(1);
    assert_eq!(st.top_half_step(&mut r), TopAction::WakeThread);
    let snap = st.irq_flush_gen;
    let mut r2 = TraceRegs::new(0);
    assert_eq!(
        st.bh_unmask_rearm_step(&mut r2, snap, 0, true, 1_000, 0),
        BhOutcome::FallbackToPoll {
            reason: StormReason::ChannelLost,
            start_poll: false,
            leaf_masked: true,
        }
    );
    assert_eq!(st.stats.storm_trips, 0);
    assert!(st.stats.fallback);
    assert!(!st.handling());
}

#[test]
fn teardown_raced_empty_bh_does_not_advance_storm_breaker() {
    let lb = ad102_leaf();
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0, IRQ_MODE_MSI);
    let mut regs = TraceRegs::new(0);
    assert_eq!(st.unmask_hw_step(&mut regs), ArmResult::Armed);

    // Advance to CONSECUTIVE_EMPTY_IRQS - 1 (one empty away from tripping).
    let mut now = 1_000_000u64;
    for _ in 0..(CONSECUTIVE_EMPTY_IRQS - 1) {
        let mut r = TraceRegs::new(1);
        assert_eq!(st.top_half_step(&mut r), TopAction::WakeThread);
        let snap = st.irq_flush_gen;
        let mut r2 = TraceRegs::new(0);
        assert_eq!(
            st.bh_unmask_rearm_step(&mut r2, snap, 0, false, now, 0),
            BhOutcome::Rearmed
        );
        now += 10_000_000;
    }
    let empty_before = st.stats.empty_irqs;
    let streak_before = st.storm.empty_streak;

    // Top-half fires, then teardown runs disable_leaf_step() (handling = false) BEFORE BH finishes.
    let mut r = TraceRegs::new(1);
    assert_eq!(st.top_half_step(&mut r), TopAction::WakeThread);
    let snap = st.irq_flush_gen;
    let mut rd = TraceRegs::new(0);
    st.disable_leaf_step(&mut rd);
    assert!(!st.handling());

    // In-flight BH finishes an empty pass (even with channel_lost=true): must return Inactive with
    // leaf_masked: true, zero reg writes, zero fallback, and zero storm advance!
    let mut r2 = TraceRegs::new(0);
    assert_eq!(
        st.bh_unmask_rearm_step(&mut r2, snap, 0, true, now, 0),
        BhOutcome::Inactive { leaf_masked: true }
    );
    assert!(r2.ops.is_empty());
    assert!(!st.bh_masked);
    assert_eq!(st.mode(), IrqMode::IrqActive);
    assert_eq!(st.stats.empty_irqs, empty_before);
    assert_eq!(st.storm.empty_streak, streak_before);
    assert_eq!(st.stats.storm_trips, 0);
    assert!(!st.stats.fallback);
}

/// Hardware + Linux threaded-IRQ simulator modeling AD102's pulse-on-PUT-advance and
/// pulse-on-GET-write-while-PUT!=GET semantics, single-MSI latch (`0x88704`), and `IRQTF_RUNTHREAD`.
struct SimHw {
    lb: LeafBit,
    ring_size: u32,
    hw_get: u32,
    hw_put: u32,
    leaf_status: u32,
    leaf_en: u32,
    top_en: u32,
    msi_latched: bool,
    msi_pending: bool,
    run_thread: bool,
    bh_retrigger_seen: bool,
    in_bh_or_resume: bool,
    fail_next_write_offset: Option<u32>,
}

impl SimHw {
    fn new(ring_size: u32) -> Self {
        Self {
            lb: ad102_leaf(),
            ring_size,
            hw_get: 0,
            hw_put: 0,
            leaf_status: 0,
            leaf_en: 0,
            top_en: 0,
            msi_latched: false,
            msi_pending: false,
            run_thread: false,
            bh_retrigger_seen: false,
            in_bh_or_resume: false,
            fail_next_write_offset: None,
        }
    }

    fn queued(&self) -> u32 {
        (self.hw_put + self.ring_size - self.hw_get) % self.ring_size
    }

    fn pulse_leaf(&mut self) {
        self.leaf_status |= self.lb.mask();
        self.eval_msi();
    }

    fn eval_msi(&mut self) {
        let leaf_fires = (self.leaf_status & self.leaf_en) != 0;
        let top_fires = (self.top_en & self.lb.top_bit()) != 0;
        if leaf_fires && top_fires && !self.msi_latched {
            self.msi_latched = true;
            self.msi_pending = true;
        }
    }

    fn inject_faults(&mut self, count: u32) -> u32 {
        let mut added = 0;
        for _ in 0..count {
            let next = (self.hw_put + 1) % self.ring_size;
            if next == self.hw_get {
                break;
            }
            self.hw_put = next;
            added += 1;
        }
        if added > 0 {
            self.pulse_leaf();
        }
        added
    }

    fn deliver_top_half(&mut self, st: &mut FaultIrqState) -> bool {
        if !self.msi_pending {
            return false;
        }
        self.msi_pending = false;
        self.in_bh_or_resume = false;
        match st.top_half_step(self) {
            TopAction::WakeThread
            | TopAction::WriteFailed {
                wake_thread: true, ..
            } => {
                self.run_thread = true;
                true
            }
            TopAction::None
            | TopAction::LinkLost
            | TopAction::WriteFailed {
                wake_thread: false, ..
            } => false,
        }
    }

    fn run_bh(&mut self, st: &mut FaultIrqState, max_per_pass: u32, now_ns: u64) -> u32 {
        if !self.run_thread {
            return 0;
        }
        self.run_thread = false;
        let snap = st.irq_flush_gen;
        let mut serviced = 0u32;
        for loop_idx in 0..MAX_BH_LOOPS {
            let avail = self.queued();
            let take = avail.min(max_per_pass);
            if take > 0 {
                self.hw_get = (self.hw_get + take) % self.ring_size;
                serviced += take;
            }
            if loop_idx + 1 < MAX_BH_LOOPS && self.queued() == 0 {
                break;
            }
        }
        let cached_get = self.hw_get;
        self.in_bh_or_resume = true;
        let _ = st.bh_unmask_rearm_step(self, snap, serviced, false, now_ns, cached_get);
        self.in_bh_or_resume = false;
        serviced
    }
}

impl IrqRegs for SimHw {
    fn read32(&mut self, offset: u32) -> u32 {
        if offset == self.lb.leaf_reg() {
            self.leaf_status
        } else if offset == self.lb.leaf_en_clear_reg() || offset == self.lb.leaf_en_set_reg() {
            self.leaf_en
        } else {
            0
        }
    }

    fn write32(&mut self, offset: u32, value: u32) -> bool {
        if self.fail_next_write_offset == Some(offset) {
            self.fail_next_write_offset = None;
            return false;
        }
        if offset == self.lb.leaf_en_set_reg() {
            self.leaf_en |= value;
            self.eval_msi();
        } else if offset == self.lb.leaf_en_clear_reg() {
            self.leaf_en &= !value;
        } else if offset == self.lb.leaf_reg() {
            self.leaf_status &= !value;
        } else if offset == VF_CPU_INTR_TOP_EN_SET {
            if self.in_bh_or_resume {
                self.bh_retrigger_seen = true;
            }
            self.top_en |= value;
            self.eval_msi();
        } else if offset == VF_CPU_INTR_TOP_EN_CLEAR {
            if self.in_bh_or_resume {
                self.bh_retrigger_seen = true;
            }
            self.top_en &= !value;
        } else if offset == PCFG_XVE_CYA_2 {
            if self.in_bh_or_resume {
                self.bh_retrigger_seen = true;
            }
            self.msi_latched = false;
            self.eval_msi();
        } else if offset == VF_FAULT_BUFFER_GET {
            let idx = value & PTR_MASK;
            self.hw_get = idx % self.ring_size;
            // AD102 HW re-evaluates GET != PUT on GET write and pulses leaf if non-empty
            if self.hw_get != self.hw_put {
                self.pulse_leaf();
            }
        }
        true
    }

    fn wmb(&mut self) {}
}

#[test]
fn concurrency_windows_w1_to_w5_never_lose_wakeups() {
    let lb = ad102_leaf();

    // W3: Fault arrives BEFORE initial unmask -> unmask writes GET -> HW pulses -> serviced!
    let mut hw = SimHw::new(128);
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0, IRQ_MODE_MSI);
    st.mask_hw_step(&mut hw, true);
    assert_eq!(hw.inject_faults(3), 3);
    assert!(!hw.msi_pending); // masked before arm
    st.unmask_hw_step(&mut hw);
    assert!(hw.msi_pending, "W3: initial GET write must pulse MSI");
    assert!(hw.deliver_top_half(&mut st));
    assert_eq!(hw.run_bh(&mut st, 16, 1_000), 3);
    assert_eq!(hw.queued(), 0);
    assert!(!hw.bh_retrigger_seen);

    // W1: New fault arrives while leaf is masked during BH service_pass -> BH unmask + GET re-pulses!
    assert_eq!(hw.inject_faults(2), 2);
    assert!(hw.deliver_top_half(&mut st));
    assert!(st.bh_masked);
    // Inject 2 more faults while masked
    let snap = st.irq_flush_gen;
    hw.hw_get = (hw.hw_get + 2) % hw.ring_size; // BH serviced first 2
    assert_eq!(hw.inject_faults(2), 2); // arrived while masked
    assert!(!hw.msi_pending);
    let cached_get = hw.hw_get;
    hw.in_bh_or_resume = true;
    assert_eq!(
        st.bh_unmask_rearm_step(&mut hw, snap, 2, false, 2_000, cached_get),
        BhOutcome::Rearmed
    );
    hw.in_bh_or_resume = false;
    assert!(hw.msi_pending, "W1: two-step GET write must re-pulse MSI");
    assert!(hw.deliver_top_half(&mut st));
    assert_eq!(hw.run_bh(&mut st, 16, 3_000), 2);
    assert_eq!(hw.queued(), 0);
    assert!(!hw.bh_retrigger_seen);

    // W2: Fault arrives AFTER BH unmasks/rearms (drops FaultIntr) and BEFORE BH exits (drops FaultService):
    // top-half fires in that window and sets run_thread (IRQTF_RUNTHREAD) -> next run_bh drains that fault!
    assert_eq!(hw.inject_faults(1), 1);
    assert!(hw.deliver_top_half(&mut st));
    assert!(hw.run_thread);
    // Enter BH (clear run_thread as Linux threaded IRQ does on entry), drain fault 1, rearm leaf:
    hw.run_thread = false;
    let snap = st.irq_flush_gen;
    hw.hw_get = (hw.hw_get + 1) % hw.ring_size;
    let cached_get = hw.hw_get;
    hw.in_bh_or_resume = true;
    assert_eq!(
        st.bh_unmask_rearm_step(&mut hw, snap, 1, false, 4_000, cached_get),
        BhOutcome::Rearmed
    );
    hw.in_bh_or_resume = false;
    assert!(!st.bh_masked);
    // Window between BH rearm and BH exit: new fault arrives and top-half runs immediately!
    assert_eq!(hw.inject_faults(1), 1);
    assert!(hw.msi_pending, "W2: fault after BH rearm must pulse MSI");
    assert!(hw.deliver_top_half(&mut st));
    assert!(
        hw.run_thread,
        "W2: top-half must re-arm run_thread before BH exit"
    );
    assert!(st.bh_masked);
    // Next BH runs and drains the fault that arrived in the post-rearm window:
    assert_eq!(hw.run_bh(&mut st, 16, 4_500), 1);
    assert!(!st.bh_masked);
    assert_eq!(hw.queued(), 0);

    // W4: More faults queued than MAX_BH_LOOPS * max_per_pass -> BH exits after 4 loops,
    // two-step write_get immediately re-pulses MSI, second BH drains the rest!
    assert_eq!(hw.inject_faults(25), 25);
    assert!(hw.deliver_top_half(&mut st));
    assert_eq!(hw.run_bh(&mut st, 4, 5_000), 16); // 4 loops * 4 = 16
    assert_eq!(hw.queued(), 9);
    assert!(
        hw.msi_pending,
        "W4: residual entries must trigger fresh MSI"
    );
    assert!(hw.deliver_top_half(&mut st));
    assert_eq!(hw.run_bh(&mut st, 4, 6_000), 9);
    assert_eq!(hw.queued(), 0);
    assert!(!hw.bh_retrigger_seen);

    // W5: Concurrent flush_locked() pauses & drains between top-half and BH ->
    // resume_step leaves leaf masked (bh_masked == true), BH sees flush_gen mismatch (no empty_streak),
    // then BH unmasks cleanly and subsequent faults still deliver!
    assert_eq!(hw.inject_faults(5), 5);
    assert!(hw.deliver_top_half(&mut st));
    assert!(st.bh_masked);
    hw.in_bh_or_resume = true;
    st.pause_step(&mut hw);
    hw.hw_get = hw.hw_put; // flush_locked drained all 5
    let flush_get = hw.hw_get;
    st.resume_step(&mut hw, flush_get);
    hw.in_bh_or_resume = false;
    assert_eq!(
        hw.leaf_en & lb.mask(),
        0,
        "W5: resume must not unmask while bh_masked"
    );
    assert_eq!(hw.run_bh(&mut st, 16, 7_000), 0);
    assert_eq!(st.storm.empty_streak, 0);
    assert_eq!(st.stats.flush_raced_empty, 1);
    assert_eq!(hw.leaf_en & lb.mask(), lb.mask(), "W5: BH unmasked cleanly");
    assert!(!hw.bh_retrigger_seen);

    // Standalone flush_locked (no BH in flight): pause masks leaf, resume unmasks + re-pulses if PUT!=GET
    hw.in_bh_or_resume = true;
    st.pause_step(&mut hw);
    assert_eq!(hw.leaf_en & lb.mask(), 0);
    assert_eq!(hw.inject_faults(2), 2);
    let cur_get = hw.hw_get;
    st.resume_step(&mut hw, cur_get);
    hw.in_bh_or_resume = false;
    assert_eq!(hw.leaf_en & lb.mask(), lb.mask());
    assert!(
        hw.msi_pending,
        "W5: resume write_get must re-pulse newly arrived faults"
    );
    assert!(hw.deliver_top_half(&mut st));
    assert_eq!(hw.run_bh(&mut st, 16, 8_000), 2);
    assert_eq!(hw.queued(), 0);
    assert!(!hw.bh_retrigger_seen);
}

#[test]
fn nr_fault_event_matcher_recognizes_gmcapi_40001_and_legacy_1005() {
    assert_eq!(GMCAPI_MMU_FAULT_QUEUED, 0x0004_0001);
    assert_eq!(RPC_EVENT_MMU_FAULT_QUEUED, 0x1005);

    assert!(is_nr_fault_event(&StatusRecord::GmcEvent {
        command: GMCAPI_MMU_FAULT_QUEUED,
        size: 0,
    }));
    assert!(!is_nr_fault_event(&StatusRecord::GmcEvent {
        command: gmcapi_cmd::GSP_RESUME_DONE,
        size: 0,
    }));
    assert!(is_nr_fault_event(&StatusRecord::RpcEvent {
        function: event::MMU_FAULT_QUEUED,
        sequence: 1,
    }));
    assert!(!is_nr_fault_event(&StatusRecord::RpcEvent {
        function: event::POST_EVENT,
        sequence: 2,
    }));
    assert!(!is_nr_fault_event(&StatusRecord::Awaited));
    assert!(!is_nr_fault_event(&StatusRecord::Ignored));
}

#[test]
fn gsp_gmc_status_classifier_gmcapi_mmu_fault_queued_triggers_nr_kick_predicate() {
    let mut kicks = 0u32;
    let mut other = 0u32;

    // GMCAPI MMU_FAULT_QUEUED (0x40001) wire payload classified by `gsp_gmc::classify_status_record`.
    let mut gmc_buf = [0u8; GMCAPI_HEADER_BYTES];
    GmcApiHeader::request(GMCAPI_MMU_FAULT_QUEUED, 0, 1, 0)
        .encode(&mut gmc_buf)
        .unwrap();
    let rec = classify_status_record(NVDM_TYPE_GMCAPI, &gmc_buf, 0, 0);
    if is_nr_fault_event(&rec) {
        kicks += 1;
    } else {
        other += 1;
    }
    assert_eq!((kicks, other), (1, 0));

    // Legacy RPC event 0x1005 also kicks; POST_EVENT does not.
    for func_id in [event::MMU_FAULT_QUEUED, event::POST_EVENT] {
        let mut rpc_buf = [0u8; RPC_HEADER_BYTES + 8];
        RpcHeader::request(func_id, 8, 2, 0)
            .encode(&mut rpc_buf)
            .unwrap();
        let rec = classify_status_record(NVDM_TYPE_RM_RPC, &rpc_buf, 0, 0);
        if is_nr_fault_event(&rec) {
            kicks += 1;
        } else {
            other += 1;
        }
    }
    assert_eq!((kicks, other), (2, 1));
}

#[test]
fn fuzz_r620_irq() {
    let lb = ad102_leaf();
    let mut seed = 0x57fa_1712_9e37_79b9u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for _trial in 0..128 {
        let mut hw = SimHw::new(256);
        let mut st = FaultIrqState::EMPTY;
        st.prepare(lb, 0, IRQ_MODE_MSI);
        st.mask_hw_step(&mut hw, true);
        st.unmask_hw_step(&mut hw);

        let mut total_injected = 0u64;
        let mut total_consumed = 0u64;
        let mut now_ns = 1_000_000u64;

        for _step in 0..400 {
            if st.mode() != IrqMode::IrqActive {
                break;
            }
            now_ns += 500_000;
            match next() % 10 {
                0..=3 => {
                    // Hardware fault burst arrives
                    let n = (next() % 10 + 1) as u32;
                    total_injected += u64::from(hw.inject_faults(n));
                }
                4..=5 => {
                    // Top-half runs if MSI pending
                    hw.deliver_top_half(&mut st);
                }
                6..=7 => {
                    // BH runs if scheduled
                    total_consumed += u64::from(hw.run_bh(&mut st, 3, now_ns));
                }
                8 => {
                    // Concurrent flush_locked()
                    hw.in_bh_or_resume = true;
                    st.pause_step(&mut hw);
                    assert_eq!(st.pause_count, 1);
                    let flushed = hw.queued();
                    hw.hw_get = hw.hw_put;
                    total_consumed += u64::from(flushed);
                    let cur_get = hw.hw_get;
                    st.resume_step(&mut hw, cur_get);
                    hw.in_bh_or_resume = false;
                    assert_eq!(st.pause_count, 0);
                }
                _ => {
                    // Occasional spurious pulse (rare enough not to trip storm breaker on every trial)
                    if next() % 8 == 0 {
                        hw.pulse_leaf();
                    }
                }
            }
        }

        // Drain all remaining faults via IRQ delivery (if still IrqActive)
        if st.mode() == IrqMode::IrqActive {
            for _ in 0..128 {
                let progressed = hw.deliver_top_half(&mut st);
                let drained = hw.run_bh(&mut st, 8, now_ns);
                total_consumed += u64::from(drained);
                now_ns += 500_000;
                if !progressed && drained == 0 && hw.queued() == 0 {
                    break;
                }
            }
            assert_eq!(hw.queued(), 0, "zero lost faults in fuzz trial");
            assert_eq!(total_consumed, total_injected);
            assert!(!st.bh_masked);
            assert_eq!(st.pause_count, 0);
        }

        // Never saw retrigger_top or 0x88704 during BH or resume_step
        assert!(!hw.bh_retrigger_seen);

        // Teardown leaves leaf masked and handling disabled
        st.disable_leaf_step(&mut hw);
        st.mask_hw_step(&mut hw, true);
        assert!(!st.handling());
        assert_eq!(hw.leaf_en & lb.mask(), 0);
        assert_eq!(hw.top_en & lb.top_bit(), 0);
    }
}

#[test]
fn pre_service_top_half_coalescing_keeps_bh_masked_idempotent() {
    let lb = ad102_leaf();
    let mut hw = SimHw::new(64);
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0, IRQ_MODE_MSI);
    st.mask_hw_step(&mut hw, true);
    assert_eq!(st.unmask_hw_step(&mut hw), ArmResult::Armed);

    assert_eq!(hw.inject_faults(1), 1);
    assert!(hw.deliver_top_half(&mut st));
    assert!(hw.run_thread);
    hw.pulse_leaf();
    hw.msi_pending = true;
    assert!(hw.deliver_top_half(&mut st));
    assert!(st.bh_masked);
    assert_eq!(hw.run_bh(&mut st, 16, 4_000), 1);
    assert!(!st.bh_masked);
    assert_eq!(hw.queued(), 0);
}

#[test]
fn unmask_hw_step_propagates_write_failures_and_rolls_back_leaf() {
    let lb = ad102_leaf();

    // 1. First write (LEAF_EN_SET) fails -> Failed { rollback_ok: true }, handling stays false, no extra writes.
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0x10, IRQ_MODE_MSI);
    let mut regs = TraceRegs::new(0);
    regs.fail_on_write = Some(0);
    assert_eq!(
        st.unmask_hw_step(&mut regs),
        ArmResult::Failed { rollback_ok: true }
    );
    assert!(!st.handling());
    assert_eq!(regs.ops, vec![RegOp::Write(lb.leaf_en_set_reg(), 1)]);

    // 2. TOP_EN_SET fails AFTER LEAF_EN_SET succeeded -> rolls back leaf (mask+clear) and reports rollback_ok=true.
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0x10, IRQ_MODE_MSI);
    let mut regs = TraceRegs::new(0);
    regs.fail_on_write = Some(4); // write 0:LEAF_EN_SET, 1:LEAF, 2:GET, 3:GET_CLEAR, 4:TOP_EN_SET
    assert_eq!(
        st.unmask_hw_step(&mut regs),
        ArmResult::Failed { rollback_ok: true }
    );
    assert!(!st.handling());
    assert_eq!(
        regs.ops[regs.ops.len() - 4..],
        [
            RegOp::Write(lb.leaf_en_clear_reg(), 1),
            RegOp::Wmb,
            RegOp::Write(lb.leaf_reg(), 1),
            RegOp::Read(lb.leaf_en_clear_reg()),
        ]
    );

    // 3. TOP_EN_SET AND rollback writes all fail -> Failed { rollback_ok: false }, handling stays false,
    //    leaf_mask_unconfirmed() stays true, and a subsequent arm retry failing at LEAF_EN_SET STILL reports
    //    rollback_ok: false while masking fails (and clears the flag once rollback masking succeeds).
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0x10, IRQ_MODE_MSI);
    let mut regs = TraceRegs::new(0);
    regs.fail_after_write = Some(4);
    assert_eq!(
        st.unmask_hw_step(&mut regs),
        ArmResult::Failed { rollback_ok: false }
    );
    assert!(!st.handling());
    assert!(st.leaf_mask_unconfirmed());

    // Arm retry fails at LEAF_EN_SET AND rollback mask also fails -> rollback_ok: false!
    let mut retry_fail = TraceRegs::new(0);
    retry_fail.fail_after_write = Some(0);
    assert_eq!(
        st.unmask_hw_step(&mut retry_fail),
        ArmResult::Failed { rollback_ok: false }
    );
    assert!(st.leaf_mask_unconfirmed());

    // 4. reset_to_poll and prepare MUST refuse to discard/replace an unconfirmed leaf until quiescence is confirmed.
    assert!(!st.reset_to_poll(IrqMode::PollOnly));
    assert!(!st.reset_to_poll(IrqMode::FallbackPoll));
    assert!(st.leaf_valid());
    assert!(st.leaf_mask_unconfirmed());
    // Explicit mask confirmation (or confirm_hardware_quiesced on device removal) unlocks reset/prepare.
    assert!(st.mask_hw_step(&mut TraceRegs::new(0), true));
    assert!(!st.leaf_mask_unconfirmed());

    assert!(!st.reset_to_poll(IrqMode::IrqActive));
    assert!(!st.reset_to_poll(IrqMode::ProbeOnly));
    assert!(!st.prepare(lb, 0x20, IRQ_MODE_MSI));
    assert_eq!(st.mode(), IrqMode::IrqActive);
    assert!(st.leaf_valid());
    assert!(st.reset_to_poll(IrqMode::PollOnly));
    assert_eq!(st.mode(), IrqMode::PollOnly);
    assert!(!st.leaf_valid());
    assert!(st.reset_to_poll(IrqMode::ProbeOnly));
    assert!(!st.reset_to_poll(IrqMode::FallbackPoll));
    assert!(!st.prepare(lb, 0x20, IRQ_MODE_MSI));
    assert_eq!(st.mode(), IrqMode::ProbeOnly);
    assert!(st.reset_to_poll(IrqMode::PollOnly));
    assert!(st.prepare(lb, 0x20, IRQ_MODE_MSI));
    assert_eq!(st.mode(), IrqMode::IrqActive);
}

#[test]
fn rolling_storm_window_catches_burst_straddling_100ms_boundary() {
    for base_ns in [0u64, 90_000_000, 1_234_567_890] {
        let mut sb = StormBreaker::EMPTY;
        // 1 empty at base_ns, then 2048 near +99 ms and 2048 near +101 ms (with periodic productive wakeups
        // to keep empty_streak < 64): rolling 100 ms window must catch the 4096 burst straddling +100 ms
        // regardless of starting bucket alignment.
        assert_eq!(sb.on_empty(base_ns), None);
        sb.on_productive();
        for i in 0..2048u32 {
            assert_eq!(sb.on_empty(base_ns + 99_000_000 + u64::from(i)), None);
            if (i + 1) % 32 == 0 {
                sb.on_productive();
            }
        }
        for i in 0..2047u32 {
            assert_eq!(
                sb.on_empty(base_ns + 101_000_000 + u64::from(i)),
                None,
                "base_ns={base_ns}: must not trip before wakeup 4096 (i={i})"
            );
            if (i + 1) % 32 == 0 {
                sb.on_productive();
            }
        }
        assert_eq!(
            sb.on_empty(base_ns + 101_000_000 + 2047),
            Some(StormReason::RateWindow),
            "base_ns={base_ns}: must trip on exactly wakeup 4096"
        );
    }
}

#[test]
fn top_half_during_active_pause_classifies_drained_bh_as_flush_raced() {
    let lb = ad102_leaf();
    let mut hw = SimHw::new(64);
    let mut st = FaultIrqState::EMPTY;
    st.prepare(lb, 0, IRQ_MODE_MSI);
    st.mask_hw_step(&mut hw, true);
    assert_eq!(st.unmask_hw_step(&mut hw), ArmResult::Armed);

    // Fault sets MSI pending BEFORE pause, then pause_step runs BEFORE top_half_step, then flush drains,
    // then resume_step runs, then BH runs: must count flush_raced_empty (NOT unexplained empty_irqs!).
    assert_eq!(hw.inject_faults(2), 2);
    assert!(hw.msi_pending);
    hw.in_bh_or_resume = true;
    st.pause_step(&mut hw);
    hw.in_bh_or_resume = false;
    // Pending MSI arrives during active pause (simulate leaf re-pulsed before drain):
    hw.leaf_status |= lb.mask();
    assert!(hw.deliver_top_half(&mut st));
    let snap = st.irq_flush_gen;
    // Flush drains the ring and resumes:
    hw.hw_get = hw.hw_put;
    let flush_get = hw.hw_get;
    hw.in_bh_or_resume = true;
    st.resume_step(&mut hw, flush_get);
    let out = st.bh_unmask_rearm_step(&mut hw, snap, 0, false, 10_000, flush_get);
    assert_eq!(out, BhOutcome::Rearmed);
    assert_eq!(st.stats.empty_irqs, 0);
    assert_eq!(st.stats.flush_raced_empty, 1);
    assert_eq!(st.storm.empty_streak, 0);
}

#[test]
fn rolling_storm_window_retains_in_window_events_and_expires_mixed_age_individually() {
    let mut sb = StormBreaker::EMPTY;
    // 2048 empty wakeups near 9 ms and 2048 near 101 ms: all 4096 wakeups fall within 92 ms
    // (< 100 ms), so the window must stay None through wakeup 4095 and trip on EXACTLY wakeup 4096.
    for i in 0..2048u32 {
        assert_eq!(sb.on_empty(9_000_000 + u64::from(i)), None);
        if (i + 1) % 32 == 0 {
            sb.on_productive();
        }
    }
    for i in 0..2047u32 {
        assert_eq!(
            sb.on_empty(101_000_000 + u64::from(i)),
            None,
            "must not trip before wakeup 4096 (i={i})"
        );
        if (i + 1) % 32 == 0 {
            sb.on_productive();
        }
    }
    assert_eq!(
        sb.on_empty(101_000_000 + 2047),
        Some(StormReason::RateWindow),
        "must trip on exactly wakeup 4096"
    );

    // Mixed-age case: 2047 wakeups at 0 ms (expired at 101 ms), 1 wakeup at 9 ms (in-window),
    // and 2048 wakeups at 101 ms -> only 2049 wakeups are inside the 100 ms window, MUST NOT trip!
    let mut sb_mixed = StormBreaker::EMPTY;
    for i in 0..2047u32 {
        assert_eq!(sb_mixed.on_empty(u64::from(i)), None);
        if (i + 1) % 32 == 0 {
            sb_mixed.on_productive();
        }
    }
    assert_eq!(sb_mixed.on_empty(9_000_000), None);
    sb_mixed.on_productive();
    for i in 0..2048u32 {
        assert_eq!(
            sb_mixed.on_empty(101_000_000 + u64::from(i)),
            None,
            "expired 0 ms wakeups must not trip RateWindow (i={i})"
        );
        if (i + 1) % 32 == 0 {
            sb_mixed.on_productive();
        }
    }
    assert_eq!(sb_mixed.window_empty, 2049);

    // Contrast: 2048 wakeups at 0 ms + 2048 at 101 ms -> all 2048 at 0 ms expire, window_empty == 2048.
    let mut sb2 = StormBreaker::EMPTY;
    for i in 0..2048u32 {
        assert_eq!(sb2.on_empty(u64::from(i)), None);
        if (i + 1) % 32 == 0 {
            sb2.on_productive();
        }
    }
    for i in 0..2048u32 {
        assert_eq!(sb2.on_empty(101_000_000 + u64::from(i)), None);
        if (i + 1) % 32 == 0 {
            sb2.on_productive();
        }
    }
    assert_eq!(sb2.window_empty, 2048);
}

#[test]
fn irq_write_failure_paths_reject_double_arm_report_top_half_bh_mask_and_pause_failures() {
    let lb = ad102_leaf();

    // 1. Second unmask_hw_step while already armed returns AlreadyArmed with ZERO MMIO writes.
    let mut st = FaultIrqState::EMPTY;
    assert!(st.prepare(lb, 0x10, IRQ_MODE_MSI));
    let mut regs = TraceRegs::new(0);
    assert_eq!(st.unmask_hw_step(&mut regs), ArmResult::Armed);
    assert!(st.handling());
    let mut regs2 = TraceRegs::new(0);
    regs2.fail_after_write = Some(0);
    assert_eq!(st.unmask_hw_step(&mut regs2), ArmResult::AlreadyArmed);
    assert!(regs2.ops.is_empty());
    assert!(st.handling());

    // 2a. pause_step failure on LEAF_EN_CLEAR returns MaskFailed, leaves pause_count/flush_gen untouched,
    //     and MUST NOT clear LEAF status (preserving any pending fault pulse).
    let mut r_fail = TraceRegs::new(0);
    r_fail.fail_on_write = Some(0);
    assert_eq!(st.pause_step(&mut r_fail), PauseResult::MaskFailed);
    assert_eq!(st.pause_count, 0);
    assert_eq!(st.flush_gen, 0);
    assert_eq!(r_fail.ops, vec![RegOp::Write(lb.leaf_en_clear_reg(), 1)]);

    // 2b. Partial pause failure (LEAF_EN_CLEAR succeeds, status clear fails) returns StatusClearFailedNeedsResume
    //     and commits pause_count/flush_gen so calling resume_step restores delivery cleanly.
    let mut r_partial = TraceRegs::new(0);
    r_partial.fail_on_write = Some(1); // 0:LEAF_EN_CLEAR ok, 1:LEAF status clear fails
    assert_eq!(
        st.pause_step(&mut r_partial),
        PauseResult::StatusClearFailedNeedsResume
    );
    assert_eq!(st.pause_count, 1);
    assert_eq!(st.flush_gen, 1);
    let mut r_resume = TraceRegs::new(0);
    assert!(st.resume_step(&mut r_resume, 0x20));
    assert_eq!(st.pause_count, 0);
    assert!(
        r_resume
            .ops
            .contains(&RegOp::Write(lb.leaf_en_set_reg(), lb.mask())),
        "resume_step after StatusClearFailedNeedsResume must restore leaf delivery"
    );

    // 2c. Full pause succeeds and nested pause takes zero-write path.
    let mut r_ok = TraceRegs::new(0);
    assert_eq!(st.pause_step(&mut r_ok), PauseResult::Paused);
    assert_eq!(st.pause_count, 1);
    assert_eq!(
        r_ok.ops,
        vec![
            RegOp::Write(lb.leaf_en_clear_reg(), 1),
            RegOp::Wmb,
            RegOp::Write(lb.leaf_reg(), 1),
        ]
    );
    let mut r_nest = TraceRegs::new(0);
    assert_eq!(st.pause_step(&mut r_nest), PauseResult::Paused);
    assert_eq!(st.pause_count, 2);
    assert!(r_nest.ops.is_empty());

    // 3. Top-half XVE MSI latch-clear failure returns WriteFailed { wake_thread: false, leaf_masked: false },
    //    records StormReason::WriteFailed (NOT LinkLost!), and marks leaf_mask_unconfirmed().
    let mut st = FaultIrqState::EMPTY;
    assert!(st.prepare(lb, 0, IRQ_MODE_MSI));
    assert_eq!(st.unmask_hw_step(&mut TraceRegs::new(0)), ArmResult::Armed);
    let mut r_xve = TraceRegs::new(0);
    r_xve.fail_on_write = Some(0);
    assert_eq!(
        st.top_half_step(&mut r_xve),
        TopAction::WriteFailed {
            wake_thread: false,
            leaf_masked: false,
        }
    );
    assert!(!st.handling());
    assert!(st.leaf_mask_unconfirmed());
    assert_eq!(st.mode(), IrqMode::FallbackPoll);
    assert_eq!(st.storm.last_reason, StormReason::WriteFailed as u8);

    // 4a. Top-half LEAF_EN_CLEAR failure on a pending leaf does NOT retrigger top-level delivery,
    //     returns WriteFailed { wake_thread: true, leaf_masked: false }, records StormReason::WriteFailed,
    //     and leaves BH returning Inactive { leaf_masked: false } so caller knows hardware quiescence is unconfirmed.
    let mut st = FaultIrqState::EMPTY;
    assert!(st.prepare(lb, 0, IRQ_MODE_MSI));
    assert_eq!(st.unmask_hw_step(&mut TraceRegs::new(0)), ArmResult::Armed);
    let mut r_mask_fail = TraceRegs::new(1);
    r_mask_fail.fail_on_write = Some(0); // LEAF_EN_CLEAR rejected
    assert_eq!(
        st.top_half_step(&mut r_mask_fail),
        TopAction::WriteFailed {
            wake_thread: true,
            leaf_masked: false,
        }
    );
    assert!(!st.handling());
    assert!(st.leaf_mask_unconfirmed());
    assert_eq!(st.mode(), IrqMode::FallbackPoll);
    assert_eq!(st.storm.last_reason, StormReason::WriteFailed as u8);
    assert!(
        !r_mask_fail.ops.iter().any(|op| matches!(
            op,
            RegOp::Write(VF_CPU_INTR_TOP_EN_CLEAR, _)
                | RegOp::Write(VF_CPU_INTR_TOP_EN_SET, _)
                | RegOp::Write(PCFG_XVE_CYA_2, _)
        )),
        "must not retrigger top-level delivery when LEAF_EN_CLEAR failed"
    );
    let mut r_bh_after = TraceRegs::new(0);
    assert_eq!(
        st.bh_unmask_rearm_step(&mut r_bh_after, st.irq_flush_gen, 1, false, 1_000, 1),
        BhOutcome::Inactive { leaf_masked: false }
    );
    assert!(r_bh_after.ops.is_empty());

    // 4b. Top-half TOP_EN_SET write failure AFTER posted LEAF_EN_CLEAR succeeded returns
    //     WriteFailed { wake_thread: true, leaf_masked: true }, records StormReason::WriteFailed,
    //     and leaves BH reporting Inactive { leaf_masked: false } until device-side BAR0 readback
    //     confirms quiescence (matching reset_to_poll / prepare guards).
    let mut st = FaultIrqState::EMPTY;
    assert!(st.prepare(lb, 0, IRQ_MODE_MSI));
    assert_eq!(st.unmask_hw_step(&mut TraceRegs::new(0)), ArmResult::Armed);
    let mut r_top = TraceRegs::new(1);
    r_top.fail_on_write = Some(3); // 0:LEAF_EN_CLEAR, 1:LEAF, 2:TOP_EN_CLEAR, 3:TOP_EN_SET
    assert_eq!(
        st.top_half_step(&mut r_top),
        TopAction::WriteFailed {
            wake_thread: true,
            leaf_masked: true,
        }
    );
    assert!(!st.handling());
    assert!(!st.leaf_mask_unconfirmed());
    assert!(!st.leaf_quiesced());
    assert_eq!(st.mode(), IrqMode::FallbackPoll);
    assert_eq!(st.storm.last_reason, StormReason::WriteFailed as u8);
    assert_eq!(
        st.bh_unmask_rearm_step(&mut TraceRegs::new(0), st.irq_flush_gen, 1, false, 1_000, 1),
        BhOutcome::Inactive { leaf_masked: false }
    );
    assert!(st.mask_hw_step(&mut TraceRegs::new(0), true));
    assert!(st.leaf_quiesced());
    assert_eq!(
        st.bh_unmask_rearm_step(&mut TraceRegs::new(0), st.irq_flush_gen, 1, false, 1_000, 1),
        BhOutcome::Inactive { leaf_masked: true }
    );

    // 4c. SimHw honors wake_thread on TopAction::WriteFailed: one-shot TOP_EN_SET rejection wakes BH and drains
    //     the queued fault, while one-shot XVE rejection with no pending leaf does NOT wake BH.
    let mut hw = SimHw::new(64);
    let mut st = FaultIrqState::EMPTY;
    assert!(st.prepare(lb, 0, IRQ_MODE_MSI));
    assert!(st.mask_hw_step(&mut hw, true));
    assert_eq!(st.unmask_hw_step(&mut hw), ArmResult::Armed);
    assert_eq!(hw.inject_faults(3), 3);
    hw.fail_next_write_offset = Some(VF_CPU_INTR_TOP_EN_SET);
    assert!(
        hw.deliver_top_half(&mut st),
        "WriteFailed {{ wake_thread: true }} must schedule BH drain in SimHw"
    );
    assert_eq!(st.mode(), IrqMode::FallbackPoll);
    assert_eq!(st.storm.last_reason, StormReason::WriteFailed as u8);
    assert_eq!(hw.run_bh(&mut st, 16, 5_000), 3);
    assert_eq!(hw.queued(), 0);

    let mut hw2 = SimHw::new(64);
    let mut st2 = FaultIrqState::EMPTY;
    assert!(st2.prepare(lb, 0, IRQ_MODE_MSI));
    assert!(st2.mask_hw_step(&mut hw2, true));
    assert_eq!(st2.unmask_hw_step(&mut hw2), ArmResult::Armed);
    hw2.msi_pending = true; // MSI arrives with leaf status already cleared
    hw2.fail_next_write_offset = Some(PCFG_XVE_CYA_2);
    assert!(
        !hw2.deliver_top_half(&mut st2),
        "WriteFailed {{ wake_thread: false }} must not schedule BH"
    );
    assert!(!hw2.run_thread, "no-wake path must leave run_thread false");
    assert_eq!(st2.stats.bh_runs, 0);
    assert_eq!(hw2.run_bh(&mut st2, 16, 5_000), 0);
    assert_eq!(st2.stats.bh_runs, 0);
    assert_eq!(st2.storm.last_reason, StormReason::WriteFailed as u8);

    // 4d. Deferred/paused arm MUST NOT succeed over an unconfirmed leaf; rollback_arm requires device readback
    //     confirmation before clearing leaf_mask_unconfirmed (a readback returning u32::MAX keeps rollback_ok=false).
    let mut st_def = FaultIrqState::EMPTY;
    assert!(st_def.prepare(lb, 0, IRQ_MODE_MSI));
    // mask_hw_step writes succeed, but device readback returns u32::MAX -> leaf_mask_unconfirmed stays true!
    assert!(!st_def.mask_hw_step(&mut TraceRegs::new(u32::MAX), false));
    assert!(st_def.leaf_mask_unconfirmed());
    assert!(!st_def.leaf_quiesced());
    assert_eq!(
        st_def.pause_step(&mut TraceRegs::new(0)),
        PauseResult::Paused
    );
    assert_eq!(st_def.pause_count, 1);
    // Deferred arm rollback whose writes succeed but device readback returns u32::MAX MUST keep warning & rollback_ok=false!
    let mut r_def_unconf = TraceRegs::new(u32::MAX);
    assert_eq!(
        st_def.unmask_hw_step(&mut r_def_unconf),
        ArmResult::Failed { rollback_ok: false }
    );
    assert!(!st_def.handling());
    assert!(st_def.leaf_mask_unconfirmed());
    assert!(!st_def.leaf_quiesced());
    assert!(!r_def_unconf
        .ops
        .iter()
        .any(|op| matches!(op, RegOp::Write(VF_CPU_INTR_TOP_EN_SET, _))));
    // Confirm mask via mask_hw_step (readback == 0) -> deferred arm while paused now succeeds!
    assert!(st_def.mask_hw_step(&mut TraceRegs::new(0), false));
    assert!(!st_def.leaf_mask_unconfirmed());
    assert!(st_def.leaf_quiesced());
    assert_eq!(
        st_def.unmask_hw_step(&mut TraceRegs::new(0)),
        ArmResult::Armed
    );
    assert!(st_def.handling());
    assert!(!st_def.leaf_quiesced());
    // While armed (handling == true, leaf_quiesced == false), reset_to_poll MUST reject discarding the live leaf!
    assert!(!st_def.reset_to_poll(IrqMode::PollOnly));
    assert!(st_def.handling());
    assert!(st_def.leaf_valid());
    // After confirmed mask_hw_step, reset_to_poll succeeds cleanly:
    assert!(st_def.mask_hw_step(&mut TraceRegs::new(0), true));
    assert!(st_def.leaf_quiesced());
    assert!(st_def.reset_to_poll(IrqMode::PollOnly));
    assert!(!st_def.leaf_valid());

    // 4e. resume_step clears leaf_mask_unconfirmed after a successful rearm retry, while preserving it on deferred no-write.
    let mut st_res = FaultIrqState::EMPTY;
    assert!(st_res.prepare(lb, 0, IRQ_MODE_MSI));
    assert_eq!(
        st_res.unmask_hw_step(&mut TraceRegs::new(0)),
        ArmResult::Armed
    );
    assert_eq!(
        st_res.pause_step(&mut TraceRegs::new(0)),
        PauseResult::Paused
    );
    let mut r_res_fail = TraceRegs::new(0);
    // 0:LEAF_EN_SET ok, 1:LEAF clear ok, 2:GET fails -> rollback LEAF_EN_CLEAR fails -> leaf_mask_unconfirmed = true
    r_res_fail.fail_after_write = Some(2);
    assert!(!st_res.resume_step(&mut r_res_fail, 0x10));
    assert!(st_res.leaf_mask_unconfirmed());
    // Deferred no-write resume (while bh_masked) preserves the warning:
    st_res.bh_masked = true;
    assert!(st_res.resume_step(&mut TraceRegs::new(0), 0x10));
    assert!(st_res.leaf_mask_unconfirmed());
    // Actual successful resume retry clears the warning:
    st_res.bh_masked = false;
    assert!(st_res.resume_step(&mut TraceRegs::new(0), 0x10));
    assert!(!st_res.leaf_mask_unconfirmed());

    // 4f. FallbackPoll with unconfirmed leaf blocks both reset_to_poll and prepare until confirm_hardware_quiesced.
    let mut st_fb = FaultIrqState::EMPTY;
    assert!(st_fb.prepare(lb, 0, IRQ_MODE_MSI));
    assert_eq!(
        st_fb.unmask_hw_step(&mut TraceRegs::new(0)),
        ArmResult::Armed
    );
    let mut r_fb_fail = TraceRegs::new(1);
    r_fb_fail.fail_on_write = Some(0);
    assert_eq!(
        st_fb.top_half_step(&mut r_fb_fail),
        TopAction::WriteFailed {
            wake_thread: true,
            leaf_masked: false,
        }
    );
    assert!(st_fb.leaf_mask_unconfirmed());
    assert!(!st_fb.reset_to_poll(IrqMode::PollOnly));
    assert!(!st_fb.prepare(lb, 0, IRQ_MODE_MSI));
    assert!(st_fb.leaf_valid());
    assert_eq!(
        st_fb.bh_unmask_rearm_step(
            &mut TraceRegs::new(0),
            st_fb.irq_flush_gen,
            0,
            false,
            1_000,
            0
        ),
        BhOutcome::Inactive { leaf_masked: false }
    );
    // Device-side readback failure (0xFFFF_FFFF) keeps leaf_mask_unconfirmed set:
    assert!(!st_fb.mask_hw_step(&mut TraceRegs::new(u32::MAX), true));
    assert!(st_fb.leaf_mask_unconfirmed());
    // Independent hardware shutdown acknowledgment unlocks reset_to_poll and prepare:
    st_fb.confirm_hardware_quiesced();
    assert!(!st_fb.leaf_mask_unconfirmed());
    assert!(st_fb.reset_to_poll(IrqMode::PollOnly));
    assert!(st_fb.prepare(lb, 0, IRQ_MODE_MSI));

    // 5. BH fallback reports leaf_masked: false when LEAF_EN_CLEAR fails on channel_lost,
    //    and reports StormReason::WriteFailed on GET write failure.
    let mut st = FaultIrqState::EMPTY;
    assert!(st.prepare(lb, 0, IRQ_MODE_MSI));
    assert_eq!(st.unmask_hw_step(&mut TraceRegs::new(0)), ArmResult::Armed);
    let mut r_ch = TraceRegs::new(0);
    r_ch.fail_on_write = Some(0);
    assert_eq!(
        st.bh_unmask_rearm_step(&mut r_ch, 0, 0, true, 1_000, 0),
        BhOutcome::FallbackToPoll {
            reason: StormReason::ChannelLost,
            start_poll: false,
            leaf_masked: false,
        }
    );
    assert!(st.leaf_mask_unconfirmed());

    let mut st = FaultIrqState::EMPTY;
    assert!(st.prepare(lb, 0, IRQ_MODE_MSI));
    assert_eq!(st.unmask_hw_step(&mut TraceRegs::new(0)), ArmResult::Armed);
    let mut r_rb = TraceRegs::new(0);
    // 0:LEAF_EN_SET ok, 1:LEAF clear ok, 2:GET fails -> rollback 3:LEAF_EN_CLEAR fails -> leaf_masked = false!
    r_rb.fail_after_write = Some(2);
    assert_eq!(
        st.bh_unmask_rearm_step(&mut r_rb, 0, 1, false, 2_000, 0x10),
        BhOutcome::FallbackToPoll {
            reason: StormReason::WriteFailed,
            start_poll: true,
            leaf_masked: false,
        }
    );
    assert!(st.leaf_mask_unconfirmed());
    assert_eq!(st.storm.last_reason, StormReason::WriteFailed as u8);
}

#[test]
fn same_registration_rearm_after_quiesce_requires_bh_drain_reconciliation() {
    let lb = LeafBit::of(216).unwrap();
    let mut st = FaultIrqState::EMPTY;
    assert!(st.prepare(lb, 0, IRQ_MODE_MSI));
    assert_eq!(st.unmask_hw_step(&mut TraceRegs::new(0)), ArmResult::Armed);

    // Top-half fires and sets bh_masked = true, queuing the IRQ thread just before quiesce.
    let mut r_top = TraceRegs::new(lb.mask());
    assert_eq!(st.top_half_step(&mut r_top), TopAction::WakeThread);
    assert!(st.bh_masked);
    // While still armed (even with bh_masked == true), unmask_hw_step must report AlreadyArmed
    // and finish_quiesce_drain must reject mutating state.
    assert_eq!(
        st.unmask_hw_step(&mut TraceRegs::new(0)),
        ArmResult::AlreadyArmed
    );
    assert!(!st.finish_quiesce_drain(5));
    assert!(st.bh_masked);

    // Quiesce fails device readback -> finish_quiesce_drain still rejects until confirmed.
    assert!(!st.mask_hw_step(&mut TraceRegs::new(u32::MAX), true));
    assert!(!st.finish_quiesce_drain(5));
    assert!(st.bh_masked);

    // Quiesce confirms device masking, and adapter clears armed before IRQ thread enters so the
    // UVM BH callback is skipped (leaving bh_masked == true after synchronize_irq).
    assert!(st.mask_hw_step(&mut TraceRegs::new(0), true));
    assert!(!st.handling());
    assert!(st.leaf_quiesced());
    assert!(st.bh_masked);

    // Attempting same-registration rearm without reconciling bh_masked must refuse (Inactive, 0 writes)
    // rather than skipping LEAF_EN_SET + GET and stranding fault delivery.
    let mut r_rearm_fail = TraceRegs::new(0);
    assert_eq!(st.unmask_hw_step(&mut r_rearm_fail), ArmResult::Inactive);
    assert!(!st.handling());
    assert!(r_rearm_fail.ops.is_empty());

    // After adapter confirms IRQ thread drain, finish_quiesce_drain clears bh_masked and updates
    // initial_get so same-registration rearm writes LEAF_EN_SET + updated GET + TOP_EN_SET.
    assert!(st.finish_quiesce_drain(5));
    assert!(!st.bh_masked);
    assert_eq!(st.initial_get, 5);
    let mut r_rearm_ok = TraceRegs::new(0);
    assert_eq!(st.unmask_hw_step(&mut r_rearm_ok), ArmResult::Armed);
    assert!(st.handling());
    assert!(r_rearm_ok
        .ops
        .iter()
        .any(|op| matches!(op, RegOp::Write(off, _) if *off == lb.leaf_en_set_reg())));
    assert!(r_rearm_ok
        .ops
        .iter()
        .any(|op| matches!(op, RegOp::Write(VF_FAULT_BUFFER_GET, val) if *val == 5)));
    assert!(r_rearm_ok
        .ops
        .iter()
        .any(|op| matches!(op, RegOp::Write(VF_CPU_INTR_TOP_EN_SET, _))));

    // Completed-BH case: top-half + BH run cleanly (advancing GET to 12 and clearing bh_masked = false),
    // then quiesce runs. Even with bh_masked == false, same-registration rearm MUST still refuse until
    // finish_quiesce_drain supplies the fresh GET pointer (12), preventing stale GET = 5 rollback.
    let mut r_top2 = TraceRegs::new(lb.mask());
    assert_eq!(st.top_half_step(&mut r_top2), TopAction::WakeThread);
    assert_eq!(
        st.bh_unmask_rearm_step(
            &mut TraceRegs::new(0),
            st.irq_flush_gen,
            7,
            false,
            1_000,
            12
        ),
        BhOutcome::Rearmed
    );
    assert!(!st.bh_masked);
    assert!(st.mask_hw_step(&mut TraceRegs::new(0), true));
    let mut r_stale_rearm = TraceRegs::new(0);
    assert_eq!(st.unmask_hw_step(&mut r_stale_rearm), ArmResult::Inactive);
    assert!(r_stale_rearm.ops.is_empty());
    assert!(st.finish_quiesce_drain(12));
    let mut r_fresh_rearm = TraceRegs::new(0);
    assert_eq!(st.unmask_hw_step(&mut r_fresh_rearm), ArmResult::Armed);
    assert!(r_fresh_rearm
        .ops
        .iter()
        .any(|op| matches!(op, RegOp::Write(VF_FAULT_BUFFER_GET, val) if *val == 12)));
}

#[test]
fn prepare_rejects_unchecked_or_mismatched_leaf_bit() {
    let bad_leaves = [
        LeafBit {
            vector: 216,
            leaf: 6,
            bit: 32, // out-of-range bit -> mask() == 0
        },
        LeafBit {
            vector: 216,
            leaf: 8, // out-of-range leaf >= CPU_INTR_LEAVES
            bit: 24,
        },
        LeafBit {
            vector: 216,
            leaf: 5, // disagrees with vector / 32 == 6
            bit: 24,
        },
        LeafBit {
            vector: 0xFFFF_FFFF, // NV_INTR_VECTOR_INVALID
            leaf: 0,
            bit: 0,
        },
    ];
    for bad in bad_leaves {
        let mut st = FaultIrqState::EMPTY;
        assert!(!st.prepare(bad, 0, IRQ_MODE_MSI));
        assert_eq!(st.mode(), IrqMode::PollOnly);
        assert!(!st.leaf_valid());
        assert!(st.leaf_quiesced());
    }
}
