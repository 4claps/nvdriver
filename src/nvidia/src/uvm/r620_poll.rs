//! When the R620 replayable fault poller runs its next pass (`nv_rs_uvm_r620_fault_work`, kernel-open/nvidia/uvm_node.c),
//! and the per-registration counts of its sleeps, as pure code.
//!
//! Stock has no poller: the replayable-fault interrupt's top half schedules the bottom half within microseconds while
//! faults are pending (`schedule_replayable_faults_handler`, kernel-open/nvidia-uvm/uvm_gpu_isr.c:86-120, 620.73.04),
//! and the bottom half's unlock re-enables the interrupt and re-arms it so that GET != PUT is never lost
//! (`uvm_parent_gpu_replayable_faults_isr_unlock`, uvm_gpu_isr.c:750-815; the pending check is
//! `uvm_parent_gpu_replayable_faults_pending`, uvm_gpu_replayable_faults.c:312-334). This driver owns no interrupt for
//! the buffer yet (managed plan U11; interrupt delivery is plan stage S7), so a delayed work polls it. Requeued after one
//! jiffy whenever a pass fetched nothing, it slept about 2 ms (HZ=1000) between the passes of a sequential first-touch
//! fault front, while the GPU waited for its faults (hardware run 057: 97% of `managed_gpu_touch`).
//!
//! Deviation from stock, bounded and documented here: [`next_poll`] approximates the interrupt's latency with an
//! adaptive interval. After a pass that fetched entries the poller runs again at once (as before); after an empty pass
//! within [`ACTIVE_WINDOW_NS`] of the last pass that fetched any, it sleeps [`SHORT_POLL_US`] (a `usleep_range` in the
//! work item, the service mutex dropped) and runs again; after the window it falls back to the one-jiffy delay, so an
//! idle registration costs what it did. [`PollStats`] additionally ends a run of short re-polls after
//! [`MAX_SHORT_STREAK`] of them even if the clock says the window is still open, so a short sleep can never repeat
//! without bound.
#![forbid(unsafe_code)]

/// How long after the last pass that fetched entries an empty pass is followed by a short re-poll instead of a jiffy
/// sleep: about two jiffies at HZ=1000, the gap the jiffy delay left between two passes of a fault front.
pub const ACTIVE_WINDOW_NS: u64 = 2_000_000;
/// The short re-poll's sleep in microseconds (the work item sleeps `usleep_range(SHORT_POLL_US, SHORT_POLL_US +
/// SHORT_POLL_SLACK_US)`).
pub const SHORT_POLL_US: u32 = 20;
/// The slack the work item gives `usleep_range` above [`SHORT_POLL_US`] (the sleep stays within 10-30 us).
pub const SHORT_POLL_SLACK_US: u32 = 10;
/// The most consecutive short re-polls before a jiffy sleep, whatever the clock says: [`ACTIVE_WINDOW_NS`] /
/// [`SHORT_POLL_US`] is 100, plus room for passes shorter than their sleep's slack.
pub const MAX_SHORT_STREAK: u32 = 128;

// The bounds of the deviation, checked at build time: the short sleep within 10-30 us, and the streak long enough to
// cover the window at that sleep.
const _: () = assert!(SHORT_POLL_US >= 10 && SHORT_POLL_US + SHORT_POLL_SLACK_US <= 30);
const _: () = assert!(MAX_SHORT_STREAK as u64 * SHORT_POLL_US as u64 * 1000 >= ACTIVE_WINDOW_NS);

/// The flag of a short re-poll in [`NextPoll::encode`]; its low bits are the sleep in microseconds. uvm_node.c's
/// `NV_RS_R620_POLL_SHORT` has the same value.
pub const POLL_SHORT_FLAG: u32 = 1 << 31;

/// When the poller runs its next pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NextPoll {
    /// At once: the pass fetched entries (requeued with no delay).
    Now,
    /// After a sleep of this many microseconds in the work item, with the service mutex dropped.
    Short(u32),
    /// After one jiffy (the delayed work's timer).
    Jiffy,
}

impl NextPoll {
    /// The value `nv_rs_uvm_r620_fault_service` answers the work item: 0 a jiffy, 1 at once, [`POLL_SHORT_FLAG`] |
    /// microseconds a short re-poll. 0 and 1 are the answers of the poller before the short re-poll (idle, fetched).
    pub const fn encode(self) -> u32 {
        match self {
            Self::Jiffy => 0,
            Self::Now => 1,
            Self::Short(us) => POLL_SHORT_FLAG | (us & !POLL_SHORT_FLAG),
        }
    }

    /// The inverse of [`encode`](Self::encode) (`Short(0)` decodes as such; the work item then does not sleep).
    pub const fn decode(v: u32) -> Self {
        if v & POLL_SHORT_FLAG != 0 {
            Self::Short(v & !POLL_SHORT_FLAG)
        } else if v == 0 {
            Self::Jiffy
        } else {
            Self::Now
        }
    }
}

/// The interval after a pass that ended at `now_ns`: at once when it `fetched` entries; else a short re-poll when the
/// last pass that fetched any ended at `last_active_ns` less than [`ACTIVE_WINDOW_NS`] ago (a clock that went back
/// counts as no time passed); else one jiffy.
pub const fn next_poll(last_active_ns: Option<u64>, now_ns: u64, fetched: bool) -> NextPoll {
    if fetched {
        return NextPoll::Now;
    }
    match last_active_ns {
        Some(t) if now_ns.saturating_sub(t) < ACTIVE_WINDOW_NS => NextPoll::Short(SHORT_POLL_US),
        _ => NextPoll::Jiffy,
    }
}

/// The poller's interval state and counts for the life of one registration (reset when the buffer is registered,
/// reported once when it is unregistered; never capped, unlike the per-event notes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PollStats {
    /// When the last pass that fetched entries ended.
    pub last_active_ns: Option<u64>,
    /// When the previous pass ended, if it chose a sleep (a short re-poll or a jiffy), and which (true: a short one).
    pub slept_from: Option<(u64, bool)>,
    /// Consecutive short re-polls so far.
    pub short_streak: u32,
    /// Passes that fetched nothing (each is followed by a short re-poll or a jiffy sleep).
    pub empty_passes: u64,
    /// Short re-polls chosen.
    pub short_polls: u64,
    /// Jiffy sleeps chosen.
    pub jiffy_sleeps: u64,
    /// Passes that fetched entries right after a short re-poll, and right after a jiffy sleep.
    pub found_after_short: u64,
    pub found_after_jiffy: u64,
    /// The longest time from the end of the pass that chose a sleep (either kind) to the start of the pass that then
    /// fetched entries (an upper bound of how long those entries waited for the poller), and the total of those times
    /// after short re-polls only (divided by `found_after_short`: the mean latency the short re-poll gives).
    pub max_wait_ns: u64,
    pub short_wait_ns: u64,
}

impl PollStats {
    pub const EMPTY: Self = Self {
        last_active_ns: None,
        slept_from: None,
        short_streak: 0,
        empty_passes: 0,
        short_polls: 0,
        jiffy_sleeps: 0,
        found_after_short: 0,
        found_after_jiffy: 0,
        max_wait_ns: 0,
        short_wait_ns: 0,
    };

    /// One pass that ran from `start_ns` to `end_ns` and `fetched` entries (or not): counted, and the next interval
    /// chosen ([`next_poll`], ended after [`MAX_SHORT_STREAK`] short re-polls in a row).
    pub fn after_pass(&mut self, start_ns: u64, end_ns: u64, fetched: bool) -> NextPoll {
        if fetched {
            if let Some((slept_at, short)) = self.slept_from {
                let wait = start_ns.saturating_sub(slept_at);
                if short {
                    self.found_after_short = self.found_after_short.saturating_add(1);
                    self.short_wait_ns = self.short_wait_ns.saturating_add(wait);
                } else {
                    self.found_after_jiffy = self.found_after_jiffy.saturating_add(1);
                }
                if wait > self.max_wait_ns {
                    self.max_wait_ns = wait;
                }
            }
            self.last_active_ns = Some(end_ns);
        } else {
            self.empty_passes = self.empty_passes.saturating_add(1);
        }
        let mut next = next_poll(self.last_active_ns, end_ns, fetched);
        if matches!(next, NextPoll::Short(_)) && self.short_streak >= MAX_SHORT_STREAK {
            next = NextPoll::Jiffy;
        }
        match next {
            NextPoll::Now => {
                self.short_streak = 0;
                self.slept_from = None;
            }
            NextPoll::Short(_) => {
                self.short_streak += 1;
                self.short_polls = self.short_polls.saturating_add(1);
                self.slept_from = Some((end_ns, true));
            }
            NextPoll::Jiffy => {
                self.short_streak = 0;
                self.jiffy_sleeps = self.jiffy_sleeps.saturating_add(1);
                self.slept_from = Some((end_ns, false));
            }
        }
        next
    }

    /// The four values of the registration's summary note: empty passes; short re-polls | jiffy sleeps << 32; passes
    /// that fetched entries after a short re-poll | after a jiffy sleep << 32; the longest of those waits in us | the
    /// total of the waits after short re-polls in us << 32. Every 32-bit field saturates at `u32::MAX`.
    pub fn summary(&self) -> [u64; 4] {
        [
            self.empty_passes,
            sat32(self.short_polls) | sat32(self.jiffy_sleeps) << 32,
            sat32(self.found_after_short) | sat32(self.found_after_jiffy) << 32,
            sat32(self.max_wait_ns / 1000) | sat32(self.short_wait_ns / 1000) << 32,
        ]
    }
}

const fn sat32(v: u64) -> u64 {
    if v > u32::MAX as u64 {
        u32::MAX as u64
    } else {
        v
    }
}
