//! The stock `NVRM: Xid` kernel log line for the Xids GSP-RM raises.
//!
//! 580.178.04 CPU-RM prints no Xid of its own for a channel error GSP-RM recovers `[A]` (open-gpu-kernel-modules
//! 580.178.04, `kernel_gsp.c` / `kernel_rc.c` / `os_init.c`):
//! - GSP-RM formats the message and sends it as `EVENT_OS_ERROR_LOG` ([`OsErrorLog`]). `_kgspRpcOsErrorLog` looks
//!   up the channel (`runlistId`, `chid`) and passes the text to `nvErrorLog2_va` -> `krcReportXid_IMPL`, which
//!   prints `NVRM: Xid (PCI:%04x:%02x:%02x): %d, pid=%s, name=%s, %s%s` with the channel's `ProcessID` and its RM
//!   client's process name as stored when the client was made ([`ChannelProcess`]), or
//!   `NVRM: Xid (PCI:%04x:%02x:%02x): %d, %s%s` without a channel. The last `%s` is ` caused by previous Xid %d` for
//!   a preemptive removal (Xid 45) with a root cause, else empty.
//! - GSP-RM's firmware reads `RmLogonRC`, which stock CPU-RM sends with the rest of its `nv-reg.h` defaults in
//!   `SET_REGISTRY` (`RmPackageRegistry`).
//! - `EVENT_RC_TRIGGERED` ([`RcTriggered`], `_kgspRpcRCTriggered`) carries the Xid number (`exceptType`), the ChID
//!   and the MMU fault address of every RC. When no error-log text came for that (Xid, ChID), the line is built from
//!   it with the part of the stock text nvdriver knows: `channel 0x%08x, engine 0x%08x`, plus
//!   `, fault @ 0x%x_%08x` for an MMU fault (Xid 31).
//!
//! Observed stock line on TU117 `[O]`: `NVRM: Xid (PCI:0000:01:00): 31, pid=3730, name=cuda-soak-fault, channel
//! 0x0000000a, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC1 GPCCLIENT_T1_0 faulted @ 0xde_adbe0000. ...`

use crate::le::{get, idx};

/// `ROBUST_CHANNEL_FIFO_ERROR_MMU_ERR_FLT`.
pub const XID_MMU_FAULT: u32 = 31;
/// `ROBUST_CHANNEL_PREEMPTIVE_REMOVAL`: the only Xid printed with its root cause.
pub const XID_PREEMPTIVE_REMOVAL: u32 = 45;
/// `ROBUST_CHANNEL_FAST_PATH_ERROR`: GSP-RM asking for the notifier-write ack, not an error
/// (`_kgspRpcRCTriggered` returns before any channel lookup).
pub const XID_FAST_PATH: u32 = 141;
/// `rpc_os_error_log_v17_00.errString` (`char[0x100]`).
pub const TEXT_BYTES: usize = 0x100;
/// Reports queued until the next print pass: one [`RATELIMIT_BURST`], the most lines [`XidQueue::admit`] lets a pass
/// print, so a full ring drops only reports the per-GPU limit would suppress and every admitted Xid keeps its stock
/// line and its channel's owner.
pub const RING: usize = RATELIMIT_BURST as usize;
const _: () = assert!(RING >= RATELIMIT_BURST as usize && RING <= u8::MAX as usize);
/// The longest line: the prefix with a 10-digit Xid, `pid=` with 10 digits, a 15-byte name, the 255-byte text and the
/// root cause.
pub const LINE_BYTES: usize = 384;
/// `printk_ratelimit`'s defaults (`DEFAULT_RATELIMIT_INTERVAL` 5 s, `DEFAULT_RATELIMIT_BURST` 10), applied per GPU by
/// [`XidQueue::admit`] so one GPU's Xid burst does not hide another GPU's lines.
pub const RATELIMIT_INTERVAL_NS: u64 = 5_000_000_000;
pub const RATELIMIT_BURST: u32 = 10;
/// How long an empty error-log report of a channel waits at the front of the queue for its `EVENT_RC_TRIGGERED`
/// ([`XidQueue::hold_front`]), from the first print pass that found it: GSP-RM sends the RC right after the log, but
/// a print pass can run between them (the event drain stops after 64 messages, an RPC wait reads the log alone, and
/// the deferred retry runs two passes in a row). Several deferred event passes (`nv_rs_rmapi_engine_events_later`,
/// one jiffy apart) fit in it.
pub const EMPTY_LOG_HOLD_NS: u64 = 10_000_000;

/// `rpc_rc_triggered_v17_02`: `nv2080EngineType` +0x00, `chid` +0x04, `gfid` +0x08, `exceptLevel` +0x0c,
/// `exceptType` +0x10, `scope` +0x14, `partitionAttributionId` +0x18, `mmuFaultAddrLo` +0x1c, `mmuFaultAddrHi` +0x20.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RcTriggered {
    pub engine: u32,
    pub chid: u32,
    pub gfid: u32,
    pub xid: u32,
    pub fault_va: u64,
}

impl RcTriggered {
    /// `None` when the payload ends before `mmuFaultAddrHi`.
    pub fn parse(p: &[u8]) -> Option<Self> {
        Some(Self {
            engine: get::u32(p, 0x00)?,
            chid: get::u32(p, 0x04)?,
            gfid: get::u32(p, 0x08)?,
            xid: get::u32(p, 0x10)?,
            fault_va: u64::from(get::u32(p, 0x20)?) << 32 | u64::from(get::u32(p, 0x1c)?),
        })
    }
}

/// `rpc_os_error_log_v17_00`: `exceptType` +0x00, `preemptiveRemovalPreviousXid` +0x04, `runlistId` +0x08,
/// `chid` +0x0c, `errString[0x100]` +0x10 (NUL-terminated).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OsErrorLog<'a> {
    pub xid: u32,
    pub prev_xid: u32,
    pub runlist: u32,
    pub chid: u32,
    pub text: &'a [u8],
}

impl<'a> OsErrorLog<'a> {
    /// `None` when the payload ends before `errString`; the text stops at its NUL or after 0x100 bytes.
    pub fn parse(p: &'a [u8]) -> Option<Self> {
        let tail = p.get(0x10..)?;
        let tail = &tail[..tail.len().min(TEXT_BYTES)];
        let len = tail.iter().position(|&c| c == 0).unwrap_or(tail.len());
        Some(Self {
            xid: get::u32(p, 0x00)?,
            prev_xid: get::u32(p, 0x04)?,
            runlist: get::u32(p, 0x08)?,
            chid: get::u32(p, 0x0c)?,
            text: &tail[..len],
        })
    }
}

/// What [`XidQueue::push_os_error_log`] did with an error log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogPush {
    /// Queued for its line, or taken by the queued RC report of its error.
    Queued,
    /// The RC report of its error already printed the error's line: the log adds no `NVRM: Xid` line.
    RcPrinted,
    /// The ring is full (counted in `dropped`).
    Full,
}

/// The process that allocated a channel (`KernelChannel::ProcessID`) and its name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Owner<'a> {
    pub pid: u32,
    pub name: &'a [u8],
}

/// `TASK_COMM_LEN`: a process name with its NUL.
pub const NAME_BYTES: usize = 16;

/// The process that allocated a channel, as it was when the channel was allocated: its `ProcessID` and its name.
/// Stock prints `pRmClient->name`, which `rmclientConstruct` stored from `osGetCurrentProcessName` (`client.c:118`,
/// `current->comm`, `os-interface.c:759`), not a name looked up by pid when the line is printed: a pid the kernel
/// gave to a new process since would name that process. Valid all-zero (no process).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelProcess {
    pub pid: u32,
    /// NUL-terminated unless all [`NAME_BYTES`] are used.
    pub name: [u8; NAME_BYTES],
}

impl ChannelProcess {
    pub const NONE: Self = Self {
        pid: 0,
        name: [0; NAME_BYTES],
    };

    /// The `pid=` and `name=` of the line; `None` (the no-owner form) without a pid or a name.
    pub fn owner(&self) -> Option<Owner<'_>> {
        let len = self.name.iter().position(|&c| c == 0).unwrap_or(NAME_BYTES);
        (self.pid != 0 && len != 0).then(|| Owner {
            pid: self.pid,
            name: &self.name[..len],
        })
    }
}

/// One Xid waiting for its line. Valid all-zero.
#[derive(Clone, Copy)]
pub struct XidReport {
    pub xid: u32,
    pub prev_xid: u32,
    pub chid: u32,
    /// `chid` names a channel of this function whose owner can be looked up (a PF `EVENT_RC_TRIGGERED`, or an error
    /// log with a ChID other than `INVALID_CHID`).
    pub has_channel: bool,
    /// Built from `EVENT_RC_TRIGGERED`: no GSP-RM text.
    from_rc: bool,
    /// The report's channel was freed before the report was printed: its owner is `process` (none known: no pid),
    /// not the channel that holds `chid` now ([`XidQueue::channel_freed`], [`XidQueue::channel_allocated`]).
    freed: bool,
    /// `chid` went to a new channel after this report's channel was freed: no later event of that ChID pairs with
    /// this report ([`XidQueue::channel_allocated`]).
    reused: bool,
    /// The error log of the report's error came too: an empty one an RC report kept, or the empty report an RC filled
    /// in. An RC report without it that prints leaves [`XidQueue::rc_printed`] behind for its log.
    logged: bool,
    /// The report's line was printed ([`XidQueue::format_front`]), not suppressed by the rate limit.
    printed: bool,
    /// A print pass found the report as an empty error log waiting for its RC, at `held_ns`
    /// ([`XidQueue::hold_front`]).
    held: bool,
    held_ns: u64,
    /// The process of the channel when it was freed, with the name captured at the channel's allocation: not an RM
    /// client handle a new client can be given, nor a pid looked up again. None while the channel still holds `chid`.
    process: ChannelProcess,
    engine: u32,
    fault_va: u64,
    text_len: u16,
    text: [u8; TEXT_BYTES],
}

impl XidReport {
    const EMPTY: Self = Self {
        xid: 0,
        prev_xid: 0,
        chid: 0,
        has_channel: false,
        from_rc: false,
        freed: false,
        reused: false,
        logged: false,
        printed: false,
        held: false,
        held_ns: 0,
        process: ChannelProcess::NONE,
        engine: 0,
        fault_va: 0,
        text_len: 0,
        text: [0; TEXT_BYTES],
    };

    /// The process of the report's channel: the one recorded when the channel was freed (`None` when none was), else
    /// `chid_process(chid)` for the channel that holds the ChID now. `None` without a channel.
    pub fn owner_process(
        &self,
        chid_process: impl FnOnce(u32) -> Option<ChannelProcess>,
    ) -> Option<ChannelProcess> {
        if !self.has_channel {
            None
        } else if self.freed {
            (self.process.pid != 0).then_some(self.process)
        } else {
            chid_process(self.chid)
        }
    }

    /// A new report in this slot: no channel lifetime, pairing or print of an earlier report carries over.
    fn new_lifetime(&mut self) {
        self.freed = false;
        self.reused = false;
        self.logged = false;
        self.printed = false;
        self.held = false;
        self.process = ChannelProcess::NONE;
    }
}

/// The (Xid, ChID) of a report that printed before the other event of its error came. Valid all-zero (none).
#[derive(Clone, Copy)]
struct Printed {
    xid: u32,
    chid: u32,
    live: bool,
}

impl Printed {
    const NONE: Self = Self {
        xid: 0,
        chid: 0,
        live: false,
    };
}

/// Printed reports waiting for the other event of their error, oldest overwritten first: a print pass can run between
/// the two events (the event drain stops after 64 messages and the pass follows it). One pass prints at most [`RING`]
/// lines. Valid all-zero.
struct PrintedRing {
    slots: [Printed; RING],
    next: u8,
}

impl PrintedRing {
    const NONE: Self = Self {
        slots: [Printed::NONE; RING],
        next: 0,
    };

    fn remember(&mut self, xid: u32, chid: u32) {
        let next = usize::from(self.next);
        self.slots[next] = Printed {
            xid,
            chid,
            live: true,
        };
        self.next = ((next + 1) % RING) as u8;
    }

    /// Takes the printed report of (`xid`, `chid`), so it holds back one event.
    fn take(&mut self, xid: u32, chid: u32) -> bool {
        let p = self
            .slots
            .iter_mut()
            .find(|p| p.live && p.xid == xid && p.chid == chid);
        match p {
            Some(p) => {
                p.live = false;
                true
            }
            None => false,
        }
    }

    /// A new channel holds `chid`: its events are not the printed reports'.
    fn channel_allocated(&mut self, chid: u32) {
        for p in self.slots.iter_mut() {
            if p.chid == chid {
                p.live = false;
            }
        }
    }
}

/// The Xids GSP-RM raised, from the event drain to the place that can name the channel's process. Valid all-zero, so
/// it embeds directly in a zero-initialized owner.
pub struct XidQueue {
    ring: [XidReport; RING],
    head: u8,
    count: u8,
    /// The (Xid, ChID) of the last error-log text: the `EVENT_RC_TRIGGERED` of the same channel error adds no line.
    texted: bool,
    texted_xid: u32,
    texted_chid: u32,
    /// RC reports that printed before their error log came: the log then adds no second line for the error
    /// ([`Self::push_os_error_log`]).
    rc_printed: PrintedRing,
    /// Empty error-log reports that printed before their RC came: the RC then adds no second line for the error
    /// ([`Self::push_rc_triggered`]).
    log_printed: PrintedRing,
    /// Reports lost to a full ring: more than one rate-limit burst waited for a print pass.
    pub dropped: u32,
    /// [`Self::admit`]'s window: its start, the lines it printed and the lines it suppressed.
    limit_begin_ns: u64,
    limit_printed: u32,
    limit_missed: u32,
    line: [u8; LINE_BYTES],
}

impl Default for XidQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl XidQueue {
    /// An empty queue: the all-zero value.
    pub const fn new() -> Self {
        Self {
            ring: [XidReport::EMPTY; RING],
            head: 0,
            count: 0,
            texted: false,
            texted_xid: 0,
            texted_chid: 0,
            rc_printed: PrintedRing::NONE,
            log_printed: PrintedRing::NONE,
            dropped: 0,
            limit_begin_ns: 0,
            limit_printed: 0,
            limit_missed: 0,
            line: [0; LINE_BYTES],
        }
    }

    /// Queues GSP-RM's own text. An `EVENT_RC_TRIGGERED` report of the same (Xid, ChID) still queued without its log
    /// is replaced by it. [`LogPush::Full`] (and counted in `dropped`) when the ring is full.
    ///
    /// An empty text (`errString` starting with its NUL) neither replaces that RC report, which takes only the log's
    /// previous Xid, nor holds back the RC still to come: the RC's channel, engine and fault address say more. Without an RC the empty report is still queued, as
    /// `krcReportXid_IMPL` prints the Xid with an empty `%s`, and an RC of its pair that follows fills it in
    /// ([`Self::push_rc_triggered`]), so either order gives one line. A print pass leaves the empty report queued for
    /// up to [`EMPTY_LOG_HOLD_NS`] so that RC can still fill it in ([`Self::hold_front`]). Once the empty report
    /// printed, that RC adds no line.
    ///
    /// A report whose ChID went to a new channel since is not replaced or filled in: the event is the new channel's.
    ///
    /// When the RC report of this (Xid, ChID) already printed its line, of the channel that holds or last held the
    /// ChID, the log is that error's and adds no line: either order of the two events gives one line, with a print
    /// pass between them too ([`LogPush::RcPrinted`]). The next RC still prints, as do logs once that RC report's log
    /// has come.
    ///
    /// A log goes with the oldest RC report of its (Xid, ChID) whose log has not come: a printed one is older than
    /// any still queued, so a second RC of the same (Xid, ChID) queued before the first one's log keeps its own line.
    pub fn push_os_error_log(&mut self, e: &OsErrorLog<'_>) -> LogPush {
        if self.rc_printed.take(e.xid, e.chid) {
            return LogPush::RcPrinted;
        }
        let queued = self.queued(e.xid, e.chid, |r| r.from_rc && !r.logged);
        if let Some(i) = queued.filter(|_| e.text.is_empty()) {
            // The RC report keeps its details and client; the log adds its `preemptiveRemovalPreviousXid`.
            self.ring[i].prev_xid = e.prev_xid;
            self.ring[i].logged = true;
            return LogPush::Queued;
        }
        let Some(i) = queued.or_else(|| self.alloc()) else {
            return LogPush::Full;
        };
        let has_channel = e.chid != u32::MAX;
        let r = &mut self.ring[i];
        r.xid = e.xid;
        r.prev_xid = e.prev_xid;
        r.chid = e.chid;
        r.has_channel = has_channel;
        r.from_rc = false;
        r.engine = 0;
        r.fault_va = 0;
        idx::copy(&mut r.text, e.text);
        r.text_len = e.text.len().min(TEXT_BYTES) as u16;
        if queued.is_none() {
            r.new_lifetime();
        }
        if queued.is_none() && !e.text.is_empty() {
            // A new report: its RC is still to come and adds no line. A replaced RC report already was that RC.
            self.texted = has_channel;
            self.texted_xid = e.xid;
            self.texted_chid = e.chid;
        }
        LogPush::Queued
    }

    /// Queues a report built from an RC, unless the error log already carried this (Xid, ChID) or the RC is the
    /// fast-path ack. A queued error log of the same (Xid, ChID) with empty text takes the RC's details instead (it
    /// keeps its `preemptiveRemovalPreviousXid`). `false` when nothing was queued.
    ///
    /// When an empty error log of this (Xid, ChID) already printed its line without an RC, of the channel that holds
    /// or last held the ChID, the RC is that error's and adds no line: the empty log's line is the one stock prints
    /// for the error. It holds back one RC; the next RC still prints.
    pub fn push_rc_triggered(&mut self, rc: &RcTriggered) -> bool {
        let texted = self.texted && self.texted_xid == rc.xid && self.texted_chid == rc.chid;
        self.texted = false;
        if texted || rc.xid == XID_FAST_PATH || self.log_printed.take(rc.xid, rc.chid) {
            return false;
        }
        let empty_log = self.queued(rc.xid, rc.chid, |r| !r.from_rc && r.text_len == 0);
        let Some(i) = empty_log.or_else(|| self.alloc()) else {
            return false;
        };
        let r = &mut self.ring[i];
        if empty_log.is_none() {
            r.prev_xid = 0;
            r.new_lifetime();
        } else {
            r.logged = true;
        }
        r.xid = rc.xid;
        r.chid = rc.chid;
        r.has_channel = rc.gfid == 0;
        r.from_rc = true;
        r.engine = rc.engine;
        r.fault_va = rc.fault_va;
        r.text_len = 0;
        true
    }

    /// Channel `chid` of `process` is freed: its queued reports keep that process, pid and name as captured at the
    /// channel's allocation, as their owner, so a channel that is given the same ChID before they are printed is not
    /// named in their lines, nor an RM client given the freed channel's client handle, nor a process given its pid. A
    /// late event of the freed channel still pairs with them until [`Self::channel_allocated`].
    pub fn channel_freed(&mut self, chid: u32, process: ChannelProcess) {
        for off in 0..usize::from(self.count) {
            let r = &mut self.ring[(usize::from(self.head) + off) % RING];
            if r.has_channel && r.chid == chid && !r.freed {
                r.freed = true;
                r.process = process;
            }
        }
    }

    /// A new channel holds `chid` (after the GSP-RM allocation returned): the reports of that ChID still queued are
    /// of earlier channels, so the new channel's events pair with none of them and none takes its owner. A report
    /// queued after its channel was freed, which [`Self::channel_freed`] never saw, keeps no owner.
    pub fn channel_allocated(&mut self, chid: u32) {
        for off in 0..usize::from(self.count) {
            let r = &mut self.ring[(usize::from(self.head) + off) % RING];
            if r.has_channel && r.chid == chid {
                if !r.freed {
                    r.freed = true;
                    r.process = ChannelProcess::NONE;
                }
                r.reused = true;
            }
        }
        if self.texted && self.texted_chid == chid {
            self.texted = false;
        }
        self.rc_printed.channel_allocated(chid);
        self.log_printed.channel_allocated(chid);
    }

    /// `___ratelimit` with the `printk` defaults, kept per GPU: whether a line at `now_ns` prints, and the number of
    /// lines the window that just closed suppressed (reported once, when the next window opens).
    pub fn admit(&mut self, now_ns: u64) -> (bool, u32) {
        let mut missed = 0;
        if self.limit_begin_ns == 0 {
            self.limit_begin_ns = now_ns;
        }
        if now_ns.saturating_sub(self.limit_begin_ns) > RATELIMIT_INTERVAL_NS {
            missed = self.limit_missed;
            self.limit_begin_ns = now_ns;
            self.limit_printed = 0;
            self.limit_missed = 0;
        }
        if self.limit_printed < RATELIMIT_BURST {
            self.limit_printed += 1;
            (true, missed)
        } else {
            self.limit_missed = self.limit_missed.saturating_add(1);
            (false, missed)
        }
    }

    /// Whether a print pass at `now_ns` leaves the oldest report queued, and the reports after it, for a later pass:
    /// an empty error-log report of a channel that no RC filled in yet waits [`EMPTY_LOG_HOLD_NS`] from the first
    /// pass that found it, so the RC of its error, which GSP-RM sends right after it, can still give the line its
    /// channel, engine and fault address ([`Self::push_rc_triggered`]). After that it prints as it is. A report
    /// without a channel, or whose ChID went to a new channel, has no RC to wait for. A held report neither counts
    /// against the rate limit nor prints; a teardown drain prints it without asking.
    pub fn hold_front(&mut self, now_ns: u64) -> bool {
        if self.count == 0 {
            return false;
        }
        let r = &mut self.ring[usize::from(self.head)];
        if r.from_rc || r.text_len != 0 || !r.has_channel || r.reused {
            return false;
        }
        if !r.held {
            r.held = true;
            r.held_ns = now_ns;
            return true;
        }
        now_ns.saturating_sub(r.held_ns) < EMPTY_LOG_HOLD_NS
    }

    /// The oldest queued report.
    pub fn front(&self) -> Option<&XidReport> {
        (self.count != 0).then(|| &self.ring[usize::from(self.head)])
    }

    /// Drops the oldest queued report. A printed RC report whose error log has not come is remembered for that log
    /// (see [`Self::push_os_error_log`]), and a printed empty error-log report no RC filled in for that RC (see
    /// [`Self::push_rc_triggered`]).
    pub fn pop(&mut self) {
        if self.count != 0 {
            let r = &self.ring[usize::from(self.head)];
            if r.printed && !r.reused {
                if r.from_rc && !r.logged {
                    self.rc_printed.remember(r.xid, r.chid);
                } else if !r.from_rc && r.text_len == 0 && r.has_channel {
                    self.log_printed.remember(r.xid, r.chid);
                }
            }
            self.head = ((usize::from(self.head) + 1) % RING) as u8;
            self.count -= 1;
        }
    }

    /// The stock line of the oldest queued report (see [`format_line`]), in the queue's own buffer, for printing: the
    /// report counts as printed.
    pub fn format_front(&mut self, gpu_id: u32, owner: Option<Owner<'_>>) -> Option<&[u8]> {
        if self.count == 0 {
            return None;
        }
        self.ring[usize::from(self.head)].printed = true;
        let n = format_line(
            &mut self.line,
            gpu_id,
            &self.ring[usize::from(self.head)],
            owner,
        );
        Some(&self.line[..n])
    }

    /// The queued report of (`xid`, `chid`) that `kind` accepts, of the channel that holds or last held `chid`.
    fn queued(&self, xid: u32, chid: u32, kind: impl Fn(&XidReport) -> bool) -> Option<usize> {
        (0..usize::from(self.count))
            .map(|off| (usize::from(self.head) + off) % RING)
            .find(|&i| {
                let r = &self.ring[i];
                r.xid == xid && r.chid == chid && !r.reused && kind(r)
            })
    }

    fn alloc(&mut self) -> Option<usize> {
        if usize::from(self.count) == RING {
            self.dropped = self.dropped.saturating_add(1);
            return None;
        }
        let i = (usize::from(self.head) + usize::from(self.count)) % RING;
        self.count += 1;
        Some(i)
    }
}

/// Writes `krcReportXid_IMPL`'s line for `r` (no trailing newline) into `out`, truncated to its length, and returns
/// the length. `gpu_id` is nvdriver's `domain << 16 | bus << 8 | device`.
pub fn format_line(out: &mut [u8], gpu_id: u32, r: &XidReport, owner: Option<Owner<'_>>) -> usize {
    let mut w = Line { out, len: 0 };
    w.put(b"NVRM: Xid (PCI:");
    w.hex(u64::from(gpu_id >> 16), 4);
    w.put(b":");
    w.hex(u64::from(gpu_id >> 8 & 0xff), 2);
    w.put(b":");
    w.hex(u64::from(gpu_id & 0xff), 2);
    w.put(b"): ");
    w.dec(r.xid);
    w.put(b", ");
    if let Some(o) = owner {
        w.put(b"pid=");
        w.dec(o.pid);
        w.put(b", name=");
        w.put(o.name);
        w.put(b", ");
    }
    if r.from_rc {
        w.put(b"channel 0x");
        w.hex(u64::from(r.chid), 8);
        w.put(b", engine 0x");
        w.hex(u64::from(r.engine), 8);
        if r.xid == XID_MMU_FAULT && r.fault_va != 0 {
            w.put(b", fault @ 0x");
            w.hex(r.fault_va >> 32, 1);
            w.put(b"_");
            w.hex(r.fault_va & 0xffff_ffff, 8);
        }
    } else {
        w.put(&r.text[..usize::from(r.text_len).min(TEXT_BYTES)]);
    }
    if r.xid == XID_PREEMPTIVE_REMOVAL && r.prev_xid != 0 {
        w.put(b" caused by previous Xid ");
        w.dec(r.prev_xid);
    }
    w.len
}

/// A byte line that stops at the end of its buffer.
struct Line<'a> {
    out: &'a mut [u8],
    len: usize,
}

impl Line<'_> {
    fn byte(&mut self, c: u8) {
        if let Some(slot) = self.out.get_mut(self.len) {
            *slot = c;
            self.len += 1;
        }
    }

    fn put(&mut self, s: &[u8]) {
        for &c in s {
            self.byte(c);
        }
    }

    /// `%u`.
    fn dec(&mut self, v: u32) {
        let mut div = 1_000_000_000u32;
        while div > 1 && v / div == 0 {
            div /= 10;
        }
        while div != 0 {
            self.byte(b'0' + (v / div % 10) as u8);
            div /= 10;
        }
    }

    /// `%0{width}x`.
    fn hex(&mut self, v: u64, width: u32) {
        let mut digits = 1u32;
        while digits < 16 && v >> (4 * digits) != 0 {
            digits += 1;
        }
        let mut i = digits.max(width.min(16));
        while i != 0 {
            i -= 1;
            self.byte(b"0123456789abcdef"[(v >> (4 * i) & 0xf) as usize]);
        }
    }
}

#[cfg(test)]
#[path = "gsp_xid_tests.rs"]
mod tests;
