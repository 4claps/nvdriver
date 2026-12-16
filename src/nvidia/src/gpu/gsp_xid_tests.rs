extern crate std;
use super::*;
use crate::le::set;
use std::vec::Vec;

/// TU117 (`0000:01:00.0`) as nvdriver's `nv_rs_pci_gpu_id` gives it.
const GPU: u32 = 0x0000_0100;

/// The MMU fault text stock 580.178.04 logged for the soak test's injected fault on TU117 `[O]`
/// (runs/20261213-2033-stock-580.178.04-baseline).
const STOCK_MMU_TEXT: &[u8] =
    b"channel 0x0000000a, intr 00000000. MMU Fault: ENGINE GRAPHICS GPC1 GPCCLIENT_T1_0 \
faulted @ 0xde_adbe0000. Fault is of type FAULT_PDE ACCESS_TYPE_VIRT_READ";

const SOAK: Owner<'static> = Owner {
    pid: 3730,
    name: b"cuda-soak-fault",
};

/// A channel's process as its allocation captured it.
const fn process(pid: u32, name: &[u8]) -> ChannelProcess {
    let mut p = ChannelProcess::NONE;
    p.pid = pid;
    let mut i = 0;
    while i < name.len() {
        p.name[i] = name[i];
        i += 1;
    }
    p
}

/// The soak test's process and the process that holds its ChID, its pid or its client handle later.
const A: ChannelProcess = process(3730, b"cuda-soak-fault");
const B: ChannelProcess = process(4242, b"proc-b");

/// `rpc_rc_triggered_v17_02` as nvdriver logged it for the same fault: engine 1 (GR0), ChID 8, Xid 0x1f, VA
/// 0xde_adbe0000 (runs/20261213-1956-c27a1d48-stress-rust).
fn rc_payload(xid: u32, chid: u32, gfid: u32) -> Vec<u8> {
    let mut p = std::vec![0u8; 0x30];
    set::u32(&mut p, 0x00, 1);
    set::u32(&mut p, 0x04, chid);
    set::u32(&mut p, 0x08, gfid);
    set::u32(&mut p, 0x0c, 2);
    set::u32(&mut p, 0x10, xid);
    set::u32(&mut p, 0x1c, 0xadbe_0000);
    set::u32(&mut p, 0x20, 0xde);
    p
}

fn log_payload(xid: u32, prev: u32, chid: u32, text: &[u8]) -> Vec<u8> {
    let mut p = std::vec![0u8; 0x10 + TEXT_BYTES];
    set::u32(&mut p, 0x00, xid);
    set::u32(&mut p, 0x04, prev);
    set::u32(&mut p, 0x08, 1);
    set::u32(&mut p, 0x0c, chid);
    p[0x10..0x10 + text.len()].copy_from_slice(text);
    p
}

fn lines(q: &mut XidQueue, owner: Option<Owner<'_>>) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    while q.front().is_some() {
        out.push(q.format_front(GPU, owner).unwrap().to_vec());
        q.pop();
    }
    out
}

#[test]
fn rc_triggered_decodes_the_observed_tu117_mmu_fault() {
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    assert_eq!(
        rc,
        RcTriggered {
            engine: 1,
            chid: 8,
            gfid: 0,
            xid: 31,
            fault_va: 0xde_adbe_0000,
        }
    );
    // ends before mmuFaultAddrHi
    assert_eq!(RcTriggered::parse(&rc_payload(31, 8, 0)[..0x23]), None);
}

#[test]
fn os_error_log_text_stops_at_nul_and_errstring() {
    let p = log_payload(31, 0, 0xa, STOCK_MMU_TEXT);
    let e = OsErrorLog::parse(&p).unwrap();
    assert_eq!((e.xid, e.prev_xid, e.runlist, e.chid), (31, 0, 1, 0xa));
    assert_eq!(e.text, STOCK_MMU_TEXT);
    // no NUL inside errString: the text is cut at 0x100 bytes, not read into what follows
    let mut long = std::vec![b'x'; 0x10 + TEXT_BYTES + 8];
    long[..0x10].fill(0);
    assert_eq!(OsErrorLog::parse(&long).unwrap().text.len(), TEXT_BYTES);
    assert_eq!(OsErrorLog::parse(&p[..0x0f]), None);
    assert_eq!(OsErrorLog::parse(&p[..0x10]).unwrap().text, b"");
}

#[test]
fn error_log_text_gives_the_stock_line() {
    let mut q = XidQueue::new();
    let p = log_payload(31, 0, 0xa, STOCK_MMU_TEXT);
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
        LogPush::Full
    );
    let mut want = b"NVRM: Xid (PCI:0000:01:00): 31, pid=3730, name=cuda-soak-fault, ".to_vec();
    want.extend_from_slice(STOCK_MMU_TEXT);
    assert_eq!(lines(&mut q, Some(SOAK)), [want]);

    // no owner: `NVRM: Xid (PCI:%04x:%02x:%02x): %d, %s%s`
    assert_ne!(
        q.push_os_error_log(
            &OsErrorLog::parse(&log_payload(
                79,
                0,
                u32::MAX,
                b"GPU has fallen off the bus."
            ))
            .unwrap()
        ),
        LogPush::Full
    );
    assert!(!q.front().unwrap().has_channel);
    assert_eq!(
        lines(&mut q, None),
        [b"NVRM: Xid (PCI:0000:01:00): 79, GPU has fallen off the bus.".to_vec()]
    );
}

#[test]
fn rc_triggered_alone_gives_the_honest_subset() {
    let mut q = XidQueue::new();
    assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap()));
    assert!(q.front().unwrap().has_channel);
    assert_eq!(
        lines(&mut q, Some(SOAK)),
        [b"NVRM: Xid (PCI:0000:01:00): 31, pid=3730, name=cuda-soak-fault, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000".to_vec()]
    );
    // other Xids carry no fault address; a VF's ChID is not ours to look up
    assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(43, 0x1ff, 3)).unwrap()));
    assert!(!q.front().unwrap().has_channel);
    assert_eq!(
        lines(&mut q, None),
        [b"NVRM: Xid (PCI:0000:01:00): 43, channel 0x000001ff, engine 0x00000001".to_vec()]
    );
    // the fast-path ack is no Xid
    assert!(!q.push_rc_triggered(&RcTriggered::parse(&rc_payload(XID_FAST_PATH, 8, 0)).unwrap()));
    assert!(q.front().is_none());
}

#[test]
fn one_line_per_channel_error_in_either_event_order() {
    let log = log_payload(31, 0, 8, STOCK_MMU_TEXT);
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    let mut want = b"NVRM: Xid (PCI:0000:01:00): 31, ".to_vec();
    want.extend_from_slice(STOCK_MMU_TEXT);

    // error log first (GSP-RM logs before it notifies): the RC adds nothing
    let mut q = XidQueue::new();
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&log).unwrap()),
        LogPush::Full
    );
    assert!(!q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [want.clone()]);
    // the latch is spent: the next RC of that channel is a new error
    assert!(q.push_rc_triggered(&rc));
    q.pop();

    // RC first, both in one drain: the text replaces the queued RC report
    let mut q = XidQueue::new();
    assert!(q.push_rc_triggered(&rc));
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&log).unwrap()),
        LogPush::Full
    );
    assert_eq!(lines(&mut q, None), [want]);

    // a different channel's RC still gets its line
    let mut q = XidQueue::new();
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&log).unwrap()),
        LogPush::Full
    );
    assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, 9, 0)).unwrap()));
    assert_eq!(lines(&mut q, None).len(), 2);
}

#[test]
fn empty_error_log_keeps_the_rc_fallback_in_either_event_order() {
    let empty = log_payload(31, 0, 8, b"");
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    let fallback = b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000";
    assert_eq!(OsErrorLog::parse(&empty).unwrap().text, b"");

    // error log first: the RC is not held back, it fills in the empty report
    let mut q = XidQueue::new();
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&empty).unwrap()),
        LogPush::Full
    );
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [fallback.to_vec()]);

    // RC first: the empty text does not replace the RC report
    let mut q = XidQueue::new();
    assert!(q.push_rc_triggered(&rc));
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&empty).unwrap()),
        LogPush::Full
    );
    assert_eq!(lines(&mut q, None), [fallback.to_vec()]);
}

#[test]
fn empty_error_log_without_rc_still_names_the_xid() {
    let mut q = XidQueue::new();
    let text = log_payload(31, 0, 8, STOCK_MMU_TEXT);
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&text).unwrap()),
        LogPush::Full
    );
    let empty = log_payload(45, 31, 9, b"");
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&empty).unwrap()),
        LogPush::Full
    );
    // the empty log left the text's latch armed: its RC adds no line
    assert!(!q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap()));
    let mut want = b"NVRM: Xid (PCI:0000:01:00): 31, ".to_vec();
    want.extend_from_slice(STOCK_MMU_TEXT);
    assert_eq!(
        lines(&mut q, None),
        [
            want,
            b"NVRM: Xid (PCI:0000:01:00): 45,  caused by previous Xid 31".to_vec(),
        ]
    );
    // the RC of the empty log, after its line printed, adds none
    assert!(!q.push_rc_triggered(&RcTriggered::parse(&rc_payload(45, 9, 0)).unwrap()));
    assert!(q.front().is_none());
    // the RC that fills in an empty report keeps its root cause
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&empty).unwrap()),
        LogPush::Full
    );
    assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(45, 9, 0)).unwrap()));
    assert_eq!(
        lines(&mut q, None),
        [b"NVRM: Xid (PCI:0000:01:00): 45, channel 0x00000009, engine 0x00000001 caused by previous Xid 31".to_vec()]
    );
    // RC first: the empty log that follows adds its root cause to the RC report
    assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(45, 9, 0)).unwrap()));
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&empty).unwrap()),
        LogPush::Full
    );
    assert_eq!(
        lines(&mut q, None),
        [b"NVRM: Xid (PCI:0000:01:00): 45, channel 0x00000009, engine 0x00000001 caused by previous Xid 31".to_vec()]
    );
}

#[test]
fn preemptive_removal_names_its_root_cause() {
    let mut q = XidQueue::new();
    let p = log_payload(45, 31, 9, b"Ch 00000009, engmask 00000101");
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
        LogPush::Full
    );
    let p = log_payload(45, 0, 9, b"Ch 00000009");
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
        LogPush::Full
    );
    assert_eq!(
        lines(&mut q, None),
        [
            b"NVRM: Xid (PCI:0000:01:00): 45, Ch 00000009, engmask 00000101 caused by previous Xid 31".to_vec(),
            b"NVRM: Xid (PCI:0000:01:00): 45, Ch 00000009".to_vec(),
        ]
    );
}

#[test]
fn full_ring_drops_and_counts() {
    let mut q = XidQueue::new();
    for chid in 0..RING as u32 {
        assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, chid, 0)).unwrap()));
    }
    assert!(!q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, 99, 0)).unwrap()));
    let p = log_payload(13, 0, 99, b"Graphics Exception");
    assert_eq!(
        q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
        LogPush::Full
    );
    assert_eq!(q.dropped, 2);
    // the queued RC of the same (Xid, ChID) is still replaced in a full ring
    let p = log_payload(31, 0, 2, STOCK_MMU_TEXT);
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
        LogPush::Full
    );
    assert_eq!(lines(&mut q, None).len(), RING);
    q.pop();
    assert!(q.format_front(GPU, None).is_none());
}

#[test]
fn line_formatting_bounds() {
    let mut r = XidReport::EMPTY;
    r.xid = u32::MAX;
    r.text_len = TEXT_BYTES as u16;
    r.text = [b'y'; TEXT_BYTES];
    let owner = Owner {
        pid: u32::MAX,
        name: b"123456789012345",
    };
    let mut out = [0u8; LINE_BYTES];
    let n = format_line(&mut out, 0xffff_ffff, &r, Some(owner));
    assert!(out[..n].starts_with(
        b"NVRM: Xid (PCI:ffff:ff:ff): 4294967295, pid=4294967295, name=123456789012345, yyy"
    ));
    assert_eq!(n, 78 + TEXT_BYTES);
    // a short buffer truncates instead of panicking
    let mut small = [0u8; 20];
    assert_eq!(format_line(&mut small, GPU, &r, Some(owner)), 20);
    assert_eq!(&small, b"NVRM: Xid (PCI:0000:");
    // domain and bus are zero-padded, `%u` of 0 is one digit
    r.xid = 0;
    r.text_len = 0;
    let n = format_line(&mut out, 0x0001_0a03, &r, None);
    assert_eq!(&out[..n], b"NVRM: Xid (PCI:0001:0a:03): 0, ");
}

#[test]
fn rc_first_pair_leaves_no_latch_for_the_next_rc() {
    let log = log_payload(31, 0, 8, STOCK_MMU_TEXT);
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    let mut q = XidQueue::new();
    assert!(q.push_rc_triggered(&rc));
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&log).unwrap()),
        LogPush::Full
    );
    assert_eq!(lines(&mut q, None).len(), 1);
    // the error log replaced the RC report of its pair: a later RC of that channel is a new error with its own line
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(
        lines(&mut q, None),
        [b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000".to_vec()]
    );
}

#[test]
fn freed_channel_keeps_its_owner_when_the_chid_is_reused() {
    const OLD: ChannelProcess = A;
    const NEW: ChannelProcess = B;
    let now_owns = |_| Some(NEW);
    let mut q = XidQueue::new();
    assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap()));
    let p = log_payload(13, 0, 9, b"Graphics Exception");
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
        LogPush::Full
    );
    // while the channel lives, its owner is looked up by ChID
    assert_eq!(q.front().unwrap().owner_process(now_owns), Some(NEW));
    // ChID 8 is freed (and could go to another client) before the drain: the report keeps the old owner
    q.channel_freed(8, OLD);
    assert_eq!(q.front().unwrap().owner_process(now_owns), Some(OLD));
    // the error log of the same (Xid, ChID) replacing the RC report keeps it too
    let p = log_payload(31, 0, 8, STOCK_MMU_TEXT);
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
        LogPush::Full
    );
    assert_eq!(q.front().unwrap().owner_process(now_owns), Some(OLD));
    q.pop();
    // another channel's report is untouched
    assert_eq!(q.front().unwrap().owner_process(now_owns), Some(NEW));
    q.pop();
    // no channel, no owner
    let p = log_payload(79, 0, u32::MAX, b"GPU has fallen off the bus.");
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
        LogPush::Full
    );
    q.channel_freed(u32::MAX, OLD);
    assert_eq!(q.front().unwrap().owner_process(now_owns), None);
    q.pop();
    // a slot reused by a new report does not carry the old owner
    for _ in 0..RING {
        assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap()));
        q.channel_freed(8, OLD);
        q.pop();
    }
    assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap()));
    assert_eq!(q.front().unwrap().owner_process(now_owns), Some(NEW));
}

#[test]
fn rate_limit_is_per_gpu_with_the_printk_defaults() {
    let t0 = 1_000;
    let mut a = XidQueue::new();
    let mut b = XidQueue::new();
    for _ in 0..RATELIMIT_BURST {
        assert_eq!(a.admit(t0), (true, 0));
    }
    assert_eq!(a.admit(t0 + 1), (false, 0));
    assert_eq!(a.admit(t0 + RATELIMIT_INTERVAL_NS), (false, 0));
    // GPU A's burst does not suppress GPU B's first line
    assert_eq!(b.admit(t0 + 2), (true, 0));
    // the next window prints again and reports what the last one suppressed, once
    assert_eq!(a.admit(t0 + RATELIMIT_INTERVAL_NS + 1), (true, 2));
    assert_eq!(a.admit(t0 + RATELIMIT_INTERVAL_NS + 2), (true, 0));
}

#[test]
fn ring_keeps_every_report_one_rate_limit_burst_admits() {
    // One drain queues more distinct reports than a print pass can admit: each one the per-GPU limit admits is
    // still queued, with its channel for the owner lookup, and only reports past the burst are dropped.
    let mut q = XidQueue::new();
    for chid in 0..RATELIMIT_BURST {
        let p = log_payload(13, 0, chid, b"Graphics Exception");
        assert_ne!(
            q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
            LogPush::Full,
            "report {chid} of a burst was dropped"
        );
    }
    assert!(!q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, 99, 0)).unwrap()));
    assert_eq!(q.dropped, 1);
    let t0 = 1_000;
    let mut printed = 0;
    while let Some(r) = q.front() {
        let (chid, has_channel) = (r.chid, r.has_channel);
        assert!(has_channel);
        if q.admit(t0).0 {
            let line = q.format_front(GPU, Some(SOAK)).unwrap();
            assert_eq!(
                line,
                b"NVRM: Xid (PCI:0000:01:00): 13, pid=3730, name=cuda-soak-fault, Graphics Exception",
                "chid {chid}"
            );
            printed += 1;
        }
        q.pop();
    }
    assert_eq!(printed, RATELIMIT_BURST);
    // the dropped report is one the same window would have suppressed
    assert_eq!(q.admit(t0), (false, 0));
}

/// Each queued report's owner (as [`XidReport::owner_process`] gives it with `now_owns` holding every ChID) and line.
fn owned_lines(
    q: &mut XidQueue,
    now_owns: ChannelProcess,
) -> Vec<(Option<ChannelProcess>, Vec<u8>)> {
    let mut out = Vec::new();
    while let Some(r) = q.front() {
        let owner = r.owner_process(|_| Some(now_owns));
        out.push((owner, q.format_front(GPU, None).unwrap().to_vec()));
        q.pop();
    }
    out
}

#[test]
fn reused_chid_keeps_each_channel_lifetimes_reports_apart() {
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    let log = log_payload(31, 0, 8, STOCK_MMU_TEXT);
    let empty = log_payload(31, 0, 8, b"");
    let fallback = b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000";
    let mut text = b"NVRM: Xid (PCI:0000:01:00): 31, ".to_vec();
    text.extend_from_slice(STOCK_MMU_TEXT);
    let blank = b"NVRM: Xid (PCI:0000:01:00): 31, ".to_vec();

    // A's RC is queued, A is freed and ChID 8 goes to B: B's error log does not replace A's report, and B's RC of
    // the same error adds no line
    let mut q = XidQueue::new();
    assert!(q.push_rc_triggered(&rc));
    q.channel_freed(8, A);
    q.channel_allocated(8);
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&log).unwrap()),
        LogPush::Full
    );
    assert!(!q.push_rc_triggered(&rc));
    assert_eq!(
        owned_lines(&mut q, B),
        [(Some(A), fallback.to_vec()), (Some(B), text.clone())]
    );

    // B's empty error log does not merge into A's RC report either
    assert!(q.push_rc_triggered(&rc));
    q.channel_freed(8, A);
    q.channel_allocated(8);
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&empty).unwrap()),
        LogPush::Full
    );
    assert_eq!(
        owned_lines(&mut q, B),
        [(Some(A), fallback.to_vec()), (Some(B), blank.clone())]
    );

    // A's empty error log is queued: B's RC does not fill it in or take A's owner
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&empty).unwrap()),
        LogPush::Full
    );
    q.channel_freed(8, A);
    q.channel_allocated(8);
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(
        owned_lines(&mut q, B),
        [(Some(A), blank.clone()), (Some(B), fallback.to_vec())]
    );
    // B's error log, after B's RC printed, adds no line
    assert_eq!(
        q.push_os_error_log(&OsErrorLog::parse(&empty).unwrap()),
        LogPush::RcPrinted
    );
    assert!(q.front().is_none());

    // before ChID 8 goes to another channel, A's late RC still fills in A's empty report, with A's owner
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&empty).unwrap()),
        LogPush::Full
    );
    q.channel_freed(8, A);
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(owned_lines(&mut q, B), [(Some(A), fallback.to_vec())]);
}

#[test]
fn reused_chid_rearms_nothing_from_the_earlier_channel() {
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    let mut text = b"NVRM: Xid (PCI:0000:01:00): 31, ".to_vec();
    text.extend_from_slice(STOCK_MMU_TEXT);
    let fallback = b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000";

    // A's text armed the latch and A's RC never came: B's RC of the same (Xid, ChID) is B's own error
    let mut q = XidQueue::new();
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&log_payload(31, 0, 8, STOCK_MMU_TEXT)).unwrap()),
        LogPush::Full
    );
    q.channel_freed(8, A);
    q.channel_allocated(8);
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(
        owned_lines(&mut q, B),
        [(Some(A), text), (Some(B), fallback.to_vec())]
    );

    // a report queued after its channel was freed, which the free never saw, names no owner once the ChID is reused
    assert!(q.push_rc_triggered(&rc));
    q.channel_allocated(8);
    assert_eq!(owned_lines(&mut q, B), [(None, fallback.to_vec())]);
    // a report without a channel is not touched
    let p = log_payload(79, 0, u32::MAX, b"GPU has fallen off the bus.");
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
        LogPush::Full
    );
    q.channel_allocated(u32::MAX);
    assert!(!q.front().unwrap().reused);
}

#[test]
fn freed_channel_owner_is_its_process_not_a_client_handle() {
    // The owner of a freed channel's report is the process the channel was allocated by, kept in the report: an RM
    // client handle saved instead could be given to a new client (an explicit `hClient` of a new root) and name that
    // client's process.
    let mut q = XidQueue::new();
    assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap()));
    q.channel_freed(8, A);
    // whatever holds ChID 8 or any client handle now, the report names A's process
    assert_eq!(q.front().unwrap().owner_process(|_| Some(B)), Some(A));
    assert_eq!(q.front().unwrap().owner_process(|_| None), Some(A));
    q.pop();
    // a channel freed without a known process (pid 0, a kernel-made channel) prints the no-owner form
    assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap()));
    q.channel_freed(8, ChannelProcess::NONE);
    assert_eq!(q.front().unwrap().owner_process(|_| Some(B)), None);
    assert_eq!(
        lines(&mut q, None),
        [b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000".to_vec()]
    );
}

#[test]
fn error_log_after_its_rc_printed_adds_no_second_line() {
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    let log = log_payload(31, 0, 8, STOCK_MMU_TEXT);
    let log = OsErrorLog::parse(&log).unwrap();
    let empty = log_payload(31, 0, 8, b"");
    let empty = OsErrorLog::parse(&empty).unwrap();
    let fallback =
        b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000".to_vec();
    let mut text = b"NVRM: Xid (PCI:0000:01:00): 31, ".to_vec();
    text.extend_from_slice(STOCK_MMU_TEXT);

    // A print pass ran between the RC and its error log (the drain stopped at 64 events with the log still in MSGQ):
    // the RC's line is the error's line and its log adds none
    let mut q = XidQueue::new();
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&fallback[..]]);
    assert_eq!(q.push_os_error_log(&log), LogPush::RcPrinted);
    assert!(q.front().is_none());
    // the log took it: the next RC is a new error and prints, and so does the next log, which starts an error
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&fallback[..]]);
    assert_eq!(q.push_os_error_log(&log), LogPush::RcPrinted);
    assert!(q.front().is_none());
    assert_ne!(q.push_os_error_log(&log), LogPush::Full);
    assert!(!q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&text[..]]);

    // an empty log after its printed RC adds no line either; an RC that filled in an empty log has had its log
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&fallback[..]]);
    assert_eq!(q.push_os_error_log(&empty), LogPush::RcPrinted);
    assert!(q.front().is_none());
    assert_ne!(q.push_os_error_log(&empty), LogPush::Full);
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&fallback[..]]);
    assert_ne!(q.push_os_error_log(&log), LogPush::Full);
    assert!(!q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&text[..]]);

    // a freed channel's late log still goes with its printed RC; once ChID 8 is reused, a log is the new channel's
    assert!(q.push_rc_triggered(&rc));
    q.channel_freed(8, A);
    assert_eq!(lines(&mut q, None), [&fallback[..]]);
    assert_eq!(q.push_os_error_log(&log), LogPush::RcPrinted);
    assert!(q.front().is_none());
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&fallback[..]]);
    q.channel_freed(8, A);
    q.channel_allocated(8);
    assert_ne!(q.push_os_error_log(&log), LogPush::Full);
    assert!(!q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&text[..]]);

    // an RC the rate limit suppressed printed nothing: its log gives the error's line
    assert!(q.push_rc_triggered(&rc));
    q.pop();
    assert_ne!(q.push_os_error_log(&log), LogPush::Full);
    assert_eq!(lines(&mut q, None), [&text[..]]);

    // the memory is bounded: a pass of RING printed RCs keeps all of them for their logs, the oldest go first after
    for chid in 0..=RING as u32 {
        assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, chid, 0)).unwrap()));
        assert_eq!(lines(&mut q, None).len(), 1);
    }
    let p = log_payload(31, 0, 0, STOCK_MMU_TEXT);
    assert_ne!(
        q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
        LogPush::Full
    );
    assert_eq!(lines(&mut q, None).len(), 1);
    for chid in 1..=RING as u32 {
        let p = log_payload(31, 0, chid, STOCK_MMU_TEXT);
        assert_eq!(
            q.push_os_error_log(&OsErrorLog::parse(&p).unwrap()),
            LogPush::RcPrinted
        );
        assert!(q.front().is_none());
    }
}

#[test]
fn error_log_goes_with_the_oldest_rc_of_its_xid_and_chid() {
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    let log = log_payload(31, 0, 8, STOCK_MMU_TEXT);
    let log = OsErrorLog::parse(&log).unwrap();
    let empty = log_payload(31, 0, 8, b"");
    let empty = OsErrorLog::parse(&empty).unwrap();
    let fallback =
        b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000".to_vec();
    let mut text = b"NVRM: Xid (PCI:0000:01:00): 31, ".to_vec();
    text.extend_from_slice(STOCK_MMU_TEXT);

    // RC1 printed, then RC2 of the same (Xid, ChID) came before LOG1: LOG1 is RC1's and adds no line, RC2 keeps its
    // own line, and LOG2 after it adds none either
    let mut q = XidQueue::new();
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&fallback[..]]);
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(q.push_os_error_log(&log), LogPush::RcPrinted);
    assert_eq!(lines(&mut q, None), [&fallback[..]]);
    assert_eq!(q.push_os_error_log(&log), LogPush::RcPrinted);
    assert!(q.front().is_none());

    // LOG2 before the next pass gives RC2's error the stock text
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&fallback[..]]);
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(q.push_os_error_log(&log), LogPush::RcPrinted);
    assert_eq!(q.push_os_error_log(&log), LogPush::Queued);
    assert_eq!(lines(&mut q, None), [&text[..]]);

    // a queued RC whose (empty) log came is not the next log's: each error keeps its line, in order
    let mut q = XidQueue::new();
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(q.push_os_error_log(&log), LogPush::Queued);
    assert_eq!(lines(&mut q, None), [&fallback[..], &text[..]]);
}

#[test]
fn rc_after_its_empty_error_log_printed_adds_no_second_line() {
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    let empty = log_payload(31, 0, 8, b"");
    let empty = OsErrorLog::parse(&empty).unwrap();
    let bare = b"NVRM: Xid (PCI:0000:01:00): 31, ".to_vec();
    let fallback =
        b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000".to_vec();

    // A print pass ran between the empty log and its RC: the log's line is the error's line and its RC adds none
    let mut q = XidQueue::new();
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    assert_eq!(lines(&mut q, None), [&bare[..]]);
    assert!(!q.push_rc_triggered(&rc));
    assert!(q.front().is_none());
    // the RC took it: the next RC is a new error and prints
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&fallback[..]]);

    // one printed log holds back one RC: a second RC of the same (Xid, ChID) is a new error and prints
    let mut q = XidQueue::new();
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    assert_eq!(lines(&mut q, None), [&bare[..]]);
    assert!(!q.push_rc_triggered(&rc));
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&fallback[..]]);

    // a standalone empty log still prints its line, and an RC of another ChID still prints its own
    let mut q = XidQueue::new();
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    assert_eq!(lines(&mut q, None), [&bare[..]]);
    assert!(q.push_rc_triggered(&RcTriggered::parse(&rc_payload(31, 9, 0)).unwrap()));
    assert_eq!(
        lines(&mut q, None),
        [b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000009, engine 0x00000001, fault @ 0xde_adbe0000".to_vec()]
    );

    // once ChID 8 goes to a new channel, an RC of it is the new channel's error and prints
    let mut q = XidQueue::new();
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    assert_eq!(lines(&mut q, None), [&bare[..]]);
    q.channel_freed(8, A);
    q.channel_allocated(8);
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&fallback[..]]);

    // an empty log the rate limit suppressed printed nothing: its RC gives the error's line
    let mut q = XidQueue::new();
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    q.pop();
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(lines(&mut q, None), [&fallback[..]]);
}

/// One print pass at `now_ns` as `Ga10xGsp::log_xids` runs it without draining: it ends at a held report.
fn pass(q: &mut XidQueue, now_ns: u64) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    while q.front().is_some() && !q.hold_front(now_ns) {
        out.push(q.format_front(GPU, None).unwrap().to_vec());
        q.pop();
    }
    out
}

#[test]
fn empty_error_log_waits_for_its_rc_before_printing() {
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    let empty = log_payload(31, 0, 8, b"");
    let empty = OsErrorLog::parse(&empty).unwrap();
    let fallback =
        b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000".to_vec();
    let t0 = 1_000_000_000;

    // the RC comes after a pass held the empty log: one line, with the RC's details
    let mut q = XidQueue::new();
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    assert!(pass(&mut q, t0).is_empty());
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(pass(&mut q, t0 + 1), [&fallback[..]]);
    assert!(q.front().is_none());
    // the error had its log: the next RC is a new error and prints
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(pass(&mut q, t0 + 2), [&fallback[..]]);

    // the reports queued after a held one wait with it, so the lines keep their order
    let mut q = XidQueue::new();
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    let text = log_payload(13, 0, 9, b"Graphics Exception");
    assert_eq!(
        q.push_os_error_log(&OsErrorLog::parse(&text).unwrap()),
        LogPush::Queued
    );
    assert!(pass(&mut q, t0).is_empty());
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(
        pass(&mut q, t0 + 1),
        [
            fallback.clone(),
            b"NVRM: Xid (PCI:0000:01:00): 13, Graphics Exception".to_vec(),
        ]
    );
}

#[test]
fn empty_error_log_without_rc_prints_after_its_hold() {
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    let empty = log_payload(31, 0, 8, b"");
    let empty = OsErrorLog::parse(&empty).unwrap();
    let bare = b"NVRM: Xid (PCI:0000:01:00): 31, ".to_vec();
    let fallback =
        b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000".to_vec();
    let t0 = 1_000_000_000;

    // held from the first pass that found it until EMPTY_LOG_HOLD_NS later, then printed unchanged
    let mut q = XidQueue::new();
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    assert!(pass(&mut q, t0).is_empty());
    assert!(pass(&mut q, t0).is_empty());
    assert!(pass(&mut q, t0 + EMPTY_LOG_HOLD_NS - 1).is_empty());
    assert_eq!(pass(&mut q, t0 + EMPTY_LOG_HOLD_NS), [&bare[..]]);
    // its RC, after the line printed, adds none
    assert!(!q.push_rc_triggered(&rc));
    assert!(q.front().is_none());

    // the hold starts at the first pass, not when the log was queued
    let mut q = XidQueue::new();
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    assert!(pass(&mut q, t0 + EMPTY_LOG_HOLD_NS).is_empty());
    assert_eq!(pass(&mut q, t0 + 2 * EMPTY_LOG_HOLD_NS), [&bare[..]]);

    // an empty log without a channel has no RC to wait for
    let mut q = XidQueue::new();
    let no_channel = log_payload(79, 0, u32::MAX, b"");
    assert_eq!(
        q.push_os_error_log(&OsErrorLog::parse(&no_channel).unwrap()),
        LogPush::Queued
    );
    assert_eq!(
        pass(&mut q, t0),
        [b"NVRM: Xid (PCI:0000:01:00): 79, ".to_vec()]
    );

    // once its ChID goes to a new channel, no RC of it pairs: it prints at the next pass and the new channel's RC
    // prints its own line
    let mut q = XidQueue::new();
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    assert!(pass(&mut q, t0).is_empty());
    q.channel_freed(8, A);
    q.channel_allocated(8);
    assert_eq!(pass(&mut q, t0 + 1), [&bare[..]]);
    assert!(q.push_rc_triggered(&rc));
    assert_eq!(pass(&mut q, t0 + 2), [&fallback[..]]);

    // a slot reused by a new report starts a new hold
    let mut q = XidQueue::new();
    for i in 0..RING as u64 {
        assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
        assert!(pass(&mut q, t0 + i * EMPTY_LOG_HOLD_NS).is_empty());
        assert_eq!(pass(&mut q, t0 + (i + 1) * EMPTY_LOG_HOLD_NS), [&bare[..]]);
        assert!(!q.push_rc_triggered(&rc));
    }
    assert_eq!(q.push_os_error_log(&empty), LogPush::Queued);
    assert!(pass(&mut q, t0 + 100 * EMPTY_LOG_HOLD_NS).is_empty());
}

#[test]
fn draining_pass_prints_a_held_empty_error_log() {
    // A teardown drain (`log_xids` with `drain`) asks nothing of `hold_front`: it prints the held report as it is
    let empty = log_payload(31, 0, 8, b"");
    let mut q = XidQueue::new();
    assert_eq!(
        q.push_os_error_log(&OsErrorLog::parse(&empty).unwrap()),
        LogPush::Queued
    );
    assert!(q.hold_front(1));
    assert_eq!(
        lines(&mut q, None),
        [b"NVRM: Xid (PCI:0000:01:00): 31, ".to_vec()]
    );
    assert!(!q.hold_front(2));
}

/// The oldest report's line, owned as `log_xids` owns it: by the process `chid_process` gives for a live channel.
fn front_line(q: &mut XidQueue, chid_process: Option<ChannelProcess>) -> Vec<u8> {
    let process = q.front().unwrap().owner_process(|_| chid_process);
    let line = q.format_front(GPU, process.as_ref().and_then(ChannelProcess::owner));
    let line = line.unwrap().to_vec();
    q.pop();
    line
}

#[test]
fn freed_channel_line_names_the_process_its_allocation_captured() {
    // The name is the one captured with the pid when the channel was allocated (stock prints `RmClient::name`,
    // stored when the client was made), so a pid the kernel gives to another process after the channel and its
    // process went does not name that process: nothing is looked up by pid when the line is printed.
    let rc = RcTriggered::parse(&rc_payload(31, 8, 0)).unwrap();
    let mut q = XidQueue::new();
    assert!(q.push_rc_triggered(&rc));
    q.channel_freed(8, A);
    let a = front_line(&mut q, Some(B));
    assert!(a.starts_with(
        b"NVRM: Xid (PCI:0000:01:00): 31, pid=3730, name=cuda-soak-fault, channel 0x00000008"
    ));
    // a live channel's line names its own captured process
    assert!(q.push_rc_triggered(&rc));
    let b = front_line(&mut q, Some(B));
    assert!(
        b.starts_with(b"NVRM: Xid (PCI:0000:01:00): 31, pid=4242, name=proc-b, channel 0x00000008")
    );
    // a pid without a captured name (or a name without a pid) prints the no-owner form, live or freed
    let no_name = process(4242, b"");
    assert!(q.push_rc_triggered(&rc));
    let live = front_line(&mut q, Some(no_name));
    assert!(q.push_rc_triggered(&rc));
    q.channel_freed(8, no_name);
    let freed = front_line(&mut q, Some(B));
    assert!(q.push_rc_triggered(&rc));
    let no_pid = front_line(&mut q, Some(process(0, b"proc-b")));
    let fallback = b"NVRM: Xid (PCI:0000:01:00): 31, channel 0x00000008, engine 0x00000001, fault @ 0xde_adbe0000";
    assert_eq!([live, freed, no_pid], [fallback; 3].map(|l| l.to_vec()));
    // a full 16-byte name without its NUL is printed whole
    let long = process(1, b"0123456789abcdef");
    assert_eq!(long.owner().unwrap().name, b"0123456789abcdef");
}
