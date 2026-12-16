//! Tests of `r620_service` (managed plan S3 step b): the REGISTER / UNREGISTER controls on the fake GSP-RM's wire, the
//! instance table, and the cancel-only servicer over a model of the GPU (fault ring, uTLBs that replay, cancels) with
//! the locks it takes tracked.
extern crate std;

use super::r620_faults::{
    self as rf, decode, Aperture, DecodeCtx, FaultHw, GmmuStaticInfo, InstanceEntry, Lookup,
    ProbeIo, Unfit, ENTRY_BYTES, GMMU_REGISTER_FAULT_BUFFER_CMD, GMMU_REGISTER_FAULT_BUFFER_PARAMS,
    GMMU_UNREGISTER_FAULT_BUFFER_CMD, INTR_GET_KERNEL_TABLE_PARAMS, PAGE_SIZE, PRF_FILTER_MASK,
    PRF_FILTER_SEND_ALL, PRF_FILTER_SEND_NONE,
};
use super::r620_faults_tests::ControlWire;
use super::r620_service::*;
use super::replayable_faults::{GET_GETPTR_CORRUPTED_CLEAR, GET_OVERFLOW_CLEAR, PTR_MASK};
use crate::gpu::gsp_rpc::{func, RM_CONTROL_HEADER_BYTES};
use std::boxed::Box;
use std::collections::BTreeSet;
use std::vec;
use std::vec::Vec;

const INTERNAL_CLIENT: u32 = 0xc1d0_0000;
const INTERNAL_SUBDEVICE: u32 = 0x5d1d_0000;

// ---- REGISTER / UNREGISTER ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ev {
    Control(u32),
    Alloc(u32),
    Free,
}

/// The driver's side over the RM-control wire loopback: controls on GSP-RM's internal client and
/// subdevice, pages with made-up DMA addresses.
struct OverFake {
    wire: ControlWire,
    log: Vec<Ev>,
    dma_base: u64,
    no_dma_at: Option<u32>,
    alloc_fails: bool,
    pages: Option<u32>,
}

impl OverFake {
    fn new() -> Self {
        Self {
            wire: ControlWire::new(),
            log: Vec::new(),
            dma_base: 0x7fff_0000_0000,
            no_dma_at: None,
            alloc_fails: false,
            pages: None,
        }
    }

    fn control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        self.log.push(Ev::Control(cmd));
        self.wire
            .send_control(INTERNAL_CLIENT, INTERNAL_SUBDEVICE, cmd, params)
    }
}

impl ProbeIo for OverFake {
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        self.control(cmd, params)
    }
    fn read32(&mut self, _offset: u32) -> Option<u32> {
        Some(0)
    }
}

impl BufferIo for OverFake {
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
        self.control(cmd, params)
    }
    fn alloc_pages(&mut self, pages: u32) -> Result<(), i32> {
        self.log.push(Ev::Alloc(pages));
        if self.alloc_fails {
            return Err(-12);
        }
        self.pages = Some(pages);
        Ok(())
    }
    fn page_dma(&mut self, index: u32) -> Option<u64> {
        if self.no_dma_at == Some(index) || self.pages.is_none_or(|n| index >= n) {
            return None;
        }
        Some(self.dma_base + 0x3000 * u64::from(index))
    }
    fn free_pages(&mut self) {
        assert!(
            self.pages.take().is_some(),
            "freed twice or never allocated"
        );
        self.log.push(Ev::Free);
    }
}

fn geometry(size: u32) -> rf::Geometry {
    GmmuStaticInfo {
        replayable_size: size,
        ..Default::default()
    }
    .replayable()
    .unwrap()
}

/// The S3 controls on the wire, in the order the driver sends them: the probe's two (S3a), then, once the UVM kernel
/// channel is Ready, REGISTER 0x20800a9b with 2064 bytes on GSP-RM's internal client and subdevice (kern_gmmu.c:
/// 1283-1288): hClient the UVM kernel client, hObject the reserved handle, the size, each page's GPU address; at the
/// last release UNREGISTER 0x20800a9c with no parameters (:1347-1351), and the pages go only after its answer.
#[test]
fn the_buffer_controls_on_the_wire_in_order() {
    let mut io = OverFake::new();
    let mut t = vec![0u8; INTR_GET_KERNEL_TABLE_PARAMS];
    let _ = rf::probe(&mut io, &mut t);
    // the UVM kernel channel is not Ready yet: nothing is registered
    let geo = Some(Ok(geometry(0x20000)));
    assert_eq!(
        may_register(2, false, false, false, geo),
        Err(Hold::ChannelNotReady)
    );
    let g = may_register(2, true, false, false, geo).unwrap();
    assert_eq!((g.size, g.pages, g.max_faults), (0x20000, 32, 0x20000 / 32));
    let mut params = vec![0x5au8; GMMU_REGISTER_FAULT_BUFFER_PARAMS];
    register(&mut io, &g, &mut params).unwrap();
    assert_eq!(unregister(&mut io), Unregistered::Freed);
    assert_eq!(
        io.log,
        [
            Ev::Control(0x2080_0a59),
            Ev::Control(0x2080_0a5c),
            Ev::Alloc(32),
            Ev::Control(0x2080_0a9b),
            Ev::Control(0x2080_0a9c),
            Ev::Free,
        ]
    );
    let sent = &io.wire.requests;
    assert_eq!(sent.len(), 4);
    for ((function, p), (cmd, len)) in sent.iter().zip([
        (0x2080_0a59, 16),
        (0x2080_0a5c, 0x850),
        (0x2080_0a9b, 2064),
        (0x2080_0a9c, 0),
    ]) {
        assert_eq!(*function, func::GSP_RM_CONTROL);
        let w = |o: usize| u32::from_le_bytes(p[o..o + 4].try_into().unwrap());
        assert_eq!(
            (w(0), w(4), w(8), w(0xc), w(0x10)),
            (INTERNAL_CLIENT, INTERNAL_SUBDEVICE, cmd, 0, len as u32)
        );
        assert_eq!(p.len(), RM_CONTROL_HEADER_BYTES + len);
    }
    // REGISTER's parameters byte for byte (ctrl2080internal.h:1836-1841)
    let p = &sent[2].1[RM_CONTROL_HEADER_BYTES..];
    let mut want = vec![0u8; 2064];
    want[0..4].copy_from_slice(&0xc1e0_f003u32.to_le_bytes());
    want[4..8].copy_from_slice(&0xbaba_0066u32.to_le_bytes());
    want[8..12].copy_from_slice(&0x20000u32.to_le_bytes());
    for i in 0..32u64 {
        let at = 16 + 8 * i as usize;
        want[at..at + 8].copy_from_slice(&(0x7fff_0000_0000 + 0x3000 * i).to_le_bytes());
    }
    assert_eq!(p, &want[..]);
    assert_eq!(GMMU_REGISTER_FAULT_BUFFER_CMD, 0x2080_0a9b);
    assert_eq!(GMMU_UNREGISTER_FAULT_BUFFER_CMD, 0x2080_0a9c);
}

#[test]
fn register_params_are_the_header_layout() {
    let mut p = vec![0xffu8; 2064];
    register_params(
        &mut p,
        1,
        2,
        0x1000,
        [0x1234_5000u64, 0x9_8765_4000].into_iter(),
    )
    .unwrap();
    assert_eq!(&p[0..12], &[1, 0, 0, 0, 2, 0, 0, 0, 0, 0x10, 0, 0]);
    assert_eq!(&p[12..16], &[0; 4]);
    assert_eq!(
        u64::from_le_bytes(p[16..24].try_into().unwrap()),
        0x1234_5000
    );
    assert_eq!(
        u64::from_le_bytes(p[24..32].try_into().unwrap()),
        0x9_8765_4000
    );
    assert!(p[32..].iter().all(|&b| b == 0));
    assert_eq!(
        register_params(&mut p[..2063], 0, 0, 0, core::iter::empty()),
        None
    );
    assert_eq!(
        register_params(&mut p, 0, 0, 0, core::iter::repeat_n(0u64, 257)),
        None
    );
}

/// Failures: an allocation that fails leaves nothing to free; a page without a DMA address and a refused control free
/// the pages (stock frees on a refused control, kern_gmmu.c:1290-1295); no answer keeps them (GSP-RM may hold them).
/// UNREGISTER keeps the pages unless GSP-RM answered 0.
#[test]
fn registration_failures_free_only_what_gsp_rm_cannot_hold() {
    let g = geometry(0x2000);
    let mut params = vec![0u8; GMMU_REGISTER_FAULT_BUFFER_PARAMS];

    let mut io = OverFake::new();
    io.alloc_fails = true;
    assert_eq!(
        register(&mut io, &g, &mut params),
        Err(RegisterFail::Alloc(-12))
    );
    assert_eq!(io.log, [Ev::Alloc(2)]);
    assert!(!RegisterFail::Alloc(-12).freed());

    let mut io = OverFake::new();
    io.no_dma_at = Some(1);
    assert_eq!(
        register(&mut io, &g, &mut params),
        Err(RegisterFail::Dma(1))
    );
    assert_eq!(io.log, [Ev::Alloc(2), Ev::Free]);

    let mut io = OverFake::new();
    assert_eq!(
        register(&mut io, &g, &mut params[..100]),
        Err(RegisterFail::Params)
    );
    assert!(io.log.is_empty());
    assert!(!RegisterFail::Params.freed());

    // the fake answers every control with status 0: a refused control and no answer through a fake BufferIo
    struct Scripted {
        answers: Vec<Result<u32, i32>>,
        log: Vec<Ev>,
        pages: bool,
    }
    impl BufferIo for Scripted {
        fn internal_control(&mut self, cmd: u32, _p: &mut [u8]) -> Result<u32, i32> {
            self.log.push(Ev::Control(cmd));
            self.answers.remove(0)
        }
        fn alloc_pages(&mut self, pages: u32) -> Result<(), i32> {
            self.log.push(Ev::Alloc(pages));
            self.pages = true;
            Ok(())
        }
        fn page_dma(&mut self, i: u32) -> Option<u64> {
            Some(u64::from(i) << 12)
        }
        fn free_pages(&mut self) {
            assert!(self.pages);
            self.pages = false;
            self.log.push(Ev::Free);
        }
    }
    let mut s = Scripted {
        answers: vec![Ok(0x1f)],
        log: Vec::new(),
        pages: false,
    };
    assert_eq!(
        register(&mut s, &g, &mut params),
        Err(RegisterFail::Status(0x1f))
    );
    assert_eq!(s.log, [Ev::Alloc(2), Ev::Control(0x2080_0a9b), Ev::Free]);
    let mut s = Scripted {
        answers: vec![Err(-110)],
        log: Vec::new(),
        pages: false,
    };
    assert_eq!(
        register(&mut s, &g, &mut params),
        Err(RegisterFail::NoAnswer(-110))
    );
    assert!(s.pages, "no answer: GSP-RM may hold the pages");
    assert!(!RegisterFail::NoAnswer(-110).freed());
    // UNREGISTER: refused or unanswered keeps the pages
    for (a, want) in [
        (Ok(0x56), Unregistered::Refused(0x56)),
        (Err(-110), Unregistered::NoAnswer(-110)),
        (Ok(0), Unregistered::Freed),
    ] {
        let mut s = Scripted {
            answers: vec![a],
            log: Vec::new(),
            pages: true,
        };
        assert_eq!(unregister(&mut s), want);
        assert_eq!(s.pages, want != Unregistered::Freed);
        assert_eq!(s.log[0], Ev::Control(0x2080_0a9c));
    }
}

#[test]
fn registration_waits_for_the_channel_and_registers_once() {
    let ok = Some(Ok(geometry(0x1000)));
    assert_eq!(may_register(0, true, false, false, ok), Err(Hold::NotMode2));
    assert_eq!(may_register(1, true, false, false, ok), Err(Hold::NotMode2));
    assert_eq!(
        may_register(2, true, true, false, ok),
        Err(Hold::Registered)
    );
    assert_eq!(
        may_register(2, true, false, true, ok),
        Err(Hold::FailedThisSession)
    );
    assert_eq!(
        may_register(2, false, false, false, ok),
        Err(Hold::ChannelNotReady)
    );
    assert_eq!(may_register(2, true, false, false, None), Err(Hold::Unfit));
    assert_eq!(
        may_register(2, true, false, false, Some(Err(Unfit::Empty))),
        Err(Hold::Unfit)
    );
    assert!(may_register(2, true, false, false, ok).is_ok());
}

// ---- the instance table ----

fn entry(inst: u64, pdb: u64) -> InstanceEntry {
    InstanceEntry {
        aperture: Aperture::Vid,
        inst_ptr: inst,
        runlist: 1,
        tsg_id: (inst >> 12) as u32,
        in_subctx: false,
        subctx_id: 0,
        tsg_max_subctx: 2,
        smc_ve_id_offset: 0,
        va_space: pdb,
        chid: 8,
    }
}

#[test]
fn the_instance_table_keys_by_token_and_instance() {
    let mut t = Box::<InstanceTable>::default();
    assert!(t.insert(1, entry(0x10_0000, 0xa000), true));
    assert!(t.insert(2, entry(0x11_0000, 0xa000), false));
    assert!(t.insert(3, entry(0x12_0000, 0xb000), true));
    assert_eq!(t.entries().len(), 3);
    // the same token again replaces its entry
    assert!(t.insert(2, entry(0x13_0000, 0xa000), false));
    assert_eq!(t.entries().len(), 3);
    // a new channel with a reused instance block replaces the stale one
    assert!(t.insert(4, entry(0x12_0000, 0xc000), true));
    assert_eq!(t.entries().len(), 3);
    assert!(!t.has_pdb(0xb000));
    assert_eq!(t.remove(3), None);
    assert_eq!(t.remove(4), Some((entry(0x12_0000, 0xc000), true)));
    assert_eq!(t.remove_pdb(0xa000), 2);
    assert!(t.entries().is_empty());
    for i in 0..INSTANCE_TABLE_ENTRIES as u64 {
        assert!(t.insert(i + 1, entry(0x100_0000 + (i << 12), 0xd000), false));
    }
    assert!(!t.insert(0xffff, entry(0x1, 0xd000), false), "full");
    t.clear();
    assert!(t.entries().is_empty());
}

/// Managed S4a fix 1: the kill flag lives and dies with its entry (`kill_channel.scheduled`), `holds` is the kill
/// work's identity check, and an RM client's free drops every channel of that client.
#[test]
fn the_instance_table_keeps_kill_flags_and_drops_a_freed_client() {
    let tok = |client: u64, object: u64| client << 32 | object;
    let mut t = Box::<InstanceTable>::default();
    assert!(t.insert(tok(7, 1), entry(0x10_0000, 0xa000), true));
    assert!(t.insert(tok(7, 2), entry(0x11_0000, 0xa000), false));
    assert!(t.insert(tok(8, 1), entry(0x12_0000, 0xb000), false));
    assert!(!t.killed(0) && !t.killed(1) && !t.killed(2) && !t.killed(3));
    t.set_killed(2);
    assert!(t.killed(2));
    let gen8 = t.generation_at(2).unwrap();
    assert_ne!(gen8, 0);
    assert!(t.holds(tok(8, 1), Aperture::Vid, 0x12_0000, 8, gen8));
    assert!(!t.holds(tok(8, 1), Aperture::Sys, 0x12_0000, 8, gen8));
    assert!(!t.holds(tok(8, 1), Aperture::Vid, 0x13_0000, 8, gen8));
    assert!(!t.holds(tok(8, 1), Aperture::Vid, 0x12_0000, 9, gen8));
    assert!(!t.holds(tok(8, 1), Aperture::Vid, 0x12_0000, 8, 0));
    assert!(!t.holds(tok(8, 1), Aperture::Vid, 0x12_0000, 8, gen8 + 1));
    assert_eq!(t.entry_of(tok(7, 2)).map(|e| e.inst_ptr), Some(0x11_0000));
    assert_eq!(t.token_at(1), Some(tok(7, 2)));
    assert_eq!(t.token_at(3), None);
    // the flag and generation follow their entry through a swap-remove
    assert!(t.remove(tok(7, 1)).is_some());
    assert_eq!(t.token_at(0), Some(tok(8, 1)));
    assert!(t.killed(0));
    assert_eq!(t.generation_at(0), Some(gen8));
    // and a new life of the token starts unmarked with a distinct generation
    assert!(t.insert(tok(8, 1), entry(0x12_0000, 0xb000), false));
    let i = (0..t.entries().len())
        .find(|&i| t.token_at(i) == Some(tok(8, 1)))
        .unwrap();
    assert!(!t.killed(i));
    let gen8_new = t.generation_at(i).unwrap();
    assert_ne!(gen8_new, gen8);
    assert!(!t.holds(tok(8, 1), Aperture::Vid, 0x12_0000, 8, gen8));
    assert!(t.holds(tok(8, 1), Aperture::Vid, 0x12_0000, 8, gen8_new));
    assert!(t.insert(tok(7, 3), entry(0x14_0000, 0xa000), true));
    assert_eq!(t.remove_client(7), (2, true));
    assert_eq!(t.remove_client(7), (0, false));
    assert_eq!(t.entries().len(), 1);
    assert_eq!(t.token_at(0), Some(tok(8, 1)));
}

// ---- the servicer over a GPU model ----

const CTX: DecodeCtx = DecodeCtx {
    utlb_per_gpc: 13,
    utlb_count: 12 * 13,
    cpu_va_bits: 48,
};

/// `NV_PFAULT_ACCESS_TYPE_VIRT_*` (hwref/turing/tu102/dev_fault.h:378-392).
const READ: u32 = 0x0;
const WRITE: u32 = 0x1;
const PREFETCH: u32 = 0x3;

/// One fault the model's uTLBs hold until a replay resolves it or a cancel ends it.
#[derive(Clone, Copy, Debug)]
struct Pending {
    id: u32,
    inst: u64,
    addr: u64,
    access: u32,
    client: u32,
    gpc: u32,
    /// The PTE became valid: the access succeeds at the next replay (a stale fault).
    stale: bool,
}

impl Pending {
    fn packet(&self) -> [u32; 8] {
        [
            self.inst as u32 & !0xfff,
            (self.inst >> 32) as u32,
            self.addr as u32 & !0xfff,
            (self.addr >> 32) as u32,
            self.id,
            0,
            64,
            0x2 | (1 << 7)
                | (self.client << 8)
                | (self.access << 16)
                | (self.gpc << 24)
                | (1 << 30)
                | (1 << 31),
        ]
    }
}

/// The GPU as the servicer sees it: the replayable buffer (PUT, GET, OVERFLOW, GETPTR_CORRUPTED, entries whose VALID
/// may show late), uTLBs holding faults until a replay START re-reports them (prefetch faults and faults whose PTE
/// became valid disappear at a replay, as stock relies on, uvm_gpu_replayable_faults.c:2808-2811), cancels ending the
/// faults they name, PAGE_FAULT_CTRL, a clock, and the driver's locks: the caller holds the service lock, a push holds
/// the producer, nothing else may be taken.
struct Gpu {
    size: u32,
    mem: Vec<[u32; 8]>,
    get: u32,
    put: u32,
    overflow: bool,
    corrupted: bool,
    late: Vec<(u32, u32)>,
    get_writes: Vec<u32>,
    pending: Vec<Pending>,
    table: Vec<InstanceEntry>,
    pushes: Vec<Push>,
    cancelled: Vec<(Pending, Cancel)>,
    replayed: u32,
    dropped: u32,
    ctrl: u32,
    now: u64,
    held: Vec<Lock>,
    taken: BTreeSet<u8>,
    fail_pushes: bool,
    // ---- mode 3 (managed plan S4a): the driver's block service ----
    /// The live managed blocks (2 MiB windows) of each tree's owner, by the tree's PDB; a tree not here is gone.
    managed: Vec<(u64, BTreeSet<u64>)>,
    /// The blocks whose PTEs were written in host memory.
    ptes_written: BTreeSet<(u64, u64)>,
    /// The blocks whose mappings are replay-visible (PTE written AND invalidate succeeded).
    mapped: BTreeSet<(u64, u64)>,
    /// The tree with this PDB is destroyed at the `n`-th block service (detached: never found again).
    destroy_at: Option<(u32, u64)>,
    service_calls: u32,
    /// Block services that found no tree with the PDB ([`Serviced::Gone`]).
    gone: u32,
    fail_invalidate: bool,
    fail_prefetch_read: bool,
    fail_prefetch_write: bool,
    // ---- block-coalesced service (`service_fault_block`) ----
    /// When `true`, `service_fault_block` handles coalesced `(pdb, window)` fault runs directly.
    block_coalesce: bool,
    /// Optional per-page live masks for mixed valid/invalid window tests: `(pdb, window, live_mask)`.
    /// If present for `(pdb, window)`, only pages set in `live_mask` are managed; a `faulted` mask
    /// not wholly inside `live_mask` returns `BlockServiced::FallbackPerFault`.
    block_live_masks: Vec<(u64, u64, BlockPageMask)>,
    /// Recorded calls to `service_fault_block`: `(pdb, window, faulted, access_mask)`.
    block_calls: Vec<(u64, u64, BlockPageMask, u32)>,
    /// Recorded `Event::Serviced` emissions: `(pdb, fault_address)`.
    serviced_events: Vec<(u64, u64)>,
    /// Number of hardware `read_put` register reads (distinguishes `FlushMode::UpdatePut` vs `CachedPut`).
    read_put_calls: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Push {
    Global(Phys),
    Va(Phys, u64, u32, CancelVaMode),
    Replay(Replay),
    /// Mode 3: the block service's MAP invalidate of this PDB.
    Inval(u64),
}

const WINDOW: u64 = 0x20_0000;

impl Gpu {
    fn new(size: u32, table: Vec<InstanceEntry>) -> Self {
        Self {
            size,
            mem: vec![[0; 8]; size as usize],
            get: 0,
            put: 0,
            overflow: false,
            corrupted: false,
            late: Vec::new(),
            get_writes: Vec::new(),
            pending: Vec::new(),
            table,
            pushes: Vec::new(),
            cancelled: Vec::new(),
            replayed: 0,
            dropped: 0,
            ctrl: 0xabcd_0000,
            now: 0,
            held: Vec::new(),
            taken: BTreeSet::new(),
            fail_pushes: false,
            managed: Vec::new(),
            ptes_written: BTreeSet::new(),
            mapped: BTreeSet::new(),
            destroy_at: None,
            service_calls: 0,
            gone: 0,
            fail_invalidate: false,
            fail_prefetch_read: false,
            fail_prefetch_write: false,
            block_coalesce: false,
            block_live_masks: Vec::new(),
            block_calls: Vec::new(),
            serviced_events: Vec::new(),
            read_put_calls: 0,
        }
    }

    /// Whether `p`'s access would now succeed: its block is mapped in its VA space's tree (and if
    /// `block_live_masks` restricts the window, `p.addr` falls on a live page).
    fn serviced(&self, p: &Pending) -> bool {
        let Some(pdb) = self.pdb_of(p.inst) else {
            return false;
        };
        let window = p.addr & !(WINDOW - 1);
        if !self.mapped.contains(&(pdb, window)) {
            return false;
        }
        if let Some((_, _, live)) = self
            .block_live_masks
            .iter()
            .find(|(m_pdb, m_win, _)| *m_pdb == pdb && *m_win == window)
        {
            let page = ((p.addr - window) / PAGE_SIZE) as usize;
            return live.test(page);
        }
        true
    }

    /// A lock taken under the service lock, then dropped (the driver's block service takes them in this order).
    fn take(&mut self, l: Lock) {
        let rank = |l: Lock| match l {
            Lock::ManagedRead => 1,
            Lock::Block => 2,
            Lock::Pt => 3,
            Lock::Producer => 4,
            _ => 99,
        };
        assert!(
            self.held.iter().skip(1).all(|h| rank(*h) < rank(l)),
            "{l:?} taken under {:?}",
            self.held
        );
        self.held.push(l);
        self.taken.insert(l as u8);
    }

    /// The service lock as the driver's caller holds it.
    fn locked<R>(&mut self, f: impl FnOnce(&mut Self, &ServiceLock) -> R) -> R {
        assert!(self.held.is_empty());
        self.held.push(Lock::Service);
        let r = f(self, &ServiceLock::taken());
        assert_eq!(self.held.pop(), Some(Lock::Service));
        r
    }

    fn check_service(&self) {
        assert_eq!(
            self.held,
            [Lock::Service],
            "called without the service lock or under another"
        );
    }

    fn producer<R>(&mut self, f: impl FnOnce(&mut Self) -> R) -> R {
        self.check_service();
        self.held.push(Lock::Producer);
        self.taken.insert(Lock::Producer as u8);
        let r = f(self);
        self.held.pop();
        r
    }

    /// The MMU reports `p` (a new fault, or a replayed one); a full buffer drops it and sets OVERFLOW, but the uTLB keeps
    /// it for the next replay.
    fn report(&mut self, p: Pending, late: u32) {
        if self.overflow || (self.put + 1) % self.size == self.get {
            self.overflow = true;
            self.dropped += 1;
            return;
        }
        let mut w = p.packet();
        if late > 0 {
            w[7] &= !(1 << 31);
            self.late.push((self.put, late));
        }
        self.mem[self.put as usize] = w;
        self.put = (self.put + 1) % self.size;
    }

    fn fault(&mut self, p: Pending, late: u32) {
        self.pending.push(p);
        self.report(p, late);
    }

    fn pdb_of(&self, inst: u64) -> Option<u64> {
        self.table
            .iter()
            .find(|e| e.inst_ptr == inst)
            .map(|e| e.va_space)
    }
}

impl FaultHw for Gpu {
    fn read_put(&mut self) -> u32 {
        self.check_service();
        self.read_put_calls += 1;
        self.put | (u32::from(self.corrupted) << 30) | (u32::from(self.overflow) << 31)
    }
    fn read_get(&mut self) -> u32 {
        self.check_service();
        self.get
    }
    fn write_get(&mut self, raw: u32) {
        self.check_service();
        self.get_writes.push(raw);
        let idx = raw & PTR_MASK;
        if idx >= self.size {
            self.corrupted = true;
        } else {
            self.get = idx;
        }
        if raw & GET_OVERFLOW_CLEAR != 0 {
            self.overflow = false;
        }
        if raw & GET_GETPTR_CORRUPTED_CLEAR != 0 {
            self.corrupted = false;
        }
    }
    fn entry_is_valid(&mut self, index: u32) -> bool {
        self.check_service();
        self.mem[index as usize][7] >> 31 != 0
    }
    fn read_entry(&mut self, index: u32) -> [u32; 8] {
        self.check_service();
        assert!(self.mem[index as usize][7] >> 31 != 0, "read before VALID");
        self.mem[index as usize]
    }
    fn clear_valid(&mut self, index: u32) {
        self.check_service();
        self.mem[index as usize][7] &= !(1 << 31);
    }
    fn relax(&mut self) -> bool {
        self.check_service();
        for l in self.late.iter_mut() {
            l.1 -= 1;
            if l.1 == 0 {
                self.mem[l.0 as usize][7] |= 1 << 31;
            }
        }
        self.late.retain(|l| l.1 > 0);
        true
    }
}

impl ServiceIo for Gpu {
    const TAKES: &'static [Lock] = &[Lock::Producer, Lock::ManagedRead, Lock::Block, Lock::Pt];

    /// The driver's block service (`uvm_managed::service_fault`): `managed_sem` for reading, the tree found by its
    /// PDB under the page-tree lock, the owner's live block holding the address, the block's mutex, the mapping under
    /// the page-tree lock, then the MAP invalidate pushed under the block (the producer) and waited for.
    fn service_fault(&mut self, pdb: u64, f: &rf::Fault) -> Serviced {
        self.check_service();
        self.service_calls += 1;
        if let Some((n, gone)) = self.destroy_at
            && n == self.service_calls
        {
            // `destroy_gpu_va_space` detaches the tree under `managed_sem` for writing: between two services
            self.managed.retain(|(p, _)| *p != gone);
            self.ptes_written.retain(|(p, _)| *p != gone);
            self.mapped.retain(|(p, _)| *p != gone);
        }
        self.take(Lock::ManagedRead);
        self.take(Lock::Pt);
        assert_eq!(self.held.pop(), Some(Lock::Pt));
        let window = f.fault_address & !(WINDOW - 1);
        // no tree with the PDB (detached or destroyed): `Gone`; a tree without a live block there: `NotManaged`
        let Some((_, blocks)) = self.managed.iter().find(|(p, _)| *p == pdb) else {
            assert_eq!(self.held.pop(), Some(Lock::ManagedRead));
            self.gone += 1;
            return Serviced::Gone;
        };
        if !blocks.contains(&window) {
            assert_eq!(self.held.pop(), Some(Lock::ManagedRead));
            return Serviced::NotManaged;
        }
        if let Some((_, _, live)) = self
            .block_live_masks
            .iter()
            .find(|(m_pdb, m_win, _)| *m_pdb == pdb && *m_win == window)
        {
            let page = ((f.fault_address - window) / PAGE_SIZE) as usize;
            if !live.test(page) {
                assert_eq!(self.held.pop(), Some(Lock::ManagedRead));
                return Serviced::NotManaged;
            }
        }
        self.take(Lock::Block);
        self.take(Lock::Pt);
        let wrote = self.ptes_written.insert((pdb, window));
        assert_eq!(self.held.pop(), Some(Lock::Pt));
        let r = if wrote || !self.mapped.contains(&(pdb, window)) {
            self.take(Lock::Producer);
            self.pushes.push(Push::Inval(pdb));
            assert_eq!(self.held.pop(), Some(Lock::Producer));
            if self.fail_invalidate {
                Serviced::Failed(-110)
            } else {
                self.mapped.insert((pdb, window));
                Serviced::Mapped
            }
        } else {
            Serviced::Mapped
        };
        assert_eq!(self.held.pop(), Some(Lock::Block));
        assert_eq!(self.held.pop(), Some(Lock::ManagedRead));
        r
    }

    fn service_fault_block(
        &mut self,
        pdb: u64,
        window: u64,
        faulted: &BlockPageMask,
        access_mask: u32,
    ) -> BlockServiced {
        self.check_service();
        if !self.block_coalesce {
            return BlockServiced::FallbackPerFault;
        }
        self.block_calls.push((pdb, window, *faulted, access_mask));
        if faulted.is_empty() {
            return BlockServiced::FallbackPerFault;
        }
        self.take(Lock::ManagedRead);
        self.take(Lock::Pt);
        assert_eq!(self.held.pop(), Some(Lock::Pt));
        let Some((_, blocks)) = self.managed.iter().find(|(p, _)| *p == pdb) else {
            assert_eq!(self.held.pop(), Some(Lock::ManagedRead));
            self.gone += 1;
            return BlockServiced::Gone;
        };
        if !blocks.contains(&window) {
            assert_eq!(self.held.pop(), Some(Lock::ManagedRead));
            return BlockServiced::FallbackPerFault;
        }
        if let Some((_, _, live)) = self
            .block_live_masks
            .iter()
            .find(|(m_pdb, m_win, _)| *m_pdb == pdb && *m_win == window)
        {
            if !faulted.is_subset_of(live) {
                assert_eq!(self.held.pop(), Some(Lock::ManagedRead));
                return BlockServiced::FallbackPerFault;
            }
        }
        self.take(Lock::Block);
        self.take(Lock::Pt);
        let wrote = self.ptes_written.insert((pdb, window));
        assert_eq!(self.held.pop(), Some(Lock::Pt));
        let r = if wrote || !self.mapped.contains(&(pdb, window)) {
            self.take(Lock::Producer);
            self.pushes.push(Push::Inval(pdb));
            assert_eq!(self.held.pop(), Some(Lock::Producer));
            if self.fail_invalidate {
                BlockServiced::Failed(-110)
            } else {
                self.mapped.insert((pdb, window));
                BlockServiced::AllMapped
            }
        } else {
            BlockServiced::AllMapped
        };
        assert_eq!(self.held.pop(), Some(Lock::Block));
        assert_eq!(self.held.pop(), Some(Lock::ManagedRead));
        r
    }

    fn cancel_global(&mut self, instance: Phys) -> Result<(), i32> {
        self.producer(|g| {
            g.pushes.push(Push::Global(instance));
            if g.fail_pushes {
                return Err(-110);
            }
            // the servicer cancels an instance only for a fault that is not a prefetch
            assert!(
                g.pending
                    .iter()
                    .any(|p| p.inst == instance.address && p.access != PREFETCH),
                "a global cancel for prefetch faults only"
            );
            let (keep, gone): (Vec<Pending>, Vec<Pending>) =
                g.pending.iter().partition(|p| p.inst != instance.address);
            for p in gone {
                g.cancelled
                    .push((p, Cancel::Global(Lookup::UnknownInstance)));
            }
            g.pending = keep;
            Ok(())
        })
    }

    fn cancel_va(
        &mut self,
        pdb: Phys,
        fault_address: u64,
        mmu_engine_id: u32,
        mode: CancelVaMode,
    ) -> Result<(), i32> {
        self.producer(|g| {
            g.pushes
                .push(Push::Va(pdb, fault_address, mmu_engine_id, mode));
            if g.fail_pushes {
                return Err(-110);
            }
            assert_eq!(pdb.aperture, PhysAperture::Sys);
            let table = g.table.clone();
            let pdb_of = |inst: u64| {
                table
                    .iter()
                    .find(|e| e.inst_ptr == inst)
                    .map(|e| e.va_space)
            };
            let (gone, keep): (Vec<Pending>, Vec<Pending>) = g
                .pending
                .iter()
                .partition(|p| pdb_of(p.inst) == Some(pdb.address) && p.addr == fault_address);
            for p in gone {
                g.cancelled.push((p, Cancel::Va(pdb.address)));
            }
            g.pending = keep;
            Ok(())
        })
    }

    fn replay(&mut self, replay: Replay) -> Result<(), i32> {
        self.producer(|g| {
            g.pushes.push(Push::Replay(replay));
            if g.fail_pushes {
                return Err(-110);
            }
            g.replayed += 1;
            // the uTLBs retry: stale faults and faults whose block was mapped succeed, prefetch faults are not
            // replayed, the rest fault again
            let done: Vec<bool> = g.pending.iter().map(|p| g.serviced(p)).collect();
            let mut k = 0;
            g.pending.retain(|p| {
                k += 1;
                !p.stale && p.access != PREFETCH && !done[k - 1]
            });
            let again = g.pending.clone();
            for p in again {
                g.report(p, 0);
            }
            Ok(())
        })
    }

    fn read_prefetch_ctrl(&mut self) -> Option<u32> {
        self.check_service();
        if self.fail_prefetch_read {
            None
        } else {
            Some(self.ctrl)
        }
    }

    fn write_prefetch_ctrl(&mut self, value: u32) -> bool {
        self.check_service();
        if self.fail_prefetch_write {
            return false;
        }
        self.ctrl = value;
        true
    }

    fn now_ns(&mut self) -> u64 {
        self.now
    }

    fn event(&mut self, e: Event<'_>) {
        if let Event::Serviced(f, pdb) = e {
            self.serviced_events.push((pdb, f.fault_address));
        }
    }
}

const _: () = assert!(poller_safe(<Gpu as ServiceIo>::TAKES));

#[test]
fn only_the_producer_may_be_taken_under_the_service_lock() {
    assert!(poller_safe(&[]));
    assert!(poller_safe(&[Lock::Producer]));
    for l in [Lock::RmapiNode, Lock::Uvm, Lock::Worker, Lock::Service] {
        assert!(!poller_safe(&[Lock::Producer, l]), "{l:?}");
    }
}

struct Harness {
    gpu: Gpu,
    st: ServiceState,
    w: Box<Work>,
}

impl Harness {
    fn new(size: u32, table: Vec<InstanceEntry>) -> Self {
        let mut gpu = Gpu::new(size, table);
        let mut st = ServiceState::new(size, CTX);
        gpu.locked(|g, l| assert!(start(g, l, &mut st)));
        Self {
            gpu,
            st,
            w: Box::default(),
        }
    }

    fn pass(&mut self) -> Pass {
        let (st, w) = (&mut self.st, &mut *self.w);
        let table = self.gpu.table.clone();
        self.gpu.locked(|g, l| service_pass(g, l, st, w, &table))
    }
}

fn pending(id: u32, inst: u64, addr: u64, access: u32) -> Pending {
    Pending {
        id,
        inst,
        addr,
        access,
        client: 0x10,
        gpc: 0,
        stale: false,
    }
}

const KNOWN: u64 = 0x5_ff30_0000;
const UNKNOWN: u64 = 0x5_ff31_0000;
const PDB: u64 = 0x1_2345_6000;

#[test]
fn nothing_pending_pushes_nothing() {
    let mut h = Harness::new(64, vec![entry(KNOWN, PDB)]);
    let p = h.pass();
    assert!(!p.pending);
    assert!(h.gpu.pushes.is_empty());
    assert_eq!(h.gpu.ctrl & PRF_FILTER_MASK, PRF_FILTER_SEND_ALL);
}

/// An instance no retained channel has: its instance is cancelled globally on the SW subchannel
/// (uvm_gpu_replayable_faults.c:1083-1088) and the buffer flushed with a replay START (:1106-1114).
#[test]
fn an_unknown_instance_is_cancelled_globally() {
    let mut h = Harness::new(64, vec![entry(KNOWN, PDB)]);
    h.gpu.fault(pending(1, UNKNOWN, 0x7f00_0000_1000, WRITE), 0);
    let p = h.pass();
    assert!(p.pending && p.result.is_ok());
    assert_eq!(
        h.gpu.pushes,
        [
            Push::Global(Phys {
                address: UNKNOWN,
                aperture: PhysAperture::Vid
            }),
            Push::Replay(Replay::Start),
        ]
    );
    assert!(h.gpu.pending.is_empty());
    assert_eq!(h.st.stats.cancels_global, 1);
}

/// A known instance's fault: stock's precise cancel (uvm_gpu_replayable_faults.c:2138-2318): flush and replay, fetch
/// again, `cancel_faults_va` with the VA space's PDB, the fault's address and MMU engine (:426-472), flush and replay;
/// and, since the cancel path's replays do not count, the bottom half's closing replay START (:3098-3101).
#[test]
fn a_known_instance_is_cancelled_by_va_with_its_pdb() {
    let mut h = Harness::new(64, vec![entry(KNOWN, PDB)]);
    h.gpu.fault(pending(1, KNOWN, 0x7f00_0000_1000, WRITE), 0);
    let p = h.pass();
    assert!(p.result.is_ok());
    let pdb = Phys {
        address: PDB,
        aperture: PhysAperture::Sys,
    };
    assert_eq!(
        h.gpu.pushes,
        [
            Push::Replay(Replay::Start),
            Push::Va(pdb, 0x7f00_0000_1000, 64, CancelVaMode::All),
            Push::Replay(Replay::Start),
            Push::Replay(Replay::Start),
        ]
    );
    assert!(h.gpu.pending.is_empty());
    assert_eq!(h.gpu.cancelled.len(), 1);
}

/// A fault whose PTE became valid before the cancel (a stale one) is replayed, not cancelled: only what comes back
/// after the flush's replay is cancelled.
#[test]
fn a_stale_fault_is_replayed_not_cancelled() {
    let mut h = Harness::new(64, vec![entry(KNOWN, PDB)]);
    let mut f = pending(1, KNOWN, 0x7f00_0000_1000, READ);
    f.stale = true;
    h.gpu.fault(f, 0);
    let p = h.pass();
    assert!(p.result.is_ok());
    assert!(h.gpu.cancelled.is_empty());
    assert!(h
        .gpu
        .pushes
        .iter()
        .all(|p| matches!(p, Push::Replay(Replay::Start))));
    assert!(h.gpu.pending.is_empty());
}

/// Prefetch faults are never cancelled: counted as invalid prefetch faults and dropped by the batch's flush and
/// replay (uvm_gpu_replayable_faults.c:1221-1235, 1326-1333).
#[test]
fn a_prefetch_fault_is_never_cancelled() {
    let mut h = Harness::new(64, vec![entry(KNOWN, PDB)]);
    h.gpu
        .fault(pending(1, KNOWN, 0x7f00_0000_1000, PREFETCH), 0);
    let p = h.pass();
    assert!(p.result.is_ok());
    assert_eq!(h.gpu.pushes, [Push::Replay(Replay::Start)]);
    assert!(h.gpu.cancelled.is_empty());
    assert_eq!(h.st.stats.invalid_prefetch, 1);
}

/// An unknown instance whose faults are all prefetches is flushed and replayed, never cancelled (plan S3); with a
/// real fault beside them it is cancelled globally.
#[test]
fn an_unknown_instance_with_prefetch_faults_only_is_not_cancelled() {
    let mut h = Harness::new(64, vec![entry(KNOWN, PDB)]);
    h.gpu
        .fault(pending(1, UNKNOWN, 0x7f00_0000_1000, PREFETCH), 0);
    h.gpu
        .fault(pending(2, UNKNOWN, 0x7f00_0000_2000, PREFETCH), 0);
    assert!(h.pass().result.is_ok());
    assert_eq!(h.gpu.pushes, [Push::Replay(Replay::Start)]);
    assert!(h.gpu.cancelled.is_empty() && h.gpu.pending.is_empty());
    h.gpu
        .fault(pending(3, UNKNOWN, 0x7f00_0000_3000, PREFETCH), 0);
    h.gpu.fault(pending(4, UNKNOWN, 0x7f00_0000_4000, READ), 0);
    assert!(h.pass().result.is_ok());
    assert!(matches!(h.gpu.pushes[1], Push::Global(_)));
}

/// More than 2/3 of `max_batch_size` invalid prefetch faults in a batch set PRF_FILTER to SEND_NONE (the rest of
/// PAGE_FAULT_CTRL kept); a batch more than 1000 ms later sets SEND_ALL again (uvm_gpu_replayable_faults.c:2962-2986,
/// uvm_turing_mmu.c:375-412); before UNREGISTER it is set back too (:223-245).
#[test]
fn many_invalid_prefetches_filter_prefetch_faults_for_a_second() {
    let mut h = Harness::new(256, vec![entry(KNOWN, PDB)]);
    assert_eq!(h.st.max_batch_size, 256);
    for i in 0..171u64 {
        h.gpu.fault(
            pending(i as u32, KNOWN, 0x7f00_0000_0000 + (i << 12), PREFETCH),
            0,
        );
    }
    h.pass();
    // 171 * 3 = 513 > 512
    assert_eq!(h.gpu.ctrl, 0xabcd_0000 | PRF_FILTER_SEND_NONE);
    assert!(!h.st.prefetch_enabled);
    h.gpu.now = 900_000_000;
    h.gpu
        .fault(pending(500, KNOWN, 0x7f00_1000_0000, PREFETCH), 0);
    h.pass();
    assert_eq!(h.gpu.ctrl & PRF_FILTER_MASK, PRF_FILTER_SEND_NONE);
    h.gpu.now = 1_000_000_001;
    h.gpu
        .fault(pending(501, KNOWN, 0x7f00_1000_1000, PREFETCH), 0);
    h.pass();
    assert_eq!(h.gpu.ctrl, 0xabcd_0000 | PRF_FILTER_SEND_ALL);
    // and stop() before UNREGISTER sets SEND_ALL when the filter is on, and returns true on no-op when already enabled
    h.st.prefetch_enabled = false;
    h.gpu.ctrl |= PRF_FILTER_SEND_NONE;
    let st = &mut h.st;
    assert!(h.gpu.locked(|g, l| stop(g, l, st)));
    assert_eq!(h.gpu.ctrl & PRF_FILTER_MASK, PRF_FILTER_SEND_ALL);
    assert!(h.st.prefetch_enabled);
    assert!(h.gpu.locked(|g, l| stop(g, l, &mut h.st)));
    assert!(h.gpu.cancelled.is_empty());
}

#[test]
fn failed_adaptive_prefetch_write_preserves_state_and_retries() {
    let mut h = Harness::new(256, vec![entry(KNOWN, PDB)]);
    // 1. Read succeeds, write fails on disable -> keeps prefetch_enabled = true and counters at 0 so retry works.
    h.gpu.fail_prefetch_write = true;
    for i in 0..171u64 {
        h.gpu.fault(
            pending(i as u32, KNOWN, 0x7f00_0000_0000 + (i << 12), PREFETCH),
            0,
        );
    }
    h.pass();
    assert!(h.st.prefetch_enabled);
    assert_eq!(h.st.stats.prefetch_disables, 0);
    assert_eq!(h.gpu.ctrl & PRF_FILTER_MASK, PRF_FILTER_SEND_ALL);

    // Next pass succeeds once write I/O recovers.
    h.gpu.fail_prefetch_write = false;
    for i in 0..171u64 {
        h.gpu.fault(
            pending(
                200 + i as u32,
                KNOWN,
                0x7f00_0000_0000 + (i << 12),
                PREFETCH,
            ),
            0,
        );
    }
    h.pass();
    assert!(!h.st.prefetch_enabled);
    assert_eq!(h.st.stats.prefetch_disables, 1);
    assert_eq!(h.gpu.ctrl & PRF_FILTER_MASK, PRF_FILTER_SEND_NONE);

    // 2. Read succeeds, write fails on re-enable past 1000 ms -> keeps prefetch_enabled = false so retry works.
    h.gpu.fail_prefetch_write = true;
    h.gpu.now = 1_000_000_001;
    h.gpu
        .fault(pending(500, KNOWN, 0x7f00_1000_0000, PREFETCH), 0);
    h.pass();
    assert!(!h.st.prefetch_enabled);
    assert_eq!(h.st.stats.prefetch_enables, 0);

    // 3. Failed start() on a disabled state does NOT flip prefetch_enabled to true, so stop() still restores SEND_ALL.
    assert!(!h.gpu.locked(|g, l| start(g, l, &mut h.st)));
    assert!(!h.st.prefetch_enabled);

    // 4. Failed stop() (read failure and write failure) returns false and stays retryable; once recovered it restores SEND_ALL.
    h.gpu.fail_prefetch_read = true;
    assert!(!h.gpu.locked(|g, l| stop(g, l, &mut h.st)));
    assert!(!h.st.prefetch_enabled);
    h.gpu.fail_prefetch_read = false;
    assert!(!h.gpu.locked(|g, l| stop(g, l, &mut h.st)));
    assert!(!h.st.prefetch_enabled);
    h.gpu.fail_prefetch_write = false;
    assert!(h.gpu.locked(|g, l| stop(g, l, &mut h.st)));
    assert!(h.st.prefetch_enabled);
    assert_eq!(h.gpu.ctrl & PRF_FILTER_MASK, PRF_FILTER_SEND_ALL);
}

/// A channel's release flushes the buffer under the service lock: every entry skipped, GET written in two steps, a
/// replay START (uvm_gpu_replayable_faults.c:660-677).
#[test]
fn a_buffer_flush_skips_every_entry_and_replays() {
    let mut h = Harness::new(16, vec![entry(KNOWN, PDB)]);
    for i in 0..5 {
        h.gpu
            .report(pending(i, KNOWN, 0x1000 * u64::from(i + 1), READ), 0);
    }
    let (st, w) = (&mut h.st, &mut *h.w);
    h.gpu.locked(|g, l| buffer_flush(g, l, st, w)).unwrap();
    assert_eq!(h.gpu.get, 5);
    assert_eq!(
        h.gpu.get_writes,
        [5, 5 | GET_GETPTR_CORRUPTED_CLEAR | GET_OVERFLOW_CLEAR]
    );
    assert_eq!(h.gpu.pushes, [Push::Replay(Replay::Start)]);
    assert!(h.gpu.mem.iter().all(|e| e[7] >> 31 == 0));
}

/// A full buffer drops faults and sets OVERFLOW; the uTLBs keep them; the servicer's GET writes clear OVERFLOW and its
/// replays bring the dropped faults back, so every fault ends cancelled.
#[test]
fn overflow_recovers_through_the_replays() {
    let mut h = Harness::new(8, vec![entry(KNOWN, PDB)]);
    for i in 0..20u64 {
        h.gpu.fault(
            pending(i as u32, KNOWN, 0x7f00_0000_0000 + (i << 12), WRITE),
            0,
        );
    }
    assert!(h.gpu.overflow && h.gpu.dropped > 0);
    for _ in 0..50 {
        if h.gpu.pending.is_empty() {
            break;
        }
        assert!(h.pass().result.is_ok());
    }
    assert!(h.gpu.pending.is_empty());
    assert_eq!(h.gpu.cancelled.len(), 20);
    assert!(!h.gpu.overflow);
}

/// A push that does not complete ends the pass with its errno, after the closing replay was tried.
#[test]
fn a_failed_push_ends_the_pass() {
    let mut h = Harness::new(64, vec![entry(KNOWN, PDB)]);
    h.gpu.fault(pending(1, UNKNOWN, 0x1000, WRITE), 0);
    h.gpu.fail_pushes = true;
    let p = h.pass();
    assert_eq!(p.result, Err(ServiceError::Push(-110)));
    assert_eq!(h.st.stats.errors, 1);
    assert_eq!(h.gpu.pushes.last(), Some(&Push::Replay(Replay::Start)));
}

/// Pass limits: at most `MAX_BATCHES_PER_SERVICE` batches (uvm_gpu_replayable_faults.c:3001-3004); the rest of the
/// work waits for the next pass (the poller requeues at once while entries were fetched).
#[test]
fn a_pass_takes_at_most_twenty_batches() {
    // Fixed 25-VA-space workload pinned independently of `MAX_BATCHES_PER_SERVICE`:
    // pass 1 must process exactly 20 batches and pass 2 the remaining 5.
    const TOTAL: usize = 25;
    let table: Vec<InstanceEntry> = (0..TOTAL)
        .map(|i| entry(KNOWN + ((i as u64) << 16), PDB + ((i as u64) << 16)))
        .collect();
    let mut h = Harness::new(64, table);
    for i in 0..TOTAL {
        h.gpu.fault(
            pending(
                i as u32 + 1,
                KNOWN + ((i as u64) << 16),
                0x7f00_0000_0000 + ((i as u64) << 12),
                WRITE,
            ),
            0,
        );
    }
    let p1 = h.pass();
    assert!(p1.result.is_ok());
    assert_eq!(p1.batches, 20);
    assert_eq!(h.gpu.cancelled.len(), 20);
    assert_eq!(h.gpu.pending.len(), 5);

    let p2 = h.pass();
    assert!(p2.result.is_ok());
    assert_eq!(p2.batches, 5);
    assert_eq!(h.gpu.cancelled.len(), TOTAL);
    assert!(h.gpu.pending.is_empty());
}

// ---- the servicer fuzz ----

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// Random faults on known and unknown instances, real, stale and prefetch, with late VALID bits, an overflowing ring
/// and duplicates on shared pages, serviced pass by pass over the model. Invariants after every pass and at the end:
/// - every pass that found faults pending pushed at least one replay START;
/// - an unknown instance is only ever cancelled globally, a known one only by VA with its own PDB;
/// - no cancel ever names a page that only prefetch or stale faults touched;
/// - every real fault ends cancelled (none is lost or replayed forever) and nothing stays pending;
/// - every GET write that clears OVERFLOW / GETPTR_CORRUPTED follows a write of the same index alone;
/// - every call ran under the service lock and the only lock taken under it is the producer (the poller never takes
///   the RM API node's lock, `nv_rs_uvm_lock` or a worker request: `ServiceIo` has no way to, and `Gpu::check_service`
///   fails on any other holder).
#[test]
fn fuzz_servicer_over_a_fake_ring_and_instance_table() {
    let (mut globals, mut vas, mut prefetches, mut drops, mut stale_seen) =
        (0u64, 0u64, 0u64, 0u32, 0u32);
    for seed in 1..=64u64 {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ seed.wrapping_mul(0x2545_f491_4f6c_dd1d));
        let size = [8u32, 16, 64, 256][(seed % 4) as usize];
        let insts: Vec<u64> = (0..4).map(|i| 0x4_0000_0000 + (i << 16)).collect();
        let known = [true, true, true, false];
        let pdbs = [0x10_0000u64, 0x20_0000, 0x10_0000, 0];
        let table: Vec<InstanceEntry> = (0..4)
            .filter(|&i| known[i])
            .map(|i| entry(insts[i], pdbs[i]))
            .collect();
        let mut h = Harness::new(size, table);
        // pages by class, disjoint: real faults, stale faults, prefetch faults
        let real_page = |i: u64| 0x7f00_0000_0000 + ((i % 64) << 12);
        let stale_page = |i: u64| 0x7f10_0000_0000 + ((i % 64) << 12);
        let pf_page = |i: u64| 0x7f20_0000_0000 + ((i % 64) << 12);
        let mut id = 0u32;
        let mut real = Vec::new();
        for _round in 0..40 {
            for _ in 0..rng.below(12) {
                id += 1;
                let i = rng.below(4) as usize;
                let kind = rng.below(10);
                let mut p = pending(id, insts[i], real_page(rng.below(200)), WRITE);
                p.client = [0x10, 0x00, 0x01, 0x02][rng.below(4) as usize];
                p.gpc = rng.below(3) as u32;
                if kind < 3 {
                    p.addr = pf_page(rng.below(200));
                    p.access = PREFETCH;
                } else if kind < 5 {
                    p.addr = stale_page(rng.below(200));
                    p.access = [READ, WRITE][rng.below(2) as usize];
                    p.stale = true;
                } else {
                    p.access = [READ, WRITE][rng.below(2) as usize];
                    real.push(p);
                }
                let late = if rng.below(5) == 0 {
                    1 + rng.below(4) as u32
                } else {
                    0
                };
                h.gpu.fault(p, late);
            }
            let before = h.gpu.pushes.len();
            let pass = h.pass();
            assert!(pass.result.is_ok(), "seed {seed}: {:?}", pass.result);
            let pushed = &h.gpu.pushes[before..];
            if pass.pending {
                assert!(
                    pushed.contains(&Push::Replay(Replay::Start)),
                    "seed {seed}: a pass without a replay"
                );
            } else {
                assert!(pushed.is_empty());
            }
        }
        for _ in 0..200 {
            if h.gpu.pending.is_empty() && h.gpu.get == h.gpu.put {
                break;
            }
            assert!(h.pass().result.is_ok());
        }
        assert!(h.gpu.pending.is_empty(), "seed {seed}: faults left");
        for &(p, how) in &h.gpu.cancelled {
            // a global cancel ends every fault its instance has pending (the hardware's effect); a VA cancel names a
            // page, and prefetch and stale faults have pages of their own
            if let Cancel::Va(_) = how {
                assert_ne!(
                    p.access, PREFETCH,
                    "seed {seed}: a prefetch fault cancelled"
                );
                assert!(!p.stale, "seed {seed}: a stale fault cancelled");
            }
            match (h.gpu.pdb_of(p.inst), how) {
                (Some(pdb), Cancel::Va(c)) => assert_eq!(pdb, c),
                (None, Cancel::Global(_)) => {}
                other => panic!("seed {seed}: {other:?} for {p:?}"),
            }
        }
        let cancelled: BTreeSet<u32> = h.gpu.cancelled.iter().map(|(p, _)| p.id).collect();
        for p in &real {
            assert!(
                cancelled.contains(&p.id),
                "seed {seed}: real fault {p:?} not cancelled"
            );
        }
        for push in &h.gpu.pushes {
            if let Push::Va(pdb, addr, engine, mode) = *push {
                assert!((0x7f00_0000_0000..0x7f10_0000_0000).contains(&addr));
                assert!(pdbs.contains(&pdb.address));
                assert_eq!((engine, mode), (64, CancelVaMode::All));
            }
        }
        for (k, raw) in h.gpu.get_writes.iter().enumerate() {
            if raw & (GET_OVERFLOW_CLEAR | GET_GETPTR_CORRUPTED_CLEAR) != 0 {
                assert!(k > 0 && h.gpu.get_writes[k - 1] == raw & PTR_MASK);
            }
        }
        assert_eq!(
            h.gpu.taken.iter().copied().collect::<Vec<u8>>(),
            [Lock::Producer as u8]
        );
        globals += h.st.stats.cancels_global;
        vas += h.st.stats.cancels_va;
        prefetches += h.st.stats.invalid_prefetch;
        drops += h.gpu.dropped;
        stale_seen += u32::from(h.gpu.pushes.len() > h.gpu.cancelled.len());
    }
    // the fuzz reached every path: global and VA cancels, invalid prefetches, an overflowing buffer
    assert!(globals > 0 && vas > 0 && prefetches > 0 && drops > 0 && stale_seen > 0);
}

/// The decode the servicer relies on: the model's packets parse back to the instance, address, VEID 0 and access it
/// wrote (the full decode is tested in `r620_faults_tests`).
#[test]
fn the_model_packets_decode() {
    let mut p = pending(7, KNOWN, 0x7f00_0000_3000, PREFETCH);
    p.client = 0x01;
    p.gpc = 2;
    let f = decode(&p.packet(), &CTX);
    assert_eq!(
        (f.inst_ptr, f.fault_address, f.ve_id, f.mmu_engine_id),
        (KNOWN, 0x7f00_0000_3000, 0, 64)
    );
    assert_eq!(f.access, rf::Access::Prefetch);
    assert_eq!(f.utlb_id, 2 * 13 + 2);
    assert_eq!(ENTRY_BYTES, 32);
}

/// AD102's GR litter values (12 GPCs, 6 TPCs per GPC) give the Ada HAL's 13 uTLBs per GPC and 156 in all
/// (uvm_ada.c:35-37, uvm_ada_fault_buffer.h:77-82); unknown or oversized counts give no uTLB split.
#[test]
fn the_decode_context_follows_the_ada_hal() {
    assert_eq!(decode_ctx(12, 6, 48), CTX);
    assert_eq!(decode_ctx(12, 6, 57).cpu_va_bits, 57);
    assert_eq!(decode_ctx(12, 6, 0).cpu_va_bits, 48);
    for (g, t) in [(0, 6), (12, 0), (40, 6), (u32::MAX, u32::MAX)] {
        let c = decode_ctx(g, t, 48);
        assert_eq!((c.utlb_per_gpc, c.utlb_count), (0, 0), "{g} {t}");
    }
    assert_eq!(ServiceState::EMPTY.ring.max_faults, 0);
    assert_eq!(ServiceState::new(4096, CTX).max_batch_size, 256);
    assert_eq!(ServiceState::new(64, CTX).max_batch_size, 64);
}

// ---- mode 3 (managed plan S4a): servicing into the owner's managed blocks ----

/// A mode-3 harness: `managed` lists each tree's (PDB) live managed blocks.
fn harness3(size: u32, table: Vec<InstanceEntry>, managed: Vec<(u64, BTreeSet<u64>)>) -> Harness {
    let mut h = Harness::new(size, table);
    h.st.servicing = true;
    h.gpu.managed = managed;
    h
}

const PDB_B: u64 = 0x2_3456_7000;
const INST_B: u64 = 0x5_ff32_0000;
const BLOCK: u64 = 0x7f00_0020_0000;

fn blocks(windows: &[u64]) -> BTreeSet<u64> {
    windows.iter().copied().collect()
}

#[test]
fn a_fault_in_an_own_managed_block_is_mapped_invalidated_and_replayed() {
    let mut h = harness3(64, vec![entry(KNOWN, PDB)], vec![(PDB, blocks(&[BLOCK]))]);
    h.gpu.fault(pending(1, KNOWN, BLOCK + 0x3000, WRITE), 0);
    h.gpu.fault(pending(2, KNOWN, BLOCK + 0x3000, READ), 0);
    h.gpu.fault(pending(3, KNOWN, BLOCK + 0x1f_f000, READ), 0);
    let p = h.pass();
    assert!(p.result.is_ok());
    assert!(h.gpu.cancelled.is_empty(), "{:?}", h.gpu.cancelled);
    assert!(h.gpu.pending.is_empty());
    // one invalidate for the block (the duplicate and the second page found it mapped), before the replay
    let inval = h.gpu.pushes.iter().position(|p| *p == Push::Inval(PDB));
    let replay = h
        .gpu
        .pushes
        .iter()
        .position(|p| *p == Push::Replay(Replay::Start));
    assert!(inval.is_some() && replay.is_some() && inval < replay);
    assert_eq!(
        h.gpu
            .pushes
            .iter()
            .filter(|p| matches!(p, Push::Inval(_)))
            .count(),
        1
    );
    assert!(h.st.stats.serviced >= 2);
    assert!(h.gpu.mapped.contains(&(PDB, BLOCK)));
}

#[test]
fn another_process_s_block_at_the_same_va_is_never_mapped_into_this_tree() {
    // process A (PDB) has the block; process B (PDB_B) faults at the same VA without one
    let mut h = harness3(
        64,
        vec![entry(KNOWN, PDB), entry(INST_B, PDB_B)],
        vec![(PDB, blocks(&[BLOCK])), (PDB_B, blocks(&[]))],
    );
    h.gpu.fault(pending(1, INST_B, BLOCK + 0x5000, WRITE), 0);
    let p = h.pass();
    assert!(p.result.is_ok());
    assert!(!h.gpu.mapped.iter().any(|(pdb, _)| *pdb == PDB_B));
    assert!(!h.gpu.mapped.contains(&(PDB, BLOCK)));
    assert_eq!(h.gpu.cancelled.len(), 1);
    assert_eq!(h.gpu.cancelled[0].1, Cancel::Va(PDB_B));
}

#[test]
fn a_tree_destroyed_mid_pass_gives_a_cancel_not_a_mapping() {
    let mut h = harness3(
        64,
        vec![entry(KNOWN, PDB), entry(INST_B, PDB_B)],
        vec![(PDB, blocks(&[BLOCK])), (PDB_B, blocks(&[BLOCK]))],
    );
    // the first service maps one tree's block; the other tree goes right before the second service
    h.gpu.fault(pending(1, INST_B, BLOCK + 0x1000, WRITE), 0);
    h.gpu.fault(pending(2, KNOWN, BLOCK + 0x1000, WRITE), 0);
    // the batch is sorted by PDB: PDB (0x1_2345_6000) comes before PDB_B, so PDB's fault is the first service
    h.gpu.destroy_at = Some((2, PDB_B));
    let p = h.pass();
    assert!(p.result.is_ok());
    // the block service found the tree gone (`Serviced::Gone`; once more in the precise cancel's second service): the
    // replayable servicer cancels it as before
    assert!(h.gpu.gone >= 1);
    assert_eq!(h.st.stats.not_managed, u64::from(h.gpu.gone));
    assert!(h.gpu.mapped.contains(&(PDB, BLOCK)));
    assert!(!h.gpu.mapped.iter().any(|(pdb, _)| *pdb == PDB_B));
    assert!(h
        .gpu
        .cancelled
        .iter()
        .any(|(p, how)| p.id == 1 && *how == Cancel::Va(PDB_B)));
    assert!(!h.gpu.cancelled.iter().any(|(p, _)| p.id == 2));
}

#[test]
fn a_failed_invalidate_ends_the_pass_with_the_push_error() {
    let mut h = harness3(64, vec![entry(KNOWN, PDB)], vec![(PDB, blocks(&[BLOCK]))]);
    h.gpu.fail_invalidate = true;
    h.gpu.fault(pending(1, KNOWN, BLOCK, WRITE), 0);
    let p = h.pass();
    assert_eq!(p.result, Err(ServiceError::Push(-110)));
    assert!(h.gpu.cancelled.is_empty());
    assert!(!h.gpu.mapped.contains(&(PDB, BLOCK)));
    assert!(
        !h.gpu.pending.is_empty(),
        "closing replay must not resolve a mapping whose invalidate failed"
    );
}

#[test]
fn a_prefetch_in_a_managed_block_is_mapped_and_outside_one_never_cancelled() {
    let mut h = harness3(64, vec![entry(KNOWN, PDB)], vec![(PDB, blocks(&[BLOCK]))]);
    h.gpu.fault(pending(1, KNOWN, BLOCK + 0x8000, PREFETCH), 0);
    h.gpu
        .fault(pending(2, KNOWN, 0x7f30_0000_0000, PREFETCH), 0);
    assert!(h.pass().result.is_ok());
    assert!(h.gpu.mapped.contains(&(PDB, BLOCK)));
    assert!(h.gpu.cancelled.is_empty());
    assert_eq!(h.st.stats.invalid_prefetch, 1);
}

/// The servicer fuzz the plan asks for: a fake ring and instance table, several processes' trees with managed blocks
/// at overlapping VAs, stale and prefetch faults, trees destroyed mid-pass. Every own-range fault is mapped and never
/// cancelled (unless its tree went), every other real fault is cancelled, every pass that found faults ends in a
/// replay, nothing but `managed_sem` for reading, a block, the page-tree lock and the producer is ever taken under the
/// service lock (the model asserts their order; no RPC, no worker, no `nv_rs_uvm_lock` can be), and nothing is mapped
/// into another process's tree.
#[test]
fn fuzz_mode3_servicer_maps_own_blocks_and_cancels_the_rest() {
    let (mut serviced, mut cancels, mut destroyed) = (0u64, 0u64, 0u32);
    for seed in 1..=64u64 {
        let mut rng = Rng(0x51ed_270b_1a2c_3e4f ^ seed.wrapping_mul(0x2545_f491_4f6c_dd1d));
        let size = [16u32, 64, 256][(seed % 3) as usize];
        let insts: Vec<u64> = (0..4).map(|i| 0x4_0000_0000 + (i << 16)).collect();
        let pdbs = [0x10_0000u64, 0x20_0000, 0x30_0000, 0x10_0000];
        let table: Vec<InstanceEntry> = (0..4).map(|i| entry(insts[i], pdbs[i])).collect();
        let base = 0x7f00_0000_0000u64;
        // each tree owns a random half of 8 blocks at the same VAs (processes at one VA)
        let managed: Vec<(u64, BTreeSet<u64>)> = pdbs[..3]
            .iter()
            .map(|&pdb| {
                (
                    pdb,
                    (0..8u64)
                        .filter(|_| rng.below(2) == 0)
                        .map(|b| base + b * WINDOW)
                        .collect(),
                )
            })
            .collect();
        let owned = |pdb: u64, addr: u64| {
            managed
                .iter()
                .any(|(p, bl)| *p == pdb && bl.contains(&(addr & !(WINDOW - 1))))
        };
        let mut h = harness3(size, table, managed.clone());
        if seed % 4 == 0 {
            h.gpu.destroy_at = Some((1 + rng.below(6) as u32, pdbs[(seed % 3) as usize]));
        }
        let mut id = 0u32;
        let mut own = Vec::new();
        let mut foreign = Vec::new();
        for _round in 0..30 {
            for _ in 0..rng.below(10) {
                id += 1;
                let i = rng.below(4) as usize;
                let addr = base + rng.below(8) * WINDOW + (rng.below(512) << 12);
                let mut p = pending(id, insts[i], addr, [READ, WRITE][rng.below(2) as usize]);
                p.client = [0x10, 0x00, 0x01, 0x02][rng.below(4) as usize];
                p.gpc = rng.below(3) as u32;
                match rng.below(10) {
                    0..=1 => p.access = PREFETCH,
                    2 => {
                        p.addr = 0x7f80_0000_0000 + (rng.below(64) << 12);
                        p.stale = true;
                    }
                    _ => {
                        if owned(pdbs[i], p.addr) {
                            own.push(p);
                        } else {
                            foreign.push(p);
                        }
                    }
                }
                let late = if rng.below(6) == 0 {
                    1 + rng.below(3) as u32
                } else {
                    0
                };
                h.gpu.fault(p, late);
            }
            let before = h.gpu.pushes.len();
            let pass = h.pass();
            assert!(pass.result.is_ok(), "seed {seed}: {:?}", pass.result);
            if pass.pending {
                assert!(
                    h.gpu.pushes[before..].contains(&Push::Replay(Replay::Start)),
                    "seed {seed}: a pass without a replay"
                );
            }
        }
        for _ in 0..200 {
            if h.gpu.pending.is_empty() && h.gpu.get == h.gpu.put {
                break;
            }
            assert!(h.pass().result.is_ok());
        }
        assert!(h.gpu.pending.is_empty(), "seed {seed}: faults left");
        let gone = h
            .gpu
            .destroy_at
            .filter(|(n, _)| *n <= h.gpu.service_calls)
            .map(|(_, pdb)| pdb);
        let cancelled: BTreeSet<u32> = h.gpu.cancelled.iter().map(|(p, _)| p.id).collect();
        for p in &own {
            let pdb = h.gpu.pdb_of(p.inst).unwrap();
            if Some(pdb) != gone {
                assert!(
                    !cancelled.contains(&p.id),
                    "seed {seed}: own fault {p:?} cancelled"
                );
            }
        }
        for p in &foreign {
            assert!(
                cancelled.contains(&p.id),
                "seed {seed}: foreign fault {p:?} not cancelled"
            );
        }
        for &(pdb, window) in &h.gpu.mapped {
            assert!(
                owned(pdb, window),
                "seed {seed}: block {window:#x} mapped into {pdb:#x}"
            );
        }
        for &(p, how) in &h.gpu.cancelled {
            if let Cancel::Va(_) = how {
                assert_ne!(p.access, PREFETCH, "seed {seed}: a prefetch cancelled");
                assert!(!p.stale, "seed {seed}: a stale fault cancelled");
            }
        }
        for l in &h.gpu.taken {
            assert!(
                [
                    Lock::Producer as u8,
                    Lock::ManagedRead as u8,
                    Lock::Block as u8,
                    Lock::Pt as u8
                ]
                .contains(l),
                "seed {seed}: lock {l} taken"
            );
        }
        serviced += h.st.stats.serviced;
        cancels += h.st.stats.cancels_va;
        destroyed += u32::from(gone.is_some());
    }
    assert!(serviced > 0 && cancels > 0 && destroyed > 0);
}

// ---- block-coalesced servicing (`service_batch` -> `ServiceIo::service_fault_block`) ----

#[test]
fn block_coalesce_all_mapped_groups_window_counts_duplicates_and_avoids_per_fault() {
    let block2 = BLOCK + WINDOW;
    let mut h = harness3(
        64,
        vec![entry(KNOWN, PDB)],
        vec![(PDB, blocks(&[BLOCK, block2]))],
    );
    h.gpu.block_coalesce = true;

    // 4 faults in `BLOCK`: two distinct pages (3 and 511), interleaved and on distinct GPC uTLBs (`client = 0x00`,
    // `gpc = 0` vs `1`) so `fetch`'s `try_merge` keeps all 4 as distinct ordered entries in `service_batch`,
    // exercising `is_duplicate(j)` + `access_mask` OR-ing across Write, Read, and Prefetch.
    // 2 faults in `block2`: pages 0 and 16.
    let mut f1 = pending(1, KNOWN, BLOCK + 0x3000, WRITE);
    f1.client = 0x00;
    f1.gpc = 0;
    let mut f2 = pending(2, KNOWN, BLOCK + 0x1f_f000, READ);
    f2.client = 0x00;
    f2.gpc = 0;
    let mut f3 = pending(3, KNOWN, BLOCK + 0x3000, READ);
    f3.client = 0x00;
    f3.gpc = 1;
    let mut f4 = pending(4, KNOWN, BLOCK + 0x1f_f000, PREFETCH);
    f4.client = 0x00;
    f4.gpc = 1;
    h.gpu.fault(f1, 0);
    h.gpu.fault(f2, 0);
    h.gpu.fault(f3, 0);
    h.gpu.fault(f4, 0);
    h.gpu.fault(pending(5, KNOWN, block2, WRITE), 0);
    h.gpu.fault(pending(6, KNOWN, block2 + 0x1_0000, READ), 0);

    let rp_init = h.gpu.read_put_calls;
    let p = h.pass();
    assert!(p.result.is_ok());
    assert!(h.gpu.cancelled.is_empty());
    assert!(h.gpu.pending.is_empty());
    // Per-fault `service_fault` was NEVER called: both windows succeeded via `service_fault_block`.
    assert_eq!(h.gpu.service_calls, 0);
    assert_eq!(h.gpu.block_calls.len(), 2);

    let mut want_mask0 = BlockPageMask::empty();
    want_mask0.set(3);
    want_mask0.set(511);
    let want_acc0 = fault_access_mask(rf::Access::Write)
        | fault_access_mask(rf::Access::Read)
        | fault_access_mask(rf::Access::Prefetch);
    assert_eq!(h.gpu.block_calls[0], (PDB, BLOCK, want_mask0, want_acc0));

    let mut want_mask1 = BlockPageMask::empty();
    want_mask1.set(0);
    want_mask1.set(16);
    let want_acc1 = fault_access_mask(rf::Access::Write) | fault_access_mask(rf::Access::Read);
    assert_eq!(h.gpu.block_calls[1], (PDB, block2, want_mask1, want_acc1));

    // All 6 ordered faults counted as serviced, while the 2 cross-uTLB duplicates were suppressed from
    // `Event::Serviced` (4 unique pages). With 2/6 (33% <= 50%) duplicates, flush used `CachedPut` (2 read_put calls:
    // pending + next-iteration empty check; flush skipped reading PUT).
    assert_eq!(h.st.stats.serviced, 6);
    assert_eq!(
        h.gpu.serviced_events,
        vec![
            (PDB, BLOCK + 0x3000),
            (PDB, BLOCK + 0x1f_f000),
            (PDB, block2),
            (PDB, block2 + 0x1_0000),
        ]
    );
    let rp_before = h.gpu.read_put_calls;
    assert_eq!(
        rp_before - rp_init,
        2,
        "low duplicate ratio in AllMapped must use FlushMode::CachedPut"
    );

    // Now inject 4 cross-uTLB faults on the same page (3/4 = 75% > REPLAY_UPDATE_PUT_RATIO=50%):
    // verifies `count_duplicates` inside `BlockServiced::AllMapped` triggers `FlushMode::UpdatePut`
    // (3 read_put calls: pending + UpdatePut flush + next-iteration empty check) and emits only 1 `Event::Serviced`.
    h.gpu.serviced_events.clear();
    let page_dup = BLOCK + 0x5000;
    for gpc in 0..4u32 {
        let mut f = pending(10 + gpc, KNOWN, page_dup, READ);
        f.client = 0x00;
        f.gpc = gpc;
        h.gpu.fault(f, 0);
    }
    let p2 = h.pass();
    assert!(p2.result.is_ok());
    assert_eq!(h.gpu.service_calls, 0);
    assert_eq!(h.gpu.serviced_events, vec![(PDB, page_dup)]);
    assert_eq!(
        h.gpu.read_put_calls - rp_before,
        3,
        "high duplicate ratio in AllMapped must trigger FlushMode::UpdatePut"
    );
}

#[test]
fn block_coalesce_fallback_per_fault_preserves_mixed_valid_and_invalid_window() {
    let mut h = harness3(64, vec![entry(KNOWN, PDB)], vec![(PDB, blocks(&[BLOCK]))]);
    h.gpu.block_coalesce = true;
    // Only pages 64..128 are live (e.g. head/tail munmap inside a 2 MiB window).
    let mut live = BlockPageMask::empty();
    for page in 64..128 {
        live.set(page);
    }
    h.gpu.block_live_masks.push((PDB, BLOCK, live));

    // Faults on live pages (64, 100) AND invalid pages (2 real, 200 prefetch) in the same 2 MiB window.
    h.gpu.fault(pending(1, KNOWN, BLOCK + (2 << 12), WRITE), 0);
    h.gpu.fault(pending(2, KNOWN, BLOCK + (64 << 12), WRITE), 0);
    h.gpu.fault(pending(3, KNOWN, BLOCK + (100 << 12), READ), 0);
    h.gpu
        .fault(pending(4, KNOWN, BLOCK + (200 << 12), PREFETCH), 0);

    let p = h.pass();
    assert!(p.result.is_ok());
    assert!(h.gpu.pending.is_empty());
    // First batch offered the mixed mask to `service_fault_block`, which fell back to per-fault `service_fault`.
    assert!(!h.gpu.block_calls.is_empty());
    assert!(h.gpu.service_calls >= 4);
    assert!(h.gpu.mapped.contains(&(PDB, BLOCK)));
    // Only the invalid real fault (id=1) is cancelled; live faults (2, 3) are serviced and invalid prefetch (4) dropped.
    assert_eq!(h.gpu.cancelled.len(), 1);
    assert_eq!(h.gpu.cancelled[0].0.id, 1);
    assert_eq!(h.gpu.cancelled[0].1, Cancel::Va(PDB));
    assert_eq!(h.st.stats.invalid_prefetch, 1);
    assert!(h.st.stats.serviced >= 2);
}

#[test]
fn block_coalesce_gone_cancels_all_faults_in_window_without_per_fault() {
    let mut h = harness3(
        64,
        vec![entry(KNOWN, PDB), entry(INST_B, PDB_B)],
        vec![(PDB, blocks(&[BLOCK]))], // PDB_B is gone/detached
    );
    h.gpu.block_coalesce = true;

    h.gpu.fault(pending(1, INST_B, BLOCK + 0x1000, WRITE), 0);
    h.gpu.fault(pending(2, INST_B, BLOCK + 0x2000, READ), 0);
    h.gpu.fault(pending(3, KNOWN, BLOCK + 0x1000, WRITE), 0);

    let p = h.pass();
    assert!(p.result.is_ok());
    assert!(h.gpu.pending.is_empty());
    // In `service_batch`, `PDB_B`'s two faults were handled in a single `service_fault_block` call returning
    // `Gone` (no fallback to per-fault during `service_batch`); then precise cancel (`cancel_precise_body`)
    // re-fetched the two surviving faults on `PDB_B` and re-checked them via `try_service` (2 calls) before VA cancel.
    assert_eq!(h.gpu.block_calls.len(), 2);
    assert_eq!(h.gpu.block_calls[0].0, PDB);
    assert_eq!(h.gpu.block_calls[1].0, PDB_B);
    assert_eq!(h.gpu.service_calls, 2);
    assert_eq!(h.gpu.gone, 3);
    // Both faults on PDB_B counted as not_managed in `service_batch` (+2 in precise cancel) and cancelled by VA;
    // PDB's fault mapped and replayed.
    assert_eq!(h.st.stats.not_managed, 4);
    assert!(h.gpu.mapped.contains(&(PDB, BLOCK)));
    let cancelled_ids: BTreeSet<u32> = h.gpu.cancelled.iter().map(|(f, _)| f.id).collect();
    assert_eq!(cancelled_ids, BTreeSet::from([1, 2]));
}

#[test]
fn block_coalesce_failed_ends_pass_with_push_error() {
    let mut h = harness3(64, vec![entry(KNOWN, PDB)], vec![(PDB, blocks(&[BLOCK]))]);
    h.gpu.block_coalesce = true;
    h.gpu.fail_invalidate = true;

    h.gpu.fault(pending(1, KNOWN, BLOCK, WRITE), 0);
    h.gpu.fault(pending(2, KNOWN, BLOCK + 0x4000, WRITE), 0);

    let p = h.pass();
    assert_eq!(p.result, Err(ServiceError::Push(-110)));
    assert_eq!(h.gpu.block_calls.len(), 1);
    assert_eq!(h.gpu.service_calls, 0);
    assert!(h.gpu.cancelled.is_empty());
    assert!(!h.gpu.mapped.contains(&(PDB, BLOCK)));
    assert!(
        !h.gpu.pending.is_empty(),
        "closing replay must not resolve a coalesced mapping whose invalidate failed"
    );
}

#[test]
fn preprocess_does_not_reuse_hub_pdb_for_gpc_subcontext_fault_on_same_instance() {
    // Subcontext 3 channel (PDB_B) at KNOWN and sibling subcontext 0 channel (PDB) in the same TSG.
    // A HUB packet (client_type=Hub, client=0x20, VEID 0) resolves to the channel's own PDB_B, whereas
    // a GPC packet (client_type=Gpc, client=0x00, VEID 0) resolves via subcontext 0 to PDB.
    let mut ch_sub3 = entry(KNOWN, PDB_B);
    ch_sub3.tsg_id = 42;
    ch_sub3.in_subctx = true;
    ch_sub3.subctx_id = 3;
    ch_sub3.tsg_max_subctx = 4;

    let mut ch_sub0 = entry(INST_B, PDB);
    ch_sub0.tsg_id = 42;
    ch_sub0.in_subctx = true;
    ch_sub0.subctx_id = 0;
    ch_sub0.tsg_max_subctx = 4;

    let mut h = harness3(
        64,
        vec![ch_sub3, ch_sub0],
        vec![(PDB, blocks(&[BLOCK])), (PDB_B, blocks(&[BLOCK + WINDOW]))],
    );
    // HUB fault on KNOWN -> must resolve to PDB_B (owns BLOCK + WINDOW, NOT BLOCK).
    let mut hub_pkt = pending(1, KNOWN, BLOCK + WINDOW + 0x1000, WRITE);
    hub_pkt.client = 0x20;
    // Emit raw HUB packet (client_type bit 20 = 1 = Hub) and GPC packet (client_type bit 20 = 0 = Gpc)
    // on the same instance KNOWN with VEID 0.
    let mut hub_raw = hub_pkt.packet();
    hub_raw[7] |= 1 << 20; // Hub client_type (CLIENT_TYPE_HUB)
    h.gpu.mem[h.gpu.put as usize] = hub_raw;
    h.gpu.put = (h.gpu.put + 1) % h.gpu.size;
    let mut gpc_pkt = pending(2, KNOWN, BLOCK + 0x2000, WRITE);
    gpc_pkt.client = 0x00;
    h.gpu.mem[h.gpu.put as usize] = gpc_pkt.packet();
    h.gpu.put = (h.gpu.put + 1) % h.gpu.size;

    let p = h.pass();
    assert!(p.result.is_ok());
    // HUB fault serviced into PDB_B's BLOCK+WINDOW, GPC fault serviced into PDB's BLOCK — neither misattributed!
    assert!(h.gpu.mapped.contains(&(PDB_B, BLOCK + WINDOW)));
    assert!(h.gpu.mapped.contains(&(PDB, BLOCK)));
    assert!(!h.gpu.mapped.contains(&(PDB_B, BLOCK)));
    assert!(!h.gpu.mapped.contains(&(PDB, BLOCK + WINDOW)));
    assert_eq!(h.st.stats.serviced, 2);

    // Same-page overlap: HUB Write and GPC Write at the EXACT SAME VA (`BLOCK + 0x4000`) on the same
    // instance and VEID 0 must NOT coalesce into one another during fetch, so BOTH PDB_B and PDB get mapped!
    let mut h2 = harness3(
        64,
        vec![ch_sub3, ch_sub0],
        vec![(PDB, blocks(&[BLOCK])), (PDB_B, blocks(&[BLOCK]))],
    );
    let mut hub_same = pending(3, KNOWN, BLOCK + 0x4000, WRITE);
    hub_same.client = 0x20;
    let mut hub_same_raw = hub_same.packet();
    hub_same_raw[7] |= 1 << 20;
    h2.gpu.mem[h2.gpu.put as usize] = hub_same_raw;
    h2.gpu.put = (h2.gpu.put + 1) % h2.gpu.size;
    let mut gpc_same = pending(4, KNOWN, BLOCK + 0x4000, WRITE);
    gpc_same.client = 0x00;
    h2.gpu.mem[h2.gpu.put as usize] = gpc_same.packet();
    h2.gpu.put = (h2.gpu.put + 1) % h2.gpu.size;

    let p2 = h2.pass();
    assert!(p2.result.is_ok());
    assert!(h2.gpu.mapped.contains(&(PDB_B, BLOCK)));
    assert!(h2.gpu.mapped.contains(&(PDB, BLOCK)));
    assert_eq!(h2.st.stats.serviced, 2);
}

#[test]
fn poller_safe_accepts_only_poller_locks() {
    assert!(poller_safe(&[
        Lock::ManagedRead,
        Lock::Block,
        Lock::Pt,
        Lock::Producer,
        Lock::VramPool,
    ]));
    for l in [
        Lock::ManagedWrite,
        Lock::RmapiNode,
        Lock::Uvm,
        Lock::Worker,
        Lock::Service,
    ] {
        assert!(!poller_safe(&[l]), "{l:?}");
    }
}
