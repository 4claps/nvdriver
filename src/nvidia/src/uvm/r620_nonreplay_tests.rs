//! Tests of `r620_nonreplay` (managed plan S4a): the client shadow fault buffer's layout and queue against vectors the
//! stock code produced (`tools/gen_uvm_nr_queue_vectors.py`: the 620.73.04 `Queue`, `circularQueue*NonManaged_IMPL`,
//! the REGISTER / UNREGISTER parameter types and the CHRAM fields, compiled and run), the geometry, and the service of
//! one fault against a model of the driver, and the kill queue against the instance table (managed S4a fix 1: a
//! VA space torn down mid-pass is ignored, a kill is sent once per channel and never for a channel that left the
//! table or that RM freed).
extern crate std;

use super::r620_faults::{
    Access, Aperture, DecodeCtx, EngineType, Fault, FaultType, InstanceEntry, Lookup,
};
use super::r620_nonreplay::*;
use super::r620_service::{InstanceTable, Serviced, INSTANCE_TABLE_ENTRIES};
use std::boxed::Box;
use std::vec;
use std::vec::Vec;

#[allow(clippy::type_complexity)]
mod vectors {
    include!("r620_nonreplay_vectors.rs");
}

#[test]
fn the_layouts_are_the_stock_headers() {
    assert_eq!(QUEUE_BYTES, vectors::QUEUE_SIZEOF);
    assert_eq!(
        [
            QUEUE_CAPACITY,
            QUEUE_ALLOCATOR,
            QUEUE_DATA,
            QUEUE_MSG_SIZE,
            QUEUE_GET,
            QUEUE_PUT
        ],
        vectors::QUEUE_OFFSETS
    );
    assert_eq!(REGISTER_SHADOW_CMD, vectors::REGISTER_CMD);
    assert_eq!(UNREGISTER_SHADOW_CMD, vectors::UNREGISTER_CMD);
    assert_eq!(SHADOW_MAX_PAGES, vectors::MAX_PAGES);
    assert_eq!(FAULT_BUFFER_NON_REPLAYABLE, vectors::NON_REPLAYABLE);
    assert_eq!(REGISTER_SHADOW_PARAMS, vectors::REGISTER_SIZEOF);
    assert_eq!(
        [
            REGISTER_QUEUE_OFFSET,
            REGISTER_SIZE_OFFSET,
            REGISTER_METADATA_SIZE_OFFSET,
            REGISTER_PTE_OFFSET,
            REGISTER_TYPE_OFFSET,
            REGISTER_SHARED_OFFSET
        ],
        vectors::REGISTER_OFFSETS
    );
    assert_eq!(UNREGISTER_SHADOW_PARAMS, vectors::UNREGISTER_SIZEOF);
    assert_eq!(unregister_params(), [0, 0, 0, 0]);
    // the control table (580.178.04's; the sizes agree with 620's headers above)
    let size = |id: u32| {
        crate::rmapi::control_table::METHODS
            .iter()
            .find(|m| m.id == id)
            .map(|m| m.param_size as usize)
    };
    assert_eq!(size(REGISTER_SHADOW_CMD), Some(REGISTER_SHADOW_PARAMS));
    assert_eq!(size(UNREGISTER_SHADOW_CMD), Some(UNREGISTER_SHADOW_PARAMS));
    assert_eq!(
        size(REPORT_NON_REPLAYABLE_CMD),
        Some(REPORT_NON_REPLAYABLE_PARAMS)
    );
}

#[test]
fn the_chram_clear_is_the_stock_hal_s() {
    assert_eq!(chram_channel(0, 9), vectors::CHRAM_CHANNEL_9);
    assert_eq!(
        chram_channel(0x30_0000, 9),
        0x30_0000 + vectors::CHRAM_CHANNEL_9
    );
    let (mask, value) = clear_faulted(EngineType::Host).unwrap();
    assert_eq!(mask, vectors::PBDMA_FAULTED_MASK);
    assert_eq!(mask >> mask.trailing_zeros(), vectors::PBDMA_FAULTED_TRUE);
    assert_eq!(value, vectors::RESET_PBDMA_FAULTED);
    let (mask, value) = clear_faulted(EngineType::Ce).unwrap();
    assert_eq!(mask, vectors::ENG_FAULTED_MASK);
    assert_eq!(mask >> mask.trailing_zeros(), vectors::ENG_FAULTED_TRUE);
    assert_eq!(value, vectors::RESET_ENG_FAULTED);
    assert_eq!(clear_faulted(EngineType::Graphics), None);
    assert_eq!(
        RUNLIST_INTERNAL_DOORBELL,
        vectors::RUNLIST_INTERNAL_DOORBELL
    );
    for chid in [0u32, 8, 511, 2047, 0xfff, 0x1234] {
        assert_eq!(doorbell_token(chid), chid & vectors::DOORBELL_CHID_MASK);
    }
}

/// The queue header and packets as plain memory, written as the producer (the stock push in the vectors) left them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueueOp {
    Rd64(usize),
    Wr64(usize, u64),
    Packet(u64),
    Fence,
}

struct Mem {
    header: [u64; QUEUE_BYTES / 8],
    packets: Vec<[u32; 8]>,
    fences: u32,
    ops: Vec<QueueOp>,
}

impl Mem {
    fn new(capacity: u32) -> Self {
        Self {
            header: [0xa5a5_a5a5_a5a5_a5a5; QUEUE_BYTES / 8],
            packets: vec![[0; 8]; capacity as usize],
            fences: 0,
            ops: Vec::new(),
        }
    }
}

impl QueueMem for Mem {
    fn rd64(&mut self, offset: usize) -> u64 {
        self.ops.push(QueueOp::Rd64(offset));
        self.header[offset / 8]
    }
    fn wr64(&mut self, offset: usize, value: u64) {
        self.ops.push(QueueOp::Wr64(offset, value));
        self.header[offset / 8] = value;
    }
    fn packet(&mut self, index: u64) -> [u32; 8] {
        self.ops.push(QueueOp::Packet(index));
        self.packets[index as usize]
    }
    fn fence_load(&mut self) {
        self.ops.push(QueueOp::Fence);
        self.fences += 1;
    }
}

#[test]
fn init_writes_what_the_stock_init_writes() {
    let mut m = Mem::new(7);
    queue_init(&mut m, 7);
    let got = [
        m.header[QUEUE_CAPACITY / 8],
        m.header[QUEUE_ALLOCATOR / 8],
        m.header[QUEUE_DATA / 8],
        m.header[QUEUE_MSG_SIZE / 8],
        m.header[QUEUE_GET / 8],
        m.header[QUEUE_PUT / 8],
    ];
    assert_eq!(got, vectors::QUEUE_INIT_7);
}

#[test]
fn pops_follow_the_stock_queue_traces() {
    let mut pops = 0;
    for &(capacity, writes, steps) in vectors::QCASES {
        let mut m = Mem::new(capacity);
        queue_init(&mut m, capacity);
        for (n, s) in steps.iter().enumerate() {
            if s.push != 0 {
                // the producer's copies, then its PUT store (queue.c:203-214)
                for &(index, w) in &writes[s.first as usize..(s.first + s.count) as usize] {
                    m.packets[index as usize] = w;
                }
                assert_eq!(s.count, s.done, "case {capacity} step {n}");
                m.header[QUEUE_PUT / 8] = s.put;
                assert_eq!(
                    pending(&mut m, capacity),
                    if s.get != s.put {
                        PendingState::Pending
                    } else {
                        PendingState::Empty
                    }
                );
                continue;
            }
            let got = pop(&mut m, capacity);
            if s.done == 1 {
                assert_eq!(got, Popped::Packet(s.popped), "case {capacity} step {n}");
                pops += 1;
            } else {
                assert_eq!(got, Popped::Empty, "case {capacity} step {n}");
            }
            assert_eq!(m.header[QUEUE_GET / 8], s.get, "case {capacity} step {n}");
            assert_eq!(m.header[QUEUE_PUT / 8], s.put, "case {capacity} step {n}");
        }
    }
    assert!(pops > 100, "the traces pop {pops} packets");
}

#[test]
fn a_header_nobody_wrote_is_not_trusted() {
    let mut m = Mem::new(4);
    queue_init(&mut m, 4);
    assert_eq!(pending(&mut m, 4), PendingState::Empty);
    m.header[QUEUE_PUT / 8] = 4;
    assert_eq!(pop(&mut m, 4), Popped::Corrupt);
    assert_eq!(pending(&mut m, 4), PendingState::Corrupt);
    queue_init(&mut m, 4);
    m.header[QUEUE_MSG_SIZE / 8] = 64;
    m.header[QUEUE_PUT / 8] = 1;
    assert_eq!(pop(&mut m, 4), Popped::Corrupt);
    assert_eq!(pending(&mut m, 4), PendingState::Corrupt);
    queue_init(&mut m, 4);
    m.header[QUEUE_CAPACITY / 8] = 5;
    assert_eq!(pending(&mut m, 4), PendingState::Corrupt);
    m.header[QUEUE_PUT / 8] = 1;
    assert_eq!(pop(&mut m, 4), Popped::Corrupt);
    // nothing was written back
    assert_eq!(m.header[QUEUE_GET / 8], 0);
}

#[test]
fn nonempty_pop_orders_put_read_fence_packet_fence_get_store() {
    let mut m = Mem::new(4);
    queue_init(&mut m, 4);
    let pkt = [1, 2, 3, 4, 5, 6, 7, 8];
    m.packets[0] = pkt;
    m.header[QUEUE_PUT / 8] = 1;
    m.ops.clear();
    assert_eq!(pop(&mut m, 4), Popped::Packet(pkt));
    // Assert exact operation sequence so neither an early Wr64(QUEUE_GET) nor an un-fenced Packet read can pass.
    assert_eq!(
        m.ops,
        vec![
            QueueOp::Rd64(QUEUE_CAPACITY),
            QueueOp::Rd64(QUEUE_MSG_SIZE),
            QueueOp::Rd64(QUEUE_GET),
            QueueOp::Rd64(QUEUE_PUT),
            QueueOp::Fence,
            QueueOp::Packet(0),
            QueueOp::Fence,
            QueueOp::Wr64(QUEUE_GET, 1),
        ]
    );
    assert_eq!(m.header[QUEUE_GET / 8], 1);
}

#[test]
fn the_geometry_is_cpu_rm_s() {
    // run 052's non-replayable size (0x220c20) with a metadata size of 0: 545 pages, 69729 packets
    let g = ShadowGeometry::new(0x22_0c20, 0).unwrap();
    assert_eq!((g.pages, g.capacity), (545, 0x22_0c20 / 32));
    let g = ShadowGeometry::new(0x1000, 0x20).unwrap();
    assert_eq!(g.pages, 2);
    assert_eq!(ShadowGeometry::new(0, 0x1000), Err(ShadowUnfit::Empty));
    assert_eq!(ShadowGeometry::new(0x10, 0), Err(ShadowUnfit::Empty));
    assert_eq!(
        ShadowGeometry::new(3000 * 0x1000, 1),
        Err(ShadowUnfit::TooManyPages(3001))
    );
    assert!(ShadowGeometry::new(3000 * 0x1000, 0).is_ok());
}

#[test]
fn the_register_parameters_are_the_header_layout() {
    let mut p = vec![0xeeu8; REGISTER_SHADOW_PARAMS];
    let g = ShadowGeometry::new(0x22_0c20, 0x40).unwrap();
    register_header(&mut p, 0x7fff_1234_5000, &g).unwrap();
    for i in 0..g.pages {
        assert!(register_pte(
            &mut p,
            i,
            0x7fff_0000_0000 + u64::from(i) * 0x1000
        ));
    }
    assert!(!register_pte(&mut p, SHADOW_MAX_PAGES, 0));
    let rd64 = |at: usize| u64::from_le_bytes(p[at..at + 8].try_into().unwrap());
    let rd32 = |at: usize| u32::from_le_bytes(p[at..at + 4].try_into().unwrap());
    assert_eq!(rd64(vectors::REGISTER_OFFSETS[0]), 0x7fff_1234_5000);
    assert_eq!(rd32(vectors::REGISTER_OFFSETS[1]), 0x22_0c20);
    assert_eq!(rd32(vectors::REGISTER_OFFSETS[2]), 0x40);
    assert_eq!(rd64(vectors::REGISTER_OFFSETS[3]), 0x7fff_0000_0000);
    assert_eq!(
        rd64(vectors::REGISTER_OFFSETS[3] + 8 * (g.pages as usize - 1)),
        0x7fff_0000_0000 + u64::from(g.pages - 1) * 0x1000
    );
    assert_eq!(rd64(vectors::REGISTER_OFFSETS[3] + 8 * g.pages as usize), 0);
    assert_eq!(rd32(vectors::REGISTER_OFFSETS[4]), vectors::NON_REPLAYABLE);
    assert_eq!(rd64(vectors::REGISTER_OFFSETS[5]), 0);
    assert!(register_header(&mut p[..100], 0, &g).is_none());
}

// ---- one fault's service ----

const CTX: DecodeCtx = DecodeCtx {
    utlb_per_gpc: 13,
    utlb_count: 156,
    cpu_va_bits: 48,
};
const INST: u64 = 0x5_d27e_b000;
const PDB: u64 = 0x1_2345_6000;

/// A CE (client 0x20, HUB) fault on `addr` of the channel at `inst`, of fault type `ty` (2: PTE), access `access`.
fn ce_packet(inst: u64, addr: u64, ty: u32, access: u32, client: u32) -> [u32; 8] {
    [
        (inst as u32 & !0xfff),
        (inst >> 32) as u32,
        addr as u32 & !0xfff,
        (addr >> 32) as u32,
        1,
        0,
        0x0f,
        ty | (client << 8) | (access << 16) | (1 << 20) | (1 << 30) | (1 << 31),
    ]
}

#[derive(Debug, PartialEq, Eq)]
enum Ev {
    Service(u64, u64),
    Clear(u32, EngineType),
    Kill(u32),
}

/// What the driver's block service answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Block {
    Managed,
    NotManaged,
    /// The faulting VA space's tree is detached or gone (`uvm_managed::service_fault` answers `Gone`).
    Gone,
}

/// The driver: its block service, the CHRAM clear, and the kill queue the kernel keeps (`uvm_r620::NrHw`).
struct Driver {
    block: Block,
    clear_ok: bool,
    fail: bool,
    log: Vec<Ev>,
    kq: KillQueue,
}

impl NrIo for Driver {
    fn va_space_attached(&mut self, _pdb: u64) -> bool {
        !matches!(self.block, Block::Gone)
    }
    fn service_fault(&mut self, pdb: u64, f: &Fault) -> Serviced {
        self.log.push(Ev::Service(pdb, f.fault_address));
        if self.fail {
            return Serviced::Failed(-110);
        }
        match self.block {
            Block::Managed => Serviced::Mapped,
            Block::NotManaged => Serviced::NotManaged,
            Block::Gone => Serviced::Gone,
        }
    }
    fn clear_faulted(&mut self, ch: &NrChannel, engine: EngineType) -> Result<(), ClearError> {
        self.log.push(Ev::Clear(ch.chid, engine));
        if self.clear_ok {
            Ok(())
        } else {
            Err(ClearError::NotFaulted)
        }
    }
    fn kill(&mut self, ch: &NrChannel, packet: &[u32; 8]) -> bool {
        self.log.push(Ev::Kill(ch.chid));
        self.kq.push(ch, packet)
    }
}

/// The RM client of the channel `TOKEN` (tokens are `client << 32 | object`).
const CLIENT: u32 = 0xc1d0_0004;
const TOKEN: u64 = (CLIENT as u64) << 32 | 0x5c00_0010;

fn entry(inst: u64, runlist: u32, chid: u32) -> InstanceEntry {
    InstanceEntry {
        aperture: Aperture::Vid,
        inst_ptr: inst,
        runlist,
        tsg_id: 1,
        in_subctx: true,
        subctx_id: 0,
        tsg_max_subctx: 64,
        smc_ve_id_offset: 0,
        va_space: PDB,
        chid,
    }
}

/// One channel entered: ChID 9 on runlist 2, its instance block at `INST`, VA space `PDB`.
fn table() -> Box<InstanceTable> {
    let mut t = Box::<InstanceTable>::default();
    assert!(t.insert(TOKEN, entry(INST, 2, 9), false));
    t
}

fn driver(managed: bool) -> Driver {
    Driver {
        block: if managed {
            Block::Managed
        } else {
            Block::NotManaged
        },
        clear_ok: true,
        fail: false,
        log: Vec::new(),
        kq: KillQueue::EMPTY,
    }
}

#[test]
fn a_managed_ce_fault_is_serviced_then_its_channel_cleared() {
    let mut d = driver(true);
    let mut t = table();
    let expected_gen = t.generation_at(0).unwrap();
    let (f, out) = service_one(
        &mut d,
        &mut t,
        &CTX,
        &ce_packet(INST, 0x7f00_0020_1000, 2, 1, 0x20),
    );
    assert_eq!(f.engine_type, EngineType::Ce);
    assert!(!f.is_replayable);
    let ch = NrChannel {
        chid: 9,
        runlist: 2,
        pdb: PDB,
        token: TOKEN,
        aperture: Aperture::Vid,
        inst_ptr: INST,
        generation: expected_gen,
    };
    assert_eq!(out, NrOutcome::Serviced(ch));
    assert_eq!(
        d.log,
        [
            Ev::Service(PDB, 0x7f00_0020_1000),
            Ev::Clear(9, EngineType::Ce)
        ]
    );
    assert!(d.kq.is_empty());
}

#[test]
fn a_host_fault_clears_the_pbdma_bit() {
    let mut d = driver(true);
    let (_, out) = service_one(
        &mut d,
        &mut table(),
        &CTX,
        &ce_packet(INST, 0x1000, 2, 0, 0x06),
    );
    assert!(matches!(out, NrOutcome::Serviced(_)));
    assert_eq!(d.log[1], Ev::Clear(9, EngineType::Host));
}

#[test]
fn outside_a_managed_block_or_fatal_kills_the_channel() {
    let mut d = driver(false);
    let (_, out) = service_one(
        &mut d,
        &mut table(),
        &CTX,
        &ce_packet(INST, 0x1000, 2, 0, 0x20),
    );
    assert!(matches!(out, NrOutcome::Killed(_)));
    assert_eq!(d.log, [Ev::Service(PDB, 0x1000), Ev::Kill(9)]);
    assert_eq!(d.kq.len(), 1);
    // a fatal type (UNBOUND_INST_BLOCK, 0x4 in hwref/turing/tu102/dev_fault.h:205) is never serviced
    let mut d = driver(true);
    let (_, out) = service_one(
        &mut d,
        &mut table(),
        &CTX,
        &ce_packet(INST, 0x1000, 0x04, 0, 0x20),
    );
    assert!(matches!(out, NrOutcome::Killed(_)));
    assert_eq!(d.log, [Ev::Kill(9)]);
    // a clear that fails kills it too; a failed invalidate kills it and reports the errno
    let mut d = driver(true);
    d.clear_ok = false;
    let (_, out) = service_one(
        &mut d,
        &mut table(),
        &CTX,
        &ce_packet(INST, 0x1000, 2, 0, 0x20),
    );
    assert!(matches!(
        out,
        NrOutcome::ClearFailed(_, ClearError::NotFaulted, KillSchedule::Queued)
    ));
    assert_eq!(d.log.last(), Some(&Ev::Kill(9)));
    let mut d = driver(true);
    d.fail = true;
    let (_, out) = service_one(
        &mut d,
        &mut table(),
        &CTX,
        &ce_packet(INST, 0x1000, 2, 0, 0x20),
    );
    assert!(matches!(
        out,
        NrOutcome::Failed(_, -110, KillSchedule::Queued)
    ));
}

#[test]
fn an_unknown_instance_is_ignored() {
    let mut d = driver(true);
    let (_, out) = service_one(
        &mut d,
        &mut table(),
        &CTX,
        &ce_packet(INST + 0x1000, 0x1000, 2, 0, 0x20),
    );
    assert_eq!(out, NrOutcome::Ignored(Lookup::UnknownInstance));
    assert!(d.log.is_empty());
}

#[test]
fn a_tree_gone_mid_pass_is_ignored_not_killed() {
    // `destroy_gpu_va_space` detached the tree under managed_sem (write) before `tree_destroyed` dropped its channels
    // from the instance table: a poller that looked the channel up and then waited for managed_sem (read) finds the
    // tree gone. Stock ignores the fault (`uvm_gpu_va_space_get` fails, exit_no_channel,
    // uvm_gpu_non_replayable_faults.c:754-768, 826): no clear, no REPORT
    let mut t = table();
    for (ty, client) in [(2, 0x20), (2, 0x06)] {
        let mut d = driver(true);
        d.block = Block::Gone;
        let (_, out) = service_one(
            &mut d,
            &mut t,
            &CTX,
            &ce_packet(INST, 0x1000, ty, 0, client),
        );
        assert_eq!(out, NrOutcome::Ignored(Lookup::VaSpace(PDB)));
        assert_eq!(d.log, [Ev::Service(PDB, 0x1000)]);
        assert!(d.kq.is_empty());
        assert!(!t.killed(0));
    }
    // Fatal / unserviceable fault when VA space is already detached must also be ignored without queuing a kill
    // and without attempting to map.
    let mut d = driver(true);
    d.block = Block::Gone;
    let (_, out) = service_one(
        &mut d,
        &mut t,
        &CTX,
        &ce_packet(INST, 0x1000, 0x04, 0, 0x20),
    );
    assert_eq!(out, NrOutcome::Ignored(Lookup::VaSpace(PDB)));
    assert!(d.log.is_empty());
    assert!(d.kq.is_empty());
    assert!(!t.killed(0));
}

#[test]
fn a_channel_is_killed_once_per_life() {
    // `kill_channel.scheduled` (uvm_gpu_non_replayable_faults.c:583-586): a second fatal packet of the same channel
    // queues nothing, even after the kill work took the first one
    let mut t = table();
    let mut d = driver(false);
    for attempt in 0..3 {
        let (_, out) = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
        if attempt == 0 {
            assert!(matches!(out, NrOutcome::Killed(_)));
        } else {
            assert!(matches!(out, NrOutcome::KillAlreadyScheduled(_)));
        }
        let _ = d.kq.pop_valid(&t, |_| true);
    }
    assert_eq!(d.log.iter().filter(|e| matches!(e, Ev::Kill(_))).count(), 1);
    // a new life of the token (released, then entered again): it may be killed again
    assert!(t.remove(TOKEN).is_some());
    assert!(t.insert(TOKEN, entry(INST, 2, 9), false));
    let (_, out) = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    assert!(matches!(out, NrOutcome::Killed(_)));
    assert_eq!(d.kq.len(), 1);
}

#[test]
fn a_full_kill_queue_does_not_mark_the_channel() {
    // a kill that could not be queued reports KillRejected (never Killed) and leaves the entry unmarked so retry works
    let mut t = table();
    let mut d = driver(false);
    d.kq.len = KILL_QUEUE as u32;
    for (i, k) in d.kq.items.iter_mut().enumerate() {
        k.token = 0x100 + i as u64;
        k.generation = 100 + i as u64;
    }
    let (_, out) = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    assert!(matches!(out, NrOutcome::KillRejected(_)));
    assert_eq!(d.kq.dropped, 1);
    assert!(!t.killed(0));
    // Fallback kill rejection on ClearFailed and Failed preserves the original error alongside KillSchedule::Rejected.
    d.block = Block::Managed;
    d.clear_ok = false;
    let (_, out) = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    assert!(matches!(
        out,
        NrOutcome::ClearFailed(_, ClearError::NotFaulted, KillSchedule::Rejected)
    ));
    assert!(!t.killed(0));
    d.clear_ok = true;
    d.fail = true;
    let (_, out) = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    assert!(matches!(
        out,
        NrOutcome::Failed(_, -110, KillSchedule::Rejected)
    ));
    assert!(!t.killed(0));
    d.fail = false;
    d.block = Block::NotManaged;
    d.kq.clear();
    let (_, out) = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    assert!(matches!(out, NrOutcome::Killed(_)));
    assert_eq!(d.kq.len(), 1);
    assert!(t.killed(0));
}

/// Two channels with the same ChID on different runlists (ChIDs are per runlist on Ampere and later).
#[test]
fn kills_are_keyed_by_the_channel_not_its_chid() {
    let mut t = table();
    let other = (u64::from(CLIENT) << 32) | 0x5c00_0020;
    assert!(t.insert(other, entry(INST + 0x1000, 3, 9), false));
    let mut d = driver(false);
    let _ = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    let _ = service_one(
        &mut d,
        &mut t,
        &CTX,
        &ce_packet(INST + 0x1000, 0x1000, 2, 0, 0x20),
    );
    assert_eq!(d.kq.len(), 2);
    let mut sent = Vec::new();
    while let Some(k) = d.kq.pop_valid(&t, |_| true) {
        sent.push((k.token, k.inst_ptr));
    }
    assert_eq!(sent, [(other, INST + 0x1000), (TOKEN, INST)]);
}

/// The kill queued, then the channel's entry leaves (`channel_released`, `tree_destroyed`, RM's free of its client),
/// then the kill work runs: nothing is sent, whether or not the queue was purged when the entry left.
#[test]
fn a_kill_for_a_released_channel_is_never_sent() {
    for how in 0..3 {
        for purge in [false, true] {
            let mut t = table();
            let mut d = driver(false);
            let _ = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
            assert_eq!(d.kq.len(), 1);
            match how {
                0 => assert!(t.remove(TOKEN).is_some()),
                1 => assert_eq!(t.remove_pdb(PDB), 1),
                _ => assert_eq!(t.remove_client(CLIENT), (1, false)),
            }
            if purge {
                assert_eq!(d.kq.purge(&t), 1);
                assert!(d.kq.is_empty());
            }
            assert_eq!(
                d.kq.pop_valid(&t, |_| true),
                None,
                "how {how} purge {purge}"
            );
            assert_eq!(d.kq.stale, 1);
        }
    }
}

/// The channel went without its release and another channel entered the same instance block (`InstanceTable::insert`
/// replaces the old entry), or got the same token back: the queued packet names a channel that no longer exists, and
/// a REPORT would make GSP-RM RC the new owner (`kgmmuHandleNonReplayableFaultPacket` finds the channel by instance
/// pointer). Nothing is sent.
#[test]
fn a_kill_for_an_instance_entered_again_is_never_sent() {
    let next = (0xc1d0_0005u64 << 32) | 0x5c00_0010;
    let mut t = table();
    let mut d = driver(false);
    let _ = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    assert!(t.insert(next, entry(INST, 2, 9), false));
    assert_eq!(t.entries().len(), 1);
    assert_eq!(d.kq.pop_valid(&t, |_| true), None);
    // the same token entered again on another instance block or ChID: not the channel the packet names either
    for e in [entry(INST + 0x2000, 2, 9), entry(INST, 2, 10)] {
        let mut t = table();
        let mut d = driver(false);
        let _ = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
        assert!(t.insert(TOKEN, e, false));
        assert_eq!(d.kq.purge(&t), 1);
        assert_eq!(d.kq.pop_valid(&t, |_| true), None);
    }
}

/// The channel is still entered but RM has freed it (the process's RM file closed before its UVM file, and the RM free
/// did not reach the table): the kill work's check of RM's channel drops it.
#[test]
fn a_kill_for_a_channel_rm_no_longer_has_is_never_sent() {
    let mut t = table();
    let mut d = driver(false);
    let _ = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    let mut asked = Vec::new();
    let got = d.kq.pop_valid(&t, |k| {
        asked.push((k.token, k.inst_ptr, k.chid));
        false
    });
    assert_eq!(got, None);
    assert_eq!(asked, [(TOKEN, INST, 9)]);
    assert_eq!(d.kq.stale, 1);
    // alive: the packet goes, as the hardware wrote it
    let mut d = driver(false);
    let mut t = table();
    let w = ce_packet(INST, 0x1000, 2, 0, 0x20);
    let _ = service_one(&mut d, &mut t, &CTX, &w);
    let k = d.kq.pop_valid(&t, |_| true).expect("sent");
    assert_eq!(k.packet, w);
    assert_eq!(
        (k.token, k.aperture, k.inst_ptr, k.chid),
        (TOKEN, Aperture::Vid, INST, 9)
    );
}

#[test]
fn a_runlist_finds_its_first_engine_s_bases() {
    let bases = [
        RunlistBases {
            runlist: 0,
            runlist_pri_base: 0x2000,
            chram_pri_base: 0x3000,
        },
        RunlistBases {
            runlist: 2,
            runlist_pri_base: 0x2400,
            chram_pri_base: 0x3400,
        },
        RunlistBases {
            runlist: 2,
            runlist_pri_base: 0xdead,
            chram_pri_base: 0xbeef,
        },
    ];
    assert_eq!(bases_of(&bases, 2).map(|b| b.chram_pri_base), Some(0x3400));
    assert_eq!(bases_of(&bases, 5), None);
}

// ---- edge-case fixes (u8-ce-fault-audit.md §2.2 #1-#4) ----

/// Edge case 1 (`uvm_gpu_non_replayable_faults.c:240, 417-427, 607, 808, 820-824`;
/// `uvm_gpu.c:1918-1934`): permission/atomic faults (`Atomic`, `Write`, `Read`), fatal types,
/// prefetch/unknown access types, and physical accesses cannot be remedied on an already-mapped
/// sysmem RWA block and must route to `schedule_kill` instead of `clear_faulted`.
#[test]
fn unserviceable_permission_and_invalid_access_faults_kill_instead_of_clearing() {
    // 1. Permission/atomic fault types on an already-mapped block (`driver(true)`) must kill
    //    without calling `service_fault` or `clear_faulted`.
    for (hw_ty, expected) in [
        (0x6u32, FaultType::Write),
        (0x7, FaultType::Read),
        (0xf, FaultType::Atomic),
    ] {
        for hw_access in [0x0u32, 0x1, 0x2, 0x4] {
            let mut t = table();
            let mut d = driver(true);
            let (f, out) = service_one(
                &mut d,
                &mut t,
                &CTX,
                &ce_packet(INST, 0x7f00_0020_1000, hw_ty, hw_access, 0x20),
            );
            assert_eq!(f.fault_type, expected);
            assert!(!fault_serviceable(&f));
            assert!(
                matches!(out, NrOutcome::Killed(_)),
                "ty={hw_ty:#x} access={hw_access:#x} got {out:?}"
            );
            assert_eq!(d.log, [Ev::Kill(9)], "must not call service or clear");
            assert_eq!(d.kq.len(), 1);
            assert!(t.killed(0));
        }
    }

    // 2. Non-virtual (PHYS_* = 0x8..=0xb), prefetch (0x3), and unknown (0x5..=0x7, 0xc..=0xf)
    //    access types on InvalidPde/InvalidPte must kill instead of clearing.
    for hw_ty in [0x0u32, 0x2] {
        for hw_access in [0x3u32, 0x5, 0x6, 0x7, 0x8, 0x9, 0xa, 0xb, 0xc, 0xf] {
            let mut t = table();
            let mut d = driver(true);
            let (f, out) = service_one(
                &mut d,
                &mut t,
                &CTX,
                &ce_packet(INST, 0x7f00_0020_1000, hw_ty, hw_access, 0x20),
            );
            assert!(!fault_serviceable(&f));
            assert!(
                matches!(out, NrOutcome::Killed(_)),
                "ty={hw_ty:#x} access={hw_access:#x} got {out:?}"
            );
            assert_eq!(d.log, [Ev::Kill(9)]);
            assert!(t.killed(0));
        }
    }

    // 3. Valid virtual translation-missing faults (`InvalidPde`, `InvalidPte`) with every valid
    //    non-replayable access (`Read`, `Write`, `AtomicStrong`, `AtomicWeak`) still service and clear.
    for hw_ty in [0x0u32, 0x2] {
        for (hw_access, expected_access) in [
            (0x0u32, Access::Read),
            (0x1, Access::Write),
            (0x2, Access::AtomicStrong),
            (0x4, Access::AtomicWeak),
        ] {
            let mut t = table();
            let mut d = driver(true);
            let (f, out) = service_one(
                &mut d,
                &mut t,
                &CTX,
                &ce_packet(INST, 0x7f00_0020_1000, hw_ty, hw_access, 0x20),
            );
            assert_eq!(f.access, expected_access);
            assert!(f.is_virtual);
            assert!(fault_serviceable(&f));
            assert!(
                matches!(out, NrOutcome::Serviced(_)),
                "ty={hw_ty:#x} access={hw_access:#x} got {out:?}"
            );
            assert_eq!(
                d.log,
                [
                    Ev::Service(PDB, 0x7f00_0020_1000),
                    Ev::Clear(9, EngineType::Ce)
                ]
            );
            assert!(d.kq.is_empty());
            assert!(!t.killed(0));
        }
    }
}

/// Edge case 2 (`uvm_user_channel.h:206-215`, `uvm_gpu_non_replayable_faults.c:572-603`):
/// `KILL_QUEUE` matches `INSTANCE_TABLE_ENTRIES` so more than 8 (up to every live channel) can queue
/// kills concurrently without silent drop; duplicates never flood; overflow tracks cumulative
/// `dropped_total` across `kill_pending` drains.
#[test]
fn kill_queue_capacity_dedup_and_cumulative_drop_accounting() {
    assert_eq!(KILL_QUEUE, INSTANCE_TABLE_ENTRIES);

    // Every live channel in a full InstanceTable can suffer a fatal fault before kill_work runs.
    let mut t = Box::<InstanceTable>::default();
    let mut d = Box::new(driver(false));
    for idx in 0..INSTANCE_TABLE_ENTRIES {
        let tok = (u64::from(CLIENT) << 32) | (0x5c00_0000 + idx as u64);
        let inst = INST + (idx as u64) * 0x1000;
        assert!(t.insert(tok, entry(inst, 2, idx as u32), false));
    }
    for idx in 0..INSTANCE_TABLE_ENTRIES {
        let inst = INST + (idx as u64) * 0x1000;
        let (_, out) = service_one(&mut *d, &mut t, &CTX, &ce_packet(inst, 0x1000, 2, 0, 0x20));
        assert!(matches!(out, NrOutcome::Killed(_)));
        assert!(t.killed(idx));
    }
    assert_eq!(d.kq.len(), KILL_QUEUE);
    assert_eq!(d.kq.dropped, 0);
    assert_eq!(d.kq.dropped_total, 0);

    // A duplicate fatal fault flood on already-killed channels queues nothing and drops nothing.
    let kills_before = d.log.iter().filter(|e| matches!(e, Ev::Kill(_))).count();
    for idx in 0..16 {
        let inst = INST + (idx as u64) * 0x1000;
        let (_, out) = service_one(&mut *d, &mut t, &CTX, &ce_packet(inst, 0x1000, 2, 0, 0x20));
        assert!(matches!(out, NrOutcome::KillAlreadyScheduled(_)));
    }
    assert_eq!(
        d.log.iter().filter(|e| matches!(e, Ev::Kill(_))).count(),
        kills_before
    );
    assert_eq!(d.kq.len(), KILL_QUEUE);
    assert_eq!(d.kq.dropped, 0);
    assert_eq!(d.kq.dropped_total, 0);

    // Direct duplicate push onto a full KillQueue is also a no-op (not counted as dropped).
    let existing = NrChannel {
        chid: 0,
        runlist: 2,
        pdb: PDB,
        token: (u64::from(CLIENT) << 32) | 0x5c00_0000,
        aperture: Aperture::Vid,
        inst_ptr: INST,
        generation: t.generation_at(0).unwrap(),
    };
    assert!(d.kq.push(&existing, &[0; 8]));
    assert_eq!(d.kq.dropped, 0);
    assert_eq!(d.kq.dropped_total, 0);

    // Overflow on a distinct unqueued channel increments both `dropped` and `dropped_total`;
    // clearing `dropped` (as `kill_pending` does) preserves `dropped_total`; `reset()` clears all.
    let extra = NrChannel {
        chid: 999,
        runlist: 2,
        pdb: PDB,
        token: 0xdead_beef,
        aperture: Aperture::Vid,
        inst_ptr: 0x9_0000_0000,
        generation: 9999,
    };
    assert!(!d.kq.push(&extra, &[1; 8]));
    assert_eq!(d.kq.dropped, 1);
    assert_eq!(d.kq.dropped_total, 1);
    d.kq.dropped = 0;
    assert!(!d.kq.push(&extra, &[2; 8]));
    assert_eq!(d.kq.dropped, 1);
    assert_eq!(d.kq.dropped_total, 2);

    d.kq.reset();
    assert!(d.kq.is_empty());
    assert_eq!(d.kq.dropped, 0);
    assert_eq!(d.kq.dropped_total, 0);
    assert_eq!(d.kq.stale, 0);
}

/// Edge case 3 (`kernel_fifo.c:2260`, `kernel_fifo_gm107.c:709-758`): zero-base duplicate entries
/// (such as `NVJPEG2` on runlist 5) must not shadow valid non-zero engine bases, and `push_bases`
/// filters zero-base entries, deduplicates by runlist, and reports overflow explicitly.
#[test]
fn zero_base_duplicates_do_not_shadow_valid_bases_and_overflow_is_reported() {
    let bases = [
        // zero-base and half-zero duplicates BEFORE the valid entry for runlist 5
        RunlistBases {
            runlist: 5,
            runlist_pri_base: 0,
            chram_pri_base: 0,
        },
        RunlistBases {
            runlist: 5,
            runlist_pri_base: 0xc0_3c00,
            chram_pri_base: 0,
        },
        RunlistBases {
            runlist: 5,
            runlist_pri_base: 0,
            chram_pri_base: 0xc3_e000,
        },
        RunlistBases {
            runlist: 5,
            runlist_pri_base: 0xc0_3c00,
            chram_pri_base: 0xc3_e000,
        },
        // later valid entry on the same runlist must not displace the first valid one
        RunlistBases {
            runlist: 5,
            runlist_pri_base: 0xdead_0000,
            chram_pri_base: 0xbeef_0000,
        },
        // runlist with only a zero-base entry
        RunlistBases {
            runlist: 9,
            runlist_pri_base: 0,
            chram_pri_base: 0,
        },
    ];
    assert_eq!(
        bases_of(&bases, 5),
        Some(RunlistBases {
            runlist: 5,
            runlist_pri_base: 0xc0_3c00,
            chram_pri_base: 0xc3_e000,
        })
    );
    assert_eq!(bases_of(&bases, 9), None);

    // `push_bases`: skips zero/half-zero entries, deduplicates multi-engine runlists so >32 raw
    // device-info entries across few runlists never overflow, and returns false on true overflow.
    let mut stored = [RunlistBases::default(); 3];
    let mut len = 0usize;
    // Zero-base entry on runlist 5 first, followed by valid runlist 5 -> valid entry wins.
    for b in bases {
        assert!(push_bases(&mut stored, &mut len, b));
    }
    assert_eq!(len, 1);
    assert_eq!(
        bases_of(&stored[..len], 5),
        Some(RunlistBases {
            runlist: 5,
            runlist_pri_base: 0xc0_3c00,
            chram_pri_base: 0xc3_e000,
        })
    );
    // 40 duplicate engines on runlists 0 and 1 fit into the remaining 2 slots without overflow.
    for k in 0..20u32 {
        assert!(push_bases(
            &mut stored,
            &mut len,
            RunlistBases {
                runlist: 0,
                runlist_pri_base: 0x1000 + k * 0x100,
                chram_pri_base: 0x2000 + k * 0x100,
            }
        ));
        assert!(push_bases(
            &mut stored,
            &mut len,
            RunlistBases {
                runlist: 1,
                runlist_pri_base: 0x3000 + k * 0x100,
                chram_pri_base: 0x4000 + k * 0x100,
            }
        ));
    }
    assert_eq!(len, 3);
    assert_eq!(
        bases_of(&stored[..len], 0).unwrap().runlist_pri_base,
        0x1000
    );
    assert_eq!(
        bases_of(&stored[..len], 1).unwrap().runlist_pri_base,
        0x3000
    );

    // Existing runlist duplicate or zero-base entry on a full table is NOT an overflow.
    assert!(push_bases(
        &mut stored,
        &mut len,
        RunlistBases {
            runlist: 0,
            runlist_pri_base: 0x9999,
            chram_pri_base: 0x8888,
        }
    ));
    assert!(push_bases(
        &mut stored,
        &mut len,
        RunlistBases {
            runlist: 7,
            runlist_pri_base: 0,
            chram_pri_base: 0x8888,
        }
    ));

    // A 4th distinct valid runlist overflows explicitly and leaves existing entries untouched.
    assert!(!push_bases(
        &mut stored,
        &mut len,
        RunlistBases {
            runlist: 7,
            runlist_pri_base: 0x7000,
            chram_pri_base: 0x7400,
        }
    ));
    assert_eq!(len, 3);
    assert_eq!(bases_of(&stored[..len], 7), None);
    assert_eq!(
        bases_of(&stored[..len], 5).unwrap().runlist_pri_base,
        0xc0_3c00
    );
}

/// Edge case 4: once header corruption latches `corrupt > 0`, `can_poll()` short-circuits so
/// neither `poll()` nor `nr_drain_locked()` re-enters `nr_pass()` or performs volatile reads on the
/// corrupt shadow queue.
#[test]
fn corrupt_header_latches_and_short_circuits_subsequent_polls() {
    assert!(can_poll(true, false, false, 0));
    assert!(!can_poll(false, false, false, 0));
    assert!(!can_poll(true, true, false, 0));
    assert!(!can_poll(true, false, true, 0));
    assert!(!can_poll(true, false, false, 1));
    assert!(!can_poll(true, false, false, u64::MAX));

    struct CountingMem {
        inner: Mem,
        header_reads: u32,
    }
    impl QueueMem for CountingMem {
        fn rd64(&mut self, offset: usize) -> u64 {
            self.header_reads += 1;
            self.inner.rd64(offset)
        }
        fn wr64(&mut self, offset: usize, value: u64) {
            self.inner.wr64(offset, value);
        }
        fn packet(&mut self, index: u64) -> [u32; 8] {
            self.inner.packet(index)
        }
        fn fence_load(&mut self) {
            self.inner.fence_load();
        }
    }

    let mut q = CountingMem {
        inner: Mem::new(4),
        header_reads: 0,
    };
    queue_init(&mut q, 4);
    let pkt = ce_packet(INST, 0x1000, 2, 1, 0x20);
    q.inner.packets[0] = pkt;
    q.inner.header[QUEUE_PUT / 8] = 1;

    let mut corrupt = 0u64;
    // Tick 1: valid packet popped, then queue header becomes corrupt before next read.
    assert!(can_poll(true, false, false, corrupt));
    assert_eq!(pop(&mut q, 4), Popped::Packet(pkt));
    q.inner.header[QUEUE_CAPACITY / 8] = 999;
    assert_eq!(pop(&mut q, 4), Popped::Corrupt);
    corrupt = corrupt.saturating_add(1);
    let reads_at_latch = q.header_reads;
    assert!(reads_at_latch > 0);

    // Subsequent poll ticks and drain iterations short-circuit cleanly: 0 extra header reads.
    for _ in 0..10 {
        if can_poll(true, false, false, corrupt) {
            let _ = pop(&mut q, 4);
        }
    }
    assert_eq!(q.header_reads, reads_at_latch);
    assert_eq!(corrupt, 1);
}

#[test]
fn kill_queue_generation_prevents_reuse_aliasing_on_reregistration() {
    // Case 1: channel leaves and is re-registered with the exact same (token, aperture, inst_ptr, chid).
    // The old queued kill has an obsolete generation and MUST be rejected by purge() and pop_valid(),
    // while a new fatal fault on the new registration queues its own distinct kill without deduplicating
    // against the stale packet.
    let mut t = table();
    let mut d = driver(false);
    let old_pkt = ce_packet(INST, 0x1000, 2, 0, 0x20);
    let (_, out) = service_one(&mut d, &mut t, &CTX, &old_pkt);
    assert!(matches!(out, NrOutcome::Killed(_)));
    let gen1 = t.generation_at(0).unwrap();

    assert!(t.remove(TOKEN).is_some());
    assert!(t.insert(TOKEN, entry(INST, 2, 9), false));
    let gen2 = t.generation_at(0).unwrap();
    assert_ne!(gen1, gen2);

    // Without purge: pop_valid rejects the stale gen1 packet even when RM reports the tuple alive.
    assert_eq!(d.kq.pop_valid(&t, |_| true), None);
    assert_eq!(d.kq.stale, 1);

    // Queue stale gen1, re-register identical tuple AND immediately fault on gen2 BEFORE purge:
    // push must NOT deduplicate gen2 against gen1; purge drops only gen1; pop_valid returns gen2's packet.
    let mut t = table();
    let mut d = driver(false);
    let _ = service_one(&mut d, &mut t, &CTX, &old_pkt);
    assert!(t.remove(TOKEN).is_some());
    assert!(t.insert(TOKEN, entry(INST, 2, 9), false));
    let new_pkt = ce_packet(INST, 0x2000, 2, 0, 0x20);
    let (_, out) = service_one(&mut d, &mut t, &CTX, &new_pkt);
    assert!(matches!(out, NrOutcome::Killed(_)));
    assert_eq!(d.kq.len(), 2);
    assert_eq!(d.kq.purge(&t), 1);
    let popped = d.kq.pop_valid(&t, |_| true).expect("gen2 kill survives");
    assert_eq!(popped.packet, new_pkt);
    assert_eq!(popped.generation, t.generation_at(0).unwrap());

    // Case 2: re-registered with same token/inst_ptr but a DIFFERENT ChID before queue drains.
    let mut t = table();
    let mut d = driver(false);
    let _ = service_one(&mut d, &mut t, &CTX, &old_pkt);
    assert!(t.insert(TOKEN, entry(INST, 2, 10), false));
    let (_, out) = service_one(&mut d, &mut t, &CTX, &new_pkt);
    assert!(matches!(out, NrOutcome::Killed(_)));
    let popped = d.kq.pop_valid(&t, |_| true).expect("new chid kill popped");
    assert_eq!(popped.chid, 10);
    assert_eq!(popped.packet, new_pkt);
    // Stale chid=9 entry underneath is dropped as stale.
    assert_eq!(d.kq.pop_valid(&t, |_| true), None);
}

#[test]
fn kill_queue_purge_preserves_lifo_order_of_surviving_kills() {
    let tok_a = (u64::from(CLIENT) << 32) | 0x5c00_0001;
    let tok_b = (u64::from(CLIENT) << 32) | 0x5c00_0002;
    let tok_c = (u64::from(CLIENT) << 32) | 0x5c00_0003;
    let mut t = Box::<InstanceTable>::default();
    assert!(t.insert(tok_a, entry(INST, 2, 1), false));
    assert!(t.insert(tok_b, entry(INST + 0x1000, 2, 2), false));
    assert!(t.insert(tok_c, entry(INST + 0x2000, 2, 3), false));
    let mut d = driver(false);
    let _ = service_one(&mut d, &mut t, &CTX, &ce_packet(INST, 0x1000, 2, 0, 0x20));
    let _ = service_one(
        &mut d,
        &mut t,
        &CTX,
        &ce_packet(INST + 0x1000, 0x1000, 2, 0, 0x20),
    );
    let _ = service_one(
        &mut d,
        &mut t,
        &CTX,
        &ce_packet(INST + 0x2000, 0x1000, 2, 0, 0x20),
    );
    // Remove A (oldest entry) and purge: B and C must remain in [B, C] order so pop_valid pops C then B.
    assert!(t.remove(tok_a).is_some());
    assert_eq!(d.kq.purge(&t), 1);
    assert_eq!(d.kq.len(), 2);
    let first = d.kq.pop_valid(&t, |_| true).expect("C first");
    let second = d.kq.pop_valid(&t, |_| true).expect("B second");
    assert_eq!((first.token, second.token), (tok_c, tok_b));
    assert_eq!(d.kq.pop_valid(&t, |_| true), None);
}

#[test]
fn full_kill_queue_reclaims_stale_slot_before_rejecting_live_replacement() {
    let mut t = Box::<InstanceTable>::default();
    let mut d = Box::new(driver(false));
    for idx in 0..INSTANCE_TABLE_ENTRIES {
        let tok = (u64::from(CLIENT) << 32) | (0x5c00_0000 + idx as u64);
        let inst = INST + (idx as u64) * 0x1000;
        assert!(t.insert(tok, entry(inst, 2, idx as u32), false));
        let (_, out) = service_one(&mut *d, &mut t, &CTX, &ce_packet(inst, 0x1000, 2, 0, 0x20));
        assert!(matches!(out, NrOutcome::Killed(_)));
    }
    assert_eq!(d.kq.len(), KILL_QUEUE);
    assert_eq!(d.kq.dropped, 0);

    // 1. Replace channel 0 with the exact same tuple (new generation): push() reclaims channel 0's stale
    //    slot before deciding the queue is full and stores the replacement packet without dropping.
    let tok0 = (u64::from(CLIENT) << 32) | 0x5c00_0000;
    assert!(t.insert(tok0, entry(INST, 2, 0), false));
    let repl_pkt = ce_packet(INST, 0x9000, 2, 0, 0x20);
    let (_, out) = service_one(&mut *d, &mut t, &CTX, &repl_pkt);
    assert!(matches!(out, NrOutcome::Killed(_)));
    assert_eq!(d.kq.len(), KILL_QUEUE);
    assert_eq!(d.kq.dropped, 0);
    assert_eq!(d.kq.stale, 1);
    let top =
        d.kq.pop_valid(&t, |_| true)
            .expect("replacement stored at top");
    assert_eq!(top.packet, repl_pkt);
    assert_eq!(top.token, tok0);

    // Re-fill channel 0 so queue is full again, then remove a DIFFERENT channel (channel 1) and push a new
    // distinct channel via push_with_reclaim: reclaims channel 1's stale slot and succeeds.
    assert!(d.kq.push(
        &NrChannel {
            chid: 0,
            runlist: 2,
            pdb: PDB,
            token: tok0,
            aperture: Aperture::Vid,
            inst_ptr: INST,
            generation: top.generation,
        },
        &repl_pkt
    ));
    assert_eq!(d.kq.len(), KILL_QUEUE);
    let tok1 = (u64::from(CLIENT) << 32) | 0x5c00_0001;
    assert!(t.remove(tok1).is_some());
    let new_tok = (u64::from(CLIENT) << 32) | 0x5d00_0001;
    let new_inst = INST + 0x9000_0000;
    assert!(t.insert(new_tok, entry(new_inst, 2, 77), false));
    let new_idx = (0..t.entries().len())
        .find(|&i| t.token_at(i) == Some(new_tok))
        .unwrap();
    let new_ch = NrChannel {
        chid: 77,
        runlist: 2,
        pdb: PDB,
        token: new_tok,
        aperture: Aperture::Vid,
        inst_ptr: new_inst,
        generation: t.generation_at(new_idx).unwrap(),
    };
    let new_pkt = ce_packet(new_inst, 0xa000, 2, 0, 0x20);
    assert!(d.kq.push_with_reclaim(&t, &new_ch, &new_pkt));
    assert_eq!(d.kq.len(), KILL_QUEUE);
    assert_eq!(d.kq.dropped, 0);

    // 3. When all 512 slots belong to genuinely live channels, a 513th channel is still rejected.
    let extra = NrChannel {
        chid: 999,
        runlist: 2,
        pdb: PDB,
        token: 0xdead_beef,
        aperture: Aperture::Vid,
        inst_ptr: 0xf_0000_0000,
        generation: 99_999,
    };
    assert!(!d.kq.push_with_reclaim(&t, &extra, &[3; 8]));
    assert_eq!(d.kq.dropped, 1);
}
