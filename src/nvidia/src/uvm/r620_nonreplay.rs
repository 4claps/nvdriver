//! The R620 GPU's non-replayable faults, managed plan stage S4a (`uvm_r620_faults=3`): the client shadow fault
//! buffer CPU-RM registers with GSP-RM for UVM, its queue, and the service of one fault, as pure code. The kernel
//! side supplies the memory, the BAR0 accesses, the block service and the locks.
//!
//! Stock paths: `kernel-open/nvidia-uvm/...` and `src/nvidia/...` of open-gpu-kernel-modules 620.73.04.
//! - CPU-RM, for a GSP client without Hopper CC: `_kgmmuClientShadowFaultBufferQueueAllocate` (kern_gmmu.c:1491-1558:
//!   one `GMMU_SHADOW_FAULT_BUF`, contiguous, CPU-cached system memory), `_kgmmuClientShadowFaultBufferPagesAllocate`
//!   (:1594-1676: `RM_PAGE_ALIGN_UP(size) + RM_PAGE_ALIGN_UP(metadata size)`, CPU-cached system memory, mapped),
//!   `kgmmuClientShadowFaultBufferRegister_IMPL` (:1713-1856: `queueInitNonManaged(pQueue, size / NVC369_BUF_SIZE)`,
//!   then `NV2080_CTRL_CMD_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER` on GSP-RM's internal client and subdevice
//!   with the queue's and every page's GPU address) and `kgmmuClientShadowFaultBufferUnregister_IMPL` (:1858-1909:
//!   `..._UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER` with the type, then `queueDestroy`); reached from UVM's
//!   `NVC369_CTRL_CMD_MMU_FAULT_BUFFER_REGISTER_NON_REPLAY_BUF` (mmu_fault_buffer_ctrl.c:34-85).
//! - GSP-RM (physical RM, open tree; the closed 620.70.06 build is inferred to match): a CE or PBDMA fault whose
//!   REPLAYABLE_FAULT_EN is set goes to the client shadow buffer when one is registered
//!   (`_kgmmuFaultEntryRmServiceable_GV100`, kern_gmmu_gv100.c:622-736), pushed with `queuePushNonManaged`
//!   (`kgmmuCopyFaultPacketToClientShadowBuffer_GV100`, :1248-1280); everything else RM services (RC).
//! - The queue (containers/queue.h:52-61, queue.c): `Queue { capacity, pAllocator, pData, msgSize, getIdx (64-byte
//!   aligned), putIdx (64-byte aligned) }`; GET == PUT is empty, one entry stays free; the consumer copies the entry at
//!   GET, fences, then writes GET + 1 mod capacity (`circularQueuePopAndCopyNonManaged_IMPL`).
//! - UVM: `nvGpuOpsHasPendingNonReplayableFaults` / `nvGpuOpsGetNonReplayableFaults` (nv_gpu_ops.c:9921-10072: pops
//!   every entry), `uvm_parent_gpu_service_non_replayable_fault_buffer` and `service_fault_once`
//!   (uvm_gpu_non_replayable_faults.c:651-893): the fault's VA space and user channel by instance pointer (none: the
//!   entry is ignored), a managed fault serviced in its block, then the faulted channel cleared; a fatal fault, or one
//!   outside any managed block, has its channel killed (`schedule_kill_channel`: REPORT_NON_REPLAYABLE_FAULT to RM from
//!   a separate work item).
//! - The clear, bare-metal Ampere/Ada (`use_clear_faulted_channel_sw_method` false without SR-IOV or a BAR0 decoupler,
//!   uvm_gpu_non_replayable_faults.c:263-283; `has_clear_faulted_channel_method` false on Ampere/Ada):
//!   `clear_faulted_register_on_gpu` (:333-352: the tracker waited for first) ->
//!   `uvm_hal_ampere_host_clear_faulted_channel_register` (uvm_ampere_host.c:108-142): wait for the channel's FAULTED
//!   bit in its CHRAM register, write the RESET value, `wmb()`, write the work-submit token to the runlist's internal
//!   doorbell. The register is `CHRAM_PRI_BASE(runlist) + NV_CHRAM_CHANNEL(ChID)` and the doorbell
//!   `RUNLIST_PRI_BASE(runlist) + NV_RUNLIST_INTERNAL_DOORBELL` with the token `CHID` only (nv_gpu_ops.c:10618-10660,
//!   both bases from the device info table's engine data, `kfifoEngineInfoXlate_GM107`, kernel_fifo_gm107.c:674-760).
#![forbid(unsafe_code)]

use super::r620_faults::{
    decode, lookup, zero_bytes_u64, Access, Aperture, DecodeCtx, EngineType, Fault, FaultType,
    Lookup,
};
use super::r620_service::{InstanceTable, Serviced, INSTANCE_TABLE_ENTRIES};
use crate::le;

// ---- REGISTER / UNREGISTER (ctrl2080internal.h:1853-1912) ----

/// `NV2080_CTRL_CMD_INTERNAL_GMMU_REGISTER_CLIENT_SHADOW_FAULT_BUFFER` (ctrl2080internal.h:1881).
pub const REGISTER_SHADOW_CMD: u32 = 0x2080_0a9d;
/// sizeof its parameters (ctrl2080internal.h:1886-1893): the queue's address at 0, the buffer size at 8, the metadata
/// size at 12, 3000 page addresses from 16, the type at 24016, the shared memory address at 24024.
pub const REGISTER_SHADOW_PARAMS: usize = 24032;
pub const SHADOW_MAX_PAGES: u32 = 3000;
pub const REGISTER_QUEUE_OFFSET: usize = 0;
pub const REGISTER_SIZE_OFFSET: usize = 8;
pub const REGISTER_METADATA_SIZE_OFFSET: usize = 12;
pub const REGISTER_PTE_OFFSET: usize = 16;
pub const REGISTER_TYPE_OFFSET: usize = 24016;
pub const REGISTER_SHARED_OFFSET: usize = 24024;
/// `NV2080_CTRL_CMD_INTERNAL_GMMU_UNREGISTER_CLIENT_SHADOW_FAULT_BUFFER` (ctrl2080internal.h:1906), 4 bytes of
/// parameters (the type).
pub const UNREGISTER_SHADOW_CMD: u32 = 0x2080_0a9e;
pub const UNREGISTER_SHADOW_PARAMS: usize = 4;
/// `NV2080_CTRL_FAULT_BUFFER_NON_REPLAYABLE` (ctrl2080internal.h:1854).
pub const FAULT_BUFFER_NON_REPLAYABLE: u32 = 0;
/// `NV2080_CTRL_CMD_GPU_REPORT_NON_REPLAYABLE_FAULT` (ctrl2080gpu.h:2910): RMCTRL_FLAGS_ROUTE_TO_PHYSICAL
/// (g_subdevice_nvoc.c:4913), so GSP-RM's handler (`kgmmuHandleNonReplayableFaultPacket`) RCs the channel; 32 bytes of
/// parameters, the packet.
pub const REPORT_NON_REPLAYABLE_CMD: u32 = 0x2080_0177;
pub const REPORT_NON_REPLAYABLE_PARAMS: usize = 32;

/// `NVC369_BUF_SIZE` (clc369.h:35).
pub const PACKET_BYTES: u32 = 32;
const RM_PAGE: u32 = 0x1000;

/// The shadow buffer CPU-RM allocates for the non-replayable faults (kern_gmmu.c:1594-1676, 1745-1764).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowGeometry {
    /// `nonReplayableFaultBufferSize` of GMMU_GET_STATIC_INFO.
    pub size: u32,
    /// `nonReplayableShadowFaultBufferMetadataSize`.
    pub metadata_size: u32,
    /// `RM_PAGE_ALIGN_UP(size) + RM_PAGE_ALIGN_UP(metadata_size)`, in 4 KiB pages.
    pub pages: u32,
    /// `queueCapacity = faultBufferSize / NVC369_BUF_SIZE` (kern_gmmu.c:1756).
    pub capacity: u32,
}

/// Why the shadow buffer cannot be registered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowUnfit {
    /// The static info reports no non-replayable buffer (CPU-RM asserts it is not 0, kern_gmmu.c:1946).
    Empty,
    /// More pages than the parameters hold: CPU-RM's NV_ERR_BUFFER_TOO_SMALL (kern_gmmu.c:1802-1808).
    TooManyPages(u32),
}

impl ShadowGeometry {
    pub const fn new(size: u32, metadata_size: u32) -> Result<Self, ShadowUnfit> {
        let capacity = size / PACKET_BYTES;
        if size == 0 || capacity == 0 {
            return Err(ShadowUnfit::Empty);
        }
        let pages = size.div_ceil(RM_PAGE) as u64 + metadata_size.div_ceil(RM_PAGE) as u64;
        if pages > SHADOW_MAX_PAGES as u64 {
            return Err(ShadowUnfit::TooManyPages(if pages > u32::MAX as u64 {
                u32::MAX
            } else {
                pages as u32
            }));
        }
        Ok(Self {
            size,
            metadata_size,
            pages: pages as u32,
            capacity,
        })
    }
}

/// The REGISTER parameters in `p` (24032 bytes, the caller's heap), every byte zeroed first (`portMemSet`,
/// kern_gmmu.c:1797-1798): the queue's GPU address, the sizes, the type `NON_REPLAYABLE`, no shared memory; the pages'
/// addresses are the caller's ([`register_pte`]). `None`: `p` is too short.
pub fn register_header(p: &mut [u8], queue_dma: u64, geo: &ShadowGeometry) -> Option<()> {
    let p = p.get_mut(..REGISTER_SHADOW_PARAMS)?;
    zero_bytes_u64(p);
    le::idx::put_u64(p, REGISTER_QUEUE_OFFSET, queue_dma);
    le::idx::put_u32(p, REGISTER_SIZE_OFFSET, geo.size);
    le::idx::put_u32(p, REGISTER_METADATA_SIZE_OFFSET, geo.metadata_size);
    le::idx::put_u32(p, REGISTER_TYPE_OFFSET, FAULT_BUFFER_NON_REPLAYABLE);
    Some(())
}

/// Page `index`'s GPU address into the REGISTER parameters (`memdescGetPhysAddrs(.., AT_GPU, 0, RM_PAGE_SIZE, ..)`,
/// kern_gmmu.c:1810-1813). False: past the parameters.
pub fn register_pte(p: &mut [u8], index: u32, dma: u64) -> bool {
    if index >= SHADOW_MAX_PAGES {
        return false;
    }
    let at = REGISTER_PTE_OFFSET + 8 * index as usize;
    if p.len() >= at + 8 {
        le::idx::put_u64(p, at, dma);
        true
    } else {
        false
    }
}

/// The UNREGISTER parameters (ctrl2080internal.h:1910-1912): the type.
pub const fn unregister_params() -> [u8; UNREGISTER_SHADOW_PARAMS] {
    [
        FAULT_BUFFER_NON_REPLAYABLE as u8,
        (FAULT_BUFFER_NON_REPLAYABLE >> 8) as u8,
        (FAULT_BUFFER_NON_REPLAYABLE >> 16) as u8,
        (FAULT_BUFFER_NON_REPLAYABLE >> 24) as u8,
    ]
}

// ---- the queue (containers/queue.h:52-61, queue.c) ----

/// `sizeof(Queue)` on a 64-bit build: `getIdx` and `putIdx` are each 64-byte aligned (`NV_ALIGN_BYTES(64)`).
pub const QUEUE_BYTES: usize = 192;
pub const QUEUE_CAPACITY: usize = 0;
pub const QUEUE_ALLOCATOR: usize = 8;
pub const QUEUE_DATA: usize = 16;
pub const QUEUE_MSG_SIZE: usize = 24;
pub const QUEUE_GET: usize = 64;
pub const QUEUE_PUT: usize = 128;

/// The queue header and the packets, as the kernel side maps them: the header in its contiguous page, packet `i` at
/// byte `32 * i` of the buffer pages' CPU mapping (`_kgmmuClientShadowBufferQueueCopyData`, kern_gmmu.c:1464-1489).
pub trait QueueMem {
    fn rd64(&mut self, offset: usize) -> u64;
    fn wr64(&mut self, offset: usize, value: u64);
    /// The eight dwords of entry `index` (< the capacity).
    fn packet(&mut self, index: u64) -> [u32; 8];
    /// `portAtomicMemoryFenceLoad()`: the reads before it complete first.
    fn fence_load(&mut self);
}

/// `circularQueueInitNonManaged_IMPL` -> `circularQueueInitCommon` (queue.c:28-47, 106-114): no data pointer, no
/// allocator, the message size, the capacity, GET and PUT 0.
pub fn queue_init(q: &mut impl QueueMem, capacity: u32) {
    q.wr64(QUEUE_DATA, 0);
    q.wr64(QUEUE_ALLOCATOR, 0);
    q.wr64(QUEUE_MSG_SIZE, u64::from(PACKET_BYTES));
    q.wr64(QUEUE_CAPACITY, u64::from(capacity));
    q.wr64(QUEUE_GET, 0);
    q.wr64(QUEUE_PUT, 0);
}

/// `queueGetCount` (queue.c:49-63).
const fn count(get: u64, put: u64, capacity: u64) -> u64 {
    if put >= get {
        put - get
    } else {
        put.wrapping_add(capacity).wrapping_sub(get)
    }
}

/// What [`pop`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Popped {
    Empty,
    Packet([u32; 8]),
    /// The header holds what this driver never wrote and GSP-RM's push never makes (a capacity or message size other
    /// than [`queue_init`]'s, a GET or PUT at or past the capacity): nothing is read or written (deviation: stock
    /// trusts the shared header).
    Corrupt,
}

/// Whether the non-replayable shadow queue may be polled or drained: registered, not owed to a
/// stopping worker, the UVM channel not lost, and no queue-header corruption latched (`corrupt == 0`).
/// Once [`pop`] returns [`Popped::Corrupt`], callers latch `corrupt > 0` and short-circuit so
/// `nr_pass()` is never re-entered on a corrupt shadow queue until a fresh registration re-initializes
/// it.
pub const fn can_poll(registered: bool, owed: bool, lost: bool, corrupt: u64) -> bool {
    registered && !owed && !lost && corrupt == 0
}

/// What [`pending`] found in the shared queue header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PendingState {
    /// Header is valid and `GET == PUT` (queue empty).
    Empty,
    /// Header is valid and `GET != PUT` (at least one packet ready).
    Pending,
    /// Header holds invalid capacity, message size, or out-of-range `GET`/`PUT`.
    Corrupt,
}

/// Validates the shared queue header (`capacity`, `msg_size`, `get`, `put`) and returns `(cap, get, put)`.
fn read_validated_header(q: &mut impl QueueMem, capacity: u32) -> Option<(u64, u64, u64)> {
    let cap = q.rd64(QUEUE_CAPACITY);
    let msg = q.rd64(QUEUE_MSG_SIZE);
    let get = q.rd64(QUEUE_GET);
    let put = q.rd64(QUEUE_PUT);
    if cap != u64::from(capacity) || msg != u64::from(PACKET_BYTES) || get >= cap || put >= cap {
        return None;
    }
    Some((cap, get, put))
}

/// `circularQueueIsEmpty_IMPL` (queue.c:136-141), `nvGpuOpsHasPendingNonReplayableFaults` (nv_gpu_ops.c:9950-9958),
/// distinguishing header corruption from an empty queue with the same header checks as [`pop`].
pub fn pending(q: &mut impl QueueMem, capacity: u32) -> PendingState {
    let Some((cap, get, put)) = read_validated_header(q, capacity) else {
        return PendingState::Corrupt;
    };
    if count(get, put, cap) == 0 {
        PendingState::Empty
    } else {
        PendingState::Pending
    }
}

/// `circularQueuePopAndCopyNonManaged_IMPL` (queue.c:241-264): the entry at GET copied out when the queue is not
/// empty, a load fence, then GET advanced (mod the capacity).
pub fn pop(q: &mut impl QueueMem, capacity: u32) -> Popped {
    let Some((cap, get, put)) = read_validated_header(q, capacity) else {
        return Popped::Corrupt;
    };
    if count(get, put, cap) == 0 {
        return Popped::Empty;
    }
    // the producer's data landed before its PUT (`portAtomicMemoryFenceStore`, queue.c:209-211): read after PUT
    q.fence_load();
    let w = q.packet(get);
    q.fence_load();
    q.wr64(QUEUE_GET, (get + 1) % cap);
    Popped::Packet(w)
}

// ---- the channel clear (uvm_ampere_host.c:108-142, nv_gpu_ops.c:10618-10660) ----

/// `ENGINE_INFO_TYPE_RUNLIST_PRI_BASE` and `ENGINE_INFO_TYPE_CHRAM_PRI_BASE` in a device info entry's `engineData`
/// (engine_info.h:37-121: 11 and 14).
pub const ENGINE_DATA_RUNLIST_PRI_BASE: usize = 11;
pub const ENGINE_DATA_CHRAM_PRI_BASE: usize = 14;
/// `NV_CHRAM_CHANNEL(i)` (hwref/ampere/ga100/dev_runlist.h:26).
pub const fn chram_channel(chram_pri_base: u32, chid: u32) -> u32 {
    chram_pri_base.wrapping_add(chid.wrapping_mul(4))
}
/// `NV_RUNLIST_INTERNAL_DOORBELL` (dev_runlist.h:74).
pub const RUNLIST_INTERNAL_DOORBELL: u32 = 0x090;
/// The doorbell's value for a bare-metal channel: `CHID` (11:0), GFID 0 (nv_gpu_ops.c:10655-10658).
pub const fn doorbell_token(chid: u32) -> u32 {
    chid & 0xfff
}

/// The FAULTED bit to wait for and the value that clears it, by the fault's engine
/// (`uvm_hal_ampere_host_clear_faulted_channel_register`, uvm_ampere_host.c:116-126; dev_runlist.h:40-45, 71-72):
/// HOST (PBDMA) `PBDMA_FAULTED` 4:4 and `RESET_PBDMA_FAULTED` 0x11, CE `ENG_FAULTED` 5:5 and `RESET_ENG_FAULTED` 0x21.
/// `None` for another engine (stock asserts).
pub const fn clear_faulted(engine: EngineType) -> Option<(u32, u32)> {
    match engine {
        EngineType::Host => Some((1 << 4, 0x11)),
        EngineType::Ce => Some((1 << 5, 0x21)),
        EngineType::Graphics => None,
    }
}

/// A runlist's PRI bases, from the first device info entry on that runlist (`kfifoEngineInfoXlate_GM107`'s search
/// by `ENGINE_INFO_TYPE_RUNLIST`, kernel_fifo_gm107.c:701-735).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunlistBases {
    pub runlist: u32,
    pub runlist_pri_base: u32,
    pub chram_pri_base: u32,
}

/// The faulting channel, as the clear and the kill need it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NrChannel {
    pub chid: u32,
    pub runlist: u32,
    /// The channel's GPU VA space (its tree's PDB).
    pub pdb: u64,
    /// Its identity for the kill queue: the instance table's token (`client << 32 | object`) and the instance block
    /// the packet names. A ChID alone is not one (ChIDs are per runlist on Ampere and later, and a freed ChID or
    /// instance block is reused by the next channel).
    pub token: u64,
    pub aperture: Aperture,
    pub inst_ptr: u64,
    /// Per-registration generation from [`InstanceTable::generation_at`] so queued kills never alias a reused tuple.
    pub generation: u64,
}

/// Outcome of scheduling a channel kill on [`NrIo::kill`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KillSchedule {
    /// A new kill report was accepted into the kill queue and the channel entry was marked killed.
    Queued,
    /// A kill was already scheduled in this channel registration's life; no second report was queued.
    AlreadyScheduled,
    /// `NrIo::kill` rejected the enqueue (queue full); the channel entry stays unmarked for retry.
    Rejected,
}

/// What the driver does for the non-replayable servicer.
pub trait NrIo {
    /// Whether the GPU VA space rooted at `pdb` is still attached under the provider's synchronization, without
    /// attempting to map any fault. Used on the unserviceable/fatal early-kill path so a detached VA space being
    /// torn down is ignored (`Lookup::VaSpace(pdb)`) instead of queuing a kill.
    fn va_space_attached(&mut self, _pdb: u64) -> bool {
        true
    }
    /// The block service of the replayable servicer (`r620_service::ServiceIo::service_fault`).
    fn service_fault(&mut self, pdb: u64, f: &Fault) -> Serviced;
    /// `clear_faulted_register_on_gpu`: the CHRAM clear and the doorbell of `ch` for a fault of `engine` (every push
    /// of the service was waited for). Err: the FAULTED bit never showed (bounded), or a register access failed.
    fn clear_faulted(&mut self, ch: &NrChannel, engine: EngineType) -> Result<(), ClearError>;
    /// `schedule_kill_channel` (uvm_gpu_non_replayable_faults.c:572-603): the packet goes to the kill work, which
    /// reports it to RM ([`KillQueue`]). False: it could not be queued (the queue is full; counted).
    fn kill(&mut self, ch: &NrChannel, packet: &[u32; 8]) -> bool;
}

/// Why a clear did not happen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClearError {
    /// The fault's engine is neither CE nor HOST.
    Engine,
    /// No PRI bases are known for the channel's runlist.
    NoRunlist,
    /// The FAULTED bit was not seen within the bound (stock's `UVM_SPIN_WHILE` spins until it is).
    NotFaulted,
    /// A BAR0 access was refused.
    Register,
}

/// What became of one non-replayable fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NrOutcome {
    /// Ignored, no kill (`service_fault_once` returning NV_OK without servicing, uvm_gpu_non_replayable_faults.c:
    /// 720-739, 754-768, 826): no retained channel has the instance pointer ([`Lookup::UnknownInstance`]), or none in
    /// its VA space ([`Lookup::NoSubcontextVaSpace`]); or its VA space, rooted at the PDB, is being destroyed
    /// ([`Lookup::VaSpace`]: [`NrIo::va_space_attached`] returned false or [`Serviced::Gone`]).
    Ignored(Lookup),
    /// Serviced in its block and the channel cleared.
    Serviced(NrChannel),
    /// A fatal/unserviceable fault, or outside any managed block: kill newly queued in [`KillQueue`].
    Killed(NrChannel),
    /// A fatal/unserviceable fault, or outside any managed block: a kill was already scheduled for this registration.
    KillAlreadyScheduled(NrChannel),
    /// A fatal/unserviceable fault, or outside any managed block: [`NrIo::kill`] rejected enqueue (e.g., queue full);
    /// the channel stays unmarked in [`InstanceTable`] so a subsequent fault can retry.
    KillRejected(NrChannel),
    /// Serviced, but the clear failed: kill scheduling attempted (preserving original `ClearError` and [`KillSchedule`]).
    ClearFailed(NrChannel, ClearError, KillSchedule),
    /// The block service's invalidate did not complete: kill scheduling attempted (preserving original errno and [`KillSchedule`]).
    Failed(NrChannel, i32, KillSchedule),
}

fn kill_outcome(ch: NrChannel, ks: KillSchedule) -> NrOutcome {
    match ks {
        KillSchedule::Queued => NrOutcome::Killed(ch),
        KillSchedule::AlreadyScheduled => NrOutcome::KillAlreadyScheduled(ch),
        KillSchedule::Rejected => NrOutcome::KillRejected(ch),
    }
}

/// Whether a non-replayable fault `f` can be resolved by mapping its managed block (this driver maps
/// managed blocks only in system memory with `Protection::ReadWriteAtomic`, i.e., `RO = 0` and
/// `ATOMIC_DISABLE = 0`, and never upgrades permissions or migrates an already-mapped block).
///
/// Stock marks `fault_type >= UVM_FAULT_TYPE_FATAL` fatal at fetch (`uvm_gpu_non_replayable_faults.c:240`),
/// checks `uvm_va_block_check_logical_permissions(..., fault_entry->fault_access_type)` inside
/// `service_managed_fault_in_block_locked` (`:417-427`) — setting `fault_entry->is_fatal = true` so
/// `:808` skips `clear_faulted_on_gpu` and `:820-824` calls `schedule_kill_channel` — and restricts
/// non-replayable accesses to `{Read, Write, AtomicWeak, AtomicStrong}` (`uvm_gpu.c:1918-1934`,
/// `uvm_gpu_non_replayable_faults.c:607`, `uvm_turing_fault_buffer.c:267-291`).
///
/// Only virtual translation-missing faults (`InvalidPde`, `InvalidPte`) with a valid non-replayable
/// access type can be fixed by mapping the block; permission/atomic violations (`Atomic`, `Write`,
/// `Read`), fatal fault types (`>= PdeSize`), physical faults (`!is_virtual`), or prefetch/unknown
/// access types cannot be remedied on an already-mapped block and must route to kill instead of a
/// spurious clear/retry livelock.
pub const fn fault_serviceable(f: &Fault) -> bool {
    f.is_virtual
        && matches!(f.fault_type, FaultType::InvalidPde | FaultType::InvalidPte)
        && matches!(
            f.access,
            Access::Read | Access::Write | Access::AtomicWeak | Access::AtomicStrong
        )
}

/// `service_fault_once` (uvm_gpu_non_replayable_faults.c:707-837) for the packet `w`, in mode 3: the fault decoded
/// (`parse_fault_entry_common`, the same format as a replayable fault, uvm_turing_fault_buffer.c:440-448; fatal when
/// `fault_type >= UVM_FAULT_TYPE_FATAL`, :240), its VA space looked up in `table` and its channel found there by
/// instance pointer; a serviceable fault ([`fault_serviceable`]) serviced in its managed block then its channel
/// cleared; a fatal or unserviceable fault (permission/atomic violation or invalid access, matching
/// `uvm_va_block_check_logical_permissions` at :417-427 and :820-824), or one the block service does not take (no
/// managed block: `service_non_managed_fault` without ATS makes it fatal, :613-705), has its channel killed, once per
/// channel ([`schedule_kill`]). A fault whose VA space is being destroyed ([`Serviced::Gone`]) is ignored, as stock's
/// `exit_no_channel` (:754-768, 826).
pub fn service_one(
    io: &mut impl NrIo,
    table: &mut InstanceTable,
    ctx: &DecodeCtx,
    w: &[u32; 8],
) -> (Fault, NrOutcome) {
    let f = decode(w, ctx);
    let pdb = match lookup(table.entries(), &f) {
        Lookup::VaSpace(pdb) => pdb,
        how => return (f, NrOutcome::Ignored(how)),
    };
    let Some(i) = table.entries().iter().position(|e| {
        e.va_space == pdb && e.aperture == f.inst_aperture && e.inst_ptr == f.inst_ptr
    }) else {
        return (f, NrOutcome::Ignored(Lookup::UnknownInstance));
    };
    let e = table.entries()[i];
    let ch = NrChannel {
        chid: e.chid,
        runlist: e.runlist,
        pdb,
        token: table.token_at(i).unwrap_or(0),
        aperture: e.aperture,
        inst_ptr: e.inst_ptr,
        generation: table.generation_at(i).unwrap_or(0),
    };
    if !fault_serviceable(&f) {
        if !io.va_space_attached(pdb) {
            return (f, NrOutcome::Ignored(Lookup::VaSpace(pdb)));
        }
        let ks = schedule_kill(io, table, i, &ch, w);
        return (f, kill_outcome(ch, ks));
    }
    match io.service_fault(pdb, &f) {
        Serviced::Mapped => match io.clear_faulted(&ch, f.engine_type) {
            Ok(()) => (f, NrOutcome::Serviced(ch)),
            Err(e) => {
                let ks = schedule_kill(io, table, i, &ch, w);
                (f, NrOutcome::ClearFailed(ch, e, ks))
            }
        },
        Serviced::NotManaged => {
            let ks = schedule_kill(io, table, i, &ch, w);
            (f, kill_outcome(ch, ks))
        }
        // `uvm_gpu_va_space_get` failed: nothing serviced, nothing killed (exit_no_channel)
        Serviced::Gone => (f, NrOutcome::Ignored(Lookup::VaSpace(pdb))),
        Serviced::Failed(errno) => {
            let ks = schedule_kill(io, table, i, &ch, w);
            (f, NrOutcome::Failed(ch, errno, ks))
        }
    }
}

/// `schedule_kill_channel` (uvm_gpu_non_replayable_faults.c:572-603) for table entry `i`: returns
/// [`KillSchedule::AlreadyScheduled`] when a kill was queued in this registration's life already
/// (`kill_channel.scheduled`, :583-586), [`KillSchedule::Queued`] after `io.kill` accepts the packet and the
/// entry is marked, or [`KillSchedule::Rejected`] if the kill queue was full (entry left unmarked for retry).
fn schedule_kill(
    io: &mut impl NrIo,
    table: &mut InstanceTable,
    i: usize,
    ch: &NrChannel,
    w: &[u32; 8],
) -> KillSchedule {
    if table.killed(i) {
        return KillSchedule::AlreadyScheduled;
    }
    if io.kill(ch, w) {
        table.set_killed(i);
        KillSchedule::Queued
    } else {
        KillSchedule::Rejected
    }
}

// ---- the kill queue (schedule_kill_channel / kill_channel_delayed, uvm_gpu_non_replayable_faults.c:549-603) ----

/// The fatal non-replayable faults queued for the kill work at most: matches [`INSTANCE_TABLE_ENTRIES`]
/// (512, matching `ga10x_objects::MAX_CHAN`), as stock embeds one `kill_channel_q_item` per live
/// `uvm_user_channel_t` (`uvm_user_channel.h:206-215`, `uvm_gpu_non_replayable_faults.c:572-603`) so
/// every live channel can have a pending kill without overflowing; the instance table's `killed` flag
/// keeps it to at most one per channel life.
pub const KILL_QUEUE: usize = INSTANCE_TABLE_ENTRIES;

/// One queued kill: the channel registration's identity ([`NrChannel`]) and the packet RM gets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Kill {
    pub token: u64,
    pub aperture: Aperture,
    pub inst_ptr: u64,
    pub chid: u32,
    pub generation: u64,
    pub packet: [u32; 8],
}

/// The fatal non-replayable faults waiting for the kill work (stock: each channel's `kill_channel_q_item` on the
/// GPU's `kill_channel_q`). Stock retains the channel while its kill is queued (`uvm_user_channel_retain`, :594), so
/// RM's instance block cannot be reused before the report, and reports only while the channel is still attached to
/// its VA space (`kill_channel_delayed`, :555). Without a retainer here, a kill is dropped instead once its channel
/// leaves the instance table ([`KillQueue::purge`]), and checked again when the kill work takes it
/// ([`KillQueue::pop_valid`]). Valid all-zero.
#[derive(Clone, Copy, Debug)]
pub struct KillQueue {
    pub items: [Kill; KILL_QUEUE],
    pub len: u32,
    /// Kills not queued because the queue was full (since the kill work last took one).
    pub dropped: u32,
    /// Cumulative kills not queued because the queue was full (since [`KillQueue::reset`]).
    pub dropped_total: u64,
    /// Kills dropped because their channel left the table or RM no longer has it.
    pub stale: u64,
}

impl Default for KillQueue {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl KillQueue {
    pub const EMPTY: Self = Self {
        items: [Kill {
            token: 0,
            aperture: Aperture::Vid,
            inst_ptr: 0,
            chid: 0,
            generation: 0,
            packet: [0; 8],
        }; KILL_QUEUE],
        len: 0,
        dropped: 0,
        dropped_total: 0,
        stale: 0,
    };

    pub fn len(&self) -> usize {
        (self.len as usize).min(KILL_QUEUE)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Resets the queue and its per-registration counters.
    pub fn reset(&mut self) {
        self.len = 0;
        self.dropped = 0;
        self.dropped_total = 0;
        self.stale = 0;
    }

    fn has_exact(&self, ch: &NrChannel) -> bool {
        let n = self.len();
        self.items[..n].iter().any(|k| {
            k.generation == ch.generation
                && k.token == ch.token
                && k.aperture == ch.aperture
                && k.inst_ptr == ch.inst_ptr
                && k.chid == ch.chid
        })
    }

    /// `schedule_kill_channel` for `ch`: queued unless a kill of the same channel registration (matching
    /// `generation`, `token`, `aperture`, `inst_ptr`, `chid`) is queued already (then nothing changes, and true: it is
    /// queued). When the queue is full, first reclaims any provably stale entries superseded by `ch` (matching `token`
    /// or `(aperture, inst_ptr)` with a different `generation`) in order so replacing a registration never fails with
    /// spurious overflow. Returns `false` if the queue remains full (counted in `dropped` and `dropped_total`).
    pub fn push(&mut self, ch: &NrChannel, packet: &[u32; 8]) -> bool {
        if self.has_exact(ch) {
            return true;
        }
        let mut n = self.len();
        if n >= KILL_QUEUE {
            let mut write = 0usize;
            let mut gone = 0u32;
            for i in 0..n {
                let k = self.items[i];
                let superseded = k.generation != ch.generation
                    && (k.token == ch.token
                        || (k.aperture == ch.aperture && k.inst_ptr == ch.inst_ptr));
                if superseded {
                    gone += 1;
                } else {
                    if write != i {
                        self.items[write] = k;
                    }
                    write += 1;
                }
            }
            if gone > 0 {
                self.len = write as u32;
                self.stale = self.stale.saturating_add(u64::from(gone));
                n = write;
            }
        }
        if n >= KILL_QUEUE {
            self.dropped = self.dropped.saturating_add(1);
            self.dropped_total = self.dropped_total.saturating_add(1);
            return false;
        }
        let slot = &mut self.items[n];
        slot.token = ch.token;
        slot.aperture = ch.aperture;
        slot.inst_ptr = ch.inst_ptr;
        slot.chid = ch.chid;
        slot.generation = ch.generation;
        slot.packet = *packet;
        self.len = (n + 1) as u32;
        true
    }

    /// Like [`Self::push`], additionally reclaiming any stale entries across the entire `table` via [`Self::purge`]
    /// before rejecting a full queue.
    pub fn push_with_reclaim(
        &mut self,
        table: &InstanceTable,
        ch: &NrChannel,
        packet: &[u32; 8],
    ) -> bool {
        if self.has_exact(ch) {
            return true;
        }
        if self.len() >= KILL_QUEUE {
            let _ = self.purge(table);
        }
        self.push(ch, packet)
    }

    /// Drops queued kills whose channel registration is no longer live in `table`, compacting surviving items in
    /// their original relative order so [`Self::pop_valid`] preserves LIFO ordering among valid kills. Returns how
    /// many stale entries were purged.
    pub fn purge(&mut self, table: &InstanceTable) -> u32 {
        let n = self.len();
        let mut write = 0usize;
        let mut gone = 0u32;
        for i in 0..n {
            let k = self.items[i];
            if table.holds(k.token, k.aperture, k.inst_ptr, k.chid, k.generation) {
                if write != i {
                    self.items[write] = k;
                }
                write += 1;
            } else {
                gone += 1;
            }
        }
        self.len = write as u32;
        self.stale = self.stale.saturating_add(u64::from(gone));
        gone
    }

    /// The kill work's next report (the last queued first): a kill whose channel registration is still live in `table`
    /// and that `alive` (RM still has that channel) accepts; the others are dropped and counted on the way
    /// (`kill_channel_delayed` reports only while `user_channel->gpu_va_space` is set, :555).
    pub fn pop_valid(
        &mut self,
        table: &InstanceTable,
        mut alive: impl FnMut(&Kill) -> bool,
    ) -> Option<Kill> {
        while !self.is_empty() {
            let n = self.len() - 1;
            let k = self.items[n];
            self.len = n as u32;
            if table.holds(k.token, k.aperture, k.inst_ptr, k.chid, k.generation) && alive(&k) {
                return Some(k);
            }
            self.stale = self.stale.saturating_add(1);
        }
        None
    }
}

/// Records one device-info engine's runlist PRI bases into `out[..*len]`, skipping non-host / stubbed
/// entries whose `runlist_pri_base` or `chram_pri_base` is zero (e.g., `NVJPEG2` duplicates on a
/// host-driven runlist, `kernel_fifo.c:2260`) and deduplicating by `runlist` (keeping the first valid
/// entry in table order, `kfifoEngineInfoXlate_GM107`, `kernel_fifo_gm107.c:709-758`).
///
/// Returns `false` only when a new distinct valid runlist could not fit in `out` (overflow).
pub fn push_bases(out: &mut [RunlistBases], len: &mut usize, b: RunlistBases) -> bool {
    if b.runlist_pri_base == 0 || b.chram_pri_base == 0 {
        return true;
    }
    let n = (*len).min(out.len());
    if out[..n].iter().any(|e| e.runlist == b.runlist) {
        return true;
    }
    if n >= out.len() {
        return false;
    }
    // one field at a time (no array copy / memcpy in the kernel object)
    let slot = &mut out[n];
    slot.runlist = b.runlist;
    slot.runlist_pri_base = b.runlist_pri_base;
    slot.chram_pri_base = b.chram_pri_base;
    *len = n + 1;
    true
}

/// The first valid (non-zero `runlist_pri_base` and `chram_pri_base`) PRI bases of `runlist` among
/// `bases` (the device info table's engines in table order). Zero-base entries are skipped so a
/// non-host duplicate cannot shadow a valid host-driven engine on the same runlist.
pub fn bases_of(bases: &[RunlistBases], runlist: u32) -> Option<RunlistBases> {
    bases
        .iter()
        .copied()
        .find(|b| b.runlist == runlist && b.runlist_pri_base != 0 && b.chram_pri_base != 0)
}

#[cfg(test)]
mod r13_tests {
    extern crate alloc;
    use super::*;
    use alloc::vec;

    #[test]
    fn register_header_word_zeroing_clears_all_24032_bytes() {
        let geo = ShadowGeometry::new(0x10_0000, 0x1000).unwrap();
        let mut buf = vec![0xa5u8; REGISTER_SHADOW_PARAMS];
        let queue_dma = 0x0000_0002_3456_7000u64;
        assert_eq!(register_header(&mut buf, queue_dma, &geo), Some(()));
        assert_eq!(
            u64::from_le_bytes(
                buf[REGISTER_QUEUE_OFFSET..REGISTER_QUEUE_OFFSET + 8]
                    .try_into()
                    .unwrap()
            ),
            queue_dma
        );
        assert_eq!(
            u32::from_le_bytes(
                buf[REGISTER_SIZE_OFFSET..REGISTER_SIZE_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            geo.size
        );
        assert_eq!(
            u32::from_le_bytes(
                buf[REGISTER_METADATA_SIZE_OFFSET..REGISTER_METADATA_SIZE_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            geo.metadata_size
        );
        assert_eq!(
            u32::from_le_bytes(
                buf[REGISTER_TYPE_OFFSET..REGISTER_TYPE_OFFSET + 4]
                    .try_into()
                    .unwrap()
            ),
            FAULT_BUFFER_NON_REPLAYABLE
        );
        // Every byte outside the written header fields (including the entire 3000-entry PTE array) must be 0.
        for (i, &b) in buf.iter().enumerate() {
            let in_header = (REGISTER_QUEUE_OFFSET..REGISTER_QUEUE_OFFSET + 8).contains(&i)
                || (REGISTER_SIZE_OFFSET..REGISTER_SIZE_OFFSET + 4).contains(&i)
                || (REGISTER_METADATA_SIZE_OFFSET..REGISTER_METADATA_SIZE_OFFSET + 4).contains(&i)
                || (REGISTER_TYPE_OFFSET..REGISTER_TYPE_OFFSET + 4).contains(&i);
            if !in_header {
                assert_eq!(b, 0, "non-zero stale byte at offset {i}");
            }
        }
    }

    #[test]
    fn zero_bytes_u64_clears_aligned_and_tail_lengths() {
        for len in [0usize, 1, 7, 8, 9, 15, 16, 23] {
            let mut buf = vec![0x5au8; len];
            zero_bytes_u64(&mut buf);
            assert!(buf.iter().all(|&b| b == 0), "stale byte in len={len}");
        }
    }
}
