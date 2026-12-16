//! The R620 GPU's replayable fault buffer registered and serviced cancel-only, managed plan stage S3 step b
//! (`uvm_r620_faults=2`), as pure code: the REGISTER / UNREGISTER controls
//! with the buffer's pages, the instance table the fault handler looks channels up in, and one poll pass of the
//! servicer. The kernel side supplies the memory, the BAR0 accesses, the UVM kernel channel's
//! pushes and the locks.
//!
//! Stock paths: `kernel-open/nvidia-uvm/...` and `src/nvidia/...` of open-gpu-kernel-modules 620.73.04.
//! - CPU-RM's side of the buffer: `kgmmuFaultBufferReplayableAllocate_IMPL` (kern_gmmu.c:1218-1318: allocate, the
//!   REGISTER parameters on the heap, the control on the internal client and subdevice) and
//!   `kgmmuFaultBufferReplayableDestroy_IMPL` (:1320-1380: UNREGISTER, no parameters, then the free), reached from the
//!   MMU_FAULT_BUFFER object's constructor and destructor (mmu_fault_buffer.c:34-81), which pass the object's
//!   client and handle as data; GSP-RM's handler only records them (`kgmmuFaultBufferReplayableSetup_IMPL`,
//!   kern_gmmu.c:3260-3307).
//! - UVM's side: `fault_buffer_init_replayable_faults` (uvm_gpu_replayable_faults.c:140-221: `max_batch_size`, the
//!   cached GET/PUT, prefetch faults enabled) and `fault_buffer_deinit_replayable_faults` (:223-245: prefetch faults
//!   enabled again before the buffer goes); the bottom half `uvm_parent_gpu_service_replayable_faults` (:2988-3108),
//!   which runs only while `uvm_parent_gpu_replayable_faults_pending` (:312-334; uvm_gpu_isr.c:86-120).
//!
//! Mode 3 (managed plan stage S4a, [`ServiceState::servicing`]) first offers every non-fatal fault to the driver's block
//! service ([`ServiceIo::service_fault`]: the block of the faulting VA space's owner mapped in that tree, a pushed MAP
//! invalidate), which stock's `service_fault_batch_dispatch` does for a fault inside a VA range (:2028-2135); what the
//! driver does not service is handled as below, and the batch's replay lets the serviced faults retry.
//!
//! Mode 2's service is cancel-only: no VA range is serviced (managed ranges stay eagerly mapped with `uvm_managed=1`, so
//! a managed access never faults), so every fault is handled as one on an address outside any VA range: a prefetch
//! fault is counted as an invalid prefetch and never cancelled (`mark_fault_invalid_prefetch` :1221-1235,
//! `service_fault_batch_fatal` :1736-1756), every other fault is fatal with `UVM_FAULT_CANCEL_VA_MODE_ALL`
//! (`service_fault_batch_dispatch` :2028-2135) and cancelled with stock's precise cancel
//! (`service_fault_batch_for_cancel` :2138-2318: flush, replay, fetch again, then `cancel_fault_precise_va`
//! :426-472 for the faults that came back), so a fault whose PTE became valid meanwhile is replayed, not cancelled.
#![forbid(unsafe_code)]

use super::r620_faults::{
    lookup, zero_bytes_u64, Access, Aperture, Batch, DecodeCtx, Fault, FaultHw, FetchEnd,
    FetchMode, Geometry, InstanceEntry, Lookup, Ring, FAULT_BUFFER_MAX_PAGES,
    GMMU_REGISTER_FAULT_BUFFER_CMD, GMMU_REGISTER_FAULT_BUFFER_PARAMS,
    GMMU_UNREGISTER_FAULT_BUFFER_CMD, MAX_BATCH, MAX_BATCHES_PER_SERVICE, PAGE_SIZE,
    PRF_FILTER_MASK, PRF_FILTER_SEND_ALL, PRF_FILTER_SEND_NONE,
};
use crate::le;

/// `UVM_VA_BLOCK_SIZE` (2 MiB) for block-coalesced fault batching (`service_fault_batch_block_locked`).
pub const BLOCK_BYTES: u64 = 2 * 1024 * 1024;
/// Number of 4 KiB pages in one 2 MiB VA block.
pub const PAGES_PER_BLOCK: usize = (BLOCK_BYTES / PAGE_SIZE) as usize;

/// Aligns a fault VA down to its 2 MiB VA-block window.
#[inline]
pub const fn block_align_down(addr: u64) -> u64 {
    addr & !(BLOCK_BYTES - 1)
}

/// Compact 512-bit page mask covering one 2 MiB VA-block window (512 × 4 KiB pages) for
/// [`ServiceIo::service_fault_block`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockPageMask {
    pub words: [u64; 8],
}

impl BlockPageMask {
    pub const fn empty() -> Self {
        Self { words: [0; 8] }
    }

    #[inline]
    pub fn set(&mut self, page: usize) {
        if page < PAGES_PER_BLOCK {
            self.words[page >> 6] |= 1u64 << (page & 63);
        }
    }

    #[inline]
    pub const fn test(&self, page: usize) -> bool {
        if page < PAGES_PER_BLOCK {
            (self.words[page >> 6] >> (page & 63)) & 1 != 0
        } else {
            false
        }
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        (self.words[0]
            | self.words[1]
            | self.words[2]
            | self.words[3]
            | self.words[4]
            | self.words[5]
            | self.words[6]
            | self.words[7])
            == 0
    }

    #[inline]
    pub const fn is_subset_of(&self, other: &Self) -> bool {
        let mut i = 0;
        while i < 8 {
            if (self.words[i] & !other.words[i]) != 0 {
                return false;
            }
            i += 1;
        }
        true
    }
}

/// Physical memory aperture for host cancel/replay pushes (`uvm_aperture_t`, `uvm_hal_types.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PhysAperture {
    Vid,
    Sys,
}

/// `uvm_gpu_phys_address_t` (`uvm_hal_types.h:168-174`): physical address + aperture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Phys {
    pub address: u64,
    pub aperture: PhysAperture,
}

/// `uvm_fault_replay_type_t` (`uvm_hal_types.h:535-545`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Replay {
    Start,
    StartAckAll,
}

/// `uvm_fault_cancel_va_mode_t` (`uvm_hal_types.h:342-351`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelVaMode {
    All,
    WriteAndAtomic,
}

// ---- REGISTER / UNREGISTER (kern_gmmu.c:1218-1380, ctrl2080internal.h:1811-1851) ----

/// `hClient` of the REGISTER parameters: the reserved UVM kernel client handle, as stock passes the
/// client of UVM's MMU_FAULT_BUFFER object (mmu_fault_buffer.c:44, 59-61). GSP-RM only records it
/// (`hFaultBufferClient`, kern_gmmu.c:3300-3301) for its event lookups (kern_gmmu_tu102.c:274).
pub const FAULT_BUFFER_CLIENT: u32 = 0xc1e0_f003;
/// `hObject` of the REGISTER parameters: a handle of the UVM kernel channel's object range
/// (`uvm_channel::handle`, after `UVM_SW` 0xbaba_0065) that is never allocated, so it names no object in GSP-RM.
/// Stock never sends the MMU_FAULT_BUFFER object to GSP-RM either (CPU-RM's object, mmu_fault_buffer.c:34-70; the
/// handle travels as data only).
pub const FAULT_BUFFER_OBJECT: u32 = 0xbaba_0066;
/// `faultBufferPteArray` of the parameters (ctrl2080internal.h:1840): 8-aligned, after `faultBufferSize` at 8.
pub const REGISTER_PTE_OFFSET: usize = 16;

/// Why the buffer was not registered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisterFail {
    /// The pages could not be allocated (an errno); nothing to free.
    Alloc(i32),
    /// More pages than the parameters hold: CPU-RM's NV_ERR_BUFFER_TOO_SMALL (kern_gmmu.c:1267-1273); freed.
    TooManyPages(u32),
    /// A page had no DMA address (its index); freed.
    Dma(u32),
    /// The parameter buffer is shorter than 2064 bytes; checked before allocation, nothing to free.
    Params,
    /// GSP-RM refused the control (its status); freed, as stock frees on a refused control (kern_gmmu.c:1290-1295).
    Status(u32),
    /// No answer (the transport's errno): GSP-RM may have taken the buffer, so its pages are kept (deviation:
    /// stock's RPC either answers or fails the GPU).
    NoAnswer(i32),
}

impl RegisterFail {
    /// Whether the pages were freed (else they were never allocated or stay with the caller:
    /// `BufferIo::free_pages` was not called).
    pub const fn freed(self) -> bool {
        !matches!(self, Self::Alloc(_) | Self::Params | Self::NoAnswer(_))
    }
}

/// How UNREGISTER ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unregistered {
    /// Status 0: the pages were freed.
    Freed,
    /// A non-zero RM status: the pages are kept (plan: "If it fails, keep the pages"; deviation from stock, which
    /// logs and frees, kern_gmmu.c:1352-1357 and 1374-1378).
    Refused(u32),
    /// No answer (errno): the pages are kept.
    NoAnswer(i32),
}

/// What the registration asks of the driver.
pub trait BufferIo {
    /// `pRmApi->Control(pRmApi, hInternalClient, hInternalSubdevice, cmd, params, len)`: the RM status, or an errno
    /// when nothing came back.
    fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32>;
    /// `kgmmuFaultBufferAlloc` (kern_gmmu.c:1150-1192) for the replayable buffer: `pages` 4 KiB pages of system memory,
    /// CPU-cached, GPU-uncached (`kgmmuFaultBufferGetAddressSpace` ADDR_SYSMEM + NV_MEMORY_CACHED, kern_gmmu.c:
    /// 1033-1039; `kgmmuFaultBufferCreateMemDesc`, :1066-1124: not contiguous, GPU UNCACHED, 4 KiB GPU pages), zeroed,
    /// with a CPU mapping and a DMA mapping per page for the GPU.
    fn alloc_pages(&mut self, pages: u32) -> Result<(), i32>;
    /// The GPU address of page `index` (`memdescGetPtePhysAddrs(.., AT_GPU, ..)`, kern_gmmu.c:1275-1277).
    fn page_dma(&mut self, index: u32) -> Option<u64>;
    /// Batched GPU DMA addresses for `out.len()` contiguous pages starting at `start_page`.
    /// Default falls back to per-page [`Self::page_dma`]; returns `Err(failed_index)` on error.
    fn page_dma_batch(&mut self, start_page: u32, out: &mut [u64]) -> Result<(), u32> {
        for (i, slot) in out.iter_mut().enumerate() {
            let idx = start_page.checked_add(i as u32).ok_or(u32::MAX)?;
            *slot = self.page_dma(idx).ok_or(idx)?;
        }
        Ok(())
    }
    /// `kgmmuFaultBufferFree` (kern_gmmu.c:1194-1216).
    fn free_pages(&mut self);
}

/// `NV2080_CTRL_INTERNAL_GMMU_REGISTER_FAULT_BUFFER_PARAMS` (ctrl2080internal.h:1836-1841) in `p`: every byte zeroed
/// (`portMemSet`, kern_gmmu.c:1265), `hClient` at 0, `hObject` at 4, `faultBufferSize` at 8, then `ptes` from 16
/// (kern_gmmu.c:1275-1281). `None`: `p` is shorter than 2064 bytes or `ptes` longer than 256.
pub fn register_params(
    p: &mut [u8],
    client: u32,
    object: u32,
    size: u32,
    ptes: impl ExactSizeIterator<Item = u64>,
) -> Option<()> {
    if p.len() < GMMU_REGISTER_FAULT_BUFFER_PARAMS || ptes.len() > FAULT_BUFFER_MAX_PAGES as usize {
        return None;
    }
    let p = &mut p[..GMMU_REGISTER_FAULT_BUFFER_PARAMS];
    zero_bytes_u64(p);
    le::idx::put_u32(p, 0, client);
    le::idx::put_u32(p, 4, object);
    le::idx::put_u32(p, 8, size);
    for (i, pte) in ptes.enumerate() {
        let at = REGISTER_PTE_OFFSET + 8 * i;
        le::idx::put_u64(p, at, pte);
    }
    Some(())
}

/// `kgmmuFaultBufferReplayableAllocate_IMPL` (kern_gmmu.c:1218-1318) on a GSP client: the buffer of `geo`
/// allocated, the parameters built in `params` (2064 bytes, the caller's heap: over the kernel's stack limit) with
/// [`FAULT_BUFFER_CLIENT`] / [`FAULT_BUFFER_OBJECT`] and every page's GPU address, then
/// `NV2080_CTRL_CMD_INTERNAL_GMMU_REGISTER_FAULT_BUFFER` on GSP-RM's internal client and subdevice. A refused control
/// frees the pages ([`RegisterFail::freed`]).
pub fn register(
    io: &mut impl BufferIo,
    geo: &Geometry,
    params: &mut [u8],
) -> Result<(), RegisterFail> {
    if params.len() < GMMU_REGISTER_FAULT_BUFFER_PARAMS {
        return Err(RegisterFail::Params);
    }
    io.alloc_pages(geo.pages).map_err(RegisterFail::Alloc)?;
    if geo.pages > FAULT_BUFFER_MAX_PAGES {
        io.free_pages();
        return Err(RegisterFail::TooManyPages(geo.pages));
    }
    // the header first (every byte zeroed), then each page's address straight into the parameters: no page array on
    // the stack (2 KiB, over the kernel's frame limit). `params.len() >= GMMU_REGISTER_FAULT_BUFFER_PARAMS` was
    // already checked above and `ptes` is empty, so `register_params` always succeeds here.
    let _ = register_params(
        params,
        FAULT_BUFFER_CLIENT,
        FAULT_BUFFER_OBJECT,
        geo.size,
        core::iter::empty(),
    );
    if let Err(failed_idx) = fill_register_ptes(io, params, geo.pages) {
        io.free_pages();
        return Err(RegisterFail::Dma(failed_idx));
    }
    match io.internal_control(
        GMMU_REGISTER_FAULT_BUFFER_CMD,
        &mut params[..GMMU_REGISTER_FAULT_BUFFER_PARAMS],
    ) {
        Ok(0) => Ok(()),
        Ok(st) => {
            io.free_pages();
            Err(RegisterFail::Status(st))
        }
        Err(e) => Err(RegisterFail::NoAnswer(e)),
    }
}

#[inline(never)]
fn fill_register_ptes(io: &mut impl BufferIo, params: &mut [u8], pages: u32) -> Result<(), u32> {
    // Avoid lowering stack buffer init to a bulk `memset` libcall in the kernel object.
    let mut chunk = [core::hint::black_box(0u64); 64];
    let mut start = 0u32;
    while start < pages {
        let n = (pages - start).min(chunk.len() as u32) as usize;
        io.page_dma_batch(start, &mut chunk[..n])?;
        for (i, &dma) in chunk[..n].iter().enumerate() {
            let at = REGISTER_PTE_OFFSET + 8 * (start as usize + i);
            le::idx::put_u64(params, at, dma);
        }
        start += n as u32;
    }
    Ok(())
}

/// Why a UVM_REGISTER_GPU does not register the buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    /// `uvm_r620_faults` is neither 2 nor 3 (the mode [`super::r620_faults::service_mode`] gave).
    NotMode2,
    /// The buffer is registered already (stock: one per GPU, `NV_ERR_NOT_SUPPORTED` for a second, kern_gmmu.c:
    /// 1238-1242).
    Registered,
    /// A registration failed in this session: not tried again until the next.
    FailedThisSession,
    /// The UVM kernel channel is not Ready: the servicer could not cancel or replay anything.
    ChannelNotReady,
    /// The probe gave no registrable size (U3).
    Unfit,
}

/// Whether this UVM_REGISTER_GPU registers the buffer (plan S3 mode 2, and S4a's mode 3: at the first registration
/// once the UVM kernel channel is Ready), and with which geometry: the probe's (`GmmuStaticInfo::replayable`).
pub fn may_register(
    mode: u32,
    channel_ready: bool,
    registered: bool,
    failed: bool,
    geo: Option<Result<Geometry, super::r620_faults::Unfit>>,
) -> Result<Geometry, Hold> {
    if mode != 2 && mode != 3 {
        return Err(Hold::NotMode2);
    }
    if registered {
        return Err(Hold::Registered);
    }
    if failed {
        return Err(Hold::FailedThisSession);
    }
    if !channel_ready {
        return Err(Hold::ChannelNotReady);
    }
    match geo {
        Some(Ok(g)) => Ok(g),
        _ => Err(Hold::Unfit),
    }
}

/// `kgmmuFaultBufferReplayableDestroy_IMPL` (kern_gmmu.c:1320-1380) on a GSP client:
/// `NV2080_CTRL_CMD_INTERNAL_GMMU_UNREGISTER_FAULT_BUFFER` with no parameters (`NULL, 0`, :1347-1351), then the
/// pages go, only when GSP-RM answered 0.
pub fn unregister(io: &mut impl BufferIo) -> Unregistered {
    match io.internal_control(GMMU_UNREGISTER_FAULT_BUFFER_CMD, &mut []) {
        Ok(0) => {
            io.free_pages();
            Unregistered::Freed
        }
        Ok(st) => Unregistered::Refused(st),
        Err(e) => Unregistered::NoAnswer(e),
    }
}

// ---- the instance table (uvm_gpu.c:3518-3631, 3779-3895; uvm_user_channel.c:684, 797-840) ----

/// How many retained channels the table holds at once (stock's is a radix tree without bound). A channel past them
/// is not entered ([`InstanceTable::insert`] answers false); its faults find no VA space and are cancelled
/// globally.
pub const INSTANCE_TABLE_ENTRIES: usize = 512;

/// The fault handler's instance table of one GPU (`parent_gpu->instance_ptr_table`): every retained channel's
/// [`InstanceEntry`] (its `va_space` is the PDB of its GPU VA space's page tree), keyed by the channel's token. Valid
/// all-zero (empty); large, so it lives on the heap in the kernel.
#[derive(Clone, Copy, Debug)]
pub struct InstanceTable {
    pub tokens: [u64; INSTANCE_TABLE_ENTRIES],
    pub entries: [InstanceEntry; INSTANCE_TABLE_ENTRIES],
    /// The channel runs on GR (`UVM_GPU_CHANNEL_ENGINE_TYPE_GR`): only those flush the replayable buffer at their
    /// release (uvm_va_space.c:2056-2061).
    pub gr: [bool; INSTANCE_TABLE_ENTRIES],
    /// A fatal non-replayable fault of the channel was queued for the kill work in this entry's life:
    /// `user_channel->kill_channel.scheduled` (uvm_gpu_non_replayable_faults.c:584-587), set once and never cleared, so
    /// a later packet of the same channel never sends a second REPORT (managed plan S4a).
    pub killed: [bool; INSTANCE_TABLE_ENTRIES],
    /// Monotonic per-registration generation (never 0 for a live entry) so queued kills cannot alias a reused
    /// `(token, aperture, inst_ptr, chid)` tuple after channel teardown and re-registration.
    pub generations: [u64; INSTANCE_TABLE_ENTRIES],
    next_generation: u64,
    pub len: u32,
}

impl Default for InstanceTable {
    fn default() -> Self {
        Self {
            tokens: [0; INSTANCE_TABLE_ENTRIES],
            entries: [InstanceEntry::default(); INSTANCE_TABLE_ENTRIES],
            gr: [false; INSTANCE_TABLE_ENTRIES],
            killed: [false; INSTANCE_TABLE_ENTRIES],
            generations: [0; INSTANCE_TABLE_ENTRIES],
            next_generation: 0,
            len: 0,
        }
    }
}

impl InstanceTable {
    /// The live entries (what [`lookup`] searches).
    pub fn entries(&self) -> &[InstanceEntry] {
        &self.entries[..(self.len as usize).min(INSTANCE_TABLE_ENTRIES)]
    }

    fn swap_remove(&mut self, i: usize) {
        let last = self.len as usize - 1;
        self.tokens[i] = self.tokens[last];
        self.entries[i] = self.entries[last];
        self.gr[i] = self.gr[last];
        self.killed[i] = self.killed[last];
        self.generations[i] = self.generations[last];
        self.len -= 1;
    }

    /// The token of live entry `i`.
    pub fn token_at(&self, i: usize) -> Option<u64> {
        (i < self.entries().len()).then(|| self.tokens[i])
    }

    /// The registration generation of live entry `i`.
    pub fn generation_at(&self, i: usize) -> Option<u64> {
        (i < self.entries().len()).then(|| self.generations[i])
    }

    /// The live entry of the channel `token`, if it is entered.
    pub fn entry_of(&self, token: u64) -> Option<&InstanceEntry> {
        let i = self.tokens[..self.entries().len()]
            .iter()
            .position(|&t| t == token)?;
        Some(&self.entries[i])
    }

    /// Whether the channel registration `(token, aperture, inst_ptr, chid, generation)` is still live:
    /// stock reports a queued kill only while the same channel registration is still attached to its GPU VA space
    /// (`user_channel->gpu_va_space`, kill_channel_delayed, uvm_gpu_non_replayable_faults.c:549-565, cleared by
    /// `uvm_user_channel_detach`, uvm_user_channel.c:837).
    pub fn holds(
        &self,
        token: u64,
        aperture: Aperture,
        inst_ptr: u64,
        chid: u32,
        generation: u64,
    ) -> bool {
        if generation == 0 {
            return false;
        }
        let Some(i) = self.tokens[..self.entries().len()]
            .iter()
            .position(|&t| t == token)
        else {
            return false;
        };
        let e = &self.entries[i];
        self.generations[i] == generation
            && e.aperture == aperture
            && e.inst_ptr == inst_ptr
            && e.chid == chid
    }

    /// Whether live entry `i` had a kill queued in its life.
    pub fn killed(&self, i: usize) -> bool {
        i < self.entries().len() && self.killed[i]
    }

    /// Live entry `i` had a kill queued (`kill_channel.scheduled = true`).
    pub fn set_killed(&mut self, i: usize) {
        if i < self.entries().len() {
            self.killed[i] = true;
        }
    }

    /// `uvm_parent_gpu_add_user_channel` (uvm_gpu.c:3736, called at uvm_user_channel.c:684): the channel `token`
    /// enters with `entry`. An entry with the same token, or with the same instance pointer (a channel that went
    /// without its release, its instance block reused), is replaced: the newest channel owns an instance pointer.
    /// False: the table is full, nothing entered.
    pub fn insert(&mut self, token: u64, entry: InstanceEntry, gr: bool) -> bool {
        let mut i = 0;
        while i < self.len as usize {
            let e = &self.entries[i];
            if self.tokens[i] == token
                || (e.aperture == entry.aperture && e.inst_ptr == entry.inst_ptr)
            {
                self.swap_remove(i);
            } else {
                i += 1;
            }
        }
        let n = self.len as usize;
        if n >= INSTANCE_TABLE_ENTRIES {
            return false;
        }
        self.next_generation = self.next_generation.wrapping_add(1);
        if self.next_generation == 0 {
            self.next_generation = 1;
        }
        self.tokens[n] = token;
        self.entries[n] = entry;
        self.gr[n] = gr;
        self.killed[n] = false;
        self.generations[n] = self.next_generation;
        self.len += 1;
        true
    }

    /// `uvm_parent_gpu_remove_user_channel` (uvm_user_channel.c:815-821): the channel `token` leaves; its entry and
    /// whether it ran on GR, `None` when it was not in the table.
    pub fn remove(&mut self, token: u64) -> Option<(InstanceEntry, bool)> {
        let i = self.tokens[..self.len as usize]
            .iter()
            .position(|&t| t == token)?;
        let out = (self.entries[i], self.gr[i]);
        self.swap_remove(i);
        Some(out)
    }

    /// Every entry of the GPU VA space whose page tree is rooted at `pdb` leaves (a tree destroyed with channels still
    /// entered); how many.
    pub fn remove_pdb(&mut self, pdb: u64) -> u32 {
        let mut n = 0;
        let mut i = 0;
        while i < self.len as usize {
            if self.entries[i].va_space == pdb {
                self.swap_remove(i);
                n += 1;
            } else {
                i += 1;
            }
        }
        n
    }

    /// Every channel of the RM client `client` leaves (tokens are `client << 32 | object`): RM freed the client, and with
    /// it the channels' instance blocks, before UVM released them (a process whose RM file closed before its UVM file).
    /// How many left, and whether one of them ran on GR.
    pub fn remove_client(&mut self, client: u32) -> (u32, bool) {
        let (mut n, mut gr) = (0, false);
        let mut i = 0;
        while i < self.len as usize {
            if (self.tokens[i] >> 32) as u32 == client {
                gr |= self.gr[i];
                self.swap_remove(i);
                n += 1;
            } else {
                i += 1;
            }
        }
        (n, gr)
    }

    /// Whether a channel of the GPU VA space rooted at `pdb` is entered (`uvm_gpu_va_space_get` finds it).
    pub fn has_pdb(&self, pdb: u64) -> bool {
        self.entries().iter().any(|e| e.va_space == pdb)
    }

    pub fn clear(&mut self) {
        self.len = 0;
    }
}

// ---- locks ----

/// The locks of the driver a fault-service caller may meet. The poller (the delayed work) holds [`Lock::Service`]
/// (stock's `isr.replayable_faults.service_lock`) for its pass and takes [`Lock::Producer`] (the UVM kernel
/// channel's ring producer) per push and per poll; it never takes the RM API node's lock, `nv_rs_uvm_lock` or the
/// runtime worker (managed plan S3), which the release paths hold while they wait for the service lock. With
/// `uvm_r620_faults=3` (plan S4a) it also services a fault inside a managed block: `managed_sem` for reading
/// ([`Lock::ManagedRead`], stock's `va_space` lock taken for reading in `service_fault_batch`,
/// uvm_gpu_replayable_faults.c:2336-2345), the block's hashed mutex ([`Lock::Block`], `va_block->lock`,
/// uvm_gpu_replayable_faults.c:1606) and the page-tree leaf lock ([`Lock::Pt`]), in that order; never `managed_sem` for
/// writing ([`Lock::ManagedWrite`], whose holders may wait for a runtime-worker invalidate). The whole order is
/// `super::lock_order`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lock {
    Service,
    Producer,
    RmapiNode,
    Uvm,
    Worker,
    ManagedRead,
    ManagedWrite,
    Block,
    Pt,
    VramPool,
}

/// Whether a [`ServiceIo`] that takes `takes` may serve the poller: the producer, and for servicing `managed_sem` for
/// reading, a block mutex, the page-tree lock, and the strict leaf VRAM pool spinlock; nothing that may wait for an
/// RPC or for the poller itself.
pub const fn poller_safe(takes: &[Lock]) -> bool {
    let mut i = 0;
    while i < takes.len() {
        if !matches!(
            takes[i],
            Lock::Producer | Lock::ManagedRead | Lock::Block | Lock::Pt | Lock::VramPool
        ) {
            return false;
        }
        i += 1;
    }
    true
}

/// Proof that the caller holds the service lock (stock's `uvm_parent_gpu_replayable_faults_isr_lock`): every
/// service entry point takes one. Made only by the code that took the lock.
#[derive(Debug)]
pub struct ServiceLock {
    _held: (),
}

impl ServiceLock {
    /// The caller took the service lock and holds it for as long as this token lives.
    pub const fn taken() -> Self {
        Self { _held: () }
    }
}

// ---- the servicer ----

/// `UVM_PERF_FAULT_REPLAY_UPDATE_PUT_RATIO_DEFAULT` (uvm_gpu_replayable_faults.c:86).
pub const REPLAY_UPDATE_PUT_RATIO: u32 = 50;
/// `UVM_PERF_REENABLE_PREFETCH_FAULTS_LAPSE_MSEC_DEFAULT` (uvm_gpu_replayable_faults.c:65).
pub const REENABLE_PREFETCH_FAULTS_LAPSE_MS: u64 = 1000;
/// The most fetches one pass makes, counting the ones stock's loop does not count (a flush after a translation
/// failure continues without counting a batch, uvm_gpu_replayable_faults.c:3026-3027). Deviation (bounded): stock's
/// bottom half loops while such flushes keep finding entries; here the pass ends and the next one continues.
pub const MAX_FETCHES_PER_PASS: u32 = 4 * MAX_BATCHES_PER_SERVICE;
/// The aperture of UVM's page directories on the R620 GPU: its page trees are in coherent system memory
/// (`uvm_channel::invalidate_pdb`), as the cancel's PDB needs it (uvm_turing_host.c:623-628).
pub const PDB_APERTURE: PhysAperture = PhysAperture::Sys;

/// A push the servicer asks of the UVM kernel channel, for the kernel side's notes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cancel {
    /// `push_cancel_on_gpu_global` (uvm_gpu_replayable_faults.c:419-424) of the fault's instance: no VA space for it.
    Global(Lookup),
    /// `cancel_fault_precise_va` (:426-472) in the GPU VA space rooted at this PDB.
    Va(u64),
}

/// What the servicer tells the kernel side (its klog).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event<'a> {
    /// A fault was cancelled (or its global cancel pushed).
    Cancelled(&'a Fault, Cancel),
    /// Prefetch faults were disabled (`true`: enabled again), with the batch's invalid prefetch count.
    Prefetch(bool, u32),
    /// Mode 3: a fault inside a managed block of the VA space rooted at this PDB was serviced (its block mapped in
    /// that tree and the tree invalidated); the replay that follows lets it retry.
    Serviced(&'a Fault, u64),
}

/// Maps a replayable/non-replayable fault [`Access`] to the residency-selection access-type bitmask used by
/// `select_block_page_residency`.
pub const fn fault_access_mask(a: Access) -> u32 {
    match a {
        Access::Prefetch => 1 << 0,
        Access::Read => 1 << 1,
        Access::Write => 1 << 2,
        Access::AtomicWeak => 1 << 3,
        Access::AtomicStrong => 1 << 4,
        Access::Count => 1 << 2,
    }
}

/// Outcome of [`ServiceIo::service_fault_block`] for a coalesced batch of non-fatal faults inside one `(pdb, 2 MiB
/// window)` (matching stock `service_fault_batch_block_locked`, `uvm_gpu_replayable_faults.c:1428-1582`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockServiced {
    /// Every faulted page in the coalesced window mask was serviced and mapped: replay all of them.
    AllMapped,
    /// The VA space tree rooted at `pdb` is gone/detached (`Serviced::Gone` for every fault in the window).
    Gone,
    /// UVM kernel channel / push failure (errno); ends the pass with [`ServiceError::Push`].
    Failed(i32),
    /// Mixed managed/unmanaged window, multi-range window, or caller prefers per-fault servicing: fall back cleanly
    /// to per-fault [`ServiceIo::service_fault`] over the window run.
    FallbackPerFault,
}

/// What became of a fault the driver was asked to service ([`ServiceIo::service_fault`], mode 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Serviced {
    /// The fault's block is mapped in the faulting VA space's tree (written now, or found complete: a duplicate or a
    /// fault whose PTE became valid meanwhile) and any change was invalidated: replay it.
    Mapped,
    /// Not inside a live managed block of the tree's owner, or the block could not be mapped: the servicer handles it
    /// as a fault outside any VA range (cancelled, or an invalid prefetch), as stock does for a fault its block service
    /// fails fatally.
    NotManaged,
    /// The faulting VA space is being destroyed: no active tree that is not detached has the PDB, or the tree was
    /// detached (or re-rooted) by the time the block's page-tree lock was taken (`destroy_gpu_va_space` detaches it
    /// under `managed_sem` for writing before the instance table drops its channels). Stock's
    /// `uvm_gpu_va_space_get` / `uvm_gpu_va_space_get_user_channel` fail then and the fault is not serviced: a
    /// non-replayable one is ignored (`exit_no_channel`, uvm_gpu_non_replayable_faults.c:754-768, 826), the thread
    /// tearing the VA space down stops its channels. The replayable servicer cancels it as [`Serviced::NotManaged`].
    Gone,
    /// The block was written but its invalidate did not complete (the errno): the UVM kernel channel failed, so the
    /// pass ends and servicing stops ([`ServiceError::Push`]).
    Failed(i32),
}

/// What the servicer asks of the driver, beyond the ring ([`FaultHw`]). Every push is ended and waited for before the
/// call returns (deviation: stock waits for a replay only in its next flush or the tracker wait; the order on the one
/// channel is the same). An `Err` is the errno of a push that did not complete.
pub trait ServiceIo: FaultHw {
    /// The locks the implementation takes; [`poller_safe`] must accept them.
    const TAKES: &'static [Lock];
    /// `uvm_hal_turing_cancel_faults_global` (uvm_turing_host.c:557-572) of `instance` on the SW subchannel.
    fn cancel_global(&mut self, instance: Phys) -> Result<(), i32>;
    /// `uvm_hal_turing_cancel_faults_va` (uvm_turing_host.c:610-658).
    fn cancel_va(
        &mut self,
        pdb: Phys,
        fault_address: u64,
        mmu_engine_id: u32,
        mode: CancelVaMode,
    ) -> Result<(), i32>;
    /// `uvm_hal_turing_replay_faults` (uvm_turing_host.c:497-528).
    fn replay(&mut self, replay: Replay) -> Result<(), i32>;
    /// `NV_VIRTUAL_FUNCTION_PRIV_MMU_PAGE_FAULT_CTRL` (`pPrefetchCtrl`); `None`: the read failed.
    fn read_prefetch_ctrl(&mut self) -> Option<u32>;
    /// One write of it; false: the write failed.
    fn write_prefetch_ctrl(&mut self, value: u32) -> bool;
    /// `NV_GETTIME()`, nanoseconds.
    fn now_ns(&mut self) -> u64;
    fn event(&mut self, e: Event<'_>);
    /// Mode 3 ([`ServiceState::servicing`]): service fault `f` of the VA space whose tree is rooted at `pdb`, as
    /// stock's `service_fault_batch_block` does for a fault inside a VA block (uvm_gpu_replayable_faults.c:1584-1700):
    /// the block's backing mapped in that tree only (`uvm_va_block_service_locked`; managed plan S4a: in system memory,
    /// as it is resident), then the tree invalidated with a pushed MEM_OP of the MAP kind (no membar,
    /// `block_pte_op_membar`, uvm_va_block.c:6549-6559) and waited for, before the replay this pass pushes. The
    /// implementation takes `managed_sem` for reading, the block's mutex and the page-tree lock, in that order, and
    /// never an RPC ([`ServiceIo::TAKES`]). The default (modes 2 and below) services nothing.
    fn service_fault(&mut self, pdb: u64, f: &Fault) -> Serviced {
        let _ = (pdb, f);
        Serviced::NotManaged
    }
    /// Mode 3 block-coalesced service (`service_fault_batch_block_locked`, `uvm_gpu_replayable_faults.c:1428-1582`):
    /// handles all non-fatal faults in the current ordered batch belonging to `(pdb, window)` in one lock/prefetch/CE/
    /// PTE/invalidate pass. Default falls back to per-fault [`Self::service_fault`].
    fn service_fault_block(
        &mut self,
        _pdb: u64,
        _window: u64,
        _faulted: &BlockPageMask,
        _access_mask: u32,
    ) -> BlockServiced {
        BlockServiced::FallbackPerFault
    }
    /// Called at the end of `service_batch` (and on early error/exit in `service_pass`) to drain any
    /// pipelined async CE copies and deferred PTE installs queued during the batch. When
    /// `flush_invalidates` is false, pending per-PDB Upgrade TLB invalidates remain queued to be
    /// fused into the immediately following [`Self::replay`] push; when true, they are flushed now.
    fn finish_fault_batch(&mut self, _flush_invalidates: bool) -> Result<(), i32> {
        Ok(())
    }
}

/// Why a pass stopped early.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceError {
    /// A push did not complete (its errno).
    Push(i32),
    /// An entry stayed invalid for the whole spin budget (the bounded deviation of `UVM_SPIN_WHILE`).
    SpinGaveUp,
}

/// The counts the kernel side notes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub passes: u64,
    pub batches: u64,
    pub fetched: u64,
    pub coalesced: u64,
    pub cancels_global: u64,
    pub cancels_va: u64,
    pub invalid_prefetch: u64,
    pub replays: u64,
    pub flushes: u64,
    pub prefetch_disables: u64,
    pub prefetch_enables: u64,
    pub errors: u64,
    /// Mode 3: faults serviced into a managed block ([`Serviced::Mapped`]), duplicates included.
    pub serviced: u64,
    /// Mode 3: faults the driver did not service ([`Serviced::NotManaged`], [`Serviced::Gone`]).
    pub not_managed: u64,
}

/// The servicer's state for the life of one registration (`uvm_replayable_fault_buffer_t` and the parent GPU's
/// `fault_buffer` fields it uses).
#[derive(Clone, Copy, Debug)]
pub struct ServiceState {
    pub ring: Ring,
    pub ctx: DecodeCtx,
    /// `max_batch_size`: `uvm_perf_fault_batch_count` (256) clamped to the buffer (uvm_gpu_replayable_faults.c:
    /// 152-157).
    pub max_batch_size: u32,
    pub prefetch_enabled: bool,
    pub prefetch_disabled_at_ns: u64,
    pub stats: Stats,
    /// Mode 3 (managed plan S4a): faults are serviced through [`ServiceIo::service_fault`] before anything is
    /// cancelled; false: cancel-only (S3b).
    pub servicing: bool,
}

impl Stats {
    pub const ZERO: Self = Self {
        passes: 0,
        batches: 0,
        fetched: 0,
        coalesced: 0,
        cancels_global: 0,
        cancels_va: 0,
        invalid_prefetch: 0,
        replays: 0,
        flushes: 0,
        prefetch_disables: 0,
        prefetch_enables: 0,
        errors: 0,
        serviced: 0,
        not_managed: 0,
    };
}

impl ServiceState {
    pub const fn new(max_faults: u32, ctx: DecodeCtx) -> Self {
        let batch = if max_faults < MAX_BATCH as u32 {
            max_faults
        } else {
            MAX_BATCH as u32
        };
        Self {
            ring: Ring::new(max_faults),
            ctx,
            max_batch_size: if batch == 0 { 1 } else { batch },
            prefetch_enabled: true,
            prefetch_disabled_at_ns: 0,
            stats: Stats::ZERO,
            servicing: false,
        }
    }

    /// No buffer (a static's initial value).
    pub const EMPTY: Self = Self::new(
        0,
        DecodeCtx {
            utlb_per_gpc: 0,
            utlb_count: 0,
            cpu_va_bits: 48,
        },
    );
}

/// The decode context of the Ada HAL (`uvm_hal_ada_arch_init_properties`, uvm_ada.c:30-42): `utlb_per_gpc_count` =
/// `maxTpcPerGpcCount * 2 + 1` (`uvm_ada_get_utlbs_per_gpc`, uvm_ada_fault_buffer.h:77-82), `utlb_count` =
/// `maxGpcCount * utlb_per_gpc_count`, from GR's LITTER_NUM_TPC_PER_GPC and LITTER_NUM_GPCS (`getGpcTpcInfo`,
/// nv_gpu_ops.c:7147-7162); `cpu_va_bits` is `uvm_cpu_num_va_bits()` (uvm_common.h:360-363). Counts past what the
/// batch tracks ([`super::r620_faults::MAX_UTLBS`]) or the 16-bit ids give 0 uTLBs per GPC (every GPC fault counts as
/// uTLB 0: coalescing per batch only), as do unknown counts (0).
pub const fn decode_ctx(max_gpc: u32, max_tpc_per_gpc: u32, cpu_va_bits: u32) -> DecodeCtx {
    let per = max_tpc_per_gpc.saturating_mul(2).saturating_add(1);
    let count = max_gpc.saturating_mul(per);
    let fits = max_gpc != 0
        && max_tpc_per_gpc != 0
        && count as usize <= super::r620_faults::MAX_UTLBS
        && per <= u16::MAX as u32;
    DecodeCtx {
        utlb_per_gpc: if fits { per as u16 } else { 0 },
        utlb_count: if fits { count as u16 } else { 0 },
        cpu_va_bits: if cpu_va_bits == 0 || cpu_va_bits > 64 {
            48
        } else {
            cpu_va_bits as u8
        },
    }
}

/// The per-batch working set (`uvm_fault_service_batch_context_t`): the fetched faults, the ordered view of the
/// coalesced ones, each cached fault's VA space and service flags. Valid all-zero; large, so it lives on the heap in
/// the kernel.
#[derive(Clone, Copy, Debug)]
pub struct Work {
    pub batch: Batch,
    /// `ordered_fault_cache`: indices into `batch.faults` of the coalesced faults.
    pub order: [u16; MAX_BATCH],
    pub num_ordered: u32,
    /// Each cached fault's VA space after the translation: the PDB of its tree.
    pub pdb: [u64; MAX_BATCH],
    /// Each cached fault's `is_invalid_prefetch` ([`INVALID_PREFETCH`]) and marked `is_fatal` ([`MARKED_FATAL`]).
    pub flags: [u8; MAX_BATCH],
    pub num_invalid_prefetch_faults: u32,
    pub num_duplicate_faults: u32,
    pub num_replays: u32,
    pub has_fatal: bool,
    /// `fatal_va_space`, when `has_fatal`.
    pub fatal_va_space: u64,
}

pub const INVALID_PREFETCH: u8 = 1;
pub const MARKED_FATAL: u8 = 2;
/// Mode 3: the fault was serviced into its managed block ([`Serviced::Mapped`]).
pub const SERVICED: u8 = 4;

impl Default for Work {
    fn default() -> Self {
        Self {
            batch: Batch::default(),
            order: [0; MAX_BATCH],
            num_ordered: 0,
            pdb: [0; MAX_BATCH],
            flags: [0; MAX_BATCH],
            num_invalid_prefetch_faults: 0,
            num_duplicate_faults: 0,
            num_replays: 0,
            has_fatal: false,
            fatal_va_space: 0,
        }
    }
}

impl Work {
    /// The counters the bottom half clears before each fetch (uvm_gpu_replayable_faults.c:3006-3011, 2200-2204).
    fn reset_counters(&mut self) {
        self.num_invalid_prefetch_faults = 0;
        self.num_duplicate_faults = 0;
        self.num_replays = 0;
        self.has_fatal = false;
        self.fatal_va_space = 0;
    }

    /// The cached fault at ordered position `k`.
    fn at(&self, k: usize) -> usize {
        self.order[k] as usize
    }

    /// `mark_fault_invalid_prefetch` (uvm_gpu_replayable_faults.c:1221-1235).
    fn mark_invalid_prefetch(&mut self, idx: usize) {
        self.flags[idx] |= INVALID_PREFETCH;
        self.num_invalid_prefetch_faults = self
            .num_invalid_prefetch_faults
            .saturating_add(self.batch.faults[idx].num_instances);
    }

    /// `mark_fault_fatal` (uvm_gpu_replayable_faults.c:1244-1268) with `UVM_FAULT_CANCEL_VA_MODE_ALL`.
    fn mark_fatal(&mut self, idx: usize) {
        self.flags[idx] |= MARKED_FATAL;
        self.mark_utlb_fatal(idx);
    }

    /// The uTLB of fault `idx` has a fatal fault; the first fatal fault's VA space becomes the batch's.
    fn mark_utlb_fatal(&mut self, idx: usize) {
        let u = (self.batch.faults[idx].utlb_id as usize).min(self.batch.utlbs.len() - 1);
        self.batch.utlbs[u].has_fatal_faults = true;
        if !self.has_fatal {
            self.has_fatal = true;
            self.fatal_va_space = self.pdb[idx];
        }
    }

    /// `check_fault_entry_duplicate` (uvm_gpu_replayable_faults.c:1187-1198): ordered fault `k` has the VA space and
    /// address of the one before it.
    fn is_duplicate(&self, k: usize) -> bool {
        if k == 0 {
            return false;
        }
        let (a, b) = (self.at(k), self.at(k - 1));
        self.pdb[a] == self.pdb[b]
            && self.batch.faults[a].fault_address == self.batch.faults[b].fault_address
    }

    /// `service_fault_batch_fatal` (uvm_gpu_replayable_faults.c:1736-1756) for ordered fault `k` on an address
    /// outside any VA range, with the duplicate accounting of `update_batch_and_notify_fault` (:1200-1219).
    fn service_invalid_address(&mut self, k: usize) {
        let idx = self.at(k);
        let dup = self.is_duplicate(k);
        // `fault_entry_duplicate_flags` (:1270-1284)
        if dup && self.flags[self.at(k - 1)] & INVALID_PREFETCH != 0 {
            self.mark_invalid_prefetch(idx);
        }
        if self.batch.faults[idx].access == Access::Prefetch {
            self.mark_invalid_prefetch(idx);
        } else {
            self.mark_fatal(idx);
        }
        self.count_duplicates(k, dup);
    }

    /// `update_batch_and_notify_fault`'s duplicate accounting (uvm_gpu_replayable_faults.c:1200-1219) for ordered
    /// fault `k`.
    fn count_duplicates(&mut self, k: usize, dup: bool) {
        let n = self.batch.faults[self.at(k)].num_instances;
        self.num_duplicate_faults =
            self.num_duplicate_faults
                .saturating_add(if dup { n } else { n.saturating_sub(1) });
    }
}

/// `uvm_gpu_buffer_flush_mode_t` (uvm_gpu.h).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlushMode {
    CachedPut,
    UpdatePut,
    /// Wait for the previous replay first: every replay here was waited for at its push, so this is `UpdatePut`.
    WaitUpdatePut,
}

/// What one pass did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pass {
    /// Faults were pending when the pass began (`uvm_parent_gpu_replayable_faults_pending`).
    pub pending: bool,
    pub batches: u32,
    /// Entries fetched in this pass: the poller runs again at once while this is not 0.
    pub fetched: u32,
    pub replays: u32,
    pub result: Result<(), ServiceError>,
}

/// The instance pointer of `f` for a global cancel; `None` for an aperture no method can name.
fn instance_phys(f: &Fault) -> Option<Phys> {
    let aperture = match f.inst_aperture {
        Aperture::Vid => PhysAperture::Vid,
        Aperture::Sys => PhysAperture::Sys,
        Aperture::Invalid => return None,
    };
    Some(Phys {
        address: f.inst_ptr,
        aperture,
    })
}

/// `uvm_aperture_t`'s order (uvm_hal_types.h:61, 100: SYS before VID), as `uvm_gpu_phys_addr_cmp` compares it.
fn aperture_rank(a: Aperture) -> u8 {
    match a {
        Aperture::Sys => 0,
        Aperture::Vid => 1,
        Aperture::Invalid => 2,
    }
}

/// `fault_buffer_flush_locked` (uvm_gpu_replayable_faults.c:600-658): PUT read unless `CachedPut`, every entry up to
/// it skipped, GET written once, then the replay pushed. A replay START counts towards the batch's replays
/// (`push_replay_on_gpu`, :490-531).
pub fn flush(
    io: &mut impl ServiceIo,
    st: &mut ServiceState,
    w: &mut Work,
    mode: FlushMode,
    replay: Replay,
) -> Result<(), ServiceError> {
    st.stats.flushes = st.stats.flushes.saturating_add(1);
    if st.ring.flush(io, mode != FlushMode::CachedPut) == FetchEnd::GaveUp {
        return Err(ServiceError::SpinGaveUp);
    }
    io.replay(replay).map_err(ServiceError::Push)?;
    st.stats.replays = st.stats.replays.saturating_add(1);
    if replay == Replay::Start {
        w.num_replays = w.num_replays.saturating_add(1);
    }
    Ok(())
}

/// `push_cancel_on_gpu_global` (uvm_gpu_replayable_faults.c:344-424) of ordered fault `k`'s instance, which found no
/// VA space (`how`).
fn cancel_global(
    io: &mut impl ServiceIo,
    st: &mut ServiceState,
    w: &Work,
    k: usize,
    how: Lookup,
) -> Result<(), ServiceError> {
    let f = &w.batch.faults[w.at(k)];
    let Some(phys) = instance_phys(f) else {
        // deviation: stock asserts on the reserved aperture; nothing can name it, the flush drops the entry
        return Ok(());
    };
    io.cancel_global(phys).map_err(ServiceError::Push)?;
    st.stats.cancels_global = st.stats.cancels_global.saturating_add(1);
    io.event(Event::Cancelled(f, Cancel::Global(how)));
    Ok(())
}

/// `cancel_fault_precise_va` (uvm_gpu_replayable_faults.c:426-472) of cached fault `idx` in its VA space with
/// `UVM_FAULT_CANCEL_VA_MODE_ALL`: one `cancel_faults_va` per 4 KiB of `PAGE_SIZE` (one on x86-64), ended and waited
/// for.
fn cancel_va(
    io: &mut impl ServiceIo,
    st: &mut ServiceState,
    w: &Work,
    idx: usize,
) -> Result<(), ServiceError> {
    let f = &w.batch.faults[idx];
    let pdb = Phys {
        address: w.pdb[idx],
        aperture: PDB_APERTURE,
    };
    let mut offset = 0;
    while offset < super::r620_faults::PAGE_SIZE {
        io.cancel_va(
            pdb,
            f.fault_address + offset,
            u32::from(f.mmu_engine_id),
            CancelVaMode::All,
        )
        .map_err(ServiceError::Push)?;
        offset += 0x1000;
    }
    st.stats.cancels_va = st.stats.cancels_va.saturating_add(1);
    io.event(Event::Cancelled(f, Cancel::Va(w.pdb[idx])));
    Ok(())
}

/// How preprocessing ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pre {
    Ready,
    /// A translation failed: its instance was cancelled globally and the buffer flushed
    /// (`NV_WARN_MORE_PROCESSING_REQUIRED`).
    Flushed,
}

/// `preprocess_fault_batch` (uvm_gpu_replayable_faults.c:1141-1185): the ordered view of the coalesced faults, sorted by
/// instance pointer (aperture, address, VEID; `cmp_fault_instance_ptr` :679-688) when the batch has more than one,
/// each translated to its VA space (`translate_instance_ptrs` :1035-1122, `uvm_parent_gpu_fault_entry_to_va_space`
/// as [`lookup`]), then sorted by VA space, address and access type, most intrusive first
/// (`cmp_sort_fault_entry_by_va_space_gpu_address_access_type` :1007-1027, `cmp_access_type` :712-724). A fault that
/// finds no VA space has its instance cancelled globally (stock's NV_ERR_PAGE_TABLE_NOT_AVAIL branch with SMC off,
/// :1061-1088) and the buffer is flushed with a replay START (:1106-1114). Deviation: stock flushes without a cancel
/// when no channel has the instance pointer (NV_ERR_INVALID_CHANNEL, a stale entry, :1095-1114); here an unknown
/// instance pointer is cancelled globally too (plan S3: a channel this table misses, U15, would otherwise replay
/// forever; the SW method checks that the instance's TSG is still the one running, :1065-1071); and an instance
/// whose faults in the batch are all prefetches is flushed without a cancel (plan S3: prefetch faults are never
/// cancelled; they are not replayed, so the flush's replay drops them).
fn preprocess(
    io: &mut impl ServiceIo,
    st: &mut ServiceState,
    w: &mut Work,
    table: &[InstanceEntry],
) -> Result<Pre, ServiceError> {
    let cached = (w.batch.num_cached_faults as usize).min(MAX_BATCH);
    let mut n = 0usize;
    for i in 0..cached {
        if !w.batch.faults[i].filtered {
            w.order[n] = i as u16;
            n += 1;
        }
        w.pdb[i] = 0;
        w.flags[i] = 0;
    }
    w.num_ordered = n as u32;
    st.stats.coalesced = st.stats.coalesced.saturating_add(n as u64);
    if !w.batch.is_single_instance_ptr {
        let key = |f: &Fault| {
            (
                aperture_rank(f.inst_aperture),
                f.inst_ptr,
                f.ve_id,
                f.client_type as u8,
            )
        };
        insertion_sort(&mut w.order[..n], |a, b| {
            key(&w.batch.faults[a as usize]) < key(&w.batch.faults[b as usize])
        });
    }
    for k in 0..n {
        let idx = w.at(k);
        if k > 0 {
            let prev = w.at(k - 1);
            let cur_f = &w.batch.faults[idx];
            let prev_f = &w.batch.faults[prev];
            if super::r620_faults::same_instance(cur_f, prev_f)
                && cur_f.client_type == prev_f.client_type
            {
                w.pdb[idx] = w.pdb[prev];
                continue;
            }
        }
        match lookup(table, &w.batch.faults[idx]) {
            Lookup::VaSpace(pdb) => w.pdb[idx] = pdb,
            how => {
                // prefetch faults are never cancelled (plan S3): an instance whose faults in this batch are all
                // prefetches is only flushed (they are not replayed, so they do not come back)
                let f = w.batch.faults[idx];
                let real = w.order[..n].iter().any(|&j| {
                    let g = &w.batch.faults[j as usize];
                    super::r620_faults::same_instance(g, &f) && g.access != Access::Prefetch
                });
                if real {
                    cancel_global(io, st, w, k, how)?;
                }
                flush(io, st, w, FlushMode::UpdatePut, Replay::Start)?;
                return Ok(Pre::Flushed);
            }
        }
    }
    let faults = &w.batch.faults;
    let pdb = &w.pdb;
    insertion_sort(&mut w.order[..n], |a, b| {
        let (fa, fb) = (&faults[a as usize], &faults[b as usize]);
        (
            pdb[a as usize],
            fa.fault_address,
            core::cmp::Reverse(fa.access),
        ) < (
            pdb[b as usize],
            fb.fault_address,
            core::cmp::Reverse(fb.access),
        )
    });
    Ok(Pre::Ready)
}

/// A stable insertion sort (at most [`MAX_BATCH`] entries; stock's `sort()` is not stable, so equal keys may come in
/// another order there: only the order among faults with the same VA space, address and access differs).
fn insertion_sort(v: &mut [u16], less: impl Fn(u16, u16) -> bool) {
    for i in 1..v.len() {
        let mut j = i;
        while j > 0 && less(v[j], v[j - 1]) {
            v.swap(j, j - 1);
            j -= 1;
        }
    }
}

/// `service_fault_batch` (uvm_gpu_replayable_faults.c:2327-2470): a fault whose type is fatal marks its VA space and
/// uTLB fatal as it is (:2385-2394). In mode 3 ([`ServiceState::servicing`], managed plan S4a) every other fault is
/// first offered to the driver's block service ([`try_service`], stock's `service_fault_batch_dispatch` finding a VA
/// range, :2028-2135); a fault the driver does not service, and every fault in cancel-only mode 2, is one on an
/// address outside any VA range (no range, no mm: NV_ERR_INVALID_ADDRESS).
fn service_batch(
    io: &mut impl ServiceIo,
    st: &mut ServiceState,
    w: &mut Work,
) -> Result<(), ServiceError> {
    let n = w.num_ordered as usize;
    let mut k = 0usize;
    while k < n {
        let idx = w.at(k);
        if w.batch.faults[idx].is_fatal {
            w.mark_utlb_fatal(idx);
            k += 1;
            continue;
        }
        if !st.servicing {
            w.service_invalid_address(k);
            k += 1;
            continue;
        }

        // Group contiguous non-fatal ordered faults sharing `(pdb, 2 MiB window)` and offer them as one block batch
        // (`service_fault_batch_block_locked`, uvm_gpu_replayable_faults.c:1428-1582).
        let pdb = w.pdb[idx];
        let window = block_align_down(w.batch.faults[idx].fault_address);
        let mut end = k + 1;
        while end < n {
            let eidx = w.at(end);
            let ef = &w.batch.faults[eidx];
            if w.pdb[eidx] != pdb || ef.is_fatal || block_align_down(ef.fault_address) != window {
                break;
            }
            end += 1;
        }

        let mut faulted = BlockPageMask::empty();
        let mut access_mask = 0u32;
        for j in k..end {
            let f = &w.batch.faults[w.at(j)];
            let page = ((f.fault_address - window) / PAGE_SIZE) as usize;
            faulted.set(page);
            access_mask |= fault_access_mask(f.access);
        }

        match io.service_fault_block(pdb, window, &faulted, access_mask) {
            BlockServiced::AllMapped => {
                for j in k..end {
                    let jidx = w.at(j);
                    let dup = w.is_duplicate(j);
                    w.flags[jidx] |= SERVICED;
                    w.count_duplicates(j, dup);
                    st.stats.serviced = st.stats.serviced.saturating_add(1);
                    if !dup {
                        io.event(Event::Serviced(&w.batch.faults[jidx], pdb));
                    }
                }
            }
            BlockServiced::Gone => {
                for j in k..end {
                    st.stats.not_managed = st.stats.not_managed.saturating_add(1);
                    w.service_invalid_address(j);
                }
            }
            BlockServiced::Failed(e) => {
                let _ = io.finish_fault_batch(true);
                return Err(ServiceError::Push(e));
            }
            BlockServiced::FallbackPerFault => {
                for j in k..end {
                    match try_service(io, st, w, j) {
                        Ok(true) => {}
                        Ok(false) => w.service_invalid_address(j),
                        Err(e) => {
                            let _ = io.finish_fault_batch(true);
                            return Err(e);
                        }
                    }
                }
            }
        }
        k = end;
    }
    io.finish_fault_batch(false).map_err(ServiceError::Push)?;
    Ok(())
}

/// Mode 3: ordered fault `k` offered to [`ServiceIo::service_fault`]; true when its block is mapped (the fault is
/// replayed, not cancelled). The faults are ordered by VA space (its tree, so its owner), address and access
/// (`preprocess`), so a duplicate of a serviced fault (same VA space and address, `check_fault_entry_duplicate`
/// :1187-1198) is serviced with it and not offered again, as stock's block service covers every fault of its block
/// in one go (`service_fault_batch_block_locked` :1428-1582).
fn try_service(
    io: &mut impl ServiceIo,
    st: &mut ServiceState,
    w: &mut Work,
    k: usize,
) -> Result<bool, ServiceError> {
    let idx = w.at(k);
    let dup = w.is_duplicate(k);
    if dup && w.flags[w.at(k - 1)] & SERVICED != 0 {
        w.flags[idx] |= SERVICED;
        w.count_duplicates(k, true);
        st.stats.serviced = st.stats.serviced.saturating_add(1);
        return Ok(true);
    }
    let f = w.batch.faults[idx];
    match io.service_fault(w.pdb[idx], &f) {
        Serviced::Mapped => {
            w.flags[idx] |= SERVICED;
            w.count_duplicates(k, dup);
            st.stats.serviced = st.stats.serviced.saturating_add(1);
            io.event(Event::Serviced(&f, w.pdb[idx]));
            Ok(true)
        }
        // a VA space being destroyed: cancelled as before (its channels are stopped by the thread destroying it)
        Serviced::NotManaged | Serviced::Gone => {
            st.stats.not_managed = st.stats.not_managed.saturating_add(1);
            Ok(false)
        }
        Serviced::Failed(e) => Err(ServiceError::Push(e)),
    }
}

/// `enable_disable_prefetch_faults` (uvm_gpu_replayable_faults.c:2962-2986): more than 2/3 of `max_batch_size` invalid
/// prefetch faults in the batch disable prefetch faults, which come back after
/// [`REENABLE_PREFETCH_FAULTS_LAPSE_MS`] (`uvm_parent_gpu_disable_prefetch_faults` / `_enable_` :3110-3130,
/// `mmu_set_prefetch_faults` uvm_turing_mmu.c:375-412: PRF_FILTER SEND_NONE / SEND_ALL, read-modify-write).
fn enable_disable_prefetch_faults(io: &mut impl ServiceIo, st: &mut ServiceState, w: &Work) {
    let invalid = w.num_invalid_prefetch_faults;
    if st.prefetch_enabled
        && REENABLE_PREFETCH_FAULTS_LAPSE_MS > 0
        && u64::from(invalid) * 3 > u64::from(st.max_batch_size) * 2
    {
        if set_prefetch_faults(io, false) {
            st.prefetch_enabled = false;
            st.prefetch_disabled_at_ns = io.now_ns();
            st.stats.prefetch_disables = st.stats.prefetch_disables.saturating_add(1);
            io.event(Event::Prefetch(false, invalid));
        }
    } else if !st.prefetch_enabled {
        let lapse = io.now_ns().saturating_sub(st.prefetch_disabled_at_ns);
        if lapse > REENABLE_PREFETCH_FAULTS_LAPSE_MS * 1_000_000 && set_prefetch_faults(io, true) {
            st.prefetch_enabled = true;
            st.stats.prefetch_enables = st.stats.prefetch_enables.saturating_add(1);
            io.event(Event::Prefetch(true, invalid));
        }
    }
}

/// `mmu_set_prefetch_faults` (uvm_turing_mmu.c:375-404): PAGE_FAULT_CTRL read, PRF_FILTER set to SEND_ALL (`enable`)
/// or SEND_NONE, written back. A failed read writes nothing.
pub fn set_prefetch_faults(io: &mut impl ServiceIo, enable: bool) -> bool {
    let Some(v) = io.read_prefetch_ctrl() else {
        return false;
    };
    let filter = if enable {
        PRF_FILTER_SEND_ALL
    } else {
        PRF_FILTER_SEND_NONE
    };
    io.write_prefetch_ctrl((v & !PRF_FILTER_MASK) | filter)
}

/// `fault_buffer_reinit_replayable_faults` (uvm_gpu_replayable_faults.c:120-136) after the registration, with
/// `prefetch_faults_enabled` set (:215-216): the cached GET and PUT read back, prefetch faults enabled.
/// Marks `st.prefetch_enabled = true` only when the register write succeeds, preserving a known disabled state on
/// failure so `stop()` will retry restoring `SEND_ALL`.
pub fn start(io: &mut impl ServiceIo, _lock: &ServiceLock, st: &mut ServiceState) -> bool {
    st.ring.reinit(io);
    if set_prefetch_faults(io, true) {
        st.prefetch_enabled = true;
        true
    } else {
        false
    }
}

/// `fault_buffer_deinit_replayable_faults` (uvm_gpu_replayable_faults.c:223-245) before UNREGISTER: prefetch faults
/// enabled again when the servicer disabled them. Returns `false` if restoration failed (leaving `prefetch_enabled`
/// false so the caller can retry); an already-enabled filter is a successful no-op returning `true`.
pub fn stop(io: &mut impl ServiceIo, _lock: &ServiceLock, st: &mut ServiceState) -> bool {
    if st.prefetch_enabled {
        return true;
    }
    if set_prefetch_faults(io, true) {
        st.prefetch_enabled = true;
        true
    } else {
        false
    }
}

/// `uvm_gpu_replayable_buffer_flush` (uvm_gpu_replayable_faults.c:660-677) under the service lock: every entry up to
/// PUT skipped and a replay START, as a channel's release does before RM may reuse its instance pointer
/// (`uvm_deferred_free_object_channel`, uvm_va_space.c:2043-2066).
pub fn buffer_flush(
    io: &mut impl ServiceIo,
    _lock: &ServiceLock,
    st: &mut ServiceState,
    w: &mut Work,
) -> Result<(), ServiceError> {
    flush(io, st, w, FlushMode::WaitUpdatePut, Replay::Start)
}

/// `service_fault_batch_for_cancel` (uvm_gpu_replayable_faults.c:2138-2318) for the VA space rooted at `va`: the
/// buffer flushed with a replay START so only faults that come back are cancelled; the VA space's channels still
/// entered (else every fault was stale, :2189-2197); every entry fetched again (FAULT_FETCH_MODE_ALL) and
/// preprocessed; then each of the VA space's faults: a fatal type or (`service_fault_batch_dispatch` of an address
/// outside any VA range) anything but a prefetch is cancelled with `cancel_fault_precise_va`, a prefetch counted as an
/// invalid one; finally (status OK) the buffer flushed with a replay START again (:2297-2316).
fn cancel_precise(
    io: &mut impl ServiceIo,
    st: &mut ServiceState,
    w: &mut Work,
    table: &[InstanceEntry],
    va: u64,
) -> Result<(), ServiceError> {
    let r = cancel_precise_body(io, st, w, table, va);
    if r.is_ok() {
        flush(io, st, w, FlushMode::UpdatePut, Replay::Start)?;
    }
    r
}

fn cancel_precise_body(
    io: &mut impl ServiceIo,
    st: &mut ServiceState,
    w: &mut Work,
    table: &[InstanceEntry],
    va: u64,
) -> Result<(), ServiceError> {
    flush(io, st, w, FlushMode::WaitUpdatePut, Replay::Start)?;
    if !table.iter().any(|e| e.va_space == va) {
        return Ok(());
    }
    w.reset_counters();
    let end = st
        .ring
        .fetch(io, FetchMode::All, st.max_batch_size, &st.ctx, &mut w.batch);
    st.stats.fetched = st
        .stats
        .fetched
        .saturating_add(u64::from(w.batch.num_cached_faults));
    if end == FetchEnd::GaveUp {
        return Err(ServiceError::SpinGaveUp);
    }
    if w.batch.num_cached_faults == 0 {
        return Ok(());
    }
    if preprocess(io, st, w, table)? == Pre::Flushed {
        return Ok(());
    }
    let n = w.num_ordered as usize;
    let mut k = (0..n).find(|&k| w.pdb[w.at(k)] == va).unwrap_or(n);
    while k < n && w.pdb[w.at(k)] == va {
        let idx = w.at(k);
        if w.batch.faults[idx].is_fatal {
            cancel_va(io, st, w, idx)?;
        } else if st.servicing && try_service(io, st, w, k)? {
            // mode 3: a fault inside a managed block is serviced again, not cancelled (stock services the batch
            // again in `service_fault_batch_for_cancel`, :2245-2290, and cancels only the faults still fatal)
        } else {
            w.service_invalid_address(k);
            if w.flags[idx] & MARKED_FATAL != 0 {
                cancel_va(io, st, w, idx)?;
            }
        }
        k += 1;
    }
    Ok(())
}

/// One pass of the poller (`replayable_faults_isr_bottom_half` -> `uvm_parent_gpu_service_replayable_faults`,
/// uvm_gpu_replayable_faults.c:2988-3108), when faults are pending (the top half's check, uvm_gpu_isr.c:103-106):
/// at most [`MAX_BATCHES_PER_SERVICE`] batches, each fetched (FAULT_FETCH_MODE_BATCH_READY), preprocessed, serviced
/// cancel-only, the prefetch filter adjusted, then either the precise cancel of the first fatal VA space or the
/// BATCH_FLUSH policy's flush (CACHED_PUT, or UPDATE_PUT past [`REPLAY_UPDATE_PUT_RATIO`] percent duplicates) with a
/// replay START; and at least one replay START per pass (:3098-3101). Errors end the pass (stock breaks out of the
/// loop too); the replay at the end is still pushed.
pub fn service_pass(
    io: &mut impl ServiceIo,
    _lock: &ServiceLock,
    st: &mut ServiceState,
    w: &mut Work,
    table: &[InstanceEntry],
) -> Pass {
    let mut pass = Pass {
        pending: false,
        batches: 0,
        fetched: 0,
        replays: 0,
        result: Ok(()),
    };
    if !st.ring.pending(io) {
        return pass;
    }
    pass.pending = true;
    st.stats.passes = st.stats.passes.saturating_add(1);
    let mut num_replays = 0u32;
    let mut fetches = 0u32;
    let result = loop {
        if pass.batches >= MAX_BATCHES_PER_SERVICE || fetches >= MAX_FETCHES_PER_PASS {
            break Ok(());
        }
        fetches += 1;
        w.reset_counters();
        let end = st.ring.fetch(
            io,
            FetchMode::BatchReady,
            st.max_batch_size,
            &st.ctx,
            &mut w.batch,
        );
        pass.fetched = pass.fetched.saturating_add(w.batch.num_cached_faults);
        st.stats.fetched = st
            .stats
            .fetched
            .saturating_add(u64::from(w.batch.num_cached_faults));
        if end == FetchEnd::GaveUp {
            break Err(ServiceError::SpinGaveUp);
        }
        if w.batch.num_cached_faults == 0 {
            break Ok(());
        }
        let pre = preprocess(io, st, w, table);
        num_replays = num_replays.saturating_add(w.num_replays);
        match pre {
            Ok(Pre::Flushed) => continue,
            Err(e) => break Err(e),
            Ok(Pre::Ready) => {}
        }
        if let Err(e) = service_batch(io, st, w) {
            break Err(e);
        }
        num_replays = num_replays.saturating_add(w.num_replays);
        enable_disable_prefetch_faults(io, st, w);
        st.stats.invalid_prefetch = st
            .stats
            .invalid_prefetch
            .saturating_add(u64::from(w.num_invalid_prefetch_faults));
        if w.has_fatal {
            let va = w.fatal_va_space;
            match cancel_precise(io, st, w, table, va) {
                Ok(()) => {
                    pass.batches += 1;
                    continue;
                }
                Err(e) => break Err(e),
            }
        }
        let mode = if u64::from(w.num_duplicate_faults) * 100
            > u64::from(w.batch.num_cached_faults) * u64::from(REPLAY_UPDATE_PUT_RATIO)
        {
            FlushMode::UpdatePut
        } else {
            FlushMode::CachedPut
        };
        if let Err(e) = flush(io, st, w, mode, Replay::Start) {
            break Err(e);
        }
        num_replays = num_replays.saturating_add(1);
        pass.batches += 1;
    };
    if num_replays == 0 {
        match io.replay(Replay::Start) {
            Ok(()) => {
                st.stats.replays = st.stats.replays.saturating_add(1);
                num_replays = 1;
            }
            Err(e) => {
                if result.is_ok() {
                    pass.result = Err(ServiceError::Push(e));
                }
            }
        }
    }
    if let Err(e) = io.finish_fault_batch(true)
        && result.is_ok()
        && pass.result.is_ok()
    {
        pass.result = Err(ServiceError::Push(e));
    }
    if result.is_err() {
        pass.result = result;
    }
    if pass.result.is_err() {
        st.stats.errors = st.stats.errors.saturating_add(1);
    }
    st.stats.batches = st.stats.batches.saturating_add(u64::from(pass.batches));
    pass.replays = num_replays;
    pass
}

#[cfg(test)]
mod r13_tests {
    extern crate alloc;
    use super::*;
    use crate::uvm::r620_faults::{Aperture, DecodeCtx, FaultHw, Geometry, InstanceEntry};
    use alloc::boxed::Box;
    use alloc::vec;
    use alloc::vec::Vec;

    struct BatchBufIo {
        alloc_pages_called: u32,
        freed: bool,
        single_calls: usize,
        batch_calls: Vec<(u32, usize)>,
        fail_at_start: Option<u32>,
        ctl_cmd: u32,
        ctl_ptes: Vec<u64>,
    }

    impl BatchBufIo {
        fn new(fail_at_start: Option<u32>) -> Self {
            Self {
                alloc_pages_called: 0,
                freed: false,
                single_calls: 0,
                batch_calls: Vec::new(),
                fail_at_start,
                ctl_cmd: 0,
                ctl_ptes: Vec::new(),
            }
        }
    }

    impl BufferIo for BatchBufIo {
        fn internal_control(&mut self, cmd: u32, params: &mut [u8]) -> Result<u32, i32> {
            self.ctl_cmd = cmd;
            for i in 0..FAULT_BUFFER_MAX_PAGES as usize {
                let at = REGISTER_PTE_OFFSET + i * 8;
                self.ctl_ptes
                    .push(u64::from_le_bytes(params[at..at + 8].try_into().unwrap()));
            }
            Ok(0)
        }

        fn alloc_pages(&mut self, pages: u32) -> Result<(), i32> {
            self.alloc_pages_called = pages;
            Ok(())
        }

        fn page_dma(&mut self, index: u32) -> Option<u64> {
            self.single_calls += 1;
            Some(0x1000_0000 + u64::from(index) * 0x1000)
        }

        fn page_dma_batch(&mut self, start_page: u32, out: &mut [u64]) -> Result<(), u32> {
            self.batch_calls.push((start_page, out.len()));
            if self.fail_at_start == Some(start_page) {
                return Err(start_page + 1);
            }
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = 0x1000_0000 + u64::from(start_page + i as u32) * 0x1000;
            }
            Ok(())
        }

        fn free_pages(&mut self) {
            self.freed = true;
        }
    }

    #[test]
    fn register_uses_page_dma_batch_in_chunks_and_zeroes_params() {
        let geo = Geometry {
            size: 130 * 0x1000,
            pages: 130,
            max_faults: (130 * 0x1000) / 32,
        };
        let mut params = vec![0x5au8; GMMU_REGISTER_FAULT_BUFFER_PARAMS];
        let mut io = BatchBufIo::new(None);
        assert_eq!(register(&mut io, &geo, &mut params), Ok(()));
        assert_eq!(io.alloc_pages_called, 130);
        assert_eq!(io.single_calls, 0);
        assert_eq!(io.batch_calls, vec![(0, 64), (64, 64), (128, 2)]);
        assert_eq!(io.ctl_cmd, GMMU_REGISTER_FAULT_BUFFER_CMD);
        for (i, &pte) in io.ctl_ptes.iter().enumerate().take(130) {
            assert_eq!(pte, 0x1000_0000 + (i as u64) * 0x1000);
        }
        for (i, &pte) in io
            .ctl_ptes
            .iter()
            .enumerate()
            .take(FAULT_BUFFER_MAX_PAGES as usize)
            .skip(130)
        {
            assert_eq!(pte, 0, "tail PTE {i} not zeroed");
        }
        assert_eq!(&params[12..16], &[0u8; 4]);

        // Failure in second batch must free pages and return RegisterFail::Dma(failed_idx).
        let mut io_fail = BatchBufIo::new(Some(64));
        let mut params2 = vec![0xffu8; GMMU_REGISTER_FAULT_BUFFER_PARAMS];
        assert_eq!(
            register(&mut io_fail, &geo, &mut params2),
            Err(RegisterFail::Dma(65))
        );
        assert!(io_fail.freed);
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Op {
        Block(u64),
        FinishBatch(bool),
        Replay,
    }

    struct PipelineIo {
        entries: Vec<[u32; 8]>,
        get: u32,
        put: u32,
        ops: Vec<Op>,
        fail_block_window: Option<u64>,
        fail_finish_flush: Option<bool>,
    }

    fn encode_fault(inst: u64, addr: u64) -> [u32; 8] {
        [
            inst as u32 & !0xfff,
            (inst >> 32) as u32,
            addr as u32 & !0xfff,
            (addr >> 32) as u32,
            0,
            0,
            64,
            0x2 | (1 << 7) | (1 << 16) | (1 << 30) | (1 << 31),
        ]
    }

    impl FaultHw for PipelineIo {
        fn read_put(&mut self) -> u32 {
            self.put
        }

        fn read_get(&mut self) -> u32 {
            self.get
        }

        fn write_get(&mut self, raw: u32) {
            self.get = raw;
        }

        fn entry_is_valid(&mut self, index: u32) -> bool {
            (self.entries[index as usize][7] >> 31) != 0
        }

        fn read_entry(&mut self, index: u32) -> [u32; 8] {
            self.entries[index as usize]
        }

        fn clear_valid(&mut self, index: u32) {
            self.entries[index as usize][7] &= !(1u32 << 31);
        }

        fn relax(&mut self) -> bool {
            false
        }
    }

    impl ServiceIo for PipelineIo {
        const TAKES: &'static [Lock] = &[Lock::Producer];

        fn service_fault(&mut self, _pdb: u64, _f: &Fault) -> Serviced {
            Serviced::NotManaged
        }

        fn service_fault_block(
            &mut self,
            _pdb: u64,
            window: u64,
            _faulted: &BlockPageMask,
            _access_mask: u32,
        ) -> BlockServiced {
            self.ops.push(Op::Block(window));
            if self.fail_block_window == Some(window) {
                BlockServiced::Failed(-5)
            } else {
                BlockServiced::AllMapped
            }
        }

        fn finish_fault_batch(&mut self, flush_invalidates: bool) -> Result<(), i32> {
            self.ops.push(Op::FinishBatch(flush_invalidates));
            if self.fail_finish_flush == Some(flush_invalidates) {
                Err(-110)
            } else {
                Ok(())
            }
        }

        fn cancel_global(&mut self, _instance: Phys) -> Result<(), i32> {
            Ok(())
        }

        fn cancel_va(
            &mut self,
            _pdb: Phys,
            _fault_address: u64,
            _mmu_engine_id: u32,
            _mode: CancelVaMode,
        ) -> Result<(), i32> {
            Ok(())
        }

        fn replay(&mut self, _replay: Replay) -> Result<(), i32> {
            self.ops.push(Op::Replay);
            Ok(())
        }

        fn read_prefetch_ctrl(&mut self) -> Option<u32> {
            Some(PRF_FILTER_SEND_ALL)
        }

        fn write_prefetch_ctrl(&mut self, _value: u32) -> bool {
            true
        }

        fn now_ns(&mut self) -> u64 {
            1_000_000
        }

        fn event(&mut self, _e: Event<'_>) {}
    }

    #[test]
    fn service_pass_calls_finish_fault_batch_before_replay_and_on_error() {
        let inst = 0x0000_0001_0000_0000u64;
        let pdb = 0x0000_0002_0000_0000u64;
        let table = [InstanceEntry {
            aperture: Aperture::Vid,
            inst_ptr: inst,
            runlist: 0,
            tsg_id: u32::MAX,
            in_subctx: false,
            subctx_id: 0,
            tsg_max_subctx: 0,
            smc_ve_id_offset: 0,
            va_space: pdb,
            chid: 1,
        }];
        let ctx = DecodeCtx {
            utlb_per_gpc: 2,
            utlb_count: 8,
            cpu_va_bits: 48,
        };

        // Two distinct 2 MiB windows in one batch: both blocks run in Stage 1, then FinishBatch(false),
        // then Replay (which coalesces PDB invalidates), then safety FinishBatch(true) at pass end.
        let mut io = PipelineIo {
            entries: vec![
                encode_fault(inst, 0x0040_0000),
                encode_fault(inst, 0x0060_0000),
                [0; 8],
                [0; 8],
            ],
            get: 0,
            put: 2,
            ops: Vec::new(),
            fail_block_window: None,
            fail_finish_flush: None,
        };
        let mut st = ServiceState::new(4, ctx);
        st.servicing = true;
        let mut work = Box::<Work>::default();
        let lock = ServiceLock::taken();
        let pass = service_pass(&mut io, &lock, &mut st, &mut work, &table);
        assert_eq!(pass.result, Ok(()));
        assert_eq!(
            io.ops,
            vec![
                Op::Block(0x0040_0000),
                Op::Block(0x0060_0000),
                Op::FinishBatch(false),
                Op::Replay,
                Op::FinishBatch(true),
            ]
        );

        // Mid-batch failure on second window must immediately drain via FinishBatch(true) before returning error.
        let mut io_err = PipelineIo {
            entries: vec![
                encode_fault(inst, 0x0040_0000),
                encode_fault(inst, 0x0060_0000),
                [0; 8],
                [0; 8],
            ],
            get: 0,
            put: 2,
            ops: Vec::new(),
            fail_block_window: Some(0x0060_0000),
            fail_finish_flush: None,
        };
        let mut st_err = ServiceState::new(4, ctx);
        st_err.servicing = true;
        let pass_err = service_pass(&mut io_err, &lock, &mut st_err, &mut work, &table);
        assert_eq!(pass_err.result, Err(ServiceError::Push(-5)));
        assert_eq!(
            io_err.ops[0..3],
            [
                Op::Block(0x0040_0000),
                Op::Block(0x0060_0000),
                Op::FinishBatch(true),
            ]
        );

        // Pass-end safety FinishBatch(true) error is surfaced when earlier steps succeeded.
        let mut io_fin = PipelineIo {
            entries: vec![encode_fault(inst, 0x0040_0000), [0; 8], [0; 8], [0; 8]],
            get: 0,
            put: 1,
            ops: Vec::new(),
            fail_block_window: None,
            fail_finish_flush: Some(true),
        };
        let mut st_fin = ServiceState::new(4, ctx);
        st_fin.servicing = true;
        let pass_fin = service_pass(&mut io_fin, &lock, &mut st_fin, &mut work, &table);
        assert_eq!(pass_fin.result, Err(ServiceError::Push(-110)));
        assert_eq!(
            io_fin.ops,
            vec![
                Op::Block(0x0040_0000),
                Op::FinishBatch(false),
                Op::Replay,
                Op::FinishBatch(true),
            ]
        );
    }
}
