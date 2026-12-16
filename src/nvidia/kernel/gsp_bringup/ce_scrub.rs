//! GSP BAR1 identity mapping & async 16B-remap GPU CE VRAM scrubber.
//!
//! Maps usable client VRAM 1:1 into BAR1 (plus a private unexposed BAR1 scratch window for
//! non-ReBAR and Turing+ CBC-clearing fallback scrubs) and manages the internal GSP Copy Engine
//! scrubber channel (`SCRUB_CE_CLIENT`) that clears both DRAM and CBC compression metadata via
//! `KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC` (`0x09`) PTEs and `LAUNCH_DMA(DISABLE_PLC=1)`.

#[cfg(not(nv_rs_edu_guest))]
use super::GSP_SESSIONS;
use super::DmaBuffer;
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
use super::{GspPciHost, GspQueueDma, GspWorkspace, LiveGspSession};
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
use crate::dma::LinuxDma;
use crate::kernel_vec::KernelVec;
#[cfg(not(nv_rs_edu_guest))]
use core::ptr;
use nv_rs_abi::NvStatus;
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
use nv_rs_core::gpu::registers::RegisterIo;
use nv_rs_core::gpu::gv100_ce_scrub::{self, AsyncScrubTracker, MAX_PUSH_DWORDS, ScrubCoverage};
use nv_rs_core::le::idx;

/// Internal RM client handle reserved for the GSP Copy Engine VRAM scrubber.
pub(crate) const SCRUB_CE_CLIENT: u32 = 0x7e00_0001;

const MAX_VRAM_FREE_BLOCKS: usize = 128;

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
const PRAMIN_WIN_REG: u32 = 0x1700;
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
const PRAMIN_BASE: u32 = 0x70_0000;
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
const UFLUSH_FB_FLUSH_REG: u32 = 0x7_0000;
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
const VF_MMU_INVALIDATE_PDB_REG: u32 = 0x00b8_30a0;
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
const VF_MMU_INVALIDATE_UPPER_PDB_REG: u32 = 0x00b8_30a4;
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
const VF_MMU_INVALIDATE_REG: u32 = 0x00b8_30b0;

const SCRUB_CTRL_VA: u64 = 0x0010_0000;
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
const SCRUB_USERD_GP_PUT_OFF: u64 = 0x008c;
const SCRUB_GPFIFO_OFF: u64 = 0x1000;
const SCRUB_GPFIFO_ENTRIES: u32 = 64;
const SCRUB_PB_OFF: u64 = 0x2000;
const SCRUB_PB_SLOTS: u32 = 16;
const SCRUB_PB_SLOT_BYTES: u64 = 0x400;
const SCRUB_SEM_OFF: u64 = 0x6000;
const SCRUB_SEM_VA: u64 = SCRUB_CTRL_VA + SCRUB_SEM_OFF;
const SCRUB_VRAM_VA_BASE: u64 = 0x2_0000_0000;

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
unsafe extern "C" {
    fn nv_rs_pci_bar1_bytes(pci: *mut core::ffi::c_void, bytes: *mut u64) -> i32;
    fn nv_rs_pci_bar1_zero_wc(pci: *mut core::ffi::c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_gsp_log(pci: *mut core::ffi::c_void, stage: u32, a: u32, b: u32);
    fn nv_rs_os_schedule_tick();
    fn nv_rs_os_cpu_clock(which: u32) -> u64;
}

/// Maps usable client VRAM 1:1 in a dedicated `0x90f1` VA space using 2 MiB huge-page PTEs
/// with `KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC` (`0x09`) so a single 360 GB/s CE
/// `LAUNCH_DMA(DISABLE_PLC=1)` pass clears both DRAM and CBC compression metadata.
pub(super) struct GspScrubCe {
    pub(super) active: bool,
    pub(super) retire_pending: bool,
    pub(super) client: u32,
    pub(super) vas_pde3: u64,
    pub(super) ctrl_dma: Option<DmaBuffer>,
    /// Unrecorded instance-block VRAM page retained until GSP-RM confirms client retirement.
    pub(super) pending_free_inst: u64,
    pub(super) vram_limit: u64,
    pub(super) work_submit_token: u32,
    pub(super) doorbell_bar0: u32,
    pub(super) gp_put: u32,
    pub(super) seq: u32,
    pub(super) pb_slot_seq: [u32; 16],
}

impl GspScrubCe {
    pub(super) const fn empty() -> Self {
        Self {
            active: false,
            retire_pending: false,
            client: 0,
            vas_pde3: 0,
            ctrl_dma: None,
            pending_free_inst: 0,
            vram_limit: 0,
            work_submit_token: 0,
            doorbell_bar0: 0,
            gp_put: 0,
            seq: 0,
            pb_slot_seq: [0; 16],
        }
    }

    pub(crate) fn reset_pb_slots(&mut self) {
        let mut i = 0usize;
        while i < self.pb_slot_seq.len() {
            self.pb_slot_seq[i] = core::hint::black_box(0);
            i += 1;
        }
    }
}

/// Heap-allocated scratch space for the GSP CE scrubber inside `GspWorkspace`.
///
/// All-zero storage (`vzalloc`) is a valid initial state.
pub(super) struct GspCeScrubWorkspace {
    pub(super) scrub_pb: [u32; MAX_PUSH_DWORDS],
    pub(super) async_scrubs: AsyncScrubTracker,
    pub(super) page_tmp: [u8; 0x1000],
}

/// Per-session BAR1 identity mapping, page-table VRAM allocator, and CE scrubber state.
pub(super) struct GspBar1CeScrubState {
    pub(super) vram_floor: u64,
    pub(super) vram_cursor: u64,
    pub(super) vram_free_blocks: [(u64, u64); MAX_VRAM_FREE_BLOCKS],
    pub(super) pending_table_frees: KernelVec<(u64, u64, u64)>,
    pub(super) bar1_identity_base: u64,
    pub(super) bar1_identity_end: u64,
    pub(super) bar1_pde3: u64,
    pub(super) bar1_scratch_va: u64,
    pub(super) bar1_scratch_pde0_entry: u64,
    pub(super) bar1_scratch_slots: u64,
    pub(super) scrub_ce: GspScrubCe,
}

impl GspBar1CeScrubState {
    pub(super) const fn empty() -> Self {
        Self {
            vram_floor: 0,
            vram_cursor: 0,
            vram_free_blocks: [(0, 0); MAX_VRAM_FREE_BLOCKS],
            pending_table_frees: KernelVec::new(),
            bar1_identity_base: 0,
            bar1_identity_end: 0,
            bar1_pde3: 0,
            bar1_scratch_va: 0,
            bar1_scratch_pde0_entry: 0,
            bar1_scratch_slots: 0,
            scrub_ce: GspScrubCe::empty(),
        }
    }

    pub(crate) fn alloc_vram(&mut self, bytes: u64, align: u64) -> Option<u64> {
        let align = align.max(0x1000);
        let size = (bytes.max(0x1000) + 0xfff) & !0xfff;
        for slot in self.vram_free_blocks.iter_mut() {
            let (base, len) = *slot;
            if len >= size && (base & (align - 1)) == 0 {
                if len == size {
                    *slot = (0, 0);
                } else {
                    *slot = (base + size, len - size);
                }
                return Some(base);
            }
        }
        let next = self.vram_cursor.checked_sub(size)? & !(align - 1);
        if next < self.vram_floor || self.vram_floor == 0 {
            return None;
        }
        self.vram_cursor = next;
        Some(next)
    }

    pub(crate) fn free_vram(&mut self, addr: u64, bytes: u64) {
        if addr == 0 || bytes == 0 || addr < self.vram_floor {
            return;
        }
        let size = (bytes + 0xfff) & !0xfff;
        let mut base = addr;
        let mut len = size;
        if base != self.vram_cursor {
            loop {
                let mut merged = false;
                for slot in self.vram_free_blocks.iter_mut() {
                    if slot.1 != 0 {
                        if slot.0.saturating_add(slot.1) == base {
                            base = slot.0;
                            len = len.saturating_add(slot.1);
                            *slot = (0, 0);
                            merged = true;
                            break;
                        }
                        if base.saturating_add(len) == slot.0 {
                            len = len.saturating_add(slot.1);
                            *slot = (0, 0);
                            merged = true;
                            break;
                        }
                    }
                }
                if !merged {
                    break;
                }
            }
        }
        if base == self.vram_cursor {
            self.vram_cursor = self.vram_cursor.saturating_add(len);
            loop {
                let mut merged = false;
                for slot in self.vram_free_blocks.iter_mut() {
                    if slot.1 != 0 && slot.0 == self.vram_cursor {
                        self.vram_cursor = self.vram_cursor.saturating_add(slot.1);
                        *slot = (0, 0);
                        merged = true;
                        break;
                    }
                }
                if !merged {
                    break;
                }
            }
            return;
        }
        for slot in self.vram_free_blocks.iter_mut() {
            if slot.1 == 0 {
                *slot = (base, len);
                return;
            }
        }
    }

    pub(crate) fn drain_pending_table_frees(&mut self, pde3: u64) {
        let mut keep_len = 0usize;
        let total = self.pending_table_frees.len();
        for i in 0..total {
            let entry = self.pending_table_frees.as_slice()[i];
            if entry.0 == pde3 || pde3 == 0 {
                self.free_vram(entry.1, entry.2);
            } else {
                self.pending_table_frees.as_mut_slice()[keep_len] = entry;
                keep_len += 1;
            }
        }
        while self.pending_table_frees.len() > keep_len {
            let _ = self.pending_table_frees.pop();
        }
    }

    #[inline(never)]
    pub(crate) fn clear_bar1_window(&mut self) {
        self.bar1_identity_base = core::hint::black_box(0);
        self.bar1_identity_end = core::hint::black_box(0);
        self.bar1_pde3 = core::hint::black_box(0);
        self.bar1_scratch_va = core::hint::black_box(0);
        self.bar1_scratch_pde0_entry = core::hint::black_box(0);
        self.bar1_scratch_slots = core::hint::black_box(0);
    }

    #[inline(never)]
    pub(crate) fn reset(&mut self) {
        self.vram_floor = core::hint::black_box(0);
        self.vram_cursor = core::hint::black_box(0);
        let mut idx = 0usize;
        while idx < self.vram_free_blocks.len() {
            self.vram_free_blocks[idx].0 = core::hint::black_box(0);
            self.vram_free_blocks[idx].1 = core::hint::black_box(0);
            idx += 1;
        }
        self.pending_table_frees.clear_and_free();
        self.clear_bar1_window();
        self.scrub_ce.active = core::hint::black_box(false);
        self.scrub_ce.retire_pending = core::hint::black_box(false);
        self.scrub_ce.client = core::hint::black_box(0);
        self.scrub_ce.vas_pde3 = core::hint::black_box(0);
        self.scrub_ce.pending_free_inst = core::hint::black_box(0);
        self.scrub_ce.vram_limit = core::hint::black_box(0);
        self.scrub_ce.work_submit_token = core::hint::black_box(0);
        self.scrub_ce.doorbell_bar0 = core::hint::black_box(0);
        self.scrub_ce.gp_put = core::hint::black_box(0);
        self.scrub_ce.seq = core::hint::black_box(0);
        self.scrub_ce.reset_pb_slots();
    }
}

/// Outcome of a GSP CE scrub submission or wait operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum GspCeScrubOutcome {
    Done,
    /// Non-blocking enqueue saw the next PB slot still in flight; caller leaves remaining
    /// bytes uncredited without waiting or retiring the channel.
    Busy,
    /// Enqueue failed before publishing `GP_PUT` / ringing the doorbell; the channel
    /// remains active and any earlier submitted prefix is still live on the GPU.
    PrePublishFallback,
    Fallback,
    RetirePending,
}

/// Returns `(bar1_identity_base, bar1_identity_len)` for `gpu_id`'s active GSP session
/// (or `(0, 0)` when absent or uninitialized).
///
/// Caller must already hold `nv_rs_rmapi_lock` (matching `KernelOs` / `rmapi_node` lock
/// ownership). Matches `gpu_id` strictly — `gpu_id == 0` is a valid GPU ID, not a wildcard.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn bar1_identity_window_locked(gpu_id: u32) -> (u64, u64) {
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let Some(session) = pool
        .sessions
        .iter()
        .find(|s| s.is_active() && s.gpu_id == gpu_id)
    else {
        return (0, 0);
    };
    let base = session.ce_scrub.bar1_identity_base;
    let len = session.ce_scrub.bar1_identity_end.saturating_sub(base);
    if base == 0 || len == 0 {
        (0, 0)
    } else {
        (base, len)
    }
}

/// Returns `true` when `gpu_id`'s active GSP session has a usable scrub provider for the
/// requested mode (`clear_cbc`), or has `retire_pending` set so callers fail closed until
/// the CE client retirement completes.
///
/// Caller must already hold `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn has_scrub_provider_locked(gpu_id: u32, clear_cbc: bool) -> bool {
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let Some(session) = pool
        .sessions
        .iter()
        .find(|s| s.is_active() && s.gpu_id == gpu_id)
    else {
        return false;
    };
    if session.ce_scrub.scrub_ce.retire_pending {
        return true;
    }
    if session.pci.is_null() {
        return false;
    }
    if session.ce_scrub.scrub_ce.active && !session.workspace.is_null() {
        return true;
    }
    let has_scratch = session.ce_scrub.bar1_scratch_va != 0
        && session.ce_scrub.bar1_scratch_pde0_entry != 0
        && session.ce_scrub.bar1_pde3 != 0;
    if clear_cbc {
        return session.family.uses_gsp_rm() && has_scratch;
    }
    let has_identity = session.ce_scrub.bar1_identity_base != 0
        && session.ce_scrub.bar1_identity_end > session.ce_scrub.bar1_identity_base;
    has_identity || has_scratch
}

/// Returns `true` when `gpu_id`'s active GSP session has an operational CE scrubber channel
/// ready to accept non-blocking background scrubs.
///
/// Caller must already hold `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn has_async_scrub_ready_locked(gpu_id: u32) -> bool {
    let pool = unsafe { &*ptr::addr_of!(GSP_SESSIONS) };
    let Some(session) = pool
        .sessions
        .iter()
        .find(|s| s.is_active() && s.gpu_id == gpu_id)
    else {
        return false;
    };
    !session.pci.is_null()
        && !session.workspace.is_null()
        && session.ce_scrub.scrub_ce.active
        && !session.ce_scrub.scrub_ce.retire_pending
}

/// Reads an existing BAR1 PDE entry or allocates, zeroes, and installs a new page table page.
///
/// Reuses valid VRAM PDEs (`(existing & 0x7) == 0x2`), refuses to overwrite populated
/// system-memory PDEs, large-page PTEs, all-ones reads, or non-zero invalid entries, and
/// reserves a `pending_table_frees` journal slot before mutating the parent PDE so a rolled-back
/// page can never be lost to OOM if the subsequent bus/TLB flush fails.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn bar1_read_or_alloc_with<C, R, Z, W>(
    state: &mut GspBar1CeScrubState,
    ctx: &mut C,
    entry_addr: u64,
    bytes: u64,
    pending_rollback_page: &mut Option<(u64, u64)>,
    mut read64: R,
    mut zero_page: Z,
    mut write64: W,
) -> Option<u64>
where
    R: FnMut(&mut C, u64) -> Result<u64, NvStatus>,
    Z: FnMut(&mut C, u64, u64) -> Result<(), NvStatus>,
    W: FnMut(&mut C, u64, u64) -> Result<(), NvStatus>,
{
    let existing = read64(ctx, entry_addr).ok()?;
    if (existing as u32) == u32::MAX || ((existing >> 32) as u32) == u32::MAX {
        return None;
    }
    // MMU v2 PDE bits 2:1 = aperture (0 invalid, 1 vidmem, 2/3 sysmem), bit 0 = IS_PTE.
    match existing & 0x7 {
        0x2 => Some(((existing >> 8) & 0x0fff_ffff) << 12),
        0x0 if existing == 0 => {
            // Reserve a rollback-journal slot before writing the parent PDE so a subsequent
            // bus/TLB flush failure cannot lose the detached page due to allocation failure.
            if !state.pending_table_frees.reserve_one() {
                return None;
            }
            let page = state.alloc_vram(bytes, 0x1000)?;
            if zero_page(ctx, page, bytes).is_err() {
                state.free_vram(page, bytes);
                return None;
            }
            if write64(ctx, entry_addr, ((page >> 12) << 8) | 2).is_err() {
                if write64(ctx, entry_addr, existing).is_ok() {
                    *pending_rollback_page = Some((page, bytes));
                }
                return None;
            }
            Some(page)
        }
        // Refuse to overwrite system-aperture PDEs, large-page PTEs, or non-zero invalid entries.
        _ => None,
    }
}

/// Finalizes BAR1 identity setup after the bus and TLB flush, draining or deferring any
/// rolled-back page table page and publishing the BAR1 identity/scratch window only when
/// complete and flushed.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_bar1_identity_setup(
    state: &mut GspBar1CeScrubState,
    pde3: u64,
    id_base: u64,
    id_end: u64,
    scratch_va: u64,
    scratch_pde0_entry: u64,
    scratch_slots: u64,
    complete: bool,
    bus_ok: bool,
    tlb_ok: bool,
    pending_rollback_page: Option<(u64, u64)>,
) {
    if bus_ok && tlb_ok {
        state.drain_pending_table_frees(pde3);
        if let Some((page, bytes)) = pending_rollback_page {
            state.free_vram(page, bytes);
        }
        if complete {
            state.bar1_identity_base = id_base;
            state.bar1_identity_end = id_end;
            state.bar1_pde3 = pde3;
            state.bar1_scratch_va = scratch_va;
            state.bar1_scratch_pde0_entry = scratch_pde0_entry;
            state.bar1_scratch_slots = if scratch_va != 0 { scratch_slots } else { 0 };
        } else {
            state.clear_bar1_window();
        }
    } else {
        state.clear_bar1_window();
        if let Some((page, bytes)) = pending_rollback_page {
            let _ = state.pending_table_frees.push((pde3, page, bytes));
        }
    }
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
fn try_host_pramin_write32(host: &mut GspPciHost<'_>, phys: u64, val: u32) -> Result<(), NvStatus> {
    let saved = host.read32(PRAMIN_WIN_REG)?;
    if let Err(e) = host.write32(PRAMIN_WIN_REG, (phys >> 16) as u32) {
        let _ = host.write32(PRAMIN_WIN_REG, saved);
        return Err(e);
    }
    let wr = host.write32(PRAMIN_BASE + (phys as u32 & 0xffff), val);
    let restore = host.write32(PRAMIN_WIN_REG, saved);
    wr?;
    restore
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
fn try_host_pramin_read32(host: &mut GspPciHost<'_>, phys: u64) -> Result<u32, NvStatus> {
    let saved = host.read32(PRAMIN_WIN_REG)?;
    if let Err(e) = host.write32(PRAMIN_WIN_REG, (phys >> 16) as u32) {
        let _ = host.write32(PRAMIN_WIN_REG, saved);
        return Err(e);
    }
    let rd = host.read32(PRAMIN_BASE + (phys as u32 & 0xffff));
    let restore = host.write32(PRAMIN_WIN_REG, saved);
    let val = rd?;
    restore?;
    Ok(val)
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
fn try_host_pramin_write64(host: &mut GspPciHost<'_>, phys: u64, val: u64) -> Result<(), NvStatus> {
    try_host_pramin_write32(host, phys, val as u32)?;
    try_host_pramin_write32(host, phys + 4, (val >> 32) as u32)
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
fn try_host_pramin_zero(host: &mut GspPciHost<'_>, phys: u64, bytes: u64) -> Result<(), NvStatus> {
    let saved = host.read32(PRAMIN_WIN_REG)?;
    let mut off = 0u64;
    let mut cur_win = u32::MAX;
    let mut err: Option<NvStatus> = None;
    while off < bytes {
        let addr = phys + off;
        let win = (addr >> 16) as u32;
        if win != cur_win {
            if let Err(e) = host.write32(PRAMIN_WIN_REG, win) {
                err = Some(e);
                break;
            }
            cur_win = win;
        }
        if let Err(e) = host.write32(PRAMIN_BASE + (addr as u32 & 0xffff), 0) {
            err = Some(e);
            break;
        }
        off += 4;
    }
    let restore = host.write32(PRAMIN_WIN_REG, saved);
    if let Some(e) = err {
        return Err(e);
    }
    restore
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
fn try_host_flush_bus(host: &mut GspPciHost<'_>) -> Result<(), NvStatus> {
    for reg in [0x7_0010u32, 0x7_0004u32, UFLUSH_FB_FLUSH_REG] {
        host.write32(reg, 1)?;
        let mut idle = false;
        for _ in 0..10_000 {
            if (host.read32(reg)? & 3) == 0 {
                idle = true;
                break;
            }
        }
        if !idle {
            return Err(NvStatus(0x65));
        }
    }
    Ok(())
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
fn host_flush_tlb_ga102(host: &mut GspPciHost<'_>, pde3: u64) -> NvStatus {
    if pde3 == 0 {
        return NvStatus::OK;
    }
    let pdb_lo = (((pde3 >> 12) as u32) & 0x0fff_ffff) << 4;
    let pdb_hi = ((pde3 >> 40) & 0xf_ffff) as u32;
    for (pdb_reg, upper_reg, inv_reg) in [
        (0x0010_0cb8_u32, 0x0010_0cec_u32, 0x0010_0cbc_u32),
        (
            VF_MMU_INVALIDATE_PDB_REG,
            VF_MMU_INVALIDATE_UPPER_PDB_REG,
            VF_MMU_INVALIDATE_REG,
        ),
    ] {
        let mut ready = false;
        for _ in 0..10_000 {
            let Ok(v) = host.read32(inv_reg) else {
                return NvStatus(0x65);
            };
            if v & 0x8000_0000 == 0 {
                ready = true;
                break;
            }
        }
        if !ready {
            return NvStatus(0x65);
        }
        if host.write32(pdb_reg, pdb_lo).is_err()
            || host.write32(upper_reg, pdb_hi).is_err()
            // TRIGGER(31) | ACK_GLOBALLY(8:7=1) | SYS_MEMBAR(6=1) | ALL_VA(0=1)
            || host.write32(inv_reg, 0x8000_00c1).is_err()
        {
            return NvStatus(0x65);
        }
        let mut done = false;
        for _ in 0..10_000 {
            let Ok(v) = host.read32(inv_reg) else {
                return NvStatus(0x65);
            };
            if v & 0x8000_0000 == 0 {
                done = true;
                break;
            }
        }
        if !done {
            return NvStatus(0x65);
        }
    }
    NvStatus::OK
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
fn read_ptimer_ns(host: &mut GspPciHost<'_>) -> u64 {
    for _ in 0..8u32 {
        let hi1 = host.read32(0x9410).unwrap_or(0);
        let lo = host.read32(0x9400).unwrap_or(0);
        let hi2 = host.read32(0x9410).unwrap_or(0);
        if hi1 == hi2 {
            return (u64::from(hi1) << 32) | u64::from(lo);
        }
    }
    0
}

/// Builds a 1:1 BAR1 identity mapping (2 MiB huge-page V2 PTEs) over `[0, video_end)` plus
/// an unexposed BAR1 scratch VA window (up to 16 x 2 MiB = 32 MiB inside one PDE0) for
/// non-ReBAR and Turing+ CBC-clearing (`0x09`) fallback scrubs.
#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[allow(dead_code)]
#[inline(never)]
pub(crate) fn setup_bar1_identity_gsp(
    session: &mut LiveGspSession,
    video_end: u64,
    bar1_pde_fallback: u64,
) {
    if session.pci.is_null() || video_end < 0x20_0000 {
        return;
    }
    let mut aperture = 0u64;
    if unsafe { nv_rs_pci_bar1_bytes(session.pci, &mut aperture) } != 0 || aperture <= 0x0800_0000 {
        return;
    }
    let mut host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        queue: None,
    };
    let bar1_blk = host.read32(0x1704).unwrap_or(0);
    if (bar1_blk & 0x8000_0000) == 0 || (bar1_blk & 0x3000_0000) != 0 {
        return;
    }
    let bar1_inst = u64::from(bar1_blk & 0x0fff_ffff) << 12;
    let Ok(pdb_lo) = try_host_pramin_read32(&mut host, bar1_inst + 0x200) else {
        return;
    };
    let Ok(pdb_hi) = try_host_pramin_read32(&mut host, bar1_inst + 0x204) else {
        return;
    };
    let pde3 = if (pdb_lo & 0x3) == 0 {
        u64::from(pdb_lo & !0xfff) | (u64::from(pdb_hi & 0xff) << 32)
    } else {
        bar1_pde_fallback
    };
    if pde3 == 0 {
        return;
    }
    let id_base = if aperture >= 0x1_0000_0000u64.saturating_add(video_end) {
        0x1_0000_0000u64
    } else if aperture > 0x4000_0000 {
        0x4000_0000u64
    } else {
        0x0800_0000u64
    };
    let mut end_va = id_base.saturating_add(video_end).min(aperture) & !0x1f_ffff;
    if end_va <= id_base {
        return;
    }
    // Keep an unexposed BAR1 scratch VA window (up to 16 x 2 MiB = 32 MiB inside one PDE0)
    // for fast WC scrubbing beyond `id_end` (non-ReBAR) and CBC-clearing scrubs (`0x09`) of
    // Turing+ compressible surfaces without displacing user BAR1 mappings.
    let (id_end, scratch_va, scratch_slots) = if end_va.saturating_add(0x20_0000) <= aperture {
        let slots = ((aperture - end_va) >> 21)
            .min(256 - ((end_va >> 21) & 0xff))
            .min(16)
            .max(1);
        (end_va, end_va, slots)
    } else if end_va.saturating_sub(id_base) >= 0x40_0000 {
        end_va -= 0x20_0000;
        (end_va, end_va, 1u64)
    } else {
        (end_va, 0, 0u64)
    };

    let mut pending_rollback_page: Option<(u64, u64)> = None;
    let bar1_read_or_alloc = |state: &mut GspBar1CeScrubState,
                              host: &mut GspPciHost<'_>,
                              entry_addr: u64,
                              bytes: u64,
                              pending_rollback: &mut Option<(u64, u64)>|
     -> Option<u64> {
        bar1_read_or_alloc_with(
            state,
            host,
            entry_addr,
            bytes,
            pending_rollback,
            |h, addr| {
                let lo = try_host_pramin_read32(h, addr)?;
                let hi = try_host_pramin_read32(h, addr + 4)?;
                Ok(u64::from(lo) | (u64::from(hi) << 32))
            },
            |h, page, sz| try_host_pramin_zero(h, page, sz),
            |h, addr, val| try_host_pramin_write64(h, addr, val),
        )
    };

    let bar1_kind = if session.family.uses_gsp_rm() {
        nv_rs_core::mmu::v2_map::KIND_GENERIC_MEMORY
    } else {
        nv_rs_core::mmu::v2_map::KIND_PITCH
    };
    let mut complete = true;
    let map_end = if scratch_va != 0 {
        scratch_va.saturating_add(scratch_slots.saturating_mul(0x20_0000))
    } else {
        id_end
    };
    let mut scratch_pde0_entry = 0u64;
    // Stop advertising any previously published BAR1 window before modifying PTEs so a
    // partial rebuild can never leave stale addresses paired with a new slot count.
    session.ce_scrub.clear_bar1_window();
    let mut dir_va = id_base & !((1u64 << 29) - 1);
    while dir_va < map_end {
        let i3 = (dir_va >> 47) & 0x3;
        let Some(pde2) = bar1_read_or_alloc(
            &mut session.ce_scrub,
            &mut host,
            pde3 + i3 * 8,
            0x1000,
            &mut pending_rollback_page,
        ) else {
            complete = false;
            break;
        };
        let i2 = (dir_va >> 38) & 0x1ff;
        let Some(pde1) = bar1_read_or_alloc(
            &mut session.ce_scrub,
            &mut host,
            pde2 + i2 * 8,
            0x1000,
            &mut pending_rollback_page,
        ) else {
            complete = false;
            break;
        };
        let i1 = (dir_va >> 29) & 0x1ff;
        let Some(pde0) = bar1_read_or_alloc(
            &mut session.ce_scrub,
            &mut host,
            pde1 + i1 * 8,
            0x2000,
            &mut pending_rollback_page,
        ) else {
            complete = false;
            break;
        };
        for slot in 0..256u64 {
            let va = dir_va + (slot << 21);
            if va < id_base {
                continue;
            }
            if va >= id_end {
                if scratch_va != 0 && va >= scratch_va && va < map_end {
                    if va == scratch_va {
                        scratch_pde0_entry = pde0 + slot * 16;
                    }
                    if try_host_pramin_write64(&mut host, pde0 + slot * 16, 0).is_err()
                        || try_host_pramin_write64(&mut host, pde0 + slot * 16 + 8, 0).is_err()
                    {
                        complete = false;
                        break;
                    }
                }
                if va >= map_end {
                    break;
                }
                continue;
            }
            let phys = va - id_base;
            let pte_lo = nv_rs_core::mmu::v2_map::encode_v2_pte(phys, 0, bar1_kind, false, false);
            if try_host_pramin_write64(&mut host, pde0 + slot * 16, pte_lo).is_err()
                || try_host_pramin_write64(&mut host, pde0 + slot * 16 + 8, 0).is_err()
            {
                complete = false;
                break;
            }
        }
        if !complete {
            break;
        }
        dir_va += 1u64 << 29;
    }
    let bus_ok = try_host_flush_bus(&mut host).is_ok();
    let tlb_ok = host_flush_tlb_ga102(&mut host, pde3) == NvStatus::OK;
    finish_bar1_identity_setup(
        &mut session.ce_scrub,
        pde3,
        id_base,
        id_end,
        scratch_va,
        scratch_pde0_entry,
        scratch_slots,
        complete,
        bus_ok,
        tlb_ok,
        pending_rollback_page,
    );
    unsafe {
        nv_rs_gsp_log(
            session.pci,
            85,
            (pde3 >> 12) as u32,
            ((id_end - id_base) >> 20) as u32,
        )
    };
}

/// Generic rollback helper for failed GSP CE scrubber setup.
///
/// Frees `unrecorded_inst` and releases `ctrl_dma` only once GSP-RM confirms retirement of
/// `SCRUB_CE_CLIENT` (`OK` or `OBJECT_NOT_FOUND` `0x57`); otherwise keeps `retire_pending = true`
/// and retains `ctrl_dma` so hardware cannot DMA into freed pages.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub(super) fn abort_scrub_ce_setup_with<F, R>(
    state: &mut GspBar1CeScrubState,
    has_client: bool,
    ctrl_dma: Option<DmaBuffer>,
    unrecorded_inst: u64,
    mut free_client: F,
    mut release_dma: R,
) -> bool
where
    F: FnMut(u32) -> NvStatus,
    R: FnMut(DmaBuffer),
{
    let retired = if has_client {
        let fst = free_client(SCRUB_CE_CLIENT);
        fst == NvStatus::OK || fst == NvStatus(0x57)
    } else {
        true
    };
    if retired {
        if unrecorded_inst != 0 {
            state.free_vram(unrecorded_inst, 0x1000);
        }
        let pending_inst = state.scrub_ce.pending_free_inst;
        state.scrub_ce.pending_free_inst = 0;
        if pending_inst != 0 && pending_inst != unrecorded_inst {
            state.free_vram(pending_inst, 0x1000);
        }
        if let Some(buf) = ctrl_dma {
            release_dma(buf);
        }
        if let Some(buf) = state.scrub_ce.ctrl_dma.take() {
            release_dma(buf);
        }
        state.scrub_ce.active = false;
        state.scrub_ce.retire_pending = false;
        state.scrub_ce.client = 0;
        state.scrub_ce.vas_pde3 = 0;
    } else {
        state.scrub_ce.active = false;
        state.scrub_ce.retire_pending = true;
        state.scrub_ce.client = SCRUB_CE_CLIENT;
        if let Some(buf) = ctrl_dma {
            state.scrub_ce.ctrl_dma = Some(buf);
        }
        if unrecorded_inst != 0 {
            state.scrub_ce.pending_free_inst = unrecorded_inst;
        }
    }
    retired
}

/// Generic fail-closed retirement helper for the GSP CE scrubber.
///
/// Stops accepting new submits, clears pending async scrub tracking, and frees
/// `SCRUB_CE_CLIENT`. Returns `true` only once GSP-RM confirms retirement (`OK` or `0x57`).
#[inline(never)]
pub(super) fn stop_and_retire_scrub_ce_with<F, R>(
    state: &mut GspBar1CeScrubState,
    async_scrubs: &mut AsyncScrubTracker,
    mut free_client: F,
    mut release_dma: R,
) -> bool
where
    F: FnMut(u32) -> NvStatus,
    R: FnMut(DmaBuffer),
{
    state.scrub_ce.active = false;
    state.scrub_ce.reset_pb_slots();
    async_scrubs.clear();
    let sc_client = state.scrub_ce.client;
    if sc_client == 0 {
        let pending_inst = state.scrub_ce.pending_free_inst;
        state.scrub_ce.pending_free_inst = 0;
        if pending_inst != 0 {
            state.free_vram(pending_inst, 0x1000);
        }
        state.scrub_ce.retire_pending = false;
        return true;
    }
    let fst = free_client(sc_client);
    let retired = fst == NvStatus::OK || fst == NvStatus(0x57);
    if retired {
        if let Some(buf) = state.scrub_ce.ctrl_dma.take() {
            release_dma(buf);
        }
        let pending_inst = state.scrub_ce.pending_free_inst;
        state.scrub_ce.pending_free_inst = 0;
        if pending_inst != 0 {
            state.free_vram(pending_inst, 0x1000);
        }
        state.scrub_ce.client = 0;
        state.scrub_ce.vas_pde3 = 0;
        state.scrub_ce.retire_pending = false;
        true
    } else {
        state.scrub_ce.retire_pending = true;
        false
    }
}

/// Immediately disables scrubber submissions, clears async scrub tracking, and records
/// deferred retirement without issuing a synchronous GSP `FREE` RPC.
///
/// Used on the non-blocking background scrub-on-free path so backing release never stalls
/// waiting on a firmware reply; subsequent synchronous scrubs or session teardown must
/// confirm retirement before permitting CPU/BAR1 fallback or reuse.
#[inline(never)]
pub(crate) fn defer_retire_scrub_ce(
    state: &mut GspBar1CeScrubState,
    async_scrubs: &mut AsyncScrubTracker,
) {
    state.scrub_ce.active = false;
    state.scrub_ce.reset_pb_slots();
    async_scrubs.clear();
    if state.scrub_ce.client != 0 {
        state.scrub_ce.retire_pending = true;
    }
}

/// Hardware interface for testable GSP CE scrubber semaphore waits and GPFIFO submits.
pub(crate) trait ScrubCeIo {
    fn read_sem(&mut self) -> Option<u32>;
    fn read_ptimer_ns(&mut self) -> u64;
    fn host_monotonic_ns(&mut self) -> u64;
    fn busy_us(&mut self, us: u32);
    fn schedule_tick(&mut self);
    fn write_pb(&mut self, pb_off: u64, bytes: &[u8]) -> Result<(), ()>;
    fn write_gpfifo_and_flush(&mut self, gp_off: u64, gp_bytes: &[u8; 8]) -> Result<(), ()>;
    fn write_gp_put_and_ring(
        &mut self,
        next_put: u32,
        doorbell_bar0: u32,
        token: u32,
    ) -> Result<(), ()>;
    fn log_error(&mut self, tag: u32, seq: u32);
    fn retire_client(&mut self, state: &mut GspBar1CeScrubState, ws: &mut GspCeScrubWorkspace)
    -> bool;
}

#[inline(never)]
pub(crate) fn gsp_ce_scrub_wait_with<I: ScrubCeIo>(
    state: &mut GspBar1CeScrubState,
    ws: &mut GspCeScrubWorkspace,
    io: &mut I,
    target_seq: u32,
    timeout_us: u32,
) -> GspCeScrubOutcome {
    let mut read_failed = false;
    match io.read_sem() {
        Some(sem0) if gv100_ce_scrub::scrub_seq_reached(sem0, target_seq) => {
            return GspCeScrubOutcome::Done;
        }
        Some(_) => {}
        None => read_failed = true,
    }
    if !read_failed {
        for _ in 0..64u32 {
            match io.read_sem() {
                Some(sem) if gv100_ce_scrub::scrub_seq_reached(sem, target_seq) => {
                    return GspCeScrubOutcome::Done;
                }
                Some(_) => core::hint::spin_loop(),
                None => {
                    read_failed = true;
                    break;
                }
            }
        }
    }
    let timeout_ns = u64::from(timeout_us).saturating_mul(1_000);
    let host_start_ns = if !read_failed {
        io.host_monotonic_ns()
    } else {
        0
    };
    if !read_failed {
        let fast_us = timeout_us.min(4_000);
        for _ in 0..fast_us {
            io.busy_us(1);
            match io.read_sem() {
                Some(sem) if gv100_ce_scrub::scrub_seq_reached(sem, target_seq) => {
                    return GspCeScrubOutcome::Done;
                }
                Some(_) => {}
                None => {
                    read_failed = true;
                    break;
                }
            }
            if io.host_monotonic_ns().wrapping_sub(host_start_ns) >= timeout_ns {
                break;
            }
        }
    }
    if !read_failed && io.host_monotonic_ns().wrapping_sub(host_start_ns) < timeout_ns {
        let start_ns = io.read_ptimer_ns();
        let mut prev_ns = start_ns;
        let safety_ticks = timeout_us.div_ceil(100).max(100).saturating_mul(2);
        for _ in 0..safety_ticks {
            io.schedule_tick();
            match io.read_sem() {
                Some(sem) if gv100_ce_scrub::scrub_seq_reached(sem, target_seq) => {
                    return GspCeScrubOutcome::Done;
                }
                Some(_) => {}
                None => {
                    read_failed = true;
                    break;
                }
            }
            if io.host_monotonic_ns().wrapping_sub(host_start_ns) >= timeout_ns {
                break;
            }
            let now_ns = io.read_ptimer_ns();
            if now_ns.wrapping_sub(start_ns) >= timeout_ns {
                break;
            }
            if now_ns.wrapping_sub(prev_ns) < 100_000 {
                io.busy_us(100);
            }
            prev_ns = io.read_ptimer_ns();
        }
    }
    // Fail-closed: whether the wait timed out or semaphore reads failed, stop and retire the
    // scrubber channel before allowing CPU fallback or reuse so a delayed GPU clear cannot
    // erase subsequently granted VRAM.
    io.log_error(if read_failed { 0xdead_0003 } else { 0xdead_0001 }, target_seq);
    if io.retire_client(state, ws) {
        GspCeScrubOutcome::Fallback
    } else {
        GspCeScrubOutcome::RetirePending
    }
}

#[inline(never)]
fn gsp_ce_scrub_enqueue_inner<I: ScrubCeIo>(
    state: &mut GspBar1CeScrubState,
    ws: &mut GspCeScrubWorkspace,
    io: &mut I,
    dwords: usize,
    seq: u32,
    timeout_us: u32,
    wait_on_busy: bool,
) -> GspCeScrubOutcome {
    if dwords == 0 || dwords * 4 > SCRUB_PB_SLOT_BYTES as usize || dwords * 4 > ws.page_tmp.len() {
        return GspCeScrubOutcome::PrePublishFallback;
    }
    let gp_put = state.scrub_ce.gp_put % SCRUB_GPFIFO_ENTRIES;
    let slot = (gp_put % SCRUB_PB_SLOTS) as usize;
    let prev_slot_seq = state.scrub_ce.pb_slot_seq[slot];
    if prev_slot_seq != 0 {
        if wait_on_busy {
            match gsp_ce_scrub_wait_with(state, ws, io, prev_slot_seq, timeout_us) {
                GspCeScrubOutcome::Done => {}
                other => return other,
            }
        } else {
            match io.read_sem() {
                Some(done_seq) if gv100_ce_scrub::scrub_seq_reached(done_seq, prev_slot_seq) => {}
                Some(_) => return GspCeScrubOutcome::Busy,
                None => {
                    io.log_error(0xdead_0003, prev_slot_seq);
                    defer_retire_scrub_ce(state, &mut ws.async_scrubs);
                    return GspCeScrubOutcome::RetirePending;
                }
            }
        }
    }
    let pb_off = SCRUB_PB_OFF + (slot as u64) * SCRUB_PB_SLOT_BYTES;
    let pb_va = SCRUB_CTRL_VA + pb_off;
    for i in 0..dwords {
        idx::put_u32(&mut ws.page_tmp, i * 4, ws.scrub_pb[i]);
    }
    if io.write_pb(pb_off, &ws.page_tmp[..dwords * 4]).is_err() {
        return GspCeScrubOutcome::PrePublishFallback;
    }
    let gp = gv100_ce_scrub::encode_gpfifo_entry_user(pb_va, dwords as u32);
    let mut gp_bytes = [0u8; 8];
    idx::put_u32(&mut gp_bytes, 0, gp[0]);
    idx::put_u32(&mut gp_bytes, 4, gp[1]);
    let gp_off = SCRUB_GPFIFO_OFF + u64::from(gp_put) * 8;
    if io.write_gpfifo_and_flush(gp_off, &gp_bytes).is_err() {
        return GspCeScrubOutcome::PrePublishFallback;
    }
    let next_put = (gp_put + 1) % SCRUB_GPFIFO_ENTRIES;
    let doorbell_bar0 = state.scrub_ce.doorbell_bar0;
    let token = state.scrub_ce.work_submit_token;
    if io
        .write_gp_put_and_ring(next_put, doorbell_bar0, token)
        .is_ok()
    {
        state.scrub_ce.gp_put = next_put;
        state.scrub_ce.seq = seq;
        state.scrub_ce.pb_slot_seq[slot] = seq;
        return GspCeScrubOutcome::Done;
    }
    io.log_error(0xdead_0002, seq);
    if !wait_on_busy {
        defer_retire_scrub_ce(state, &mut ws.async_scrubs);
        return GspCeScrubOutcome::RetirePending;
    }
    if io.retire_client(state, ws) {
        GspCeScrubOutcome::Fallback
    } else {
        GspCeScrubOutcome::RetirePending
    }
}

#[inline(never)]
pub(crate) fn gsp_ce_scrub_enqueue_with<I: ScrubCeIo>(
    state: &mut GspBar1CeScrubState,
    ws: &mut GspCeScrubWorkspace,
    io: &mut I,
    dwords: usize,
    seq: u32,
    timeout_us: u32,
) -> GspCeScrubOutcome {
    gsp_ce_scrub_enqueue_inner(state, ws, io, dwords, seq, timeout_us, true)
}

#[inline(never)]
pub(crate) fn gsp_ce_scrub_try_enqueue_with<I: ScrubCeIo>(
    state: &mut GspBar1CeScrubState,
    ws: &mut GspCeScrubWorkspace,
    io: &mut I,
    dwords: usize,
    seq: u32,
) -> GspCeScrubOutcome {
    gsp_ce_scrub_enqueue_inner(state, ws, io, dwords, seq, 0, false)
}

#[inline(never)]
pub(crate) fn gsp_ce_scrub_submit_with<I: ScrubCeIo>(
    state: &mut GspBar1CeScrubState,
    ws: &mut GspCeScrubWorkspace,
    io: &mut I,
    dwords: usize,
    seq: u32,
    timeout_us: u32,
) -> GspCeScrubOutcome {
    match gsp_ce_scrub_enqueue_with(state, ws, io, dwords, seq, timeout_us) {
        GspCeScrubOutcome::Done => gsp_ce_scrub_wait_with(state, ws, io, seq, timeout_us),
        other => other,
    }
}

#[inline(never)]
pub(crate) fn scrub_ce_memset_zero_with<I: ScrubCeIo>(
    state: &mut GspBar1CeScrubState,
    ws: &mut GspCeScrubWorkspace,
    io: &mut I,
    offset: u64,
    bytes: u64,
) -> GspCeScrubOutcome {
    if state.scrub_ce.retire_pending {
        return if io.retire_client(state, ws) {
            GspCeScrubOutcome::Fallback
        } else {
            GspCeScrubOutcome::RetirePending
        };
    }
    if !state.scrub_ce.active || bytes == 0 {
        return GspCeScrubOutcome::Fallback;
    }
    let Some(end) = offset.checked_add(bytes) else {
        return GspCeScrubOutcome::Fallback;
    };
    // Fast path: if this VRAM extent was already queued for background CE scrub-on-free,
    // wait only for its completion semaphore (0 us if the GPU already finished it).
    // If the semaphore cannot be read, fail closed and retire the channel before allowing
    // CPU/BAR1 fallback so any in-flight async clear cannot race with reallocation.
    let Some(done_seq) = io.read_sem() else {
        io.log_error(0xdead_0003, state.scrub_ce.seq);
        return if io.retire_client(state, ws) {
            GspCeScrubOutcome::Fallback
        } else {
            GspCeScrubOutcome::RetirePending
        };
    };
    if end > state.scrub_ce.vram_limit {
        let overlap_pending = if offset < state.scrub_ce.vram_limit {
            let overlap_len = state.scrub_ce.vram_limit - offset;
            let seq = ws.async_scrubs.overlapping_pending_seq(offset, overlap_len, done_seq);
            ws.async_scrubs.remove_range(offset, overlap_len);
            seq
        } else {
            None
        };
        if let Some(pending_seq) = overlap_pending {
            return match gsp_ce_scrub_wait_with(state, ws, io, pending_seq, 2_000_000) {
                GspCeScrubOutcome::RetirePending => GspCeScrubOutcome::RetirePending,
                _ => GspCeScrubOutcome::Fallback,
            };
        }
        return GspCeScrubOutcome::Fallback;
    }
    match ws.async_scrubs.take_covering(offset, bytes, done_seq) {
        Some(ScrubCoverage::Completed) => return GspCeScrubOutcome::Done,
        Some(ScrubCoverage::Pending(target_seq)) => {
            return gsp_ce_scrub_wait_with(state, ws, io, target_seq, 2_000_000);
        }
        None => {}
    }
    let mut overlap_pending = ws.async_scrubs.overlapping_pending_seq(offset, bytes, done_seq);
    if !ws.async_scrubs.remove_range(offset, bytes) {
        // Splitting an overlapping pending extent at full tracker capacity could not retain
        // both fragments; wait synchronously for the overlapping fence (or retire on failure)
        // with no fallback so no pending fragment can become untracked.
        let wait_seq = overlap_pending.unwrap_or(state.scrub_ce.seq);
        match gsp_ce_scrub_wait_with(state, ws, io, wait_seq, 2_000_000) {
            GspCeScrubOutcome::Done => {
                ws.async_scrubs.retire_completed(wait_seq);
                overlap_pending = None;
            }
            other => return other,
        }
    }
    let mut cur = offset;
    let mut rem = bytes;
    while rem > 0 {
        let seq = state.scrub_ce.seq.wrapping_add(1).max(1);
        let Some((dwords, covered)) = gv100_ce_scrub::encode_virtual_memset_zero_push(
            SCRUB_VRAM_VA_BASE + cur,
            rem,
            SCRUB_SEM_VA,
            seq,
            true,
            &mut ws.scrub_pb,
        ) else {
            if cur == offset {
                if let Some(pending_seq) = overlap_pending {
                    return match gsp_ce_scrub_wait_with(state, ws, io, pending_seq, 2_000_000) {
                        GspCeScrubOutcome::RetirePending => GspCeScrubOutcome::RetirePending,
                        _ => GspCeScrubOutcome::Fallback,
                    };
                }
            }
            return GspCeScrubOutcome::Fallback;
        };
        if dwords == 0 || covered == 0 {
            if cur == offset {
                if let Some(pending_seq) = overlap_pending {
                    return match gsp_ce_scrub_wait_with(state, ws, io, pending_seq, 2_000_000) {
                        GspCeScrubOutcome::RetirePending => GspCeScrubOutcome::RetirePending,
                        _ => GspCeScrubOutcome::Fallback,
                    };
                }
            }
            return GspCeScrubOutcome::Fallback;
        }
        match gsp_ce_scrub_submit_with(state, ws, io, dwords, seq, 2_000_000) {
            GspCeScrubOutcome::Done => {}
            GspCeScrubOutcome::PrePublishFallback => {
                if cur == offset {
                    if let Some(pending_seq) = overlap_pending {
                        return match gsp_ce_scrub_wait_with(state, ws, io, pending_seq, 2_000_000) {
                            GspCeScrubOutcome::RetirePending => GspCeScrubOutcome::RetirePending,
                            _ => GspCeScrubOutcome::Fallback,
                        };
                    }
                }
                return GspCeScrubOutcome::Fallback;
            }
            other => return other,
        }
        cur = cur.wrapping_add(covered);
        rem -= covered;
    }
    GspCeScrubOutcome::Done
}

#[inline(never)]
pub(crate) fn async_scrub_enqueue_with<I: ScrubCeIo>(
    state: &mut GspBar1CeScrubState,
    ws: &mut GspCeScrubWorkspace,
    io: &mut I,
    offset: u64,
    bytes: u64,
) {
    if bytes < 0x1000 || ((offset | bytes) & 3) != 0 {
        return;
    }
    let Some(end) = offset.checked_add(bytes) else {
        return;
    };
    if !state.scrub_ce.active || state.scrub_ce.retire_pending || end > state.scrub_ce.vram_limit {
        return;
    }
    let mut cur = offset;
    let mut rem = bytes;
    let mut covered_total = 0u64;
    let mut final_seq = 0u32;
    while rem > 0 {
        let seq = state.scrub_ce.seq.wrapping_add(1).max(1);
        let Some((dwords, covered)) = gv100_ce_scrub::encode_virtual_memset_zero_push(
            SCRUB_VRAM_VA_BASE + cur,
            rem,
            SCRUB_SEM_VA,
            seq,
            true,
            &mut ws.scrub_pb,
        ) else {
            break;
        };
        if dwords == 0 || covered == 0 {
            break;
        }
        match gsp_ce_scrub_try_enqueue_with(state, ws, io, dwords, seq) {
            GspCeScrubOutcome::Done => {}
            GspCeScrubOutcome::Busy | GspCeScrubOutcome::PrePublishFallback => break,
            GspCeScrubOutcome::Fallback | GspCeScrubOutcome::RetirePending => return,
        }
        final_seq = seq;
        cur = cur.wrapping_add(covered);
        covered_total = covered_total.wrapping_add(covered);
        rem -= covered;
    }
    if final_seq != 0 && covered_total != 0 {
        if let Some(done_seq) = io.read_sem() {
            if !ws
                .async_scrubs
                .insert(offset, covered_total, final_seq, done_seq)
            {
                // Tracker is full of pending extents; wait synchronously for `final_seq`
                // with no untracked fallback (retiring the channel if waiting fails) so
                // `overlapping_pending_seq` can never miss an in-flight CE clear.
                if gsp_ce_scrub_wait_with(state, ws, io, final_seq, 2_000_000)
                    == GspCeScrubOutcome::Done
                {
                    ws.async_scrubs.retire_completed(final_seq);
                    let _ = ws
                        .async_scrubs
                        .insert(offset, covered_total, final_seq, final_seq);
                }
            }
        } else {
            // Work was already rung to hardware but completion cannot be read; disable
            // submissions and defer firmware retirement immediately so the background
            // free path never stalls on a synchronous GSP FREE reply.
            io.log_error(0xdead_0003, final_seq);
            defer_retire_scrub_ce(state, &mut ws.async_scrubs);
        }
    }
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
fn send_scrub_client_free(
    session: &mut LiveGspSession,
    ws: &mut GspWorkspace,
    sc_client: u32,
) -> NvStatus {
    if session.pci.is_null() {
        return NvStatus(0x28);
    }
    let queue = match (
        session.dma.as_mut(),
        session.cmdq_dma.as_ref(),
        session.msgq_dma.as_ref(),
    ) {
        (Some(dma), Some(cmdq), Some(msgq)) => Some(GspQueueDma { dma, cmdq, msgq }),
        _ => None,
    };
    let mut host = GspPciHost {
        pci: session.pci,
        reg_save_area: [0; 8],
        queue,
    };
    match session.engine.rm_free_staged(
        &mut host,
        &mut ws.cmdq,
        &mut ws.msgq,
        &mut ws.scratch,
        &mut ws.tx_payload,
        &mut ws.rx_payload,
        sc_client,
        sc_client,
    ) {
        Ok(st) => st,
        Err((st, _)) => st,
    }
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[allow(dead_code)]
#[inline(never)]
pub(crate) fn abort_scrub_ce_setup(
    session: &mut LiveGspSession,
    ws: &mut GspWorkspace,
    has_client: bool,
    ctrl_dma: Option<DmaBuffer>,
    unrecorded_inst: u64,
    stage: u32,
    code: u32,
) {
    unsafe { nv_rs_gsp_log(session.pci, 89, 0x8000_0000 | (stage << 16) | (code & 0xffff), 0) };
    let retired = if has_client {
        let fst = send_scrub_client_free(session, ws, SCRUB_CE_CLIENT);
        fst == NvStatus::OK || fst == NvStatus(0x57)
    } else {
        true
    };
    let mut dma_opt = session.dma.as_mut();
    let _ = abort_scrub_ce_setup_with(
        &mut session.ce_scrub,
        has_client,
        ctrl_dma,
        unrecorded_inst,
        |_| if retired { NvStatus::OK } else { NvStatus(0x65) },
        |buf| {
            if let Some(dma) = dma_opt.as_deref_mut() {
                buf.release(dma);
            }
        },
    );
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
pub(crate) fn stop_and_retire_scrub_ce(
    session: &mut LiveGspSession,
    ws: &mut GspWorkspace,
) -> bool {
    let sc_client = session.ce_scrub.scrub_ce.client;
    let fst = if sc_client != 0 {
        send_scrub_client_free(session, ws, sc_client)
    } else {
        NvStatus::OK
    };
    let mut dma_opt = session.dma.as_mut();
    stop_and_retire_scrub_ce_with(
        &mut session.ce_scrub,
        &mut ws.ce_scrub.async_scrubs,
        |_| fst,
        |buf| {
            if let Some(dma) = dma_opt.as_deref_mut() {
                buf.release(dma);
            }
        },
    )
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
struct LiveScrubCeIo<'a> {
    pci: *mut core::ffi::c_void,
    dma: *mut Option<super::NativeDma>,
    ctrl: *const Option<DmaBuffer>,
    session: *mut LiveGspSession,
    ws_full: *mut GspWorkspace,
    _marker: core::marker::PhantomData<&'a mut ()>,
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
impl LiveScrubCeIo<'_> {
    unsafe fn from_raw(session: *mut LiveGspSession, ws_full: *mut GspWorkspace) -> Self {
        Self {
            pci: unsafe { (*session).pci },
            dma: unsafe { &mut (*session).dma },
            ctrl: unsafe { &(*session).ce_scrub.scrub_ce.ctrl_dma },
            session,
            ws_full,
            _marker: core::marker::PhantomData,
        }
    }

    fn dma_and_ctrl(&mut self) -> Option<(&mut LinuxDma, &DmaBuffer)> {
        let dma = unsafe { (*self.dma).as_deref_mut() }?;
        let ctrl = unsafe { (*self.ctrl).as_ref() }?;
        Some((dma, ctrl))
    }
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
impl ScrubCeIo for LiveScrubCeIo<'_> {
    fn read_sem(&mut self) -> Option<u32> {
        let (dma, ctrl) = self.dma_and_ctrl()?;
        ctrl.read_u32(dma, SCRUB_SEM_OFF)
    }

    fn read_ptimer_ns(&mut self) -> u64 {
        let mut host = GspPciHost {
            pci: self.pci,
            reg_save_area: [0; 8],
            queue: None,
        };
        read_ptimer_ns(&mut host)
    }

    fn host_monotonic_ns(&mut self) -> u64 {
        unsafe { nv_rs_os_cpu_clock(3) }
    }

    fn busy_us(&mut self, us: u32) {
        unsafe { super::nv_rs_os_busy_us(us) };
    }

    fn schedule_tick(&mut self) {
        unsafe { nv_rs_os_schedule_tick() };
    }

    fn write_pb(&mut self, pb_off: u64, bytes: &[u8]) -> Result<(), ()> {
        let (dma, ctrl) = self.dma_and_ctrl().ok_or(())?;
        unsafe { dma.write_backing(&ctrl.backing, pb_off, bytes) }.map_err(|_| ())
    }

    fn write_gpfifo_and_flush(&mut self, gp_off: u64, gp_bytes: &[u8; 8]) -> Result<(), ()> {
        let (dma, ctrl) = self.dma_and_ctrl().ok_or(())?;
        unsafe { dma.write_backing(&ctrl.backing, gp_off, gp_bytes) }.map_err(|_| ())?;
        dma.flush_backing(&ctrl.backing).map_err(|_| ())
    }

    fn write_gp_put_and_ring(
        &mut self,
        next_put: u32,
        doorbell_bar0: u32,
        token: u32,
    ) -> Result<(), ()> {
        let (dma, ctrl) = self.dma_and_ctrl().ok_or(())?;
        unsafe {
            dma.write_shared_word(&ctrl.backing, &ctrl.mapping, SCRUB_USERD_GP_PUT_OFF, next_put)
        }
        .map_err(|_| ())?;
        dma.flush_backing(&ctrl.backing).map_err(|_| ())?;
        let mut host = GspPciHost {
            pci: self.pci,
            reg_save_area: [0; 8],
            queue: None,
        };
        host.write32(doorbell_bar0, token).map_err(|_| ())
    }

    fn log_error(&mut self, tag: u32, seq: u32) {
        unsafe { nv_rs_gsp_log(self.pci, 89, tag, seq) };
    }

    fn retire_client(
        &mut self,
        _state: &mut GspBar1CeScrubState,
        _ws: &mut GspCeScrubWorkspace,
    ) -> bool {
        // SAFETY: `LiveScrubCeIo` is only created inside functions that hold exclusive `&mut`
        // access to both `LiveGspSession` and `GspWorkspace`, and `retire_client` is only called
        // after no references into `state`/`ws` are live across the call.
        let session = unsafe { &mut *self.session };
        let ws_full = unsafe { &mut *self.ws_full };
        stop_and_retire_scrub_ce(session, ws_full)
    }
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[allow(dead_code)]
#[inline(never)]
pub(crate) fn gsp_ce_scrub_enqueue(
    session: &mut LiveGspSession,
    ws: &mut GspWorkspace,
    dwords: usize,
    seq: u32,
    timeout_us: u32,
) -> GspCeScrubOutcome {
    let session_ptr: *mut LiveGspSession = session;
    let ws_ptr: *mut GspWorkspace = ws;
    // SAFETY: `io` only dereferences `session`/`ws_full` inside `retire_client` (on error path)
    // and never aliases `ce_scrub` fields simultaneously with `dma`/`ctrl` reads.
    let mut io = unsafe { LiveScrubCeIo::from_raw(session_ptr, ws_ptr) };
    let state = unsafe { &mut (*session_ptr).ce_scrub };
    let ce_ws = unsafe { &mut (*ws_ptr).ce_scrub };
    gsp_ce_scrub_enqueue_with(state, ce_ws, &mut io, dwords, seq, timeout_us)
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[allow(dead_code)]
#[inline(never)]
pub(crate) fn gsp_ce_scrub_submit(
    session: &mut LiveGspSession,
    ws: &mut GspWorkspace,
    dwords: usize,
    seq: u32,
    timeout_us: u32,
) -> GspCeScrubOutcome {
    let session_ptr: *mut LiveGspSession = session;
    let ws_ptr: *mut GspWorkspace = ws;
    let mut io = unsafe { LiveScrubCeIo::from_raw(session_ptr, ws_ptr) };
    let state = unsafe { &mut (*session_ptr).ce_scrub };
    let ce_ws = unsafe { &mut (*ws_ptr).ce_scrub };
    gsp_ce_scrub_submit_with(state, ce_ws, &mut io, dwords, seq, timeout_us)
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
#[inline(never)]
pub(crate) fn scrub_ce_memset_zero_gsp(
    session: &mut LiveGspSession,
    offset: u64,
    bytes: u64,
) -> GspCeScrubOutcome {
    if session.workspace.is_null() {
        return if session.ce_scrub.scrub_ce.retire_pending {
            GspCeScrubOutcome::RetirePending
        } else {
            GspCeScrubOutcome::Fallback
        };
    }
    let session_ptr: *mut LiveGspSession = session;
    let ws_ptr = session.workspace;
    let mut io = unsafe { LiveScrubCeIo::from_raw(session_ptr, ws_ptr) };
    let state = unsafe { &mut (*session_ptr).ce_scrub };
    let ce_ws = unsafe { &mut (*ws_ptr).ce_scrub };
    scrub_ce_memset_zero_with(state, ce_ws, &mut io, offset, bytes)
}

/// Enqueues a non-blocking hardware CE scrub when a user VRAM extent is freed so the next
/// allocation reusing that range only fences on completion instead of stalling synchronously.
///
/// Caller must already hold `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn async_scrub_video_memory_locked(gpu_id: u32, offset: u64, bytes: u64) {
    #[cfg(not(test))]
    {
        if bytes < 0x1000 || ((offset | bytes) & 3) != 0 {
            return;
        }
        let Some(end) = offset.checked_add(bytes) else {
            return;
        };
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let Some(session) = pool.by_gpu_mut(gpu_id) else {
            return;
        };
        if !session.is_active()
            || session.pci.is_null()
            || session.workspace.is_null()
            || !session.ce_scrub.scrub_ce.active
            || session.ce_scrub.scrub_ce.retire_pending
            || end > session.ce_scrub.scrub_ce.vram_limit
        {
            return;
        }
        let session_ptr: *mut LiveGspSession = session;
        let ws_ptr = session.workspace;
        let mut io = unsafe { LiveScrubCeIo::from_raw(session_ptr, ws_ptr) };
        let state = unsafe { &mut (*session_ptr).ce_scrub };
        let ce_ws = unsafe { &mut (*ws_ptr).ce_scrub };
        async_scrub_enqueue_with(state, ce_ws, &mut io, offset, bytes);
    }
    #[cfg(test)]
    {
        let _ = (gpu_id, offset, bytes);
    }
}

/// Synchronously zeroes `[offset, offset + bytes)` of VRAM on an active GSP session,
/// preferring the hardware CE scrubber (or its async scrub-on-free fence) and falling back
/// to BAR1 identity WC zero / BAR1 scratch VA WC zero (with kind `0x09` when `clear_cbc`).
///
/// Caller must already hold `nv_rs_rmapi_lock`.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn scrub_video_memory_for_kind_locked(
    gpu_id: u32,
    offset: u64,
    bytes: u64,
    clear_cbc: bool,
) -> NvStatus {
    if bytes == 0 {
        return NvStatus::OK;
    }
    if ((offset | bytes) & 3) != 0 || offset.checked_add(bytes).is_none() {
        return NvStatus::INVALID_ARGUMENT;
    }
    #[cfg(test)]
    {
        let _ = (gpu_id, clear_cbc);
        NvStatus::OK
    }
    #[cfg(not(test))]
    {
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let Some(session) = pool.by_gpu_mut(gpu_id) else {
            return nv_rs_core::rmapi::status::INVALID_STATE;
        };
        if !session.is_active() || session.pci.is_null() {
            return nv_rs_core::rmapi::status::INVALID_STATE;
        }
        match scrub_ce_memset_zero_gsp(session, offset, bytes) {
            GspCeScrubOutcome::Done => return NvStatus::OK,
            GspCeScrubOutcome::RetirePending => return NvStatus(0x65),
            GspCeScrubOutcome::Fallback
            | GspCeScrubOutcome::PrePublishFallback
            | GspCeScrubOutcome::Busy => {}
        }
        let pci = session.pci;
        let id_base = session.ce_scrub.bar1_identity_base;
        let id_len = session.ce_scrub.bar1_identity_end.saturating_sub(id_base);
        let scratch_va = session.ce_scrub.bar1_scratch_va;
        let scratch_pde0 = session.ce_scrub.bar1_scratch_pde0_entry;
        let scratch_slots = session.ce_scrub.bar1_scratch_slots.max(1);
        let bar1_pde3 = session.ce_scrub.bar1_pde3;
        let use_cbc_scrub = clear_cbc && session.family.uses_gsp_rm();
        let bar1_kind = if use_cbc_scrub {
            nv_rs_core::mmu::v2_map::KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC
        } else if session.family.uses_gsp_rm() {
            nv_rs_core::mmu::v2_map::KIND_GENERIC_MEMORY
        } else {
            nv_rs_core::mmu::v2_map::KIND_PITCH
        };
        let mut host = GspPciHost {
            pci,
            reg_save_area: [0; 8],
            queue: None,
        };

        let mut pos = 0u64;
        // Fast WC zero for uncompressed allocations covered by the 1:1 BAR1 identity window.
        // Compressible Turing+ allocations skip this path and scrub via `bar1_scratch_va`
        // with `KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC` (0x09) so both VRAM and CBC
        // compression metadata are cleared (`memmgrGetPteKindForScrubber_TU102`).
        if !use_cbc_scrub && id_base != 0 && offset < id_len {
            let fast_len = bytes.min(id_len - offset);
            let Some(bar1_off) = id_base.checked_add(offset) else {
                return NvStatus::INVALID_ARGUMENT;
            };
            if unsafe { nv_rs_pci_bar1_zero_wc(pci, bar1_off, fast_len) } != 0 {
                return NvStatus(0x65);
            }
            if try_host_flush_bus(&mut host).is_err() {
                return NvStatus(0x65);
            }
            pos = fast_len;
        }

        // Remainder outside BAR1 identity window or CBC-clearing scrub via `bar1_scratch_va`.
        if pos < bytes {
            let rem = bytes - pos;
            let cur = offset + pos;
            if !use_cbc_scrub && rem <= 0x1_0000 {
                if try_host_pramin_zero(&mut host, cur, rem).is_err()
                    || try_host_flush_bus(&mut host).is_err()
                {
                    return NvStatus(0x65);
                }
                return NvStatus::OK;
            }
            if scratch_va != 0 && scratch_pde0 != 0 && bar1_pde3 != 0 {
                let max_window = scratch_slots * 0x20_0000;
                while pos < bytes {
                    let phys = offset + pos;
                    let page_base = phys & !0x1f_ffff;
                    let intra = phys & 0x1f_ffff;
                    let chunk = (bytes - pos).min(max_window - intra);
                    let n_slots = (intra + chunk).div_ceil(0x20_0000).min(scratch_slots);
                    let mut map_ok = true;
                    let mut installed = 0u64;
                    while installed < n_slots {
                        let slot_phys = page_base + installed * 0x20_0000;
                        let pte_lo = nv_rs_core::mmu::v2_map::encode_v2_pte(
                            slot_phys, 0, bar1_kind, false, false,
                        );
                        let entry = scratch_pde0 + installed * 16;
                        if try_host_pramin_write64(&mut host, entry, pte_lo).is_err()
                            || try_host_pramin_write64(&mut host, entry + 8, 0).is_err()
                        {
                            map_ok = false;
                            break;
                        }
                        installed += 1;
                    }
                    if !map_ok
                        || try_host_flush_bus(&mut host).is_err()
                        || host_flush_tlb_ga102(&mut host, bar1_pde3) != NvStatus::OK
                    {
                        let mut k = 0u64;
                        while k < n_slots {
                            let _ = try_host_pramin_write64(&mut host, scratch_pde0 + k * 16, 0);
                            k += 1;
                        }
                        let _ = try_host_flush_bus(&mut host);
                        let _ = host_flush_tlb_ga102(&mut host, bar1_pde3);
                        return NvStatus(0x65);
                    }
                    let rc = unsafe { nv_rs_pci_bar1_zero_wc(pci, scratch_va + intra, chunk) };
                    let mut clear_ok = true;
                    let mut k = 0u64;
                    while k < n_slots {
                        if try_host_pramin_write64(&mut host, scratch_pde0 + k * 16, 0).is_err() {
                            clear_ok = false;
                        }
                        k += 1;
                    }
                    clear_ok = clear_ok
                        && try_host_flush_bus(&mut host).is_ok()
                        && host_flush_tlb_ga102(&mut host, bar1_pde3) == NvStatus::OK;
                    if rc != 0 || !clear_ok {
                        return NvStatus(0x65);
                    }
                    pos += chunk;
                }
                return NvStatus::OK;
            }
            return NvStatus(0x65);
        }
        NvStatus::OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::Ordering;

    struct MockScrubIo {
        sem: Option<u32>,
        sem_after_schedule_ticks: Option<(usize, u32)>,
        auto_advance_sem_on_ring: bool,
        ptimer_ns: u64,
        ptimer_step_ns: u64,
        host_ns: u64,
        host_schedule_tick_ns: u64,
        pb_writes: std::vec::Vec<(u64, usize)>,
        gpfifo_writes: std::vec::Vec<(u64, [u8; 8])>,
        doorbell_rings: std::vec::Vec<(u32, u32, u32)>,
        errors: std::vec::Vec<(u32, u32)>,
        fail_pb: bool,
        fail_pb_after: Option<usize>,
        fail_gpfifo: bool,
        fail_ring: bool,
        fail_ring_after: Option<usize>,
        retire_status: NvStatus,
        retire_calls: usize,
        busy_us_calls: usize,
        schedule_tick_calls: usize,
    }

    impl MockScrubIo {
        fn new() -> Self {
            Self {
                sem: Some(0),
                sem_after_schedule_ticks: None,
                auto_advance_sem_on_ring: false,
                ptimer_ns: 0,
                ptimer_step_ns: 1_000_000,
                host_ns: 0,
                host_schedule_tick_ns: 1_000_000,
                pb_writes: std::vec::Vec::new(),
                gpfifo_writes: std::vec::Vec::new(),
                doorbell_rings: std::vec::Vec::new(),
                errors: std::vec::Vec::new(),
                fail_pb: false,
                fail_pb_after: None,
                fail_gpfifo: false,
                fail_ring: false,
                fail_ring_after: None,
                retire_status: NvStatus::OK,
                retire_calls: 0,
                busy_us_calls: 0,
                schedule_tick_calls: 0,
            }
        }
    }

    impl ScrubCeIo for MockScrubIo {
        fn read_sem(&mut self) -> Option<u32> {
            self.sem
        }

        fn read_ptimer_ns(&mut self) -> u64 {
            let now = self.ptimer_ns;
            self.ptimer_ns = self.ptimer_ns.wrapping_add(self.ptimer_step_ns);
            now
        }

        fn host_monotonic_ns(&mut self) -> u64 {
            self.host_ns
        }

        fn busy_us(&mut self, us: u32) {
            self.busy_us_calls += 1;
            let delta = u64::from(us).saturating_mul(1_000);
            self.ptimer_ns = self.ptimer_ns.wrapping_add(delta);
            self.host_ns = self.host_ns.wrapping_add(delta);
        }

        fn schedule_tick(&mut self) {
            self.schedule_tick_calls += 1;
            self.host_ns = self.host_ns.wrapping_add(self.host_schedule_tick_ns);
            if let Some((at_tick, seq)) = self.sem_after_schedule_ticks {
                if self.schedule_tick_calls >= at_tick {
                    self.sem = Some(seq);
                }
            }
        }

        fn write_pb(&mut self, pb_off: u64, bytes: &[u8]) -> Result<(), ()> {
            if self.fail_pb || self.fail_pb_after.is_some_and(|n| self.pb_writes.len() >= n) {
                return Err(());
            }
            self.pb_writes.push((pb_off, bytes.len()));
            Ok(())
        }

        fn write_gpfifo_and_flush(&mut self, gp_off: u64, gp_bytes: &[u8; 8]) -> Result<(), ()> {
            if self.fail_gpfifo {
                return Err(());
            }
            self.gpfifo_writes.push((gp_off, *gp_bytes));
            Ok(())
        }

        fn write_gp_put_and_ring(
            &mut self,
            next_put: u32,
            doorbell_bar0: u32,
            token: u32,
        ) -> Result<(), ()> {
            if self.fail_ring
                || self
                    .fail_ring_after
                    .is_some_and(|n| self.doorbell_rings.len() >= n)
            {
                return Err(());
            }
            self.doorbell_rings.push((next_put, doorbell_bar0, token));
            if self.auto_advance_sem_on_ring {
                self.sem = Some(self.sem.unwrap_or(0).wrapping_add(1));
            }
            Ok(())
        }

        fn log_error(&mut self, tag: u32, seq: u32) {
            self.errors.push((tag, seq));
        }

        fn retire_client(
            &mut self,
            state: &mut GspBar1CeScrubState,
            ws: &mut GspCeScrubWorkspace,
        ) -> bool {
            self.retire_calls += 1;
            let st = self.retire_status;
            stop_and_retire_scrub_ce_with(state, &mut ws.async_scrubs, |_| st, |_| {})
        }
    }

    fn new_ws() -> std::boxed::Box<GspCeScrubWorkspace> {
        std::boxed::Box::new(GspCeScrubWorkspace {
            scrub_pb: [0; MAX_PUSH_DWORDS],
            async_scrubs: AsyncScrubTracker::new(),
            page_tmp: [0; 0x1000],
        })
    }

    #[test]
    fn bar1_table_page_failure_frees_only_before_pde_write_or_after_rollback_and_flush() {
        // 1. Zeroing fails before PDE write begins -> freed immediately.
        let mut s = GspBar1CeScrubState::empty();
        s.vram_floor = 0x10_1000;
        s.vram_cursor = 0x10_2000;
        let mut pending = None;
        let mut dummy_ctx = ();
        let res = bar1_read_or_alloc_with(
            &mut s,
            &mut dummy_ctx,
            0x20_0000,
            0x1000,
            &mut pending,
            |_, _| Ok(0),
            |_, _, _| Err(NvStatus(0x65)),
            |_, _, _| panic!("write64 must not run when zero fails"),
        );
        assert_eq!(res, None);
        assert!(pending.is_none());
        assert_eq!(s.alloc_vram(0x1000, 0x1000), Some(0x10_1000));

        // 2. PDE write fails, rollback succeeds, bus+TLB flush fail -> deferred in pending_table_frees
        //    (retained even though bar1_identity_base is not published) until a valid flush drains it.
        let mut s2 = GspBar1CeScrubState::empty();
        s2.vram_floor = 0x10_1000;
        s2.vram_cursor = 0x10_2000;
        let mut pending2 = None;
        let mut write_calls = 0usize;
        let res2 = bar1_read_or_alloc_with(
            &mut s2,
            &mut write_calls,
            0x20_0000,
            0x1000,
            &mut pending2,
            |_, _| Ok(0),
            |_, _, _| Ok(()),
            |calls, _, _| {
                *calls += 1;
                if *calls == 1 {
                    Err(NvStatus(0x65))
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(res2, None);
        assert_eq!(pending2, Some((0x10_1000, 0x1000)));
        finish_bar1_identity_setup(
            &mut s2,
            0x30_0000,
            0x4000_0000,
            0x5000_0000,
            0,
            0,
            0,
            false,
            false,
            false,
            pending2,
        );
        assert_eq!(s2.bar1_identity_base, 0);
        assert_eq!(s2.alloc_vram(0x1000, 0x1000), None);
        s2.drain_pending_table_frees(0x30_0000);
        assert_eq!(s2.alloc_vram(0x1000, 0x1000), Some(0x10_1000));

        // 3. PDE write fails and rollback fails -> retained permanently (never freed or deferred).
        let mut s3 = GspBar1CeScrubState::empty();
        s3.vram_floor = 0x10_1000;
        s3.vram_cursor = 0x10_2000;
        let mut pending3 = None;
        let res3 = bar1_read_or_alloc_with(
            &mut s3,
            &mut dummy_ctx,
            0x20_0000,
            0x1000,
            &mut pending3,
            |_, _| Ok(0),
            |_, _, _| Ok(()),
            |_, _, _| Err(NvStatus(0x65)),
        );
        assert_eq!(res3, None);
        assert!(pending3.is_none());
        finish_bar1_identity_setup(
            &mut s3,
            0x30_0000,
            0x4000_0000,
            0x5000_0000,
            0,
            0,
            0,
            false,
            true,
            true,
            pending3,
        );
        assert_eq!(s3.bar1_identity_base, 0);
        assert_eq!(s3.alloc_vram(0x1000, 0x1000), None);
    }

    #[test]
    fn free_vram_coalesces_adjacent_blocks_bridging_two_free_slots() {
        let mut state = GspBar1CeScrubState::empty();
        state.vram_floor = 0x10_0000;
        state.vram_cursor = 0x11_0000;

        let p1 = state.alloc_vram(0x1000, 0x1000).unwrap();
        let p2 = state.alloc_vram(0x1000, 0x1000).unwrap();
        let p3 = state.alloc_vram(0x1000, 0x1000).unwrap();
        let p4 = state.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!((p1, p2, p3, p4), (0x10_f000, 0x10_e000, 0x10_d000, 0x10_c000));

        // Free T-3p (p3) and T-p (p1), then bridge them by freeing T-2p (p2)
        // while p4 holds vram_cursor below them.
        state.free_vram(p3, 0x1000);
        state.free_vram(p1, 0x1000);
        state.free_vram(p2, 0x1000);

        // Exhaust cursor so only the coalesced 3-page free block can satisfy a 3-page alloc.
        state.vram_floor = state.vram_cursor;
        let combined = state.alloc_vram(0x3000, 0x1000);
        assert_eq!(combined, Some(p3));
    }

    #[test]
    fn bar1_identity_window_locked_requires_exact_gpu_id_and_returns_base_and_len() {
        let _lock = super::super::test_quarantine_lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let prev_active = pool.sessions[0].active.load(Ordering::Acquire);
        let prev_gpu = pool.sessions[0].gpu_id;
        let prev_base = pool.sessions[0].ce_scrub.bar1_identity_base;
        let prev_end = pool.sessions[0].ce_scrub.bar1_identity_end;

        pool.sessions[0].gpu_id = 0x0042_0000;
        pool.sessions[0].ce_scrub.bar1_identity_base = 0x4000_0000;
        pool.sessions[0].ce_scrub.bar1_identity_end = 0x6000_0000;
        pool.sessions[0].active.store(1, Ordering::Release);

        assert_eq!(
            bar1_identity_window_locked(0x0042_0000),
            (0x4000_0000, 0x2000_0000)
        );
        // GPU ID 0 is a valid GPU ID, NOT a wildcard.
        assert_eq!(bar1_identity_window_locked(0), (0, 0));
        assert_eq!(bar1_identity_window_locked(0x0099_0000), (0, 0));

        // Exact match on GPU ID 0 works when a session actually owns GPU ID 0.
        pool.sessions[0].gpu_id = 0;
        assert_eq!(bar1_identity_window_locked(0), (0x4000_0000, 0x2000_0000));

        pool.sessions[0].active.store(prev_active, Ordering::Release);
        pool.sessions[0].gpu_id = prev_gpu;
        pool.sessions[0].ce_scrub.bar1_identity_base = prev_base;
        pool.sessions[0].ce_scrub.bar1_identity_end = prev_end;
    }

    #[test]
    fn has_scrub_provider_and_async_ready_gate_uninitialized_sessions() {
        let _lock = super::super::test_quarantine_lock();
        let pool = unsafe { &mut *ptr::addr_of_mut!(GSP_SESSIONS) };
        let prev_active = pool.sessions[0].active.load(Ordering::Acquire);
        let prev_gpu = pool.sessions[0].gpu_id;
        let prev_pci = pool.sessions[0].pci;
        let prev_ws = pool.sessions[0].workspace;
        let prev_family = pool.sessions[0].family;
        let prev_base = pool.sessions[0].ce_scrub.bar1_identity_base;
        let prev_end = pool.sessions[0].ce_scrub.bar1_identity_end;
        let prev_scratch_va = pool.sessions[0].ce_scrub.bar1_scratch_va;
        let prev_scratch_pde0 = pool.sessions[0].ce_scrub.bar1_scratch_pde0_entry;
        let prev_pde3 = pool.sessions[0].ce_scrub.bar1_pde3;
        let prev_ce_active = pool.sessions[0].ce_scrub.scrub_ce.active;
        let prev_retire = pool.sessions[0].ce_scrub.scrub_ce.retire_pending;

        let mut dummy_pci = 0u8;
        let mut dummy_ws = 0u8;
        pool.sessions[0].gpu_id = 0x0055_0000;
        pool.sessions[0].pci = (&mut dummy_pci as *mut u8).cast();
        pool.sessions[0].workspace = (&mut dummy_ws as *mut u8).cast();
        pool.sessions[0].family = nv_rs_core::gpu::chip_arch::ArchFamily::Ampere;
        pool.sessions[0].ce_scrub.bar1_identity_base = 0;
        pool.sessions[0].ce_scrub.bar1_identity_end = 0;
        pool.sessions[0].ce_scrub.bar1_scratch_va = 0;
        pool.sessions[0].ce_scrub.bar1_scratch_pde0_entry = 0;
        pool.sessions[0].ce_scrub.bar1_pde3 = 0;
        pool.sessions[0].ce_scrub.scrub_ce.active = false;
        pool.sessions[0].ce_scrub.scrub_ce.retire_pending = false;
        pool.sessions[0].active.store(1, Ordering::Release);

        // Freshly installed session with no BAR1/CE setup must not claim scrub readiness.
        assert!(!has_scrub_provider_locked(0x0055_0000, false));
        assert!(!has_scrub_provider_locked(0x0055_0000, true));
        assert!(!has_async_scrub_ready_locked(0x0055_0000));

        // BAR1 identity window alone covers uncompressed scrubs, not CBC-clearing scrubs.
        pool.sessions[0].ce_scrub.bar1_identity_base = 0x4000_0000;
        pool.sessions[0].ce_scrub.bar1_identity_end = 0x6000_0000;
        assert!(has_scrub_provider_locked(0x0055_0000, false));
        assert!(!has_scrub_provider_locked(0x0055_0000, true));
        assert!(!has_async_scrub_ready_locked(0x0055_0000));

        // Turing+ BAR1 scratch window covers both uncompressed and CBC-clearing scrubs.
        pool.sessions[0].ce_scrub.bar1_scratch_va = 0x6000_0000;
        pool.sessions[0].ce_scrub.bar1_scratch_pde0_entry = 0x10_0000;
        pool.sessions[0].ce_scrub.bar1_pde3 = 0x20_0000;
        assert!(has_scrub_provider_locked(0x0055_0000, true));

        // Active CE channel enables async scrub readiness as well.
        pool.sessions[0].ce_scrub.scrub_ce.active = true;
        assert!(has_async_scrub_ready_locked(0x0055_0000));

        // Pending retirement blocks async enqueue while keeping sync fail-closed routing active.
        pool.sessions[0].ce_scrub.scrub_ce.active = false;
        pool.sessions[0].ce_scrub.scrub_ce.retire_pending = true;
        pool.sessions[0].ce_scrub.bar1_identity_base = 0;
        pool.sessions[0].ce_scrub.bar1_identity_end = 0;
        pool.sessions[0].ce_scrub.bar1_scratch_va = 0;
        assert!(has_scrub_provider_locked(0x0055_0000, false));
        assert!(has_scrub_provider_locked(0x0055_0000, true));
        assert!(!has_async_scrub_ready_locked(0x0055_0000));

        pool.sessions[0].active.store(prev_active, Ordering::Release);
        pool.sessions[0].gpu_id = prev_gpu;
        pool.sessions[0].pci = prev_pci;
        pool.sessions[0].workspace = prev_ws;
        pool.sessions[0].family = prev_family;
        pool.sessions[0].ce_scrub.bar1_identity_base = prev_base;
        pool.sessions[0].ce_scrub.bar1_identity_end = prev_end;
        pool.sessions[0].ce_scrub.bar1_scratch_va = prev_scratch_va;
        pool.sessions[0].ce_scrub.bar1_scratch_pde0_entry = prev_scratch_pde0;
        pool.sessions[0].ce_scrub.bar1_pde3 = prev_pde3;
        pool.sessions[0].ce_scrub.scrub_ce.active = prev_ce_active;
        pool.sessions[0].ce_scrub.scrub_ce.retire_pending = prev_retire;
    }

    #[test]
    fn bar1_read_or_alloc_refuses_unsupported_pde_and_reserves_rollback_capacity() {
        let mut s = GspBar1CeScrubState::empty();
        s.vram_floor = 0x10_0000;
        s.vram_cursor = 0x11_0000;
        let mut pending = None;
        let mut dummy = ();

        // Existing valid VRAM PDE (low 3 bits == 0x2) is reused without allocating or writing.
        let vram_pde = (0x0001_2345u64 << 8) | 0x2;
        assert_eq!(
            bar1_read_or_alloc_with(
                &mut s,
                &mut dummy,
                0x20_0000,
                0x1000,
                &mut pending,
                |_, _| Ok(vram_pde),
                |_, _, _| panic!("must not zero when reusing VRAM PDE"),
                |_, _, _| panic!("must not write when reusing VRAM PDE"),
            ),
            Some(0x0001_2345u64 << 12)
        );

        // System-memory PDEs (bits 2:1 = 2 or 3 -> low 3 bits 0x4 / 0x6), large-page PTEs
        // (bit 0 = 1 -> 0x1 / 0x3 / 0x5 / 0x7), non-zero invalid entries, and all-ones reads
        // must all be rejected without modifying the parent entry.
        for bad_entry in [
            (0x0001_2345u64 << 8) | 0x4,
            (0x0001_2345u64 << 8) | 0x6,
            (0x0001_2345u64 << 8) | 0x1,
            (0x0001_2345u64 << 8) | 0x3,
            0x100u64,
            0x0000_0000_ffff_ffffu64,
            0xffff_ffff_0000_0000u64,
        ] {
            let res = bar1_read_or_alloc_with(
                &mut s,
                &mut dummy,
                0x20_0000,
                0x1000,
                &mut pending,
                |_, _| Ok(bad_entry),
                |_, _, _| panic!("must not zero for unsupported PDE {bad_entry:#x}"),
                |_, _, _| panic!("must not overwrite unsupported PDE {bad_entry:#x}"),
            );
            assert_eq!(res, None, "expected rejection for entry {bad_entry:#x}");
            assert!(pending.is_none());
        }

        // Empty entry (0) reserves rollback-journal capacity before mutating the parent PDE.
        assert_eq!(s.pending_table_frees.len(), 0);
        assert_eq!(s.pending_table_frees.cap(), 0);
        let page = bar1_read_or_alloc_with(
            &mut s,
            &mut dummy,
            0x20_0000,
            0x1000,
            &mut pending,
            |_, _| Ok(0),
            |_, _, _| Ok(()),
            |_, _, _| Ok(()),
        );
        assert_eq!(page, Some(0x10_f000));
        // Inspect capacity directly without growing it: `bar1_read_or_alloc_with` must have
        // already reserved at least one slot before writing the parent PDE.
        assert!(s.pending_table_frees.cap() >= s.pending_table_frees.len() + 1);
    }

    #[test]
    fn gsp_ce_scrub_enqueue_and_submit_advance_ring_and_wait_on_slot_reuse() {
        let mut state = GspBar1CeScrubState::empty();
        state.scrub_ce.active = true;
        state.scrub_ce.client = SCRUB_CE_CLIENT;
        state.scrub_ce.vram_limit = 0x1000_0000;
        state.scrub_ce.doorbell_bar0 = 0xbb_0090;
        state.scrub_ce.work_submit_token = 0x0002_0005;

        let mut ws = new_ws();
        let mut io = MockScrubIo::new();
        io.auto_advance_sem_on_ring = true;

        // Fill all 16 PB slots, then wrap around to slot 0 so `prev_slot_seq` triggers a wait.
        for i in 1..=17u32 {
            ws.scrub_pb[0] = 0x2001_0000 | i;
            ws.scrub_pb[1] = i;
            let out = gsp_ce_scrub_enqueue_with(&mut state, &mut ws, &mut io, 2, i, 1_000);
            assert_eq!(out, GspCeScrubOutcome::Done);
        }
        assert_eq!(state.scrub_ce.gp_put, 17);
        assert_eq!(state.scrub_ce.seq, 17);
        assert_eq!(state.scrub_ce.pb_slot_seq[0], 17);
        assert_eq!(io.doorbell_rings.len(), 17);
        assert_eq!(io.doorbell_rings[0], (1, 0xbb_0090, 0x0002_0005));

        // Submit waits for semaphore completion (`seq = 18`).
        ws.scrub_pb[0] = 0x2001_0012;
        assert_eq!(
            gsp_ce_scrub_submit_with(&mut state, &mut ws, &mut io, 1, 18, 1_000),
            GspCeScrubOutcome::Done
        );
        assert_eq!(state.scrub_ce.seq, 18);
    }

    #[test]
    fn gsp_ce_scrub_timeout_retires_fail_closed_and_tracks_retire_pending() {
        let mut state = GspBar1CeScrubState::empty();
        state.scrub_ce.active = true;
        state.scrub_ce.client = SCRUB_CE_CLIENT;
        state.scrub_ce.vram_limit = 0x1000_0000;

        let mut ws = new_ws();
        ws.async_scrubs.insert(0x20_0000, 0x10_0000, 1, 0);
        let mut io = MockScrubIo::new();
        io.sem = Some(0); // Never reaches seq 1 -> timeout
        io.retire_status = NvStatus(0x65); // GSP free times out -> RetirePending

        let out = gsp_ce_scrub_submit_with(&mut state, &mut ws, &mut io, 2, 1, 100);
        assert_eq!(out, GspCeScrubOutcome::RetirePending);
        assert!(!state.scrub_ce.active);
        assert!(state.scrub_ce.retire_pending);
        assert_eq!(state.scrub_ce.client, SCRUB_CE_CLIENT);
        assert!(ws.async_scrubs.is_empty());
        assert_eq!(io.errors, std::vec![(0xdead_0001, 1)]);

        // Subsequent scrub retries retirement; once GSP-RM returns OBJECT_NOT_FOUND (0x57),
        // `retire_pending` clears and caller may safely fall back to CPU/BAR1 zeroing.
        io.retire_status = NvStatus(0x57);
        let out2 = scrub_ce_memset_zero_with(&mut state, &mut ws, &mut io, 0x20_0000, 0x1000);
        assert_eq!(out2, GspCeScrubOutcome::Fallback);
        assert!(!state.scrub_ce.retire_pending);
        assert_eq!(state.scrub_ce.client, 0);
    }

    #[test]
    fn abort_scrub_ce_setup_frees_only_when_gsp_free_confirms_retirement() {
        let mut state = GspBar1CeScrubState::empty();
        state.vram_floor = 0x10_0000;
        state.vram_cursor = 0x10_2000;
        let inst = state.alloc_vram(0x1000, 0x1000).unwrap();
        assert_eq!(inst, 0x10_1000);

        // If GSP-RM free fails, `retire_pending` stays set and `inst` is NOT freed.
        let retired = abort_scrub_ce_setup_with(
            &mut state,
            true,
            None,
            inst,
            |c| {
                assert_eq!(c, SCRUB_CE_CLIENT);
                NvStatus(0x65)
            },
            |_| {},
        );
        assert!(!retired);
        assert!(state.scrub_ce.retire_pending);
        assert_eq!(state.scrub_ce.client, SCRUB_CE_CLIENT);
        assert_eq!(state.scrub_ce.pending_free_inst, inst);
        assert_eq!(state.vram_cursor, 0x10_1000);

        // Normal retirement retry (without passing `inst` a second time) reclaims the stored
        // instance page once GSP-RM confirms `FREE`.
        let mut async_scrubs = AsyncScrubTracker::new();
        let retired2 =
            stop_and_retire_scrub_ce_with(&mut state, &mut async_scrubs, |_| NvStatus::OK, |_| {});
        assert!(retired2);
        assert!(!state.scrub_ce.retire_pending);
        assert_eq!(state.scrub_ce.client, 0);
        assert_eq!(state.scrub_ce.pending_free_inst, 0);
        assert_eq!(state.vram_cursor, 0x10_2000);
    }

    #[test]
    fn async_scrub_enqueue_and_fast_path_take_covering_avoid_resubmit() {
        let mut state = GspBar1CeScrubState::empty();
        state.scrub_ce.active = true;
        state.scrub_ce.client = SCRUB_CE_CLIENT;
        state.scrub_ce.vram_limit = 0x1000_0000;

        let mut ws = new_ws();
        let mut io = MockScrubIo::new();
        io.sem = Some(0);

        // Misaligned or sub-page requests are ignored.
        async_scrub_enqueue_with(&mut state, &mut ws, &mut io, 0x1000, 0x800);
        async_scrub_enqueue_with(&mut state, &mut ws, &mut io, 0x1002, 0x1000);
        assert!(io.doorbell_rings.is_empty());

        // Enqueue a valid 64 KiB async scrub (does not stall; records pending seq 1).
        async_scrub_enqueue_with(&mut state, &mut ws, &mut io, 0x20_0000, 0x1_0000);
        assert_eq!(io.doorbell_rings.len(), 1);
        assert_eq!(state.scrub_ce.seq, 1);

        // Hardware completes seq 1 before reallocation -> `scrub_ce_memset_zero_with` returns
        // Done immediately via `ScrubCoverage::Completed` without ringing the doorbell again.
        io.sem = Some(1);
        let out = scrub_ce_memset_zero_with(&mut state, &mut ws, &mut io, 0x20_0000, 0x1_0000);
        assert_eq!(out, GspCeScrubOutcome::Done);
        assert_eq!(io.doorbell_rings.len(), 1);
    }

    #[test]
    fn sem_read_failure_near_wrap_retires_fail_closed_and_never_reports_completion() {
        // 1. Wait near u32 sequence wrap (0xffff_fffe) with `read_sem() == None` must NOT treat
        //    the failure as `0` (which would satisfy `scrub_seq_reached(0, 0xffff_fffe)`) and
        //    must retire the client before permitting fallback.
        let mut state = GspBar1CeScrubState::empty();
        state.scrub_ce.active = true;
        state.scrub_ce.client = SCRUB_CE_CLIENT;
        state.scrub_ce.vram_limit = 0x1000_0000;
        let mut ws = new_ws();
        let mut io = MockScrubIo::new();
        io.sem = None;
        io.retire_status = NvStatus(0x65);

        let out = gsp_ce_scrub_wait_with(&mut state, &mut ws, &mut io, 0xffff_fffe, 100);
        assert_eq!(out, GspCeScrubOutcome::RetirePending);
        assert_eq!(io.retire_calls, 1);
        assert!(state.scrub_ce.retire_pending);
        assert!(!state.scrub_ce.active);
        assert_eq!(io.errors, std::vec![(0xdead_0003, 0xffff_fffe)]);

        // 2. Async enqueue whose post-ring `read_sem()` fails must NOT insert coverage with a
        //    fabricated `0` done_seq, must NOT stall the free path on a synchronous GSP FREE RPC,
        //    and must require confirmed retirement before any synchronous fallback or reuse.
        let mut state2 = GspBar1CeScrubState::empty();
        state2.scrub_ce.active = true;
        state2.scrub_ce.client = SCRUB_CE_CLIENT;
        state2.scrub_ce.vram_limit = 0x1000_0000;
        state2.scrub_ce.seq = 0xffff_fffd;
        let mut ws2 = new_ws();
        let mut io2 = MockScrubIo::new();
        io2.sem = None;
        io2.retire_status = NvStatus(0x65);

        async_scrub_enqueue_with(&mut state2, &mut ws2, &mut io2, 0x20_0000, 0x1_0000);
        assert_eq!(io2.doorbell_rings.len(), 1);
        assert!(ws2.async_scrubs.is_empty());
        assert_eq!(io2.retire_calls, 0);
        assert!(state2.scrub_ce.retire_pending);
        assert!(!state2.scrub_ce.active);

        // Next synchronous scrub attempts retirement; failed FREE blocks CPU fallback.
        let sync_blocked =
            scrub_ce_memset_zero_with(&mut state2, &mut ws2, &mut io2, 0x20_0000, 0x1_0000);
        assert_eq!(sync_blocked, GspCeScrubOutcome::RetirePending);
        assert_eq!(io2.retire_calls, 1);
        assert!(state2.scrub_ce.retire_pending);

        // Once GSP-RM confirms FREE, fallback is permitted and `retire_pending` clears.
        io2.retire_status = NvStatus::OK;
        let sync_ok =
            scrub_ce_memset_zero_with(&mut state2, &mut ws2, &mut io2, 0x20_0000, 0x1_0000);
        assert_eq!(sync_ok, GspCeScrubOutcome::Fallback);
        assert_eq!(io2.retire_calls, 2);
        assert!(!state2.scrub_ce.retire_pending);
        assert_eq!(state2.scrub_ce.client, 0);
    }

    #[test]
    fn async_scrub_enqueue_is_nonblocking_when_pb_slot_is_busy() {
        let mut state = GspBar1CeScrubState::empty();
        state.scrub_ce.active = true;
        state.scrub_ce.client = SCRUB_CE_CLIENT;
        state.scrub_ce.vram_limit = 0x1000_0000;
        let mut ws = new_ws();
        let mut io = MockScrubIo::new();
        io.sem = Some(0); // Nothing completed yet.

        // Fill all 16 PB slots with non-blocking async enqueues.
        for i in 0..16u64 {
            async_scrub_enqueue_with(&mut state, &mut ws, &mut io, (i + 1) * 0x20_0000, 0x1_0000);
        }
        assert_eq!(io.doorbell_rings.len(), 16);
        assert_eq!(io.busy_us_calls, 0);
        assert_eq!(io.schedule_tick_calls, 0);

        // Next enqueue wraps to slot 0 (`prev_slot_seq == 1`), which is still busy:
        // must return immediately without waiting, without retiring, and without crediting
        // the unsubmitted extent in `async_scrubs`.
        async_scrub_enqueue_with(&mut state, &mut ws, &mut io, 0x220_0000, 0x1_0000);
        assert_eq!(io.doorbell_rings.len(), 16);
        assert_eq!(io.busy_us_calls, 0);
        assert_eq!(io.schedule_tick_calls, 0);
        assert_eq!(io.retire_calls, 0);
        assert!(state.scrub_ce.active);
        assert_eq!(ws.async_scrubs.take_covering(0x220_0000, 0x1_0000, 16), None);
    }

    #[test]
    fn finish_bar1_identity_setup_clears_old_window_on_partial_rebuild() {
        let mut s = GspBar1CeScrubState::empty();
        finish_bar1_identity_setup(
            &mut s,
            0x30_0000,
            0x4000_0000,
            0x5000_0000,
            0x5000_0000,
            0x31_0000,
            4,
            true,
            true,
            true,
            None,
        );
        assert_eq!(s.bar1_scratch_va, 0x5000_0000);
        assert_eq!(s.bar1_scratch_pde0_entry, 0x31_0000);
        assert_eq!(s.bar1_scratch_slots, 4);

        // Partial second rebuild with a larger slot count must not retain the old addresses or
        // pair them with the new slot count.
        finish_bar1_identity_setup(
            &mut s,
            0x30_0000,
            0x4000_0000,
            0x5800_0000,
            0x5800_0000,
            0x32_0000,
            16,
            false,
            true,
            true,
            None,
        );
        assert_eq!(s.bar1_identity_base, 0);
        assert_eq!(s.bar1_identity_end, 0);
        assert_eq!(s.bar1_pde3, 0);
        assert_eq!(s.bar1_scratch_va, 0);
        assert_eq!(s.bar1_scratch_pde0_entry, 0);
        assert_eq!(s.bar1_scratch_slots, 0);
    }

    #[test]
    fn gsp_ce_scrub_wait_honors_host_monotonic_deadline_when_ptimer_stalls() {
        let mut state = GspBar1CeScrubState::empty();
        state.scrub_ce.active = true;
        state.scrub_ce.client = SCRUB_CE_CLIENT;
        state.scrub_ce.vram_limit = 0x1000_0000;

        let mut ws = new_ws();
        let mut io = MockScrubIo::new();
        io.sem = Some(0);
        io.ptimer_step_ns = 0; // PTIMER frozen
        io.host_schedule_tick_ns = 4_000_000; // 4 ms jiffy per schedule_tick
        io.retire_status = NvStatus(0x65);

        let out = gsp_ce_scrub_wait_with(&mut state, &mut ws, &mut io, 1, 2_000_000);
        assert_eq!(out, GspCeScrubOutcome::RetirePending);
        // 4 ms fast poll + ~499 x 4 ms schedule ticks = ~500 ticks, nowhere near 40,000.
        assert!(io.schedule_tick_calls <= 505, "ticks={}", io.schedule_tick_calls);
        assert_eq!(io.retire_calls, 1);
        assert_eq!(io.errors, std::vec![(0xdead_0001, 1)]);
        assert!(state.scrub_ce.retire_pending);
    }

    #[test]
    fn sync_scrub_drains_overlapping_async_work_before_cpu_fallback() {
        // 1. Overlapping async clear pending + replacement PB write fails pre-publication +
        //    semaphore never advances + FREE fails -> must return RetirePending (no CPU fallback).
        let mut state = GspBar1CeScrubState::empty();
        state.scrub_ce.active = true;
        state.scrub_ce.client = SCRUB_CE_CLIENT;
        state.scrub_ce.vram_limit = 0x1000_0000;
        let mut ws = new_ws();
        let mut io = MockScrubIo::new();
        io.sem = Some(0);
        async_scrub_enqueue_with(&mut state, &mut ws, &mut io, 0x20_0000, 0x2000);
        assert_eq!(state.scrub_ce.seq, 1);

        io.fail_pb = true;
        io.host_schedule_tick_ns = 500_000_000;
        io.retire_status = NvStatus(0x65);
        let out = scrub_ce_memset_zero_with(&mut state, &mut ws, &mut io, 0x20_0000, 0x3000);
        assert_eq!(out, GspCeScrubOutcome::RetirePending);
        assert_eq!(io.retire_calls, 1);
        assert!(state.scrub_ce.retire_pending);

        // 2. Overlapping async clear completes during wait -> safe to return Fallback while
        //    keeping the channel active.
        let mut state2 = GspBar1CeScrubState::empty();
        state2.scrub_ce.active = true;
        state2.scrub_ce.client = SCRUB_CE_CLIENT;
        state2.scrub_ce.vram_limit = 0x1000_0000;
        let mut ws2 = new_ws();
        let mut io2 = MockScrubIo::new();
        io2.sem = Some(0);
        async_scrub_enqueue_with(&mut state2, &mut ws2, &mut io2, 0x20_0000, 0x2000);

        io2.fail_pb = true;
        io2.sem_after_schedule_ticks = Some((1, 1));
        let out2 = scrub_ce_memset_zero_with(&mut state2, &mut ws2, &mut io2, 0x20_0000, 0x3000);
        assert_eq!(out2, GspCeScrubOutcome::Fallback);
        assert_eq!(io2.retire_calls, 0);
        assert!(state2.scrub_ce.active);
        assert_eq!(io2.schedule_tick_calls, 1);
    }

    #[test]
    fn async_scrub_preserves_queued_prefix_on_pre_publish_failure_but_not_after_retire() {
        let one_gib = nv_rs_core::gpu::gv100_ce_scrub::MAX_PUSH_BYTES;

        // 1. Pre-publication PB write failure on the 2nd push preserves coverage of the 1st push.
        let mut state = GspBar1CeScrubState::empty();
        state.scrub_ce.active = true;
        state.scrub_ce.client = SCRUB_CE_CLIENT;
        state.scrub_ce.vram_limit = one_gib + 0x100_0000;
        let mut ws = new_ws();
        let mut io = MockScrubIo::new();
        io.sem = Some(0);
        io.fail_pb_after = Some(1);

        async_scrub_enqueue_with(&mut state, &mut ws, &mut io, 0x20_0000, one_gib + 0x1000);
        assert_eq!(io.doorbell_rings.len(), 1);
        assert!(state.scrub_ce.active);
        assert_eq!(io.retire_calls, 0);
        assert_eq!(
            ws.async_scrubs.take_covering(0x20_0000, one_gib + 0x1000, 1),
            None
        );
        assert_eq!(
            ws.async_scrubs.take_covering(0x20_0000, one_gib, 1),
            Some(ScrubCoverage::Completed)
        );

        // 2. Post-ring failure on the 2nd push defers retirement and must NOT restore coverage.
        let mut state2 = GspBar1CeScrubState::empty();
        state2.scrub_ce.active = true;
        state2.scrub_ce.client = SCRUB_CE_CLIENT;
        state2.scrub_ce.vram_limit = one_gib + 0x100_0000;
        let mut ws2 = new_ws();
        let mut io2 = MockScrubIo::new();
        io2.sem = Some(0);
        io2.fail_ring_after = Some(1);

        async_scrub_enqueue_with(&mut state2, &mut ws2, &mut io2, 0x20_0000, one_gib + 0x1000);
        assert!(!state2.scrub_ce.active);
        assert!(state2.scrub_ce.retire_pending);
        assert_eq!(io2.retire_calls, 0);
        assert!(ws2.async_scrubs.is_empty());
    }

    #[test]
    fn async_scrub_enqueue_waits_for_fence_when_tracker_is_full() {
        let cap = nv_rs_core::gpu::gv100_ce_scrub::ASYNC_SCRUB_CAPACITY;

        // 1. Tracker full of pending extents + fence completes during wait -> waits for
        //    `final_seq`, retires all completed fences, and never drops an untracked pending
        //    extent.
        let mut state = GspBar1CeScrubState::empty();
        state.scrub_ce.active = true;
        state.scrub_ce.client = SCRUB_CE_CLIENT;
        state.scrub_ce.vram_limit = 0x4000_0000;
        let mut ws = new_ws();
        for i in 0..cap {
            assert!(ws
                .async_scrubs
                .insert(((i as u64) + 1) * 0x20_0000, 0x1_0000, 1, 0));
        }
        assert_eq!(ws.async_scrubs.len(), cap);
        state.scrub_ce.seq = 1;

        let mut io = MockScrubIo::new();
        io.sem = Some(0);
        io.sem_after_schedule_ticks = Some((1, 2)); // seq 2 completes after 1 tick

        let extra_off = ((cap as u64) + 2) * 0x20_0000;
        async_scrub_enqueue_with(&mut state, &mut ws, &mut io, extra_off, 0x1_0000);
        assert_eq!(state.scrub_ce.seq, 2);
        assert_eq!(io.doorbell_rings.len(), 1);
        assert_eq!(io.schedule_tick_calls, 1);
        assert_eq!(io.retire_calls, 0);
        assert!(state.scrub_ce.active);
        assert_eq!(
            ws.async_scrubs.take_covering(extra_off, 0x1_0000, 2),
            Some(ScrubCoverage::Completed)
        );

        // 2. Tracker full of pending extents + fence times out and FREE fails -> retires /
        //    sets `retire_pending` instead of leaving an untracked pending extent behind.
        let mut state2 = GspBar1CeScrubState::empty();
        state2.scrub_ce.active = true;
        state2.scrub_ce.client = SCRUB_CE_CLIENT;
        state2.scrub_ce.vram_limit = 0x4000_0000;
        let mut ws2 = new_ws();
        for i in 0..cap {
            assert!(ws2
                .async_scrubs
                .insert(((i as u64) + 1) * 0x20_0000, 0x1_0000, 1, 0));
        }
        state2.scrub_ce.seq = 1;

        let mut io2 = MockScrubIo::new();
        io2.sem = Some(0);
        io2.host_schedule_tick_ns = 500_000_000;
        io2.retire_status = NvStatus(0x65);

        async_scrub_enqueue_with(&mut state2, &mut ws2, &mut io2, extra_off, 0x1_0000);
        assert!(!state2.scrub_ce.active);
        assert!(state2.scrub_ce.retire_pending);
        assert_eq!(io2.retire_calls, 1);
        assert_eq!(io2.errors, std::vec![(0xdead_0001, 2)]);
        assert!(ws2.async_scrubs.is_empty());
    }
}
