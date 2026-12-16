//! Kernel FFI for `/dev/nvidia-rs-uvm` (`kernel-open/nvidia/uvm_node.c`),
//! wrapping `nv_rs_core::uvm::va_space::KernelFile` and a 5-level GV100 sysmem
//! GPU page-table walker (`SysmemPageTree`).
use crate::kernel_vec::KernelVec;
use crate::rmapi_node;
#[cfg(not(nv_rs_edu_guest))]
use crate::rmapi_node::pci_dma_retained_on_exit as gpu_dma_retained;
use core::ffi::{c_char, c_void};
use core::{mem, ptr, slice};
use nv_rs_abi::NvStatus;
use nv_rs_core::rmapi::channel::PageDir;
use nv_rs_core::uvm::gpu_ops::Unavailable;
use nv_rs_core::uvm::ioctl::{self, MappingAttributes};
use nv_rs_core::uvm::pde0_split::{self, Pde0Entry, Split2m, Unmap4k, Write2m, Write4k};
use nv_rs_core::uvm::range_cursor::RangeCursor;
use nv_rs_core::uvm::replayable_faults::{CoalescedFault, FaultMapResult, FaultPageMapper};
use nv_rs_core::uvm::status;
use nv_rs_core::uvm::va_space::{
    Backend, ChannelInfo, ChannelResource, ChannelStop, Environment, ExternalHostMapFailure,
    GpuProperties, KernelFile, Protection, QuarantineOutcome, RmUserObject, TreeHold, UnmapOutcome,
    Vma, FILE_CHANNELS, FILE_RANGES,
};
use nv_rs_core::uvm::{mmu_v2, mmu_v3};

unsafe extern "C" {
    fn nv_rs_uvm_dev_get(gpu_id: u32) -> *mut c_void;
    fn nv_rs_uvm_dev_put(dev_ptr: *mut c_void);
    fn nv_rs_uvm_alloc_pt_page_for_dev(
        dev_ptr: *mut c_void,
        dma_out: *mut u64,
        cpu_out: *mut *mut c_void,
        coherent_out: *mut bool,
    ) -> i32;
    fn nv_rs_uvm_free_pt_page_for_dev(
        dev_ptr: *mut c_void,
        cpu_ptr: *mut c_void,
        dma_addr: u64,
        coherent: bool,
    );
    fn nv_rs_uvm_alloc_pt_page(phys_out: *mut u64, cpu_out: *mut *mut c_void) -> i32;
    fn nv_rs_uvm_free_pt_page(cpu_ptr: *mut c_void);
    fn nv_rs_uvm_cpu_to_dma(gpu_id: u32, cpu_ptr: *mut c_void) -> u64;
    fn nv_rs_uvm_fault_poll_start();
    fn nv_rs_uvm_schedule_deferred_drain();
    fn nv_rs_uvm_write64_for_dev(
        dev_ptr: *mut c_void,
        cpu_ptr: *mut c_void,
        dma_addr: u64,
        coherent: bool,
        offset: u32,
        val: u64,
    );
    fn nv_rs_uvm_write64_batch_for_dev(
        dev_ptr: *mut c_void,
        cpu_ptr: *mut c_void,
        dma_addr: u64,
        coherent: bool,
        first_offset: u32,
        vals: *const u64,
        count: u32,
    );
    fn nv_rs_uvm_zero64_batch_for_dev(
        dev_ptr: *mut c_void,
        cpu_ptr: *mut c_void,
        dma_addr: u64,
        coherent: bool,
        first_offset: u32,
        count: u32,
    );
    fn nv_rs_uvm_write32(cpu_ptr: *mut c_void, offset: u32, val: u32);
    fn nv_rs_uvm_insert_page(vma: *mut c_void, addr: u64, cpu_ptr: *mut c_void) -> i32;
    fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_uvm_kvfree(ptr: *mut c_void);
    fn nv_rs_uvm_cond_resched();
    fn nv_rs_rmapi_os_page_dma_batch(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        count: u64,
        dmas_out: *mut u64,
    ) -> u32;
    fn nv_rs_uvm_pt_location_vid() -> bool;
    fn nv_rs_uvm_eager_budget_bytes() -> u64;
    fn nv_rs_rmapi_os_page_dma_peek_batch(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        count: u64,
        dmas_out: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_node_trylock() -> i32;
    fn nv_rs_rmapi_node_unlock();
}

const MAX_RANGES: usize = FILE_RANGES;
const MAX_CHANNELS: usize = FILE_CHANNELS;
/// Stock `nvidia-uvm` (`uvm_mmap`) imposes no 256 MiB per-mapping cap (#1523).
/// Bound only by `ManagedRange::pages` (`u32`), `eager_pages_admit_now`, and OOM rollback.
const MAX_MANAGED_PAGES: u64 = u32::MAX as u64;
const PAGE_4K: u64 = mmu_v2::PAGE_4K;
const PAGE_64K: u64 = mmu_v2::PAGE_64K;
const PAGE_2M: u64 = mmu_v2::PAGE_2M;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HugeMapResult {
    Mapped,
    HasSubtable,
    NoMemory,
}

pub type UvmFile = KernelFile<MAX_RANGES, MAX_CHANNELS>;

static EMPTY: UvmFile = UvmFile::new();

const EINVAL: i32 = -22;
const ENOSYS: i32 = -38;
const EOPNOTSUPP: i32 = -95;

#[derive(Clone, Copy)]
struct PtPage {
    phys: u64,
    cpu: *mut c_void,
    /// For a directory (levels 0-3): the index in `pages` of the table under each of its
    /// [`SysmemPageTree::child_slots`] slots, 0 for none (index 0 is the root, never a child).
    /// Stock's `uvm_page_directory_t::entries[]` (580.178.04 uvm_mmu.h:166-169), allocated
    /// zeroed with the directory as `allocate_directory` does (uvm_mmu.c:513-535). Null for a
    /// page table (level 4): stock keeps no `entries[]` at the PTE depth either (:528-529).
    children: *mut u32,
    /// For PDE0 (`level == 3`): 512-bit bitmap (`[u64; 8]`) of slots whose split published a
    /// 4 KiB table while the second TLB invalidate did not complete. Null for other levels.
    pending_split: *mut u64,
    /// For PDE0 (level 3): optional array of `child_slots(3)` u32 indices for 64 KiB big-page
    /// tables (`pages`), lazily allocated on first 64 KiB mapping so pure 2M/4K/managed trees
    /// pay zero extra allocation and `find_big_child` is a single null check.
    big_children: *mut u32,
    level: u8,
    coherent: bool,
    /// Not 0: in the GPU's kernel-side video memory (`phys` is its FB address, `cpu` null), stock's default page-table
    /// location ([`mmu_v2::uvm_pt_in_vidmem`]), and the generation of the allocator it came from.
    vid_gen: u32,
}

impl PtPage {
    /// Whether this page table resides in GPU video memory (FB) rather than host system memory.
    /// Single source of truth used by both [`SysmemPageTree::pde`] and [`SysmemPageTree::pde_big`].
    #[inline]
    fn vid(&self) -> bool {
        self.vid_gen != 0
    }
}

/// Failure reason for a pre-unmap / pre-replace boundary split or small-table preparation step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SplitPrepErr {
    NoMemory,
    TlbTimeout,
}

/// True while an entry that holds the RM API node's lock runs ([`with_rmapi_lock`]: ioctl, fault service, file
/// release, the deferred drain, module cleanup), under `nv_rs_uvm_lock`. Only then is GA10x state read: a table comes
/// from or goes back to the kernel-side video memory, whose allocator that lock guards, and a write checks the
/// allocator's generation. `.mmap` and `vm_ops->close` hold only `nv_rs_uvm_lock` (mmap_lock -> uvm order): their new
/// tables are in system memory and they write video memory tables through the tree's [`VidArea::window`] alone. PCI
/// retirement holds only `nv_rs_uvm_lock` and leaves video memory tables.
static mut RMAPI_LOCK_HELD: bool = false;

/// `f` as an entry that holds the RM API node's lock ([`RMAPI_LOCK_HELD`]).
///
/// # Safety
/// The caller holds `nv_rs_rmapi_node_lock` and then `nv_rs_uvm_lock`.
unsafe fn with_rmapi_lock<T>(f: impl FnOnce() -> T) -> T {
    let held = unsafe { ptr::replace(ptr::addr_of_mut!(RMAPI_LOCK_HELD), true) };
    let result = f();
    unsafe { *ptr::addr_of_mut!(RMAPI_LOCK_HELD) = held };
    result
}

fn rmapi_lock_held() -> bool {
    unsafe { *ptr::addr_of!(RMAPI_LOCK_HELD) }
}

#[cfg(all(not(nv_rs_edu_guest), not(test)))]
use crate::gsp_route as vid_mem;
#[cfg(all(not(nv_rs_edu_guest), test))]
use tests::fake_vid_mem as vid_mem;

#[cfg(not(nv_rs_edu_guest))]
use vid_mem::PtWindow;
#[cfg(nv_rs_edu_guest)]
type PtWindow = ();

/// The kernel-side video memory a tree's tables are in: the generation of the allocator they came from and the BAR1
/// window the tree reads and writes them through. Dropped, under `nv_rs_uvm_lock`, before that allocator goes
/// ([`nv_rs_uvm_vid_area_lost`]).
#[derive(Clone, Copy)]
struct VidArea {
    generation: u32,
    window: PtWindow,
}

#[cfg(not(nv_rs_edu_guest))]
fn vid_pt_alloc(gpu_id: u32) -> Option<(u64, u32, PtWindow)> {
    if !rmapi_lock_held() {
        return None;
    }
    vid_mem::uvm_pt_alloc(gpu_id, unsafe { !nv_rs_uvm_pt_location_vid() })
}
#[cfg(nv_rs_edu_guest)]
fn vid_pt_alloc(_gpu_id: u32) -> Option<(u64, u32, PtWindow)> {
    None
}

/// The generation of `gpu_id`'s kernel-side video memory allocator now. The caller holds the RM API lock.
#[cfg(not(nv_rs_edu_guest))]
fn vid_generation(gpu_id: u32) -> Option<u32> {
    vid_mem::uvm_pt_generation(gpu_id)
}
#[cfg(nv_rs_edu_guest)]
fn vid_generation(_gpu_id: u32) -> Option<u32> {
    None
}

/// Set once a video memory table was left allocated ([`vid_pt_free`]).
#[cfg(not(nv_rs_edu_guest))]
static VID_PT_LEFT: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Returns a table of [`vid_pt_alloc`], but only under the RM API lock and only to the allocator it came from: after
/// the GPU's allocator was torn down and made again, the address belongs to the new one, so the table is left.
#[cfg(not(nv_rs_edu_guest))]
fn vid_pt_free(gpu_id: u32, pa: u64, generation: u32) {
    let locked = rmapi_lock_held();
    if locked && vid_generation(gpu_id) == Some(generation) {
        vid_mem::uvm_pt_free(gpu_id, pa);
    } else if !VID_PT_LEFT.swap(true, core::sync::atomic::Ordering::Relaxed) {
        crate::ga10x_gsp::error(
            ptr::null_mut(),
            b"UVM page table left in video memory (gpu, table, generation, RM API lock)\0",
            u64::from(gpu_id),
            pa,
            u64::from(generation),
            u64::from(locked),
        );
    }
}
#[cfg(nv_rs_edu_guest)]
fn vid_pt_free(_gpu_id: u32, _pa: u64, _generation: u32) {}

#[cfg(not(nv_rs_edu_guest))]
fn vid_pt_wr64(window: &PtWindow, pa: u64, v: u64) -> bool {
    vid_mem::uvm_pt_wr64(window, pa, v)
}
#[cfg(nv_rs_edu_guest)]
fn vid_pt_wr64(_window: &PtWindow, _pa: u64, _v: u64) -> bool {
    false
}

/// One entry of a video-memory table through the tree's BAR1 window ([`vid_pt_wr64`]). `None`: the window does not
/// reach `pa`, or the read failed. The `nv_rs_edu_guest` build has no window.
#[cfg(not(nv_rs_edu_guest))]
fn vid_pt_rd64(window: &PtWindow, pa: u64) -> Option<u64> {
    vid_mem::uvm_pt_rd64(window, pa)
}
#[cfg(nv_rs_edu_guest)]
fn vid_pt_rd64(_window: &PtWindow, _pa: u64) -> Option<u64> {
    None
}

/// Page-table writes that did not reach their table; logged rate-limited ([`mmu_v2::rate_limited_note`]).
static PT_WRITE_FAILURES: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);

fn pt_write_failed(gpu_id: u32, phys: u64, offset: u32) {
    let failures = PT_WRITE_FAILURES
        .fetch_add(1, core::sync::atomic::Ordering::Relaxed)
        .wrapping_add(1);
    #[cfg(not(nv_rs_edu_guest))]
    if mmu_v2::rate_limited_note(failures) {
        crate::ga10x_gsp::error(
            ptr::null_mut(),
            b"UVM page table write dropped (gpu, table, offset, failures)\0",
            u64::from(gpu_id),
            phys,
            u64::from(offset),
            u64::from(failures),
        );
    }
    #[cfg(nv_rs_edu_guest)]
    let _ = (gpu_id, phys, offset, failures);
}

/// Frees a directory's child array ([`PtPage::children`]); null is a no-op.
fn free_children(children: *mut u32) {
    if !children.is_null() {
        unsafe { nv_rs_uvm_kvfree(children.cast()) };
    }
}

/// The pages of the 2 MiB window of PDE0 entry `slot` of directory `p0` that [`pde0_split::unmap_4k`] recorded while
/// the entry held a valid 2 MiB PTE: bit `i % 64` of `pages[i / 64]` for page `i`. `p0 == u32::MAX` is a free record.
#[derive(Clone, Copy)]
struct UnmappedPages {
    p0: u32,
    slot: u16,
    pages: [u64; 8],
}

/// Sentinel `PtPage::level` tag inside `SysmemPageTree::reserved_pages` distinguishing an
/// unpublished 64 KiB big-page leaf reservation from a 4 KiB small-page leaf reservation (`4`) so
/// optional 64 KiB promotion cannot consume a fallback 4 KiB leaf reservation.
const RESERVED_BIG_LEAF_LEVEL: u8 = 5;

/// Dynamically scaled 5-level GV100 sysmem GPU page-table tree (PDE3 -> PDE2 -> PDE1 -> PDE0 -> 4K PTE). In MMU format
/// version 3 (`v3`) a PDE4 page is the root.
struct SysmemPageTree {
    active: bool,
    v3: bool,
    gsp_backed: bool,
    globals_mapped: bool,
    hold: TreeHold,
    token: u64,
    rm_space_id: u64,
    owner: usize,
    gpu_id: u32,
    /// The GPU is run by GSP-RM ([`crate::gsp_route::ga10x_gpu`] when the tree was made): its leaf PTEs take
    /// [`crate::gsp_route::ga10x_kind`].
    ga10x_leaf: bool,
    /// Where the tree's video memory tables are; `None`: it has none, or lost them.
    vid: Option<VidArea>,
    /// The GPU's kernel-side video memory went with tables of this tree in it ([`nv_rs_uvm_vid_area_lost`]): those
    /// tables are neither written nor freed again, and the tree maps nothing more.
    vid_lost: bool,
    dev: *mut c_void,
    root_phys: u64,
    /// Every table of the tree, the root first. A table stays until [`Self::destroy`], so a
    /// directory's child index ([`PtPage::children`]) never goes stale.
    pages: KernelVec<PtPage>,
    /// Unpublished page tables reserved during replacement preflight
    /// ([`Self::prepare_replace_small_tables`]), partitioned per level (`0..=3` directories, `4`
    /// small leaf, `RESERVED_BIG_LEAF_LEVEL` big leaf) for O(1) pop/miss in [`Self::alloc_page`]
    /// and [`Self::alloc_big_page`], and freed by [`Self::release_reserved_pages`] on abort or
    /// after installation completes.
    reserved_pages: [KernelVec<PtPage>; 6],
    /// External memory pins retained across a `PreUnmapFailed` VA-space teardown until
    /// [`Self::destroy`] confirms the tree is retired and invalidated.
    deferred_external_pins: KernelVec<u32>,
    semaphore_pools: KernelVec<Option<SemaphoreMapping>>,
    /// The windows held by a valid 2 MiB PTE that have unmapped pages ([`Pde0Entry::set_unmapped`]).
    unmapped: KernelVec<UnmappedPages>,
    /// A record could not be stored (no memory): no 2 MiB PTE of this tree is split until `destroy`.
    unmapped_lost: bool,
    /// True once at least one PDE0 slot has a pending split invalidation bit set.
    has_pending_splits: bool,
    /// An external-map rollback TLB invalidate failed: block further GPU use until an invalidate succeeds.
    tlb_rollback_pending: bool,
    /// Quarantine detached the RM/GSP-RM page directory (`UNSET` confirmed): require a confirmed
    /// `set_page_directory` rebind (or VA space replacement) even after TLB invalidation succeeds.
    pdb_detached: bool,
    /// Quarantine attempted `UNSET` after channel stop, but RM/GSP-RM has not yet confirmed it.
    quarantine_unset_pending: bool,
    /// Per-closed-file retirement identity assigned in `release_file` so deferred managed-backing
    /// frees remain scoped to the closed file's own trees rather than every `KEPT_OWNER` tree.
    closed_owner: u16,
    /// Scratch flag set during `drain_deferred_tlb_and_frees` when this tree's flush failed.
    drain_flush_failed: bool,
}

impl SysmemPageTree {
    #[cfg(test)]
    const fn new() -> Self {
        Self {
            active: false,
            v3: false,
            gsp_backed: false,
            globals_mapped: false,
            hold: TreeHold::Normal,
            token: 0,
            rm_space_id: 0,
            owner: 0,
            gpu_id: 0,
            ga10x_leaf: false,
            vid: None,
            vid_lost: false,
            dev: ptr::null_mut(),
            root_phys: 0,
            pages: KernelVec::new(),
            reserved_pages: [const { KernelVec::new() }; 6],
            deferred_external_pins: KernelVec::new(),
            semaphore_pools: KernelVec::new(),
            unmapped: KernelVec::new(),
            unmapped_lost: false,
            has_pending_splits: false,
            tlb_rollback_pending: false,
            pdb_detached: false,
            quarantine_unset_pending: false,
            closed_owner: 0,
            drain_flush_failed: false,
        }
    }

    /// Initializes an uninitialized `SysmemPageTree` slot in place without creating a stack
    /// temporary or lowering to `memset`.
    ///
    /// # Safety
    /// `dst` must be valid, properly aligned, and writable for `SysmemPageTree`.
    #[inline(never)]
    unsafe fn init_empty(dst: *mut Self) {
        let bytes = dst.cast::<u8>();
        for i in 0..mem::size_of::<Self>() {
            // SAFETY: byte-wise volatile zeroing clears scalar fields and padding without `memset`.
            unsafe { ptr::write_volatile(bytes.add(i), 0) };
        }
        // SAFETY: explicit writes initialize non-scalar fields regardless of representation.
        unsafe {
            ptr::write_volatile(ptr::addr_of_mut!((*dst).hold), TreeHold::Normal);
            ptr::write_volatile(ptr::addr_of_mut!((*dst).vid), None);
            ptr::write_volatile(ptr::addr_of_mut!((*dst).pages), KernelVec::new());
            let reserved_base =
                ptr::addr_of_mut!((*dst).reserved_pages).cast::<KernelVec<PtPage>>();
            for i in 0..6 {
                ptr::write_volatile(reserved_base.add(i), KernelVec::new());
            }
            ptr::write_volatile(
                ptr::addr_of_mut!((*dst).deferred_external_pins),
                KernelVec::new(),
            );
            ptr::write_volatile(ptr::addr_of_mut!((*dst).semaphore_pools), KernelVec::new());
            ptr::write_volatile(ptr::addr_of_mut!((*dst).unmapped), KernelVec::new());
        }
    }

    /// Allocates one fresh zeroed table at `level` (and for directories its zeroed child array
    /// and PDE0 pending-split bitmap) without inserting it into `pages`.
    fn alloc_pt_page(&mut self, level: u8) -> Option<PtPage> {
        #[cfg(test)]
        if tests::pt_alloc_oom() {
            return None;
        }
        let slots = self.child_slots(level);
        let children = if slots == 0 {
            ptr::null_mut()
        } else {
            let children =
                unsafe { nv_rs_uvm_kvzalloc(slots * mem::size_of::<u32>()) }.cast::<u32>();
            if children.is_null() {
                return None;
            }
            children
        };
        let pending_split = if level == 3 {
            let p = unsafe { nv_rs_uvm_kvzalloc(8 * mem::size_of::<u64>()) }.cast::<u64>();
            if p.is_null() {
                free_children(children);
                return None;
            }
            p
        } else {
            ptr::null_mut()
        };
        let mut page = PtPage {
            phys: 0,
            cpu: ptr::null_mut(),
            children,
            pending_split,
            big_children: ptr::null_mut(),
            level,
            coherent: false,
            vid_gen: 0,
        };
        let mut vid = None;
        if let Some((pa, generation, window)) = vid_pt_alloc(self.gpu_id) {
            page.phys = pa;
            page.vid_gen = generation;
            vid = Some(VidArea { generation, window });
        } else if unsafe {
            nv_rs_uvm_alloc_pt_page_for_dev(
                self.dev,
                &mut page.phys,
                &mut page.cpu,
                &mut page.coherent,
            )
        } != 0
        {
            free_children(pending_split.cast());
            free_children(children);
            return None;
        }
        if vid.is_some() {
            self.vid = vid;
        }
        Some(page)
    }

    fn reserved_page_count(&self) -> usize {
        let mut total = 0usize;
        for pool in self.reserved_pages.iter() {
            total = total.saturating_add(pool.len());
        }
        total
    }

    fn reserve_pages_capacity(&mut self, additional: usize) -> bool {
        #[cfg(test)]
        if tests::pages_vec_grow_oom()
            && self
                .pages
                .len()
                .checked_add(additional)
                .is_none_or(|req| req > self.pages.cap())
        {
            return false;
        }
        self.pages.reserve(additional)
    }

    fn take_reserved_page(&mut self, reserved_level: u8, actual_level: u8) -> Option<PtPage> {
        let mut page = self.reserved_pages[usize::from(reserved_level)].pop()?;
        page.level = actual_level;
        Some(page)
    }

    fn has_any_vid_page(&self) -> bool {
        self.pages.iter().any(PtPage::vid)
            || self
                .reserved_pages
                .iter()
                .any(|pool| pool.iter().any(PtPage::vid))
    }

    fn clear_vid_if_unused(&mut self) {
        if self.vid.is_some() && !self.has_any_vid_page() {
            self.vid = None;
        }
    }

    fn push_page(&mut self, page: PtPage) -> Option<usize> {
        let was_vid = page.vid();
        #[cfg(test)]
        if tests::pages_vec_grow_oom() && self.pages.len() >= self.pages.cap() {
            self.release_page(&page);
            if was_vid {
                self.clear_vid_if_unused();
            }
            return None;
        }
        let Some(idx) = self.pages.push(page) else {
            self.release_page(&page);
            if was_vid {
                self.clear_vid_if_unused();
            }
            return None;
        };
        Some(idx)
    }

    /// A zeroed table at `level` (consuming an unpublished reservation first when available), and
    /// for a directory its zeroed child array, allocated before the table enters `pages`; on any
    /// failure both go again.
    fn alloc_page(&mut self, level: u8) -> Option<usize> {
        // the index of every table fits its parent's u32 child slot
        if self.pages.len() >= u32::MAX as usize {
            return None;
        }
        if let Some(page) = self.take_reserved_page(level, level) {
            return self.push_page(page);
        }
        if level == 4
            && let Some(page) = self.take_reserved_page(RESERVED_BIG_LEAF_LEVEL, 4)
        {
            return self.push_page(page);
        }
        let page = self.alloc_pt_page(level)?;
        self.push_page(page)
    }

    /// Allocates a 64 KiB big-page leaf table (`level == 4`). Only a pure 64 KiB window with no
    /// existing small table (`allow_reserved_big`) may consume a dedicated
    /// `RESERVED_BIG_LEAF_LEVEL` reservation so optional 64 KiB promotion on a mixed window can
    /// neither steal a 4 KiB fallback reservation nor starve a later pure 64 KiB window.
    /// An optional fresh allocation also preserves `self.pages` vector capacity for every
    /// outstanding reserved page so it cannot consume the last slot reserved for a required table.
    fn alloc_big_page(&mut self, allow_reserved_big: bool) -> Option<usize> {
        if self.pages.len() >= u32::MAX as usize {
            return None;
        }
        if allow_reserved_big
            && let Some(page) = self.take_reserved_page(RESERVED_BIG_LEAF_LEVEL, 4)
        {
            return self.push_page(page);
        }
        let need_slots = self.reserved_page_count().checked_add(1)?;
        if self
            .pages
            .len()
            .checked_add(need_slots)
            .is_none_or(|total| total > u32::MAX as usize)
            || !self.reserve_pages_capacity(need_slots)
        {
            return None;
        }
        let page = self.alloc_pt_page(4)?;
        self.push_page(page)
    }

    fn truncate_reserved_pages(&mut self, keep_lens: &[usize; 6]) {
        let mut freed_vid = false;
        for (lvl, &keep_len) in keep_lens.iter().enumerate() {
            while self.reserved_pages[lvl].len() > keep_len {
                if let Some(page) = self.reserved_pages[lvl].pop() {
                    freed_vid |= page.vid();
                    self.release_page(&page);
                }
            }
        }
        if freed_vid {
            self.clear_vid_if_unused();
        }
    }

    fn release_reserved_pages(&mut self) {
        self.truncate_reserved_pages(&[0; 6]);
        for pool in self.reserved_pages.iter_mut() {
            pool.clear_and_free();
        }
    }

    fn reserve_pages_for_levels(&mut self, need: &[usize; 6]) -> bool {
        let mut prev_lens = [0usize; 6];
        let mut total_have = 0usize;
        let mut total_extra = 0usize;
        for lvl in 0..need.len() {
            let have = self.reserved_pages[lvl].len();
            prev_lens[lvl] = have;
            let Some(hsum) = total_have.checked_add(have) else {
                return false;
            };
            total_have = hsum;
            let extra = need[lvl].saturating_sub(have);
            let Some(esum) = total_extra.checked_add(extra) else {
                return false;
            };
            total_extra = esum;
        }
        let Some(total_reserved) = total_have.checked_add(total_extra) else {
            return false;
        };
        if self
            .pages
            .len()
            .checked_add(total_reserved)
            .is_none_or(|total| total > u32::MAX as usize)
        {
            return false;
        }
        if !self.reserve_pages_capacity(total_reserved) {
            return false;
        }
        if total_extra == 0 {
            return true;
        }
        for (lvl, &want) in need.iter().enumerate() {
            let extra = want.saturating_sub(prev_lens[lvl]);
            if extra == 0 {
                continue;
            }
            if !self.reserved_pages[lvl].reserve(extra) {
                self.truncate_reserved_pages(&prev_lens);
                return false;
            }
            let alloc_level = if lvl == usize::from(RESERVED_BIG_LEAF_LEVEL) {
                4
            } else {
                lvl as u8
            };
            for _ in 0..extra {
                let Some(mut page) = self.alloc_pt_page(alloc_level) else {
                    self.truncate_reserved_pages(&prev_lens);
                    return false;
                };
                page.level = lvl as u8;
                if self.reserved_pages[lvl].push(page).is_none() {
                    self.release_page(&page);
                    self.truncate_reserved_pages(&prev_lens);
                    self.clear_vid_if_unused();
                    return false;
                }
            }
        }
        true
    }

    /// The memory of one table (not its child array).
    fn free_table(&self, page: &PtPage) {
        if page.vid() {
            vid_pt_free(self.gpu_id, page.phys, page.vid_gen);
        } else if !page.cpu.is_null() {
            unsafe { nv_rs_uvm_free_pt_page_for_dev(self.dev, page.cpu, page.phys, page.coherent) };
        }
    }

    fn root_vid(&self) -> bool {
        self.pages.as_slice().first().is_some_and(PtPage::vid)
    }

    fn init(&mut self, token: u64, gpu_id: u32, rm_space_id: u64) -> bool {
        self.dev = unsafe { nv_rs_uvm_dev_get(gpu_id) };
        self.v3 = v3_tables(gpu_id);
        self.gpu_id = gpu_id;
        self.ga10x_leaf = ga10x_leaf(gpu_id);
        self.vid = None;
        self.vid_lost = false;
        if let Some(root) = self.alloc_page(0) {
            self.token = token;
            self.rm_space_id = rm_space_id;
            self.gsp_backed = crate::ga10x::is_ga10x(gpu_id);
            self.owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
            self.root_phys = self.pages.as_slice()[root].phys;
            self.active = true;
            true
        } else {
            if !self.dev.is_null() {
                unsafe { nv_rs_uvm_dev_put(self.dev) };
                self.dev = ptr::null_mut();
            }
            self.gpu_id = 0;
            false
        }
    }

    /// The PDE3 page for `va`: the root in version 2, and in version 3 the child of the PDE4 root that VA bit 56 picks.
    fn pde3(&self, va: u64) -> Option<usize> {
        if self.v3 {
            self.find_child(0, mmu_v3::va_indices_4k(va).0)
        } else {
            Some(0)
        }
    }

    /// [`Self::pde3`], made if it is not there yet.
    fn pde3_or_alloc(&mut self, va: u64) -> Option<usize> {
        if self.v3 {
            self.find_or_alloc_child(0, mmu_v3::va_indices_4k(va).0, 0)
        } else {
            Some(0)
        }
    }

    /// [`mmu_v2::dir_child_slots`], with the 512 entries a version 3 PDE3 has. The PDE4 root is made as level 0 too.
    fn child_slots(&self, level: u8) -> usize {
        if self.v3 && level == 0 {
            512
        } else {
            mmu_v2::dir_child_slots(level)
        }
    }

    /// `(pde3, pde2, pde1, pde0, pte4k)`: PDE3 has 4 entries in version 2 and 512 in version 3.
    fn indices(&self, va: u64) -> (u16, u16, u16, u16, u16) {
        let (_, i3, i2, i1, i0, ip) = mmu_v3::va_indices_4k(va);
        (if self.v3 { i3 } else { i3 & 3 }, i2, i1, i0, ip)
    }

    fn pde(&self, phys: u64, vid: bool) -> u64 {
        if self.v3 {
            mmu_v3::make_single_pde(Some((phys, vid)), false)
        } else {
            mmu_v2::make_single_pde(phys, vid)
        }
    }

    /// Frees one table's DMA/vidmem page and child, 64 KiB child and pending arrays.
    fn release_page(&self, page: &PtPage) {
        self.free_table(page);
        free_children(page.pending_split.cast());
        free_children(page.big_children);
        free_children(page.children);
    }

    /// Frees table `idx` when it is the last one [`Self::alloc_page`] added and nothing links it: a split whose first
    /// invalidate did not complete ([`pde0_split::write_4k`]). Any other table stays until [`Self::destroy`], so a
    /// directory's child index never goes stale.
    fn release_last_page(&mut self, idx: usize) {
        if idx.checked_add(1) != Some(self.pages.len()) {
            return;
        }
        if let Some(page) = self.pages.pop() {
            let was_vid = page.vid();
            self.release_page(&page);
            if was_vid {
                self.clear_vid_if_unused();
            }
        }
    }

    fn pde_big(&self, phys: u64, is_video: bool) -> u64 {
        if self.v3 {
            mmu_v3::make_dual_pde(Some((phys, is_video)), None, false)[0]
        } else {
            mmu_v2::make_dual_pde_big(phys, is_video)
        }
    }

    fn destroy(&mut self, pools: &mut SemaphorePoolTable) {
        self.release_reserved_pages();
        for &pin in self.deferred_external_pins.iter() {
            unsafe { rmapi_node::uvm_unpin_memory(pin) };
        }
        self.deferred_external_pins.clear_and_free();
        let dev = self.dev;
        #[cfg(not(nv_rs_edu_guest))]
        if self.active {
            let vid = self.pages.iter().filter(|page| page.vid()).count();
            crate::ga10x_gsp::note(
                ptr::null_mut(),
                b"UVM page tables at teardown (gpu, root, video, system)\0",
                u64::from(self.gpu_id),
                self.root_phys,
                vid as u64,
                (self.pages.len() - vid) as u64,
            );
        }
        for page in self.pages.iter() {
            self.release_page(page);
        }
        self.pages.clear_and_free();
        for mapping in self.semaphore_pools.iter().flatten() {
            let pool = &mut pools.pools.as_mut_slice()[mapping.pool];
            pool.tree_refs -= 1;
            pool.free_if_unmapped();
        }
        self.semaphore_pools.clear_and_free();
        self.unmapped.clear_and_free();
        self.unmapped_lost = false;
        self.has_pending_splits = false;
        self.tlb_rollback_pending = false;
        self.pdb_detached = false;
        self.quarantine_unset_pending = false;
        if !dev.is_null() {
            unsafe { nv_rs_uvm_dev_put(dev) };
            self.dev = ptr::null_mut();
        }
        self.token = 0;
        self.rm_space_id = 0;
        self.gsp_backed = false;
        self.gpu_id = 0;
        self.ga10x_leaf = false;
        self.vid = None;
        self.vid_lost = false;
        self.root_phys = 0;
        self.active = false;
        self.globals_mapped = false;
        self.hold = TreeHold::Normal;
    }

    fn semaphore_mapping_index(&self, pool: usize) -> Option<usize> {
        self.semaphore_pools
            .iter()
            .position(|slot| slot.is_some_and(|mapping| mapping.pool == pool))
    }

    fn semaphore_pool_slot(&mut self, pool: usize) -> Option<usize> {
        self.semaphore_mapping_index(pool).or_else(|| {
            self.semaphore_pools
                .iter()
                .position(Option::is_none)
                .or_else(|| self.semaphore_pools.push(None))
        })
    }

    fn reference_semaphore_pool(&mut self, slot: usize, pool_idx: usize, pool: &mut SemPool) {
        let mapping = &mut self.semaphore_pools.as_mut_slice()[slot];
        if mapping.is_none() {
            *mapping = Some(SemaphoreMapping {
                pool: pool_idx,
                ptes_cleared: false,
            });
            pool.tree_refs += 1;
        }
    }

    fn unmap_semaphore_pool(
        &mut self,
        pool_idx: usize,
        pool: &mut SemPool,
        invalidate: impl FnOnce(u32, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        if self.hold.keeps_memory() || gpu_dma_retained(self.gpu_id) {
            return Ok(());
        }
        let Some(slot) = self.semaphore_mapping_index(pool_idx) else {
            return Ok(());
        };
        if self.semaphore_pools.as_slice()[slot].is_some_and(|mapping| !mapping.ptes_cleared) {
            for offset in 0..pool.pages.len() as u64 {
                self.unmap_page_4k(pool.base + offset * PAGE_4K);
            }
            self.semaphore_pools.as_mut_slice()[slot] = Some(SemaphoreMapping {
                pool: pool_idx,
                ptes_cleared: true,
            });
        }
        invalidate(self.gpu_id, self.root_phys)?;
        self.semaphore_pools.as_mut_slice()[slot] = None;
        pool.tree_refs -= 1;
        Ok(())
    }

    fn finish_va_space_removal(
        &mut self,
        st: NvStatus,
        pools: &mut SemaphorePoolTable,
        root_in_use: impl FnOnce(u64, u32, u64, bool) -> bool,
        invalidate: impl FnOnce(u32, u64) -> Result<(), NvStatus>,
    ) {
        self.quarantine_unset_pending = false;
        if st != status::OK {
            self.hold = TreeHold::PendingUnset;
            return;
        }
        self.token = 0;
        if gpu_dma_retained(self.gpu_id) {
            self.hold = TreeHold::Kept;
        } else if root_in_use(self.rm_space_id, self.gpu_id, self.root_phys, !self.root_vid()) {
            self.hold = TreeHold::PendingRootRetirement;
        } else if invalidate(self.gpu_id, self.root_phys).is_err() {
            self.hold = TreeHold::PendingInvalidation;
        } else {
            self.destroy(pools);
        }
    }

    fn retry_failed_removal(
        &mut self,
        pools: &mut SemaphorePoolTable,
        current: impl FnOnce(u64) -> Option<(u64, Option<PageDir>)>,
        unset: impl FnOnce(u64) -> NvStatus,
        root_in_use: impl FnOnce(u64, u32, u64, bool) -> bool,
        invalidate: impl FnOnce(u32, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        if self.hold == TreeHold::PendingUnset {
            if gpu_dma_retained(self.gpu_id) {
                return Err(status::BUSY_RETRY);
            }
            if current(self.token).is_some_and(|(id, root)| {
                id == self.rm_space_id
                    && root.is_none_or(|root| {
                        root.sysmem != self.root_vid() && root.address == self.root_phys
                    })
            }) {
                let result = unset(self.token);
                if result != status::OK {
                    return Err(result);
                }
                self.hold = TreeHold::PendingRootRetirement;
            } else if self.gsp_backed {
                return Err(status::BUSY_RETRY);
            }
        }
        if matches!(
            self.hold,
            TreeHold::PendingUnset | TreeHold::PendingRootRetirement
        ) {
            if root_in_use(self.rm_space_id, self.gpu_id, self.root_phys, !self.root_vid()) {
                return Err(status::BUSY_RETRY);
            }
            self.hold = TreeHold::PendingInvalidation;
        }
        self.retry_detached_invalidation(pools, invalidate)
    }

    fn retry_detached_invalidation(
        &mut self,
        pools: &mut SemaphorePoolTable,
        invalidate: impl FnOnce(u32, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        if gpu_dma_retained(self.gpu_id) {
            return Err(status::BUSY_RETRY);
        }
        invalidate(self.gpu_id, self.root_phys)?;
        self.destroy(pools);
        Ok(())
    }

    fn close_owner(
        &mut self,
        pools: &mut SemaphorePoolTable,
        invalidate: impl FnOnce(u32, u64) -> Result<(), NvStatus>,
    ) -> bool {
        if self.hold == TreeHold::PendingInvalidation
            && self.retry_detached_invalidation(pools, invalidate).is_ok()
        {
            return false;
        }
        if self.hold.takes_new_mappings() {
            self.token = 0;
            self.hold = TreeHold::Kept;
            self.quarantine_unset_pending = false;
        }
        self.owner = KEPT_OWNER;
        self.removal_pending()
    }

    fn removal_pending(&self) -> bool {
        matches!(
            self.hold,
            TreeHold::PendingUnset
                | TreeHold::PendingRootRetirement
                | TreeHold::PendingInvalidation
        )
    }

    /// The child-index array of directory `dir`; empty for a page table or an index past the
    /// tree.
    fn children(&self, dir: usize) -> &[u32] {
        match self.pages.as_slice().get(dir) {
            // `alloc_page` gave a directory `child_slots(level)` zeroed entries, kept until
            // `destroy`
            Some(page) if !page.children.is_null() => unsafe {
                slice::from_raw_parts(page.children, self.child_slots(page.level))
            },
            _ => &[],
        }
    }

    /// [`Self::children`], writable.
    fn children_mut(&mut self, dir: usize) -> &mut [u32] {
        match self.pages.as_slice().get(dir) {
            // as in `children`; `&mut self` keeps any other view of the array out
            Some(page) if !page.children.is_null() => unsafe {
                slice::from_raw_parts_mut(page.children, self.child_slots(page.level))
            },
            _ => &mut [],
        }
    }

    /// The table under `slot` of directory `parent`: one read of its child array, as stock's
    /// walk reads `dir->entries[index]` (580.178.04 try_get_ptes, uvm_mmu.c:1444).
    fn find_child(&self, parent: usize, slot: u16) -> Option<usize> {
        mmu_v2::dir_child(self.children(parent), slot, self.pages.len())
    }

    /// The 64 KiB big-page table under PDE0 `slot` of directory `p0`, if attached.
    fn find_big_child(&self, p0: usize, slot: u16) -> Option<usize> {
        let dir = self.pages.as_slice().get(p0)?;
        if dir.big_children.is_null() {
            return None;
        }
        let slice = unsafe { slice::from_raw_parts(dir.big_children, self.child_slots(dir.level)) };
        mmu_v2::dir_child(slice, slot, self.pages.len())
    }

    /// Lazily allocates a 64 KiB big-page table (`32` entries) under PDE0 `slot` of `p0`, writes
    /// its initial 64 KiB PTE at `big_idx` bottom-up (`580.178.04 uvm_mmu.c:708`, `620.73.04
    /// uvm_mmu.c:727-730`), and then publishes the dual-PDE big half at `slot * 16` using the
    /// child table's actual aperture (`VIDEO_MEMORY` vs `SYSTEM_COHERENT_MEMORY`). Returns `None`
    /// without memory, if the slot is unreadable or holds a valid 2 MiB PTE, or if a store fails.
    fn alloc_big_child_with_pte(
        &mut self,
        p0: usize,
        slot: u16,
        big_idx: u32,
        pte_64k: u64,
        allow_reserved_big: bool,
    ) -> Option<usize> {
        if let Some(i) = self.find_big_child(p0, slot) {
            return self.write64(i, big_idx * 8, pte_64k).then_some(i);
        }
        if self.pde0_low(p0, slot)? & mmu_v2::PTE_VALID_TRUE != 0 {
            return None;
        }
        let slot_idx = usize::from(slot);
        let slots = {
            let dir = self.pages.as_slice().get(p0)?;
            if dir.level != 3 {
                return None;
            }
            self.child_slots(dir.level)
        };
        if slot_idx >= slots {
            return None;
        }
        if self.pages.as_slice()[p0].big_children.is_null() {
            let arr = unsafe { nv_rs_uvm_kvzalloc(slots * mem::size_of::<u32>()) }.cast::<u32>();
            if arr.is_null() {
                return None;
            }
            self.pages.as_mut_slice()[p0].big_children = arr;
        }
        let table = self.alloc_big_page(allow_reserved_big)?;
        let arr = self.pages.as_slice()[p0].big_children;
        let slice = unsafe { slice::from_raw_parts_mut(arr, slots) };
        if !mmu_v2::set_dir_child(slice, slot, table) {
            return None;
        }
        // Populate the initial 64 KiB PTE before publishing PDE0.low (bottom-up order).
        let child = self.pages.as_slice()[table];
        let pde = self.pde_big(child.phys, child.vid());
        let linked = self.write64(table, big_idx * 8, pte_64k)
            && self.write64(p0, u32::from(slot) * 16, pde);
        if !linked {
            let arr = self.pages.as_slice()[p0].big_children;
            let slice = unsafe { slice::from_raw_parts_mut(arr, slots) };
            slice[slot_idx] = 0;
            return None;
        }
        Some(table)
    }

    /// The low half of PDE0 `slot` of directory `p0` (a 2 MiB PTE when bit 0 is set).
    fn pde0_low(&self, p0: usize, slot: u16) -> Option<u64> {
        self.read64(p0, u32::from(slot) * 16)
    }

    fn pde0_of(&self, va: u64) -> Option<(usize, u16)> {
        if !self.active {
            return None;
        }
        let (i3, i2, i1, i0, _) = self.indices(va);
        let p3 = self.pde3(va)?;
        let p2 = self.find_child(p3, i3)?;
        let p1 = self.find_child(p2, i2)?;
        let p0 = self.find_child(p1, i1)?;
        Some((p0, i0))
    }

    fn pde0_alloc(&mut self, va: u64) -> Option<(usize, u16)> {
        if !self.active || self.vid_lost {
            return None;
        }
        let (i3, i2, i1, i0, _) = self.indices(va);
        let p3 = self.pde3_or_alloc(va)?;
        let p2 = self.find_or_alloc_child(p3, i3, 1)?;
        let p1 = self.find_or_alloc_child(p2, i2, 2)?;
        let p0 = self.find_or_alloc_child(p1, i1, 3)?;
        Some((p0, i0))
    }

    /// Returns `true` when all `16` 4 KiB PTEs starting at `base_ip` in `small_pt` are readable and zero.
    fn small_chunk_empty(&self, small_pt: usize, base_ip: u32) -> bool {
        for sub in 0..16u32 {
            if self.read64(small_pt, (base_ip + sub) * 8) != Some(0) {
                return false;
            }
        }
        true
    }

    /// Splits the valid 2 MiB PTE of PDE0 `(p0, i0)`, if it holds one ([`pde0_split::split_2m`]), with the TLB
    /// invalidates `tlb` allows: every page keeps its translation (0 for a page recorded unmapped). `Ok(true)` when
    /// it split, `Ok(false)` when the entry holds no valid 2 MiB PTE, `Err(_)` when the split did not happen or did
    /// not complete (no memory, no invalidate in this context, an invalidate that timed out, a lost record): every
    /// page of the window then still translates as before the call.
    fn split_2m_checked(&mut self, p0: usize, i0: u16, tlb: SplitTlb) -> Result<bool, SplitPrepErr> {
        let mut entry = Pde0Slot::new(self, p0, i0, tlb);
        match pde0_split::split_2m(&mut entry) {
            Split2m::NotNeeded => Ok(false),
            Split2m::Split => Ok(true),
            Split2m::InvalidateFailed => Err(SplitPrepErr::TlbTimeout),
            Split2m::NoMemory | Split2m::SplitUnavailable | Split2m::UnmappedUnknown => {
                Err(SplitPrepErr::NoMemory)
            }
        }
    }

    fn split_2m(&mut self, p0: usize, i0: u16, tlb: SplitTlb) -> Option<bool> {
        self.split_2m_checked(p0, i0, tlb).ok()
    }

    /// The 4 KiB table of PDE0 `(p0, i0)`, attached if missing: to an empty entry, or beside the entry's 64 KiB table,
    /// whose big half of the dual PDE stays ([`Pde0Slot::write_pde`]). `None` without memory, or for an entry holding
    /// a valid 2 MiB PTE, which [`Self::split_2m`] gives a table instead.
    fn attach_small_table(&mut self, p0: usize, i0: u16) -> Option<usize> {
        if let Some(pt) = self.find_child(p0, i0) {
            return Some(pt);
        }
        if self.pde0_low(p0, i0)? & mmu_v2::PTE_VALID_TRUE != 0 {
            return None;
        }
        let mut entry = Pde0Slot::new(self, p0, i0, SplitTlb::Unavailable);
        let table = entry.alloc_table()?;
        entry.write_pde(table);
        if !entry.stores_ok() {
            return None;
        }
        entry.table()
    }

    /// Completes the TLB invalidate an earlier split of PDE0 `(p0, i0)` left unconfirmed, as [`pde0_split::write_4k`]
    /// does before it writes into that entry's table; `false` when `tlb` allows none or it does not complete.
    fn settle_pending_split(&mut self, p0: usize, i0: u16, tlb: SplitTlb) -> bool {
        if !self.pending_split_slot(p0, i0) {
            return true;
        }
        let mut entry = Pde0Slot::new(self, p0, i0, tlb);
        if !entry.begin_split() {
            return false;
        }
        let ok = entry.invalidate();
        entry.end_split();
        if ok {
            entry.set_pending_invalidate(false);
        }
        ok
    }

    /// If PDE0 `(p0, i0)` has a valid 64 KiB PTE covering `va`, splits it into `16` 4 KiB PTEs in
    /// `small_pt` (zeroing `va`'s slot when `zero_target` is set) using stock's mandatory two-phase
    /// barrier (`580.178.04 uvm_va_block.c:7191-7268`, `620.73.04 uvm_va_block.c:6991-7070`):
    /// 1. Write `unmapped_pte_64k(v3)` (`0x18` `NO_VALID_4KB_PAGE` on V3 Hopper/Blackwell; `0x20`
    ///    `PRIVILEGE` on V2 Pascal–Ada) to `big_pt[big_idx]` and complete a GPU TLB invalidate so
    ///    the TLB never caches both the 64 KiB and 4 KiB translations for the same VA.
    /// 2. Write the `16` 4 KiB PTEs into `small_pt` and clear `big_pt[big_idx]` to `0` (`INVALID`).
    ///
    /// Returns `false` (leaving `big_pt[big_idx]` intact and `small_pt` untouched) when `tlb`
    /// cannot invalidate, the table is unreadable/unwritable, or the intermediate TLB invalidate fails.
    fn split_64k_if_valid(
        &mut self,
        p0: usize,
        i0: u16,
        va: u64,
        small_pt: usize,
        zero_target: bool,
        tlb: SplitTlb,
    ) -> bool {
        let Some(big_pt) = self.find_big_child(p0, i0) else {
            return true;
        };
        let ip = usize::from(self.indices(va).4);
        let big_idx = (ip >> 4) as u32;
        let Some(pte_64k) = self.read64(big_pt, big_idx * 8) else {
            return false;
        };
        if pte_64k & mmu_v2::PTE_VALID_TRUE == 0 {
            return true;
        }
        let Some(locked) = tlb.begin() else {
            return false;
        };
        // Phase 1: block 4 KiB fallback with unmapped_pte and evict cached 64 KiB TLB entries.
        if !self.write64(big_pt, big_idx * 8, mmu_v2::unmapped_pte_64k(self.v3)) {
            SplitTlb::end(locked);
            return false;
        }
        let ok = self.invalidate_for_split();
        if !ok {
            // Invalidate did not complete: restore the valid 64 KiB PTE without writing 4 KiB
            // entries, and latch `tlb_rollback_pending` so dependent GPU work cannot proceed
            // until a checked TLB invalidate evicts any cached temporary `unmapped_pte_64k` entry.
            let _ = self.write64(big_pt, big_idx * 8, pte_64k);
            self.tlb_rollback_pending = true;
            SplitTlb::end(locked);
            return false;
        }
        // Phase 2: populate 16 x 4 KiB PTEs and switch big_pt[big_idx] from unmapped to 0 (INVALID).
        let chunk_base_ip = ip & !0xf;
        let target_sub = ip & 0xf;
        let mut wrote_all = true;
        for sub in 0..16usize {
            let pte_4k = if zero_target && sub == target_sub {
                0
            } else {
                mmu_v2::split_64k_pte(pte_64k, sub, self.v3)
            };
            wrote_all &= self.write64(small_pt, ((chunk_base_ip + sub) as u32) * 8, pte_4k);
        }
        if !wrote_all || !self.write64(big_pt, big_idx * 8, 0) {
            // The GPU must not see a partial set of 4 KiB PTEs beside the restored 64 KiB PTE.
            for sub in 0..16usize {
                let _ = self.write64(small_pt, ((chunk_base_ip + sub) as u32) * 8, 0);
            }
            let _ = self.write64(big_pt, big_idx * 8, pte_64k);
            self.tlb_rollback_pending = true;
            SplitTlb::end(locked);
            return false;
        }
        SplitTlb::end(locked);
        true
    }

    /// One entry of table `page_idx`. False: not written (no such table, an offset past it, or a video memory table
    /// from another allocator than the tree's live [`VidArea`], or one its BAR1 window does not reach); logged,
    /// rate-limited ([`pt_write_failed`]). Under the RM API lock the allocator's generation now is checked too.
    fn write64(&self, page_idx: usize, offset: u32, val: u64) -> bool {
        let Some(page) = self.pages.as_slice().get(page_idx) else {
            pt_write_failed(self.gpu_id, 0, offset);
            return false;
        };
        if page.vid() {
            let written = offset <= 0x1000 - 8
                && self.vid.is_some_and(|area| {
                    area.generation == page.vid_gen
                        && (!rmapi_lock_held() || vid_generation(self.gpu_id) == Some(page.vid_gen))
                        && vid_pt_wr64(&area.window, page.phys + u64::from(offset), val)
                });
            if !written {
                pt_write_failed(self.gpu_id, page.phys, offset);
            }
            return written;
        }
        unsafe {
            nv_rs_uvm_write64_for_dev(self.dev, page.cpu, page.phys, page.coherent, offset, val)
        };
        true
    }

    fn write64_batch(&self, page_idx: usize, first_offset: u32, vals: &[u64]) -> bool {
        if vals.is_empty() {
            return true;
        }
        let Some(page) = self.pages.as_slice().get(page_idx) else {
            return false;
        };
        if page.vid() {
            let mut ok = true;
            for (i, &v) in vals.iter().enumerate() {
                ok &= self.write64(page_idx, first_offset + (i as u32) * 8, v);
            }
            return ok;
        }
        unsafe {
            nv_rs_uvm_write64_batch_for_dev(
                self.dev,
                page.cpu,
                page.phys,
                page.coherent,
                first_offset,
                vals.as_ptr(),
                vals.len() as u32,
            )
        };
        true
    }

    fn zero64_batch(&self, page_idx: usize, first_offset: u32, count: u32) -> bool {
        if count == 0 {
            return true;
        }
        let Some(page) = self.pages.as_slice().get(page_idx) else {
            return false;
        };
        if page.vid() {
            let mut ok = true;
            for i in 0..count {
                ok &= self.write64(page_idx, first_offset + i * 8, 0);
            }
            return ok;
        }
        unsafe {
            nv_rs_uvm_zero64_batch_for_dev(
                self.dev,
                page.cpu,
                page.phys,
                page.coherent,
                first_offset,
                count,
            )
        };
        true
    }

    /// The 8 bytes at `offset` of table `page_idx`, as [`Self::write64`] last stored them.
    ///
    /// `None`: no such table, `offset` is past it or not 8-byte aligned, or a video-memory table whose BAR1 window
    /// did not return the bytes ([`vid_pt_rd64`]). A video-memory table has a null `cpu` pointer. `None` is not an
    /// empty entry: a caller that cannot read must not treat the slot as clear.
    fn read64(&self, page_idx: usize, offset: u32) -> Option<u64> {
        let page = self.pages.as_slice().get(page_idx)?;
        if offset > 4096 - 8 || offset % 8 != 0 {
            return None;
        }
        if page.vid() {
            // Same reachability as `write64`: the tree's live window, and, under the RM API lock, the allocator
            // that handed the table out.
            let area = self.vid?;
            if area.generation != page.vid_gen
                || (rmapi_lock_held() && vid_generation(self.gpu_id) != Some(page.vid_gen))
            {
                return None;
            }
            return vid_pt_rd64(&area.window, page.phys + u64::from(offset));
        }
        // `cpu` is the table's 4 KiB kernel mapping. The GPU only reads a table: a streaming page is mapped
        // DMA_TO_DEVICE and a page swiotlb could bounce is coherent instead (uvm_node.c
        // nv_rs_uvm_alloc_pt_page_for_dev), so the CPU copy holds the last `write64`, which stores it with
        // WRITE_ONCE.
        if page.cpu.is_null() {
            return None;
        }
        Some(unsafe { ptr::read_volatile(page.cpu.cast::<u8>().add(offset as usize).cast::<u64>()) })
    }

    /// The table under `slot` of directory `parent` at `level` 0-3, allocated and pointed at if missing. A PDE0
    /// entry's 4 KiB table (level 4) is pointed at by [`pde0_split::write_4k`] through [`Pde0Slot`].
    fn find_or_alloc_child(&mut self, parent: usize, slot: u16, level: u8) -> Option<usize> {
        if let Some(i) = self.find_child(parent, slot) {
            return Some(i);
        }
        // no table for a slot the directory does not have
        if usize::from(slot) >= self.children(parent).len() {
            return None;
        }
        let child = self.alloc_page(level)?;
        // the array is the parent's own allocation, which the push of the child into `pages`
        // did not move; `alloc_page` keeps every index below u32::MAX and the root is 0, so
        // this records it (uvm_mmu.c:1465). Were it refused, the table would stay unlinked in
        // `pages` until `destroy`.
        if !mmu_v2::set_dir_child(self.children_mut(parent), slot, child) {
            return None;
        }
        let index = child;
        let child = self.pages.as_slice()[index];
        let pde = self.pde(child.phys, child.vid());
        let linked = if level == 4 {
            // PDE0 entries are 16 bytes: low 8 B has IS_PDE (bit 0 = 0 for PDE),
            // upper 8 B points to the 4K PTE table (the small half is laid out as a single PDE).
            // Clear low 8 B in case a 2M PTE previously lived in this slot.
            let slot_off = u32::from(slot) * 16;
            self.write64(parent, slot_off, 0) && self.write64(parent, slot_off + 8, pde)
        } else {
            self.write64(parent, u32::from(slot) * 8, pde)
        };
        if !linked {
            // Unlinked again, so the next walk does not take a table the GPU cannot reach; it stays in `pages`
            // until `destroy`.
            self.children_mut(parent)[usize::from(slot)] = 0;
            return None;
        }
        Some(index)
    }

    /// Writes a 2 MiB huge-page PTE directly into PDE0 (depth 3, 16-byte slot:
    /// low 64 bits = PTE with VALID=1/IS_PDE=0, high 64 bits = 0), matching
    /// `uvm_pascal_mmu.c` `page_table_depth_pascal(UVM_PAGE_SIZE_2M) == 3`.
    fn write_pte_2m(&mut self, va: u64, pte: u64) -> HugeMapResult {
        if !self.active || self.vid_lost {
            return HugeMapResult::NoMemory;
        }
        let Some((p0, i0)) = self.pde0_alloc(va) else {
            return HugeMapResult::NoMemory;
        };
        // a 64 KiB table holds the big half of the dual PDE (`pde0_split::write_2m` checks for a 4 KiB table)
        if self.find_big_child(p0, i0).is_some() {
            return HugeMapResult::HasSubtable;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let pte = if self.ga10x_leaf { crate::gsp_route::ga10x_kind(pte, self.v3) } else { pte };
        let mut entry = Pde0Slot::new(self, p0, i0, SplitTlb::Unavailable);
        match pde0_split::write_2m(&mut entry, pte) {
            Write2m::HasTable => HugeMapResult::HasSubtable,
            Write2m::Written if entry.landed => HugeMapResult::Mapped,
            Write2m::Written => HugeMapResult::NoMemory,
        }
    }

    /// The PDE0 directory of `va`, if the tree has it.
    fn find_dir0(&self, va: u64) -> Option<usize> {
        let (i3, i2, i1, _, _) = self.indices(va);
        let p2 = self.find_child(self.pde3(va)?, i3)?;
        let p1 = self.find_child(p2, i2)?;
        self.find_child(p1, i1)
    }

    /// The record of unmapped pages of PDE0 entry `slot` of directory `p0`, if any.
    fn unmapped_record(&self, p0: usize, slot: u16) -> Option<usize> {
        if self.unmapped.is_empty() {
            return None;
        }
        self.unmapped
            .iter()
            .position(|r| r.p0 as usize == p0 && r.slot == slot)
    }

    /// The 4 KiB table holding the PTE of `va` and the PTE's offset in it, ready for direct PTE writes: the directories
    /// allocated, a valid 2 MiB PTE split ([`Self::split_2m`]), the 4 KiB table attached ([`Self::attach_small_table`])
    /// with a valid 64 KiB PTE covering `va` split into it, and an unconfirmed invalidate of an earlier split completed
    /// ([`Self::settle_pending_split`]). `None` when any of that failed.
    fn pte_slot_4k(&mut self, va: u64, tlb: SplitTlb) -> Option<(usize, u32)> {
        let (p0, i0) = self.pde0_alloc(va)?;
        self.split_2m(p0, i0, tlb)?;
        let pt = self.attach_small_table(p0, i0)?;
        if !self.split_64k_if_valid(p0, i0, va, pt, false, tlb) {
            return None;
        }
        if !self.settle_pending_split(p0, i0, tlb) {
            return None;
        }
        Some((pt, u32::from(self.indices(va).4) * 8))
    }

    fn write_pte_4k(&mut self, va: u64, pte: u64) -> bool {
        if !self.active || self.vid_lost {
            return false;
        }
        #[cfg(not(nv_rs_edu_guest))]
        let pte = if self.ga10x_leaf { crate::gsp_route::ga10x_kind(pte, self.v3) } else { pte };
        self.write_pte_4k_in(va, pte, SplitTlb::Locked)
    }

    /// Writes the 4 KiB PTE of `va`. Under a valid 2 MiB PTE the window is split first ([`pde0_split::write_4k`]),
    /// with the TLB invalidates `tlb` allows; when it allows none, or one does not complete, the PTE is not written,
    /// every page of the window keeps its translation, and the result is `false`. Beside a 64 KiB table the 4 KiB
    /// table is attached first and a valid 64 KiB PTE covering `va` split into it ([`Self::split_64k_if_valid`]).
    fn write_pte_4k_in(&mut self, va: u64, pte: u64, tlb: SplitTlb) -> bool {
        if !self.active || self.vid_lost {
            return false;
        }
        let Some((p0, i0)) = self.pde0_alloc(va) else {
            return false;
        };
        if self.find_big_child(p0, i0).is_some() {
            // the big half of the dual PDE holds the 64 KiB table, so the entry holds no 2 MiB PTE
            let Some(pt) = self.attach_small_table(p0, i0) else {
                return false;
            };
            if !self.split_64k_if_valid(p0, i0, va, pt, false, tlb) {
                return false;
            }
        }
        let ip = self.indices(va).4;
        let mut entry = Pde0Slot::new(self, p0, i0, tlb);
        matches!(
            pde0_split::write_4k(&mut entry, ip, pte),
            Write4k::Written | Write4k::Split
        ) && entry.landed
    }

    /// Writes `ptes` (already converted via `ga10x_kind` if applicable) into contiguous 4 KiB
    /// PTE slots starting at `va`, all within the same 2 MiB PDE0 window.
    ///
    /// Fast paths batch all writes into ONE [`Self::write64_batch`] call:
    /// - Dual-PDE with a 64 KiB table: ensures the 4 KiB table is attached, splits any overlapped
    ///   64 KiB PTEs, then writes `ptes` via [`Self::write64_batch`].
    /// - Existing 4 KiB table with no pending split invalidate.
    /// - Empty PDE0 slot: allocates a fresh 4 KiB table, writes `ptes` before publishing the PDE.
    ///
    /// Slow path (valid 2 MiB PTE needing split, or pending split invalidate): delegates page 0 to
    /// [`pde0_split::write_4k`] so split/invalidate/rollback invariants stay in one place, then
    /// batches `ptes[1..]` into the resulting 4 KiB table. On failure returns `false` with 0 PTEs
    /// of `ptes` published.
    #[inline(never)]
    fn write_pte_4k_batch_converted(&mut self, va: u64, ptes: &[u64]) -> bool {
        if ptes.is_empty() {
            return true;
        }
        if !self.active || self.vid_lost {
            return false;
        }
        let (_, _, _, i0, ip) = self.indices(va);
        let start_ip = usize::from(ip);
        if ptes.len() > 512 - start_ip {
            return false;
        }
        let Some((p0, _)) = self.pde0_alloc(va) else {
            return false;
        };

        if self.find_big_child(p0, i0).is_some() {
            let Some(table) = self.attach_small_table(p0, i0) else {
                return false;
            };
            let win_base = va & !(PAGE_2M - 1);
            let first_chunk = start_ip >> 4;
            let last_chunk = (start_ip + ptes.len() - 1) >> 4;
            for chunk in first_chunk..=last_chunk {
                if !self.split_64k_if_valid(
                    p0,
                    i0,
                    win_base + ((chunk as u64) << 16),
                    table,
                    false,
                    SplitTlb::Locked,
                ) {
                    return false;
                }
            }
            return self.write64_batch(table, (start_ip as u32) * 8, ptes);
        }

        if let Some(table) = self.find_child(p0, i0) {
            if !self.pending_split_slot(p0, i0) {
                return self.write64_batch(table, (start_ip as u32) * 8, ptes);
            }
        } else if let Some(low) = self.read64(p0, u32::from(i0) * 16)
            && (low & mmu_v2::PTE_VALID_TRUE) == 0
        {
            if usize::from(i0) >= self.children(p0).len() {
                return false;
            }
            let Some(table) = self.alloc_page(4) else {
                return false;
            };
            if !self.write64_batch(table, (start_ip as u32) * 8, ptes) {
                self.release_last_page(table);
                return false;
            }
            let mut entry = Pde0Slot::new(self, p0, i0, SplitTlb::Unavailable);
            entry.write_pde(table);
            return entry.landed;
        }

        let mut entry = Pde0Slot::new(self, p0, i0, SplitTlb::Locked);
        if !matches!(
            pde0_split::write_4k(&mut entry, ip, ptes[0]),
            Write4k::Written | Write4k::Split
        ) || !entry.landed
        {
            return false;
        }
        if ptes.len() > 1 {
            let Some(table) = self.find_child(p0, i0) else {
                return false;
            };
            return self.write64_batch(table, ((start_ip + 1) as u32) * 8, &ptes[1..]);
        }
        true
    }

    fn sysmem_pte_template(&self, prot: Protection, cached: bool, kind: u64) -> u64 {
        let raw = mmu_v2::make_pte_4k_kind(0, false, prot, cached, kind);
        #[cfg(not(nv_rs_edu_guest))]
        {
            if self.ga10x_leaf {
                crate::gsp_route::ga10x_kind(raw, self.v3)
            } else {
                raw
            }
        }
        #[cfg(nv_rs_edu_guest)]
        {
            raw
        }
    }

    fn map_page_4k_kind(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
        kind: u64,
    ) -> bool {
        self.write_pte_4k(
            va,
            mmu_v2::make_pte_4k_kind(phys, is_video, prot, cached, kind),
        )
    }

    fn map_page_4k(
        &mut self,
        va: u64,
        phys: u64,
        is_video: bool,
        prot: Protection,
        cached: bool,
    ) -> bool {
        self.map_page_4k_kind(va, phys, is_video, prot, cached, mmu_v2::PTE_KIND_PITCH)
    }

    /// [`Self::map_page_4k`] of system memory from a caller that cannot call `flush_gpu_tlb` directly ([`SplitTlb`]).
    fn map_page_4k_in(
        &mut self,
        va: u64,
        phys: u64,
        prot: Protection,
        cached: bool,
        tlb: SplitTlb,
    ) -> bool {
        let pte = mmu_v2::make_pte_4k_kind(phys, false, prot, cached, mmu_v2::PTE_KIND_PITCH);
        #[cfg(not(nv_rs_edu_guest))]
        let pte = if self.ga10x_leaf { crate::gsp_route::ga10x_kind(pte, self.v3) } else { pte };
        self.write_pte_4k_in(va, pte, tlb)
    }

    fn map_sked_reflected_4k(&mut self, va: u64) -> bool {
        self.write_pte_4k(va, mmu_v2::make_sked_reflected_pte())
    }

    /// Unmaps the 4 KiB page of `va` under `nv_rs_rmapi_lock` ([`Self::unmap_page_4k_in`]).
    fn unmap_page_4k(&mut self, va: u64) -> bool {
        self.unmap_page_4k_in(va, SplitTlb::Locked)
    }

    /// Unmaps the 4 KiB page of `va`. Beside a 64 KiB table a valid 64 KiB PTE covering it is split
    /// into the 4 KiB table first using `tlb` ([`Self::split_64k_if_valid`]), with the page written
    /// 0. Otherwise [`pde0_split::unmap_4k_now`]: the PTE is written 0, or, under a valid 2 MiB PTE,
    /// the window is split (or cleared when split is unavailable), so the page is unmapped once the
    /// caller flushes the TLB. `false` when the 4 KiB table or intermediate TLB invalidate for the
    /// 64 KiB split failed: the page then keeps its translation.
    fn unmap_page_4k_in(&mut self, va: u64, tlb: SplitTlb) -> bool {
        let Some((p0, i0)) = self.pde0_of(va) else {
            return true;
        };
        let ip = self.indices(va).4;
        if let Some(bp) = self.find_big_child(p0, i0) {
            let pt = match self.find_child(p0, i0) {
                Some(pt) => pt,
                None => {
                    let Some(pte_64k) = self.read64(bp, u32::from(ip >> 4) * 8) else {
                        return false;
                    };
                    if pte_64k & mmu_v2::PTE_VALID_TRUE == 0 {
                        return true;
                    }
                    if tlb == SplitTlb::Unavailable {
                        return false;
                    }
                    let Some(pt) = self.attach_small_table(p0, i0) else {
                        return false;
                    };
                    pt
                }
            };
            if !self.split_64k_if_valid(p0, i0, va, pt, true, tlb) {
                return false;
            }
            return self.write64(pt, u32::from(ip) * 8, 0);
        }
        let mut entry = Pde0Slot::new(self, p0, i0, tlb);
        pde0_split::unmap_4k_now(&mut entry, ip);
        true
    }

    /// Pre-splits any 2 MiB (when `split_2m`) or 64 KiB PTE at `va` that is only partially covered by `remain`
    /// bytes, setting `*changed = true` whenever a 64 KiB split rewrote a PDE or PTE. A 2 MiB PTE is split only when
    /// `tlb` allows the split's invalidates ([`Self::split_2m`], which completes its own); without them an unmap
    /// records the pages it unmaps under the 2 MiB PTE instead ([`pde0_split::unmap_4k`]).
    fn prepare_partial_unmap_at(
        &mut self,
        va: u64,
        remain: u64,
        split_2m: bool,
        tlb: SplitTlb,
        changed: &mut bool,
    ) -> Result<(), SplitPrepErr> {
        let Some((p0, i0)) = self.pde0_of(va) else {
            return Ok(());
        };
        if split_2m && tlb != SplitTlb::Unavailable {
            let _ = self.split_2m_checked(p0, i0, tlb)?;
        }
        if ((va & (PAGE_64K - 1)) != 0 || remain < PAGE_64K)
            && let Some(bp) = self.find_big_child(p0, i0)
        {
            let ip = usize::from(self.indices(va).4);
            let big_idx = (ip >> 4) as u32;
            let Some(pte_64k) = self.read64(bp, big_idx * 8) else {
                return Err(SplitPrepErr::NoMemory);
            };
            if pte_64k & mmu_v2::PTE_VALID_TRUE != 0 {
                if tlb == SplitTlb::Unavailable {
                    return Err(SplitPrepErr::TlbTimeout);
                }
                let had_small = self.find_child(p0, i0).is_some();
                let Some(pt) = self.attach_small_table(p0, i0) else {
                    return Err(SplitPrepErr::NoMemory);
                };
                if !had_small {
                    *changed = true;
                }
                if !self.split_64k_if_valid(p0, i0, va, pt, false, tlb) {
                    return Err(SplitPrepErr::TlbTimeout);
                }
                *changed = true;
            }
        }
        Ok(())
    }

    /// Shared boundary pre-split helper: splits partial 2 MiB boundaries when `allow_2m_split` is
    /// set and partial 64 KiB boundaries using `tlb`.
    fn prepare_unmap_boundaries_opt(
        &mut self,
        base: u64,
        length: u64,
        allow_2m_split: bool,
        tlb: SplitTlb,
    ) -> (Result<(), SplitPrepErr>, bool) {
        if !self.active || length == 0 {
            return (Ok(()), false);
        }
        let mut changed = false;
        let head_partial_2m = allow_2m_split && ((base & (PAGE_2M - 1)) != 0 || length < PAGE_2M);
        if let Err(err) =
            self.prepare_partial_unmap_at(base, length, head_partial_2m, tlb, &mut changed)
        {
            return (Err(err), changed);
        }
        let end_inclusive = base.saturating_add(length - 1);
        let tail_2m = end_inclusive & !(PAGE_2M - 1);
        if tail_2m > base {
            let tail_2m_remain = end_inclusive - tail_2m + 1;
            if tail_2m_remain < PAGE_2M
                && let Err(err) = self.prepare_partial_unmap_at(
                    tail_2m,
                    tail_2m_remain,
                    allow_2m_split,
                    tlb,
                    &mut changed,
                )
            {
                return (Err(err), changed);
            }
        }
        let tail_64k = end_inclusive & !(PAGE_64K - 1);
        if tail_64k > base {
            let tail_64k_remain = end_inclusive - tail_64k + 1;
            let in_partial_2m = tail_2m <= base || (end_inclusive - tail_2m + 1) < PAGE_2M;
            if tail_64k_remain < PAGE_64K
                && in_partial_2m
                && let Err(err) = self.prepare_partial_unmap_at(
                    tail_64k,
                    tail_64k_remain,
                    false,
                    tlb,
                    &mut changed,
                )
            {
                return (Err(err), changed);
            }
        }
        (Ok(()), changed)
    }

    /// Pre-splits any 2 MiB or 64 KiB PTE covering the partial head or tail boundaries of
    /// `[base, base + length)` into 4 KiB PTEs without modifying any mapped translations
    /// (2 MiB PTEs only when `tlb` allows the split's invalidates: [`Self::prepare_partial_unmap_at`]).
    /// Returns `(res, changed)` so callers invalidate TLBs iff a 64 KiB split rewrote a PDE/PTE
    /// (including when an earlier boundary split succeeded before a later failure) and distinguish
    /// allocation OOM from split intermediate-invalidate timeout.
    fn prepare_unmap_boundaries(
        &mut self,
        base: u64,
        length: u64,
        tlb: SplitTlb,
    ) -> (Result<(), SplitPrepErr>, bool) {
        self.prepare_unmap_boundaries_opt(base, length, true, tlb)
    }

    /// Reserves unpublished page-table directories (`PDE3..PDE0`) and leaf page tables that
    /// `map_external` may allocate across `[base, base + length)` before any existing translation
    /// is cleared, without publishing empty directories/leaf tables into the live GPU tree:
    /// - every missing directory level (`PDE3..PDE0`) intersecting `[base, base + length)` is
    ///   reserved in [`Self::reserved_pages`] (deduplicated per distinct parent index) and
    ///   `self.pages` capacity is pre-reserved so installation cannot fail on page-table OOM;
    /// - a slot that already has a 4 KiB `small_pt` needs no further leaf reservation (sysmem
    ///   64 KiB promotion falls back to `small_pt` on OOM);
    /// - a `big_pt`-only slot whose covered sub-range `[win_start, win_start + win_len)` is
    ///   64 KiB aligned and satisfies `can_replace_as_64k(win_start, win_len)` reuses `big_pt`
    ///   without reserving a 4 KiB leaf; otherwise an unpublished 4 KiB leaf is reserved;
    /// - a valid 2 MiB leaf partially overlapped by `[base, base + length)` is split via
    ///   [`Self::split_2m_checked`] (the caller holds `nv_rs_rmapi_lock`); a full-window 2 MiB
    ///   leaf stays intact so unmap clears it directly and `map_external` keeps the 2 MiB leaf
    ///   path open even if a DMA peek missed (reserving an unpublished leaf fallback only when
    ///   `can_replace_as_2m(va)` is `false`);
    /// - an empty or absent PDE0 slot reserves no leaf when `full_window && can_replace_as_2m(va)`,
    ///   reserves a dedicated `RESERVED_BIG_LEAF_LEVEL` page when `aligned_64k &&
    ///   can_replace_as_64k(win_start, win_len)`, or reserves an unpublished 4 KiB fallback leaf
    ///   otherwise (leaving the PDE0 slot unattached so a 2 MiB leaf can still be written if DMA
    ///   turns out 2 MiB contiguous at install time).
    ///
    /// On OOM, rolls back every unpublished reservation added by this call so aborted multi-GPU
    /// preflight leaves zero leaked tables. Returns `(res, changed)`.
    fn prepare_replace_small_tables(
        &mut self,
        base: u64,
        length: u64,
        mut can_replace_as_2m: impl FnMut(u64) -> bool,
        mut can_replace_as_64k: impl FnMut(u64, u64) -> bool,
    ) -> (Result<(), SplitPrepErr>, bool) {
        if !self.active || length == 0 {
            return (Ok(()), false);
        }
        let mut need = [0usize; 6];
        let mut last_l0: Option<u16> = None;
        let mut last_l1: Option<(u16, u16)> = None;
        let mut last_l2: Option<(u16, u16, u16)> = None;
        let mut last_l3: Option<(u16, u16, u16, u16)> = None;
        let end = base.saturating_add(length - 1);
        let mut va = base & !(PAGE_2M - 1);
        loop {
            let i4 = if self.v3 {
                mmu_v3::va_indices_4k(va).0
            } else {
                0
            };
            let (i3, i2, i1, i0, _) = self.indices(va);
            let p3 = self.pde3(va);
            if p3.is_none() && last_l0 != Some(i4) {
                need[0] += 1;
                last_l0 = Some(i4);
            }
            let p2 = p3.and_then(|p| self.find_child(p, i3));
            if p2.is_none() && last_l1 != Some((i4, i3)) {
                need[1] += 1;
                last_l1 = Some((i4, i3));
            }
            let p1 = p2.and_then(|p| self.find_child(p, i2));
            if p1.is_none() && last_l2 != Some((i4, i3, i2)) {
                need[2] += 1;
                last_l2 = Some((i4, i3, i2));
            }
            let p0 = p1.and_then(|p| self.find_child(p, i1));
            if p0.is_none() && last_l3 != Some((i4, i3, i2, i1)) {
                need[3] += 1;
                last_l3 = Some((i4, i3, i2, i1));
            }

            let has_small = p0.is_some_and(|p0| self.find_child(p0, i0).is_some());
            if !has_small {
                let win_start = va.max(base);
                let win_end = va.saturating_add(PAGE_2M - 1).min(end);
                let win_len = win_end - win_start + 1;
                let full_window = va >= base
                    && va
                        .checked_add(PAGE_2M - 1)
                        .is_some_and(|w_end| w_end <= end);
                let aligned_64k =
                    (win_start & (PAGE_64K - 1)) == 0 && (win_len & (PAGE_64K - 1)) == 0;
                let has_big = p0.is_some_and(|p0| self.find_big_child(p0, i0).is_some());
                let valid_2m = match p0 {
                    Some(p0) if !has_big => {
                        let Some(low) = self.pde0_low(p0, i0) else {
                            return (Err(SplitPrepErr::NoMemory), false);
                        };
                        (low & mmu_v2::PTE_VALID_TRUE) != 0
                    }
                    _ => false,
                };
                if has_big {
                    if !aligned_64k || !can_replace_as_64k(win_start, win_len) {
                        need[4] += 1;
                    }
                } else if valid_2m && !full_window {
                    if let Err(err) = self.split_2m_checked(p0.unwrap(), i0, SplitTlb::Locked) {
                        return (Err(err), false);
                    }
                } else if full_window && can_replace_as_2m(va) {
                    // Full 2 MiB leaf replacement writes directly into PDE0: no leaf table needed.
                } else if aligned_64k && can_replace_as_64k(win_start, win_len) {
                    need[usize::from(RESERVED_BIG_LEAF_LEVEL)] += 1;
                } else {
                    need[4] += 1;
                }
            }
            let Some(next) = va.checked_add(PAGE_2M) else {
                break;
            };
            if next > end {
                break;
            }
            va = next;
        }
        if !self.reserve_pages_for_levels(&need) {
            return (Err(SplitPrepErr::NoMemory), false);
        }
        (Ok(()), false)
    }

    /// Unmaps `[base, base + length)` under `nv_rs_rmapi_lock` ([`Self::unmap_range_in`]).
    fn unmap_range(&mut self, base: u64, length: u64) -> bool {
        self.unmap_range_in(base, length, SplitTlb::Locked)
    }

    /// Unmaps `[base, base + length)`: whole 2 MiB windows ([`pde0_split::unmap_2m`], and every PTE of a 64 KiB
    /// table), 64 KiB chunks of a window with a 64 KiB or 4 KiB table, and 4 KiB pages ([`Self::unmap_page_4k_in`]).
    /// A 64 KiB PTE the range covers only in part is split first using `tlb`; a 2 MiB PTE is not split here, its
    /// pages are recorded instead. `false` when a 4 KiB table, intermediate 64 KiB split invalidate, or record failed:
    /// any 64 KiB split failing leaves the range unchanged, a record failing leaves the pages before it unmapped.
    fn unmap_range_in(&mut self, base: u64, length: u64, tlb: SplitTlb) -> bool {
        if self
            .prepare_unmap_boundaries_opt(base, length, false, tlb)
            .0
            .is_err()
        {
            return false;
        }
        if !self.active || length == 0 {
            return true;
        }
        let mut cur = 0u64;
        while cur < length {
            let va = base.wrapping_add(cur);
            if (va & (PAGE_2M - 1)) == 0 && (length - cur) >= PAGE_2M {
                if let Some((p0, i0)) = self.pde0_of(va) {
                    let big_pt = self.find_big_child(p0, i0);
                    if let Some(bp) = big_pt
                        && !self.zero64_batch(bp, 0, 32)
                    {
                        return false;
                    }
                    // the big half of the dual PDE stays while the 64 KiB table is linked: without a 4 KiB table the
                    // entry has nothing else to clear
                    if let Some(table) = self.find_child(p0, i0) {
                        if !self.zero64_batch(table, 0, 512) {
                            return false;
                        }
                    } else if big_pt.is_none() {
                        let mut entry = Pde0Slot::new(self, p0, i0, SplitTlb::Unavailable);
                        pde0_split::unmap_2m(&mut entry);
                        if !entry.landed {
                            return false;
                        }
                    }
                }
                cur += PAGE_2M;
            } else if (va & (PAGE_64K - 1)) == 0 && (length - cur) >= PAGE_64K {
                if let Some((p0, i0)) = self.pde0_of(va) {
                    let small_pt = self.find_child(p0, i0);
                    let big_pt = self.find_big_child(p0, i0);
                    if small_pt.is_none() && big_pt.is_none() {
                        // a 2 MiB PTE (each page recorded) or nothing
                        for j in 0..16u64 {
                            if !self.unmap_page_4k_in(va + j * PAGE_4K, tlb) {
                                return false;
                            }
                        }
                    }
                    let ip = u32::from(self.indices(va).4);
                    if let Some(bp) = big_pt
                        && !self.write64(bp, (ip >> 4) * 8, 0)
                    {
                        return false;
                    }
                    if let Some(sp) = small_pt
                        && !self.zero64_batch(sp, ip * 8, 16)
                    {
                        return false;
                    }
                }
                cur += PAGE_64K;
            } else {
                let (_, _, _, i0, ip) = self.indices(va);
                let page_in_pt = u64::from(ip);
                let remain_in_window = 512 - page_in_pt;
                let remain_pages = (length - cur).div_ceil(PAGE_4K);
                let n = remain_pages.min(remain_in_window);
                if let Some((p0, _)) = self.pde0_of(va) {
                    if self.find_big_child(p0, i0).is_some() {
                        if !self.unmap_page_4k_in(va, tlb) {
                            return false;
                        }
                        cur += PAGE_4K;
                        continue;
                    }
                    if let Some(table) = self.find_child(p0, i0) {
                        if !self.zero64_batch(table, (page_in_pt as u32) * 8, n as u32) {
                            return false;
                        }
                    } else {
                        let Some(low) = self.read64(p0, u32::from(i0) * 16) else {
                            return false;
                        };
                        if (low & mmu_v2::PTE_VALID_TRUE) != 0 {
                            let mut entry = Pde0Slot::new(self, p0, i0, SplitTlb::Unavailable);
                            for k in 0..n {
                                if pde0_split::unmap_4k(&mut entry, ip + k as u16)
                                    == Unmap4k::NoMemory
                                {
                                    return false;
                                }
                            }
                            if !entry.landed {
                                return false;
                            }
                        }
                    }
                }
                cur = cur.saturating_add(n * PAGE_4K);
            }
        }
        true
    }

    fn pending_split_slot(&self, p0: usize, slot: u16) -> bool {
        let Some(page) = self.pages.as_slice().get(p0) else {
            return false;
        };
        if page.pending_split.is_null() || slot >= 512 {
            return false;
        }
        let word = unsafe { *page.pending_split.add(usize::from(slot / 64)) };
        (word >> (slot % 64)) & 1 != 0
    }

    fn set_pending_split_slot(&mut self, p0: usize, slot: u16, pending: bool) {
        let Some(page) = self.pages.as_slice().get(p0) else {
            return;
        };
        if page.pending_split.is_null() || slot >= 512 {
            return;
        }
        unsafe {
            let word_ptr = page.pending_split.add(usize::from(slot / 64));
            let mask = 1u64 << (slot % 64);
            if pending {
                *word_ptr |= mask;
                self.has_pending_splits = true;
            } else {
                *word_ptr &= !mask;
            }
        }
    }

    fn clear_all_pending_splits(&mut self) {
        if !self.has_pending_splits {
            return;
        }
        for page in self.pages.iter() {
            if !page.pending_split.is_null() {
                for w in 0..8 {
                    unsafe { *page.pending_split.add(w) = 0 };
                }
            }
        }
        self.has_pending_splits = false;
    }

    fn has_any_pending_split(&self) -> bool {
        if !self.has_pending_splits {
            return false;
        }
        for page in self.pages.iter() {
            if !page.pending_split.is_null() {
                for w in 0..8 {
                    if unsafe { *page.pending_split.add(w) } != 0 {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn is_quarantined(&self) -> bool {
        self.tlb_rollback_pending || self.pdb_detached || self.quarantine_unset_pending
    }

    /// Completes one checked GPU TLB invalidate while `nv_rs_rmapi_lock` is held, shared by both
    /// 2 MiB splits ([`Pde0Slot::invalidate`]) and 64 KiB splits ([`Self::split_64k_if_valid`]).
    fn invalidate_for_split(&mut self) -> bool {
        #[cfg(test)]
        let ok = {
            tests::run_tlb_invalidate_hook();
            tests::SPLIT_TLB_OK
                .with(core::cell::Cell::get)
                .or_else(tests::tlb_invalidate_result)
                .unwrap_or_else(|| unsafe {
                    rmapi_node::flush_gpu_tlb_completed(self.gpu_id, self.root_phys)
                })
        };
        #[cfg(not(test))]
        let ok = unsafe { rmapi_node::flush_gpu_tlb_completed(self.gpu_id, self.root_phys) };
        if ok {
            self.clear_all_pending_splits();
            self.tlb_rollback_pending = false;
        }
        ok
    }

    fn flush_prepare_tlb_checked(&mut self) -> Result<(), NvStatus> {
        #[cfg(test)]
        if tests::tlb_invalidate_result().is_some() {
            return self.flush_tlb_checked();
        }
        if self.gpu_id == 0 {
            self.clear_all_pending_splits();
            self.tlb_rollback_pending = false;
            return Ok(());
        }
        self.flush_tlb_checked()
    }

    fn flush_tlb_checked(&mut self) -> Result<(), NvStatus> {
        #[cfg(test)]
        let res = {
            tests::run_tlb_invalidate_hook();
            match tests::tlb_invalidate_result() {
                Some(true) => Ok(()),
                Some(false) => Err(nv_rs_core::rmapi::status::TIMEOUT),
                None => unsafe { rmapi_node::flush_gpu_tlb_checked(self.gpu_id, self.root_phys) },
            }
        };
        #[cfg(not(test))]
        let res = unsafe { rmapi_node::flush_gpu_tlb_checked(self.gpu_id, self.root_phys) };
        if res.is_ok() {
            self.clear_all_pending_splits();
            self.tlb_rollback_pending = false;
        }
        res
    }

    fn ensure_tlb_clean(&mut self) -> Result<(), NvStatus> {
        if !self.tlb_rollback_pending {
            return Ok(());
        }
        self.flush_tlb_checked()
    }

    fn ensure_ready(&mut self) -> Result<(), NvStatus> {
        self.ensure_tlb_clean()?;
        if self.pdb_detached || self.quarantine_unset_pending {
            return Err(status::INVALID_STATE);
        }
        Ok(())
    }
}

/// Where a 2 MiB PTE split ([`pde0_split::write_4k`]) gets its two TLB invalidates (`flush_gpu_tlb_completed`, which
/// needs `nv_rs_rmapi_lock`) in the caller's context.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitTlb {
    /// The caller holds `nv_rs_rmapi_lock`: every UVM ioctl (uvm_node.c takes it before the UVM lock).
    Locked,
    /// `.mmap` runs under `mmap_lock` with only the UVM lock (uvm_node.c lock order: rmapi, then UVM): the split
    /// only tries `nv_rs_rmapi_lock`, as `flush_gpu_tlb_trylock` does, and does not run without it.
    TryLock,
    /// The replayable-fault mapper runs inside `rmapi_node::service_replayable_faults`, which holds the engines'
    /// state that `flush_gpu_tlb` takes: no split.
    Unavailable,
}

impl SplitTlb {
    /// Acquires `nv_rs_rmapi_lock` if needed for a split invalidate; returns `Some(locked)` where
    /// `locked` tells [`Self::end`] whether this call took the lock, or `None` if unavailable.
    fn begin(self) -> Option<bool> {
        match self {
            Self::Locked => Some(false),
            Self::TryLock => (unsafe { nv_rs_rmapi_node_trylock() } != 0).then_some(true),
            Self::Unavailable => None,
        }
    }

    fn end(locked: bool) {
        if locked {
            unsafe { nv_rs_rmapi_node_unlock() };
        }
    }
}

/// PDE0 entry `slot` of directory `p0` of `tree`, as [`pde0_split`] writes it. Every write goes through
/// [`SysmemPageTree::write64`], which syncs the streaming-DMA page around the store (`nv_rs_uvm_write64_for_dev`).
struct Pde0Slot<'a> {
    tree: &'a mut SysmemPageTree,
    p0: usize,
    slot: u16,
    /// Only [`pde0_split::write_4k`] splits; `write_2m`, `unmap_4k` and `unmap_2m` never call `begin_split`.
    tlb: SplitTlb,
    /// `begin_split` took `nv_rs_rmapi_lock` ([`SplitTlb::TryLock`]).
    locked: bool,
    /// Every `write64` of this entry landed. A video-memory store that did not is not a mapping.
    landed: bool,
}

impl<'a> Pde0Slot<'a> {
    fn new(tree: &'a mut SysmemPageTree, p0: usize, slot: u16, tlb: SplitTlb) -> Self {
        Self {
            tree,
            p0,
            slot,
            tlb,
            locked: false,
            landed: true,
        }
    }

    /// Byte offset of the entry in its 4 KiB directory page: PDE0 entries are 16 bytes.
    fn offset(&self) -> u32 {
        u32::from(self.slot) * 16
    }
}

impl Pde0Entry for Pde0Slot<'_> {
    type Table = usize;

    fn v3(&self) -> bool {
        self.tree.v3
    }

    fn table(&self) -> Option<usize> {
        self.tree.find_child(self.p0, self.slot)
    }

    fn low(&self) -> Option<u64> {
        self.tree.read64(self.p0, self.offset())
    }

    fn unmapped(&self) -> [u64; 8] {
        self.tree
            .unmapped_record(self.p0, self.slot)
            .map_or([0; 8], |r| self.tree.unmapped.as_slice()[r].pages)
    }

    fn unmapped_known(&self) -> bool {
        !self.tree.unmapped_lost
    }

    fn set_unmapped(&mut self, index: u16) -> bool {
        let record = match self.tree.unmapped_record(self.p0, self.slot) {
            Some(r) => Some(r),
            None => match self.tree.unmapped.iter().position(|r| r.p0 == u32::MAX) {
                Some(free) => Some(free),
                None => self.tree.unmapped.push(UnmappedPages {
                    p0: u32::MAX,
                    slot: 0,
                    pages: [0; 8],
                }),
            },
        };
        let Some(record) = record else {
            self.tree.unmapped_lost = true;
            return false;
        };
        let r = &mut self.tree.unmapped.as_mut_slice()[record];
        r.p0 = self.p0 as u32;
        r.slot = self.slot;
        r.pages[usize::from(index / 64)] |= 1 << (index % 64);
        true
    }

    fn forget_unmapped(&mut self) {
        if let Some(record) = self.tree.unmapped_record(self.p0, self.slot) {
            let r = &mut self.tree.unmapped.as_mut_slice()[record];
            r.p0 = u32::MAX;
            r.pages = [0; 8];
        }
    }

    fn write_2m(&mut self, pte: u64) {
        let off = self.offset();
        self.landed &= self.tree.write64_batch(self.p0, off, &[pte, 0]);
    }

    fn alloc_table(&mut self) -> Option<usize> {
        // outside the tree until `write_pde` records it in the PDE0 directory's child array
        self.tree.alloc_page(4)
    }

    fn free_table(&mut self, table: usize) {
        // `write_4k` frees the table it allocated before anything else was allocated, and before `write_pde`
        self.tree.release_last_page(table);
    }

    fn write_pte(&mut self, table: usize, index: u16, pte: u64) {
        self.landed &= self.tree.write64(table, u32::from(index) * 8, pte);
    }

    fn clear(&mut self) {
        let off = self.offset();
        self.landed &= self.tree.zero64_batch(self.p0, off, 2);
    }

    fn write_pde(&mut self, table: usize) {
        // the PDE0 directory's child array has an entry for every slot and `alloc_page` keeps every index below
        // u32::MAX, so this records the table (uvm_mmu.c:1465); were it refused, the entry would point at a table
        // `find_child` does not see, so nothing is written
        if !mmu_v2::set_dir_child(self.tree.children_mut(self.p0), self.slot, table) {
            self.landed = false;
            return;
        }
        // the small half is laid out as a single PDE of the tree's format, in the table's aperture;
        // the low half is 0 (no 64 KiB table), or the big half of the dual PDE when the entry has
        // a 64 KiB table (`SysmemPageTree::attach_small_table`)
        let page = self.tree.pages.as_slice()[table];
        let pde = self.tree.pde(page.phys, page.vid());
        let off = self.offset();
        let linked = if self.tree.find_big_child(self.p0, self.slot).is_none() {
            self.tree.write64_batch(self.p0, off, &[0, pde])
        } else {
            self.tree.write64(self.p0, off + 8, pde)
        };
        self.landed &= linked;
        if !linked {
            self.tree.children_mut(self.p0)[usize::from(self.slot)] = 0;
        }
    }

    fn begin_split(&mut self) -> bool {
        let Some(locked) = self.tlb.begin() else {
            return false;
        };
        self.locked = locked;
        true
    }

    fn invalidate(&mut self) -> bool {
        // `begin_split` holds `nv_rs_rmapi_lock` for the split (taken by the caller, or tried here)
        self.tree.invalidate_for_split()
    }

    fn pending_invalidate(&self) -> bool {
        self.tree.pending_split_slot(self.p0, self.slot)
    }

    fn set_pending_invalidate(&mut self, pending: bool) {
        self.tree
            .set_pending_split_slot(self.p0, self.slot, pending);
    }

    fn end_split(&mut self) {
        let locked = self.locked;
        self.locked = false;
        SplitTlb::end(locked);
    }

    fn stores_ok(&self) -> bool {
        self.landed
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn ga10x_leaf(gpu_id: u32) -> bool {
    crate::gsp_route::ga10x_gpu(gpu_id)
}
#[cfg(nv_rs_edu_guest)]
fn ga10x_leaf(_gpu_id: u32) -> bool {
    false
}

#[cfg(not(nv_rs_edu_guest))]
fn v3_tables(gpu_id: u32) -> bool {
    crate::gsp_route::mmu_v3(gpu_id)
}
#[cfg(nv_rs_edu_guest)]
fn v3_tables(_gpu_id: u32) -> bool {
    false
}

static mut PAGE_TREES: KernelVec<SysmemPageTree> = KernelVec::new();
static mut PT_DMA_SCRATCH: [u64; 512] = [0; 512];
static mut PENDING_TREE_RETRY_CURSOR: usize = 0;
const PENDING_TREE_RETRY_BATCH: usize = 8;

/// Owner of a kept page tree or semaphore pool once its file is gone (`nv_rs_uvm_file_release`): no file has this
/// address, so nothing a later file does finds or reuses them.
const KEPT_OWNER: usize = usize::MAX;

#[cfg(nv_rs_edu_guest)]
fn gpu_dma_retained(_gpu_id: u32) -> bool {
    false
}

/// A tree that a mapping made for every GPU VA space of `owner` at once goes into, and its rollback comes out of: not a
/// kept one, which the GPU may still walk as it was kept (`TreeHold::takes_new_mappings`), and not one that lost its
/// video memory, which maps nothing more and would fail the mapping for the owner's other GPUs.
fn takes_owner_mappings(tree: &SysmemPageTree, owner: usize) -> bool {
    tree.active && tree.owner == owner && tree.hold.takes_new_mappings() && !tree.vid_lost
}

fn find_tree_mut(token: u64) -> Option<&'static mut SysmemPageTree> {
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    trees
        .iter_mut()
        .find(|t| t.active && t.token == token && t.hold.takes_new_mappings())
}

fn find_tree(token: u64) -> Option<&'static SysmemPageTree> {
    let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
    trees
        .iter()
        .find(|t| t.active && t.token == token && t.hold.takes_new_mappings())
}

fn find_tree_by_client_and_gpu_mut(
    client: u32,
    gpu_id: u32,
) -> Option<&'static mut SysmemPageTree> {
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    let matches_client = |tree: &SysmemPageTree| {
        tree.active && tree.hold.takes_new_mappings() && (tree.token >> 32) as u32 == client
    };
    if let Some(pos) = trees
        .iter()
        .position(|t| matches_client(t) && t.gpu_id == gpu_id)
    {
        return Some(&mut trees.as_mut_slice()[pos]);
    }
    trees.iter_mut().find(|t| matches_client(t))
}

/// Fetches DMA addresses for `out.len()` pages starting at `start_page`, adaptively halving
/// the batch size on `NO_MEMORY` (which `nv_rs_rmapi_os_page_dma_batch` returns if the
/// per-call scan budget is exhausted on a 512-page batch) and propagating exact `NvStatus`.
fn fetch_window_dmas(
    start_page: u64,
    out: &mut [u64],
    fetch: &mut impl FnMut(u64, &mut [u64]) -> u32,
) -> Result<(), NvStatus> {
    let mut done = 0usize;
    let mut chunk = out.len();
    while done < out.len() {
        let step = chunk.min(out.len() - done);
        let rc = fetch(start_page + done as u64, &mut out[done..done + step]);
        if rc == 0 {
            done += step;
        } else if rc == status::NO_MEMORY.0 && step > 1 {
            chunk = (step / 2).max(1);
        } else {
            return Err(NvStatus(rc));
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn map_external_sysmem_runs_into(
    tree: &mut SysmemPageTree,
    dma_buf: &mut [u64; 512],
    base: u64,
    length: u64,
    start_page: u64,
    prot: Protection,
    cached: bool,
    kind: u64,
    mut fetch_dma_batch: impl FnMut(u64, &mut [u64]) -> u32,
) -> Result<(), ExternalHostMapFailure> {
    if !length.is_multiple_of(PAGE_4K) {
        return Err(ExternalHostMapFailure {
            status: status::INVALID_ARGUMENT,
            stage: c"host-align",
            mapped_bytes: 0,
        });
    }
    let tpl = tree.sysmem_pte_template(prot, cached, kind);
    let tree_v3 = tree.v3;
    let no_mem = |mapped_bytes| ExternalHostMapFailure {
        status: status::NO_MEMORY,
        stage: c"host-pte",
        mapped_bytes,
    };
    let mut cur = 0u64;
    while cur < length {
        let va = base + cur;
        let remain_pages = (length - cur) / PAGE_4K;
        let page_in_pt = (va & (PAGE_2M - 1)) / PAGE_4K;
        let n = (512 - page_in_pt).min(remain_pages) as usize;
        let page = start_page + cur / PAGE_4K;
        if let Err(st) = fetch_window_dmas(page, &mut dma_buf[..n], &mut fetch_dma_batch) {
            return Err(ExternalHostMapFailure {
                status: st,
                stage: c"host-dma",
                mapped_bytes: cur,
            });
        }
        let Some((p0, i0)) = tree.pde0_alloc(va) else {
            return Err(no_mem(cur));
        };
        let mut small_pt = tree.find_child(p0, i0);
        let mut big_pt = tree.find_big_child(p0, i0);
        if n == 512
            && small_pt.is_none()
            && big_pt.is_none()
            && mmu_v2::is_2m_contiguous_sysmem(dma_buf)
        {
            let pte_2m = mmu_v2::sysmem_pte_from_template(tpl, dma_buf[0], tree_v3);
            // the new 2 MiB PTE maps every page, so a record of unmapped pages goes ([`pde0_split::write_2m`])
            let mut entry = Pde0Slot::new(tree, p0, i0, SplitTlb::Unavailable);
            if pde0_split::write_2m(&mut entry, pte_2m) == Write2m::Written {
                if !entry.landed {
                    return Err(no_mem(cur));
                }
                cur += PAGE_2M;
                continue;
            }
        }
        // 4 KiB and 64 KiB PTEs go into the window's tables directly: a valid 2 MiB PTE is split first and an earlier
        // split's unconfirmed invalidate completed, as `pde0_split::write_4k` does (the map ioctl holds
        // `nv_rs_rmapi_lock`)
        if tree.split_2m(p0, i0, SplitTlb::Locked).is_none()
            || !tree.settle_pending_split(p0, i0, SplitTlb::Locked)
        {
            return Err(no_mem(cur));
        }
        small_pt = tree.find_child(p0, i0);
        // Only a pure 64 KiB-aligned, all-64 KiB-contiguous window without an existing small table
        // may draw from `RESERVED_BIG_LEAF_LEVEL` (guaranteeing every window consumes at most its
        // own 1-leaf reservation so a mixed window's optional 64 KiB prefix cannot starve a later
        // pure 64 KiB window under OOM).
        let mut allow_reserved_big = small_pt.is_none()
            && (page_in_pt & 0xf) == 0
            && (n & 0xf) == 0
            && (0..n)
                .step_by(16)
                .all(|off| mmu_v2::is_64k_contiguous_sysmem(&dma_buf[..n], off));
        let mut k = 0usize;
        let mut batch_start: Option<usize> = None;
        while k < n {
            let cur_ip = (page_in_pt as usize) + k;
            let chunk_va = va + (k as u64) * PAGE_4K;
            let can_64k = (cur_ip & 0xf) == 0
                && k + 16 <= n
                && mmu_v2::is_64k_contiguous_sysmem(&dma_buf[..n], k)
                && small_pt.is_none_or(|sp| tree.small_chunk_empty(sp, cur_ip as u32));
            if can_64k {
                let big_idx = (cur_ip >> 4) as u32;
                let pte_64k = mmu_v2::sysmem_pte_from_template(tpl, dma_buf[k], tree_v3);
                let promoted = if let Some(bp) = big_pt {
                    if !tree.write64(bp, big_idx * 8, pte_64k) {
                        return Err(no_mem(cur + (k as u64) * PAGE_4K));
                    }
                    true
                } else if let Some(bp) =
                    tree.alloc_big_child_with_pte(p0, i0, big_idx, pte_64k, allow_reserved_big)
                {
                    big_pt = Some(bp);
                    true
                } else {
                    // Any fallback in this window may consume its single big-leaf reservation
                    // via `attach_small_table`; never draw a second reserved big-leaf page.
                    allow_reserved_big = false;
                    false
                };
                if promoted {
                    if !flush_small_batch(
                        tree,
                        small_pt,
                        page_in_pt as usize,
                        dma_buf,
                        &mut batch_start,
                        k,
                    ) {
                        return Err(no_mem(cur + ((k + 16) as u64) * PAGE_4K));
                    }
                    k += 16;
                    continue;
                }
            }
            let sp = match small_pt {
                Some(sp) => sp,
                None => {
                    allow_reserved_big = false;
                    let Some(sp) = tree.attach_small_table(p0, i0) else {
                        return Err(no_mem(cur + (k as u64) * PAGE_4K));
                    };
                    small_pt = Some(sp);
                    sp
                }
            };
            if let Some(bp) = big_pt {
                let big_idx = (cur_ip >> 4) as u32;
                let Some(pte_64k) = tree.read64(bp, big_idx * 8) else {
                    return Err(no_mem(cur + (k as u64) * PAGE_4K));
                };
                if (pte_64k & mmu_v2::PTE_VALID_TRUE) != 0 {
                    if !flush_small_batch(
                        tree,
                        small_pt,
                        page_in_pt as usize,
                        dma_buf,
                        &mut batch_start,
                        k,
                    ) {
                        return Err(no_mem(cur + (k as u64) * PAGE_4K));
                    }
                    if !tree.split_64k_if_valid(p0, i0, chunk_va, sp, false, SplitTlb::Locked) {
                        return Err(ExternalHostMapFailure {
                            status: nv_rs_core::rmapi::status::TIMEOUT,
                            stage: c"host-pte",
                            mapped_bytes: cur + (k as u64) * PAGE_4K,
                        });
                    }
                }
            }
            let count = (16 - (cur_ip & 0xf)).min(n - k);
            for j in 0..count {
                dma_buf[k + j] = mmu_v2::sysmem_pte_from_template(tpl, dma_buf[k + j], tree_v3);
            }
            if batch_start.is_none() {
                batch_start = Some(k);
            }
            k += count;
        }
        if !flush_small_batch(
            tree,
            small_pt,
            page_in_pt as usize,
            dma_buf,
            &mut batch_start,
            n,
        ) {
            return Err(no_mem(cur + (n as u64) * PAGE_4K));
        }
        cur += (n as u64) * PAGE_4K;
    }
    Ok(())
}

fn flush_small_batch(
    tree: &mut SysmemPageTree,
    small_pt: Option<usize>,
    page_in_pt: usize,
    dma_buf: &[u64; 512],
    batch_start: &mut Option<usize>,
    end: usize,
) -> bool {
    if let (Some(start), Some(sp)) = (batch_start.take(), small_pt) {
        return tree.write64_batch(sp, ((page_in_pt + start) as u32) * 8, &dma_buf[start..end]);
    }
    true
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn map_external_sysmem_runs(
    tree: &mut SysmemPageTree,
    base: u64,
    length: u64,
    start_page: u64,
    gpu_id: u32,
    token: u64,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> Result<(), ExternalHostMapFailure> {
    let dma_buf = unsafe { &mut *ptr::addr_of_mut!(PT_DMA_SCRATCH) };
    map_external_sysmem_runs_into(
        tree,
        dma_buf,
        base,
        length,
        start_page,
        prot,
        cached,
        kind,
        |page, out| unsafe {
            nv_rs_rmapi_os_page_dma_batch(gpu_id, token, page, out.len() as u64, out.as_mut_ptr())
        },
    )
}

/// UVM peer mapping into a GA10x pair's BAR1 window: system-memory-aperture PTEs to the owner's BAR1 bus address,
/// uncached, without atomics (PCIe), pitch kind; 2 MiB PTEs where the VA, the bus address and the length allow (as
/// nvdriver's own video-memory path and NVIDIA's UVM for external memory), 4 KiB at the edges. With 4 KiB tables for
/// 20 GiB of peer memory the V100's stores into it ran at a quarter of the speed.
/// Maps a contiguous peer BAR1 span into `tree`. On error returns `(written_bytes, status)` so
/// the caller can unmap any published prefix through checked rollback and TLB invalidation.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn map_peer_bar1(
    tree: &mut SysmemPageTree,
    base: u64,
    bus: u64,
    length: u64,
    prot: Protection,
) -> Result<(), (u64, NvStatus)> {
    let p = if matches!(prot, Protection::ReadWriteAtomic) {
        Protection::ReadWrite
    } else {
        prot
    };
    let mut cur = 0u64;
    while cur < length {
        if (base + cur) & (PAGE_2M - 1) == 0
            && (bus + cur) & (PAGE_2M - 1) == 0
            && length - cur >= PAGE_2M
        {
            // Peer BAR1 is PCIe MMIO: use SYSTEM_NON_COHERENT_MEMORY (aperture=3) so SM reads
            // do not issue coherent snoops that stall/return 0xFFFFFFFF (#522).
            let pte = mmu_v2::make_pte_sys_non_coherent_4k_kind(
                bus + cur,
                p,
                false,
                mmu_v2::PTE_KIND_PITCH,
            );
            match tree.write_pte_2m(base + cur, pte) {
                HugeMapResult::Mapped => {
                    cur += PAGE_2M;
                    continue;
                }
                HugeMapResult::NoMemory => return Err((cur, status::NO_MEMORY)),
                HugeMapResult::HasSubtable => {}
            }
        }
        let pte =
            mmu_v2::make_pte_sys_non_coherent_4k_kind(bus + cur, p, false, mmu_v2::PTE_KIND_PITCH);
        if !tree.write_pte_4k(base + cur, pte) {
            return Err((cur, status::NO_MEMORY));
        }
        cur += PAGE_4K;
    }
    Ok(())
}

/// Maps all 4 KiB pages of the 3 global GR circular buffers into `tree`.
/// On OOM, unmaps every page mapped during this attempt and returns `false` so
/// the caller can fail the bind while leaving `tree.globals_mapped = false` for retry.
#[inline(never)]
fn map_global_ctx_buffers(tree: &mut SysmemPageTree, globals: &[(u64, u64, u64); 3]) -> bool {
    for (buf_idx, &(va, phys, size)) in globals.iter().enumerate() {
        if va != 0 && phys != 0 && size != 0 {
            let pages = size / PAGE_4K;
            for i in 0..pages {
                if !tree.map_page_4k(
                    va + i * PAGE_4K,
                    phys + i * PAGE_4K,
                    true,
                    Protection::ReadWriteAtomic,
                    true,
                ) {
                    for j in 0..i {
                        tree.unmap_page_4k(va + j * PAGE_4K);
                    }
                    for &(prev_va, prev_phys, prev_size) in &globals[..buf_idx] {
                        if prev_va != 0 && prev_phys != 0 && prev_size != 0 {
                            for j in 0..(prev_size / PAGE_4K) {
                                tree.unmap_page_4k(prev_va + j * PAGE_4K);
                            }
                        }
                    }
                    return false;
                }
            }
        }
    }
    true
}

fn alloc_tree(
    token: u64,
    gpu_id: u32,
) -> Result<nv_rs_core::uvm::va_space::CreatedGpuVaSpace, NvStatus> {
    let client = (token >> 32) as u32;
    let handle = token as u32;
    let rm_space_id = unsafe { rmapi_node::uvm_rm_space_id(client, handle) };
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    if let Some(tree) = trees.iter_mut().find(|t| t.active && t.token == token) {
        if tree.hold.takes_new_mappings() {
            return Ok(nv_rs_core::uvm::va_space::CreatedGpuVaSpace::Borrowed);
        }
        let pools = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        retry_tree_removal(tree, pools)?;
    }
    let pos = if let Some(pos) = trees.iter().position(|t| !t.active) {
        pos
    } else {
        unsafe { trees.push_with(|dst| SysmemPageTree::init_empty(dst)) }.ok_or(status::NO_MEMORY)?
    };
    trees.as_mut_slice()[pos]
        .init(token, gpu_id, rm_space_id)
        .then_some(nv_rs_core::uvm::va_space::CreatedGpuVaSpace::New(token))
        .ok_or(status::NO_MEMORY)
}

/// Whether RM still holds the root (`sysmem`: in system memory) as the page directory of a handle of space `id` or
/// of a channel on `gpu`.
fn rm_root_in_use(id: u64, gpu: u32, root: u64, sysmem: bool) -> bool {
    unsafe { rmapi_node::uvm_root_in_use(id, gpu, root, sysmem) }
}

fn retry_tree_removal(
    tree: &mut SysmemPageTree,
    pools: &mut SemaphorePoolTable,
) -> Result<(), NvStatus> {
    let gsp_backed = tree.gsp_backed;
    tree.retry_failed_removal(
        pools,
        |token| {
            let client = (token >> 32) as u32;
            let handle = token as u32;
            unsafe {
                let id = rmapi_node::uvm_rm_space_id(client, handle);
                let root = rmapi_node::vaspace_page_directory(client, handle);
                (root.is_some() || (id != 0 && gsp_backed)).then_some((id, root))
            }
        },
        |token| unsafe {
            rmapi_node::set_vaspace_page_directory(
                (token >> 32) as u32,
                token as u32,
                None,
                gsp_backed,
            )
        },
        rm_root_in_use,
        invalidate_semaphore_tlb,
    )
}

#[derive(Clone, Copy)]
struct SemaphoreMapping {
    pool: usize,
    ptes_cleared: bool,
}

struct SemPool {
    owner: usize,
    base: u64,
    tree_refs: usize,
    pages: KernelVec<*mut c_void>,
}

impl SemPool {
    const fn empty() -> Self {
        Self {
            owner: 0,
            base: 0,
            tree_refs: 0,
            pages: KernelVec::new(),
        }
    }

    fn free_pages(&mut self) {
        for &cpu in self.pages.iter() {
            unsafe { nv_rs_uvm_free_pt_page(cpu) };
        }
        self.pages.clear_and_free();
        self.owner = 0;
    }

    fn free_if_unmapped(&mut self) {
        if self.owner == KEPT_OWNER && self.tree_refs == 0 {
            self.free_pages();
        }
    }
}

struct SemaphorePoolTable {
    pools: KernelVec<SemPool>,
}

impl SemaphorePoolTable {
    const fn new() -> Self {
        Self {
            pools: KernelVec::new(),
        }
    }

    fn find_pool(&self, owner: usize, base: u64) -> Option<usize> {
        self.pools
            .iter()
            .position(|p| !p.pages.is_empty() && p.owner == owner && p.base == base)
    }

    fn alloc(&mut self, owner: usize, base: u64, length: u64) -> NvStatus {
        let count = (length / PAGE_4K) as usize;
        if count == 0 || count > u32::MAX as usize {
            return status::INVALID_ARGUMENT;
        }
        let Some(index) = self
            .pools
            .iter()
            .position(|p| p.pages.is_empty())
            .or_else(|| self.pools.push(SemPool::empty()))
        else {
            return status::NO_MEMORY;
        };
        let pool = &mut self.pools.as_mut_slice()[index];
        if !pool.pages.reserve(count) {
            return status::NO_MEMORY;
        }
        for _ in 0..count {
            let mut phys = 0u64;
            let mut cpu = ptr::null_mut();
            if unsafe { nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu) } != 0 {
                pool.free_pages();
                return status::NO_MEMORY;
            }
            let _ = pool.pages.push(cpu);
        }
        pool.owner = owner;
        pool.base = base;
        status::OK
    }

    fn release_pool(
        &mut self,
        index: usize,
        trees: &mut [SysmemPageTree],
        invalidate: impl Fn(u32, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        let owner = self.pools.as_slice()[index].owner;
        let mut result = Ok(());
        for tree in trees
            .iter_mut()
            .filter(|tree| tree.active && tree.owner == owner)
        {
            let unmap = match tree.hold {
                TreeHold::PendingInvalidation if tree.semaphore_mapping_index(index).is_some() => {
                    tree.retry_detached_invalidation(self, &invalidate)
                }
                _ => tree.unmap_semaphore_pool(
                    index,
                    &mut self.pools.as_mut_slice()[index],
                    &invalidate,
                ),
            };
            if let Err(error) = unmap {
                result = Err(error);
            }
        }
        result?;
        let pool = &mut self.pools.as_mut_slice()[index];
        pool.owner = KEPT_OWNER;
        pool.free_if_unmapped();
        Ok(())
    }

    fn release_file_pools(&mut self, owner: usize) {
        for pool in self.pools.iter_mut().filter(|pool| pool.owner == owner) {
            pool.owner = KEPT_OWNER;
            pool.free_if_unmapped();
        }
    }
}

fn invalidate_semaphore_tlb(gpu_id: u32, root_phys: u64) -> Result<(), NvStatus> {
    unsafe { rmapi_node::flush_gpu_tlb_checked(gpu_id, root_phys) }
}

static mut SEM_POOLS: SemaphorePoolTable = SemaphorePoolTable::new();
static mut CURRENT_MMAP_VMA: *mut c_void = ptr::null_mut();
static mut CURRENT_UVM_FILE: usize = 0;

/// Writes up to `count` contiguous 4 KiB VRAM (local or peer) PTEs within a single 2 MiB PDE0
/// window using 64-entry DMA-batched `write64_batch` calls. Returns the exact number of 4 KiB
/// pages published (for rollback accounting on failure).
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn map_vram_4k_run(
    tree: &mut SysmemPageTree,
    va: u64,
    phys: u64,
    count: usize,
    is_peer_vram: bool,
    pid: u8,
    prot: Protection,
    cached: bool,
    kind: u64,
) -> usize {
    if count == 0 || !tree.active {
        return 0;
    }
    let start_ip = usize::from(tree.indices(va).4);
    let count = count.min(512 - start_ip);
    let mut buf = mem::MaybeUninit::<[u64; 64]>::uninit();
    let base_ptr = buf.as_mut_ptr().cast::<u64>();
    let mut done = 0usize;
    while done < count {
        let n = (count - done).min(64);
        for i in 0..n {
            let p = phys + ((done + i) as u64) * PAGE_4K;
            let raw = if is_peer_vram {
                mmu_v2::make_pte_peer_4k_kind(p, pid, prot, cached, kind)
            } else {
                mmu_v2::make_pte_4k_kind(p, true, prot, cached, kind)
            };
            #[cfg(not(nv_rs_edu_guest))]
            let pte = if tree.ga10x_leaf {
                crate::gsp_route::ga10x_kind(raw, tree.v3)
            } else {
                raw
            };
            #[cfg(nv_rs_edu_guest)]
            let pte = raw;
            unsafe { ptr::write(base_ptr.add(i), pte) };
        }
        let vals = unsafe { slice::from_raw_parts(base_ptr.cast_const(), n) };
        if !tree.write_pte_4k_batch_converted(va + (done as u64) * PAGE_4K, vals) {
            return done;
        }
        done += n;
    }
    done
}

/// Runs the final checked TLB invalidate for an external mapping, or rolls back
/// `[base, base + mapped_bytes)` with a checked rollback invalidate on any failure.
/// If the rollback invalidate also fails, marks `tree.tlb_rollback_pending` so
/// further GPU access is blocked until a checked invalidate completes.
fn finish_or_rollback_external_map_with(
    tree: &mut SysmemPageTree,
    base: u64,
    mapped_bytes: u64,
    map_err: Option<NvStatus>,
    mut flush: impl FnMut(&mut SysmemPageTree) -> Result<(), NvStatus>,
) -> NvStatus {
    let err = match map_err {
        Some(st) => st,
        None => match flush(tree) {
            Ok(()) => return status::OK,
            Err(st) => st,
        },
    };
    if mapped_bytes > 0 {
        let unmapped = tree.unmap_range(base, mapped_bytes);
        if flush(tree).is_err() || !unmapped {
            tree.tlb_rollback_pending = true;
        }
    }
    err
}

fn finish_or_rollback_external_map(
    tree: &mut SysmemPageTree,
    base: u64,
    mapped_bytes: u64,
    map_err: Option<NvStatus>,
) -> NvStatus {
    finish_or_rollback_external_map_with(tree, base, mapped_bytes, map_err, |t| {
        t.flush_tlb_checked()
    })
}

fn valid(file: *mut UvmFile) -> bool {
    !file.is_null() && (file as usize).is_multiple_of(mem::align_of::<UvmFile>())
}

/// Per-ioctl output shared with the C logging adapter. Stage is a static C string.
#[repr(C)]
#[derive(Default)]
pub struct ExternalMapDiagnostic {
    stage: *const c_char,
    gpu_minor: i32,
    mapped_bytes: u64,
}

/// Ownership and backing bounds for one external allocation. `map_external` and the
/// preflight before an overlapping map is removed both use this, so a rejected
/// object cannot drop the mapping that already covers the VA.
fn external_object_bounds(
    memory: &RmUserObject,
    length: u64,
    offset: u64,
) -> Result<rmapi_node::ExternalMemory, NvStatus> {
    let st = unsafe {
        rmapi_node::uvm_may_use_rm_object(memory.control_fd, memory.client, memory.object)
    };
    if st != status::OK {
        return Err(st);
    }
    let Some(backing) = (unsafe { rmapi_node::lookup_memory(memory.client, memory.object) }) else {
        return Err(status::INVALID_ARGUMENT);
    };
    if offset.checked_add(length).is_none_or(|end| end > backing.size) {
        return Err(status::INVALID_ARGUMENT);
    }
    Ok(backing)
}

/// Kernel UVM backend bridging `va_space::KernelFile` to the 5-level GV100 sysmem page tree
/// and the RM API node.
#[derive(Default)]
struct KernelUvmBackend {
    diagnostic: ExternalMapDiagnostic,
    releasing_file: bool,
}

impl KernelUvmBackend {
    fn record_split_prep_err(&mut self, err: SplitPrepErr) -> NvStatus {
        let (stage, st) = match err {
            SplitPrepErr::NoMemory => (c"split-pte".as_ptr(), status::NO_MEMORY),
            SplitPrepErr::TlbTimeout => (c"split-tlb".as_ptr(), nv_rs_core::rmapi::status::TIMEOUT),
        };
        self.diagnostic = ExternalMapDiagnostic {
            stage,
            gpu_minor: -1,
            mapped_bytes: 0,
        };
        st
    }

    fn finish_prepare_step(
        &mut self,
        tree: &mut SysmemPageTree,
        prep: Result<(), SplitPrepErr>,
        changed: bool,
    ) -> NvStatus {
        if matches!(prep, Err(SplitPrepErr::TlbTimeout)) {
            tree.tlb_rollback_pending = true;
        }
        let mut flush_err = None;
        let need_flush = changed
            || (prep.is_ok() && (tree.tlb_rollback_pending || tree.has_any_pending_split()));
        if need_flush && let Err(st) = tree.flush_prepare_tlb_checked() {
            tree.tlb_rollback_pending = true;
            flush_err = Some(st);
        }
        if let Err(err) = prep {
            return self.record_split_prep_err(err);
        }
        if let Some(st) = flush_err {
            self.diagnostic = ExternalMapDiagnostic {
                stage: c"split-tlb".as_ptr(),
                gpu_minor: -1,
                mapped_bytes: 0,
            };
            return st;
        }
        status::OK
    }

    fn lookup_replacement_mem(
        memory: &RmUserObject,
        base: u64,
        length: u64,
        offset: u64,
    ) -> Option<(bool, u32, u64)> {
        if (base & (PAGE_4K - 1)) != 0
            || (offset & (PAGE_4K - 1)) != 0
            || (length & (PAGE_4K - 1)) != 0
        {
            return None;
        }
        let backing = external_object_bounds(memory, length, offset).ok()?;
        Some((backing.is_video, backing.gpu, backing.address))
    }

    /// Inspection-only sysmem DMA lookup for replacement preflight: reads already-mapped DMA
    /// addresses without creating, charging, or publishing any new DMA mapping.
    fn peek_page_dma_batch(gpu_id: u32, token: u64, start_page: u64, out: &mut [u64]) -> u32 {
        #[cfg(test)]
        if let Some(rc) = tests::run_peek_dma_hook(gpu_id, token, start_page, out) {
            return rc;
        }
        unsafe {
            nv_rs_rmapi_os_page_dma_peek_batch(
                gpu_id,
                token,
                start_page,
                out.len() as u64,
                out.as_mut_ptr(),
            )
        }
    }

    fn replacement_window_uses_2m(
        tree_gpu_id: u32,
        memory: &RmUserObject,
        mem: (bool, u32, u64),
        win_off: u64,
        video_cursor: &mut Option<Result<nv_rs_core::rmapi::memory::VideoRangeCursor, NvStatus>>,
    ) -> bool {
        let (is_video, mem_gpu_id, token_or_vram) = mem;
        if is_video {
            #[cfg(nv_rs_edu_guest)]
            {
                let _ = (memory, mem_gpu_id, video_cursor);
                return false;
            }
            #[cfg(not(nv_rs_edu_guest))]
            {
                let cursor = video_cursor.get_or_insert_with(|| unsafe {
                    rmapi_node::video_range_cursor(memory.client, memory.object)
                });
                let Ok(cursor) = cursor.as_mut() else {
                    return false;
                };
                let is_peer_vram = tree_gpu_id != 0 && mem_gpu_id != tree_gpu_id;
                let mut single_aligned_2m = false;
                let mut seg_count = 0u32;
                let visit_res = unsafe {
                    rmapi_node::visit_video_range_cursor(
                        cursor,
                        win_off,
                        PAGE_2M,
                        |cur, seg_phys, seg_len| {
                            seg_count = seg_count.saturating_add(1);
                            if seg_count == 1
                                && cur == 0
                                && seg_len == PAGE_2M
                                && (seg_phys & (PAGE_2M - 1)) == 0
                            {
                                let bar1_ok = if is_peer_vram {
                                    crate::gsp_route::ga10x_peer_bar1(
                                        tree_gpu_id,
                                        mem_gpu_id,
                                        seg_phys,
                                        seg_len,
                                    )
                                    .is_none_or(|bus| (bus & (PAGE_2M - 1)) == 0)
                                } else {
                                    true
                                };
                                single_aligned_2m = bar1_ok;
                            }
                            Ok(())
                        },
                    )
                };
                visit_res.is_ok() && seg_count == 1 && single_aligned_2m
            }
        } else {
            let start_page = win_off / PAGE_4K;
            let dma_buf = unsafe { &mut *ptr::addr_of_mut!(PT_DMA_SCRATCH) };
            Self::peek_page_dma_batch(tree_gpu_id, token_or_vram, start_page, dma_buf) == 0
                && mmu_v2::is_2m_contiguous_sysmem(dma_buf)
        }
    }

    /// Returns `true` when every 64 KiB chunk of `[win_off, win_off + win_len)` in `mem` is
    /// already-known, 64 KiB-aligned, contiguous sysmem DMA so `map_external` is guaranteed to
    /// install big PTEs in the existing `big_pt` without touching a 4 KiB small table.
    fn replacement_window_uses_64k(
        tree_gpu_id: u32,
        mem: (bool, u32, u64),
        win_off: u64,
        win_len: u64,
    ) -> bool {
        let (is_video, _, token_or_vram) = mem;
        if is_video || win_len == 0 || (win_len & (PAGE_64K - 1)) != 0 || win_len > PAGE_2M {
            return false;
        }
        let pages = (win_len / PAGE_4K) as usize;
        let start_page = win_off / PAGE_4K;
        let dma_buf = unsafe { &mut *ptr::addr_of_mut!(PT_DMA_SCRATCH) };
        Self::peek_page_dma_batch(tree_gpu_id, token_or_vram, start_page, &mut dma_buf[..pages])
            == 0
            && (0..pages)
                .step_by(16)
                .all(|k| mmu_v2::is_64k_contiguous_sysmem(&dma_buf[..pages], k))
    }
}

impl Backend for KernelUvmBackend {
    fn retain_gpu(
        &mut self,
        uuid: &[u8; 16],
        rm: &RmUserObject,
    ) -> Result<Result<GpuProperties, NvStatus>, Unavailable> {
        if rm.control_fd >= 0 && rm.client != 0 && rm.object != 0 {
            let st =
                unsafe { rmapi_node::uvm_may_use_rm_object(rm.control_fd, rm.client, rm.object) };
            if st != status::OK {
                return Ok(Err(st));
            }
        }
        let Some((minor, _)) = (unsafe { rmapi_node::lookup_gpu_by_uuid(uuid) }) else {
            return Ok(Err(NvStatus(0x12))); // NV_ERR_GPU_UUID_NOT_FOUND
        };
        let arch = unsafe { rmapi_node::gpu_arch_of_minor(minor) };
        let implementation = unsafe { rmapi_node::gpu_impl_of_minor(minor) };
        Ok(Ok(GpuProperties::for_arch_impl(
            minor,
            *uuid,
            arch,
            implementation,
        )))
    }

    fn release_gpu(&mut self, _gpu: u8) -> Result<(), Unavailable> {
        Ok(())
    }

    fn create_gpu_va_space(
        &mut self,
        gpu: u8,
        rm: &RmUserObject,
    ) -> Result<Result<nv_rs_core::uvm::va_space::CreatedGpuVaSpace, NvStatus>, Unavailable> {
        let st = unsafe { rmapi_node::uvm_may_use_rm_object(rm.control_fd, rm.client, rm.object) };
        if st != status::OK {
            return Ok(Err(st));
        }
        let token = (u64::from(rm.client) << 32) | u64::from(rm.object);
        let gpu_id = unsafe { rmapi_node::gpu_id_of_minor(gpu) }.unwrap_or(0);
        // The RM VA space must be on this GPU (stock OTHER_DEVICE_FOUND)
        let st = unsafe { rmapi_node::uvm_space_on_gpu(rm.client, rm.object, gpu_id) };
        if st != status::OK {
            return Ok(Err(st));
        }
        Ok(alloc_tree(token, gpu_id))
    }

    fn set_page_directory(&mut self, gpu_va_space: u64) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if let Err(st) = tree.ensure_tlb_clean() {
            return Ok(st);
        }
        if tree.root_phys == 0 {
            return Ok(status::INVALID_STATE);
        }
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        let st = unsafe {
            rmapi_node::set_vaspace_page_directory_full(
                client,
                handle,
                Some(tree.root_phys),
                512,
                !tree.root_vid(),
            )
        };
        if st == status::OK {
            tree.pdb_detached = false;
            tree.quarantine_unset_pending = false;
        }
        Ok(st)
    }

    fn destroy_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        let client = (gpu_va_space >> 32) as u32;
        let handle = gpu_va_space as u32;
        let tree = find_tree_mut(gpu_va_space);
        let gsp_backed = tree.as_ref().is_some_and(|tree| tree.gsp_backed);
        let st =
            unsafe { rmapi_node::set_vaspace_page_directory(client, handle, None, gsp_backed) };
        if let Some(tree) = tree {
            let pools = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
            tree.finish_va_space_removal(
                st,
                pools,
                rm_root_in_use,
                invalidate_semaphore_tlb,
            );
            #[cfg(not(feature = "host"))]
            if tree.removal_pending() {
                crate::uvm_interface_ffi::queue_backing_reclaim();
            }
        }
        Ok(())
    }

    fn hold_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        // A channel with an unconfirmed stop may still reach this tree's semaphore pools.
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            if tree.hold == TreeHold::Normal {
                tree.hold = TreeHold::Unstopped;
            }
        }
        Ok(())
    }

    fn keep_gpu_va_space(&mut self, gpu_va_space: u64) -> Result<(), Unavailable> {
        // A channel in it was not confirmed stopped, so the GPU may still walk this tree and reach what it maps: no
        // UNSET, unmap or free, as for a failed UNSET above. Token 0 (no RM client handle is 0) keeps any later
        // lookup or `alloc_tree` from finding it again; `Kept` prevents changes to its mappings.
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            tree.token = 0;
            tree.hold = TreeHold::Kept;
            tree.quarantine_unset_pending = false;
        }
        Ok(())
    }

    fn external_map_table_full(&mut self, gpu: u8) {
        self.diagnostic = ExternalMapDiagnostic {
            stage: c"map-table".as_ptr(),
            gpu_minor: i32::from(gpu),
            mapped_bytes: 0,
        };
    }

    fn external_alloc_bounds(
        &mut self,
        _gpu_va_space: u64,
        memory: &RmUserObject,
        length: u64,
        offset: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(match external_object_bounds(memory, length, offset) {
            Ok(_) => status::OK,
            Err(st) => st,
        })
    }

    fn external_alloc_access(
        &mut self,
        _gpu_va_space: u64,
        memory: &RmUserObject,
        length: u64,
        offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<NvStatus, Unavailable> {
        let backing = match external_object_bounds(memory, length, offset) {
            Ok(info) => info,
            Err(st) => return Ok(st),
        };
        Ok(
            match mmu_v2::external_mapping_attributes(
                attributes.mapping_type,
                attributes.caching_type,
                backing.device_read_only,
                backing.gpu_cacheable,
            ) {
                Ok(_) => status::OK,
                Err(st) => st,
            },
        )
    }

    fn map_external(
        &mut self,
        gpu_va_space: u64,
        memory: &RmUserObject,
        base: u64,
        length: u64,
        offset: u64,
        attributes: &MappingAttributes,
    ) -> Result<NvStatus, Unavailable> {
        let backing = match external_object_bounds(memory, length, offset) {
            Ok(info) => info,
            Err(st) => return Ok(st),
        };
        let is_video = backing.is_video;
        let mem_gpu_id = backing.gpu;
        let token_or_vram = backing.address;
        let obj_pte_kind = backing.pte_kind;
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if let Err(st) = tree.ensure_ready() {
            return Ok(st);
        }
        let is_peer_vram = is_video && tree.gpu_id != 0 && mem_gpu_id != tree.gpu_id;
        let (mut prot, mut cached) = match mmu_v2::external_mapping_attributes(
            attributes.mapping_type,
            attributes.caching_type,
            backing.device_read_only,
            backing.gpu_cacheable && !is_peer_vram,
        ) {
            Ok(attrs) => attrs,
            Err(st) => return Ok(st),
        };
        if is_peer_vram {
            // Peer VRAM (`NV_MMU_VER2_PTE_APERTURE_PEER_MEMORY`): always uncached in local L2 (`VOL=1`),
            // even if the caller passes `caching_type=2` (`ForceCached`).
            // Preserve `ReadWriteAtomic` (`ATOMIC_DISABLE=0`) over NVLink 2.0 peers (`uvm_volta_mmu.c:178-251`),
            // and downgrade to `ReadWrite` (`ATOMIC_DISABLE=1`) only for PCIe P2P peers.
            cached = false;
            let has_nvlink = unsafe {
                rmapi_node::nvlink_link_count(tree.gpu_id, mem_gpu_id) > 0
                    && rmapi_node::nvlink_link_count(mem_gpu_id, tree.gpu_id) > 0
            };
            prot = mmu_v2::peer_protection(prot, has_nvlink);
        }
        let kind = if is_peer_vram {
            mmu_v2::PTE_KIND_PITCH
        } else if attributes.format_type == 1 {
            mmu_v2::PTE_KIND_GENERIC_16BX2
        } else {
            u64::from(obj_pte_kind)
        };
        if is_video {
            if (base & (PAGE_4K - 1)) != 0
                || (offset & (PAGE_4K - 1)) != 0
                || (length & (PAGE_4K - 1)) != 0
            {
                return Ok(status::INVALID_ARGUMENT);
            }
            let mut peer_id: Option<u8> = None;
            // Preflight all segments before writing any PTE: reject unaligned segments and
            // resolve non-BAR1 peer-ID eligibility up front so a failing later segment cannot
            // leave an earlier BAR1/P2P prefix mapped on this GPU.
            let preflight = unsafe {
                rmapi_node::visit_video_range(
                    memory.client,
                    memory.object,
                    offset,
                    length,
                    |cur, seg_phys, seg_len| {
                        if (cur & (PAGE_4K - 1)) != 0
                            || (seg_phys & (PAGE_4K - 1)) != 0
                            || (seg_len & (PAGE_4K - 1)) != 0
                        {
                            return Err(status::INVALID_ARGUMENT);
                        }
                        if is_peer_vram {
                            #[cfg(not(nv_rs_edu_guest))]
                            if crate::gsp_route::ga10x_peer_bar1(
                                tree.gpu_id,
                                mem_gpu_id,
                                seg_phys,
                                seg_len,
                            )
                            .is_some()
                            {
                                return Ok(());
                            }
                            if peer_id.is_none() {
                                let Some(pid) =
                                    rmapi_node::ensure_p2p_peer_id(tree.gpu_id, mem_gpu_id)
                                else {
                                    return Err(status::INVALID_STATE);
                                };
                                peer_id = Some(pid);
                            }
                        }
                        Ok(())
                    },
                )
            };
            if let Err(st) = preflight {
                return Ok(st);
            }
            let mut mapped_bytes = 0u64;
            let map_res = unsafe {
                rmapi_node::visit_video_range(
                    memory.client,
                    memory.object,
                    offset,
                    length,
                    |cur, seg_phys, seg_len| {
                        // a peer pair with a GA10x GPU: the owner's video memory through its BAR1 window,
                        // system-memory PTEs (uncached, no atomics, pitch): a PCIe write to the peer's BAR; no mailbox
                        #[cfg(not(nv_rs_edu_guest))]
                        if is_peer_vram {
                            if let Some(bus) = crate::gsp_route::ga10x_peer_bar1(
                                tree.gpu_id,
                                mem_gpu_id,
                                seg_phys,
                                seg_len,
                            ) {
                                match map_peer_bar1(tree, base + cur, bus, seg_len, prot) {
                                    Ok(()) => {
                                        mapped_bytes = mapped_bytes.saturating_add(seg_len);
                                        return Ok(());
                                    }
                                    Err((prefix, st)) => {
                                        mapped_bytes = mapped_bytes.saturating_add(prefix);
                                        return Err(st);
                                    }
                                }
                            }
                        }
                        let pid = if is_peer_vram {
                            peer_id.ok_or(status::INVALID_STATE)?
                        } else {
                            0
                        };
                        let mut seg_off = 0u64;
                        while seg_off < seg_len {
                            let va = base + cur + seg_off;
                            let phys = seg_phys + seg_off;
                            if (va & (PAGE_2M - 1)) == 0
                                && (phys & (PAGE_2M - 1)) == 0
                                && (seg_len - seg_off) >= PAGE_2M
                            {
                                let pte = if is_peer_vram {
                                    mmu_v2::make_pte_peer_4k_kind(phys, pid, prot, cached, kind)
                                } else {
                                    mmu_v2::make_pte_4k_kind(phys, true, prot, cached, kind)
                                };
                                match tree.write_pte_2m(va, pte) {
                                    HugeMapResult::Mapped => {
                                        seg_off += PAGE_2M;
                                        mapped_bytes = mapped_bytes.saturating_add(PAGE_2M);
                                        continue;
                                    }
                                    HugeMapResult::NoMemory => return Err(status::NO_MEMORY),
                                    HugeMapResult::HasSubtable => {}
                                }
                            }
                            let remain_pages = (seg_len - seg_off) / PAGE_4K;
                            let page_in_pt = (va & (PAGE_2M - 1)) / PAGE_4K;
                            let n = (512 - page_in_pt).min(remain_pages) as usize;
                            let written = map_vram_4k_run(
                                tree,
                                va,
                                phys,
                                n,
                                is_peer_vram,
                                pid,
                                prot,
                                cached,
                                kind,
                            );
                            let chunk_bytes = (written as u64) * PAGE_4K;
                            seg_off += chunk_bytes;
                            mapped_bytes = mapped_bytes.saturating_add(chunk_bytes);
                            if written < n {
                                return Err(status::NO_MEMORY);
                            }
                        }
                        Ok(())
                    },
                )
            };
            return Ok(finish_or_rollback_external_map(
                tree,
                base,
                mapped_bytes,
                map_res.err(),
            ));
        }
        if (base & (PAGE_4K - 1)) != 0
            || (offset & (PAGE_4K - 1)) != 0
            || (length & (PAGE_4K - 1)) != 0
        {
            return Ok(status::INVALID_ARGUMENT);
        }
        let start_page = offset / PAGE_4K;
        let gpu_id = tree.gpu_id;
        let result = map_external_sysmem_runs(
            tree,
            base,
            length,
            start_page,
            gpu_id,
            token_or_vram,
            prot,
            cached,
            kind,
        );
        match result {
            Ok(()) => {
                let st = finish_or_rollback_external_map(tree, base, length, None);
                if st != status::OK {
                    self.diagnostic = ExternalMapDiagnostic {
                        stage: c"tlb-flush".as_ptr(),
                        gpu_minor: unsafe { rmapi_node::lookup_gpu_by_uuid(&attributes.gpu_uuid) }
                            .map_or(-1, |(minor, _)| i32::from(minor)),
                        mapped_bytes: length,
                    };
                }
                Ok(st)
            }
            Err(failure) => {
                let _ = finish_or_rollback_external_map(
                    tree,
                    base,
                    failure.mapped_bytes,
                    Some(failure.status),
                );
                self.diagnostic = ExternalMapDiagnostic {
                    stage: failure.stage.as_ptr(),
                    gpu_minor: unsafe { rmapi_node::lookup_gpu_by_uuid(&attributes.gpu_uuid) }
                        .map_or(-1, |(minor, _)| i32::from(minor)),
                    mapped_bytes: failure.mapped_bytes,
                };
                Ok(failure.status)
            }
        }
    }

    fn prepare_unmap_external_split(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let (prep, changed) = tree.prepare_unmap_boundaries(base, length, SplitTlb::Locked);
            return Ok(self.finish_prepare_step(tree, prep, changed));
        }
        Ok(status::OK)
    }

    fn prepare_external_replace_tables(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
        memory: &RmUserObject,
        offset: u64,
    ) -> Result<NvStatus, Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let tree_gpu_id = tree.gpu_id;
            let mem_cache: core::cell::Cell<Option<Option<(bool, u32, u64)>>> =
                core::cell::Cell::new(None);
            let mut video_cursor: Option<
                Result<nv_rs_core::rmapi::memory::VideoRangeCursor, NvStatus>,
            > = None;
            let resolve_mem_off = |win_va: u64| {
                let mem = match mem_cache.get() {
                    Some(cached) => cached,
                    None => {
                        let looked_up = Self::lookup_replacement_mem(memory, base, length, offset);
                        mem_cache.set(Some(looked_up));
                        looked_up
                    }
                }?;
                let win_off = offset.checked_add(win_va - base)?;
                Some((mem, win_off))
            };
            let (prep, changed) = tree.prepare_replace_small_tables(
                base,
                length,
                |win_va| {
                    let Some((mem, win_off)) = resolve_mem_off(win_va) else {
                        return false;
                    };
                    Self::replacement_window_uses_2m(
                        tree_gpu_id,
                        memory,
                        mem,
                        win_off,
                        &mut video_cursor,
                    )
                },
                |win_start, win_len| {
                    let Some((mem, win_off)) = resolve_mem_off(win_start) else {
                        return false;
                    };
                    Self::replacement_window_uses_64k(tree_gpu_id, mem, win_off, win_len)
                },
            );
            return Ok(self.finish_prepare_step(tree, prep, changed));
        }
        Ok(status::OK)
    }

    fn release_external_replace_reservations(
        &mut self,
        gpu_va_space: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            tree.release_reserved_pages();
        }
        Ok(())
    }

    fn reserve_deferred_external_pins(
        &mut self,
        gpu_va_space: u64,
        count: usize,
    ) -> Result<NvStatus, Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let Some(required) = tree.deferred_external_pins.len().checked_add(count) else {
                return Ok(status::NO_MEMORY);
            };
            if !tree.deferred_external_pins.reserve_total(required) {
                return Ok(status::NO_MEMORY);
            }
        }
        Ok(status::OK)
    }

    fn defer_external_pin_on_va_space_destroy(
        &mut self,
        gpu_va_space: u64,
        pin: u32,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            // Capacity is pre-reserved via `reserve_deferred_external_pins` before every external
            // mapping and middle-split pin insertion so teardown handoff cannot OOM and lose ownership.
            let pushed = tree.deferred_external_pins.push(pin);
            debug_assert!(
                pushed.is_some(),
                "deferred_external_pins must have pre-reserved capacity"
            );
        }
        Ok(())
    }

    fn unmap_external(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        Ok(self
            .unmap_external_checked(gpu_va_space, base, length)?
            .status())
    }

    fn unmap_external_checked(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<UnmapOutcome, Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            // Split a 2 MiB or 64 KiB PTE that the range covers only in part before anything is
            // unmapped, so a split OOM or intermediate-invalidate timeout returns PreUnmapFailed
            // with every translation of the range still in place.
            let (prep, changed) = tree.prepare_unmap_boundaries(base, length, SplitTlb::Locked);
            if prep.is_err() {
                let st = self.finish_prepare_step(tree, prep, changed);
                return Ok(UnmapOutcome::PreUnmapFailed(st));
            }
            // Every PTE clear must succeed before returning `Ok` and allowing VaSpace to unpin
            // backing memory; if any VRAM write or PDE0 read was refused, latch rollback and report
            // `PostUnmapUnconfirmed` so the pin stays held and the VA space is quarantined.
            let unmapped = tree.unmap_range(base, length);
            let flushed = tree.flush_tlb_checked();
            if !unmapped {
                tree.tlb_rollback_pending = true;
                return Ok(UnmapOutcome::PostUnmapUnconfirmed(status::NO_MEMORY));
            }
            if let Err(st) = flushed {
                tree.tlb_rollback_pending = true;
                return Ok(UnmapOutcome::PostUnmapUnconfirmed(st));
            }
        }
        Ok(UnmapOutcome::Ok)
    }

    fn pin_external(
        &mut self,
        client: u32,
        object: u32,
    ) -> Result<Result<u32, NvStatus>, Unavailable> {
        // Under the RM API node's lock, as `map_external` just checked the object.
        Ok(unsafe { rmapi_node::uvm_pin_memory(client, object) })
    }

    fn unpin_external(&mut self, pin: u32) -> Result<(), Unavailable> {
        unsafe { rmapi_node::uvm_unpin_memory(pin) };
        Ok(())
    }

    fn retain_channel(
        &mut self,
        _gpu_va_space: u64,
        _channel: &RmUserObject,
    ) -> Result<Result<ChannelInfo, NvStatus>, Unavailable> {
        Err(Unavailable("use retain_channel_into"))
    }

    fn retain_channel_into(
        &mut self,
        _gpu_va_space: u64,
        channel: &RmUserObject,
        out: &mut ChannelInfo,
    ) -> Result<NvStatus, Unavailable> {
        let st = unsafe {
            rmapi_node::uvm_may_use_rm_object(channel.control_fd, channel.client, channel.object)
        };
        if st != status::OK {
            return Ok(st);
        }
        // a GA10x channel lives in GSP-RM; its context buffers come from the kernel side (ga10x_objects.rs)
        #[cfg(not(nv_rs_edu_guest))]
        if crate::gsp_route::ga10x_retain_into(channel.client, channel.object, out) {
            return Ok(status::OK);
        }
        let (runlist_id, group_id, _chid, _inst_addr, ctx_vram, ctx_size) =
            match unsafe { rmapi_node::lookup_channel(channel.client, channel.object) } {
                Ok(found) => found,
                Err(st) => return Ok(st),
            };
        // channel_alloc already wrote the exact GV100 PDB words (0x200..0x20c, 0x298, 0x2a0..)
        // via channel_image::PdbWords using the PageDir committed in set_page_directory.
        out.token = (u64::from(channel.client) << 32) | u64::from(channel.object);
        out.runlist_id = runlist_id;
        out.tsg = Some(group_id);
        if runlist_id == 0 && ctx_vram != 0 && ctx_size != 0 {
            out.resources[0] = ChannelResource {
                id: 0,
                descriptor: ctx_vram,
                alignment: PAGE_4K,
                size: ctx_size,
                page_size: PAGE_4K,
            };
            out.resource_count = 1;
        } else {
            out.resource_count = 0;
        }
        Ok(status::OK)
    }

    #[inline(never)]
    fn map_channel_resource(
        &mut self,
        gpu_va_space: u64,
        resource: &ChannelResource,
        va: u64,
    ) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::OK);
        };
        if let Err(st) = tree.ensure_ready() {
            return Ok(st);
        }
        if resource.descriptor == 0 || resource.size == 0 {
            return Ok(status::OK);
        }
        // bit 63 of a GA10x resource address marks system memory (the FECS event buffer)
        let (descriptor, video) = (
            resource.descriptor & !(1u64 << 63),
            resource.descriptor >> 63 == 0,
        );
        let pages = resource.size / PAGE_4K;
        for i in 0..pages {
            if !tree.write_pte_4k(
                va + i * PAGE_4K,
                mmu_v2::channel_resource_pte(resource.id, descriptor + i * PAGE_4K, video),
            ) {
                if i > 0 {
                    for j in 0..i {
                        tree.unmap_page_4k(va + j * PAGE_4K);
                    }
                    unsafe { rmapi_node::flush_gpu_tlb(tree.gpu_id, tree.root_phys) };
                }
                return Ok(status::NO_MEMORY);
            }
        }
        if let Err(st) = tree.flush_tlb_checked() {
            return Ok(st);
        }
        Ok(status::OK)
    }

    fn unmap_channel_resource(
        &mut self,
        gpu_va_space: u64,
        va: u64,
        size: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            for i in 0..(size / PAGE_4K) {
                tree.unmap_page_4k(va + i * PAGE_4K);
            }
        }
        Ok(())
    }

    fn bind_channel(
        &mut self,
        channel: u64,
        resources: &[(u32, u64)],
    ) -> Result<NvStatus, Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        if let Ok(gpu_id) = unsafe { rmapi_node::channel_gpu_id(client, handle) }
            && let Some(tree) = find_tree_by_client_and_gpu_mut(client, gpu_id)
            && let Err(st) = tree.ensure_ready()
        {
            return Ok(st);
        }
        // GA10x: GSP-RM binds the buffers at UVM's VAs (PROMOTE_CTX); the mappings are in place
        #[cfg(not(nv_rs_edu_guest))]
        if let Some(st) = crate::gsp_route::ga10x_bind(client, handle, resources) {
            return Ok(NvStatus(st));
        }
        let gpu_id = match unsafe { rmapi_node::channel_gpu_id(client, handle) } {
            Ok(id) => id,
            Err(st) => return Ok(st),
        };
        if let Some(tree) = find_tree_by_client_and_gpu_mut(client, gpu_id) {
            // Map the 3 global GR circular buffers (BUNDLE_CB, PAGEPOOL, ATTRIBUTE_CB)
            // referenced by the saved golden context image once per V2 VA space, before
            // promoting the channel context so OOM leaves channel state untouched and
            // fails the current bind while preserving retry on a later bind.
            if !resources.is_empty() && !tree.globals_mapped {
                let globals = unsafe { rmapi_node::global_ctx_buffers_phys(gpu_id) };
                if !map_global_ctx_buffers(tree, &globals) {
                    unsafe { rmapi_node::flush_gpu_tlb(tree.gpu_id, tree.root_phys) };
                    return Ok(status::NO_MEMORY);
                }
                tree.globals_mapped = true;
            }
        }
        let (st, gpu_id) = unsafe { rmapi_node::bind_channel_context(client, handle, resources) };
        if let Some(tree) = find_tree_by_client_and_gpu_mut(client, gpu_id) {
            unsafe { rmapi_node::flush_gpu_tlb(tree.gpu_id, tree.root_phys) };
        }
        Ok(st)
    }

    fn stop_channel(&mut self, channel: u64, immediate: bool) -> Result<ChannelStop, Unavailable> {
        let client = (channel >> 32) as u32;
        let handle = channel as u32;
        Ok(unsafe { rmapi_node::stop_channel_context(client, handle, immediate) })
    }

    fn release_channel(&mut self, _channel: u64) -> Result<(), Unavailable> {
        Ok(())
    }

    #[inline(never)]
    fn semaphore_pool_alloc(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        if !eager_pages_admit_now(length) {
            return Ok(status::NO_MEMORY);
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        Ok(table.alloc(owner, base, length))
    }

    fn semaphore_pool_map_kernel(&mut self, _base: u64, _gpu: u8) -> Result<NvStatus, Unavailable> {
        Ok(status::OK)
    }

    #[inline(never)]
    fn semaphore_pool_map_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
        protection: Protection,
        cached: bool,
    ) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        let Some(pool_idx) = table.find_pool(owner, base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if let Err(st) = tree.ensure_ready() {
            return Ok(st);
        }
        let Some(mapping_slot) = tree.semaphore_pool_slot(pool_idx) else {
            return Ok(status::NO_MEMORY);
        };
        let pool = &mut table.pools.as_mut_slice()[pool_idx];
        let tpl = tree.sysmem_pte_template(protection, cached, mmu_v2::PTE_KIND_PITCH);
        let tree_v3 = tree.v3;
        let mut cached_pt: Option<(u64, usize, u16, usize, bool)> = None;
        for index in 0..pool.pages.len() {
            let cpu = pool.pages.as_slice()[index];
            let va = base + index as u64 * PAGE_4K;
            let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if dma == 0 {
                return Ok(status::NO_MEMORY);
            }
            let window = va & !(PAGE_2M - 1);
            let ip = ((va >> 12) & 0x1ff) as u32;
            let pt = match cached_pt {
                Some((w, p0, i0, pt, has_big)) if w == window => {
                    if has_big
                        && (ip & 0xf) == 0
                        && !tree.split_64k_if_valid(p0, i0, va, pt, false, SplitTlb::Locked)
                    {
                        return Ok(nv_rs_core::rmapi::status::TIMEOUT);
                    }
                    pt
                }
                _ => {
                    let Some((pt, _)) = tree.pte_slot_4k(va, SplitTlb::Locked) else {
                        return Ok(status::NO_MEMORY);
                    };
                    if let Some((p0, i0)) = tree.pde0_of(va) {
                        let has_big = tree.find_big_child(p0, i0).is_some();
                        cached_pt = Some((window, p0, i0, pt, has_big));
                    }
                    pt
                }
            };
            let pte = mmu_v2::sysmem_pte_from_template(tpl, dma, tree_v3);
            if !tree.write64(pt, ip * 8, pte) {
                return Ok(status::NO_MEMORY);
            }
            tree.reference_semaphore_pool(mapping_slot, pool_idx, pool);
        }
        if let Err(st) = tree.flush_tlb_checked() {
            return Ok(st);
        }
        Ok(status::OK)
    }

    fn semaphore_pool_unmap_user(
        &mut self,
        base: u64,
        gpu_va_space: u64,
    ) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        if let Some(pool_idx) = table.find_pool(owner, base)
            && let Some(tree) = find_tree_mut(gpu_va_space)
        {
            let pool = &mut table.pools.as_mut_slice()[pool_idx];
            let _ = tree.unmap_semaphore_pool(pool_idx, pool, invalidate_semaphore_tlb);
        }
        Ok(())
    }

    fn semaphore_pool_map_cpu(&mut self, base: u64) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let vma = unsafe { *ptr::addr_of!(CURRENT_MMAP_VMA) };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        let Some(pool_idx) = table.find_pool(owner, base) else {
            return Ok(status::INVALID_ADDRESS);
        };
        for (index, &cpu) in table.pools.as_slice()[pool_idx].pages.iter().enumerate() {
            let va = base + index as u64 * PAGE_4K;
            if unsafe { nv_rs_uvm_insert_page(vma, va, cpu) } != 0 {
                return Ok(status::NO_MEMORY);
            }
        }
        Ok(status::OK)
    }

    fn semaphore_pool_free(&mut self, base: u64) -> Result<NvStatus, Unavailable> {
        if self.releasing_file {
            return Ok(status::OK);
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
        if let Some(pool_idx) = table.find_pool(owner, base) {
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            if let Err(error) =
                table.release_pool(pool_idx, trees.as_mut_slice(), invalidate_semaphore_tlb)
            {
                return Ok(error);
            }
        }
        Ok(status::OK)
    }

    fn map_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if let Err(st) = tree.ensure_ready() {
            return Ok(st);
        }
        let pages = length / PAGE_4K;
        for i in 0..pages {
            if !tree.map_sked_reflected_4k(base + i * PAGE_4K) {
                if i > 0 {
                    for j in 0..i {
                        tree.unmap_page_4k(base + j * PAGE_4K);
                    }
                    if tree.flush_tlb_checked().is_err() {
                        tree.tlb_rollback_pending = true;
                    }
                }
                return Ok(status::NO_MEMORY);
            }
        }
        if let Err(st) = tree.flush_tlb_checked() {
            for i in 0..pages {
                tree.unmap_page_4k(base + i * PAGE_4K);
            }
            if tree.flush_tlb_checked().is_err() {
                tree.tlb_rollback_pending = true;
            }
            return Ok(st);
        }
        Ok(status::OK)
    }

    fn unmap_sked_reflected(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<(), Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            for i in 0..(length / PAGE_4K) {
                tree.unmap_page_4k(base + i * PAGE_4K);
            }
            unsafe { rmapi_node::flush_gpu_tlb(tree.gpu_id, tree.root_phys) };
        }
        Ok(())
    }

    #[inline(never)]
    fn managed_map_cpu_gpu(&mut self, base: u64, length: u64) -> Result<NvStatus, Unavailable> {
        if length == 0 || !length.is_multiple_of(PAGE_4K) || !eager_pages_admit_now(length) {
            return Ok(status::NO_MEMORY);
        }
        let page_count_u64 = length / PAGE_4K;
        if page_count_u64 > MAX_MANAGED_PAGES {
            return Ok(status::NO_MEMORY);
        }
        let Ok(pages) = usize::try_from(page_count_u64) else {
            return Ok(status::NO_MEMORY);
        };
        let Some(ptr_array_bytes) = pages.checked_mul(mem::size_of::<*mut c_void>()) else {
            return Ok(status::NO_MEMORY);
        };
        let vma = unsafe { *ptr::addr_of!(CURRENT_MMAP_VMA) };
        if vma.is_null() {
            return Ok(status::INVALID_STATE);
        }
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let on_demand = unsafe { rmapi_node::is_replayable_fault_buffer_enabled() };
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        if !on_demand
            && trees
                .iter()
                .any(|tree| takes_owner_mappings(tree, owner) && tree.is_quarantined())
        {
            return Ok(status::BUSY_RETRY);
        }
        let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        let slot_idx = if let Some(idx) = table.iter().position(|e| !e.active && !e.pending_free) {
            idx
        } else {
            let Some(idx) = table.push(ManagedRange::empty()) else {
                return Ok(status::NO_MEMORY);
            };
            idx
        };
        let ptr_array = unsafe { nv_rs_uvm_kvzalloc(ptr_array_bytes).cast::<*mut c_void>() };
        if ptr_array.is_null() {
            return Ok(status::NO_MEMORY);
        }
        let mut allocated = 0usize;
        let mut failed = false;
        for i in 0..pages {
            if (i & 0x3ff) == 0x3ff {
                unsafe { nv_rs_uvm_cond_resched() };
            }
            let mut phys = 0u64;
            let mut cpu: *mut c_void = ptr::null_mut();
            if unsafe { nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu) } != 0 {
                failed = true;
                break;
            }
            unsafe { ptr::write(ptr_array.add(i), cpu) };
            allocated = i + 1;
            let va = base + (i as u64) * PAGE_4K;
            if unsafe { nv_rs_uvm_insert_page(vma, va, cpu) } != 0 {
                failed = true;
                break;
            }
            if !on_demand {
                for tree in trees.iter_mut() {
                    if takes_owner_mappings(tree, owner) {
                        let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
                        if dma == 0
                            || !tree.map_page_4k_in(
                                va,
                                dma,
                                Protection::ReadWriteAtomic,
                                false,
                                SplitTlb::TryLock,
                            )
                        {
                            failed = true;
                            break;
                        }
                    }
                }
            }
            if failed {
                break;
            }
        }
        if failed {
            for i in 0..allocated {
                if !on_demand {
                    for tree in trees.iter_mut() {
                        if takes_owner_mappings(tree, owner) {
                            tree.unmap_page_4k_in(base + (i as u64) * PAGE_4K, SplitTlb::TryLock);
                        }
                    }
                }
                let cpu = unsafe { ptr::read(ptr_array.add(i)) };
                if !cpu.is_null() {
                    unsafe { nv_rs_uvm_free_pt_page(cpu) };
                }
            }
            unsafe { nv_rs_uvm_kvfree(ptr_array.cast()) };
            if !on_demand {
                for tree in trees.iter() {
                    if takes_owner_mappings(tree, owner) {
                        if !unsafe {
                            rmapi_node::flush_gpu_tlb_trylock(tree.gpu_id, tree.root_phys)
                        } {
                            TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
                        }
                    }
                }
            }
            return Ok(status::NO_MEMORY);
        }
        if !on_demand {
            for tree in trees.iter() {
                if takes_owner_mappings(tree, owner) {
                    if !unsafe { rmapi_node::flush_gpu_tlb_trylock(tree.gpu_id, tree.root_phys) } {
                        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
                    }
                }
            }
        }
        table.as_mut_slice()[slot_idx] = ManagedRange {
            active: true,
            pending_free: false,
            owner,
            closed_owner: 0,
            base,
            pages: pages as u32,
            cpu_pages: ptr_array,
        };
        if on_demand {
            unsafe { nv_rs_uvm_fault_poll_start() };
        }
        Ok(status::OK)
    }

    fn managed_unmap(&mut self, base: u64) -> Result<(), Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        if let Some(slot) = table
            .iter_mut()
            .find(|e| e.active && e.owner == owner && e.base == base)
        {
            free_managed_range_slot(slot, false);
        }
        Ok(())
    }

    fn semaphore_pool_release(&mut self, addr: u64, payload: u32) -> Result<NvStatus, Unavailable> {
        let owner = unsafe { *ptr::addr_of!(CURRENT_UVM_FILE) };
        let table = unsafe { &*ptr::addr_of!(SEM_POOLS) };
        for pool in table.pools.iter().filter(|pool| pool.owner == owner) {
            let Some(offset) = addr.checked_sub(pool.base) else {
                continue;
            };
            let page_offset = (offset % PAGE_4K) as u32;
            if page_offset <= PAGE_4K as u32 - 4
                && let Some(&cpu) = pool.pages.as_slice().get((offset / PAGE_4K) as usize)
            {
                unsafe { nv_rs_uvm_write32(cpu, page_offset, payload) };
                return Ok(status::OK);
            }
        }
        Ok(status::INVALID_ADDRESS)
    }

    #[inline(never)]
    fn managed_prefetch_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        if length == 0 {
            return Ok(status::OK);
        }
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(status::INVALID_STATE);
        };
        if let Err(st) = tree.ensure_ready() {
            return Ok(st);
        }
        let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let tree_owner = tree.owner;
        if !length.is_multiple_of(PAGE_4K) {
            return Ok(status::INVALID_ADDRESS);
        }
        let pages = length / PAGE_4K;
        // A one-page request needs one range lookup and the same two DMA
        // translations as the general preflight/write path.
        if pages == 1 {
            let Some(range) = table.iter().find(|r| {
                r.active
                    && (tree_owner == 0 || r.owner == tree_owner)
                    && base >= r.base
                    && base < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
            }) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let page_idx = ((base - range.base) / PAGE_4K) as usize;
            if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
                return Ok(status::INVALID_ADDRESS);
            }
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            if cpu.is_null() || unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) } == 0 {
                return Ok(status::INVALID_ADDRESS);
            }
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if !tree.map_page_4k(base, phys, false, Protection::ReadWriteAtomic, false) {
                return Ok(status::NO_MEMORY);
            }
            if let Err(st) = tree.flush_tlb_checked() {
                return Ok(st);
            }
            return Ok(status::OK);
        }
        let bounds = |r: &ManagedRange| {
            (r.active && (tree_owner == 0 || r.owner == tree_owner))
                .then(|| (r.base, r.base.saturating_add(u64::from(r.pages) * PAGE_4K)))
        };
        let mut cursor = RangeCursor::new(table.as_slice(), bounds);
        // Preflight range lookup and DMA translation before writing any PTE so
        // an invalid tail page never leaves a partial prefix mapped.
        for i in 0..pages {
            let Some(va) = i.checked_mul(PAGE_4K).and_then(|d| base.checked_add(d)) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let Some(range) = cursor.find(va) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let page_idx = ((va - range.base) / PAGE_4K) as usize;
            if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
                return Ok(status::INVALID_ADDRESS);
            }
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            if cpu.is_null() {
                return Ok(status::INVALID_ADDRESS);
            }
            let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if phys == 0 {
                return Ok(status::INVALID_ADDRESS);
            }
        }
        for i in 0..pages {
            let va = base + i * PAGE_4K;
            let Some(range) = cursor.find(va) else {
                return Ok(status::INVALID_ADDRESS);
            };
            let page_idx = ((va - range.base) / PAGE_4K) as usize;
            let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
            let phys = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
            if !tree.map_page_4k(va, phys, false, Protection::ReadWriteAtomic, false) {
                if i > 0 {
                    unsafe { rmapi_node::flush_gpu_tlb(tree.gpu_id, tree.root_phys) };
                }
                return Ok(status::NO_MEMORY);
            }
        }
        if let Err(st) = tree.flush_tlb_checked() {
            return Ok(st);
        }
        Ok(status::OK)
    }

    fn external_map_rollback_pending(&self, gpu_va_space: u64) -> bool {
        find_tree(gpu_va_space).is_some_and(|tree| tree.tlb_rollback_pending)
    }

    fn flush_pending_external_rollback(
        &mut self,
        gpu_va_space: u64,
    ) -> Result<NvStatus, Unavailable> {
        if let Some(tree) = find_tree_mut(gpu_va_space)
            && let Err(st) = tree.ensure_ready()
        {
            return Ok(st);
        }
        Ok(status::OK)
    }

    fn quarantine_uninvalidated_va_space(
        &mut self,
        gpu_va_space: u64,
        unbind_pdb: bool,
    ) -> Result<QuarantineOutcome, Unavailable> {
        let Some(tree) = find_tree_mut(gpu_va_space) else {
            return Ok(QuarantineOutcome::Confirmed);
        };
        Ok(quarantine_tree_with(
            tree,
            unbind_pdb,
            |client, handle, gsp_backed| unsafe {
                rmapi_node::set_vaspace_page_directory(client, handle, None, gsp_backed)
            },
        ))
    }

    #[inline(never)]
    fn managed_unmap_gpu(
        &mut self,
        gpu_va_space: u64,
        base: u64,
        length: u64,
    ) -> Result<NvStatus, Unavailable> {
        if length == 0 {
            return Ok(status::OK);
        }
        if let Some(tree) = find_tree_mut(gpu_va_space) {
            let (prep, changed) = tree.prepare_unmap_boundaries(base, length, SplitTlb::Locked);
            let prep_st = self.finish_prepare_step(tree, prep, changed);
            if prep_st != status::OK {
                return Ok(prep_st);
            }
            let unmapped = tree.unmap_range(base, length);
            if let Err(st) = tree.flush_tlb_checked() {
                tree.tlb_rollback_pending = true;
                return Ok(st);
            }
            if !unmapped {
                return Ok(status::NO_MEMORY);
            }
        }
        Ok(status::OK)
    }
}

#[derive(Clone, Copy)]
struct ManagedRange {
    active: bool,
    pending_free: bool,
    owner: usize,
    closed_owner: u16,
    base: u64,
    pages: u32,
    cpu_pages: *mut *mut c_void,
}

impl ManagedRange {
    const fn empty() -> Self {
        Self {
            active: false,
            pending_free: false,
            owner: 0,
            closed_owner: 0,
            base: 0,
            pages: 0,
            cpu_pages: ptr::null_mut(),
        }
    }

    fn matches_tree(&self, tree: &SysmemPageTree) -> bool {
        if self.closed_owner != 0 {
            tree.closed_owner == self.closed_owner
        } else {
            self.owner == 0 || tree.owner == self.owner
        }
    }
}

static NEXT_CLOSED_OWNER: core::sync::atomic::AtomicU16 = core::sync::atomic::AtomicU16::new(1);

fn next_closed_owner() -> u16 {
    loop {
        let id = NEXT_CLOSED_OWNER.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        if id != 0 {
            return id;
        }
    }
}

static mut MANAGED_RANGES: KernelVec<ManagedRange> = KernelVec::new();

/// Semaphore pools and managed ranges allocate all their kernel pages at once. Admit
/// `request` bytes only under the per-request cap and the host-RAM budget, counting the live
/// pools and ranges (pending frees still hold their pages). Callers hold the UVM lock.
#[inline(never)]
fn eager_pages_admit_now(request: u64) -> bool {
    let pools = unsafe { &*ptr::addr_of!(SEM_POOLS) };
    let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
    let mut in_use = 0u64;
    for p in pools.pools.iter().filter(|p| !p.pages.is_empty()) {
        in_use = in_use.saturating_add(p.pages.len() as u64 * PAGE_4K);
    }
    for r in ranges.iter().filter(|r| r.active || r.pending_free) {
        in_use = in_use.saturating_add(u64::from(r.pages) * PAGE_4K);
    }
    let budget = unsafe { nv_rs_uvm_eager_budget_bytes() };
    nv_rs_core::uvm::va_space::eager_pages_admit(in_use, request, budget)
}
static TLB_FLUSH_PENDING: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// How many times [`nv_rs_uvm_drain_deferred_frees`] tells the deferred worker to come back
/// while a managed flush stays unconfirmed. The worker waits 100 ms between those
/// (`nv_rs_uvm_queue_backing_reclaim`). After 32 asks (~3.2 s) the next call returns false
/// and the worker stops. The pages stay pending until a later drain confirms the flush.
const MANAGED_FLUSH_WORKER_TRIES: u32 = 32;
static MANAGED_FLUSH_TRIES_LEFT: core::sync::atomic::AtomicU32 =
    core::sync::atomic::AtomicU32::new(MANAGED_FLUSH_WORKER_TRIES);

fn arm_managed_flush_worker() {
    MANAGED_FLUSH_TRIES_LEFT.store(
        MANAGED_FLUSH_WORKER_TRIES,
        core::sync::atomic::Ordering::Release,
    );
}

/// True when the worker should come back for an unconfirmed managed flush that still has a try left.
fn managed_flush_worker_retry() -> bool {
    if !TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire) {
        arm_managed_flush_worker();
        return false;
    }
    let left = MANAGED_FLUSH_TRIES_LEFT.load(core::sync::atomic::Ordering::Acquire);
    if left == 0 {
        return false;
    }
    MANAGED_FLUSH_TRIES_LEFT.store(left - 1, core::sync::atomic::Ordering::Release);
    true
}

fn free_managed_backing_pages(pages: usize, ptr_array: *mut *mut c_void) {
    if !ptr_array.is_null() {
        for i in 0..pages {
            let cpu = unsafe { ptr::read(ptr_array.add(i)) };
            if !cpu.is_null() {
                unsafe { nv_rs_uvm_free_pt_page(cpu) };
            }
        }
        unsafe { nv_rs_uvm_kvfree(ptr_array.cast()) };
    }
}

/// Flushes `tree`'s TLB before managed backing goes back to Linux. False: not confirmed
/// (`nv_rs_rmapi_lock` busy, a GA10x flush timed out, or this GPU has no flush that succeeded),
/// so the backing stays `pending_free` for the next drain.
fn managed_tlb_flushed(tree: &SysmemPageTree, rmapi_lock_held: bool) -> bool {
    #[cfg(test)]
    {
        if tests::REAL_GPU_TLB_FLUSH.with(core::cell::Cell::get) {
            // The drain holds the RM API lock. `flush_gpu_tlb_trylock` needs a host stub this
            // crate does not link, and the tests do not take that path.
            return unsafe { rmapi_node::flush_gpu_tlb(tree.gpu_id, tree.root_phys) };
        }
        return tests::managed_tlb_flush(tree.gpu_id, rmapi_lock_held);
    }
    #[cfg(not(test))]
    unsafe {
        if rmapi_lock_held {
            rmapi_node::flush_gpu_tlb(tree.gpu_id, tree.root_phys)
        } else {
            rmapi_node::flush_gpu_tlb_trylock(tree.gpu_id, tree.root_phys)
        }
    }
}

fn drain_deferred_tlb_and_frees(rmapi_lock_held: bool) {
    let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    let has_pending_free = ranges.iter().any(|s| s.pending_free);
    let tlb_pending = TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire);
    if !tlb_pending && !has_pending_free {
        return;
    }
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    // Flush each active tree at most once per drain pass and store per-tree completion on
    // the tree itself (unbounded tree count) so an unrelated GPU whose flush fails cannot
    // block another file's pending_free backing.
    let mut all_flushed = true;
    for tree in trees.iter_mut() {
        tree.drain_flush_failed = false;
        if !tree.active {
            continue;
        }
        let needed = tlb_pending || ranges.iter().any(|s| s.pending_free && s.matches_tree(tree));
        if !needed {
            continue;
        }
        if !managed_tlb_flushed(tree, rmapi_lock_held) {
            all_flushed = false;
            tree.drain_flush_failed = true;
        }
    }
    let mut any_pending_failed = false;
    if has_pending_free {
        for slot in ranges.iter_mut() {
            if !slot.pending_free {
                continue;
            }
            let owner_flushed = !trees
                .iter()
                .any(|tree| tree.active && slot.matches_tree(tree) && tree.drain_flush_failed);
            if owner_flushed {
                free_managed_backing_pages(slot.pages as usize, slot.cpu_pages);
                *slot = ManagedRange::empty();
            } else {
                any_pending_failed = true;
            }
        }
    }
    TLB_FLUSH_PENDING.store(
        !all_flushed || any_pending_failed,
        core::sync::atomic::Ordering::Release,
    );
}

fn free_managed_range_slot(slot: &mut ManagedRange, rmapi_lock_held: bool) {
    if !slot.active {
        return;
    }
    let owner = slot.owner;
    let pages = slot.pages as usize;
    let ptr_array = slot.cpu_pages;
    let base = slot.base;
    let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
    let total_len = (pages as u64).saturating_mul(PAGE_4K);
    // 1. Unmap 4 KiB, 64 KiB, and 2 MiB PDE0 entries before flushing TLB.
    let split_tlb = if rmapi_lock_held {
        SplitTlb::Locked
    } else {
        SplitTlb::TryLock
    };
    for tree in trees.iter_mut() {
        if tree.active && tree.owner == owner {
            tree.unmap_range_in(base, total_len, split_tlb);
        }
    }
    // 2. Flush GPU TLBs before returning backing host pages to Linux.
    let mut all_flushed = true;
    for tree in trees.iter() {
        if tree.active && tree.owner == owner && !managed_tlb_flushed(tree, rmapi_lock_held) {
            all_flushed = false;
        }
    }
    // 3. Free backing host pages only after GPU TLB invalidation has completed.
    //    If trylock contended under mmap_lock or the flush timed out, keep ownership
    //    in-place in this slot (allocation-free) marked `pending_free` (preserving `slot.owner`
    //    so deferred drains only require this owner's trees to flush).
    if all_flushed || ptr_array.is_null() {
        free_managed_backing_pages(pages, ptr_array);
        *slot = ManagedRange::empty();
    } else {
        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
        slot.active = false;
        slot.pending_free = true;
        slot.base = 0;
        arm_managed_flush_worker();
        unsafe { nv_rs_uvm_schedule_deferred_drain() };
    }
}

fn free_managed_ranges_for_owner(owner: usize, rmapi_lock_held: bool) {
    let table = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
    for slot in table.iter_mut() {
        if slot.active && slot.owner == owner {
            free_managed_range_slot(slot, rmapi_lock_held);
        }
    }
}

/// On-demand `FaultPageMapper` bridging GV100 replayable MMU faults to `MANAGED_RANGES`
/// and active `PAGE_TREES`.
struct ManagedFaultMapper {
    faulting_gpu_id: u32,
}

impl FaultPageMapper for ManagedFaultMapper {
    fn set_faulting_gpu(&mut self, gpu_id: u32) {
        self.faulting_gpu_id = gpu_id;
    }

    fn map_fault_page(&mut self, fault: &CoalescedFault) -> FaultMapResult {
        let va = fault.page_va;
        let table = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let trees_ro = unsafe { &*ptr::addr_of!(PAGE_TREES) };
        // The owner of the faulting channel's page tree, from the fault's instance pointer.
        // Two processes may map managed memory at the same VA: the VA alone does not say whose.
        let gpu = self.faulting_gpu_id;
        let faulting_owner = if gpu == 0 {
            None
        } else {
            unsafe { rmapi_node::fault_space(gpu, fault.inst_ptr) }.and_then(|token| {
                trees_ro
                    .iter()
                    .find(|t| t.active && t.token == token && t.gpu_id == gpu)
                    .map(|t| t.owner)
                    .filter(|&owner| owner != 0)
            })
        };
        let candidates = table
            .iter()
            .filter(|r| {
                r.active
                    && va >= r.base
                    && va < r.base.saturating_add(u64::from(r.pages) * PAGE_4K)
                    && trees_ro.iter().any(|t| {
                        t.active
                            && (gpu == 0 || t.gpu_id == gpu)
                            && (r.owner == 0 || t.owner == 0 || t.owner == r.owner)
                    })
            })
            .map(|r| (r, r.owner));
        let Some(range) =
            nv_rs_core::uvm::replayable_faults::pick_fault_range(candidates, faulting_owner)
        else {
            return FaultMapResult::Cancel;
        };
        // Map only into the page trees of that owner.
        let tree_owner = faulting_owner.unwrap_or(range.owner);
        let page_idx = ((va - range.base) / PAGE_4K) as usize;
        if range.cpu_pages.is_null() || page_idx >= range.pages as usize {
            return FaultMapResult::Cancel;
        }
        let cpu = unsafe { ptr::read(range.cpu_pages.add(page_idx)) };
        if cpu.is_null() {
            return FaultMapResult::Cancel;
        }
        let aligned_va_opt =
            nv_rs_core::uvm::replayable_faults::coalesce_2m_pmd_base(va, range.base, range.pages);

        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let mut mapped_any = false;
        let mut mapped_faulting = false;
        let mut target_pdb = 0u64;
        let mut active_trees = 0u32;
        for tree in trees.iter_mut() {
            if !tree.active || tree.is_quarantined() {
                continue;
            }
            if self.faulting_gpu_id != 0 && tree.gpu_id != self.faulting_gpu_id {
                continue;
            }
            if tree_owner != 0 && tree.owner != 0 && tree.owner != tree_owner {
                continue;
            }
            {
                active_trees += 1;
                let is_faulting = self.faulting_gpu_id != 0 && tree.gpu_id == self.faulting_gpu_id;
                // Finding A (integrated / unified-memory THP preservation): if the
                // faulting VA lies inside a 2 MiB-aligned sub-range whose 512 backing
                // pages are DMA-contiguous and 2 MiB-aligned on this GPU, install a single
                // 2 MiB PDE0 entry instead of splitting into 512 x 4 KiB PTEs.
                if let Some(aligned_va) = aligned_va_opt {
                    let base_idx = ((aligned_va - range.base) / PAGE_4K) as usize;
                    let base_cpu = unsafe { ptr::read(range.cpu_pages.add(base_idx)) };
                    if !base_cpu.is_null() {
                        let base_dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, base_cpu) };
                        if base_dma != 0 && (base_dma & (PAGE_2M - 1)) == 0 {
                            let mut contiguous = true;
                            for i in 1..512usize {
                                let c = unsafe { ptr::read(range.cpu_pages.add(base_idx + i)) };
                                if c.is_null()
                                    || unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, c) }
                                        != base_dma + (i as u64) * PAGE_4K
                                {
                                    contiguous = false;
                                    break;
                                }
                            }
                            if contiguous {
                                let pte = mmu_v2::make_pte_4k_kind(
                                    base_dma,
                                    false,
                                    Protection::ReadWriteAtomic,
                                    false,
                                    mmu_v2::PTE_KIND_PITCH,
                                );
                                if tree.write_pte_2m(aligned_va, pte) == HugeMapResult::Mapped {
                                    mapped_any = true;
                                    if is_faulting {
                                        mapped_faulting = true;
                                    }
                                    target_pdb = tree.root_phys;
                                    continue;
                                }
                            }
                        }
                    }
                }
                let dma = unsafe { nv_rs_uvm_cpu_to_dma(tree.gpu_id, cpu) };
                if dma != 0
                    && tree.map_page_4k_in(
                        va,
                        dma,
                        Protection::ReadWriteAtomic,
                        false,
                        SplitTlb::Unavailable,
                    )
                {
                    mapped_any = true;
                    if is_faulting {
                        mapped_faulting = true;
                    }
                    target_pdb = tree.root_phys;
                }
            }
        }
        let ok = if self.faulting_gpu_id != 0 {
            mapped_faulting
        } else {
            mapped_any
        };
        if !ok {
            return FaultMapResult::Cancel;
        }
        let pdb_phys = if active_trees == 1 { target_pdb } else { 0 };
        FaultMapResult::Mapped { pdb_phys }
    }
}

/// Services pending GV100 replayable MMU faults under `nv_rs_uvm_lock`.
/// Returns the raw fault packet count serviced in this pass.
///
/// # Safety
/// Caller holds `nv_rs_uvm_lock`; `pages_mapped_out` and `replays_out` are optional writable pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_service_replayable_faults(
    pages_mapped_out: *mut u32,
    replays_out: *mut u32,
    cancelled_gpu_id_out: *mut u32,
    cancelled_inst_ptr_out: *mut u64,
    cancelled_va_out: *mut u64,
) -> u32 {
    unsafe {
        if !cancelled_gpu_id_out.is_null() {
            ptr::write(cancelled_gpu_id_out, 0);
        }
        if !cancelled_inst_ptr_out.is_null() {
            ptr::write(cancelled_inst_ptr_out, 0);
        }
        if !cancelled_va_out.is_null() {
            ptr::write(cancelled_va_out, 0);
        }
        let mut mapper = ManagedFaultMapper { faulting_gpu_id: 0 };
        let serviced = with_rmapi_lock(|| rmapi_node::service_replayable_faults(&mut mapper));
        if let Some((summary, cancelled_gpu_id)) = serviced {
            if !pages_mapped_out.is_null() {
                ptr::write(pages_mapped_out, summary.pages_mapped);
            }
            if !replays_out.is_null() {
                ptr::write(
                    replays_out,
                    u32::from(
                        summary.replay_issued
                            != nv_rs_core::uvm::replayable_faults::ReplayType::None,
                    ),
                );
            }
            if let Some(fatal) = summary.first_cancelled {
                if !cancelled_gpu_id_out.is_null() {
                    ptr::write(cancelled_gpu_id_out, cancelled_gpu_id);
                }
                if !cancelled_inst_ptr_out.is_null() {
                    ptr::write(cancelled_inst_ptr_out, fatal.inst_ptr);
                }
                if !cancelled_va_out.is_null() {
                    ptr::write(cancelled_va_out, fatal.page_va);
                }
            }
            summary.raw_fetched
        } else {
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_file_size() -> usize {
    mem::size_of::<UvmFile>()
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_uvm_file_align() -> usize {
    mem::align_of::<UvmFile>()
}

/// # Safety
/// `file` is exclusive writable storage of `nv_rs_uvm_file_size()` bytes; caller holds
/// `nv_rs_rmapi_node_lock()` so the process's negotiated RM version can be latched once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_init(file: *mut UvmFile) -> i32 {
    unsafe {
        if !valid(file) {
            return EINVAL;
        }
        let src = ptr::addr_of!(EMPTY).cast::<mem::MaybeUninit<u8>>();
        let dst = file.cast::<mem::MaybeUninit<u8>>();
        for i in 0..mem::size_of::<UvmFile>() {
            ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
        }
        #[cfg(not(nv_rs_edu_guest))]
        let pid = {
            unsafe extern "C" {
                fn nv_rs_os_tgid() -> u32;
            }
            nv_rs_os_tgid()
        };
        #[cfg(nv_rs_edu_guest)]
        let pid = 0u32;
        let negotiated_major = crate::rmapi_node::negotiated_major_for_pid(pid);
        // R595+ (595.112.07) and R615+ both use the shortened UVM_FREE (16 B)
        // and UVM_UNREGISTER_CHANNEL (12 B) layouts.
        if negotiated_major.is_some_and(|m| m >= 590) {
            (*file).set_r615_uvm_free(true);
        }
        // UVM_INIT_FLAGS_MASK has a later cutover: 0x3 through 595.112.13, 0x7 from
        // 610.43.02 (uvm_types.h); see ioctl::init_flags_mask_for_rm_major.
        (*file).latch_init_flags_mask(negotiated_major);
        0
    }
}

/// Per-file [`nv_rs_uvm_route_size`] honoring the file's latched `UVM_FREE` layout (#849).
///
/// # Safety
/// `file` was initialized by `nv_rs_uvm_file_init`; `size` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_route_size(
    file: *const UvmFile,
    command: u32,
    size: *mut usize,
) -> i32 {
    unsafe {
        if file.is_null() || size.is_null() {
            return EINVAL;
        }
        if command == ioctl::UVM_DEINITIALIZE {
            ptr::write(size, 0);
            return 1;
        }
        match ioctl::route_for_file((*file).r615_uvm_free(), command) {
            Some(route) => {
                ptr::write(size, route.size);
                0
            }
            None => ENOSYS,
        }
    }
}

/// Per-file [`nv_rs_uvm_route_status_offset`] honoring the file's latched `UVM_FREE` layout (#849).
///
/// # Safety
/// `file` was initialized by `nv_rs_uvm_file_init`; `offset` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_route_status_offset(
    file: *const UvmFile,
    command: u32,
    offset: *mut usize,
) -> i32 {
    unsafe {
        if file.is_null() || offset.is_null() {
            return EINVAL;
        }
        match ioctl::route_for_file((*file).r615_uvm_free(), command) {
            Some(route) => {
                ptr::write(offset, route.status);
                0
            }
            None => ENOSYS,
        }
    }
}

/// Returns 0 and writes `size` for a known UVM ioctl, 1 for `UVM_DEINITIALIZE` (no copy),
/// or `-ENOSYS` for an unknown command.
///
/// # Safety
/// `size` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_route_size(command: u32, size: *mut usize) -> i32 {
    unsafe {
        if size.is_null() {
            return EINVAL;
        }
        if command == ioctl::UVM_DEINITIALIZE {
            ptr::write(size, 0);
            return 1;
        }
        match ioctl::route_active(command) {
            Some(route) => {
                ptr::write(size, route.size);
                0
            }
            None => ENOSYS,
        }
    }
}

/// # Safety
/// `file` was initialized; `block` holds `length` bytes; `mm_other` is either null or
/// another initialized `UvmFile` distinct from `file`. `diagnostic` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_ioctl(
    file: *mut UvmFile,
    command: u32,
    block: *mut u8,
    length: usize,
    mm_same: bool,
    mm_other: *mut UvmFile,
    diagnostic: *mut ExternalMapDiagnostic,
    rm_lock_held: bool,
) -> i32 {
    unsafe {
        if !valid(file) || (block.is_null() && length != 0) {
            return EINVAL;
        }
        drain_deferred_tlb_and_frees(rm_lock_held);
        let slice = if length == 0 {
            &mut []
        } else {
            slice::from_raw_parts_mut(block, length)
        };
        let other = if !mm_other.is_null() && valid(mm_other) && mm_other != file {
            Some(&mut *mm_other)
        } else {
            None
        };
        let mut backend = KernelUvmBackend::default();
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let rc = with_rmapi_lock(|| {
            match (&mut *file).ioctl(
                &Environment::PROPRIETARY_BUILD,
                &mut backend,
                command,
                slice,
                mm_same,
                other,
            ) {
                Ok(rc) => rc,
                Err(_) => EOPNOTSUPP,
            }
        });
        ptr::write(diagnostic, backend.diagnostic);
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        rc
    }
}

/// nvidia_rs dma-buf export by GPU virtual address: the RM memory object of `[va, va + len)` in this UVM file's
/// VA space. 0 and the outputs written, or -ENOENT when no external mapping covers the range.
///
/// # Safety
/// `file` was initialized; the outputs are writable; the caller holds the UVM lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_external_object(
    file: *mut UvmFile,
    va: u64,
    len: u64,
    client: *mut u32,
    object: *mut u32,
    offset: *mut u64,
) -> i32 {
    unsafe {
        if !valid(file) || client.is_null() || object.is_null() || offset.is_null() {
            return EINVAL;
        }
        match (&*file).external_object(va, len) {
            Some((c, o, off)) => {
                ptr::write(client, c);
                ptr::write(object, o);
                ptr::write(offset, off);
                0
            }
            None => -2, // ENOENT
        }
    }
}

/// # Safety
/// `offset` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_route_status_offset(command: u32, offset: *mut usize) -> i32 {
    unsafe {
        if offset.is_null() {
            return EINVAL;
        }
        match ioctl::route_active(command) {
            Some(route) => {
                ptr::write(offset, route.status);
                0
            }
            None => ENOSYS,
        }
    }
}

/// # Safety
/// `file` was initialized; `vma` is the kernel `struct vm_area_struct *`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_mmap(
    file: *mut UvmFile,
    vma: *mut c_void,
    start: u64,
    end: u64,
    offset: u64,
    shared_rw: bool,
    same_mm: bool,
) -> i32 {
    unsafe {
        if !valid(file) || vma.is_null() {
            return EINVAL;
        }
        *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = vma;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let mut backend = KernelUvmBackend::default();
        let desc = Vma {
            start,
            end,
            offset,
            shared_rw,
            same_mm,
        };
        let rc = match (&mut *file).mmap(&Environment::PROPRIETARY_BUILD, &mut backend, &desc) {
            Ok(rc) => rc,
            Err(_) => EOPNOTSUPP,
        };
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
        *ptr::addr_of_mut!(CURRENT_MMAP_VMA) = ptr::null_mut();
        rc
    }
}

/// # Safety
/// `file` was initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_vma_closed(file: *mut UvmFile, start: u64) {
    unsafe {
        if !valid(file) {
            return;
        }
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = file as usize;
        let mut backend = KernelUvmBackend::default();
        (&mut *file).vma_closed(&mut backend, start);
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
    }
}

/// # Safety
/// `file` was initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_file_release(file: *mut UvmFile) {
    unsafe {
        if !valid(file) {
            return;
        }
        with_rmapi_lock(|| release_file(file));
    }
}

/// [`nv_rs_uvm_file_release`] under [`with_rmapi_lock`].
unsafe fn release_file(file: *mut UvmFile) {
    unsafe {
        let owner = file as usize;
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = owner;
        let mut backend = KernelUvmBackend {
            releasing_file: true,
            ..KernelUvmBackend::default()
        };
        let _ = (&mut *file).release(&mut backend);
        let pools = &mut *ptr::addr_of_mut!(SEM_POOLS);
        // Managed pages go only once unmapped from every tree of the file.
        free_managed_ranges_for_owner(owner, true);
        let closed_id = next_closed_owner();
        let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
        let mut pending = false;
        for tree in trees
            .iter_mut()
            .filter(|tree| tree.active && tree.owner == owner)
        {
            pending |= tree.close_owner(pools, invalidate_semaphore_tlb);
            if tree.active {
                tree.closed_owner = closed_id;
            }
        }
        // Pending managed ranges follow their trees with this closed file's distinct
        // retirement identity so deferred drains require confirmed flushes only from
        // this file's kept trees (never unrelated closed files).
        for slot in (*ptr::addr_of_mut!(MANAGED_RANGES)).iter_mut() {
            if slot.pending_free && slot.owner == owner {
                slot.owner = KEPT_OWNER;
                slot.closed_owner = closed_id;
            }
        }
        pools.release_file_pools(owner);
        #[cfg(not(feature = "host"))]
        if pending {
            crate::uvm_interface_ffi::queue_backing_reclaim();
        }
        #[cfg(feature = "host")]
        let _ = pending;
        drain_deferred_tlb_and_frees(true);
        *ptr::addr_of_mut!(CURRENT_UVM_FILE) = 0;
    }
}

/// Drains deferred GPU TLB flushes and page frees. True when the deferred worker should run
/// again: a page-tree removal is still pending, or a managed flush is unconfirmed and the worker
/// has not used its [`MANAGED_FLUSH_WORKER_TRIES`] reschedules.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_node_lock` followed by `nv_rs_uvm_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_drain_deferred_frees() -> bool {
    unsafe {
        with_rmapi_lock(|| {
            drain_deferred_tlb_and_frees(true);
            // Tree removal has to run on this pass even when the flush asks for another one.
            let flush_retry = managed_flush_worker_retry();
            let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
            let mut pending_unset = false;
            for tree in trees.iter_mut() {
                if !retry_live_quarantine_unset(tree, |client, handle, gsp_backed| {
                    rmapi_node::set_vaspace_page_directory(client, handle, None, gsp_backed)
                }) {
                    pending_unset = true;
                }
            }
            let pools = &mut *ptr::addr_of_mut!(SEM_POOLS);
            let cursor = &mut *ptr::addr_of_mut!(PENDING_TREE_RETRY_CURSOR);
            let active_before = trees.iter().filter(|t| t.active).count();
            let removal_pending =
                retry_pending_tree_removals(trees.as_mut_slice(), pools, cursor, retry_tree_removal);
            if trees.iter().filter(|t| t.active).count() < active_before {
                // Retiring a blocking tree can unblock pending managed backing even when
                // the managed flush retry budget was exhausted on the first pass above.
                drain_deferred_tlb_and_frees(true);
            }
            removal_pending || pending_unset || flush_retry
        })
    }
}

/// Retries one deferred quarantine `UNSET` on a still-live registered tree (`token != 0`).
/// Returns `true` if no further retry is needed, `false` if `UNSET` remains unconfirmed.
fn retry_live_quarantine_unset(
    tree: &mut SysmemPageTree,
    unset: impl FnOnce(u32, u32, bool) -> NvStatus,
) -> bool {
    if !tree.active
        || !tree.quarantine_unset_pending
        || tree.pdb_detached
        || tree.token == 0
        || !tree.hold.takes_new_mappings()
    {
        return true;
    }
    let client = (tree.token >> 32) as u32;
    let handle = tree.token as u32;
    if unset(client, handle, tree.gsp_backed) == status::OK {
        tree.pdb_detached = true;
        tree.quarantine_unset_pending = false;
        true
    } else {
        false
    }
}

fn quarantine_tree_with(
    tree: &mut SysmemPageTree,
    unbind_pdb: bool,
    unset: impl FnOnce(u32, u32, bool) -> NvStatus,
) -> QuarantineOutcome {
    tree.tlb_rollback_pending = true;
    if !unbind_pdb {
        if tree.hold == TreeHold::Normal {
            tree.hold = TreeHold::Unstopped;
        }
        return QuarantineOutcome::Confirmed;
    }
    let client = (tree.token >> 32) as u32;
    let handle = tree.token as u32;
    if unset(client, handle, tree.gsp_backed) == status::OK {
        tree.pdb_detached = true;
        tree.quarantine_unset_pending = false;
        QuarantineOutcome::Confirmed
    } else {
        tree.quarantine_unset_pending = true;
        if tree.hold == TreeHold::Normal {
            tree.hold = TreeHold::Unstopped;
        }
        #[cfg(not(feature = "host"))]
        crate::uvm_interface_ffi::queue_backing_reclaim();
        QuarantineOutcome::UnconfirmedUnset
    }
}

fn retry_pending_tree_removals(
    trees: &mut [SysmemPageTree],
    pools: &mut SemaphorePoolTable,
    cursor: &mut usize,
    mut retry: impl FnMut(&mut SysmemPageTree, &mut SemaphorePoolTable) -> Result<(), NvStatus>,
) -> bool {
    let mut pending = false;
    let mut remaining = PENDING_TREE_RETRY_BATCH;
    for index in (*cursor..trees.len()).chain(0..*cursor) {
        let tree = &mut trees[index];
        if !tree.active || !tree.removal_pending() {
            continue;
        }
        if remaining == 0 {
            *cursor = index;
            return true;
        }
        remaining -= 1;
        pending |= retry(tree, pools).is_err();
    }
    pending
}

/// # Safety
/// The PCI device has drained or disconnected. Caller holds the UVM lock.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_retire_gpu_page_trees(dev: *mut c_void) {
    unsafe {
        let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
        let pools = &mut *ptr::addr_of_mut!(SEM_POOLS);
        retire_page_trees(trees.as_mut_slice(), pools, |tree| tree.dev == dev);
    }
}

/// The kernel-side video memory of `gpu_id` goes (GA10x `end`): every tree with tables in it stops writing,
/// freeing and mapping them, so no later write lands in a page a new allocator handed out, and maps fail. Stock does not
/// move page tables on suspend because RM keeps video memory (580.178.04 uvm_global.c:272-408); here GSP-RM boots cold
/// with a new allocator, so the tree takes stock's lost-GPU path: leave the tables in place (uvm_mmu.c:1205-1216) and
/// fail what comes after.
///
/// # Safety
/// Caller holds `nv_rs_rmapi_node_lock` and then `nv_rs_uvm_lock` (`nv_rs_uvm_vid_area_ending`), before the
/// allocator and its BAR1 window go.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_vid_area_lost(gpu_id: u32) {
    unsafe { lose_vid_area((*ptr::addr_of_mut!(PAGE_TREES)).as_mut_slice(), gpu_id) }
}

fn lose_vid_area(trees: &mut [SysmemPageTree], gpu_id: u32) {
    for tree in trees.iter_mut().filter(|tree| tree.active && tree.gpu_id == gpu_id && tree.vid.is_some()) {
        tree.vid = None;
        tree.vid_lost = true;
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x_gsp::note(
            ptr::null_mut(),
            b"UVM page tables lost with the GPU's video memory (gpu, root)\0",
            u64::from(gpu_id),
            tree.root_phys,
            0,
            0,
        );
    }
}

/// Releases all dynamically allocated UVM kernel slabs on module unload.
///
/// # Safety
/// Caller holds `nv_rs_rm_api_lock`, `nv_rs_rmapi_node_lock` and `nv_rs_uvm_lock`
/// in that order after joining PCI retirement and stopping UVM fault polling.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_node_cleanup() {
    unsafe { with_rmapi_lock(|| cleanup()) }
}

/// [`nv_rs_uvm_node_cleanup`] under [`with_rmapi_lock`].
unsafe fn cleanup() {
    unsafe {
        crate::uvm_interface_ffi::clear_iface_storage();
        let ranges = &mut *ptr::addr_of_mut!(MANAGED_RANGES);
        for slot in ranges.iter_mut() {
            free_managed_range_slot(slot, true);
        }
        drain_deferred_tlb_and_frees(true);
        ranges.clear_and_free();

        let pools = &mut *ptr::addr_of_mut!(SEM_POOLS);
        let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
        retire_page_trees(trees.as_mut_slice(), pools, |_| true);
        for pool in pools.pools.iter_mut() {
            pool.free_pages();
        }
        pools.pools.clear_and_free();
        trees.clear_and_free();
        *ptr::addr_of_mut!(PENDING_TREE_RETRY_CURSOR) = 0;
    }
}

fn retire_page_trees(
    trees: &mut [SysmemPageTree],
    pools: &mut SemaphorePoolTable,
    can_retire: impl Fn(&SysmemPageTree) -> bool,
) {
    for tree in trees
        .iter_mut()
        .filter(|tree| tree.active && can_retire(tree))
    {
        tree.destroy(pools);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    std::thread_local! {
        static PT_ALLOC_OOM: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
        static PAGES_VEC_GROW_OOM: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
    }

    pub(super) fn pt_alloc_oom() -> bool {
        PT_ALLOC_OOM.with(|cell| cell.get())
    }

    pub(super) fn pages_vec_grow_oom() -> bool {
        PAGES_VEC_GROW_OOM.with(|cell| cell.get())
    }

    struct PagesVecGrowOomGuard;

    impl PagesVecGrowOomGuard {
        fn enable() -> Self {
            PAGES_VEC_GROW_OOM.with(|cell| cell.set(true));
            Self
        }
    }

    impl Drop for PagesVecGrowOomGuard {
        fn drop(&mut self) {
            PAGES_VEC_GROW_OOM.with(|cell| cell.set(false));
        }
    }

    type PeekDmaHook = Box<dyn FnMut(u32, u64, u64, &mut [u64]) -> u32>;

    thread_local! {
        static TLB_INVALIDATE: core::cell::Cell<Option<bool>> = const { core::cell::Cell::new(None) };
        static TLB_INVALIDATE_HOOK: core::cell::RefCell<Option<Box<dyn FnMut()>>> =
            const { core::cell::RefCell::new(None) };
        static PEEK_DMA_HOOK: core::cell::RefCell<Option<PeekDmaHook>> =
            const { core::cell::RefCell::new(None) };
    }

    pub(super) fn run_peek_dma_hook(
        gpu_id: u32,
        token: u64,
        start_page: u64,
        out: &mut [u64],
    ) -> Option<u32> {
        PEEK_DMA_HOOK.with(|cell| {
            cell.borrow_mut()
                .as_mut()
                .map(|hook| hook(gpu_id, token, start_page, out))
        })
    }

    struct PeekDmaGuard;

    impl PeekDmaGuard {
        fn install(hook: impl FnMut(u32, u64, u64, &mut [u64]) -> u32 + 'static) -> Self {
            PEEK_DMA_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(hook));
            });
            Self
        }
    }

    impl Drop for PeekDmaGuard {
        fn drop(&mut self) {
            PEEK_DMA_HOOK.with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }

    /// The result a test forces on every GPU TLB invalidate of the page tree (a 2 MiB split's
    /// [`Pde0Slot::invalidate`], a 64 KiB split's [`SysmemPageTree::invalidate_for_split`], and
    /// [`SysmemPageTree::flush_tlb_checked`]); `None` runs the real one.
    pub(super) fn tlb_invalidate_result() -> Option<bool> {
        TLB_INVALIDATE.with(|cell| cell.get())
    }

    pub(super) fn run_tlb_invalidate_hook() {
        TLB_INVALIDATE_HOOK.with(|cell| {
            if let Some(hook) = cell.borrow_mut().as_mut() {
                hook();
            }
        });
    }

    /// Forces [`tlb_invalidate_result`] until dropped: no GPU completes an invalidate in a host test.
    struct TlbInvalidateGuard(Option<bool>);

    impl TlbInvalidateGuard {
        fn completes() -> Self {
            Self(TLB_INVALIDATE.with(|cell| cell.replace(Some(true))))
        }

        fn fails() -> Self {
            Self(TLB_INVALIDATE.with(|cell| cell.replace(Some(false))))
        }
    }

    impl Drop for TlbInvalidateGuard {
        fn drop(&mut self) {
            TLB_INVALIDATE.with(|cell| cell.set(self.0));
        }
    }

    struct TlbInvalidateHookGuard;

    impl TlbInvalidateHookGuard {
        fn install(hook: impl FnMut() + 'static) -> Self {
            TLB_INVALIDATE_HOOK.with(|cell| {
                *cell.borrow_mut() = Some(Box::new(hook));
            });
            Self
        }
    }

    impl Drop for TlbInvalidateHookGuard {
        fn drop(&mut self) {
            TLB_INVALIDATE_HOOK.with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }

    struct PtAllocOomGuard(bool);

    impl PtAllocOomGuard {
        fn enable() -> Self {
            Self(PT_ALLOC_OOM.with(|cell| cell.replace(true)))
        }
    }

    impl Drop for PtAllocOomGuard {
        fn drop(&mut self) {
            PT_ALLOC_OOM.with(|cell| cell.set(self.0));
        }
    }

    fn add_reference(pools: &mut SemaphorePoolTable, index: usize, tree: &mut SysmemPageTree) {
        let slot = tree.semaphore_pool_slot(index).unwrap();
        tree.reference_semaphore_pool(slot, index, &mut pools.pools.as_mut_slice()[index]);
    }

    fn retry_pending_invalidations(
        trees: &mut [SysmemPageTree],
        pools: &mut SemaphorePoolTable,
        cursor: &mut usize,
        mut invalidate: impl FnMut(u32, u64) -> Result<(), NvStatus>,
    ) -> bool {
        retry_pending_tree_removals(trees, pools, cursor, |tree, pools| {
            tree.retry_detached_invalidation(pools, &mut invalidate)
        })
    }

    fn read_pte(tree: &SysmemPageTree, va: u64) -> u64 {
        let (i3, i2, i1, i0, ip) = tree.indices(va);
        let root = tree.pde3(va).unwrap();
        let pt = [i3, i2, i1, i0]
            .into_iter()
            .fold(root, |parent, slot| tree.find_child(parent, slot).unwrap());
        let page = tree.pages.as_slice()[pt];
        unsafe { *page.cpu.cast::<u64>().add(usize::from(ip)) }
    }

    #[test]
    fn failed_semaphore_invalidation_keeps_backing_and_retry_only_invalidates() {
        let base = PAGE_4K;
        let mut pools = SemaphorePoolTable::new();
        assert_eq!(pools.alloc(1, base, PAGE_4K), status::OK);
        let index = pools.find_pool(1, base).unwrap();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));
        assert!(tree.write_pte_4k(base, 1));
        add_reference(&mut pools, index, &mut tree);
        let trees = slice::from_mut(&mut tree);
        assert_eq!(
            pools.release_pool(index, trees, |_, _| Err(status::BUSY_RETRY)),
            Err(status::BUSY_RETRY)
        );
        assert_eq!(pools.find_pool(1, base), Some(index));
        assert_eq!(pools.pools.as_slice()[index].tree_refs, 1);
        assert_eq!(read_pte(&trees[0], base), 0);

        assert!(trees[0].write_pte_4k(base, 3));
        assert_eq!(pools.release_pool(index, trees, |_, _| Ok(())), Ok(()));
        assert!(pools.pools.as_slice()[index].pages.is_empty());
        assert_eq!(pools.pools.as_slice()[index].tree_refs, 0);
        assert_eq!(read_pte(&trees[0], base), 3);
        trees[0].destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn failed_unset_retires_only_its_own_root_before_reuse() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        for replaced in [false, true] {
            let mut pools = SemaphorePoolTable::new();
            assert_eq!(pools.alloc(1, PAGE_4K, PAGE_4K), status::OK);
            let index = pools.find_pool(1, PAGE_4K).unwrap();
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.owner = 1;
            tree.token = 0x100_0000_0001;
            tree.rm_space_id = 9;
            tree.gpu_id = 3;
            tree.root_phys = 0x8000;
            assert_eq!(tree.alloc_page(0), Some(0));
            add_reference(&mut pools, index, &mut tree);

            tree.finish_va_space_removal(status::BUSY_RETRY, &mut pools, |_, _, _, _| unreachable!(), |_, _| unreachable!());
            assert_eq!(tree.token, 0x100_0000_0001);
            assert_eq!(tree.hold, TreeHold::PendingUnset);
            assert!(!takes_owner_mappings(&tree, 1));

            if replaced {
                assert!(tree.close_owner(&mut pools, |_, _| unreachable!()));
                pools.release_file_pools(1);
                assert_eq!(tree.token, 0x100_0000_0001);
            }
            let current = |_| {
                Some((
                    9,
                    Some(PageDir {
                        address: if replaced { 0x9000 } else { 0x8000 },
                        entries: 512,
                        sysmem: true,
                    }),
                ))
            };
            let mut unsets = 0;
            assert_eq!(
                tree.retry_failed_removal(
                    &mut pools,
                    current,
                    |_| {
                        unsets += 1;
                        status::BUSY_RETRY
                    },
                    |space, gpu, root, sysmem| {
                        assert_eq!((space, gpu, root, sysmem), (9, 3, 0x8000, true));
                        true
                    },
                    |_, _| unreachable!(),
                ),
                Err(status::BUSY_RETRY),
            );
            assert_eq!(tree.hold, TreeHold::PendingUnset);
            assert_eq!(pools.pools.as_slice()[index].tree_refs, 1);
            assert_eq!(
                tree.retry_failed_removal(
                    &mut pools,
                    current,
                    |_| {
                        unsets += 1;
                        status::OK
                    },
                    |space, gpu, root, sysmem| {
                        assert_eq!((space, gpu, root, sysmem), (9, 3, 0x8000, true));
                        false
                    },
                    |gpu, root| {
                        assert_eq!((gpu, root), (3, 0x8000));
                        Err(TIMEOUT)
                    },
                ),
                Err(TIMEOUT),
            );
            assert_eq!(unsets, usize::from(!replaced) * 2);
            assert_eq!(tree.token, 0x100_0000_0001);
            assert_eq!(pools.pools.as_slice()[index].tree_refs, 1);
            assert_eq!(
                tree.retry_failed_removal(
                    &mut pools, |_| unreachable!(), |_| unreachable!(), |_, _, _, _| unreachable!(), |_, _| Ok(()),
                ),
                Ok(()),
            );
            assert!(!tree.active);
            assert_eq!(pools.pools.as_slice()[index].tree_refs, 0);
            assert_eq!(
                pools.release_pool(index, &mut [], |_, _| unreachable!()),
                Ok(())
            );
            pools.pools.clear_and_free();
        }
    }

    #[test]
    fn failed_invalidation_keeps_page_tables_without_semaphore_pools() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = 1;
        tree.rm_space_id = 9;
        tree.gpu_id = 3;
        assert_eq!(tree.alloc_page(0), Some(0));
        tree.root_phys = tree.pages.as_slice()[0].phys;
        let root = tree.root_phys;
        let invalidate = |gpu, address| {
            assert_eq!((gpu, address), (3, root));
            Err(TIMEOUT)
        };

        tree.finish_va_space_removal(status::OK, &mut pools, |_, _, _, _| false, invalidate);
        assert_eq!(tree.hold, TreeHold::PendingInvalidation);
        assert_eq!(
            tree.retry_detached_invalidation(&mut pools, invalidate),
            Err(TIMEOUT)
        );
        assert!(tree.active);
        assert_eq!(tree.pages.len(), 1);
        assert_eq!(
            tree.retry_detached_invalidation(&mut pools, |gpu, address| {
                assert_eq!((gpu, address), (3, root));
                Ok(())
            }),
            Ok(())
        );
        assert!(!tree.active);
        assert!(tree.pages.is_empty());
    }

    #[test]
    fn pending_ga10x_unset_requires_confirmation_without_a_local_directory() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = 1;
        tree.rm_space_id = 9;
        tree.gpu_id = 3;
        assert_eq!(tree.alloc_page(0), Some(0));
        tree.root_phys = tree.pages.as_slice()[0].phys;
        let root = tree.root_phys;
        tree.gsp_backed = true;
        let current = |_| Some((9, None));
        tree.finish_va_space_removal(status::INVALID_STATE, &mut pools, |_, _, _, _| unreachable!(), |_, _| unreachable!());

        for unrelated in [None, Some((10, None))] {
            assert_eq!(
                tree.retry_failed_removal(
                    &mut pools, |_| unrelated, |_| unreachable!(), |_, _, _, _| unreachable!(), |_, _| unreachable!(),
                ),
                Err(status::BUSY_RETRY),
            );
            assert_eq!(tree.hold, TreeHold::PendingUnset);
            assert_eq!(tree.pages.len(), 1);
        }

        assert_eq!(tree.retry_failed_removal(
            &mut pools, current, |token| {
                assert_eq!(token, 1);
                status::INVALID_STATE
            }, |_, _, _, _| unreachable!(), |_, _| unreachable!(),
        ), Err(status::INVALID_STATE));
        assert_eq!(tree.hold, TreeHold::PendingUnset);
        assert!(tree.active);
        assert_eq!(tree.pages.len(), 1);

        assert_eq!(tree.retry_failed_removal(
            &mut pools, current, |token| {
                assert_eq!(token, 1);
                status::OK
            }, |_, _, _, _| true, |_, _| unreachable!(),
        ), Err(status::BUSY_RETRY));
        assert_eq!(tree.hold, TreeHold::PendingRootRetirement);
        assert!(tree.active);
        assert_eq!(tree.pages.len(), 1);

        assert_eq!(tree.retry_failed_removal(
            &mut pools, |_| unreachable!(), |_| unreachable!(), |_, _, _, _| false, |gpu, address| {
                assert_eq!((gpu, address), (3, root));
                Ok(())
            },
        ), Ok(()));
        assert!(!tree.active);
        assert!(tree.pages.is_empty());
    }

    #[test]
    fn successful_unset_holds_a_tree_while_an_rm_channel_uses_its_root() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.token = 1;
        tree.rm_space_id = 9;
        tree.gpu_id = 3;
        tree.root_phys = 0x8000;
        assert_eq!(tree.alloc_page(0), Some(0));

        let uses_root = |id, gpu, root, sysmem| {
            assert_eq!((id, gpu, root, sysmem), (9, 3, 0x8000, true));
            true
        };
        tree.finish_va_space_removal(status::OK, &mut pools, uses_root, |_, _| unreachable!());
        assert_eq!(tree.hold, TreeHold::PendingRootRetirement);
        assert!(tree.close_owner(&mut pools, |_, _| unreachable!()));
        assert_eq!(
            tree.retry_failed_removal(
                &mut pools,
                |_| unreachable!(),
                |_| unreachable!(),
                uses_root,
                |_, _| unreachable!(),
            ),
            Err(status::BUSY_RETRY),
        );
        assert!(tree.active);
        assert_eq!(tree.pages.len(), 1);
        assert_eq!(
            tree.retry_failed_removal(
                &mut pools, |_| unreachable!(), |_| unreachable!(), |_, _, _, _| false, |gpu, root| {
                    assert_eq!((gpu, root), (3, 0x8000));
                    Ok(())
                },
            ),
            Ok(()),
        );
        assert!(!tree.active);
        assert!(tree.pages.is_empty());
    }

    #[test]
    fn close_retries_pending_unset_and_keeps_backing_until_retirement_and_invalidation() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        const TOKEN: u64 = 0x100_0000_0001;
        const ROOT: u64 = 0x8000;
        let mut pools = SemaphorePoolTable::new();
        assert_eq!(pools.alloc(1, PAGE_4K, PAGE_4K), status::OK);
        let index = pools.find_pool(1, PAGE_4K).unwrap();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.token = TOKEN;
        tree.rm_space_id = 9;
        tree.gpu_id = 3;
        tree.root_phys = ROOT;
        assert_eq!(tree.alloc_page(0), Some(0));
        add_reference(&mut pools, index, &mut tree);
        tree.finish_va_space_removal(status::BUSY_RETRY, &mut pools, |_, _, _, _| unreachable!(), |_, _| unreachable!());
        assert!(tree.close_owner(&mut pools, |_, _| unreachable!()));
        assert_eq!(tree.owner, KEPT_OWNER);
        pools.release_file_pools(1);

        let trees = slice::from_mut(&mut tree);
        let mut cursor = 0;
        for (id, address, sysmem, can_unset, in_use, confirmed) in [
            (10, ROOT, true, false, true, false),
            (9, ROOT + PAGE_4K, true, false, true, false),
            (9, ROOT, false, false, true, false),
            (9, ROOT, true, true, true, false),
            (9, ROOT, true, false, false, false),
            (9, ROOT, false, false, false, true),
        ] {
            let mut unsets = 0;
            let mut invalidations = 0;
            assert_eq!(
                retry_pending_tree_removals(trees, &mut pools, &mut cursor, |tree, pools| {
                    tree.retry_failed_removal(
                        pools,
                        |token| {
                            assert_eq!(token, TOKEN);
                            Some((
                                id,
                                Some(PageDir {
                                    address,
                                    entries: 512,
                                    sysmem,
                                }),
                            ))
                        },
                        |token| {
                            assert_eq!(token, TOKEN);
                            unsets += 1;
                            status::OK
                        },
                        |id, gpu, root, sysmem| {
                            assert_eq!((id, gpu, root, sysmem), (9, 3, ROOT, true));
                            in_use
                        },
                        |gpu, root| {
                            assert_eq!((gpu, root), (3, ROOT));
                            invalidations += 1;
                            confirmed.then_some(()).ok_or(TIMEOUT)
                        },
                    )
                }),
                !confirmed,
            );
            assert_eq!(unsets, usize::from(can_unset));
            assert_eq!(invalidations, usize::from(!in_use));
            assert_eq!(trees[0].active, !confirmed);
            let pool = &pools.pools.as_slice()[index];
            assert_eq!(pool.tree_refs, usize::from(!confirmed));
            assert_eq!(pool.pages.is_empty(), confirmed);
        }
        pools.pools.clear_and_free();
    }

    #[test]
    fn page_tables_fall_back_to_system_memory_without_ga10x_video_memory() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.gpu_id = 7;
        let root = unsafe { with_rmapi_lock(|| tree.alloc_page(0)) };
        assert_eq!(root, Some(0));
        let page = tree.pages.as_slice()[0];
        assert!(!page.vid() && !page.cpu.is_null());
        assert!(!tree.root_vid());
        assert_eq!(tree.pde(page.phys, page.vid()), mmu_v2::make_single_pde(page.phys, false));
        tree.destroy(&mut pools);
    }

    #[test]
    fn pending_unset_matches_the_root_aperture() {
        const TOKEN: u64 = 0x100_0000_0001;
        const ROOT: u64 = 0x8000;
        for (root_vid, sysmem, unset) in [(true, false, 1), (true, true, 0), (false, true, 1), (false, false, 0)] {
            let mut pools = SemaphorePoolTable::new();
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.token = TOKEN;
            tree.rm_space_id = 9;
            tree.gpu_id = 3;
            tree.root_phys = ROOT;
            tree.gsp_backed = true;
            tree.hold = TreeHold::PendingUnset;
            assert_eq!(tree.alloc_page(0), Some(0));
            tree.pages.as_mut_slice()[0].vid_gen = u32::from(root_vid);
            let mut unsets = 0;
            assert_eq!(
                tree.retry_failed_removal(
                    &mut pools,
                    |_| Some((9, Some(PageDir { address: ROOT, entries: 512, sysmem }))),
                    |_| {
                        unsets += 1;
                        status::OK
                    },
                    |_, _, _, _| true,
                    |_, _| unreachable!(),
                ),
                Err(status::BUSY_RETRY)
            );
            assert_eq!(unsets, unset, "root_vid {root_vid} sysmem {sysmem}");
            tree.pages.as_mut_slice()[0].vid_gen = 0;
            tree.destroy(&mut pools);
        }
    }

    #[test]
    fn confirmed_invalidation_retires_tree_during_va_space_removal() {
        let mut pools = SemaphorePoolTable::new();
        assert_eq!(pools.alloc(1, PAGE_4K, PAGE_4K), status::OK);
        let index = pools.find_pool(1, PAGE_4K).unwrap();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));
        add_reference(&mut pools, index, &mut tree);

        tree.finish_va_space_removal(status::OK, &mut pools, |_, _, _, _| false, |_, _| Ok(()));
        assert!(!tree.active);
        assert_eq!(pools.pools.as_slice()[index].tree_refs, 0);
        assert_eq!(
            pools.release_pool(index, &mut [], |_, _| unreachable!()),
            Ok(())
        );
        pools.pools.clear_and_free();
    }

    #[test]
    fn closing_file_retires_pending_tree_only_after_checked_invalidation() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        for confirmed_on_close in [true, false] {
            let owner = 1;
            let mut pools = SemaphorePoolTable::new();
            assert_eq!(pools.alloc(owner, PAGE_4K, PAGE_4K), status::OK);
            let index = pools.find_pool(owner, PAGE_4K).unwrap();
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.owner = owner;
            tree.gpu_id = 3;
            tree.root_phys = 0x8000;
            assert_eq!(tree.alloc_page(0), Some(0));
            add_reference(&mut pools, index, &mut tree);
            tree.finish_va_space_removal(status::OK, &mut pools, |_, _, _, _| false, |_, _| Err(TIMEOUT));

            assert_eq!(
                tree.close_owner(&mut pools, |gpu, root| {
                    assert_eq!((gpu, root), (3, 0x8000));
                    confirmed_on_close.then_some(()).ok_or(TIMEOUT)
                }),
                !confirmed_on_close
            );
            pools.release_file_pools(owner);
            assert_eq!(tree.active, !confirmed_on_close);
            if !confirmed_on_close {
                assert_eq!(tree.owner, KEPT_OWNER);
                let trees = slice::from_mut(&mut tree);
                let mut cursor = 0;
                assert!(retry_pending_invalidations(
                    trees,
                    &mut pools,
                    &mut cursor,
                    |_, _| Err(TIMEOUT)
                ));
                assert_eq!(pools.pools.as_slice()[index].tree_refs, 1);
                assert!(!pools.pools.as_slice()[index].pages.is_empty());
                assert!(!retry_pending_invalidations(
                    trees,
                    &mut pools,
                    &mut cursor,
                    |gpu, root| {
                        assert_eq!((gpu, root), (3, 0x8000));
                        Ok(())
                    }
                ));
            }
            assert!(!tree.active);
            assert!(pools.pools.as_slice()[index].pages.is_empty());
            pools.pools.clear_and_free();
        }
    }

    #[test]
    fn detached_invalidation_retries_resume_after_a_bounded_pass() {
        const BATCH: usize = PENDING_TREE_RETRY_BATCH;
        let mut pools = SemaphorePoolTable::new();
        assert_eq!(pools.alloc(1, PAGE_4K, PAGE_4K), status::OK);
        let pool = pools.find_pool(1, PAGE_4K).unwrap();
        let mut trees: [_; BATCH + 2] = core::array::from_fn(|index| {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.root_phys = (index as u64 + 1) * PAGE_4K;
            add_reference(&mut pools, pool, &mut tree);
            tree.finish_va_space_removal(status::OK, &mut pools, |_, _, _, _| false, |_, _| Err(status::BUSY_RETRY));
            tree
        });
        pools.release_file_pools(1);

        let mut cursor = 0;
        let mut calls = 0;
        assert!(retry_pending_invalidations(
            &mut trees,
            &mut pools,
            &mut cursor,
            |_, _| {
                calls += 1;
                Err(status::BUSY_RETRY)
            }
        ));
        assert_eq!(calls, BATCH);
        assert!(trees
            .iter()
            .all(|tree| tree.active && tree.hold == TreeHold::PendingInvalidation));
        assert_eq!(pools.pools.as_slice()[pool].tree_refs, trees.len());

        calls = 0;
        assert!(retry_pending_invalidations(
            &mut trees,
            &mut pools,
            &mut cursor,
            |_, root| {
                let index = (BATCH + calls) % (BATCH + 2);
                assert_eq!(root, (index as u64 + 1) * PAGE_4K);
                calls += 1;
                Ok(())
            }
        ));
        assert_eq!(calls, BATCH);
        assert_eq!(pools.pools.as_slice()[pool].tree_refs, 2);
        assert!(!pools.pools.as_slice()[pool].pages.is_empty());

        assert!(!retry_pending_invalidations(
            &mut trees,
            &mut pools,
            &mut cursor,
            |_, _| Ok(())
        ));
        assert!(trees.iter().all(|tree| !tree.active));
        assert_eq!(pools.pools.as_slice()[pool].tree_refs, 0);
        assert!(pools.pools.as_slice()[pool].pages.is_empty());
        pools.pools.clear_and_free();
    }

    #[test]
    fn unregistered_va_space_retries_invalidation_when_freeing_a_pool() {
        use nv_rs_core::rmapi::status::TIMEOUT;

        let owner = 1;
        let base = PAGE_4K;
        let mut pools = SemaphorePoolTable::new();
        assert_eq!(pools.alloc(owner, base, PAGE_4K), status::OK);
        assert_eq!(pools.alloc(owner, 2 * base, PAGE_4K), status::OK);
        let index = pools.find_pool(owner, base).unwrap();
        let other = pools.find_pool(owner, 2 * base).unwrap();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = owner;
        tree.token = 1;
        tree.gpu_id = 3;
        tree.root_phys = 0x8000;
        assert_eq!(tree.alloc_page(0), Some(0));
        for (pool, va) in [(index, base), (other, 2 * base)] {
            assert!(tree.write_pte_4k(va, 1));
            add_reference(&mut pools, pool, &mut tree);
            assert_eq!(
                tree.unmap_semaphore_pool(pool, &mut pools.pools.as_mut_slice()[pool], |_, _| Err(
                    TIMEOUT
                )),
                Err(TIMEOUT),
            );
        }
        tree.finish_va_space_removal(status::OK, &mut pools, |_, _, _, _| false, |_, _| Err(TIMEOUT));
        assert_eq!(tree.token, 0);
        assert!(!takes_owner_mappings(&tree, owner));

        let trees = slice::from_mut(&mut tree);
        let failures = core::cell::Cell::new(0);
        assert_eq!(
            pools.release_pool(index, trees, |gpu_id, root| {
                assert_eq!((gpu_id, root), (3, 0x8000));
                failures.set(failures.get() + 1);
                Err(TIMEOUT)
            }),
            Err(TIMEOUT),
        );
        assert_eq!(failures.get(), 1);
        assert!(trees[0].active);
        for (pool, va) in [(index, base), (other, 2 * base)] {
            assert_eq!(pools.find_pool(owner, va), Some(pool));
            assert_eq!(pools.pools.as_slice()[pool].tree_refs, 1);
        }

        assert_eq!(pools.release_pool(index, trees, |_, _| Ok(())), Ok(()));
        assert!(!trees[0].active);
        assert!(pools.pools.as_slice()[index].pages.is_empty());
        assert_eq!(pools.find_pool(owner, 2 * base), Some(other));
        assert_eq!(pools.pools.as_slice()[other].tree_refs, 0);
        assert_eq!(
            pools.release_pool(other, trees, |_, _| unreachable!()),
            Ok(())
        );
        assert!(pools.pools.as_slice()[other].pages.is_empty());
        pools.pools.clear_and_free();
    }

    #[test]
    fn closing_pools_remain_allocated_until_their_last_tree_retires() {
        let mut trees = [(1, 1), (1, 2), (2, 2), (2, 3)].map(|(owner, gpu_id)| {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.gpu_id = gpu_id;
            tree.owner = owner;
            tree.hold = TreeHold::Kept;
            assert_eq!(tree.alloc_page(0), Some(0));
            tree
        });
        let mut pools = SemaphorePoolTable::new();
        for (owner, page, mapped_trees) in [
            (1, 1, &[0usize, 1][..]),
            (2, 1, &[2][..]),
            (2, 2, &[3][..]),
            (2, 3, &[][..]),
            (1, 2, &[][..]),
        ] {
            let base = page * PAGE_4K;
            assert_eq!(pools.alloc(owner, base, PAGE_4K), status::OK);
            let index = pools.find_pool(owner, base).unwrap();
            for &tree_index in mapped_trees {
                let tree = &mut trees[tree_index];
                add_reference(&mut pools, index, tree);
                add_reference(&mut pools, index, tree);
            }
        }
        let live_pools = |pools: &SemaphorePoolTable| {
            pools
                .pools
                .iter()
                .enumerate()
                .filter_map(|(index, pool)| {
                    (!pool.pages.is_empty()).then_some((index, pool.tree_refs))
                })
                .collect::<Vec<_>>()
        };

        pools.release_file_pools(1);
        assert_eq!(live_pools(&pools), [(0, 2), (1, 1), (2, 1), (3, 0)]);
        pools.release_file_pools(2);
        assert_eq!(live_pools(&pools), [(0, 2), (1, 1), (2, 1)]);
        retire_page_trees(&mut trees, &mut pools, |tree| tree.gpu_id == 3);
        assert_eq!(live_pools(&pools), [(0, 2), (1, 1)]);

        retire_page_trees(&mut trees, &mut pools, |tree| tree.gpu_id == 2);
        assert_eq!(live_pools(&pools), [(0, 1)]);
        assert!(!trees[1].active);
        assert!(!trees[2].active);

        retire_page_trees(&mut trees, &mut pools, |tree| tree.gpu_id == 1);
        assert!(!trees[0].active);
        assert!(live_pools(&pools).is_empty());
        pools.pools.clear_and_free();
    }

    /// The GA10x kernel-side video memory allocator ([`crate::gsp_route::uvm_pt_alloc`] and its siblings) over
    /// `tables` 4 KiB tables at [`fake_vid_mem::BASE`], with the same half-area rule. Absent until
    /// [`fake_vid_mem::install`], as on a GPU that has none.
    pub(super) mod fake_vid_mem {
        use std::cell::RefCell;
        use std::vec::Vec;

        pub(crate) const BASE: u64 = 0x17_b0a0_0000;
        const WORDS: usize = 512;

        pub(crate) struct Fake {
            gpu: u32,
            pub(crate) generation: u32,
            pub(crate) used: Vec<bool>,
            pub(crate) words: Vec<u64>,
            pub(crate) frees: Vec<u64>,
            pub(crate) fail_writes: bool,
            pub(crate) fail_reads: bool,
        }

        std::thread_local! {
            static FAKE: RefCell<Option<Fake>> = const { RefCell::new(None) };
        }

        /// The allocator; removed when dropped.
        pub(crate) struct Installed;

        impl Drop for Installed {
            fn drop(&mut self) {
                FAKE.with(|fake| *fake.borrow_mut() = None);
            }
        }

        pub(crate) fn install(gpu: u32, generation: u32, tables: usize) -> Installed {
            let fake = Fake {
                gpu,
                generation,
                used: std::vec![false; tables],
                words: std::vec![0; tables * WORDS],
                frees: Vec::new(),
                fail_writes: false,
                fail_reads: false,
            };
            FAKE.with(|slot| *slot.borrow_mut() = Some(fake));
            Installed
        }

        pub(crate) fn with<T>(f: impl FnOnce(&mut Fake) -> T) -> T {
            FAKE.with(|fake| f(fake.borrow_mut().as_mut().unwrap()))
        }

        /// The entry at FB address `pa`.
        pub(crate) fn rd64(pa: u64) -> u64 {
            with(|fake| fake.words[((pa - BASE) / 8) as usize])
        }

        fn on<T>(gpu: u32, f: impl FnOnce(&mut Fake) -> Option<T>) -> Option<T> {
            FAKE.with(|fake| fake.borrow_mut().as_mut().filter(|fake| fake.gpu == gpu).and_then(f))
        }

        /// The BAR1 window of a tree: it reaches whatever fake memory is installed for `gpu` now, as the real one
        /// would reach a new allocator's pages after a re-init.
        #[derive(Clone, Copy)]
        pub(crate) struct PtWindow {
            gpu: u32,
        }

        pub(crate) fn uvm_pt_alloc(gpu: u32, option_sys: bool) -> Option<(u64, u32, PtWindow)> {
            assert!(super::super::rmapi_lock_held(), "allocator read without the RM API lock");
            on(gpu, |fake| {
                let used = fake.used.iter().filter(|&&used| used).count() as u64 * 0x1000;
                let area = fake.used.len() as u64 * 0x1000;
                if !nv_rs_core::uvm::mmu_v2::uvm_pt_in_vidmem(option_sys, true, used, area) {
                    return None;
                }
                let index = fake.used.iter().position(|&used| !used)?;
                fake.used[index] = true;
                fake.words[index * WORDS..][..WORDS].fill(0);
                Some((BASE + index as u64 * 0x1000, fake.generation, PtWindow { gpu }))
            })
        }

        pub(crate) fn uvm_pt_generation(gpu: u32) -> Option<u32> {
            assert!(super::super::rmapi_lock_held(), "allocator read without the RM API lock");
            on(gpu, |fake| Some(fake.generation))
        }

        pub(crate) fn uvm_pt_free(gpu: u32, pa: u64) {
            assert!(super::super::rmapi_lock_held(), "allocator read without the RM API lock");
            on(gpu, |fake| {
                fake.used[((pa - BASE) >> 12) as usize] = false;
                fake.frees.push(pa);
                Some(())
            });
        }

        pub(crate) fn uvm_pt_wr64(window: &PtWindow, pa: u64, v: u64) -> bool {
            on(window.gpu, |fake| {
                let word = usize::try_from(pa.checked_sub(BASE)? / 8).ok().filter(|&word| word < fake.words.len())?;
                (!fake.fail_writes).then(|| fake.words[word] = v)
            })
            .is_some()
        }

        /// [`super::super::vid_pt_rd64`]: the word [`uvm_pt_wr64`] stored, or `None` when [`Fake::fail_reads`] is set
        /// or `pa` is not a word of this allocator. `None` is not a zero word.
        pub(crate) fn uvm_pt_rd64(window: &PtWindow, pa: u64) -> Option<u64> {
            on(window.gpu, |fake| {
                if fake.fail_reads {
                    return None;
                }
                let word = usize::try_from(pa.checked_sub(BASE)? / 8)
                    .ok()
                    .filter(|&word| word < fake.words.len())?;
                Some(fake.words[word])
            })
        }
    }

    /// A tree of `gpu` with its root made under the RM API lock.
    fn tree_with_root(gpu: u32) -> SysmemPageTree {
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.token = 1;
        tree.gpu_id = gpu;
        assert_eq!(unsafe { with_rmapi_lock(|| tree.alloc_page(0)) }, Some(0));
        tree.root_phys = tree.pages.as_slice()[0].phys;
        tree
    }

    /// The PDE under `slot` of directory `parent` (a PD0 slot keeps it in its upper 8 bytes).
    fn pde_of(tree: &SysmemPageTree, parent: usize, slot: usize) -> u64 {
        let page = tree.pages.as_slice()[parent];
        let offset = if page.level == 3 { slot * 16 + 8 } else { slot * 8 };
        if page.vid() {
            fake_vid_mem::rd64(page.phys + offset as u64)
        } else {
            unsafe { *page.cpu.cast::<u64>().add(offset / 8) }
        }
    }

    #[test]
    fn video_memory_page_tables_fall_back_to_system_memory_at_half_the_area() {
        const GPU: u32 = 7;
        let _vid = fake_vid_mem::install(GPU, 1, 8);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        assert!(tree.root_vid());
        let mapped = unsafe {
            with_rmapi_lock(|| tree.map_page_4k(0x2_0000_0000, 0x1234_5000, false, Protection::ReadWriteAtomic, false))
        };
        assert!(mapped);
        // Root and the next three tables fill half the area; the PTE table is the fallback.
        let vid: std::vec::Vec<bool> = tree.pages.iter().map(PtPage::vid).collect();
        assert_eq!(vid, [true, true, true, true, false]);
        let mut links = 0;
        for parent in 0..tree.pages.len() {
            for (slot, &child) in tree.children(parent).iter().enumerate().filter(|(_, child)| **child != 0) {
                let child = tree.pages.as_slice()[child as usize];
                let pde = pde_of(&tree, parent, slot);
                let aperture = if child.vid() {
                    mmu_v2::PDE_APERTURE_VIDEO_MEMORY
                } else {
                    mmu_v2::PDE_APERTURE_SYSTEM_COHERENT_MEMORY
                };
                assert_eq!(pde & (3 << 1), aperture, "parent {parent} slot {slot}");
                assert_eq!(pde, mmu_v2::make_single_pde(child.phys, child.vid()));
                links += 1;
            }
        }
        assert_eq!(links, 4);
        let tables: std::vec::Vec<u64> = tree.pages.iter().filter(|page| page.vid()).map(|page| page.phys).collect();
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        fake_vid_mem::with(|fake| {
            assert_eq!(fake.frees, tables);
            assert!(fake.used.iter().all(|&used| !used));
        });
    }

    const SENTINEL: u64 = 0x5e47_1e1a_5e47_1e1a;

    #[test]
    fn tables_lost_with_the_allocator_are_not_written_into_its_successor() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        const VA2: u64 = VA + (1 << 38);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = {
            let _vid = fake_vid_mem::install(GPU, 1, 16);
            let mut tree = tree_with_root(GPU);
            let mapped = unsafe {
                with_rmapi_lock(|| tree.map_page_4k(VA, 0x1234_5000, false, Protection::ReadWriteAtomic, false))
            };
            assert!(mapped && tree.pages.iter().all(PtPage::vid));
            // An `.mmap` mapping: its new tables are in system memory, under the video memory ones.
            assert!(tree.map_page_4k(VA2, 0x1234_5000, false, Protection::ReadWriteAtomic, false));
            // GA10x `end`, under the node lock and then the UVM lock, before `mem.fini`.
            unsafe { with_rmapi_lock(|| lose_vid_area(slice::from_mut(&mut tree), GPU)) };
            tree
        };
        // Resume: a new allocator hands the same pages to someone else.
        let _vid = fake_vid_mem::install(GPU, 2, 16);
        fake_vid_mem::with(|fake| fake.words.fill(SENTINEL));
        let map = |tree: &mut SysmemPageTree, va| tree.map_page_4k(va, 0x1234_6000, false, Protection::ReadWriteAtomic, false);
        assert!(!map(&mut tree, VA + PAGE_4K));
        // Its tables are all there in system memory, but the GPU walks a lost root.
        assert!(!map(&mut tree, VA2 + PAGE_4K));
        assert!(tree.write_pte_2m(VA2 + PAGE_2M, 1) == HugeMapResult::NoMemory);
        assert!(!unsafe { with_rmapi_lock(|| map(&mut tree, VA + 2 * PAGE_4K)) });
        tree.unmap_page_4k(VA);
        tree.unmap_range(VA, PAGE_2M);
        unsafe { with_rmapi_lock(|| tree.unmap_page_4k(VA)) };
        assert!(!tree.write64(0, 0, 0));
        fake_vid_mem::with(|fake| assert!(fake.words.iter().all(|&word| word == SENTINEL)));
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        fake_vid_mem::with(|fake| {
            assert!(fake.frees.is_empty());
            assert!(fake.words.iter().all(|&word| word == SENTINEL));
        });
    }

    #[test]
    fn write_to_a_table_of_an_earlier_allocator_is_refused_under_the_lock() {
        const GPU: u32 = 7;
        let _vid = fake_vid_mem::install(GPU, 1, 8);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        fake_vid_mem::with(|fake| {
            fake.generation = 2;
            fake.words.fill(SENTINEL);
        });
        assert!(!unsafe { with_rmapi_lock(|| tree.write64(0, 0, 0)) });
        // A table from the new allocator moves the tree's area on; the root stays refused without the lock too.
        let mapped = unsafe {
            with_rmapi_lock(|| tree.map_page_4k(0x2_0000_0000, 0x1234_5000, false, Protection::ReadWriteAtomic, false))
        };
        assert!(!mapped && tree.vid.is_some_and(|area| area.generation == 2));
        assert!(!tree.write64(0, 0, 0));
        fake_vid_mem::with(|fake| assert!(fake.words[..512].iter().all(|&word| word == SENTINEL)));
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    #[test]
    fn mmap_path_maps_under_a_video_memory_root_without_the_rmapi_lock() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        // `.mmap` holds only the UVM lock: the fake asserts if GA10x allocator state is read.
        assert!(tree.map_page_4k(VA, 0x1234_5000, false, Protection::ReadWriteAtomic, false));
        let vid: std::vec::Vec<bool> = tree.pages.iter().map(PtPage::vid).collect();
        assert_eq!(vid, [true, false, false, false, false]);
        let (i3, ..) = tree.indices(VA);
        let child = tree.pages.as_slice()[tree.find_child(0, i3).unwrap()];
        assert_eq!(pde_of(&tree, 0, usize::from(i3)), mmu_v2::make_single_pde(child.phys, false));
        assert_ne!(read_pte(&tree, VA), 0);
        // `vm_ops->close`
        tree.unmap_range(VA, PAGE_4K);
        assert_eq!(read_pte(&tree, VA), 0);
        let root = tree.root_phys;
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        fake_vid_mem::with(|fake| assert_eq!(fake.frees, [root]));
    }

    #[test]
    fn video_memory_page_table_of_an_earlier_allocator_is_left_not_freed() {
        const GPU: u32 = 7;
        let _vid = fake_vid_mem::install(GPU, 1, 8);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        assert!(tree.root_vid());
        // The GPU's allocator was torn down and made again: the table is not its.
        fake_vid_mem::with(|fake| {
            fake.generation = 2;
            fake.used.fill(false);
        });
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        assert!(!tree.active);
        fake_vid_mem::with(|fake| assert!(fake.frees.is_empty()));
    }

    #[test]
    fn video_memory_page_table_is_not_freed_without_the_rmapi_lock() {
        const GPU: u32 = 7;
        let _vid = fake_vid_mem::install(GPU, 1, 8);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        assert!(tree.root_vid());
        tree.destroy(&mut pools);
        assert!(!tree.active);
        fake_vid_mem::with(|fake| assert!(fake.frees.is_empty() && fake.used[0]));
    }

    #[test]
    fn dropped_video_memory_page_table_write_fails_the_mapping() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        let failures = PT_WRITE_FAILURES.load(core::sync::atomic::Ordering::Relaxed);
        assert!(!tree.write64(0, 0x1000, 1));
        assert!(!tree.write64(9, 0, 1));
        fake_vid_mem::with(|fake| fake.fail_writes = true);
        let map = |tree: &mut SysmemPageTree| unsafe {
            with_rmapi_lock(|| tree.map_page_4k(VA, 0x1234_5000, false, Protection::ReadWriteAtomic, false))
        };
        assert!(!map(&mut tree));
        assert!(PT_WRITE_FAILURES.load(core::sync::atomic::Ordering::Relaxed) >= failures + 3);
        // The table whose PDE did not land is unlinked, so the next walk links one again.
        assert!(tree.children(0).iter().all(|&child| child == 0));
        fake_vid_mem::with(|fake| fake.fail_writes = false);
        assert!(map(&mut tree));
        let (i3, ..) = tree.indices(VA);
        let child = tree.find_child(0, i3).unwrap();
        let child_phys = tree.pages.as_slice()[child].phys;
        assert_eq!(pde_of(&tree, 0, usize::from(i3)), mmu_v2::make_single_pde(child_phys, true));
        // Every table is there and in video memory: only the PTE write is left to fail.
        assert!(tree.pages.iter().all(PtPage::vid));
        fake_vid_mem::with(|fake| fake.fail_writes = true);
        assert!(!map(&mut tree));
        fake_vid_mem::with(|fake| fake.fail_writes = false);
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    #[cfg(feature = "host")]
    #[test]
    fn video_memory_root_another_handle_of_the_space_holds_is_not_freed() {
        use nv_rs_abi::{CardInfo, Wire};
        use nv_rs_core::rmapi::{
            channel::NoEngine,
            gpu::{Bound, GpuFacts},
            memory::NoOs,
            server::{Caller, ObjectRef, Objects, Scope},
            system::Gpu,
            vaspace::FLAG_EXTERNALLY_OWNED,
        };
        const GPU: u32 = 0x0300;
        let (client, dev, vas, alias) = (1u32, 2u32, 3u32, 4u32);
        let _engines = crate::rmapi_node::lock_test_engine_pool();
        let rm = crate::rmapi_node::test_rmapi_node();
        let space_id = {
            let node = unsafe { &mut *rm.node };
            let mut card = CardInfo::decode(&[0; CardInfo::SIZE]).unwrap();
            card.gpu_id = GPU;
            let facts = Some(GpuFacts::new(0x1400_00a1, 0x1db5_10de, 0, 0));
            node.gpus.add(Gpu { card, extra: 0, excluded: false, attached: None, facts, opens: 0 }).unwrap();
            node.gpus.open(0).unwrap();
            let mut bound = Bound {
                classes: &mut node.classes,
                gpus: &mut node.gpus,
                os: &mut NoOs,
                engine: &mut NoEngine,
                nested: &mut [],
            };
            let caller = Caller { owner: 1, pid: 0, admin: true, gpu_access: 1, pinned: false };
            let scope = Scope { caller: &caller, owner_of: &|_| Some(1), isolation_of: &|_| Some(1), internal: &|_, _| None };
            let mut construct = |parent, handle, class, params: &mut [u8]| {
                let object = ObjectRef { client, handle, parent, class, internal_class: class };
                let resource = nv_rs_core::resources::lookup(class).unwrap();
                assert_eq!(bound.construct(&object, resource, params, &scope), status::OK);
            };
            construct(client, dev, 0x80, &mut [0; 0x38]);
            let mut params = [0; 0x38];
            params[4..8].copy_from_slice(&FLAG_EXTERNALLY_OWNED.to_le_bytes());
            construct(dev, vas, 0x90f1, &mut params);
            assert_eq!(node.classes.dup_space(client, vas, client, alias), status::OK);
            node.classes.space_id_of(client, vas)
        };
        assert_ne!(space_id, 0);

        let _vid = fake_vid_mem::install(GPU, 1, 8);
        let mut pools = SemaphorePoolTable::new();
        let mut tree = tree_with_root(GPU);
        tree.rm_space_id = space_id;
        assert!(tree.root_vid());
        let root = PageDir { address: tree.root_phys, entries: 512, sysmem: false };
        let set = |dir| unsafe { (*rm.node).classes.set_page_directory(client, alias, dir) };
        assert_eq!(set(Some(root)), status::OK);

        unsafe {
            with_rmapi_lock(|| tree.finish_va_space_removal(status::OK, &mut pools, rm_root_in_use, |_, _| Ok(())))
        };
        assert_eq!(tree.hold, TreeHold::PendingRootRetirement);
        let retry = |tree: &mut SysmemPageTree, pools: &mut SemaphorePoolTable| unsafe {
            with_rmapi_lock(|| {
                tree.retry_failed_removal(pools, |_| unreachable!(), |_| unreachable!(), rm_root_in_use, |gpu, address| {
                    assert_eq!((gpu, address), (GPU, root.address));
                    Ok(())
                })
            })
        };
        assert_eq!(retry(&mut tree, &mut pools), Err(status::BUSY_RETRY));
        assert!(tree.active);
        assert_eq!(tree.pages.len(), 1);
        fake_vid_mem::with(|fake| assert!(fake.frees.is_empty()));

        assert_eq!(set(None), status::OK);
        assert_eq!(retry(&mut tree, &mut pools), Ok(()));
        assert!(!tree.active);
        fake_vid_mem::with(|fake| assert_eq!(fake.frees, [root.address]));
    }

    #[test]
    fn a_video_table_the_tree_could_not_keep_leaves_it_without_video_memory() {
        const GPU: u32 = 7;
        let mut pools = SemaphorePoolTable::new();
        // Made with no allocator: every table in system memory.
        let mut tree = tree_with_root(GPU);
        while tree.pages.len() < tree.pages.cap() {
            assert!(tree.alloc_page(4).is_some());
        }
        assert!(tree.vid.is_none());
        let _vid = fake_vid_mem::install(GPU, 1, 8);
        {
            let _oom = crate::kernel_vec::test_oom::FailAfterGuard::fail_after(0);
            assert_eq!(unsafe { with_rmapi_lock(|| tree.alloc_page(4)) }, None);
        }
        fake_vid_mem::with(|fake| assert_eq!(fake.frees, [fake_vid_mem::BASE]));
        assert!(tree.vid.is_none());
        unsafe { with_rmapi_lock(|| lose_vid_area(slice::from_mut(&mut tree), GPU)) };
        assert!(!tree.vid_lost);
        assert!(tree.map_page_4k(0x2_0000_0000, 0x1234_5000, false, Protection::ReadWriteAtomic, false));
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    #[test]
    fn a_tree_that_lost_its_video_memory_is_left_out_of_owner_wide_mappings() {
        const GPU: u32 = 7;
        let mut pools = SemaphorePoolTable::new();
        let mut trees = {
            let _vid = fake_vid_mem::install(GPU, 1, 8);
            [tree_with_root(GPU), tree_with_root(GPU + 1)]
        };
        unsafe { with_rmapi_lock(|| lose_vid_area(&mut trees, GPU)) };
        assert!(trees[0].vid_lost && !trees[1].vid_lost);
        assert!(!takes_owner_mappings(&trees[0], 1));
        assert!(takes_owner_mappings(&trees[1], 1));
        // A request for the lost tree itself still fails.
        assert!(!trees[0].map_page_4k(0x2_0000_0000, 0x1234_5000, false, Protection::ReadWriteAtomic, false));
        for tree in &mut trees {
            unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
        }
    }

    // `Some(true)`: [`Pde0Slot::invalidate`] completes without a GPU. `None`: the real flush.
    std::thread_local! {
        pub(super) static SPLIT_TLB_OK: core::cell::Cell<Option<bool>> = const { core::cell::Cell::new(None) };
    }

    struct SplitTlbOk;
    impl Drop for SplitTlbOk {
        fn drop(&mut self) {
            SPLIT_TLB_OK.with(|ok| ok.set(None));
        }
    }

    /// Host stand-in for two completed split invalidates. Dropped at the end of the test.
    fn allow_split_tlb() -> SplitTlbOk {
        SPLIT_TLB_OK.with(|ok| ok.set(Some(true)));
        SplitTlbOk
    }

    fn pte_2m(phys: u64) -> u64 {
        mmu_v2::make_pte_4k_kind(phys, false, Protection::ReadWriteAtomic, false, mmu_v2::PTE_KIND_PITCH)
    }

    /// Word `index` of table `table`. Video-memory tables are read from [`fake_vid_mem`], not through `read64`.
    fn table_word(tree: &SysmemPageTree, table: usize, index: u16) -> u64 {
        let page = tree.pages.as_slice()[table];
        let offset = u32::from(index) * 8;
        if page.vid() {
            fake_vid_mem::rd64(page.phys + u64::from(offset))
        } else {
            unsafe { *page.cpu.cast::<u64>().add(usize::from(index)) }
        }
    }

    /// A video-memory tree whose PDE0 holds a valid 2 MiB PTE at `va` (2 MiB aligned).
    fn tree_with_vid_2m(gpu: u32, va: u64, pte: u64) -> (SysmemPageTree, SemaphorePoolTable) {
        let mut tree = tree_with_root(gpu);
        assert_eq!(unsafe { with_rmapi_lock(|| tree.write_pte_2m(va, pte)) }, HugeMapResult::Mapped);
        let p0 = tree.find_dir0(va).unwrap();
        let page = tree.pages.as_slice()[p0];
        assert!(page.vid() && page.cpu.is_null(), "PDE0 is not a video-memory table");
        let slot = tree.indices(va).3;
        assert_eq!(fake_vid_mem::rd64(page.phys + u64::from(slot) * 16), pte);
        (tree, SemaphorePoolTable::new())
    }

    /// Map a 2 MiB page in video memory, then write one 4 KiB PTE inside it. The other 511 entries keep the
    /// original pages. Fails while `read64` returns 0 for a null `cpu`: that write takes the empty-entry path
    /// and drops the other pages.
    #[test]
    fn video_pde0_write_4k_splits_and_keeps_the_other_pages() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let _tlb = allow_split_tlb();
        let pte = pte_2m(0x20_0000);
        let (mut tree, mut pools) = tree_with_vid_2m(GPU, VA, pte);
        let new_pte = pte_2m(0x99_0000);
        let result = unsafe {
            with_rmapi_lock(|| {
                let p0 = tree.find_dir0(VA).unwrap();
                let slot = tree.indices(VA).3;
                let mut entry = Pde0Slot::new(&mut tree, p0, slot, SplitTlb::Locked);
                let result = pde0_split::write_4k(&mut entry, 7, new_pte);
                assert!(entry.landed);
                result
            })
        };
        assert_eq!(result, Write4k::Split);
        let table = tree.find_child(tree.find_dir0(VA).unwrap(), tree.indices(VA).3).unwrap();
        for i in 0..512u16 {
            let want = if i == 7 { new_pte } else { mmu_v2::split_2m_pte(pte, usize::from(i)) };
            assert_eq!(table_word(&tree, table, i), want, "page {i}");
        }
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    /// Map a 2 MiB page, unmap one 4 KiB page inside it, then split by writing a different page. The unmapped
    /// page is the only inherited page cleared. Fails while `read64` returns 0: the unmap is `NotMapped` and
    /// the later write does not keep the other pages.
    #[test]
    fn video_pde0_unmap_4k_is_cleared_by_the_split() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let _tlb = allow_split_tlb();
        let pte = pte_2m(0x20_0000);
        let (mut tree, mut pools) = tree_with_vid_2m(GPU, VA, pte);
        let unmapped = unsafe {
            with_rmapi_lock(|| {
                let p0 = tree.find_dir0(VA).unwrap();
                let slot = tree.indices(VA).3;
                let mut entry = Pde0Slot::new(&mut tree, p0, slot, SplitTlb::Locked);
                pde0_split::unmap_4k(&mut entry, 7)
            })
        };
        assert_eq!(unmapped, pde0_split::Unmap4k::Recorded);
        assert!(tree.find_child(tree.find_dir0(VA).unwrap(), tree.indices(VA).3).is_none());
        let new_pte = pte_2m(0x99_0000);
        let result = unsafe {
            with_rmapi_lock(|| {
                let p0 = tree.find_dir0(VA).unwrap();
                let slot = tree.indices(VA).3;
                let mut entry = Pde0Slot::new(&mut tree, p0, slot, SplitTlb::Locked);
                let result = pde0_split::write_4k(&mut entry, 3, new_pte);
                assert!(entry.landed);
                result
            })
        };
        assert_eq!(result, Write4k::Split);
        let table = tree.find_child(tree.find_dir0(VA).unwrap(), tree.indices(VA).3).unwrap();
        for i in 0..512u16 {
            let want = match i {
                3 => new_pte,
                7 => 0,
                _ => mmu_v2::split_2m_pte(pte, usize::from(i)),
            };
            assert_eq!(table_word(&tree, table, i), want, "page {i}");
        }
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    /// A video read that fails is not an empty PDE0. `write_4k` and `unmap_4k` return an error and leave the
    /// 2 MiB PTE where it was.
    #[test]
    fn video_pde0_unreadable_refuses_write_4k_and_unmap_4k() {
        const GPU: u32 = 7;
        const VA: u64 = 0x2_0000_0000;
        let _vid = fake_vid_mem::install(GPU, 1, 16);
        let pte = pte_2m(0x20_0000);
        let (mut tree, mut pools) = tree_with_vid_2m(GPU, VA, pte);
        let before = fake_vid_mem::with(|fake| fake.words.clone());
        let pages = tree.pages.len();
        fake_vid_mem::with(|fake| fake.fail_reads = true);
        let (wrote, unmapped) = unsafe {
            with_rmapi_lock(|| {
                let p0 = tree.find_dir0(VA).unwrap();
                let slot = tree.indices(VA).3;
                let mut entry = Pde0Slot::new(&mut tree, p0, slot, SplitTlb::Locked);
                let wrote = pde0_split::write_4k(&mut entry, 7, pte_2m(0x99_0000));
                let unmapped = pde0_split::unmap_4k(&mut entry, 7);
                (wrote, unmapped)
            })
        };
        assert_eq!(wrote, Write4k::Unreadable);
        assert_eq!(unmapped, pde0_split::Unmap4k::Unreadable);
        assert_eq!(tree.pages.len(), pages);
        fake_vid_mem::with(|fake| assert_eq!(fake.words, before));
        unsafe { with_rmapi_lock(|| tree.destroy(&mut pools)) };
    }

    std::thread_local! {
        static TLB_FLUSHES: core::cell::RefCell<std::vec::Vec<(u32, bool)>> =
            const { core::cell::RefCell::new(std::vec::Vec::new()) };
        static TLB_FLUSH_OK: core::cell::Cell<bool> = const { core::cell::Cell::new(true) };
        /// When set, [`managed_tlb_flushed`] calls `flush_gpu_tlb` instead of the stub.
        pub(super) static REAL_GPU_TLB_FLUSH: core::cell::Cell<bool> =
            const { core::cell::Cell::new(false) };
    }

    /// [`managed_tlb_flushed`]: records the flush and returns what the test set.
    pub(super) fn managed_tlb_flush(gpu_id: u32, rmapi_lock_held: bool) -> bool {
        TLB_FLUSHES.with(|flushes| flushes.borrow_mut().push((gpu_id, rmapi_lock_held)));
        TLB_FLUSH_OK.with(core::cell::Cell::get)
    }

    #[test]
    fn managed_backing_stays_pending_until_a_tlb_flush_is_confirmed() {
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.gpu_id = 3;
        assert_eq!(tree.alloc_page(0), Some(0));
        assert_eq!(trees.push(tree), Some(0));
        let cpu_pages = unsafe { nv_rs_uvm_kvzalloc(mem::size_of::<*mut c_void>()) }.cast::<*mut c_void>();
        let (mut phys, mut cpu) = (0, ptr::null_mut());
        assert_eq!(unsafe { nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu) }, 0);
        unsafe { cpu_pages.write(cpu) };
        let range = ManagedRange {
            active: true,
            pending_free: false,
            owner: 1,
            closed_owner: 0,
            base: 0x2_0000_0000,
            pages: 1,
            cpu_pages,
        };
        let slot = ranges.push(range).unwrap();

        // Release flush times out. The worker's first flush does too, and asks to be run again.
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        free_managed_range_slot(&mut ranges.as_mut_slice()[slot], true);
        assert!(unsafe { nv_rs_uvm_drain_deferred_frees() });
        let kept = ranges.as_slice()[slot];
        assert!(kept.pending_free && kept.cpu_pages == cpu_pages);
        assert!(TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));

        // A confirmed flush frees the page and tells the worker to stop.
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        assert!(!unsafe { nv_rs_uvm_drain_deferred_frees() });
        let freed = ranges.as_slice()[slot];
        assert!(!freed.pending_free && freed.cpu_pages.is_null());
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));
        assert_eq!(
            MANAGED_FLUSH_TRIES_LEFT.load(core::sync::atomic::Ordering::Acquire),
            MANAGED_FLUSH_WORKER_TRIES
        );
        assert_eq!(TLB_FLUSHES.with(|flushes| flushes.take()), [(3, true); 3]);

        // A flush that keeps failing stops the worker after the bound. The page stays.
        TLB_FLUSH_OK.with(|ok| ok.set(false));
        let (stuck, stuck_pages) = push_managed_page(ranges, 1, 0x2_0000_1000);
        free_managed_range_slot(&mut ranges.as_mut_slice()[stuck], true);
        for _ in 0..MANAGED_FLUSH_WORKER_TRIES {
            assert!(unsafe { nv_rs_uvm_drain_deferred_frees() });
        }
        assert!(!unsafe { nv_rs_uvm_drain_deferred_frees() });
        assert!(!unsafe { nv_rs_uvm_drain_deferred_frees() });
        let held = ranges.as_slice()[stuck];
        assert!(held.pending_free && held.cpu_pages == stuck_pages);
        assert!(TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));

        // A later free arms the worker again. A confirmed flush then frees what was held.
        let (again, again_pages) = push_managed_page(ranges, 1, 0x2_0000_2000);
        free_managed_range_slot(&mut ranges.as_mut_slice()[again], true);
        assert!(unsafe { nv_rs_uvm_drain_deferred_frees() });
        assert!(ranges.as_slice()[stuck].cpu_pages == stuck_pages);
        assert!(ranges.as_slice()[again].cpu_pages == again_pages);
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        assert!(!unsafe { nv_rs_uvm_drain_deferred_frees() });
        assert!(ranges.as_slice()[stuck].cpu_pages.is_null());
        assert!(ranges.as_slice()[again].cpu_pages.is_null());
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));

        ranges.clear_and_free();
        let mut pools = SemaphorePoolTable::new();
        trees.as_mut_slice()[0].destroy(&mut pools);
        trees.clear_and_free();
    }

    fn push_managed_page(
        ranges: &mut KernelVec<ManagedRange>,
        owner: usize,
        base: u64,
    ) -> (usize, *mut *mut c_void) {
        let cpu_pages =
            unsafe { nv_rs_uvm_kvzalloc(mem::size_of::<*mut c_void>()) }.cast::<*mut c_void>();
        let (mut phys, mut cpu) = (0, ptr::null_mut());
        assert_eq!(unsafe { nv_rs_uvm_alloc_pt_page(&mut phys, &mut cpu) }, 0);
        unsafe { cpu_pages.write(cpu) };
        let range = ManagedRange {
            active: true,
            pending_free: false,
            owner,
            closed_owner: 0,
            base,
            pages: 1,
            cpu_pages,
        };
        (ranges.push(range).unwrap(), cpu_pages)
    }

    /// Drops the real-flush flag, releases a page the drain kept, and clears the globals these tests use.
    struct RealFlushGuard;
    impl Drop for RealFlushGuard {
        fn drop(&mut self) {
            release_real_flush_fixture();
        }
    }

    fn release_real_flush_fixture() {
        REAL_GPU_TLB_FLUSH.with(|flag| flag.set(false));
        TLB_FLUSH_OK.with(|ok| ok.set(true));
        TLB_FLUSHES.with(|flushes| flushes.borrow_mut().clear());
        arm_managed_flush_worker();
        let _ = unsafe { nv_rs_uvm_drain_deferred_frees() };
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        ranges.clear_and_free();
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let mut pools = SemaphorePoolTable::new();
        for tree in trees.as_mut_slice() {
            if tree.active {
                tree.destroy(&mut pools);
            }
        }
        trees.clear_and_free();
        crate::ga10x::reset_slots_for_test();
        TLB_FLUSH_PENDING.store(false, core::sync::atomic::Ordering::Release);
    }

    /// An active tree plus one managed page already waiting on a confirmed flush for `owner`.
    fn stage_pending_managed_for_owner(gpu_id: u32, owner: usize) -> *mut *mut c_void {
        let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
        let ranges = unsafe { &mut *ptr::addr_of_mut!(MANAGED_RANGES) };
        assert!(trees.is_empty() && ranges.is_empty());
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = owner;
        tree.gpu_id = gpu_id;
        assert_eq!(tree.alloc_page(0), Some(0));
        tree.root_phys = 0x1000;
        assert_eq!(trees.push(tree), Some(0));
        let (slot, pages) = push_managed_page(ranges, owner, 0x2_0000_0000);
        let range = &mut ranges.as_mut_slice()[slot];
        range.active = false;
        range.pending_free = true;
        TLB_FLUSH_PENDING.store(true, core::sync::atomic::Ordering::Release);
        arm_managed_flush_worker();
        TLB_FLUSHES.with(|flushes| flushes.borrow_mut().clear());
        pages
    }

    fn stage_pending_managed(gpu_id: u32) -> *mut *mut c_void {
        stage_pending_managed_for_owner(gpu_id, 1)
    }

    fn pending_page_kept(pages: *mut *mut c_void) -> bool {
        let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let kept = ranges.as_slice()[0];
        kept.pending_free
            && kept.cpu_pages == pages
            && TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire)
            && TLB_FLUSHES.with(|flushes| flushes.borrow().is_empty())
    }

    #[test]
    fn unconfirmed_none_flush_keeps_tlb_pending_and_managed_backing() {
        const GPU: u32 = 0x00e1;
        let _guard = RealFlushGuard;
        crate::ga10x::reset_slots_for_test();
        REAL_GPU_TLB_FLUSH.with(|flag| flag.set(true));

        // No GA10x slot: `ga10x_flush` is `None`, and there is no pre-GSP engine to flush.
        let pages = stage_pending_managed(GPU);
        let retry = unsafe { nv_rs_uvm_drain_deferred_frees() };
        assert!(
            pending_page_kept(pages),
            "unconfirmed flush cleared pending backing"
        );
        assert!(retry);

        // Slot left ACTIVE (`ENDING`) and the stop is not finished. Same rule.
        release_real_flush_fixture();
        crate::ga10x::set_gsp_slot_for_test(GPU, false);
        REAL_GPU_TLB_FLUSH.with(|flag| flag.set(true));
        let pages = stage_pending_managed(GPU);
        let retry = unsafe { nv_rs_uvm_drain_deferred_frees() };
        assert!(
            pending_page_kept(pages),
            "unconfirmed flush cleared pending backing"
        );
        assert!(retry);

        // A FREE slot is not a confirmed flush. Same rule.
        release_real_flush_fixture();
        crate::ga10x::set_gsp_slot_for_test(GPU, true);
        REAL_GPU_TLB_FLUSH.with(|flag| flag.set(true));
        let pages = stage_pending_managed(GPU);
        let retry = unsafe { nv_rs_uvm_drain_deferred_frees() };
        assert!(
            pending_page_kept(pages),
            "unconfirmed flush cleared pending backing"
        );
        assert!(retry);
    }

    static mut FILE_CLOSE_FIXTURE: UvmFile = UvmFile::new();

    /// Unconfirmed flush keeps the page. `nv_rs_uvm_file_release` returns it only once the tree
    /// is retired: `release_file` ends in `drain_deferred_tlb_and_frees`, which frees pending
    /// backing when no active tree still fails its flush. A completed close reaches
    /// `SysmemPageTree::destroy` only after that flush is confirmed, so release while the tree
    /// is still active must keep the page.
    #[test]
    fn unconfirmed_flush_keeps_backing_and_file_close_releases_it() {
        const GPU: u32 = 0x00e1;
        let _guard = RealFlushGuard;
        crate::ga10x::reset_slots_for_test();
        REAL_GPU_TLB_FLUSH.with(|flag| flag.set(true));
        let file_ptr = ptr::addr_of_mut!(FILE_CLOSE_FIXTURE);
        let pages = stage_pending_managed_for_owner(GPU, file_ptr as usize);
        assert!(unsafe { nv_rs_uvm_drain_deferred_frees() });
        assert!(
            pending_page_kept(pages),
            "unconfirmed flush cleared pending backing"
        );

        unsafe { nv_rs_uvm_file_release(file_ptr) };
        assert!(
            pending_page_kept(pages),
            "file release freed backing while its tree was still active"
        );
        {
            let trees = unsafe { &*ptr::addr_of!(PAGE_TREES) };
            let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
            assert_eq!(trees.as_slice()[0].owner, KEPT_OWNER);
            assert_ne!(trees.as_slice()[0].closed_owner, 0);
            assert_eq!(ranges.as_slice()[0].owner, KEPT_OWNER);
            assert_eq!(
                ranges.as_slice()[0].closed_owner,
                trees.as_slice()[0].closed_owner
            );
        }

        {
            let trees = unsafe { &mut *ptr::addr_of_mut!(PAGE_TREES) };
            let pools = unsafe { &mut *ptr::addr_of_mut!(SEM_POOLS) };
            trees.as_mut_slice()[0].destroy(pools);
        }
        unsafe { nv_rs_uvm_file_release(file_ptr) };
        let ranges = unsafe { &*ptr::addr_of!(MANAGED_RANGES) };
        let freed = ranges.as_slice()[0];
        assert!(
            !freed.pending_free && freed.cpu_pages.is_null(),
            "file close did not release backing"
        );
        assert!(!TLB_FLUSH_PENDING.load(core::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn pending_split_invalidate_is_isolated_per_pde0_slot_and_clears_on_root_invalidate() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        // Populate two distinct PDE0 windows: slot 0 (`va_a = 0`) with a 2 MiB PTE, and
        // slot 1 (`va_b = 2 MiB`) with an existing 4 KiB subtable. Also a 3rd window (`va_c = 4 MiB`).
        let va_a = 0u64;
        let va_b = PAGE_2M;
        let va_c = 2 * PAGE_2M;
        assert_eq!(
            tree.write_pte_2m(
                va_a,
                mmu_v2::make_pte_4k_kind(
                    0x10_0000,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                ),
            ),
            HugeMapResult::Mapped
        );
        assert!(tree.write_pte_4k(
            va_b,
            mmu_v2::make_pte_4k_kind(
                0x20_0000,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_PITCH,
            ),
        ));
        assert_eq!(
            tree.write_pte_2m(
                va_c,
                mmu_v2::make_pte_4k_kind(
                    0x30_0000,
                    false,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                ),
            ),
            HugeMapResult::Mapped
        );

        let p0 = tree.find_dir0(va_a).unwrap();
        let slot_a = tree.indices(va_a).3;
        let slot_b = tree.indices(va_b).3;
        let slot_c = tree.indices(va_c).3;
        assert_ne!(slot_a, slot_b);
        assert_ne!(slot_a, slot_c);

        // Simulate a failed 2nd split invalidate on slot A only.
        tree.set_pending_split_slot(p0, slot_a, true);
        assert!(tree.pending_split_slot(p0, slot_a));
        assert!(!tree.pending_split_slot(p0, slot_b));

        // Replayable-fault style write (`SplitTlb::Unavailable`) into unrelated slot B's 4 KiB
        // table must succeed without requiring split privileges.
        assert!(tree.map_page_4k_in(
            va_b + PAGE_4K,
            0x20_1000,
            Protection::ReadWriteAtomic,
            false,
            SplitTlb::Unavailable,
        ));
        assert!(tree.pending_split_slot(p0, slot_a));

        // A table-less `unmap_2m` on unrelated slot C clears only slot C, leaving slot A pending.
        {
            let mut entry_c = Pde0Slot::new(&mut tree, p0, slot_c, SplitTlb::Unavailable);
            pde0_split::unmap_2m(&mut entry_c);
        }
        assert!(tree.pending_split_slot(p0, slot_a));

        // A successful root-level invalidate clears all pending split slots together.
        tree.clear_all_pending_splits();
        assert!(!tree.pending_split_slot(p0, slot_a));
        assert!(!tree.has_pending_splits);
        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn detached_quarantine_stays_blocked_after_tlb_flush_and_unconfirmed_unset_holds_tree() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        tree.token = (0xc1d0_0001u64 << 32) | 0x5c00_0038u64;
        assert_eq!(tree.alloc_page(0), Some(0));

        // Unconfirmed UNSET during quarantine keeps the VA space held, sets tlb_rollback_pending,
        // and blocks ensure_ready() even after a TLB flush clears tlb_rollback_pending.
        let outcome = quarantine_tree_with(&mut tree, true, |_, _, _| status::BUSY_RETRY);
        assert_eq!(outcome, QuarantineOutcome::UnconfirmedUnset);
        assert_eq!(tree.hold, TreeHold::Unstopped);
        assert!(tree.tlb_rollback_pending);
        assert!(!tree.pdb_detached);
        assert!(tree.quarantine_unset_pending);
        assert!(tree.is_quarantined());
        tree.tlb_rollback_pending = false;
        assert!(tree.is_quarantined());
        assert_eq!(tree.ensure_ready(), Err(status::INVALID_STATE));
        assert!(!retry_live_quarantine_unset(&mut tree, |_, _, _| {
            status::BUSY_RETRY
        }));
        assert!(tree.quarantine_unset_pending);
        assert!(retry_live_quarantine_unset(&mut tree, |_, _, _| status::OK));
        assert!(tree.pdb_detached);
        assert!(!tree.quarantine_unset_pending);

        // Teardown ownership (`finish_va_space_removal`) and kept ownership (`close_owner`)
        // clear `quarantine_unset_pending` so live-quarantine retry never runs on `token == 0`.
        tree.pdb_detached = false;
        tree.quarantine_unset_pending = true;
        tree.finish_va_space_removal(
            status::OK,
            &mut pools,
            |_, _, _, _| true,
            |_, _| Ok(()),
        );
        assert!(!tree.quarantine_unset_pending);
        assert_eq!(tree.hold, TreeHold::PendingRootRetirement);
        assert!(retry_live_quarantine_unset(
            &mut tree,
            |_, _, _| unreachable!()
        ));

        tree.hold = TreeHold::Unstopped;
        tree.token = (0xc1d0_0001u64 << 32) | 0x5c00_0038u64;
        tree.quarantine_unset_pending = true;
        assert!(!tree.close_owner(&mut pools, |_, _| Ok(())));
        assert!(!tree.quarantine_unset_pending);
        assert_eq!(tree.hold, TreeHold::Kept);
        assert!(retry_live_quarantine_unset(
            &mut tree,
            |_, _, _| unreachable!()
        ));

        // Confirmed UNSET detaches the PDB: clearing tlb_rollback_pending alone does NOT reopen
        // the VA space (`ensure_ready` still rejects until `pdb_detached` is cleared by rebind).
        tree.hold = TreeHold::Normal;
        tree.token = (0xc1d0_0001u64 << 32) | 0x5c00_0038u64;
        let outcome2 = quarantine_tree_with(&mut tree, true, |_, _, _| status::OK);
        assert_eq!(outcome2, QuarantineOutcome::Confirmed);
        assert!(tree.pdb_detached);
        assert!(!tree.quarantine_unset_pending);
        assert!(tree.tlb_rollback_pending);
        tree.tlb_rollback_pending = false;
        assert!(tree.is_quarantined());
        assert_eq!(tree.ensure_ready(), Err(status::INVALID_STATE));
        tree.pdb_detached = false;
        assert_eq!(tree.ensure_ready(), Ok(()));

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn partial_map_peer_bar1_failure_uses_checked_rollback() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let _attrs = MappingAttributes {
            gpu_uuid: [0; 16],
            mapping_type: 0,
            caching_type: 0,
            format_type: 0,
            element_bits: 0,
            compression_type: 0,
        };
        // Normal 4 KiB BAR1 mapping works and returns Ok(()), leaving flush to checked rollback helper.
        assert_eq!(
            map_peer_bar1(&mut tree, 0, 0x10_0000, PAGE_4K, Protection::ReadWrite),
            Ok(())
        );
        assert_ne!(read_pte(&tree, 0), 0);
        // Simulate failed flush on completion -> PTE is cleared and tree marked pending.
        let st = finish_or_rollback_external_map_with(&mut tree, 0, PAGE_4K, None, |_| {
            Err(nv_rs_core::rmapi::status::TIMEOUT)
        });
        assert_eq!(st, nv_rs_core::rmapi::status::TIMEOUT);
        assert_eq!(read_pte(&tree, 0), 0);
        assert!(tree.tlb_rollback_pending);

        // Inactive tree fails write_pte_4k on first page and returns (0, NO_MEMORY).
        tree.active = false;
        assert_eq!(
            map_peer_bar1(&mut tree, 0, 0x10_0000, PAGE_4K, Protection::ReadWrite),
            Err((0, status::NO_MEMORY))
        );

        tree.active = true;
        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn external_map_rollback_tracks_failed_flush_and_recovers_on_next_flush() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let va = 0u64;
        let pte = mmu_v2::make_pte_4k_kind(
            0x40_0000,
            false,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
        );
        assert!(tree.write_pte_4k(va, pte));

        // Single timeout: initial flush fails, rollback flush succeeds -> PTE cleared, not pending.
        let st = finish_or_rollback_external_map_with(&mut tree, va, PAGE_4K, None, {
            let mut calls = 0;
            move |_| {
                calls += 1;
                if calls == 1 {
                    Err(nv_rs_core::rmapi::status::TIMEOUT)
                } else {
                    Ok(())
                }
            }
        });
        assert_eq!(st, nv_rs_core::rmapi::status::TIMEOUT);
        assert_eq!(read_pte(&tree, va), 0);
        assert!(!tree.tlb_rollback_pending);

        // Double timeout: initial + rollback flushes both fail -> PTE cleared, tree blocked.
        assert!(tree.write_pte_4k(va, pte));
        let st = finish_or_rollback_external_map_with(&mut tree, va, PAGE_4K, None, |_| {
            Err(nv_rs_core::rmapi::status::TIMEOUT)
        });
        assert_eq!(st, nv_rs_core::rmapi::status::TIMEOUT);
        assert_eq!(read_pte(&tree, va), 0);
        assert!(tree.tlb_rollback_pending);

        // Partial map failure followed by failed rollback flush also blocks further tree use.
        assert!(tree.write_pte_4k(va, pte));
        let st = finish_or_rollback_external_map_with(
            &mut tree,
            va,
            PAGE_4K,
            Some(status::NO_MEMORY),
            |_| Err(nv_rs_core::rmapi::status::TIMEOUT),
        );
        assert_eq!(st, status::NO_MEMORY);
        assert_eq!(read_pte(&tree, va), 0);
        assert!(tree.tlb_rollback_pending);

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn batched_sysmem_and_vram_4k_maps_span_windows_and_rollback_cleanly() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        // 1. Cross a 2 MiB window boundary starting at an unaligned offset (0x1f_8000):
        //    first window takes 8 pages (0x1f_8000..0x20_0000), second window takes 70 pages.
        let mut dma_buf = [0u64; 512];
        let base = PAGE_2M - 8 * PAGE_4K;
        let total_pages = 78u64;
        let length = total_pages * PAGE_4K;
        let mut batch_lens = [0usize; 4];
        let mut batch_count = 0usize;
        let res = map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            length,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
            |start, out| {
                batch_lens[batch_count] = out.len();
                batch_count += 1;
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = 0x1_0000_0000 + (start + i as u64) * PAGE_4K;
                }
                0
            },
        );
        assert_eq!(res, Ok(()));
        assert_eq!(batch_count, 2);
        assert_eq!(&batch_lens[..2], &[8, 70]);
        for i in 0..total_pages {
            let expected = mmu_v2::make_pte_4k_kind(
                0x1_0000_0000 + i * PAGE_4K,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_PITCH,
            );
            assert_eq!(read_pte(&tree, base + i * PAGE_4K), expected);
        }
        // Untouched neighbors on both sides remain 0.
        assert_eq!(read_pte(&tree, base - PAGE_4K), 0);
        assert_eq!(read_pte(&tree, base + length), 0);

        // 2. Mid-range DMA lookup failure reports exact already-mapped prefix for rollback.
        let base2 = 4 * PAGE_2M;
        let mut call_idx = 0usize;
        let err = map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base2,
            600 * PAGE_4K,
            0,
            Protection::ReadWrite,
            true,
            mmu_v2::PTE_KIND_PITCH,
            |start, out| {
                call_idx += 1;
                if call_idx == 2 {
                    return status::INVALID_ARGUMENT.0;
                }
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = 0x2_0000_0000 + (start + i as u64) * PAGE_4K;
                }
                0
            },
        );
        assert_eq!(
            err,
            Err(ExternalHostMapFailure {
                status: status::INVALID_ARGUMENT,
                stage: c"host-dma",
                mapped_bytes: 512 * PAGE_4K,
            })
        );

        // 3. Partial unmap across the 2 MiB window boundary zeroes only [start..end) via zero64_batch.
        tree.unmap_range(base + 2 * PAGE_4K, 10 * PAGE_4K);
        assert_ne!(read_pte(&tree, base), 0);
        assert_ne!(read_pte(&tree, base + PAGE_4K), 0);
        for i in 2..12u64 {
            assert_eq!(read_pte(&tree, base + i * PAGE_4K), 0);
        }
        assert_ne!(read_pte(&tree, base + 12 * PAGE_4K), 0);

        // 4. Batched VRAM 4 KiB run (>64 pages, local and peer VRAM) writes exact PTEs.
        let vram_va = 8 * PAGE_2M + 3 * PAGE_4K;
        let written = map_vram_4k_run(
            &mut tree,
            vram_va,
            0x8000_0000,
            130,
            false,
            0,
            Protection::ReadWriteAtomic,
            true,
            mmu_v2::PTE_KIND_PITCH,
        );
        assert_eq!(written, 130);
        for i in 0..130u64 {
            let expected = mmu_v2::make_pte_4k_kind(
                0x8000_0000 + i * PAGE_4K,
                true,
                Protection::ReadWriteAtomic,
                true,
                mmu_v2::PTE_KIND_PITCH,
            );
            assert_eq!(read_pte(&tree, vram_va + i * PAGE_4K), expected);
        }
        let peer_va = 10 * PAGE_2M;
        let peer_written = map_vram_4k_run(
            &mut tree,
            peer_va,
            0x9000_0000,
            70,
            true,
            2,
            Protection::ReadWrite,
            false,
            mmu_v2::PTE_KIND_PITCH,
        );
        assert_eq!(peer_written, 70);
        for i in 0..70u64 {
            let expected = mmu_v2::make_pte_peer_4k_kind(
                0x9000_0000 + i * PAGE_4K,
                2,
                Protection::ReadWrite,
                false,
                mmu_v2::PTE_KIND_PITCH,
            );
            assert_eq!(read_pte(&tree, peer_va + i * PAGE_4K), expected);
        }

        // Full 2 MiB unmap clears all 512 entries of the 4 KiB table via zero64_batch.
        tree.unmap_range(peer_va, PAGE_2M);
        for i in 0..70u64 {
            assert_eq!(read_pte(&tree, peer_va + i * PAGE_4K), 0);
        }

        // 5. Partial unmap under a valid 2 MiB PTE still records unmapped pages (pde0_split contract),
        //    and full 2 MiB unmap clears both PDE0 halves via zero64_batch(2) and drops the record.
        let huge_va = 12 * PAGE_2M;
        let huge_pte = mmu_v2::make_pte_4k_kind(
            0x4000_0000,
            true,
            Protection::ReadWriteAtomic,
            true,
            mmu_v2::PTE_KIND_PITCH,
        );
        assert_eq!(tree.write_pte_2m(huge_va, huge_pte), HugeMapResult::Mapped);
        tree.unmap_range(huge_va + 5 * PAGE_4K, 3 * PAGE_4K);
        let p0 = tree.find_dir0(huge_va).expect("pde0 dir");
        let i0 = tree.indices(huge_va).3;
        let rec = tree.unmapped_record(p0, i0).expect("unmapped record");
        assert_eq!(
            tree.unmapped.as_slice()[rec].pages[0],
            (1 << 5) | (1 << 6) | (1 << 7)
        );
        tree.unmap_range(huge_va, PAGE_2M);
        assert_eq!(tree.read64(p0, u32::from(i0) * 16), Some(0));
        assert_eq!(tree.read64(p0, u32::from(i0) * 16 + 8), Some(0));
        assert_eq!(tree.unmapped_record(p0, i0), None);

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    fn expected_sysmem_pte(phys: u64, v3: bool) -> u64 {
        if v3 {
            mmu_v3::make_pte(
                mmu_v3::Aperture::SystemCoherent,
                phys,
                Protection::ReadWriteAtomic,
                false,
                true,
            )
        } else {
            mmu_v2::make_pte_4k_kind(
                phys,
                false,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
            )
        }
    }

    /// `KernelUvmBackend::unmap_external`'s page-tree steps: the partial boundaries split (a 2 MiB PTE with its checked
    /// invalidates), then the unmap.
    fn unmap_external_range(tree: &mut SysmemPageTree, base: u64, length: u64) -> bool {
        tree.prepare_unmap_boundaries(base, length, SplitTlb::Locked)
            .0
            .is_ok()
            && tree.unmap_range(base, length)
    }

    fn run_sysmem_64k_2m_and_split_case(v3: bool, gpu_id: u32) {
        let _tlb = TlbInvalidateGuard::completes();
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.v3 = v3;
        tree.gpu_id = gpu_id;
        tree.ga10x_leaf = ga10x_leaf(gpu_id);
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        let base = 0x2_0000_0000u64; // 2 MiB aligned

        // 1. Full 2 MiB contiguous window -> single 2M PTE in PDE0 low half, zero subtables.
        let phys_2m = 0x4_0000_0000u64;
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let (p0, i0) = tree.pde0_of(base).unwrap();
        assert!(tree.find_child(p0, i0).is_none());
        assert!(tree.find_big_child(p0, i0).is_none());
        assert_eq!(tree.pde0_low(p0, i0).unwrap(), expected_sysmem_pte(phys_2m, v3));

        // 1b. Partial 4 KiB unmap inside a 2 MiB PTE splits into 512 x 4K PTEs and preserves siblings.
        assert!(unmap_external_range(&mut tree, base + 5 * PAGE_4K, PAGE_4K));
        let sp_2m = tree.find_child(p0, i0).unwrap();
        assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
        for page in [0usize, 4, 5, 6, 511] {
            let expected = if page == 5 {
                0
            } else {
                expected_sysmem_pte(phys_2m + (page as u64) * PAGE_4K, v3)
            };
            assert_eq!(tree.read64(sp_2m, (page as u32) * 8).unwrap(), expected);
        }

        // 1c. Partial 64 KiB unmap inside a 2 MiB PTE splits and preserves all other 496 pages.
        let win_split = base + 2 * PAGE_2M;
        let phys_2m_b = 0x4_4000_0000u64;
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            win_split,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m_b + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        assert!(unmap_external_range(
            &mut tree,
            win_split + PAGE_64K,
            PAGE_64K
        ));
        let (p0_b, i0_b) = tree.pde0_of(win_split).unwrap();
        let sp_b = tree.find_child(p0_b, i0_b).unwrap();
        assert_eq!(tree.pde0_low(p0_b, i0_b).unwrap(), 0);
        for page in [0usize, 15, 16, 31, 32, 511] {
            let expected = if (16..32).contains(&page) {
                0
            } else {
                expected_sysmem_pte(phys_2m_b + (page as u64) * PAGE_4K, v3)
            };
            assert_eq!(tree.read64(sp_b, (page as u32) * 8).unwrap(), expected);
        }

        // 1d. Partial 4 KiB remap over an active 2 MiB PTE splits first and updates only that page.
        let win_remap = base + 3 * PAGE_2M;
        let phys_2m_c = 0x4_8000_0000u64;
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            win_remap,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m_c + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let replacement_phys = 0x4_9000_0000u64;
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            win_remap + 7 * PAGE_4K,
            PAGE_4K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                out[0] = replacement_phys;
                0
            },
        )
        .unwrap();
        let (p0_c, i0_c) = tree.pde0_of(win_remap).unwrap();
        let sp_c = tree.find_child(p0_c, i0_c).unwrap();
        assert_eq!(tree.pde0_low(p0_c, i0_c).unwrap(), 0);
        assert_eq!(
            tree.read64(sp_c, 6 * 8).unwrap(),
            expected_sysmem_pte(phys_2m_c + 6 * PAGE_4K, v3)
        );
        assert_eq!(
            tree.read64(sp_c, 7 * 8).unwrap(),
            expected_sysmem_pte(replacement_phys, v3)
        );
        assert_eq!(
            tree.read64(sp_c, 8 * 8).unwrap(),
            expected_sysmem_pte(phys_2m_c + 8 * PAGE_4K, v3)
        );

        // 2. Mixed 64 KiB contiguous chunk [0..16) + non-contiguous 4 KiB chunk [16..32) in next 2M window.
        let win2 = base + PAGE_2M;
        let phys_64k = 0x5_0000_0000u64;
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            win2,
            32 * PAGE_4K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    if i < 16 {
                        *slot = phys_64k + (i as u64) * PAGE_4K;
                    } else {
                        *slot = 0x6_0000_0000u64 + ((i as u64) * 2) * PAGE_4K;
                    }
                }
                0
            },
        )
        .unwrap();
        let (p0_2, i0_2) = tree.pde0_of(win2).unwrap();
        let bp = tree.find_big_child(p0_2, i0_2).unwrap();
        let sp = tree.find_child(p0_2, i0_2).unwrap();
        assert_eq!(
            tree.pde0_low(p0_2, i0_2).unwrap(),
            tree.pde_big(tree.pages.as_slice()[bp].phys, false)
        );
        assert_eq!(
            tree.read64(p0_2, u32::from(i0_2) * 16 + 8).unwrap(),
            tree.pde(tree.pages.as_slice()[sp].phys, false)
        );
        assert_eq!(tree.read64(bp, 0).unwrap(), expected_sysmem_pte(phys_64k, v3));
        assert_eq!(tree.read64(bp, 8).unwrap(), 0);
        assert!(tree.small_chunk_empty(sp, 0));
        assert_eq!(
            tree.read64(sp, 16 * 8).unwrap(),
            expected_sysmem_pte(0x6_0000_0000 + 32 * PAGE_4K, v3)
        );

        // 3. Unmap one 4K page inside the 64K chunk -> splits 64K PTE into 15 4K PTEs + 0 at target!
        assert!(tree.unmap_page_4k(win2 + 3 * PAGE_4K));
        assert_eq!(tree.read64(bp, 0).unwrap(), 0);
        for sub in 0..16usize {
            let expected = if sub == 3 {
                0
            } else {
                expected_sysmem_pte(phys_64k + (sub as u64) * PAGE_4K, v3)
            };
            assert_eq!(tree.read64(sp, (sub as u32) * 8).unwrap(), expected);
        }

        // 4. Batched 64K unmap clears both big and small entries in a 64K slot.
        assert!(tree.unmap_range(win2 + PAGE_64K, PAGE_64K));
        for sub in 16..32u32 {
            assert_eq!(tree.read64(sp, sub * 8).unwrap(), 0);
        }

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn external_sysmem_64k_dual_pde_2m_and_split_round_trip() {
        run_sysmem_64k_2m_and_split_case(false, 0);
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                crate::ga10x::get(1).unwrap().mem.v3 = true;
                run_sysmem_64k_2m_and_split_case(true, 1);
            });
        });
    }

    #[test]
    fn external_sysmem_dma_batch_adapts_on_scan_budget_and_propagates_status() {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        let base = 0x2_0000_0000u64;
        let phys_2m = 0x4_0000_0000u64;
        let mut requested_lens = Vec::new();
        // Batches > 64 fail with NO_MEMORY (simulating per-call DMA scan budget exhaustion);
        // adaptive fallback halves down to 64 and succeeds with a single 2 MiB PTE.
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
            |page, out| {
                requested_lens.push(out.len());
                if out.len() > 64 {
                    return status::NO_MEMORY.0;
                }
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m + (page + i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        assert_eq!(requested_lens[..4], [512, 256, 128, 64]);
        let (p0, i0) = tree.pde0_of(base).unwrap();
        assert_ne!(tree.pde0_low(p0, i0).unwrap() & mmu_v2::PTE_VALID_TRUE, 0);

        // Non-NO_MEMORY status (BUSY_RETRY) and genuine 1-page NO_MEMORY propagate verbatim.
        let busy = map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base + PAGE_2M,
            64 * PAGE_4K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
            |_, _| status::BUSY_RETRY.0,
        )
        .unwrap_err();
        assert_eq!(busy.status, status::BUSY_RETRY);

        let oom = map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base + PAGE_2M,
            64 * PAGE_4K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
            |_, _| status::NO_MEMORY.0,
        )
        .unwrap_err();
        assert_eq!(oom.status, status::NO_MEMORY);

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    static PAGE_TREES_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Serializes host tests that mutate the process-global `PAGE_TREES` vector and clears it
    /// on drop even if a test panics, preventing aliasing `&mut PAGE_TREES` across parallel tests.
    struct PageTreesTestGuard(std::sync::MutexGuard<'static, ()>);

    impl PageTreesTestGuard {
        fn lock() -> Self {
            let guard = PAGE_TREES_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            unsafe {
                let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
                let mut pools = SemaphorePoolTable::new();
                for tree in trees.iter_mut() {
                    tree.destroy(&mut pools);
                }
                trees.clear_and_free();
                pools.pools.clear_and_free();
            }
            Self(guard)
        }

        fn push(&self, tree: SysmemPageTree) {
            unsafe {
                let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
                assert!(trees.push(tree).is_some());
            }
        }
    }

    impl Drop for PageTreesTestGuard {
        fn drop(&mut self) {
            unsafe {
                let trees = &mut *ptr::addr_of_mut!(PAGE_TREES);
                let mut pools = SemaphorePoolTable::new();
                for tree in trees.iter_mut() {
                    tree.destroy(&mut pools);
                }
                trees.clear_and_free();
                pools.pools.clear_and_free();
            }
            let _ = &self.0;
        }
    }

    #[test]
    fn unmap_external_split_oom_returns_no_memory_and_preserves_2m_pte() {
        let _tlb = TlbInvalidateGuard::completes();
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x101;
        let base = 0x2_0000_0000u64;
        let phys_2m = 0x4_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let expected_2m = expected_sysmem_pte(phys_2m, false);

        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.unmap_external(TOKEN, base + 5 * PAGE_4K, PAGE_4K),
                Ok(status::NO_MEMORY)
            );
        }
        assert!(!backend.diagnostic.stage.is_null());
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), expected_2m);
            assert!(tree.find_child(p0, i0).is_none());
            assert!(tree.find_big_child(p0, i0).is_none());
        }

        assert_eq!(
            backend.unmap_external(TOKEN, base + 5 * PAGE_4K, PAGE_4K),
            Ok(status::OK)
        );
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let sp = tree.find_child(p0, i0).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
            for page in [0usize, 4, 5, 6, 511] {
                let expected = if page == 5 {
                    0
                } else {
                    expected_sysmem_pte(phys_2m + (page as u64) * PAGE_4K, false)
                };
                assert_eq!(tree.read64(sp, (page as u32) * 8).unwrap(), expected);
            }
        }
    }

    #[test]
    fn prepare_unmap_external_split_preallocates_4k_table_before_unmap() {
        let _tlb = TlbInvalidateGuard::completes();
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x102;
        let base = 0x2_0000_0000u64;
        let phys_2m = 0x4_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_2M,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_2m + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let expected_2m = expected_sysmem_pte(phys_2m, false);

        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base, PAGE_4K),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), expected_2m);
        }

        assert_eq!(
            backend.prepare_unmap_external_split(TOKEN, base, PAGE_4K),
            Ok(status::OK)
        );
        // Preparation splits the 2 MiB PTE into 4 KiB PTEs without clearing the target mapping.
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let sp = tree.find_child(p0, i0).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
            assert_eq!(tree.read64(sp, 0).unwrap(), expected_sysmem_pte(phys_2m, false));
            assert_eq!(
                tree.read64(sp, 8).unwrap(),
                expected_sysmem_pte(phys_2m + PAGE_4K, false)
            );
            // A repeat preflight on an already-4 KiB table rewrites no PTEs.
            assert_eq!(
                tree.prepare_unmap_boundaries(base, PAGE_4K, SplitTlb::Locked),
                (Ok(()), false)
            );
        }
        // Once boundary split succeeded, unmap_external needs zero further page-table allocations.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(backend.unmap_external(TOKEN, base, PAGE_4K), Ok(status::OK));
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let sp = tree.find_child(p0, i0).unwrap();
            assert_eq!(tree.read64(sp, 0).unwrap(), 0);
            assert_eq!(
                tree.read64(sp, 8).unwrap(),
                expected_sysmem_pte(phys_2m + PAGE_4K, false)
            );
        }
    }

    #[test]
    fn map_external_64k_promotion_oom_falls_back_to_existing_4k_table() {
        let base = 0x2_0000_0000u64;
        let phys_old = 0x5_0000_0000u64;
        let phys_new = 0x6_0000_0000u64;
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        // Populate the 4 KiB small table with non-contiguous pages (no big table allocated).
        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_old + (i as u64) * 2 * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        assert!(tree.unmap_range(base, PAGE_64K));

        // Replacing with a contiguous 64 KiB run under OOM must reuse the existing 4 KiB table
        // instead of failing on optional big-table allocation.
        {
            let _oom = PtAllocOomGuard::enable();
            map_external_sysmem_runs_into(
                &mut tree,
                &mut dma_buf,
                base,
                PAGE_64K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = phys_new + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
        }
        let (p0, i0) = tree.pde0_of(base).unwrap();
        assert!(tree.find_big_child(p0, i0).is_none());
        let sp = tree.find_child(p0, i0).unwrap();
        for i in 0..16usize {
            assert_eq!(
                tree.read64(sp, (i as u32) * 8).unwrap(),
                expected_sysmem_pte(phys_new + (i as u64) * PAGE_4K, false)
            );
        }
        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn prepare_external_replace_tables_preallocates_4k_table_for_64k_mapping() {
        let _tlb = TlbInvalidateGuard::completes();
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x103;
        let base = 0x2_0000_0000u64;
        let phys_old = 0x5_0000_0000u64;
        let phys_new = 0x6_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        // Install a contiguous 64 KiB mapping that allocates ONLY the big table (no small table).
        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_old + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let expected_64k = expected_sysmem_pte(phys_old, false);
        {
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert!(tree.find_child(p0, i0).is_none());
            let bp = tree.find_big_child(p0, i0).unwrap();
            assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
        }

        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        let dummy_mem = RmUserObject {
            control_fd: -1,
            client: 0,
            object: 0,
        };
        // OOM during preflight fails cleanly BEFORE clearing the 64 KiB translation.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &dummy_mem, 0),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert!(tree.find_child(p0, i0).is_none());
            let bp = tree.find_big_child(p0, i0).unwrap();
            assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
        }

        // Once preflight succeeds, the old 64 KiB PTE is still valid AND an unpublished 4 KiB
        // leaf table is reserved (not yet linked into PDE0), so unmapping and installing a
        // non-contiguous 4 KiB replacement needs zero allocations.
        assert_eq!(
            backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &dummy_mem, 0),
            Ok(status::OK)
        );
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert!(tree.find_child(p0, i0).is_none());
            assert_eq!(tree.reserved_page_count(), 1);
            let bp = tree.find_big_child(p0, i0).unwrap();
            assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
            // Repeat preflight does no work once directories and the small-table reservation exist.
            {
                let _oom = PtAllocOomGuard::enable();
                assert_eq!(
                    tree.prepare_replace_small_tables(base, PAGE_64K, |_| false, |_, _| false),
                    (Ok(()), false)
                );
            }
        }
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.unmap_external(TOKEN, base, PAGE_64K),
                Ok(status::OK)
            );
            let tree = find_tree_mut(TOKEN).unwrap();
            map_external_sysmem_runs_into(
                tree,
                &mut dma_buf,
                base,
                PAGE_64K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = phys_new + (i as u64) * 2 * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let bp = tree.find_big_child(p0, i0).unwrap();
            assert_eq!(tree.read64(bp, 0).unwrap(), 0);
            let sp = tree.find_child(p0, i0).unwrap();
            for i in 0..16usize {
                assert_eq!(
                    tree.read64(sp, (i as u32) * 8).unwrap(),
                    expected_sysmem_pte(phys_new + (i as u64) * 2 * PAGE_4K, false)
                );
            }
        }
    }

    #[test]
    fn pde_big_and_pde_honor_video_and_sysmem_apertures_v2_and_v3() {
        let mut tree = SysmemPageTree::new();

        // MMU V3 (Hopper / Blackwell GB203): exact stock dual-PDE big and single-PDE encodings
        // (`uvm_page_tree_test.c:1775,1783`, `uvm_hopper_mmu.c:406-442`, `gmmu_walk.c:705-726`).
        tree.v3 = true;
        let sys_pa = 0x0009_9999_9999_9900u64;
        let vid_pa = 0x0000_00bb_bbbb_bb00u64;
        assert_eq!(tree.pde_big(sys_pa, false), 0x0009_9999_9999_991cu64);
        assert_eq!(tree.pde_big(vid_pa, true), 0x0000_00bb_bbbb_bb1au64);
        assert_eq!(
            tree.pde(0x0009_9999_9999_9000u64, false),
            0x0009_9999_9999_901cu64
        );
        assert_eq!(
            tree.pde(0x0000_00bb_bbbb_b000u64, true),
            0x0000_00bb_bbbb_b01au64
        );

        // MMU V2 (Volta–Ada): exact stock dual-PDE big VIDEO_MEMORY vs SYSTEM_COHERENT_MEMORY
        // (`580.178.04 uvm_pascal_mmu.c:92-112`, `620.73.04 uvm_turing_mmu.c:91-115`).
        tree.v3 = false;
        let pt_v2 = 0x0_7fff_f000u64;
        assert_eq!(
            tree.pde_big(pt_v2, false),
            mmu_v2::make_dual_pde_big(pt_v2, false)
        );
        assert_eq!(
            tree.pde_big(pt_v2, true),
            mmu_v2::make_dual_pde_big(pt_v2, true)
        );
        assert_ne!(tree.pde_big(pt_v2, false), tree.pde_big(pt_v2, true));
    }

    fn run_split_64k_two_phase_case(v3: bool, gpu_id: u32) {
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.v3 = v3;
        tree.gpu_id = gpu_id;
        tree.ga10x_leaf = ga10x_leaf(gpu_id);
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let base = 0x2_0000_0000u64;
        let phys_64k = 0x5_0000_0000u64;
        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_64k + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();

        let (p0, i0) = tree.pde0_of(base).unwrap();
        let bp = tree.find_big_child(p0, i0).unwrap();
        let sp = tree.attach_small_table(p0, i0).unwrap();
        let expected_64k = expected_sysmem_pte(phys_64k, v3);
        assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
        assert!(tree.small_chunk_empty(sp, 0));

        // 1. SplitTlb::Unavailable refuses the split and leaves both tables and recovery state untouched.
        assert!(!tree.split_64k_if_valid(p0, i0, base + PAGE_4K, sp, true, SplitTlb::Unavailable));
        assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
        assert!(tree.small_chunk_empty(sp, 0));
        assert!(!tree.tlb_rollback_pending);
        assert!(!tree.is_quarantined());

        // 2. Failed intermediate TLB invalidate observes unmapped_pte_64k(v3) during the flush,
        //    restores the valid 64 KiB PTE, leaves small_pt untouched, and latches
        //    `tlb_rollback_pending` so `ensure_ready()` blocks GPU use until a checked flush
        //    succeeds.
        let bp_cpu = tree.pages.as_slice()[bp].cpu as usize;
        let sp_cpu = tree.pages.as_slice()[sp].cpu as usize;
        let observed = std::rc::Rc::new(std::cell::RefCell::new(Vec::<(u64, u64)>::new()));
        {
            let _tlb = TlbInvalidateGuard::fails();
            let obs = observed.clone();
            let _hook = TlbInvalidateHookGuard::install(move || {
                let big_val = unsafe { ptr::read_volatile(bp_cpu as *const u64) };
                let small0 = unsafe { ptr::read_volatile(sp_cpu as *const u64) };
                obs.borrow_mut().push((big_val, small0));
            });
            assert!(!tree.split_64k_if_valid(p0, i0, base + PAGE_4K, sp, true, SplitTlb::Locked));
            assert!(tree.tlb_rollback_pending);
            assert!(tree.is_quarantined());
            assert_eq!(tree.ensure_ready(), Err(nv_rs_core::rmapi::status::TIMEOUT));
            assert!(tree.tlb_rollback_pending);
        }
        assert_eq!(
            *observed.borrow(),
            vec![
                (mmu_v2::unmapped_pte_64k(v3), 0),
                (expected_64k, 0),
            ]
        );
        assert_eq!(tree.read64(bp, 0).unwrap(), expected_64k);
        assert!(tree.small_chunk_empty(sp, 0));

        // 3. Successful two-phase split: during the intermediate TLB invalidate big_pt[0] holds
        //    unmapped_pte_64k(v3) (0x18 V3 / 0x20 V2) and small_pt[0..16] are still zero; after
        //    completion all 16 4K PTEs (0 at target sub-page 1) are populated, big_pt[0] == 0,
        //    and `tlb_rollback_pending` is cleared.
        observed.borrow_mut().clear();
        {
            let _tlb = TlbInvalidateGuard::completes();
            let obs = observed.clone();
            let _hook = TlbInvalidateHookGuard::install(move || {
                let big_val = unsafe { ptr::read_volatile(bp_cpu as *const u64) };
                let mut any_small = 0u64;
                for sub in 0..16usize {
                    any_small |= unsafe { ptr::read_volatile((sp_cpu as *const u64).add(sub)) };
                }
                obs.borrow_mut().push((big_val, any_small));
            });
            assert!(tree.split_64k_if_valid(p0, i0, base + PAGE_4K, sp, true, SplitTlb::Locked));
        }
        assert!(!tree.tlb_rollback_pending);
        assert!(!tree.is_quarantined());
        assert_eq!(*observed.borrow(), vec![(mmu_v2::unmapped_pte_64k(v3), 0)]);
        assert_eq!(tree.read64(bp, 0).unwrap(), 0);
        for sub in 0..16usize {
            let expected = if sub == 1 {
                0
            } else {
                expected_sysmem_pte(phys_64k + (sub as u64) * PAGE_4K, v3)
            };
            assert_eq!(tree.read64(sp, (sub as u32) * 8).unwrap(), expected);
        }

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn split_64k_two_phase_unmapped_pte_and_tlb_invalidate_v2_and_v3() {
        run_split_64k_two_phase_case(false, 0);
        #[cfg(not(nv_rs_edu_guest))]
        crate::ga10x_gsp::with_test_enodev_transport(false, |gsp| {
            crate::ga10x::with_test_control_gpu(1, gsp, || {
                crate::ga10x::get(1).unwrap().mem.v3 = true;
                run_split_64k_two_phase_case(true, 1);
            });
        });
    }

    #[test]
    fn pt_page_video_aperture_routes_through_vid_into_pde_and_pde_big() {
        let mut pools = SemaphorePoolTable::new();
        for v3 in [false, true] {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.v3 = v3;
            assert_eq!(tree.alloc_page(0), Some(0));
            let sys_idx = tree.alloc_page(4).unwrap();
            let vid_idx = tree.alloc_page(4).unwrap();
            tree.pages.as_mut_slice()[vid_idx].vid_gen = 1;

            let sys_page = tree.pages.as_slice()[sys_idx];
            let vid_page = tree.pages.as_slice()[vid_idx];
            assert!(!sys_page.vid());
            assert!(vid_page.vid());

            assert_eq!(
                tree.pde(vid_page.phys, vid_page.vid()),
                if v3 {
                    mmu_v3::make_single_pde(Some((vid_page.phys, true)), false)
                } else {
                    mmu_v2::make_single_pde(vid_page.phys, true)
                }
            );
            assert_eq!(
                tree.pde_big(vid_page.phys, vid_page.vid()),
                if v3 {
                    mmu_v3::make_dual_pde(Some((vid_page.phys, true)), None, false)[0]
                } else {
                    mmu_v2::make_dual_pde_big(vid_page.phys, true)
                }
            );
            assert_ne!(
                tree.pde_big(vid_page.phys, vid_page.vid()),
                tree.pde_big(vid_page.phys, false)
            );
            tree.pages.as_mut_slice()[vid_idx].vid_gen = 0;
            tree.destroy(&mut pools);
        }
        pools.pools.clear_and_free();
    }

    #[test]
    fn prepare_step_flush_timeout_marks_rollback_and_split_timeout_is_pre_unmap_failed() {
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x109;
        let base = 0x3_0000_0000u64;
        let phys_64k = 0x5_0000_0000u64;

        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_64k + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let expected_64k = expected_sysmem_pte(phys_64k, false);
        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();

        // 1. Prepare-unmap split attaches a 4 KiB small table and attempts the 64 KiB split; if
        //    its TLB flush times out, finish_prepare_step reports TIMEOUT and marks
        //    tlb_rollback_pending while keeping the 64 KiB PTE intact.
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base, PAGE_4K),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            assert!(tree.tlb_rollback_pending);
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert!(tree.find_child(p0, i0).is_some());
            assert_eq!(tree.read64(tree.find_big_child(p0, i0).unwrap(), 0).unwrap(), expected_64k);
        }

        // 2. With the 4 KiB small table already present, unmap_external_checked on a partial 4 KiB
        //    subrange whose intermediate 64K split invalidate times out returns PreUnmapFailed(TIMEOUT)
        //    (NOT NO_MEMORY and NOT PostUnmapUnconfirmed), leaving the 64 KiB PTE intact.
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.unmap_external_checked(TOKEN, base, PAGE_4K),
                Ok(UnmapOutcome::PreUnmapFailed(
                    nv_rs_core::rmapi::status::TIMEOUT
                ))
            );
            let stage = unsafe { core::ffi::CStr::from_ptr(backend.diagnostic.stage) };
            assert_eq!(stage, c"split-tlb");
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert_eq!(tree.read64(tree.find_big_child(p0, i0).unwrap(), 0).unwrap(), expected_64k);
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn prepare_external_replace_keeps_aligned_2m_vram_leaf_without_small_table() {
        let _tlb = TlbInvalidateGuard::completes();
        let _rm_lock = rmapi_node::lock_test_engine_pool();
        let rm_node = rmapi_node::test_rmapi_node();
        let page_trees = PageTreesTestGuard::lock();

        // Create a real RM client owned by this test process and register two 2 MiB VRAM objects:
        // one 2 MiB-aligned (`H_ALIGNED`) and one only 4 KiB-aligned (`H_UNALIGNED`).
        let caller = nv_rs_core::rmapi::server::Caller {
            owner: 1,
            pid: std::process::id(),
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let mut alloc = nv_rs_core::rmapi::server::Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        let mut noop = NoOpObjects;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node)
                    .server
                    .alloc(&caller, &mut alloc, false, &mut [], &mut noop)
            },
            status::OK
        );
        let client = alloc.new;
        let mut device = 0x2000u32;
        assert!(
            unsafe {
                (&mut *rm_node.node).server.import_resource(
                    &caller,
                    client,
                    client,
                    &mut device,
                    0x0080,
                    0xe0ac20,
                    false,
                )
            }
            .is_ok()
        );
        const H_ALIGNED: u32 = 0x3001;
        const H_UNALIGNED: u32 = 0x3002;
        let phys_old = 0x4_0000_0000u64;
        let phys_aligned = 0x6_0000_0000u64;
        let phys_unaligned = 0x7_0000_1000u64;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node).register_external_video_memory(
                    client,
                    device,
                    H_ALIGNED,
                    0,
                    phys_aligned,
                    PAGE_2M,
                    mmu_v2::PTE_KIND_PITCH as u8,
                )
            },
            status::OK
        );
        assert_eq!(
            unsafe {
                (&mut *rm_node.node).register_external_video_memory(
                    client,
                    device,
                    H_UNALIGNED,
                    0,
                    phys_unaligned,
                    PAGE_2M,
                    mmu_v2::PTE_KIND_PITCH as u8,
                )
            },
            status::OK
        );

        const TOKEN: u64 = 0x10a;
        let base = 0x2_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let old_pte = mmu_v2::make_pte_4k_kind(
            phys_old,
            true,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
        );
        assert_eq!(tree.write_pte_2m(base, old_pte), HugeMapResult::Mapped);
        let pages_before = tree.pages.len();
        page_trees.push(tree);

        let aligned_mem = RmUserObject {
            control_fd: -1,
            client,
            object: H_ALIGNED,
        };
        let unaligned_mem = RmUserObject {
            control_fd: -1,
            client,
            object: H_UNALIGNED,
        };
        let attrs = MappingAttributes {
            gpu_uuid: [0; 16],
            mapping_type: 1, // ReadWriteAtomic
            caching_type: 1, // ForceUncached
            format_type: 0,
            element_bits: 0,
            compression_type: 0,
        };
        let mut backend = KernelUvmBackend::default();

        // 1. Aligned 2 MiB VRAM -> aligned 2 MiB VRAM replacement must keep the old 2 MiB leaf
        //    intact during preflight, allocate ZERO page tables (even under OOM), clear the leaf
        //    directly on unmap, and install the new 2 MiB leaf via write_pte_2m.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_2M, &aligned_mem, 0),
                Ok(status::OK)
            );
            {
                let tree = find_tree_mut(TOKEN).unwrap();
                let (p0, i0) = tree.pde0_of(base).unwrap();
                assert_eq!(tree.pde0_low(p0, i0).unwrap(), old_pte);
                assert!(tree.find_child(p0, i0).is_none());
                assert_eq!(tree.pages.len(), pages_before);
            }
            assert_eq!(backend.unmap_external(TOKEN, base, PAGE_2M), Ok(status::OK));
            assert_eq!(
                backend.map_external(TOKEN, &aligned_mem, base, PAGE_2M, 0, &attrs),
                Ok(status::OK)
            );
        }
        let expected_new_2m = mmu_v2::make_pte_4k_kind(
            phys_aligned,
            true,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_PITCH,
        );
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), expected_new_2m);
            assert!(tree.find_child(p0, i0).is_none());
            assert!(tree.find_big_child(p0, i0).is_none());
            assert_eq!(tree.pages.len(), pages_before);
        }

        // 2. Replacing that 2 MiB leaf with a non-2M-aligned VRAM allocation STILL pre-allocates
        //    the 4 KiB table during preflight (failing cleanly on OOM before clearing the old leaf),
        //    and once preflight succeeds, unmap + 4 KiB replacement needs zero further allocations.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_2M, &unaligned_mem, 0),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), expected_new_2m);
            assert!(tree.find_child(p0, i0).is_none());
        }
        assert_eq!(
            backend.prepare_external_replace_tables(TOKEN, base, PAGE_2M, &unaligned_mem, 0),
            Ok(status::OK)
        );
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(backend.unmap_external(TOKEN, base, PAGE_2M), Ok(status::OK));
            assert_eq!(
                backend.map_external(TOKEN, &unaligned_mem, base, PAGE_2M, 0, &attrs),
                Ok(status::OK)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            let sp = tree.find_child(p0, i0).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
            assert_eq!(
                tree.read64(sp, 0).unwrap(),
                mmu_v2::make_pte_4k_kind(
                    phys_unaligned,
                    true,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                )
            );
        }
    }

    #[test]
    fn finish_prepare_step_retries_unconfirmed_flush_until_succeeding() {
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x10b;
        let base_64k = 0x3_0000_0000u64;
        let base_2m = 0x3_0020_0000u64;
        let phys_64k = 0x5_0000_0000u64;
        let phys_2m = 0x6_0000_0000u64;

        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base_64k,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_64k + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let pte_2m = expected_sysmem_pte(phys_2m, false);
        assert_eq!(tree.write_pte_2m(base_2m, pte_2m), HugeMapResult::Mapped);
        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        let dummy_mem = RmUserObject {
            control_fd: -1,
            client: 0,
            object: 0,
        };

        // 1. A 64 KiB partial split invalidate timeout leaves `tlb_rollback_pending = true`.
        //    Retrying preparation while the flush still fails must NOT report OK (even when
        //    `changed` is false) — it must keep returning TIMEOUT until a checked invalidate
        //    succeeds.
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base_64k, PAGE_4K),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
            assert!(find_tree_mut(TOKEN).unwrap().tlb_rollback_pending);
            // Retry while flush still fails: `changed == false`, must still re-flush and fail!
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base_64k, PAGE_64K, &dummy_mem, 0),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
            assert!(find_tree_mut(TOKEN).unwrap().tlb_rollback_pending);
        }
        {
            let _tlb = TlbInvalidateGuard::completes();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base_64k, PAGE_64K, &dummy_mem, 0),
                Ok(status::OK)
            );
            assert!(!find_tree_mut(TOKEN).unwrap().tlb_rollback_pending);
            assert_eq!(
                backend.release_external_replace_reservations(TOKEN),
                Ok(())
            );
        }

        // 2. A 2 MiB split that completes its first invalidate and times out on its second
        //    invalidate publishes the 4 KiB child table, marks `pending_split_slot`, AND
        //    immediately latches `tlb_rollback_pending = true` so `ensure_ready()` gates GPU use.
        //    Retrying preparation sees the child already attached (`changed == false`), so
        //    finish_prepare_step must still retry the checked invalidate and keep failing until
        //    it succeeds.
        {
            let _tlb = TlbInvalidateGuard::completes();
            let calls = std::cell::Cell::new(0u32);
            let _hook = TlbInvalidateHookGuard::install(move || {
                let n = calls.get() + 1;
                calls.set(n);
                if n >= 2 {
                    TLB_INVALIDATE.with(|cell| cell.set(Some(false)));
                }
            });
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base_2m, PAGE_4K),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base_2m).unwrap();
            assert!(tree.find_child(p0, i0).is_some());
            assert!(tree.has_any_pending_split());
            assert!(tree.tlb_rollback_pending);
            assert!(tree.ensure_ready().is_err());
        }
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base_2m, PAGE_4K),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
            let tree = find_tree_mut(TOKEN).unwrap();
            assert!(tree.has_any_pending_split());
            assert!(tree.tlb_rollback_pending);
        }
        {
            let _tlb = TlbInvalidateGuard::completes();
            assert_eq!(
                backend.prepare_unmap_external_split(TOKEN, base_2m, PAGE_4K),
                Ok(status::OK)
            );
            let tree = find_tree_mut(TOKEN).unwrap();
            assert!(!tree.has_any_pending_split());
            assert!(!tree.tlb_rollback_pending);
        }
    }

    #[test]
    fn managed_unmap_gpu_splits_partial_2m_pte_and_direct_clears_whole_2m() {
        let page_trees = PageTreesTestGuard::lock();
        const TOKEN: u64 = 0x10c;
        let base_a = 0x4_0000_0000u64;
        let base_b = 0x4_0020_0000u64;
        let phys_a = 0x5_0000_0000u64;
        let phys_b = 0x6_0000_0000u64;

        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let pte_a = expected_sysmem_pte(phys_a, false);
        let pte_b = expected_sysmem_pte(phys_b, false);
        assert_eq!(tree.write_pte_2m(base_a, pte_a), HugeMapResult::Mapped);
        assert_eq!(tree.write_pte_2m(base_b, pte_b), HugeMapResult::Mapped);
        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();

        // 1. Partial 4 KiB managed unmap hitting OOM returns Ok(NO_MEMORY) (not Err(Unavailable))
        //    so ioctl callers receive rmStatus=NO_MEMORY while the all-GPU loop continues to
        //    remaining GPUs, leaving the 2 MiB leaf intact.
        {
            let _tlb = TlbInvalidateGuard::completes();
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.managed_unmap_gpu(TOKEN, base_a + 3 * PAGE_4K, PAGE_4K),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base_a).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), pte_a);
            assert!(tree.find_child(p0, i0).is_none());
        }

        // 2. Partial 4 KiB managed unmap hitting split TLB timeout returns Ok(TIMEOUT) (not
        //    Err(Unavailable)) and keeps the 2 MiB leaf intact.
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.managed_unmap_gpu(TOKEN, base_a + 3 * PAGE_4K, PAGE_4K),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base_a).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), pte_a);
            assert!(tree.find_child(p0, i0).is_none());
        }

        // 3. Partial 4 KiB managed unmap where BOTH split invalidates succeed, page 3's PTE is
        //    cleared, and the FINAL post-clear invalidate times out: must return Ok(TIMEOUT) and
        //    retain `tlb_rollback_pending = true` until a retry confirms completion.
        {
            let _tlb = TlbInvalidateGuard::completes();
            let calls = std::cell::Cell::new(0u32);
            let _hook = TlbInvalidateHookGuard::install(move || {
                let n = calls.get() + 1;
                calls.set(n);
                if n >= 3 {
                    TLB_INVALIDATE.with(|cell| cell.set(Some(false)));
                }
            });
            assert_eq!(
                backend.managed_unmap_gpu(TOKEN, base_a + 3 * PAGE_4K, PAGE_4K),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            assert!(tree.tlb_rollback_pending);
            let (p0, i0) = tree.pde0_of(base_a).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
            let sp = tree.find_child(p0, i0).unwrap();
            for page in [0usize, 2, 3, 4, 511] {
                let expected = if page == 3 {
                    0
                } else {
                    expected_sysmem_pte(phys_a + (page as u64) * PAGE_4K, false)
                };
                assert_eq!(tree.read64(sp, (page as u32) * 8).unwrap(), expected);
            }
        }
        // Retry while the TLB invalidate still fails: must stay TIMEOUT with rollback pending.
        {
            let _tlb = TlbInvalidateGuard::fails();
            assert_eq!(
                backend.managed_unmap_gpu(TOKEN, base_a + 3 * PAGE_4K, PAGE_4K),
                Ok(nv_rs_core::rmapi::status::TIMEOUT)
            );
            assert!(find_tree_mut(TOKEN).unwrap().tlb_rollback_pending);
        }
        // Retry once the TLB invalidate succeeds: confirms completion and clears pending state.
        {
            let _tlb = TlbInvalidateGuard::completes();
            assert_eq!(
                backend.managed_unmap_gpu(TOKEN, base_a + 3 * PAGE_4K, PAGE_4K),
                Ok(status::OK)
            );
            assert!(!find_tree_mut(TOKEN).unwrap().tlb_rollback_pending);
        }

        // 4. Whole 2 MiB window managed unmap stays on the direct-clear path with ZERO allocations.
        {
            let _tlb = TlbInvalidateGuard::completes();
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.managed_unmap_gpu(TOKEN, base_b, PAGE_2M),
                Ok(status::OK)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base_b).unwrap();
            assert_eq!(tree.pde0_low(p0, i0).unwrap(), 0);
            assert!(tree.find_child(p0, i0).is_none());
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    struct NoOpObjects;

    #[cfg(not(nv_rs_edu_guest))]
    impl nv_rs_core::rmapi::server::Objects for NoOpObjects {
        fn construct(
            &mut self,
            _: &nv_rs_core::rmapi::server::ObjectRef,
            _: &'static nv_rs_core::resources::ResourceDescriptor,
            _: &mut [u8],
            _: &nv_rs_core::rmapi::server::Scope,
        ) -> NvStatus {
            status::OK
        }
        fn destruct(&mut self, _: &nv_rs_core::rmapi::server::ObjectRef) {}
        fn control(
            &mut self,
            _: &nv_rs_core::rmapi::server::ObjectRef,
            _: &nv_rs_core::rmapi::control_table::ControlMethod,
            _: &mut [u8],
        ) -> NvStatus {
            status::OK
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn prepare_external_replace_reuses_big_table_for_aligned_64k_sysmem_via_peek_only() {
        let _tlb = TlbInvalidateGuard::completes();
        let _rm_lock = rmapi_node::lock_test_engine_pool();
        let rm_node = rmapi_node::test_rmapi_node();
        let page_trees = PageTreesTestGuard::lock();

        let caller = nv_rs_core::rmapi::server::Caller {
            owner: 1,
            pid: std::process::id(),
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let mut alloc = nv_rs_core::rmapi::server::Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        let mut noop = NoOpObjects;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node)
                    .server
                    .alloc(&caller, &mut alloc, false, &mut [], &mut noop)
            },
            status::OK
        );
        let client = alloc.new;
        let mut device = 0x2000u32;
        assert!(
            unsafe {
                (&mut *rm_node.node).server.import_resource(
                    &caller,
                    client,
                    client,
                    &mut device,
                    0x0080,
                    0xe0ac20,
                    false,
                )
            }
            .is_ok()
        );
        const H_SYSMEM: u32 = 0x3101;
        const OS_TOKEN: u64 = 0x9001;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node).register_external_user_pages(
                    client,
                    device,
                    H_SYSMEM,
                    0,
                    OS_TOKEN,
                    PAGE_2M,
                )
            },
            status::OK
        );

        const TOKEN: u64 = 0x10d;
        let base = 0x5_0000_0000u64;
        let phys_old = 0x7_0000_0000u64;
        let phys_new = 0x8_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            base,
            PAGE_64K,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_page, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_old + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let pages_before = tree.pages.len();
        page_trees.push(tree);

        let sysmem_obj = RmUserObject {
            control_fd: -1,
            client,
            object: H_SYSMEM,
        };
        let mut backend = KernelUvmBackend::default();

        // 1. Complete 64 KiB aligned, contiguous sysmem replacement skips small-table allocation
        //    during preflight (using inspection-only peek, never nv_rs_rmapi_os_page_dma_batch),
        //    clears the old big PTE without detaching big_pt, and installs the new 64 KiB big PTE
        //    in that same big_pt with ZERO page-table allocations even under OOM.
        let peek_calls = std::rc::Rc::new(std::cell::Cell::new(0u32));
        {
            let calls = peek_calls.clone();
            let _peek = PeekDmaGuard::install(move |_gpu, tok, start_page, out| {
                assert_eq!(tok, OS_TOKEN);
                assert_eq!(start_page, 0);
                assert_eq!(out.len(), 16);
                calls.set(calls.get() + 1);
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_new + (i as u64) * PAGE_4K;
                }
                0
            });
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &sysmem_obj, 0),
                Ok(status::OK)
            );
            assert_eq!(peek_calls.get(), 1);
            {
                let tree = find_tree_mut(TOKEN).unwrap();
                let (p0, i0) = tree.pde0_of(base).unwrap();
                assert!(tree.find_child(p0, i0).is_none());
                assert_eq!(tree.pages.len(), pages_before);
                let bp = tree.find_big_child(p0, i0).unwrap();
                assert_eq!(tree.read64(bp, 0).unwrap(), expected_sysmem_pte(phys_old, false));
            }
            assert_eq!(backend.unmap_external(TOKEN, base, PAGE_64K), Ok(status::OK));
            let tree = find_tree_mut(TOKEN).unwrap();
            map_external_sysmem_runs_into(
                tree,
                &mut dma_buf,
                base,
                PAGE_64K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = phys_new + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            assert!(tree.find_child(p0, i0).is_none());
            assert_eq!(tree.pages.len(), pages_before);
            let bp = tree.find_big_child(p0, i0).unwrap();
            assert_eq!(tree.read64(bp, 0).unwrap(), expected_sysmem_pte(phys_new, false));
        }

        // 2. Partial 4 KiB replacement inside the 64 KiB window STILL reserves the small table
        //    (fails cleanly with NO_MEMORY under OOM without detaching/altering the big PTE).
        {
            let _peek = PeekDmaGuard::install(move |_gpu, _tok, _start, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_new + (i as u64) * PAGE_4K;
                }
                0
            });
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_4K, &sysmem_obj, 0),
                Ok(status::NO_MEMORY)
            );
        }

        // 3. When the inspection-only probe reports no pre-existing DMA mapping (OBJECT_NOT_FOUND)
        //    or non-contiguous DMA addresses, preflight conservatively reserves the small table.
        {
            let _peek = PeekDmaGuard::install(|_gpu, _tok, _start, _out| {
                nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0
            });
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &sysmem_obj, 0),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let _peek = PeekDmaGuard::install(move |_gpu, _tok, _start, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_new + (i as u64) * 2 * PAGE_4K;
                }
                0
            });
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &sysmem_obj, 0),
                Ok(status::NO_MEMORY)
            );
        }
        {
            let _peek = PeekDmaGuard::install(|_gpu, _tok, _start, _out| {
                nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0
            });
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, PAGE_64K, &sysmem_obj, 0),
                Ok(status::OK)
            );
            let tree = find_tree_mut(TOKEN).unwrap();
            let (p0, i0) = tree.pde0_of(base).unwrap();
            // Fallback small leaf is reserved unpublished so big_pt stays the only live leaf table
            // if the actual DMA map turns out 64 KiB contiguous, and release frees it cleanly.
            assert!(tree.find_child(p0, i0).is_none());
            assert_eq!(tree.reserved_page_count(), 1);
            assert_eq!(tree.pages.len(), pages_before);
            assert_eq!(
                backend.release_external_replace_reservations(TOKEN),
                Ok(())
            );
            assert_eq!(find_tree_mut(TOKEN).unwrap().reserved_page_count(), 0);
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn prepare_external_replace_fragmented_vram_cursor_preserves_aligned_2m_and_splits_unaligned() {
        use nv_rs_core::rmapi::memory::{Backing, Object, VideoRegion, PARAMS};

        let _tlb = TlbInvalidateGuard::completes();
        let _rm_lock = rmapi_node::lock_test_engine_pool();
        let rm_node = rmapi_node::test_rmapi_node();
        let page_trees = PageTreesTestGuard::lock();

        let caller = nv_rs_core::rmapi::server::Caller {
            owner: 1,
            pid: std::process::id(),
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let mut alloc = nv_rs_core::rmapi::server::Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        let mut noop = NoOpObjects;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node)
                    .server
                    .alloc(&caller, &mut alloc, false, &mut [], &mut noop)
            },
            status::OK
        );
        let client = alloc.new;
        let mut device = 0x2000u32;
        assert!(
            unsafe {
                (&mut *rm_node.node).server.import_resource(
                    &caller,
                    client,
                    client,
                    &mut device,
                    0x0080,
                    0xe0ac20,
                    false,
                )
            }
            .is_ok()
        );
        const GPU_ID: u32 = 7;
        const H_VRAM: u32 = 0x3201;
        let mut h_vram = H_VRAM;
        assert!(
            unsafe {
                (&mut *rm_node.node).server.import_resource(
                    &caller,
                    client,
                    device,
                    &mut h_vram,
                    nv_rs_core::rmapi::memory::CLASS_VIDEO,
                    0xed948f,
                    false,
                )
            }
            .is_ok()
        );

        // Build a fragmented 10 MiB VRAM allocation spanning 4 non-contiguous scatter segments
        // (4 MiB + 2 MiB + 2 MiB + 2 MiB) separated by 2 MiB blockers.
        let region = VideoRegion {
            base: 0,
            last: 0x013f_ffff,
        };
        let granted = unsafe {
            let mem = &mut (&mut *rm_node.node).classes.memory;
            for (i, blocker_base) in [0x0040_0000u64, 0x0080_0000, 0x00c0_0000]
                .into_iter()
                .enumerate()
            {
                mem.insert(Object {
                    client,
                    handle: 0x3210 + i as u32,
                    gpu: GPU_ID,
                    size: PAGE_2M,
                    backing: Backing::Video {
                        offset: blocker_base,
                        bytes: PAGE_2M,
                        page: PAGE_2M,
                        pte_kind: 0,
                        scatter_id: 0,
                    },
                    p2p: 0,
                    duped: false,
                    device_read_only: false,
                })
                .unwrap();
            }
            let mut blk = [0u8; PARAMS];
            blk[0..4].copy_from_slice(&0xc1d0_0001u32.to_le_bytes());
            blk[24..28].copy_from_slice(&(3u32 << 27).to_le_bytes()); // ALLOW_NONCONTIGUOUS
            blk[64..72].copy_from_slice(&(5 * PAGE_2M).to_le_bytes());
            let granted = mem
                .video_alloc_for_arch(GPU_ID, &mut blk, &region, false)
                .unwrap();
            assert_ne!(granted.scatter_id, 0);
            let mut segs = 0usize;
            mem.visit_video_extents(granted.offset, granted.size, granted.scatter_id, |_| {
                segs += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(segs, 4);
            mem.insert(Object {
                client,
                handle: H_VRAM,
                gpu: GPU_ID,
                size: granted.size,
                backing: Backing::Video {
                    offset: granted.offset,
                    bytes: granted.size,
                    page: granted.page,
                    pte_kind: granted.pte_kind,
                    scatter_id: granted.scatter_id,
                },
                p2p: 0,
                duped: false,
                device_read_only: false,
            })
            .unwrap();
            granted
        };

        const TOKEN: u64 = 0x10e;
        let base = 0x6_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.active = true;
        tree.token = TOKEN;
        tree.gpu_id = GPU_ID;
        tree.owner = 1;
        assert_eq!(tree.alloc_page(0), Some(0));

        // Install 2 MiB leaves at windows 0, 1, 2, 4 and a 4 KiB mapping at window 3 so preflight
        // skips window 3 while advancing the single forward scatter cursor across all 4 segments.
        for win in [0u64, 1, 2, 4] {
            let va = base + win * PAGE_2M;
            let pte = expected_sysmem_pte(0x9_0000_0000 + win * PAGE_2M, false);
            assert_eq!(tree.write_pte_2m(va, pte), HugeMapResult::Mapped);
        }
        assert!(tree.write_pte_4k(
            base + 3 * PAGE_2M,
            expected_sysmem_pte(0x9_0060_0000, false)
        ));
        let pages_before = tree.pages.len();
        page_trees.push(tree);

        let vram_obj = RmUserObject {
            control_fd: -1,
            client,
            object: H_VRAM,
        };
        let mut backend = KernelUvmBackend::default();

        // 1. Aligned replacement at offset=0 reuses all four 2 MiB slots across the 4-segment
        //    scatter chain with ZERO small-table allocations even under OOM.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN, base, granted.size, &vram_obj, 0),
                Ok(status::OK)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            assert_eq!(tree.pages.len(), pages_before);
            for win in [0u64, 1, 2, 4] {
                let (p0, i0) = tree.pde0_of(base + win * PAGE_2M).unwrap();
                assert!(tree.find_child(p0, i0).is_none());
            }
        }

        // 2. Replacing windows 0..4 with an unaligned 4 KiB offset shifts every 2 MiB window off
        //    alignment (and straddles segment boundaries), so preflight must reserve unpublished
        //    4 KiB leaf tables for all 4 windows (failing under OOM, succeeding otherwise) while
        //    leaving existing 2 MiB leaves intact until unmap + map_external runs under OOM.
        let unaligned_len = 4 * PAGE_2M;
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(
                    TOKEN,
                    base,
                    unaligned_len,
                    &vram_obj,
                    PAGE_4K
                ),
                Ok(status::NO_MEMORY)
            );
        }
        assert_eq!(
            backend.prepare_external_replace_tables(
                TOKEN,
                base,
                unaligned_len,
                &vram_obj,
                PAGE_4K
            ),
            Ok(status::OK)
        );
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            assert_eq!(tree.pages.len(), pages_before);
            // Windows 0, 1, 2 are 2 MiB leaves (3 unpublished 4 KiB leaf reservations); window 3
            // already has a 4 KiB table so it needs no new reservation.
            assert_eq!(tree.reserved_page_count(), 3);
            for win in [0u64, 1, 2, 4] {
                let (p0, i0) = tree.pde0_of(base + win * PAGE_2M).unwrap();
                assert!(tree.find_child(p0, i0).is_none());
            }
        }
        let attrs = MappingAttributes {
            gpu_uuid: [0; 16],
            mapping_type: 1,
            caching_type: 1,
            format_type: 0,
            element_bits: 0,
            compression_type: 0,
        };
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.unmap_external(TOKEN, base, unaligned_len),
                Ok(status::OK)
            );
            assert_eq!(
                backend.map_external(TOKEN, &vram_obj, base, unaligned_len, PAGE_4K, &attrs),
                Ok(status::OK)
            );
        }
        {
            let tree = find_tree_mut(TOKEN).unwrap();
            assert_eq!(tree.reserved_page_count(), 0);
            for win in [0u64, 1, 2, 3] {
                let (p0, i0) = tree.pde0_of(base + win * PAGE_2M).unwrap();
                assert!(tree.find_child(p0, i0).is_some());
            }
            // Window 4 was outside [base, base + 4 * PAGE_2M) and stays an intact 2 MiB leaf.
            let (p0, i0) = tree.pde0_of(base + 4 * PAGE_2M).unwrap();
            assert!(tree.find_child(p0, i0).is_none());
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    #[test]
    fn prepare_external_replace_reserves_absent_directories_and_hole_tables() {
        use nv_rs_core::rmapi::memory::{Backing, Object};

        let _tlb = TlbInvalidateGuard::completes();
        let _rm_lock = rmapi_node::lock_test_engine_pool();
        let rm_node = rmapi_node::test_rmapi_node();
        let page_trees = PageTreesTestGuard::lock();

        let caller = nv_rs_core::rmapi::server::Caller {
            owner: 1,
            pid: std::process::id(),
            admin: true,
            gpu_access: u32::MAX,
            pinned: false,
        };
        let mut alloc = nv_rs_core::rmapi::server::Alloc {
            root: 0,
            parent: 0,
            new: 0,
            class: 0x41,
            flags: 0,
        };
        let mut noop = NoOpObjects;
        assert_eq!(
            unsafe {
                (&mut *rm_node.node)
                    .server
                    .alloc(&caller, &mut alloc, false, &mut [], &mut noop)
            },
            status::OK
        );
        let client = alloc.new;
        let mut device = 0x2000u32;
        assert!(
            unsafe {
                (&mut *rm_node.node).server.import_resource(
                    &caller,
                    client,
                    client,
                    &mut device,
                    0x0080,
                    0xe0ac20,
                    false,
                )
            }
            .is_ok()
        );

        // 2 MiB aligned VRAM (for 2 MiB leaf on unmapped GPU B), 4 MiB unaligned VRAM (for
        // spanning replacement across a PDE0 directory boundary into a hole), 64 KiB sysmem,
        // and 4 MiB sysmem (for in-bounds 2 MiB DMA peek-miss and two-window OOM tests).
        const H_VRAM_2M: u32 = 0x3301;
        const H_VRAM_SPAN: u32 = 0x3302;
        const H_SYSMEM_64K: u32 = 0x3303;
        const H_SYSMEM_4M: u32 = 0x3304;
        const OS_TOKEN: u64 = 0x9010_cafe;
        const OS_TOKEN_4M: u64 = 0x9010_caff;
        let phys_2m = 0x6_0000_0000u64;
        let phys_span = 0x6_0020_1000u64;
        let phys_64k = 0x7_0010_0000u64;
        for (handle, offset, size) in [
            (H_VRAM_2M, phys_2m, PAGE_2M),
            (H_VRAM_SPAN, phys_span, 2 * PAGE_2M),
        ] {
            let mut h = handle;
            assert!(
                unsafe {
                    (&mut *rm_node.node).server.import_resource(
                        &caller,
                        client,
                        device,
                        &mut h,
                        nv_rs_core::rmapi::memory::CLASS_VIDEO,
                        0xed948f,
                        false,
                    )
                }
                .is_ok()
            );
            unsafe {
                (&mut *rm_node.node)
                    .classes
                    .memory
                    .insert(Object {
                        client,
                        handle,
                        gpu: 0,
                        size,
                        backing: Backing::Video {
                            offset,
                            bytes: size,
                            page: PAGE_4K,
                            pte_kind: 0,
                            scatter_id: 0,
                        },
                        p2p: 0,
                        duped: false,
                        device_read_only: false,
                    })
                    .unwrap();
            }
        }
        assert_eq!(
            unsafe {
                (&mut *rm_node.node).register_external_user_pages(
                    client,
                    device,
                    H_SYSMEM_64K,
                    0,
                    OS_TOKEN,
                    PAGE_64K,
                )
            },
            status::OK
        );
        assert_eq!(
            unsafe {
                (&mut *rm_node.node).register_external_user_pages(
                    client,
                    device,
                    H_SYSMEM_4M,
                    0,
                    OS_TOKEN_4M,
                    2 * PAGE_2M,
                )
            },
            status::OK
        );

        let vram_2m = RmUserObject {
            control_fd: -1,
            client,
            object: H_VRAM_2M,
        };
        let vram_span = RmUserObject {
            control_fd: -1,
            client,
            object: H_VRAM_SPAN,
        };
        let sysmem_64k = RmUserObject {
            control_fd: -1,
            client,
            object: H_SYSMEM_64K,
        };
        let sysmem_4m = RmUserObject {
            control_fd: -1,
            client,
            object: H_SYSMEM_4M,
        };
        let attrs = MappingAttributes {
            gpu_uuid: [0; 16],
            mapping_type: 1,
            caching_type: 1,
            format_type: 0,
            element_bits: 0,
            compression_type: 0,
        };

        // Tree A has an existing 2 MiB leaf at 0x3fe0_0000 (last slot of PDE0 #0) and NO PDE0
        // directory at 0x4000_0000 (first slot of PDE0 #1 — a hole across a PDE0 boundary).
        // Tree B is completely empty (only root PDE3): represents a second target GPU with no
        // prior mapping in the window.
        const TOKEN_A: u64 = 0xfeed_000a;
        const TOKEN_B: u64 = 0xfeed_000b;
        let span_base = 0x3fe0_0000u64;
        let hole_va = 0x4000_0000u64;
        let old_pte_a = expected_sysmem_pte(0x8_0000_0000, false);

        let mut tree_a = SysmemPageTree::new();
        tree_a.active = true;
        tree_a.token = TOKEN_A;
        tree_a.gpu_id = 0;
        assert_eq!(tree_a.alloc_page(0), Some(0));
        assert_eq!(tree_a.write_pte_2m(span_base, old_pte_a), HugeMapResult::Mapped);
        assert!(tree_a.pde0_of(hole_va).is_none());
        page_trees.push(tree_a);

        let mut tree_b = SysmemPageTree::new();
        tree_b.active = true;
        tree_b.token = TOKEN_B;
        tree_b.gpu_id = 0;
        assert_eq!(tree_b.alloc_page(0), Some(0));
        assert!(tree_b.pde0_of(span_base).is_none());
        page_trees.push(tree_b);

        let mut backend = KernelUvmBackend::default();

        // 1. Unmapped GPU B with 2 MiB aligned VRAM: under OOM, preflight MUST fail with
        //    NO_MEMORY before GPU A is touched; once preflight succeeds, GPU B holds unpublished
        //    PDE3..PDE0 directory reservations (live tree still untouched, NO leaf table), so
        //    map_external installs a 2 MiB leaf with zero further allocations under OOM.
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN_B, span_base, PAGE_2M, &vram_2m, 0),
                Ok(status::NO_MEMORY)
            );
        }
        assert_eq!(
            backend.prepare_external_replace_tables(TOKEN_B, span_base, PAGE_2M, &vram_2m, 0),
            Ok(status::OK)
        );
        let b_expected_pages = {
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            assert!(tree_b.pde0_of(span_base).is_none());
            assert_eq!(tree_b.pages.len(), 1);
            assert_eq!(tree_b.reserved_page_count(), 3); // PDE2, PDE1, PDE0
            // Repeat preflight with matching reservations is allocation-free and reports changed=false.
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                tree_b.prepare_replace_small_tables(span_base, PAGE_2M, |_| true, |_, _| false),
                (Ok(()), false)
            );
            tree_b.pages.len() + tree_b.reserved_page_count()
        };
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.map_external(TOKEN_B, &vram_2m, span_base, PAGE_2M, 0, &attrs),
                Ok(status::OK)
            );
        }
        {
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            let (p0, i0) = tree_b.pde0_of(span_base).unwrap();
            assert_eq!(tree_b.pages.len(), b_expected_pages);
            assert_eq!(tree_b.reserved_page_count(), 0);
            assert!(tree_b.find_child(p0, i0).is_none());
            assert!(tree_b.find_big_child(p0, i0).is_none());
            assert_eq!(
                tree_b.pde0_low(p0, i0).unwrap(),
                mmu_v2::make_pte_4k_kind(
                    phys_2m,
                    true,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                )
            );
        }

        // 2. Unmapped slot on GPU B with 64 KiB-aligned contiguous sysmem: preflight reserves
        //    unpublished directories + dedicated big leaf (no small_pt), and installation under
        //    OOM writes the 64 KiB PTE with zero fresh allocations.
        let va_64k = 0x6000_0000u64;
        {
            let _peek = PeekDmaGuard::install(move |_gpu, _tok, _start, out| {
                for (i, slot) in out.iter_mut().enumerate() {
                    *slot = phys_64k + (i as u64) * PAGE_4K;
                }
                0
            });
            {
                let _oom = PtAllocOomGuard::enable();
                assert_eq!(
                    backend.prepare_external_replace_tables(
                        TOKEN_B,
                        va_64k,
                        PAGE_64K,
                        &sysmem_64k,
                        0
                    ),
                    Ok(status::NO_MEMORY)
                );
            }
            assert_eq!(
                backend.prepare_external_replace_tables(TOKEN_B, va_64k, PAGE_64K, &sysmem_64k, 0),
                Ok(status::OK)
            );
            let pages_after_64k_install = {
                let tree_b = find_tree_mut(TOKEN_B).unwrap();
                assert!(tree_b.pde0_of(va_64k).is_none());
                assert!(tree_b.reserved_page_count() > 0);
                let _oom = PtAllocOomGuard::enable();
                assert_eq!(
                    tree_b.prepare_replace_small_tables(
                        va_64k,
                        PAGE_64K,
                        |_| false,
                        |_, _| true
                    ),
                    (Ok(()), false)
                );
                tree_b.pages.len() + tree_b.reserved_page_count()
            };
            let _oom = PtAllocOomGuard::enable();
            let mut dma_buf = [0u64; 512];
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            map_external_sysmem_runs_into(
                tree_b,
                &mut dma_buf,
                va_64k,
                PAGE_64K,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = phys_64k + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
            let (p0, i0) = tree_b.pde0_of(va_64k).unwrap();
            assert_eq!(tree_b.pages.len(), pages_after_64k_install);
            assert_eq!(tree_b.reserved_page_count(), 0);
            assert!(tree_b.find_child(p0, i0).is_none());
            let bp = tree_b.find_big_child(p0, i0).unwrap();
            assert_eq!(tree_b.read64(bp, 0).unwrap(), expected_sysmem_pte(phys_64k, false));
        }

        // 3. Single-GPU spanning replacement on GPU A across [0x3fe0_0000, 0x4020_0000): window 0
        //    holds an existing 2 MiB leaf and window 1 (0x4000_0000) is a hole in an unallocated
        //    PDE0 directory. Under OOM preflight fails before clearing window 0; once preflight
        //    succeeds, unpublished directories + 4 KiB tables are reserved so unmap + map_external
        //    across the whole 4 MiB span succeeds under OOM with zero fresh allocations.
        //    First verify that aborting preflight via `release_external_replace_reservations`
        //    releases every unpublished reservation and leaves the live tree completely untouched!
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.prepare_external_replace_tables(
                    TOKEN_A,
                    span_base,
                    2 * PAGE_2M,
                    &vram_span,
                    0
                ),
                Ok(status::NO_MEMORY)
            );
            let tree_a = find_tree_mut(TOKEN_A).unwrap();
            let (p0, i0) = tree_a.pde0_of(span_base).unwrap();
            assert_eq!(tree_a.pde0_low(p0, i0).unwrap(), old_pte_a);
            assert!(tree_a.pde0_of(hole_va).is_none());
            assert_eq!(tree_a.reserved_page_count(), 0);
        }
        let a_pages_before = find_tree_mut(TOKEN_A).unwrap().pages.len();
        assert_eq!(
            backend.prepare_external_replace_tables(TOKEN_A, span_base, 2 * PAGE_2M, &vram_span, 0),
            Ok(status::OK)
        );
        {
            let tree_a = find_tree_mut(TOKEN_A).unwrap();
            assert_eq!(tree_a.pages.len(), a_pages_before);
            assert!(tree_a.pde0_of(hole_va).is_none());
            assert!(tree_a.reserved_page_count() > 0);
        }
        assert_eq!(
            backend.release_external_replace_reservations(TOKEN_A),
            Ok(())
        );
        {
            let tree_a = find_tree_mut(TOKEN_A).unwrap();
            assert_eq!(tree_a.pages.len(), a_pages_before);
            assert_eq!(tree_a.reserved_page_count(), 0);
            assert!(tree_a.pde0_of(hole_va).is_none());
        }
        // Now re-prepare and complete unmap + map_external under OOM.
        assert_eq!(
            backend.prepare_external_replace_tables(TOKEN_A, span_base, 2 * PAGE_2M, &vram_span, 0),
            Ok(status::OK)
        );
        {
            let _oom = PtAllocOomGuard::enable();
            assert_eq!(
                backend.unmap_external(TOKEN_A, span_base, 2 * PAGE_2M),
                Ok(status::OK)
            );
            assert_eq!(
                backend.map_external(TOKEN_A, &vram_span, span_base, 2 * PAGE_2M, 0, &attrs),
                Ok(status::OK)
            );
        }
        {
            let tree_a = find_tree_mut(TOKEN_A).unwrap();
            assert_eq!(tree_a.reserved_page_count(), 0);
            let (p0_h, i0_h) = tree_a.pde0_of(hole_va).unwrap();
            let sp_h = tree_a.find_child(p0_h, i0_h).unwrap();
            assert_eq!(
                tree_a.read64(sp_h, 0).unwrap(),
                mmu_v2::make_pte_4k_kind(
                    phys_span + PAGE_2M,
                    true,
                    Protection::ReadWriteAtomic,
                    false,
                    mmu_v2::PTE_KIND_PITCH,
                )
            );
        }

        // 4. DMA peek miss (`OBJECT_NOT_FOUND`) on an in-bounds 2 MiB sysmem object reserves
        //    unpublished fallback pages without pre-attaching `small_pt`, so when the actual DMA
        //    fetch returns 2 MiB-contiguous sysmem, `map_external_sysmem_runs_into` STILL installs
        //    a 2 MiB leaf under OOM and `release_external_replace_reservations` frees the unused
        //    fallback reserve. Assert the 512-page peek hook actually ran.
        let va_2m_peek_miss = 0x8000_0000u64;
        let phys_2m_sys = 0x9_0000_0000u64;
        {
            let peek_calls = std::rc::Rc::new(std::cell::Cell::new(0u32));
            let calls = peek_calls.clone();
            let _peek = PeekDmaGuard::install(move |_gpu, tok, start, out| {
                assert_eq!(tok, OS_TOKEN_4M);
                assert_eq!(start, 0);
                assert_eq!(out.len(), 512);
                calls.set(calls.get() + 1);
                nv_rs_core::rmapi::status::OBJECT_NOT_FOUND.0
            });
            assert_eq!(
                backend.prepare_external_replace_tables(
                    TOKEN_B,
                    va_2m_peek_miss,
                    PAGE_2M,
                    &sysmem_4m,
                    0
                ),
                Ok(status::OK)
            );
            assert!(
                peek_calls.get() >= 1,
                "expected 512-page DMA peek hook to run for in-bounds 2 MiB sysmem object"
            );
        }
        {
            let _oom = PtAllocOomGuard::enable();
            let mut dma_buf = [0u64; 512];
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            map_external_sysmem_runs_into(
                tree_b,
                &mut dma_buf,
                va_2m_peek_miss,
                PAGE_2M,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = phys_2m_sys + (i as u64) * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
            let (p0, i0) = tree_b.pde0_of(va_2m_peek_miss).unwrap();
            assert!(tree_b.find_child(p0, i0).is_none());
            assert!(tree_b.find_big_child(p0, i0).is_none());
            assert_eq!(
                tree_b.pde0_low(p0, i0).unwrap(),
                expected_sysmem_pte(phys_2m_sys, false)
            );
            // The unused fallback 4 KiB leaf reservation is still in `reserved_pages` until released.
            assert_eq!(tree_b.reserved_page_count(), 1);
        }
        assert_eq!(
            backend.release_external_replace_reservations(TOKEN_B),
            Ok(())
        );
        assert_eq!(find_tree_mut(TOKEN_B).unwrap().reserved_page_count(), 0);

        // 5. Full 2 MiB non-contiguous 4 KiB fallback run coalesces across 64 KiB chunk boundaries
        //    and populates all 512 4 KiB PTEs accurately.
        let va_4k_batch = 0x8020_0000u64;
        {
            let mut dma_buf = [0u64; 512];
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            map_external_sysmem_runs_into(
                tree_b,
                &mut dma_buf,
                va_4k_batch,
                PAGE_2M,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                |_page, out| {
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = 0xa_0000_0000u64 + (i as u64) * 2 * PAGE_4K;
                    }
                    0
                },
            )
            .unwrap();
            let (p0, i0) = tree_b.pde0_of(va_4k_batch).unwrap();
            assert!(tree_b.find_big_child(p0, i0).is_none());
            let sp = tree_b.find_child(p0, i0).unwrap();
            for i in 0..512usize {
                assert_eq!(
                    tree_b.read64(sp, (i as u32) * 8).unwrap(),
                    expected_sysmem_pte(0xa_0000_0000u64 + (i as u64) * 2 * PAGE_4K, false)
                );
            }
        }

        // 6. Two-window sysmem replacement under OOM: Window 1 has a promotable 64 KiB prefix
        //    followed by a non-contiguous 4 KiB tail (preflight reserves 1 small leaf), while
        //    Window 2 is pure 64 KiB contiguous (preflight reserves 1 big leaf). Window 1's
        //    optional 64 KiB prefix MUST NOT steal Window 2's dedicated big-leaf reservation, so
        //    installing both windows under OOM succeeds completely with zero leftover reservations.
        let va_two_win = 0x8040_0000u64;
        let fill_two_win_dma = |start_page: u64, out: &mut [u64]| {
            for (i, slot) in out.iter_mut().enumerate() {
                let p = start_page + i as u64;
                if p < 512 {
                    // Window 1: first 16 pages (64 KiB) contiguous, remaining 496 pages strided.
                    if p < 16 {
                        *slot = 0xb_0000_0000u64 + p * PAGE_4K;
                    } else {
                        *slot = 0xb_0010_0000u64 + (p - 16) * 2 * PAGE_4K;
                    }
                } else {
                    // Window 2: 32 distinct 64 KiB-contiguous chunks (non-2M-contiguous overall).
                    let w2 = p - 512;
                    let chunk = w2 / 16;
                    let sub = w2 % 16;
                    *slot = 0xc_0000_0000u64 + chunk * 2 * PAGE_64K + sub * PAGE_4K;
                }
            }
            0
        };
        {
            let _peek = PeekDmaGuard::install(move |_gpu, tok, start, out| {
                assert_eq!(tok, OS_TOKEN_4M);
                fill_two_win_dma(start, out)
            });
            assert_eq!(
                backend.prepare_external_replace_tables(
                    TOKEN_B,
                    va_two_win,
                    2 * PAGE_2M,
                    &sysmem_4m,
                    0
                ),
                Ok(status::OK)
            );
        }
        {
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            assert_eq!(tree_b.reserved_pages[4].len(), 1);
            assert_eq!(
                tree_b.reserved_pages[usize::from(RESERVED_BIG_LEAF_LEVEL)].len(),
                1
            );
        }
        {
            let _oom = PtAllocOomGuard::enable();
            let mut dma_buf = [0u64; 512];
            let tree_b = find_tree_mut(TOKEN_B).unwrap();
            map_external_sysmem_runs_into(
                tree_b,
                &mut dma_buf,
                va_two_win,
                2 * PAGE_2M,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                fill_two_win_dma,
            )
            .unwrap();
            assert_eq!(tree_b.reserved_page_count(), 0);
            let (p0_1, i0_1) = tree_b.pde0_of(va_two_win).unwrap();
            assert!(tree_b.find_big_child(p0_1, i0_1).is_none());
            let sp_1 = tree_b.find_child(p0_1, i0_1).unwrap();
            assert_eq!(
                tree_b.read64(sp_1, 0).unwrap(),
                expected_sysmem_pte(0xb_0000_0000u64, false)
            );
            let (p0_2, i0_2) = tree_b.pde0_of(va_two_win + PAGE_2M).unwrap();
            assert!(tree_b.find_child(p0_2, i0_2).is_none());
            let bp_2 = tree_b.find_big_child(p0_2, i0_2).unwrap();
            assert_eq!(
                tree_b.read64(bp_2, 0).unwrap(),
                expected_sysmem_pte(0xc_0000_0000u64, false)
            );
            assert_eq!(
                tree_b.read64(bp_2, 31 * 8).unwrap(),
                expected_sysmem_pte(0xc_0000_0000u64 + 31 * 2 * PAGE_64K, false)
            );
        }
    }

    #[test]
    fn optional_64k_promotion_preserves_vector_capacity_for_reserved_small_table() {
        let mut pools = SemaphorePoolTable::new();
        let dir_base = 0x2_0000_0000u64;
        let target_va = dir_base + 3 * PAGE_2M;
        let len = PAGE_64K + PAGE_4K;

        let make_prepared_tree = |token: u64| {
            let mut tree = SysmemPageTree::new();
            tree.active = true;
            tree.token = token;
            tree.owner = 1;
            assert_eq!(tree.alloc_page(0), Some(0));
            // Populate root + 3 directories + 3 unrelated leaf tables = 7 live entries inside an
            // 8-slot `pages` vector (`cap == 8`), leaving exactly ONE vacant vector slot.
            for w in 0..3u64 {
                let va = dir_base + w * PAGE_2M;
                assert!(
                    tree.write_pte_4k(va, expected_sysmem_pte(0x5_0000_0000 + w * PAGE_4K, false))
                );
            }
            assert_eq!(tree.pages.len(), 7);
            assert_eq!(tree.pages.cap(), 8);
            // Preflight an empty fourth slot under those existing directories for a mixed window
            // (64 KiB contiguous prefix + 4 KiB non-contiguous tail): reserves 1 small leaf, and
            // the 8th slot already satisfies `pages.cap()`.
            assert_eq!(
                tree.prepare_replace_small_tables(target_va, len, |_| false, |_, _| false),
                (Ok(()), false)
            );
            assert_eq!(tree.reserved_pages[4].len(), 1);
            assert_eq!(tree.pages.len(), 7);
            assert_eq!(tree.pages.cap(), 8);
            tree
        };

        let fill_mixed = |_start_page: u64, out: &mut [u64]| {
            for (i, slot) in out.iter_mut().enumerate() {
                if i < 16 {
                    *slot = 0x7_0000_0000u64 + (i as u64) * PAGE_4K;
                } else {
                    *slot = 0x7_0010_0000u64 + ((i - 16) as u64) * 2 * PAGE_4K;
                }
            }
            0
        };

        // 1. Guard ON: force `pages` vector growth failure ONLY (fresh page allocation still
        //    succeeds). Optional 64 KiB promotion must NOT consume slot 8, falling back cleanly
        //    to the reserved 4 KiB table so installation succeeds using slot 8 with zero growth.
        let mut tree_oom = make_prepared_tree(0xfeed_000c);
        {
            let _vec_oom = PagesVecGrowOomGuard::enable();
            let mut dma_buf = [0u64; 512];
            map_external_sysmem_runs_into(
                &mut tree_oom,
                &mut dma_buf,
                target_va,
                len,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                fill_mixed,
            )
            .unwrap();
        }
        assert_eq!(tree_oom.reserved_page_count(), 0);
        assert_eq!(tree_oom.pages.len(), 8);
        assert_eq!(tree_oom.pages.cap(), 8);
        {
            let (p0, i0) = tree_oom.pde0_of(target_va).unwrap();
            assert!(tree_oom.find_big_child(p0, i0).is_none());
            let sp = tree_oom.find_child(p0, i0).unwrap();
            assert_eq!(
                tree_oom.read64(sp, 0).unwrap(),
                expected_sysmem_pte(0x7_0000_0000, false)
            );
            assert_eq!(
                tree_oom.read64(sp, 16 * 8).unwrap(),
                expected_sysmem_pte(0x7_0010_0000, false)
            );
        }
        tree_oom.destroy(&mut pools);

        // 2. Guard OFF from the EXACT same initial state (`len == 7, cap == 8, 1 reserved small
        //    leaf`): optional 64 KiB promotion grows `pages` (`cap > 8`), attaches `big_pt`, and
        //    the 4 KiB tail consumes the reserved small leaf (`len == 9`, 0 remaining reserves).
        let mut tree_grow = make_prepared_tree(0xfeed_000d);
        {
            let mut dma_buf = [0u64; 512];
            map_external_sysmem_runs_into(
                &mut tree_grow,
                &mut dma_buf,
                target_va,
                len,
                0,
                Protection::ReadWriteAtomic,
                false,
                mmu_v2::PTE_KIND_GENERIC_16BX2,
                fill_mixed,
            )
            .unwrap();
        }
        assert_eq!(tree_grow.reserved_page_count(), 0);
        assert!(tree_grow.pages.cap() > 8);
        assert_eq!(tree_grow.pages.len(), 9);
        {
            let (p0, i0) = tree_grow.pde0_of(target_va).unwrap();
            let bp = tree_grow.find_big_child(p0, i0).unwrap();
            let sp = tree_grow.find_child(p0, i0).unwrap();
            assert_eq!(
                tree_grow.read64(bp, 0).unwrap(),
                expected_sysmem_pte(0x7_0000_0000, false)
            );
            assert_eq!(
                tree_grow.read64(sp, 16 * 8).unwrap(),
                expected_sysmem_pte(0x7_0010_0000, false)
            );
        }
        tree_grow.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn split_64k_phase2_failure_restores_64k_pte_zeros_small_ptes_and_latches_rollback() {
        let _tlb = TlbInvalidateGuard::completes();
        let mut pools = SemaphorePoolTable::new();
        let mut tree = SysmemPageTree::new();
        tree.token = 0xfeed_1001;
        tree.gpu_id = 0x10;
        tree.active = true;
        assert_eq!(tree.alloc_page(0), Some(0));
        let va = 0x0000_0001_0000_0000u64;
        let base_dma = 0x0000_0005_0000_0000u64;
        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            va,
            64 * 1024,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_off, dst| {
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = base_dma + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        let (p0, i0) = tree.pde0_of(va).unwrap();
        let big_pt = tree.find_big_child(p0, i0).unwrap();
        let orig_pte = tree.read64(big_pt, 0).unwrap();
        assert_ne!(orig_pte & mmu_v2::PTE_VALID_TRUE, 0);
        // Attach a small table with an unreachable/stale vid generation so phase-2 small_pt
        // writes fail after phase-1 `unmapped_pte_64k` + TLB invalidate already succeeded.
        let small_pt = tree.attach_small_table(p0, i0).unwrap();
        tree.pages.as_mut_slice()[small_pt].vid_gen = 99;
        assert!(!tree.tlb_rollback_pending);

        let ok = tree.split_64k_if_valid(p0, i0, va, small_pt, true, SplitTlb::Locked);
        assert!(!ok, "phase-2 small_pt write failure must fail split");
        assert_eq!(
            tree.read64(big_pt, 0).unwrap(),
            orig_pte,
            "64 KiB PTE must be restored after phase-2 failure"
        );
        assert!(
            tree.tlb_rollback_pending,
            "phase-2 failure after phase-1 invalidate must latch tlb_rollback_pending"
        );
        // Restore vid_gen to inspect small_pt entries (none may remain valid beside big_pt).
        tree.pages.as_mut_slice()[small_pt].vid_gen = 0;
        for sub in 0..16u32 {
            assert_eq!(tree.read64(small_pt, sub * 8).unwrap(), 0);
        }

        tree.destroy(&mut pools);
        pools.pools.clear_and_free();
    }

    #[test]
    fn unmap_external_checked_reports_post_unmap_unconfirmed_when_vram_write_fails() {
        let _tlb = TlbInvalidateGuard::completes();
        let page_trees = PageTreesTestGuard::lock();
        let token = 0xfeed_1002u64;
        let va = 0x0000_0002_0000_0000u64;
        let mut tree = SysmemPageTree::new();
        tree.token = token;
        tree.gpu_id = 0x11;
        tree.active = true;
        assert_eq!(tree.alloc_page(0), Some(0));
        let mut dma_buf = [0u64; 512];
        map_external_sysmem_runs_into(
            &mut tree,
            &mut dma_buf,
            va,
            64 * 1024,
            0,
            Protection::ReadWriteAtomic,
            false,
            mmu_v2::PTE_KIND_GENERIC_16BX2,
            |_off, dst| {
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = 0x0000_0006_0000_0000u64 + (i as u64) * PAGE_4K;
                }
                0
            },
        )
        .unwrap();
        // Force VRAM write refusal on the leaf big_pt so `unmap_range` returns `false`.
        let (p0, i0) = tree.pde0_of(va).unwrap();
        let big_pt = tree.find_big_child(p0, i0).unwrap();
        tree.pages.as_mut_slice()[big_pt].vid_gen = 99;
        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        let outcome = backend.unmap_external_checked(token, va, 64 * 1024).unwrap();
        assert_eq!(
            outcome,
            UnmapOutcome::PostUnmapUnconfirmed(status::NO_MEMORY),
            "refused leaf PTE clear must never return Ok and unpin backing"
        );
        let tree = find_tree_mut(token).unwrap();
        assert!(tree.tlb_rollback_pending);
        tree.pages.as_mut_slice()[big_pt].vid_gen = 0;
    }

    #[test]
    fn reserve_deferred_external_pins_preallocates_capacity_for_teardown() {
        let page_trees = PageTreesTestGuard::lock();
        let token = 0xfeed_1003u64;
        let mut tree = SysmemPageTree::new();
        tree.token = token;
        tree.gpu_id = 0x12;
        tree.active = true;
        page_trees.push(tree);

        let mut backend = KernelUvmBackend::default();
        assert_eq!(
            backend.reserve_deferred_external_pins(token, 32).unwrap(),
            status::OK
        );
        let cap = find_tree_mut(token).unwrap().deferred_external_pins.cap();
        assert!(cap >= 32);
        for pin in 1u32..=32 {
            backend
                .defer_external_pin_on_va_space_destroy(token, pin)
                .unwrap();
        }
        let tree = find_tree_mut(token).unwrap();
        assert_eq!(tree.deferred_external_pins.len(), 32);
        assert_eq!(tree.deferred_external_pins.cap(), cap);
        tree.deferred_external_pins.clear_and_free();
    }
}
