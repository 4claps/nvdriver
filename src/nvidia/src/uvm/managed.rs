//! Managed memory (`cudaMallocManaged`) as stock nvidia-uvm 620.73.04 lays it out, as pure `#![forbid(unsafe_code)]`
//! code: VA block geometry, 512-bit page masks, block-level 2 MiB / 4 KiB PTE operations (S1), lazy population (S4b),
//! and S5 VRAM residency with CE migration (`uvm_managed=3`), pool state machine (`UvmPmmPool`), pure migration /
//! teardown planners obeying invariants I1–I7, stock residency selection with CPU fallback, and the stock prefetch
//! heuristic.
//!
//! Stock paths are relative to `kernel-open/nvidia-uvm` of open-gpu-kernel-modules 620.73.04.
#![forbid(unsafe_code)]

use super::va_space::{ManagedPolicy, ProcessorId, Protection, ReadDuplicationPolicy};

/// `UVM_VA_BLOCK_BITS` (uvm_va_block_types.h:42): a block never spans more than one 2 MiB-aligned window.
pub const VA_BLOCK_BITS: u32 = 21;
/// `UVM_VA_BLOCK_SIZE` (uvm_va_block_types.h:45).
pub const VA_BLOCK_SIZE: u64 = 1 << VA_BLOCK_BITS;
/// `PAGE_SIZE` on x86-64.
pub const PAGE_SIZE: u64 = 0x1000;
/// `PAGES_PER_UVM_VA_BLOCK` (uvm_va_block_types.h:50).
pub const PAGES_PER_BLOCK: usize = (VA_BLOCK_SIZE / PAGE_SIZE) as usize;

/// `UVM_VA_BLOCK_ALIGN_DOWN` (uvm_va_block_types.h:47).
pub const fn block_align_down(addr: u64) -> u64 {
    addr & !(VA_BLOCK_SIZE - 1)
}

/// `UVM_VA_BLOCK_ALIGN_UP` (uvm_va_block_types.h:48), with C's unsigned wrap past the top of the address space.
pub const fn block_align_up(addr: u64) -> u64 {
    block_align_down(addr.wrapping_add(VA_BLOCK_SIZE - 1))
}

/// `uvm_page_mask_t` (uvm_va_block_types.h:64-67): one bit per 4 KiB page of a block, page 0 in bit 0 of word 0.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageMask {
    pub words: [u64; PAGES_PER_BLOCK / 64],
}

impl PageMask {
    pub const fn empty() -> Self {
        Self {
            words: [0; PAGES_PER_BLOCK / 64],
        }
    }

    /// The mask of `region` (`uvm_page_mask_region_fill` on an empty mask).
    pub fn of_region(region: BlockRegion) -> Self {
        let mut m = Self::empty();
        m.region_fill(region);
        m
    }

    pub fn test(&self, page: usize) -> bool {
        page < PAGES_PER_BLOCK && (self.words[page / 64] >> (page % 64)) & 1 != 0
    }

    pub fn set(&mut self, page: usize) {
        if page < PAGES_PER_BLOCK {
            self.words[page / 64] |= 1u64 << (page % 64);
        }
    }

    pub fn clear(&mut self, page: usize) {
        if page < PAGES_PER_BLOCK {
            self.words[page / 64] &= !(1u64 << (page % 64));
        }
    }

    /// `uvm_page_mask_region_fill`.
    pub fn region_fill(&mut self, region: BlockRegion) {
        for page in region.pages() {
            self.set(page);
        }
    }

    /// `uvm_page_mask_region_clear`.
    pub fn region_clear(&mut self, region: BlockRegion) {
        for page in region.pages() {
            self.clear(page);
        }
    }

    /// `uvm_page_mask_weight`.
    pub fn weight(&self) -> u32 {
        let mut n = 0;
        for w in self.words {
            n += w.count_ones();
        }
        n
    }

    /// `uvm_page_mask_empty`.
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|w| *w == 0)
    }

    /// `uvm_page_mask_full` over the whole 2 MiB window.
    pub fn is_full(&self) -> bool {
        self.words.iter().all(|w| *w == u64::MAX)
    }

    /// `uvm_page_mask_and`: the pages in both.
    pub fn and(&self, other: &Self) -> Self {
        let mut m = *self;
        for (w, o) in m.words.iter_mut().zip(other.words.iter()) {
            *w &= *o;
        }
        m
    }

    /// `uvm_page_mask_andnot`: the pages of `self` not in `other`.
    pub fn and_not(&self, other: &Self) -> Self {
        let mut m = *self;
        for (w, o) in m.words.iter_mut().zip(other.words.iter()) {
            *w &= !*o;
        }
        m
    }

    /// `uvm_page_mask_or`.
    pub fn or(&self, other: &Self) -> Self {
        let mut m = *self;
        for (w, o) in m.words.iter_mut().zip(other.words.iter()) {
            *w |= *o;
        }
        m
    }

    /// `uvm_page_mask_shift_right` (`bitmap_shift_right`): page `p` of the result is page `p + shift`.
    pub fn shift_right(&self, shift: usize) -> Self {
        let mut m = Self::empty();
        for page in 0..PAGES_PER_BLOCK.saturating_sub(shift) {
            if self.test(page + shift) {
                m.set(page);
            }
        }
        m
    }

    /// `uvm_page_mask_shift_left` (`bitmap_shift_left`, uvm_perf_prefetch.c:267): page `p + shift` of the result is
    /// page `p`.
    pub fn shift_left(&self, shift: usize) -> Self {
        let mut m = Self::empty();
        for page in 0..PAGES_PER_BLOCK.saturating_sub(shift) {
            if self.test(page) {
                m.set(page + shift);
            }
        }
        m
    }

    /// `uvm_page_mask_intersects`.
    pub fn intersects(&self, other: &Self) -> bool {
        self.words
            .iter()
            .zip(other.words.iter())
            .any(|(a, b)| (*a & *b) != 0)
    }

    /// Whether every set page in `self` is also set in `other`.
    pub fn is_subset_of(&self, other: &Self) -> bool {
        self.words
            .iter()
            .zip(other.words.iter())
            .all(|(a, b)| (*a & !*b) == 0)
    }

    /// Lowest set page index (`0..PAGES_PER_BLOCK`), or `None` when empty.
    pub fn first_set(&self) -> Option<usize> {
        for (w, &bits) in self.words.iter().enumerate() {
            if bits != 0 {
                return Some(w * 64 + bits.trailing_zeros() as usize);
            }
        }
        None
    }

    /// `uvm_page_mask_region_empty`.
    pub fn region_empty(&self, region: BlockRegion) -> bool {
        !region.pages().any(|p| self.test(p))
    }

    /// Sets every 64-bit word in place to `word` without constructing a stack temporary or
    /// letting LLVM lower the 64-byte store to a `memset` libcall (kernel-object constraint;
    /// `[u64; 8]` words rather than `&mut [u8]` bytes for `le::idx::zero`).
    pub fn fill_all_in_place(&mut self, word: u64) {
        for w in &mut self.words {
            *w = core::hint::black_box(word);
        }
    }

    /// Clears every bit in place without constructing a stack temporary or emitting a `memset` GOT relocation.
    pub fn clear_all_in_place(&mut self) {
        self.fill_all_in_place(0);
    }

    /// The next contiguous run `[first, outer)` of set pages at or after `from_page`, for coalescing CE `memset_8` /
    /// `memcopy` transfers (`for_each_va_block_subregion_in_mask`, uvm_va_block.c:2818).
    pub fn next_contiguous_run(&self, from_page: usize) -> Option<BlockRegion> {
        let first = (from_page..PAGES_PER_BLOCK).find(|p| self.test(*p))?;
        let outer = (first + 1..PAGES_PER_BLOCK)
            .find(|p| !self.test(*p))
            .unwrap_or(PAGES_PER_BLOCK);
        Some(BlockRegion::new(first, outer))
    }

    /// `uvm_page_mask_region_weight`.
    pub fn region_weight(&self, region: BlockRegion) -> u32 {
        region.pages().filter(|p| self.test(*p)).count() as u32
    }

    /// The lowest and one past the highest set page (`uvm_va_block_region_from_mask`), `None` when empty.
    pub fn bounds(&self) -> Option<BlockRegion> {
        let first = (0..PAGES_PER_BLOCK).find(|p| self.test(*p))?;
        let last = (0..PAGES_PER_BLOCK).rev().find(|p| self.test(*p))?;
        Some(BlockRegion::new(first, last + 1))
    }
}

/// `uvm_va_block_region_t` (uvm_va_block_types.h:96-110): pages `[first, outer)` of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockRegion {
    pub first: u16,
    pub outer: u16,
}

impl BlockRegion {
    /// `uvm_va_block_region`; the bounds are clamped to a block.
    pub fn new(first: usize, outer: usize) -> Self {
        let outer = outer.min(PAGES_PER_BLOCK);
        let first = first.min(outer);
        Self {
            first: first as u16,
            outer: outer as u16,
        }
    }

    /// `uvm_va_block_region_num_pages`.
    pub fn num_pages(&self) -> usize {
        usize::from(self.outer.saturating_sub(self.first))
    }

    pub fn pages(&self) -> core::ops::Range<usize> {
        usize::from(self.first)..usize::from(self.outer)
    }

    /// `uvm_va_block_region_contains_region`.
    pub fn contains_region(&self, sub: BlockRegion) -> bool {
        sub.first >= self.first && sub.outer <= self.outer
    }
}

/// One VA block of a managed range: `[start, end]` inclusive, inside one 2 MiB window, as `uvm_va_block_create`
/// receives it from `block_calc_start` / `block_calc_end` (uvm_va_range.c:118-134).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub start: u64,
    /// Inclusive.
    pub end: u64,
}

impl Block {
    /// `uvm_va_block_size`.
    pub fn size(&self) -> u64 {
        self.end - self.start + 1
    }

    /// `uvm_va_block_num_cpu_pages`.
    pub fn num_pages(&self) -> usize {
        (self.size() / PAGE_SIZE) as usize
    }

    /// The 2 MiB-aligned window the block lies in.
    pub fn window(&self) -> u64 {
        block_align_down(self.start)
    }

    /// Whether the block covers its whole window (the only blocks a 2 MiB chunk or PTE can back,
    /// uvm_va_block.c:7398-7405).
    pub fn is_full_window(&self) -> bool {
        self.start == self.window() && self.size() == VA_BLOCK_SIZE
    }

    /// `uvm_va_block_cpu_page_index` (uvm_va_block.h:1582-1587): the page of `addr`, counted from `start`.
    pub fn page_index(&self, addr: u64) -> Option<usize> {
        (addr >= self.start && addr <= self.end).then(|| ((addr - self.start) / PAGE_SIZE) as usize)
    }

    /// `uvm_va_block_cpu_page_address`.
    pub fn page_address(&self, page: usize) -> u64 {
        self.start + page as u64 * PAGE_SIZE
    }

    /// `uvm_va_block_region_from_block`.
    pub fn region(&self) -> BlockRegion {
        BlockRegion::new(0, self.num_pages())
    }

    /// `uvm_va_block_region_from_start_end` (uvm_va_block.h:1649-1663) for `[start, end]` clipped to the block;
    /// `None` when they do not meet.
    pub fn region_from_start_end(&self, start: u64, end: u64) -> Option<BlockRegion> {
        let s = start.max(self.start);
        let e = end.min(self.end);
        if s > e {
            return None;
        }
        Some(BlockRegion::new(
            ((s - self.start) / PAGE_SIZE) as usize,
            ((e - self.start) / PAGE_SIZE) as usize + 1,
        ))
    }

    /// The window-relative page index (VA bits 20:12) of block page `page`: what a PTE slot is indexed by.
    pub fn window_page(&self, page: usize) -> usize {
        ((self.start - self.window()) / PAGE_SIZE) as usize + page
    }

    /// The block's pages as a window-relative mask.
    pub fn window_mask(&self) -> PageMask {
        let first = self.window_page(0);
        PageMask::of_region(BlockRegion::new(first, first + self.num_pages()))
    }
}

/// The block layout of a managed VA range `[start, end]` (inclusive end, `va_range.node`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RangeGeometry {
    pub start: u64,
    /// Inclusive.
    pub end: u64,
}

impl RangeGeometry {
    /// A page-aligned, non-empty range; `None` otherwise.
    pub fn new(start: u64, end: u64) -> Option<Self> {
        (start <= end
            && start.is_multiple_of(PAGE_SIZE)
            && (end.wrapping_add(1)).is_multiple_of(PAGE_SIZE))
        .then_some(Self { start, end })
    }

    /// `uvm_va_range_num_blocks` (uvm_va_range.c:2026-2031).
    pub fn num_blocks(&self) -> usize {
        // `end` is inclusive and ends a page, so aligning it up always reaches past it
        let start = block_align_down(self.start);
        let end = block_align_up(self.end);
        (end.wrapping_sub(start) / VA_BLOCK_SIZE) as usize
    }

    /// `uvm_va_range_block_index` (uvm_va_range.c:2033-2052).
    pub fn block_index(&self, addr: u64) -> Option<usize> {
        (addr >= self.start && addr <= self.end)
            .then(|| (addr / VA_BLOCK_SIZE - self.start / VA_BLOCK_SIZE) as usize)
    }

    /// `block_calc_start` / `block_calc_end` (uvm_va_range.c:118-134).
    pub fn block(&self, index: usize) -> Option<Block> {
        if index >= self.num_blocks() {
            return None;
        }
        let block_start = block_align_down(self.start) + index as u64 * VA_BLOCK_SIZE;
        let start = self.start.max(block_start);
        let block_end = block_align_down(start) + (VA_BLOCK_SIZE - 1);
        let end = self.end.min(block_end);
        Some(Block { start, end })
    }
}

/// `uvm_fault_access_type_t` (uvm_hal_types.h:284-292).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum AccessType {
    Prefetch = 0,
    Read = 1,
    Write = 2,
    AtomicWeak = 3,
    AtomicStrong = 4,
}

/// A mask of [`AccessType`]s (`uvm_fault_access_type_mask_bit`).
pub const fn access_bit(access: AccessType) -> u32 {
    1 << access as u32
}

/// `uvm_fault_access_type_mask_highest` (uvm_hal_types.h:316-327): `__fls` of a non-empty mask.
pub fn access_mask_highest(mask: u32) -> Option<AccessType> {
    if mask == 0 || mask >= 1 << 5 {
        return None;
    }
    access_from_index(31 - mask.leading_zeros())
}

/// `uvm_fault_access_type_mask_lowest` (uvm_hal_types.h:329-340): `__ffs` of a non-empty mask.
pub fn access_mask_lowest(mask: u32) -> Option<AccessType> {
    if mask == 0 || mask >= 1 << 5 {
        return None;
    }
    access_from_index(mask.trailing_zeros())
}

fn access_from_index(i: u32) -> Option<AccessType> {
    Some(match i {
        0 => AccessType::Prefetch,
        1 => AccessType::Read,
        2 => AccessType::Write,
        3 => AccessType::AtomicWeak,
        4 => AccessType::AtomicStrong,
        _ => return None,
    })
}

/// `uvm_perf_thrashing_hint_t` (uvm_perf_thrashing.h:32-62), extended with `MapRemote` for stage S6
/// discrete-PCIe CPU<->GPU ping-pong mitigation (pin on CPU and map the GPU remotely via SYS PTEs instead of
/// migrating back and forth).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThrashingHint {
    None,
    Pin { residency: ProcessorId },
    MapRemote { residency: ProcessorId },
    Throttle,
}

/// `uvm_service_operation_t` (uvm_va_block_types.h:351-356); a CPU fault is serviced as neither GPU kind, which
/// only matters for `AccessCounters` here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServiceOperation {
    ReplayableFaults,
    NonReplayableFaults,
    AccessCounters,
}

/// A set of processors as `uvm_processor_mask_t` holds them: bit 0 the CPU (`UVM_ID_CPU`), bit 1 + n GPU id n.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProcessorMask(pub u64);

impl ProcessorMask {
    pub const fn bit(p: ProcessorId) -> u64 {
        match p {
            ProcessorId::Cpu => 1,
            ProcessorId::Gpu(id) => {
                if id < 63 {
                    1u64 << (id + 1)
                } else {
                    0
                }
            }
        }
    }

    pub const fn test(&self, p: ProcessorId) -> bool {
        self.0 & Self::bit(p) != 0
    }

    pub fn with(mut self, p: ProcessorId) -> Self {
        self.0 |= Self::bit(p);
        self
    }
}

/// What `block_select_processor_residency` reads of the VA space, the block and the policy for one page.
#[derive(Clone, Copy)]
pub struct ResidencyQuery<'a> {
    /// The faulting (or migrating-to) processor.
    pub processor: ProcessorId,
    /// The access types of the page's faults (`access_type_mask`).
    pub access_type_mask: u32,
    /// `policy->read_duplication`.
    pub read_duplication: ReadDuplicationPolicy,
    /// `policy->preferred_location`; `None` is `UVM_ID_INVALID`.
    pub preferred_location: Option<ProcessorId>,
    /// `policy->accessed_by`.
    pub accessed_by: ProcessorMask,
    /// The page is in `va_block->read_duplicated_pages`.
    pub page_read_duplicated: bool,
    pub thrashing_hint: ThrashingHint,
    pub operation: ServiceOperation,
    /// `is_uvm_fault_force_sysmem_set() || !hmm_migratable || uvm_hmm_must_use_sysmem(...)`: false for a managed
    /// (non-HMM) block unless the `uvm_fault_force_sysmem` test parameter is set.
    pub force_sysmem: bool,
    /// The processors the page is resident on, closest to `processor` first (`for_each_closest_id` over
    /// `va_block->resident`); only the first one is used (`uvm_va_block_page_get_closest_resident`).
    pub resident_closest_first: &'a [ProcessorId],
    /// `va_space->accessible_from[id]` as a function: whether `processor` can access memory of `id`.
    pub accessible_from: &'a dyn Fn(ProcessorId, ProcessorId) -> bool,
    /// `va_space->has_native_atomics[residency]` contains `processor`.
    pub has_native_atomics: &'a dyn Fn(ProcessorId, ProcessorId) -> bool,
    /// The `uvm_perf_map_remote_on_native_atomics_fault` module parameter (uvm_perf_thrashing.c:330, default 0).
    pub map_remote_on_native_atomics_fault: bool,
    /// `va_block_context->mm != current->mm` (a CPU fault through ptrace or another process's GUP).
    pub remote_mm: bool,
}

/// `can_read_duplicate` (uvm_va_block.c:11224-11238).
fn can_read_duplicate(q: &ResidencyQuery<'_>) -> bool {
    if q.read_duplication == ReadDuplicationPolicy::Enabled {
        return true;
    }
    q.read_duplication != ReadDuplicationPolicy::Disabled
        && q.page_read_duplicated
        && !matches!(
            q.thrashing_hint,
            ThrashingHint::Pin { .. } | ThrashingHint::MapRemote { .. }
        )
}

/// `map_remote_on_atomic_fault` (uvm_va_block.c:11249-11277).
fn map_remote_on_atomic_fault(q: &ResidencyQuery<'_>, residency: ProcessorId) -> bool {
    if !q.map_remote_on_native_atomics_fault {
        return false;
    }
    if access_mask_lowest(q.access_type_mask).is_none_or(|lowest| lowest < AccessType::AtomicWeak) {
        return false;
    }
    if q.processor == ProcessorId::Cpu || residency == ProcessorId::Cpu {
        return false;
    }
    (q.has_native_atomics)(residency, q.processor)
}

/// `block_select_processor_residency` (uvm_va_block.c:11283-11446): where the page should be resident after the
/// fault or migration, and whether the faulting processor gets a read-duplicate copy. The `UVM_ASSERT`s on the
/// thrashing hint are not modelled.
pub fn select_processor_residency(q: &ResidencyQuery<'_>) -> (ProcessorId, bool) {
    if q.force_sysmem {
        return (ProcessorId::Cpu, false);
    }
    let may_read_duplicate = can_read_duplicate(q);
    let read_duplicate = may_read_duplicate
        && access_mask_highest(q.access_type_mask)
            .is_some_and(|highest| highest <= AccessType::Read);
    if read_duplicate {
        return (q.processor, true);
    }
    if may_read_duplicate {
        return (q.processor, false);
    }
    if q.preferred_location == Some(q.processor) {
        return (q.processor, false);
    }
    // the CPU on an HMM block: not a managed block, not modelled
    match q.thrashing_hint {
        ThrashingHint::Pin { residency } | ThrashingHint::MapRemote { residency } => {
            return (residency, false);
        }
        ThrashingHint::None | ThrashingHint::Throttle => {}
    }
    let Some(&closest) = q.resident_closest_first.first() else {
        if let Some(preferred) = q.preferred_location
            && (q.accessible_from)(preferred, q.processor)
        {
            return (preferred, false);
        }
        return (q.processor, false);
    };
    if q.accessed_by.test(q.processor)
        && (q.accessible_from)(closest, q.processor)
        && q.operation != ServiceOperation::AccessCounters
    {
        return (closest, false);
    }
    if map_remote_on_atomic_fault(q, closest) {
        return (closest, false);
    }
    if closest != q.processor
        && let Some(preferred) = q.preferred_location
        && (q.accessible_from)(preferred, q.processor)
    {
        return (preferred, false);
    }
    if q.processor == ProcessorId::Cpu && (q.accessible_from)(closest, q.processor) && q.remote_mm {
        return (closest, false);
    }
    (q.processor, false)
}

// ---------------------------------------------------------------------------------------------------------------
// Block-level GPU PTE operations (plan stage S1). A 2 MiB window of a GPU page tree is one PDE0 slot: either empty,
// a 2 MiB PTE (the low half of the dual entry), or a 4 KiB page table (the high half). Stock keeps the same three
// states per block and GPU (`pte_is_2m`, `page_table_range_4k`, uvm_va_block.c:6348-6800). Every managed writer goes
// through `map_window` / `unmap_window`, so a 4 KiB write never lands under a valid 2 MiB PTE (hazard H1) and an
// unmap never leaves a 2 MiB PTE behind (hazard H2).
// ---------------------------------------------------------------------------------------------------------------

/// The PDE0 slot of a 2 MiB window in one GPU page tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotState {
    /// Neither a 2 MiB PTE nor an attached 4 KiB table.
    Empty,
    /// A valid 2 MiB PTE (`pte_is_2m`), its value.
    Pte2M(u64),
    /// A 4 KiB page table is attached.
    Table,
}

/// A page table could not be allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoMemory;

/// The PDE0 slots of one GPU page tree, as the block operations need them. Windows are 2 MiB-aligned VAs; pages are
/// window-relative (VA bits 20:12).
pub trait WindowTables {
    fn slot(&self, window: u64) -> SlotState;
    /// Writes the valid 2 MiB PTE `pte` into the slot, allocating the directories above PDE0 as needed. The slot is
    /// `Empty` or `Pte2M` (a `Table` slot is merged first: [`merge_prepare`]).
    fn set_2m(&mut self, window: u64, pte: u64) -> Result<(), NoMemory>;
    /// Makes the slot `Empty`: clears a 2 MiB PTE, or detaches the 4 KiB table (kept by the tree for reuse until the
    /// tree goes).
    fn clear_slot(&mut self, window: u64);
    /// Attaches a 4 KiB table whose 512 entries are `fill(page)`, written before the PDE switches to it; then the slot
    /// is `Table`. From `Pte2M` the small PDE is written while the 2 MiB PTE still decides the walk, then the 2 MiB
    /// PTE is cleared, so every VA keeps a translation throughout (`block_gpu_split_2m` writes the lower level first
    /// because "the GPU MMU can't fetch entries from the lower levels" while the 2 MiB entry is a PTE,
    /// uvm_va_block.c:6763-6765).
    fn attach_table(&mut self, window: u64, fill: &dyn Fn(usize) -> u64) -> Result<(), NoMemory>;
    /// Entry `page` of the attached 4 KiB table (0 when there is none).
    fn read_4k(&self, window: u64, page: usize) -> u64;
    /// Writes entry `page` of the attached 4 KiB table; nothing when there is none.
    fn write_4k(&mut self, window: u64, page: usize, pte: u64);
}

/// What [`map_window`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapResult {
    /// One 2 MiB PTE maps the window (newly written or already there).
    Mapped2M,
    /// 4 KiB PTEs map the requested pages.
    Mapped4K,
    /// A 2 MiB PTE was wanted but the slot holds an attached 4 KiB table without live entries: the caller clears it
    /// ([`merge_prepare`]), invalidates the tree, then maps again (`block_gpu_pte_merge_2m`,
    /// uvm_va_block.c:6478-6520: "We can't directly transition the entry from a valid PDE to a valid 2M PTE",
    /// :6493-6496).
    NeedsMerge,
}

/// What [`unmap_window`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnmapResult {
    /// Exactly the requested pages lost their translation.
    Unmapped,
    /// Splitting a 2 MiB PTE needed a page table that could not be allocated: the whole window was cleared instead,
    /// so no translation to the unmapped pages survives; the other pages of the window lost theirs too.
    OverUnmapped,
}

/// Whether the attached 4 KiB table of the window holds any valid entry.
pub fn table_has_live_entries(t: &impl WindowTables, window: u64) -> bool {
    (0..PAGES_PER_BLOCK).any(|p| t.read_4k(window, p) & super::mmu_v2::PTE_VALID_TRUE != 0)
}

/// Splits a valid 2 MiB PTE into an attached 4 KiB table of equivalent entries (`block_gpu_split_2m`); a no-op for
/// any other slot state.
pub fn split_2m(t: &mut impl WindowTables, window: u64) -> Result<(), NoMemory> {
    if let SlotState::Pte2M(pte) = t.slot(window) {
        t.attach_table(window, &|page| super::mmu_v2::split_2m_pte(pte, page))?;
    }
    Ok(())
}

/// Maps the pages of `mask` in `window`. `pte_2m`: the 2 MiB PTE to use when `mask` is the whole window and the
/// backing is one 2 MiB-aligned contiguous chunk (`block_gpu_compute_new_pte_state`, uvm_va_block.c:7366-7405);
/// otherwise the pages get `pte_4k(page)`. A 4 KiB write under a 2 MiB PTE splits it first (H1).
pub fn map_window(
    t: &mut impl WindowTables,
    window: u64,
    mask: &PageMask,
    pte_2m: Option<u64>,
    pte_4k: &dyn Fn(usize) -> u64,
) -> Result<MapResult, NoMemory> {
    let state = t.slot(window);
    if let Some(pte) = pte_2m.filter(|_| mask.is_full()) {
        match state {
            SlotState::Pte2M(cur) if cur == pte => return Ok(MapResult::Mapped2M),
            SlotState::Empty | SlotState::Pte2M(_) => {
                t.set_2m(window, pte)?;
                return Ok(MapResult::Mapped2M);
            }
            SlotState::Table if !table_has_live_entries(t, window) => {
                return Ok(MapResult::NeedsMerge)
            }
            // live 4 KiB entries under the slot: keep the table and write 4 KiB PTEs (the HasSubtable fallback)
            SlotState::Table => {}
        }
    }
    match state {
        SlotState::Pte2M(_) => split_2m(t, window)?,
        SlotState::Empty => t.attach_table(window, &|_| 0)?,
        SlotState::Table => {}
    }
    for page in 0..PAGES_PER_BLOCK {
        if mask.test(page) {
            t.write_4k(window, page, pte_4k(page));
        }
    }
    Ok(MapResult::Mapped4K)
}

/// The first half of a merge: clears a `Table` slot whose entries are all invalid. The caller invalidates the tree
/// before it maps the window again.
pub fn merge_prepare(t: &mut impl WindowTables, window: u64) {
    if t.slot(window) == SlotState::Table && !table_has_live_entries(t, window) {
        t.clear_slot(window);
    }
}

/// Removes the translations of the pages of `mask` in `window`; the other pages keep theirs (a 2 MiB PTE is split
/// first, H2). The caller invalidates before anything the pages reached is freed.
pub fn unmap_window(t: &mut impl WindowTables, window: u64, mask: &PageMask) -> UnmapResult {
    if mask.is_empty() {
        return UnmapResult::Unmapped;
    }
    match t.slot(window) {
        SlotState::Empty => UnmapResult::Unmapped,
        SlotState::Pte2M(_) if mask.is_full() => {
            t.clear_slot(window);
            UnmapResult::Unmapped
        }
        SlotState::Pte2M(_) => {
            if split_2m(t, window).is_err() {
                t.clear_slot(window);
                return UnmapResult::OverUnmapped;
            }
            clear_4k(t, window, mask);
            UnmapResult::Unmapped
        }
        SlotState::Table => {
            clear_4k(t, window, mask);
            UnmapResult::Unmapped
        }
    }
}

fn clear_4k(t: &mut impl WindowTables, window: u64, mask: &PageMask) {
    for page in 0..PAGES_PER_BLOCK {
        if mask.test(page) {
            t.write_4k(window, page, 0);
        }
    }
}

/// The PTE the GPU MMU uses for `page` of `window`: the 2 MiB PTE advanced to the page, or the 4 KiB entry; `None`
/// when it is invalid.
pub fn translation(t: &impl WindowTables, window: u64, page: usize) -> Option<u64> {
    let pte = match t.slot(window) {
        SlotState::Empty => return None,
        SlotState::Pte2M(pte) => super::mmu_v2::split_2m_pte(pte, page),
        SlotState::Table => t.read_4k(window, page),
    };
    (pte & super::mmu_v2::PTE_VALID_TRUE != 0).then_some(pte)
}

/// Returns `true` iff every page set in `mask` already has a valid PTE in `t` at `window`.
pub fn window_mask_mapped(t: &impl WindowTables, window: u64, mask: &PageMask) -> bool {
    match t.slot(window) {
        SlotState::Empty => false,
        SlotState::Pte2M(_) => true,
        SlotState::Table => {
            for (w, &bits_orig) in mask.words.iter().enumerate() {
                let mut bits = bits_orig;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if t.read_4k(window, w * 64 + b) & super::mmu_v2::PTE_VALID_TRUE == 0 {
                        return false;
                    }
                }
            }
            true
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Managed range bookkeeping (S1): which pages of a range are still mapped by a VMA, and when a block's backing may
// go. A range is the extent of one mmap; VMA closes clip it (stock destroys the va_ranges of the closed VMA,
// uvm_destroy_vma_managed, uvm.c:285-309); a block's backing goes once none of its pages is live and the
// invalidate that removed its GPU mappings is Done.
// ---------------------------------------------------------------------------------------------------------------

/// What became of the invalidate after an unmap, worst last (the kernel's `TlbFlush`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum FlushOutcome {
    Done,
    /// Runs later (the RM API lock was busy); what the unmap released waits for it.
    Deferred,
    /// Failed: a GPU TLB may still translate to what the unmap released, which must never be freed.
    Failed,
}

/// What may happen to a block's backing after its last live page went and its GPU mappings were removed with
/// invalidate outcome `flush` (invariant I4: nothing is freed while a GPU could still reach it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackingFate {
    Free,
    /// Kept in the range until a later invalidate is Done.
    Wait,
    /// Never freed (a leak, not a reuse).
    Leak,
}

pub const fn backing_fate(flush: FlushOutcome) -> BackingFate {
    match flush {
        FlushOutcome::Done => BackingFate::Free,
        FlushOutcome::Deferred => BackingFate::Wait,
        FlushOutcome::Failed => BackingFate::Leak,
    }
}

/// The live (still VMA-mapped) pages of `block` inside `[start, end)`, window-relative: what a close of that span
/// removes.
pub fn closing_mask(block: &Block, live: &PageMask, start: u64, end: u64) -> PageMask {
    if end <= start {
        return PageMask::empty();
    }
    let Some(region) = block.region_from_start_end(start, end - 1) else {
        return PageMask::empty();
    };
    let first = block.window_page(usize::from(region.first));
    let span = PageMask::of_region(BlockRegion::new(first, first + region.num_pages()));
    span.and(live)
}

// ---------------------------------------------------------------------------------------------------------------
// Lazy population (stage S4b, `uvm_managed=2`): the mmap allocates only the block table, as stock's
// `uvm_va_range_create_mmap` allocates only `managed_range->blocks` (uvm_va_range.c:214-270, the table at :226-230);
// a block gets its backing on first use and is mapped in a GPU page tree only on that GPU's own fault (or an explicit
// migrate), still resident in system memory. These are the decisions the kernel side (`kernel/uvm_managed.rs`) takes
// through these functions, so the tests below check the ones it runs.
// ---------------------------------------------------------------------------------------------------------------

/// The bound of an eagerly backed managed mmap (`uvm_managed` 0 and 1, and a mode-2 mmap that runs as mode 1): every
/// page is allocated at mmap, so one mmap may not take more than 256 MiB at once. Stock has no such bound (its mmap
/// allocates only the block table); a lazy range has none either.
pub const EAGER_MAX_BYTES: u64 = 256 << 20;

/// Pages a managed range may hold: the kernel keeps them in a `u32` (16 TiB of VA).
pub const RANGE_MAX_PAGES: u64 = u32::MAX as u64;

/// Whether a managed mmap of `length` bytes may be backed (the kernel's `managed_map_cpu_gpu`, which answers
/// NV_ERR_NO_MEMORY otherwise): a non-zero multiple of 4 KiB; eager at most [`EAGER_MAX_BYTES`]; lazy bounded only by
/// the VA (at most [`RANGE_MAX_PAGES`] pages) and the block table's own allocation, which may fail as stock's
/// `uvm_kvmalloc_zero` of the table does (uvm_va_range.c:226-233, NV_ERR_NO_MEMORY at :252-253).
pub fn mmap_length_ok(lazy: bool, length: u64) -> bool {
    if length == 0 || !length.is_multiple_of(PAGE_SIZE) {
        return false;
    }
    if lazy {
        length / PAGE_SIZE <= RANGE_MAX_PAGES
    } else {
        length <= EAGER_MAX_BYTES
    }
}

/// Default `uvm_managed` mode (stage S4b lazy sysmem; stages S5/S6 modes 3 and 4 are opt-in until hardware-validated).
pub const MANAGED_MODE_DEFAULT: u32 = 2;
/// Stage S5 VRAM residency with CE migration.
pub const MANAGED_MODE_VRAM: u32 = 3;
/// Stage S6 VRAM residency with LRU eviction, oversubscription, and thrashing mitigation.
pub const MANAGED_MODE_EVICT: u32 = 4;
/// Maximum valid `uvm_managed` module parameter (`0 | 1 | 2 | 3 | 4`).
pub const MANAGED_MODE_MAX: u32 = 4;

/// Whether `param` is an accepted `uvm_managed` module parameter (`0 | 1 | 2 | 3 | 4`).
pub const fn managed_mode_valid(param: u32) -> bool {
    param <= MANAGED_MODE_MAX
}

/// Whether `mode` uses S5/S6 VRAM residency (`uvm_managed=3` or `4`).
pub const fn is_vram_mode(mode: u32) -> bool {
    mode == MANAGED_MODE_VRAM || mode == MANAGED_MODE_EVICT
}

/// Whether `mode` enables S6 LRU VRAM eviction and thrashing mitigation (`uvm_managed=4`).
pub const fn is_evict_mode(mode: u32) -> bool {
    mode == MANAGED_MODE_EVICT
}

/// Why `uvm_managed=2`, `3`, or `4` runs as 1 for the whole load (plan S4b/S5/S6: "requires uvm_r620_faults=3";
/// fail safe to the lower mode, with a klog line and a counter).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LazyFallback {
    /// `uvm_r620_faults` in effect is not 3 (the parameter, or its own prerequisites, `r620_faults::service_mode`):
    /// nothing would service a GPU's fault on a block that has no backing yet.
    FaultsMode(u32),
}

/// The managed mode in effect from the `uvm_managed` parameter (`0 | 1 | 2 | 3 | 4`; the kernel refuses any other value
/// at load) and `uvm_r620_faults` in effect: 2, 3, and 4 need 3, else they run as 1 and the reason comes back.
pub const fn managed_mode(param: u32, faults_mode: u32) -> (u32, Option<LazyFallback>) {
    if (param >= 2 && param <= MANAGED_MODE_MAX) && faults_mode != 3 {
        return (1, Some(LazyFallback::FaultsMode(faults_mode)));
    }
    (param, None)
}

/// Why `uvm_managed=3`/`4` (or `2`) downgrades to a lower mode under S5/S6 readiness checks (plan S5/S6: fail-safe
/// downgrade to `2` or `1` when `UvmCh`, fault buffers, or the VRAM pool are unavailable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VramModeFallback {
    /// `uvm_r620_faults` in effect is not 3 -> downgrade to mode 1 (eager sysmem).
    FaultsMode(u32),
    /// Replayable or non-replayable fault buffer is unavailable -> downgrade to mode 1 (eager sysmem).
    FaultBufferUnavailable,
    /// `UvmCh` kernel CE channel is unavailable or `Invalid` -> downgrade to mode 1 (eager sysmem).
    ChannelUnavailable,
    /// `UvmPmmPool` is unavailable (e.g. `uvm_r620_vram_cap_mb == 0` or RM grants disabled) -> downgrade `3`/`4` to `2`
    /// (lazy sysmem).
    PoolUnavailable,
}

/// Runtime readiness inputs used by [`resolve_s5_mode`] to decide whether `uvm_managed=3`/`4` (or `2`) can run or must
/// fail safe to `2` or `1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct S5Readiness {
    /// `uvm_r620_faults` mode in effect (must be `3` for modes `2`, `3`, and `4`).
    pub faults_mode: u32,
    /// Both replayable and non-replayable fault buffers are active.
    pub fault_buffers_ready: bool,
    /// `UvmCh` kernel CE channel is `Ready` (not `Invalid`).
    pub uvm_ch_ready: bool,
    /// `UvmPmmPool` has a non-zero cap and RM VRAM grants are available.
    pub pool_ready: bool,
}

/// Validates `param` (`0 | 1 | 2 | 3 | 4`) and resolves the effective managed mode against [`S5Readiness`].
///
/// Returns `None` for any `param > 4`. Otherwise returns `Some((effective_mode, fallback_reason))`:
/// - `0 | 1`: unchanged.
/// - `2`: downgrades to `1` if `faults_mode != 3`, `!fault_buffers_ready`, or `!uvm_ch_ready`.
/// - `3 | 4`: downgrades to `1` if `faults_mode != 3`, `!fault_buffers_ready`, or `!uvm_ch_ready`; downgrades to `2`
///   if only `!pool_ready`.
pub const fn resolve_s5_mode(
    param: u32,
    r: S5Readiness,
) -> Option<(u32, Option<VramModeFallback>)> {
    if !managed_mode_valid(param) {
        return None;
    }
    if param <= 1 {
        return Some((param, None));
    }
    if r.faults_mode != 3 {
        return Some((1, Some(VramModeFallback::FaultsMode(r.faults_mode))));
    }
    if !r.fault_buffers_ready {
        return Some((1, Some(VramModeFallback::FaultBufferUnavailable)));
    }
    if !r.uvm_ch_ready {
        return Some((1, Some(VramModeFallback::ChannelUnavailable)));
    }
    if is_vram_mode(param) && !r.pool_ready {
        return Some((2, Some(VramModeFallback::PoolUnavailable)));
    }
    Some((param, None))
}

/// What the kernel finds for one GPU page tree of the process at a lazy mmap or at that tree's creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeService {
    /// The tree's GPU runs on the R620 runtime (the only one with a stage S4a servicer).
    pub r620: bool,
    /// Mode 3 services that GPU's faults: the replayable buffer registered, not owed to a stopping worker, not lost,
    /// the servicer running.
    pub servicing: bool,
    /// Mode 3 also services that GPU's non-replayable faults (copy engine, PBDMA): the client shadow buffer
    /// registered, not owed, its queue readable. Stock never runs a GPU with one buffer and not the other:
    /// `uvm_parent_gpu_fault_buffer_init` fails the GPU when the non-replayable init fails
    /// (uvm_gpu_replayable_faults.c:247-282, the non-replayable step at :272-274). Without it a copy-engine access to
    /// an unpopulated lazy block is a fault GSP-RM handles itself (an RC of the process's channel).
    pub non_replayable: bool,
    /// The UVM kernel channel of that GPU takes pushes (its replays, cancels and invalidates).
    pub channel: bool,
}

/// Why a GPU cannot take a lazy range (plan S4b: "a GPU whose fault buffer or UvmCh is not Ready runs mode 1").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotReady {
    /// Its fault buffer is not registered and serviced.
    FaultBuffer = 1,
    /// Its UVM kernel channel does not take pushes.
    Channel = 2,
    /// Not the R620 GPU.
    NotR620 = 3,
    /// Its replayable buffer is serviced but its non-replayable shadow buffer is not (not registered, owed, or its
    /// queue unreadable).
    NonReplayable = 4,
}

/// Whether the GPU of one tree services faults on lazy blocks.
pub const fn tree_ready(t: TreeService) -> Result<(), NotReady> {
    if !t.r620 {
        return Err(NotReady::NotR620);
    }
    if !t.servicing {
        return Err(NotReady::FaultBuffer);
    }
    if !t.non_replayable {
        return Err(NotReady::NonReplayable);
    }
    if !t.channel {
        return Err(NotReady::Channel);
    }
    Ok(())
}

/// How a new managed mmap is backed in managed mode `mode` (in effect) with the process's page trees `trees`:
/// `Ok(true)` lazily (mode 2, 3, or 4 and every tree's GPU services faults, replayable and non-replayable; no tree at
/// all is fine: a tree created later is handled at its creation, [`Need::NewTree`]); `Ok(false)` eagerly because the
/// mode is not in `2..=4`; `Err` eagerly, as mode 1, because of the first GPU that is not ready (the kernel notes it
/// and counts it).
pub fn lazy_choice(
    mode: u32,
    trees: impl IntoIterator<Item = TreeService>,
) -> Result<bool, NotReady> {
    if !(2..=MANAGED_MODE_MAX).contains(&mode) {
        return Ok(false);
    }
    for t in trees {
        tree_ready(t)?;
    }
    Ok(true)
}

/// Who needs a block of a managed range, and from where (the allocation's memory-cgroup charge follows the context).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Need {
    /// `.fault` / `.page_mkwrite` (`uvm_va_space_cpu_fault`): the process's own context.
    CpuFault,
    /// The R620 fault servicer (replayable or non-replayable), a kernel worker without the process's mm.
    GpuFault,
    /// UVM_MIGRATE to a GPU (`managed_prefetch_gpu`), in the process's ioctl.
    MigrateToGpu,
    /// UVM_MIGRATE to the CPU, in the process's ioctl.
    MigrateToCpu,
    /// UVM_SET_ACCESSED_BY of a GPU, in the process's ioctl.
    AccessedBy,
    /// A GPU page tree created for the process (UVM_REGISTER_GPU_VASPACE, hazard H4), `ready` as [`tree_ready`] says.
    NewTree { ready: bool },
}

/// The chunk allocation of a population: `uvm_cpu_chunk_alloc_page` (uvm_pmm_sysmem.c:536-583) with
/// `UVM_CPU_CHUNK_ALLOC_FLAGS_ZERO`, as the pages are resident nowhere yet (`block_populate_pages_cpu`,
/// uvm_va_block.c:1911-1915), and `_ACCOUNT` (`NV_UVM_GFP_FLAGS_ACCOUNT`, uvm_pmm_sysmem.c:546-549) when the request
/// carries the process's mm (uvm_va_block.c:1883-1884: `block_context->mm` set). The GPU fault servicer has no mm here:
/// stock retains the VA space's mm for it (`uvm_va_space_mm_or_current_retain_lock`) and charges its memcg through
/// `uvm_memcg_context_start` (uvm_va_block.c:3079-3081); this module has no VA space mm, so a block first touched by a
/// GPU is charged to no memory cgroup (deviation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Populate {
    pub zero: bool,
    pub account: bool,
}

/// What one request does to one live block, in this order: give it its backing, map it in the request's GPU tree, and
/// insert its pages in the faulting VMA. Nothing is ever mapped (GPU) or inserted (CPU) before the block has zeroed
/// backing (zero-before-map).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Steps {
    pub populate: Option<Populate>,
    pub map: bool,
    pub insert_cpu: bool,
}

const NOTHING: Steps = Steps {
    populate: None,
    map: false,
    insert_cpu: false,
};

/// The steps `need` takes on a live block of a range that is `lazy` (else eagerly backed at mmap), whose backing is
/// `populated`, and that is `complete` in the request's tree (every live page has a translation there). `None`: the
/// request cannot be served on this block (an eagerly backed block without backing is no managed memory: SIGBUS for
/// the CPU, a cancel or a kill for the GPU, as before stage S4b).
///
/// - CPU fault: backing on first touch, then the block's pages inserted (a documented superset of stock's
///   prefetch-driven region, uvm_va_block.c:11551-11600). No GPU tree is mapped: other processors map on their own
///   faults.
/// - GPU fault: backing on first touch, then the block mapped in the faulting tree only (a 2 MiB SYS PTE when the block
///   is full and its chunk 2 MiB; `uvm_va_block_service_locked` maps the faulting GPU to the resident copy).
/// - UVM_MIGRATE to a GPU: populated and mapped in that GPU's tree (stock: `uvm_va_block_make_resident` then
///   `block_migrate_add_mappings`, uvm_migrate.c:199-260; resident in system memory here, so nothing is copied).
/// - UVM_MIGRATE to the CPU: populated (stock's make_resident populates the CPU's pages, `block_populate_pages`,
///   uvm_va_block.c:4835); with system-memory residency nothing is copied and no GPU mapping is revoked, as stock
///   revokes only pages not already resident on the destination (uvm_va_block.c:4792-4804). The CPU's own mapping is
///   left to its fault (deviation: stock maps it, `block_migrate_map_unmapped_pages`, uvm_migrate.c:74-150; here the
///   ioctl holds no `mmap_lock`).
/// - SET_ACCESSED_BY: maps populated blocks only and populates nothing, as stock maps only resident pages
///   (`uvm_va_block_page_compute_highest_permission` answers NONE for a page resident nowhere, uvm_va_block.c:
///   11086-11088) of existing blocks (`for_each_va_block_in_va_range`, uvm_va_range.h:1143-1147; uvm_va_range.c:
///   2185-2204).
/// - A new tree: an eager range's blocks are mapped (H4); a lazy range's are left to that GPU's faults when it is
///   ready, else populated and mapped now (the range runs as mode 1 for that GPU).
pub fn steps(need: Need, lazy: bool, populated: bool, complete: bool) -> Option<Steps> {
    if !populated && !lazy {
        return None;
    }
    let populate = |account: bool| {
        (!populated).then_some(Populate {
            zero: true,
            account,
        })
    };
    let map = !populated || !complete;
    Some(match need {
        Need::CpuFault => Steps {
            populate: populate(true),
            map: false,
            insert_cpu: true,
        },
        Need::GpuFault => Steps {
            populate: populate(false),
            map,
            insert_cpu: false,
        },
        Need::MigrateToGpu => Steps {
            populate: populate(true),
            map,
            insert_cpu: false,
        },
        Need::MigrateToCpu => Steps {
            populate: populate(true),
            map: false,
            insert_cpu: false,
        },
        Need::AccessedBy if !populated => NOTHING,
        Need::AccessedBy => Steps {
            populate: None,
            map,
            insert_cpu: false,
        },
        Need::NewTree { ready: true } if lazy => NOTHING,
        Need::NewTree { .. } => Steps {
            populate: populate(true),
            map,
            insert_cpu: false,
        },
    })
}

/// The chunk order a lazily populated block gets: one order-9 chunk when the block covers its whole window and every
/// page of it is still live (the only case a 2 MiB PTE can map, uvm_va_block.c:7366-7405), else order-0 pages for its
/// live pages only (a block cut by a munmap before its first touch keeps no memory for the pages that went).
/// `block_alloc_cpu_chunk` tries the largest size that fits first, then smaller ones (uvm_va_block.c:1518-1560).
pub fn lazy_chunk_order(block: &Block, live: &PageMask) -> u32 {
    if block.is_full_window() && live.is_full() {
        9
    } else {
        0
    }
}

// ---------------------------------------------------------------------------------------------------------------
// The stock prefetch heuristic (uvm_perf_prefetch.c), for stage S5. Not called by the driver yet; checked against
// vectors the stock functions computed (tools/gen_uvm_prefetch_vectors.c, prefetch_vectors.rs).
// ---------------------------------------------------------------------------------------------------------------

/// `UVM_PREFETCH_THRESHOLD_DEFAULT` (uvm_perf_prefetch.c:41): the `uvm_perf_prefetch_threshold` module parameter.
pub const PREFETCH_THRESHOLD_DEFAULT: u32 = 51;

/// `uvm_perf_prefetch_bitmap_tree_t` (uvm_perf_prefetch.h:41-50): a counter tree over a page mask, one leaf per page.
struct BitmapTree {
    pages: PageMask,
    offset: u16,
    leaf_count: u16,
    level_count: u8,
}

/// `ilog2(roundup_pow_of_two(n)) + 1`: the levels of a tree with `n` leaves.
fn tree_levels(leaf_count: u16) -> u8 {
    let pow2 = u32::from(leaf_count.max(1)).next_power_of_two();
    (31 - pow2.leading_zeros()) as u8 + 1
}

/// `compute_prefetch_region` (uvm_perf_prefetch.c:102-146): walking from the leaf of `page_index` to the root, the
/// largest subtree whose pages are more than `threshold`% set, clamped to `max_region`; (0, 0) for none. The
/// subtree of a level is `uvm_perf_prefetch_bitmap_tree_iter_get_range` (uvm_perf_utils.h:164-178: the leaves under
/// the node, aligned down, clipped to `leaf_count`).
fn compute_prefetch_region(
    page_index: u16,
    tree: &BitmapTree,
    max_region: BlockRegion,
    threshold: u32,
) -> (u16, u16) {
    let mut region = (0u16, 0u16);
    let node = page_index
        .wrapping_sub(max_region.first)
        .wrapping_add(tree.offset);
    for level in (0..tree.level_count).rev() {
        let max_leaves = 1u16 << (tree.level_count - 1 - level);
        let start = node & !(max_leaves - 1);
        let end = start.saturating_add(max_leaves).min(tree.leaf_count);
        let leaves = end.saturating_sub(start);
        if leaves == 0 {
            continue;
        }
        let counter = tree.pages.region_weight(BlockRegion::new(
            usize::from(start),
            usize::from(start + leaves),
        ));
        if u64::from(counter) * 100 > u64::from(leaves) * u64::from(threshold) {
            region = (start, start + leaves);
        }
    }
    if region.1 != 0 {
        region.0 = region.0.wrapping_add(max_region.first);
        if region.0 < tree.offset {
            region.0 = tree.offset;
        } else {
            region.0 -= tree.offset;
            if region.0 < max_region.first {
                region.0 = max_region.first;
            }
        }
        region.1 = region.1.wrapping_add(max_region.first);
        if region.1 < tree.offset {
            region.1 = tree.offset;
        } else {
            region.1 -= tree.offset;
            if region.1 > max_region.outer {
                region.1 = max_region.outer;
            }
        }
    }
    region
}

/// `uvm_perf_prefetch_compute_ats` (uvm_perf_prefetch.c:466-486) with prefetching enabled: the pages to prefetch
/// for the faults in `faulted` within `faulted_region`, prefetch limited to `max_region`, `resident` the pages
/// already resident at the destination. The tree starts from `resident | faulted` shifted to `max_region`
/// (`init_bitmap_tree_from_region`, :221-237); each faulted page in order adds its prefetch region, stopping once one
/// reaches the end of `max_region` (`compute_prefetch_mask`, :283-301).
pub fn prefetch_compute(
    threshold: u32,
    faulted: &PageMask,
    faulted_region: BlockRegion,
    max_region: BlockRegion,
    resident: Option<&PageMask>,
) -> PageMask {
    if max_region.num_pages() == 0
        || usize::from(max_region.outer) > PAGES_PER_BLOCK
        || !max_region.contains_region(faulted_region)
    {
        return PageMask::empty();
    }
    let pages = match resident {
        Some(r) => r.or(faulted),
        None => *faulted,
    };
    let leaf_count = max_region.num_pages() as u16;
    let tree = BitmapTree {
        pages: pages.shift_right(usize::from(max_region.first)),
        offset: 0,
        leaf_count,
        level_count: tree_levels(leaf_count),
    };
    let mut out = PageMask::empty();
    for page in faulted_region.pages() {
        if !faulted.test(page) {
            continue;
        }
        let (first, outer) = compute_prefetch_region(page as u16, &tree, max_region, threshold);
        if first < outer {
            out.region_fill(BlockRegion::new(usize::from(first), usize::from(outer)));
        }
        if outer == max_region.outer {
            break;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// Stage S5: stock block-level prefetch policy (uvm_perf_prefetch.c:39-61, 102-555), residency selection with CPU
// fallback (uvm_va_block.c:11283-11528), pure VRAM pool state machine (`UvmPmmPool`), per-block residency state
// (`BlockResidency`), and pure migration / teardown planners (`plan_make_resident_gpu`, `plan_make_resident_cpu`,
// `plan_block_teardown`, `plan_set_accessed_by_gpu`) obeying invariants I1–I7.
// ---------------------------------------------------------------------------------------------------------------

/// `uvm_perf_prefetch_enable` default (uvm_perf_prefetch.c:39).
pub const PREFETCH_ENABLE_DEFAULT: bool = true;
/// `UVM_PREFETCH_MIN_FAULTS_MIN` (uvm_perf_prefetch.c:50).
pub const PREFETCH_MIN_FAULTS_MIN: u32 = 1;
/// `UVM_PREFETCH_MIN_FAULTS_DEFAULT` (uvm_perf_prefetch.c:51).
pub const PREFETCH_MIN_FAULTS_DEFAULT: u32 = 1;
/// `UVM_PREFETCH_MIN_FAULTS_MAX` (uvm_perf_prefetch.c:52).
pub const PREFETCH_MIN_FAULTS_MAX: u32 = 20;
/// `UVM_BIG_PAGE_SIZE` (uvm_va_block_types.h:52): 64 KiB.
pub const BIG_PAGE_SIZE: u64 = 64 * 1024;
/// `UVM_BIG_PAGE_SIZE / PAGE_SIZE`: 16 4 KiB pages per 64 KiB big page.
pub const PAGES_PER_BIG_PAGE: usize = (BIG_PAGE_SIZE / PAGE_SIZE) as usize;

/// Validated stock prefetch tunables (`uvm_perf_prefetch_init`, uvm_perf_prefetch.c:524-555).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefetchConfig {
    pub enabled: bool,
    pub threshold: u32,
    pub min_faults: u32,
}

impl PrefetchConfig {
    pub const DEFAULT: Self = Self {
        enabled: PREFETCH_ENABLE_DEFAULT,
        threshold: PREFETCH_THRESHOLD_DEFAULT,
        min_faults: PREFETCH_MIN_FAULTS_DEFAULT,
    };

    /// `uvm_perf_prefetch_init` (uvm_perf_prefetch.c:524-555): out-of-range parameters fall back to stock defaults.
    pub const fn validated(enabled: bool, threshold: u32, min_faults: u32) -> Self {
        let threshold = if threshold <= 100 {
            threshold
        } else {
            PREFETCH_THRESHOLD_DEFAULT
        };
        let min_faults =
            if min_faults >= PREFETCH_MIN_FAULTS_MIN && min_faults <= PREFETCH_MIN_FAULTS_MAX {
                min_faults
            } else {
                PREFETCH_MIN_FAULTS_DEFAULT
            };
        Self {
            enabled,
            threshold,
            min_faults,
        }
    }
}

/// Per-block prefetch fault history (`va_block->prefetch_info`, uvm_perf_prefetch.c:378-381, 451, 518).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BlockPrefetchInfo {
    pub last_migration_proc: Option<ProcessorId>,
    pub fault_migrations_to_last_proc: u32,
}

/// `uvm_va_block_big_page_region_subset` (uvm_va_block.c:2059-2101): the block-relative region of full 64 KiB-aligned
/// big pages contained inside `region` of `block`, or `(0, 0)` if none fits.
pub fn big_page_region_subset(block: &Block, region: BlockRegion) -> BlockRegion {
    if region.num_pages() == 0 {
        return BlockRegion::new(0, 0);
    }
    let start = block.page_address(usize::from(region.first));
    let end = block.page_address(usize::from(region.outer) - 1) + (PAGE_SIZE - 1);
    let first_addr = (start + BIG_PAGE_SIZE - 1) & !(BIG_PAGE_SIZE - 1);
    let outer_addr = (end + 1) & !(BIG_PAGE_SIZE - 1);
    if first_addr >= outer_addr {
        return BlockRegion::new(0, 0);
    }
    let first = usize::from(region.first) + ((first_addr - start) / PAGE_SIZE) as usize;
    let outer = usize::from(region.first) + ((outer_addr - start) / PAGE_SIZE) as usize;
    BlockRegion::new(first, outer)
}

/// `should_apply_prefetch_logic` (uvm_perf_prefetch.c:324-357, with confidential computing disabled): prefetch is
/// allowed when no preferred location is set, or when migrating toward the preferred location.
pub const fn should_apply_prefetch_logic(
    policy: &ManagedPolicy,
    new_residency: ProcessorId,
) -> bool {
    match policy.preferred_location {
        None => true,
        Some(pref) => {
            matches!((pref, new_residency), (ProcessorId::Cpu, ProcessorId::Cpu))
                || matches!(
                    (pref, new_residency),
                    (ProcessorId::Gpu(a), ProcessorId::Gpu(b)) if a == b
                )
        }
    }
}

fn grow_granularity_if_no_thrashing(
    tree: &mut BitmapTree,
    blk_region: BlockRegion,
    max_first: u16,
    win_off: usize,
    faulted_win: &PageMask,
    thrashing_win: Option<&PageMask>,
) {
    let win_region = BlockRegion::new(
        usize::from(blk_region.first) + win_off,
        usize::from(blk_region.outer) + win_off,
    );
    if !faulted_win.region_empty(win_region)
        && thrashing_win.is_none_or(|t| t.region_empty(win_region))
    {
        let first = usize::from(blk_region.first - max_first + tree.offset);
        let outer = usize::from(blk_region.outer - max_first + tree.offset);
        tree.pages.region_fill(BlockRegion::new(first, outer));
    }
}

/// `grow_fault_granularity` (uvm_perf_prefetch.c:164-219): grows faulted subregions to 64 KiB big-page boundaries (or
/// the whole block if no full 64 KiB big page fits) unless pages in that subregion are thrashing.
fn grow_fault_granularity_win(
    tree: &mut BitmapTree,
    big_pages: BlockRegion,
    max_region: BlockRegion,
    win_off: usize,
    faulted_win: &PageMask,
    thrashing_win: Option<&PageMask>,
) {
    if big_pages.outer == 0 {
        grow_granularity_if_no_thrashing(
            tree,
            max_region,
            max_region.first,
            win_off,
            faulted_win,
            thrashing_win,
        );
        return;
    }
    if big_pages.first > max_region.first {
        let prefix = BlockRegion::new(usize::from(max_region.first), usize::from(big_pages.first));
        grow_granularity_if_no_thrashing(
            tree,
            prefix,
            max_region.first,
            win_off,
            faulted_win,
            thrashing_win,
        );
    }
    let mut page = usize::from(big_pages.first);
    while page < usize::from(big_pages.outer) {
        let big = BlockRegion::new(page, page + PAGES_PER_BIG_PAGE);
        grow_granularity_if_no_thrashing(
            tree,
            big,
            max_region.first,
            win_off,
            faulted_win,
            thrashing_win,
        );
        page += PAGES_PER_BIG_PAGE;
    }
    if big_pages.outer < max_region.outer {
        let suffix = BlockRegion::new(usize::from(big_pages.outer), usize::from(max_region.outer));
        grow_granularity_if_no_thrashing(
            tree,
            suffix,
            max_region.first,
            win_off,
            faulted_win,
            thrashing_win,
        );
    }
}

/// `uvm_perf_prefetch_get_hint_va_block` + `uvm_perf_prefetch_prenotify_fault_migrations`
/// (uvm_perf_prefetch.c:365-454, 488-522) over a managed block with window-relative masks (`faulted_win`, `state`,
/// `thrashing_win`). Writes the window-relative pages to prefetch (excluding `faulted_win`, already CPU-mapped pages
/// when `new_residency == Cpu`, and `thrashing_win`) into `out_prefetch` and returns `Some(new_residency)` when the
/// block meets `config.min_faults` and has pages to prefetch.
#[allow(clippy::too_many_arguments)]
pub fn prefetch_get_hint_va_block(
    config: &PrefetchConfig,
    block: &Block,
    policy: &ManagedPolicy,
    state: &BlockResidency,
    info: &mut BlockPrefetchInfo,
    new_residency: ProcessorId,
    faulted_win: &PageMask,
    thrashing_win: Option<&PageMask>,
    out_prefetch: &mut PageMask,
) -> Option<ProcessorId> {
    out_prefetch.clear_all_in_place();
    if !config.enabled {
        return None;
    }
    if info.last_migration_proc != Some(new_residency) {
        info.last_migration_proc = Some(new_residency);
        info.fault_migrations_to_last_proc = 0;
    }
    let win_off = block.window_page(0);
    let max_region = block.region();
    let max_win = BlockRegion::new(win_off, win_off + block.num_pages());
    let faulted_count = faulted_win.region_weight(max_win);
    if faulted_count == 0 {
        return None;
    }

    let dest_resident: &PageMask = match new_residency {
        ProcessorId::Cpu => &state.cpu_resident,
        ProcessorId::Gpu(_) => &state.gpu_resident,
    };

    // First-touch preferred-location fast path (uvm_perf_prefetch.c:404-407): populate the whole block.
    if !state.is_resident_anywhere() && policy.preferred_location == Some(new_residency) {
        out_prefetch.region_fill(max_win);
    } else if should_apply_prefetch_logic(policy, new_residency) {
        let big_pages = big_page_region_subset(block, max_region);
        let offset = if big_pages.outer != 0 && big_pages.first > max_region.first {
            (PAGES_PER_BIG_PAGE as u16) - (big_pages.first - max_region.first)
        } else {
            0
        };
        let leaf_count = (max_region.num_pages() as u16) + offset;
        let mut tree = BitmapTree {
            pages: PageMask::empty(),
            offset,
            leaf_count,
            level_count: tree_levels(leaf_count),
        };
        // Populate tree.pages with (dest_resident | faulted_win) shifted to block-relative + offset.
        for blk_p in max_region.pages() {
            let win_p = blk_p + win_off;
            if dest_resident.test(win_p) || faulted_win.test(win_p) {
                tree.pages.set(blk_p + usize::from(offset));
            }
        }
        grow_fault_granularity_win(
            &mut tree,
            big_pages,
            max_region,
            win_off,
            faulted_win,
            thrashing_win,
        );
        for blk_p in max_region.pages() {
            let win_p = blk_p + win_off;
            if !faulted_win.test(win_p) || thrashing_win.is_some_and(|t| t.test(win_p)) {
                continue;
            }
            let (first, outer) =
                compute_prefetch_region(blk_p as u16, &tree, max_region, config.threshold);
            if first < outer {
                out_prefetch.region_fill(BlockRegion::new(
                    usize::from(first) + win_off,
                    usize::from(outer) + win_off,
                ));
            }
            if outer == max_region.outer {
                break;
            }
        }
    }

    // Exclude pages already being migrated/populated due to the fault itself (:433).
    for w in 0..8 {
        out_prefetch.words[w] &= !faulted_win.words[w];
    }
    // Exclude pages already CPU-resident and CPU-mapped when prefetching to CPU (:440-445).
    if new_residency == ProcessorId::Cpu {
        for w in 0..8 {
            out_prefetch.words[w] &= !(state.cpu_resident.words[w] & state.cpu_mapped.words[w]);
        }
    }
    // Exclude thrashing pages (:448-449).
    if let Some(t) = thrashing_win {
        for w in 0..8 {
            out_prefetch.words[w] &= !t.words[w];
        }
    }

    info.fault_migrations_to_last_proc = info
        .fault_migrations_to_last_proc
        .saturating_add(faulted_count);

    if info.fault_migrations_to_last_proc >= config.min_faults && !out_prefetch.is_empty() {
        Some(new_residency)
    } else {
        out_prefetch.clear_all_in_place();
        None
    }
}

/// `va_space->accessible_from[mem]` for a discrete PCIe GPU without coherent CPU-to-VRAM access:
/// - Every processor can access its own memory (`mem == from`).
/// - Every GPU can access system memory (`mem == Cpu`) via remote SYS PTEs.
/// - The CPU cannot directly map discrete GPU VRAM (`(Gpu(_), Cpu)` is `false`, invariant I1).
pub const fn pcie_accessible_from(mem: ProcessorId, from: ProcessorId) -> bool {
    match (mem, from) {
        (ProcessorId::Cpu, _) => true,
        (ProcessorId::Gpu(a), ProcessorId::Gpu(b)) => a == b,
        (ProcessorId::Gpu(_), ProcessorId::Cpu) => false,
    }
}

/// Result of `uvm_va_block_select_residency` (uvm_va_block.c:11485-11528).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectedResidency {
    pub processor: ProcessorId,
    pub read_duplicate: bool,
    pub dest_nid: i32,
}

/// `uvm_va_block_select_residency` (uvm_va_block.c:11485-11528) with CPU fallback (`:11515-11519`) and
/// `block_select_node_residency` (`:11437-11483`).
pub fn select_residency(
    q: &ResidencyQuery<'_>,
    has_memory: &dyn Fn(ProcessorId) -> bool,
    preferred_nid: i32,
    current_nid: i32,
    page_on_cpu: bool,
) -> SelectedResidency {
    let (mut id, mut read_duplicate) = select_processor_residency(q);
    // CPU fallback (uvm_va_block.c:11515-11519): if the selected processor has no memory (e.g. VRAM pool unavailable),
    // fall back to CPU and disable read-duplication.
    if !has_memory(id) {
        read_duplicate = false;
        id = ProcessorId::Cpu;
    }
    // block_select_node_residency (uvm_va_block.c:11437-11483).
    let dest_nid = if id != ProcessorId::Cpu || q.preferred_location == Some(ProcessorId::Cpu) {
        preferred_nid
    } else if page_on_cpu {
        -1 // NUMA_NO_NODE: keep existing CPU NUMA residency
    } else {
        current_nid
    };
    SelectedResidency {
        processor: id,
        read_duplicate,
        dest_nid,
    }
}

/// Wires [`ManagedPolicy`] + [`BlockResidency`] into [`select_residency`] (`uvm_va_block.c:11283-11528`) for a
/// single discrete PCIe GPU `gpu_id`, with an explicit [`ThrashingHint`] (stage S6). `gpu_has_memory` is `false`
/// when the GPU has no usable VRAM (triggering the stock CPU fallback at `:11516-11519`).
#[allow(clippy::too_many_arguments)]
pub fn select_block_page_residency_with_hint(
    policy: &ManagedPolicy,
    state: &BlockResidency,
    page: usize,
    faulting_processor: ProcessorId,
    access_type_mask: u32,
    operation: ServiceOperation,
    gpu_id: u8,
    gpu_has_memory: bool,
    current_nid: i32,
    thrashing_hint: ThrashingHint,
) -> SelectedResidency {
    let gpu = ProcessorId::Gpu(gpu_id);
    let page_on_cpu = state.cpu_resident.test(page);
    let page_on_gpu = state.gpu_resident.test(page);
    let mut resident_buf = [ProcessorId::Cpu; 2];
    let mut n_res = 0usize;
    // Closest resident first: self first, then remote.
    match faulting_processor {
        ProcessorId::Cpu => {
            if page_on_cpu {
                resident_buf[n_res] = ProcessorId::Cpu;
                n_res += 1;
            }
            if page_on_gpu {
                resident_buf[n_res] = gpu;
                n_res += 1;
            }
        }
        ProcessorId::Gpu(_) => {
            if page_on_gpu {
                resident_buf[n_res] = gpu;
                n_res += 1;
            }
            if page_on_cpu {
                resident_buf[n_res] = ProcessorId::Cpu;
                n_res += 1;
            }
        }
    }
    let accessed_by = policy.accessed_by_mask();
    let has_mem = |p: ProcessorId| match p {
        ProcessorId::Cpu => true,
        ProcessorId::Gpu(id) => id == gpu_id && gpu_has_memory,
    };
    let no_atomics = |_: ProcessorId, _: ProcessorId| false;
    let q = ResidencyQuery {
        processor: faulting_processor,
        access_type_mask,
        read_duplication: policy.read_duplication,
        preferred_location: policy.preferred_location,
        accessed_by,
        page_read_duplicated: false,
        thrashing_hint,
        operation,
        force_sysmem: false,
        resident_closest_first: &resident_buf[..n_res],
        accessible_from: &pcie_accessible_from,
        has_native_atomics: &no_atomics,
        map_remote_on_native_atomics_fault: false,
        remote_mm: false,
    };
    select_residency(&q, &has_mem, policy.preferred_nid, current_nid, page_on_cpu)
}

/// Wires [`ManagedPolicy`] + [`BlockResidency`] into [`select_residency`] (`uvm_va_block.c:11283-11528`) for a
/// single discrete PCIe GPU `gpu_id` with `ThrashingHint::None`.
#[allow(clippy::too_many_arguments)]
pub fn select_block_page_residency(
    policy: &ManagedPolicy,
    state: &BlockResidency,
    page: usize,
    faulting_processor: ProcessorId,
    access_type_mask: u32,
    operation: ServiceOperation,
    gpu_id: u8,
    gpu_has_memory: bool,
    current_nid: i32,
) -> SelectedResidency {
    select_block_page_residency_with_hint(
        policy,
        state,
        page,
        faulting_processor,
        access_type_mask,
        operation,
        gpu_id,
        gpu_has_memory,
        current_nid,
        ThrashingHint::None,
    )
}

// ---------------------------------------------------------------------------------------------------------------
// Stage S5: Pure `UvmPmmPool` VRAM chunk ring & quarantine state machine (managed plan S5).
// ---------------------------------------------------------------------------------------------------------------

/// High-water mark of free 2 MiB VRAM chunks kept in `UvmPmmPool` (512 MiB; managed plan S5).
pub const VRAM_POOL_HIGH_WATER: usize = 256;
/// Low-water mark below which `needs_refill()` triggers the background refill work item (256 MiB; managed plan S5).
pub const VRAM_POOL_LOW_WATER: usize = 128;
/// Size of one VRAM root chunk (2 MiB, matching `VA_BLOCK_SIZE`).
pub const VRAM_CHUNK_BYTES: u64 = VA_BLOCK_SIZE;
/// Size of one VRAM root chunk in MiB.
pub const VRAM_CHUNK_MB: u32 = 2;

/// One 2 MiB VRAM root chunk granted from `rmapi::memory::Table::uvm_chunks` (managed plan S5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramChunk {
    /// RM `memory::Table::uvm_chunks` slab identifier.
    pub slab_id: u32,
    /// Owning GPU index.
    pub gpu_id: u32,
    /// 2 MiB-aligned VRAM physical base address.
    pub phys_base: u64,
}

impl VramChunk {
    const EMPTY: Self = Self {
        slab_id: 0,
        gpu_id: 0,
        phys_base: 0,
    };

    pub const fn new(gpu_id: u32, slab_id: u32, phys_base: u64) -> Self {
        Self {
            slab_id,
            gpu_id,
            phys_base,
        }
    }
}

/// Why [`UvmPmmPool::push_refilled`] declined a newly granted chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolPushError {
    /// `UvmCh` is `Invalid` (pool is permanently quarantined): caller must release this untouched chunk and stop.
    Invalid,
    /// Free ring is already at [`VRAM_POOL_HIGH_WATER`].
    Full,
    /// Adding this chunk would exceed `vram_cap_mb`.
    CapExceeded,
}

/// What the kernel must do with an in-use VRAM chunk when a block tears down (invariant I4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChunkReleaseAction {
    /// Invalidate is `Done` and `UvmCh` is healthy: release via `release_backing` (scrub-on-free applies).
    ReleaseToRm(VramChunk),
    /// Invalidate was `Deferred`: keep the chunk in use until a later invalidate completes.
    DeferUntilFlush,
    /// `UvmCh` is `Invalid` or invalidate `Failed` (`R620_TLB_STALE`): quarantine forever, NEVER return to `Table`.
    QuarantineForever,
}

/// Summary returned by [`UvmPmmPool::drain_for_session_stop`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionDrainStats {
    /// Free ring chunks handed to `on_release` (always 0 when the pool was invalidated).
    pub released: u32,
    /// Quarantined chunks dropped with the session without ever returning to `Table`.
    pub quarantined: u32,
    /// In-use chunks abandoned on session stop (their table slab IDs are dropped wholesale on GPU detach).
    pub in_use_abandoned: u32,
}

/// Pure, zero-heap-allocation ring/free-chunk state machine for S5 VRAM chunks (`UvmPmm`, managed plan S5).
///
/// Protected in the kernel by the leaf spinlock [`super::lock_order::Lock::VramPool`]. The fault servicer ONLY pops
/// chunks here (never calls RM inline); a dedicated refill work item takes `RmapiNode` without any UVM lock, grants
/// up to `HIGH_WATER`, and pushes them under `VramPool`.
///
/// Once [`Self::quarantine_all_on_invalid`] is called (`UvmCh::Invalid`), every buffered and in-use chunk is
/// permanently quarantined and NEVER returned to RM `Table` (invariant I4).
#[derive(Clone, Debug)]
pub struct UvmPmmPool {
    ring: [VramChunk; VRAM_POOL_HIGH_WATER],
    head: u16,
    len: u16,
    in_use: u32,
    quarantined: u32,
    cap_chunks: u32,
    invalid: bool,
    refill_queued: bool,
}

impl UvmPmmPool {
    /// Const constructor for static / zero-stack initialization.
    pub const fn new(vram_cap_mb: u32) -> Self {
        Self {
            ring: [VramChunk::EMPTY; VRAM_POOL_HIGH_WATER],
            head: 0,
            len: 0,
            in_use: 0,
            quarantined: 0,
            cap_chunks: vram_cap_mb / VRAM_CHUNK_MB,
            invalid: false,
            refill_queued: false,
        }
    }

    /// Initializes or resets the pool in place for a fresh GSP session without constructing a large stack temporary.
    pub fn init_in_place(&mut self, vram_cap_mb: u32) {
        self.head = 0;
        self.len = 0;
        self.in_use = 0;
        self.quarantined = 0;
        self.cap_chunks = vram_cap_mb / VRAM_CHUNK_MB;
        self.invalid = false;
        self.refill_queued = false;
    }

    /// Updates `uvm_r620_vram_cap_mb` (rounded down to whole 2 MiB chunks).
    pub fn set_vram_cap_mb(&mut self, vram_cap_mb: u32) {
        self.cap_chunks = vram_cap_mb / VRAM_CHUNK_MB;
    }

    pub const fn cap_chunks(&self) -> u32 {
        self.cap_chunks
    }

    pub const fn free_count(&self) -> usize {
        self.len as usize
    }

    pub const fn in_use_count(&self) -> u32 {
        self.in_use
    }

    pub const fn quarantined_count(&self) -> u32 {
        self.quarantined
    }

    /// Total 2 MiB chunks held against `cap_chunks` (free ring + in-use blocks + permanently quarantined).
    pub const fn total_held(&self) -> u32 {
        (self.len as u32)
            .saturating_add(self.in_use)
            .saturating_add(self.quarantined)
    }

    pub const fn is_invalid(&self) -> bool {
        self.invalid
    }

    /// Whether the pool is usable (healthy `UvmCh` and a non-zero VRAM cap).
    pub const fn is_ready(&self) -> bool {
        !self.invalid && self.cap_chunks > 0
    }

    /// Stage S6: whether the pool is healthy, has zero free chunks buffered, and has hit `cap_chunks`
    /// (`total_held >= cap_chunks`, `free == 0`), triggering bounded LRU victim eviction.
    pub const fn at_cap_and_empty(&self) -> bool {
        !self.invalid
            && self.len == 0
            && self.cap_chunks > 0
            && self.total_held() >= self.cap_chunks
    }

    /// Pops one free 2 MiB VRAM chunk for a block. Returns `None` if the pool is empty or `UvmCh` is `Invalid`.
    pub fn pop_chunk(&mut self) -> Option<VramChunk> {
        if self.invalid || self.len == 0 {
            return None;
        }
        let idx = self.head as usize;
        let chunk = self.ring[idx];
        self.head = ((idx + 1) % VRAM_POOL_HIGH_WATER) as u16;
        self.len -= 1;
        self.in_use = self.in_use.saturating_add(1);
        Some(chunk)
    }

    /// Whether the refill work item should be kicked: healthy pool, free count below [`VRAM_POOL_LOW_WATER`], and
    /// cap headroom remaining.
    pub const fn needs_refill(&self) -> bool {
        !self.invalid
            && self.cap_chunks > self.total_held()
            && (self.len as usize) < VRAM_POOL_LOW_WATER
    }

    /// How many chunks the refill work item should grant to reach [`VRAM_POOL_HIGH_WATER`] without exceeding
    /// `vram_cap_mb`.
    pub const fn refill_budget(&self) -> usize {
        if self.invalid {
            return 0;
        }
        let to_high = VRAM_POOL_HIGH_WATER.saturating_sub(self.len as usize);
        let headroom = self.cap_chunks.saturating_sub(self.total_held()) as usize;
        if to_high < headroom {
            to_high
        } else {
            headroom
        }
    }

    /// Deduplicates workqueue kicks under `Lock::VramPool`: returns `true` iff `needs_refill()` and no refill is
    /// already queued/running.
    pub fn try_arm_refill(&mut self) -> bool {
        if self.needs_refill() && !self.refill_queued {
            self.refill_queued = true;
            true
        } else {
            false
        }
    }

    /// Marks the refill work item finished so a subsequent drop below `LOW_WATER` can arm it again.
    pub fn finish_refill(&mut self) {
        self.refill_queued = false;
    }

    /// Pushes one freshly RM-granted chunk into the free ring.
    pub fn push_refilled(&mut self, chunk: VramChunk) -> Result<(), PoolPushError> {
        if self.invalid {
            return Err(PoolPushError::Invalid);
        }
        if (self.len as usize) >= VRAM_POOL_HIGH_WATER {
            return Err(PoolPushError::Full);
        }
        if self.total_held() >= self.cap_chunks {
            return Err(PoolPushError::CapExceeded);
        }
        let tail = (self.head as usize + self.len as usize) % VRAM_POOL_HIGH_WATER;
        self.ring[tail] = chunk;
        self.len += 1;
        Ok(())
    }

    /// Resolves teardown of one in-use VRAM chunk after its block's GPU PTEs were unmapped with `flush` outcome.
    /// Once [`Self::quarantine_all_on_invalid`] has run, chunks NEVER return to RM `Table` (invariant I4).
    pub fn release_in_use_chunk(
        &mut self,
        chunk: VramChunk,
        flush: FlushOutcome,
    ) -> ChunkReleaseAction {
        if self.invalid || flush == FlushOutcome::Failed {
            self.in_use = self.in_use.saturating_sub(1);
            self.quarantined = self.quarantined.saturating_add(1);
            return ChunkReleaseAction::QuarantineForever;
        }
        match flush {
            FlushOutcome::Done => {
                self.in_use = self.in_use.saturating_sub(1);
                ChunkReleaseAction::ReleaseToRm(chunk)
            }
            FlushOutcome::Deferred => ChunkReleaseAction::DeferUntilFlush,
            FlushOutcome::Failed => unreachable!(),
        }
    }

    /// Called when `UvmCh` hits a CE timeout or RC (`UvmCh::Invalid`): permanently invalidates the pool and moves
    /// every buffered free chunk into permanent quarantine so no chunk ever returns to RM `Table` (invariant I4).
    /// Returns the number of free ring chunks newly quarantined.
    pub fn quarantine_all_on_invalid(&mut self) -> u32 {
        self.invalid = true;
        self.refill_queued = false;
        let moved = u32::from(self.len);
        self.quarantined = self.quarantined.saturating_add(moved);
        self.len = 0;
        self.head = 0;
        moved
    }

    /// Drains the pool during `r620_unpublish` (session stop, managed plan S5).
    ///
    /// When healthy, hands each buffered free chunk to `on_release` so it can be released before the GPU table drops.
    /// When `Invalid`, `on_release` is NEVER invoked: quarantined chunks are accounted and discarded with the session
    /// reset without ever returning to RM `Table`.
    pub fn drain_for_session_stop<F: FnMut(VramChunk)>(
        &mut self,
        mut on_release: F,
    ) -> SessionDrainStats {
        let mut stats = SessionDrainStats {
            released: 0,
            quarantined: self.quarantined,
            in_use_abandoned: self.in_use,
        };
        if self.invalid {
            stats.quarantined = stats.quarantined.saturating_add(u32::from(self.len));
        } else {
            while self.len > 0 {
                let idx = self.head as usize;
                let chunk = self.ring[idx];
                self.head = ((idx + 1) % VRAM_POOL_HIGH_WATER) as u16;
                self.len -= 1;
                on_release(chunk);
                stats.released += 1;
            }
        }
        self.head = 0;
        self.len = 0;
        self.in_use = 0;
        self.quarantined = 0;
        self.refill_queued = false;
        // Keep `invalid = true` after drain so nothing can pop or push until an explicit `init_in_place` on restart.
        self.invalid = true;
        stats
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Stage S5: Per-block residency state (`BlockResidency`) and pure migration / teardown planners (invariants I1–I7).
// ---------------------------------------------------------------------------------------------------------------

/// Violation detected by [`BlockResidency::check_invariants`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidencyInvariantError {
    /// Invariant I1: a page is CPU-mapped while resident in VRAM.
    CpuMappedWhileGpuResident,
    /// Invariant I1: a page is CPU-mapped without being CPU-resident.
    CpuMappedNotCpuResident,
    /// A page is marked both CPU-resident and GPU-resident simultaneously (no read-duplication in S5).
    DualResidency,
    /// A GPU VID PTE exists for a page not resident in VRAM.
    GpuVidMappedNotGpuResident,
    /// A GPU remote SYS PTE exists for a page not resident on CPU.
    GpuSysMappedNotCpuResident,
    /// Pages are marked `gpu_resident` without an assigned [`VramChunk`].
    GpuResidentWithoutVramChunk,
    /// Pages are marked `cpu_resident` without an allocated CPU chunk.
    CpuResidentWithoutCpuChunk,
}

/// Pure per-block residency and mapping state for stage S5 (`uvm_managed=3`).
///
/// Lives inside the range's heap-allocated block table (never passed by value on the kernel stack). All mutating
/// helpers operate word-by-word in place with zero heap allocations and small stack footprint (`<= 256 B`).
/// All masks are window-relative (VA bits 20:12, matching `BlockBacking::live_mask` and PDE0/4K PTE slots).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockResidency {
    pub cpu_resident: PageMask,
    pub gpu_resident: PageMask,
    pub cpu_mapped: PageMask,
    pub gpu_mapped_vid: PageMask,
    pub gpu_mapped_sys: PageMask,
    pub vram_chunk: Option<VramChunk>,
    pub has_cpu_chunk: bool,
    pub cpu_chunk_order9: bool,
    pub lost_on_session_stop: bool,
    /// `true` once an unquiesced session stop (`mark_lost_on_session_stop(false)`) or a cross-session fence overwrite
    /// leaves an unresolved prior-session CE DMA fence targeting this block's backing; never cleared by successor
    /// session residency updates so teardown never prematurely frees retained CPU backing or releases VRAM.
    pub unquiesced_session_fence: bool,
    pub last_ce_payload: u64,
    /// GSP session identifier in which `last_ce_payload` was issued (`0` when no CE fence is pending).
    pub last_ce_session: u64,
}

impl Default for BlockResidency {
    fn default() -> Self {
        Self::empty()
    }
}

impl BlockResidency {
    pub const fn empty() -> Self {
        Self {
            cpu_resident: PageMask::empty(),
            gpu_resident: PageMask::empty(),
            cpu_mapped: PageMask::empty(),
            gpu_mapped_vid: PageMask::empty(),
            gpu_mapped_sys: PageMask::empty(),
            vram_chunk: None,
            has_cpu_chunk: false,
            cpu_chunk_order9: false,
            lost_on_session_stop: false,
            unquiesced_session_fence: false,
            last_ce_payload: 0,
            last_ce_session: 0,
        }
    }

    /// Zeroes all fields in place without building a stack temporary.
    pub fn init_in_place(&mut self) {
        self.cpu_resident.clear_all_in_place();
        self.gpu_resident.clear_all_in_place();
        self.cpu_mapped.clear_all_in_place();
        self.gpu_mapped_vid.clear_all_in_place();
        self.gpu_mapped_sys.clear_all_in_place();
        self.vram_chunk = None;
        self.has_cpu_chunk = false;
        self.cpu_chunk_order9 = false;
        self.lost_on_session_stop = false;
        self.unquiesced_session_fence = false;
        self.last_ce_payload = 0;
        self.last_ce_session = 0;
    }

    pub fn is_resident_anywhere(&self) -> bool {
        !self.cpu_resident.is_empty() || !self.gpu_resident.is_empty()
    }

    /// `query_residency_va_block_page` (uvm_va_range.c:941-985): reports the residency of window-relative `page`
    /// (`Some((Gpu(gpu_id), -1))` if in VRAM, `Some((Cpu, cpu_nid))` if on CPU, `None` if unpopulated or lost on
    /// session stop).
    pub fn page_residency(
        &self,
        page: usize,
        gpu_id: u8,
        cpu_nid: i32,
    ) -> Option<(ProcessorId, i32)> {
        if self.lost_on_session_stop {
            return None;
        }
        if self.gpu_resident.test(page) {
            Some((ProcessorId::Gpu(gpu_id), -1))
        } else if self.cpu_resident.test(page) && self.has_cpu_chunk {
            Some((ProcessorId::Cpu, cpu_nid))
        } else {
            None
        }
    }

    /// Checks S5 per-block residency/mapping invariants (especially invariant I1: no CPU mapping ever exists
    /// concurrently with VRAM residency).
    pub fn check_invariants(&self) -> Result<(), ResidencyInvariantError> {
        if self.cpu_mapped.intersects(&self.gpu_resident) {
            return Err(ResidencyInvariantError::CpuMappedWhileGpuResident);
        }
        if !self.cpu_mapped.is_subset_of(&self.cpu_resident) {
            return Err(ResidencyInvariantError::CpuMappedNotCpuResident);
        }
        if self.cpu_resident.intersects(&self.gpu_resident) {
            return Err(ResidencyInvariantError::DualResidency);
        }
        if !self.gpu_mapped_vid.is_subset_of(&self.gpu_resident) {
            return Err(ResidencyInvariantError::GpuVidMappedNotGpuResident);
        }
        if !self.gpu_mapped_sys.is_subset_of(&self.cpu_resident) {
            return Err(ResidencyInvariantError::GpuSysMappedNotCpuResident);
        }
        if !self.gpu_resident.is_empty() && self.vram_chunk.is_none() {
            return Err(ResidencyInvariantError::GpuResidentWithoutVramChunk);
        }
        if !self.cpu_resident.is_empty() && !self.has_cpu_chunk {
            return Err(ResidencyInvariantError::CpuResidentWithoutCpuChunk);
        }
        Ok(())
    }

    /// Step update after `UnmapCpu` (`unmap_mapping_range`).
    pub fn apply_unmap_cpu(&mut self, mask: &PageMask) {
        for w in 0..8 {
            self.cpu_mapped.words[w] &= !mask.words[w];
        }
    }

    /// Step update after `RevokeGpuRemote` (remote SYS PTE clear + downgrade invalidate).
    pub fn apply_revoke_gpu_sys(&mut self, mask: &PageMask) {
        for w in 0..8 {
            self.gpu_mapped_sys.words[w] &= !mask.words[w];
        }
    }

    /// Step update after `RevokeGpuVid` (VID PTE clear + downgrade invalidate).
    pub fn apply_revoke_gpu_vid(&mut self, mask: &PageMask) {
        for w in 0..8 {
            self.gpu_mapped_vid.words[w] &= !mask.words[w];
        }
    }

    /// Step update after `RevokeAllGpuTrees` (teardown revoke across all owner trees).
    pub fn apply_revoke_all_gpu(&mut self, mask: &PageMask) {
        for w in 0..8 {
            self.gpu_mapped_vid.words[w] &= !mask.words[w];
            self.gpu_mapped_sys.words[w] &= !mask.words[w];
        }
    }

    /// Step update after `EnsureVramChunk`.
    pub fn apply_vram_chunk(&mut self, chunk: VramChunk) {
        self.vram_chunk = Some(chunk);
    }

    /// Step update after `EnsureCpuChunk`.
    pub fn apply_cpu_chunk(&mut self, order9: bool) {
        if !self.has_cpu_chunk {
            self.has_cpu_chunk = true;
            self.cpu_chunk_order9 = order9;
        }
    }

    /// Step update after `CePopulateAndWait` -> `UpdateResidencyGpu`.
    pub fn apply_residency_gpu(&mut self, migrated: &PageMask, ce_payload: u64, ce_session: u64) {
        for w in 0..8 {
            let m = migrated.words[w];
            self.cpu_resident.words[w] &= !m;
            self.gpu_resident.words[w] |= m;
        }
        if ce_payload != 0 {
            if self.last_ce_payload != 0 && self.last_ce_session != ce_session {
                self.unquiesced_session_fence = true;
            }
            self.last_ce_payload = ce_payload;
            self.last_ce_session = ce_session;
        }
    }

    /// Step update after `EnsureCpuChunk` / `CeCopyToCpuAndWait` -> `UpdateResidencyCpu`.
    pub fn apply_residency_cpu(
        &mut self,
        migrated: &PageMask,
        ce_payload: Option<u64>,
        ce_session: u64,
    ) {
        for w in 0..8 {
            let m = migrated.words[w];
            self.gpu_resident.words[w] &= !m;
            self.cpu_resident.words[w] |= m;
        }
        if let Some(p) = ce_payload
            && p != 0
        {
            if self.last_ce_payload != 0 && self.last_ce_session != ce_session {
                self.unquiesced_session_fence = true;
            }
            self.last_ce_payload = p;
            self.last_ce_session = ce_session;
        }
    }

    /// Step update after `PlanStep::RecycleOrReleaseVramChunk`: detaches `vram_chunk` and clears all remaining
    /// VRAM residency and VID-mapping bits (including closed pages whose mappings were revoked earlier and that
    /// were intentionally omitted from the eviction copy/migration mask).
    pub fn apply_detach_vram_chunk(&mut self) {
        self.gpu_resident.clear_all_in_place();
        self.gpu_mapped_vid.clear_all_in_place();
        self.vram_chunk = None;
    }

    /// Step update after `MapGpuVid`.
    pub fn apply_map_gpu_vid(&mut self, mask: &PageMask) {
        for w in 0..8 {
            self.gpu_mapped_vid.words[w] |= mask.words[w];
        }
    }

    /// Step update after `MapGpuSysRemote`.
    pub fn apply_map_gpu_sys(&mut self, mask: &PageMask) {
        for w in 0..8 {
            self.gpu_mapped_sys.words[w] |= mask.words[w];
        }
    }

    /// Step update after `InsertCpuPages`.
    pub fn apply_insert_cpu(&mut self, mask: &PageMask) {
        for w in 0..8 {
            self.cpu_mapped.words[w] |= mask.words[w];
        }
    }

    /// Marks the block during `r620_unpublish` (session stop): drops any retained `vram_chunk` belonging to the
    /// ending session, clears all GPU/CPU mappings (the caller zaps the per-file mapping), and marks the block lost
    /// (`lost_on_session_stop = true`, clearing `gpu_resident` so invariants stay consistent) ONLY if the block
    /// actually had live VRAM-resident data (`!gpu_resident.is_empty()`). A CPU-resident block that merely retained an
    /// idle `vram_chunk` keeps its intact sysmem data and does NOT SIGBUS on future CPU faults.
    ///
    /// When `ce_quiesced` is `true` (the ending session confirmed all prior CE DMA targeting this block completed),
    /// clears `last_ce_payload` / `last_ce_session` so a subsequent GSP session never waits on an obsolete semaphore
    /// target. When `ce_quiesced` is `false` (DMA from the ending session may still be in flight), retains the old
    /// `(last_ce_payload, last_ce_session)` fence so teardown will not prematurely free CPU backing.
    pub fn mark_lost_on_session_stop(&mut self, ce_quiesced: bool) {
        if !self.gpu_resident.is_empty() {
            self.lost_on_session_stop = true;
            self.gpu_resident.clear_all_in_place();
        }
        self.vram_chunk = None;
        self.cpu_mapped.clear_all_in_place();
        self.gpu_mapped_vid.clear_all_in_place();
        self.gpu_mapped_sys.clear_all_in_place();
        if ce_quiesced {
            self.last_ce_payload = 0;
            self.last_ce_session = 0;
        } else if self.last_ce_payload != 0 {
            self.unquiesced_session_fence = true;
        }
    }

    /// Updates state after a full teardown freed/quarantined chunks.
    pub fn apply_teardown_complete(&mut self, freed_cpu: bool, cleared_vram: bool) {
        if freed_cpu {
            self.cpu_resident.clear_all_in_place();
            self.cpu_mapped.clear_all_in_place();
            self.gpu_mapped_sys.clear_all_in_place();
            self.has_cpu_chunk = false;
            self.cpu_chunk_order9 = false;
        }
        if cleared_vram {
            self.gpu_resident.clear_all_in_place();
            self.gpu_mapped_vid.clear_all_in_place();
            self.vram_chunk = None;
        }
    }
}

/// `NV_MMU_PTE_KIND_GENERIC_MEMORY` (hwref/turing/tu102/dev_mmu.h:113; uvm_turing_mmu.c:241-314).
pub const PTE_KIND_GENERIC_MEMORY: u64 = 0x06;

/// Encodes a Turing/Ampere/Ada managed VID PTE (`GENERIC_MEMORY 0x06`, `VOL=0` cached, `RWA`;
/// `uvm_turing_mmu.c:241-314`).
pub const fn make_vid_pte(phys: u64, prot: Protection) -> u64 {
    super::mmu_v2::make_pte_4k_kind(phys, true, prot, true, PTE_KIND_GENERIC_MEMORY)
}

/// Encodes a managed remote SYS PTE (`SYS_COH`, `VOL=1` uncached, `PTE_KIND_PITCH`, `uvm_va_block.c:131-156`).
pub const fn make_sys_pte(dma: u64, prot: Protection) -> u64 {
    super::mmu_v2::make_pte_4k_kind(dma, false, prot, false, super::mmu_v2::PTE_KIND_PITCH)
}

/// Wrapping-safe `UvmCh` semaphore progress check: returns `true` when `progress` has reached or passed `target`
/// (`target == 0` means no CE push ever touched the block).
pub const fn ce_payload_reached(progress: u64, target: u64) -> bool {
    target == 0 || progress.wrapping_sub(target) < (1u64 << 63)
}

/// PTE granularity selected by the migration planner for one block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PteSize {
    /// 4 KiB PTEs for the covered pages only (partial edge block, partial residency, or unaligned backing).
    Pte4K,
    /// Single 2 MiB PDE0 PTE (`block.is_full_window() && live.is_full()` and full aligned backing).
    Pte2M,
}

/// Membar strength for a pushed `MEM_OP` TLB invalidate (`block_pte_op_membar`, uvm_va_block.c:6549-6559).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InvalidateMembar {
    /// Permissions upgrade (`BLOCK_PTE_OP_MAP`): no membar required (`:6551-6553`).
    None,
    /// Permissions downgrade / revoke (`BLOCK_PTE_OP_REVOKE`): `ACK_GLOBALLY | SYSMEMBAR` (`:6558`).
    Sys,
}

/// High-level outcome of a migration or teardown plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanOutcome {
    /// Normal sequence of steps planned.
    Planned,
    /// Pool was empty on GPU migrate: single fallback policy kicks refill and maps remotely to sysmem.
    PoolEmptySysmemFallback,
    /// Block already satisfied the request; no state change required.
    NoOp,
    /// CPU fault on a VRAM-resident block with `UvmCh::Invalid` or lost on session stop: return `SIGBUS` (NEVER
    /// BAR1 CPU copy-back while CE may still be running!).
    Sigbus,
    /// GPU migration aborted because `UvmCh` is `Invalid`.
    ChannelInvalid,
    /// GPU migration aborted because the block's VRAM data was lost on session stop (`r620_unpublish`).
    LostOnSessionStop,
    /// Operation was blocked or limited by retained backing because an unresolved CE fence (e.g. an unquiesced
    /// prior session), an invalid `UvmCh` channel, or a failed TLB flush still pins it:
    /// - Full teardown: CPU backing may remain attached, and any quarantined VRAM chunk is detached from the block
    ///   without being returned to RM when an emitted [`PlanStep::QuarantineVramChunk`] step is executed.
    /// - Successor-session GPU migration, `SET_ACCESSED_BY` GPU mapping, and VRAM eviction: aborted without
    ///   migrating, mapping, or reclaiming the victim while `unquiesced_session_fence` remains set.
    ///
    /// Unlike [`Self::NoOp`], callers MUST still execute any steps emitted in `plan.steps()` (such as `UnmapCpu`,
    /// `RevokeAllGpuTrees`, or `QuarantineVramChunk`).
    BackingRetained,
}

/// One atomic step of an S5 block migration or teardown plan (`size_of::<PlanStep>() <= 24`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanStep {
    /// Step 1: `unmap_mapping_range` on per-file mapping for `masks.cpu_unmap` (uvm_va_block.c:5845-5878; I1, I2).
    UnmapCpu { region: BlockRegion },
    /// Step 2: clear remote SYS PTEs in every owner tree for `masks.gpu_revoke`, push downgrade `MEM_OP` invalidate
    /// with `ACK_GLOBALLY | SYSMEMBAR`, and wait (uvm_va_block.c:6549-6559; I2).
    RevokeGpuRemote {
        region: BlockRegion,
        ack_globally: bool,
        sysmembar: bool,
    },
    /// Clear VID PTEs in every owner tree for `masks.gpu_revoke`, push downgrade `MEM_OP` invalidate with
    /// `ACK_GLOBALLY | SYSMEMBAR`, and wait (I2).
    RevokeGpuVid {
        region: BlockRegion,
        ack_globally: bool,
        sysmembar: bool,
    },
    /// Teardown: unmap `masks.gpu_revoke` (both VID and SYS) in every owner tree + downgrade invalidate (I4).
    RevokeAllGpuTrees {
        region: BlockRegion,
        ack_globally: bool,
        sysmembar: bool,
    },
    /// Step 3: pop a 2 MiB VRAM root chunk from `UvmPmmPool` (never calls RM inline). Partial edge blocks take a full
    /// 2 MiB root and map only covered pages with 4 KiB VID PTEs (documented deviation from uvm_va_block.c:1175-1204).
    EnsureVramChunk { partial_edge: bool },
    /// Pool-empty fallback: kick the background refill work item (`vram_pool_refill_work`).
    KickVramPoolRefill,
    /// Ensure CPU sysmem backing exists; `zero_nowhere` is `false` when the whole requested region is copied from
    /// VRAM (skipping redundant CPU zeroing).
    EnsureCpuChunk {
        allocate: bool,
        zero_nowhere: bool,
        account: bool,
        order9: bool,
    },
    /// Step 4: single `UvmCh` push: `memset_8(0)` for `masks.zero_pages` (resident nowhere, uvm_va_block.c:2740-2850)
    /// plus `COHERENT_SYSMEM -> LOCAL_FB` `memcopy` for `masks.copy_pages` (CPU-resident), coalesced across contiguous
    /// chunks, ending with sysmembar semaphore release + wait (I3).
    CePopulateAndWait {
        zero_count: u16,
        copy_count: u16,
        coalesce_contiguous: bool,
    },
    /// Single `UvmCh` push: `LOCAL_FB -> COHERENT_SYSMEM` `memcopy` for `masks.copy_pages` + sysmembar semaphore
    /// release + wait (I3).
    CeCopyToCpuAndWait {
        copy_count: u16,
        coalesce_contiguous: bool,
    },
    /// Step 5: transition `masks.residency_migrated` to `gpu_resident` (clearing `cpu_resident`).
    UpdateResidencyGpu,
    /// Transition `masks.residency_migrated` to `cpu_resident` (clearing `gpu_resident`).
    UpdateResidencyCpu { fallback_from_pool_empty: bool },
    /// Stock 2 MiB merge prepare (`block_gpu_pte_merge_2m`, uvm_va_block.c:6478-6520): clear PDE0 `Table` slot and
    /// invalidate before writing a 2 MiB PTE.
    MergePrepare2M,
    /// Step 6: write VID PTEs (`GENERIC_MEMORY 0x06`, `VOL=0`, `RWA`, uvm_turing_mmu.c:241-314) for `masks.gpu_map_vid`.
    MapGpuVid {
        pte_size: PteSize,
        kind: u8,
        volatile: bool,
        prot: Protection,
    },
    /// Write remote SYS PTEs (`SYS_COH`, `VOL=1`, `RWA`, `PTE_KIND_PITCH`) for `masks.gpu_map_sys`.
    MapGpuSysRemote {
        pte_size: PteSize,
        kind: u8,
        volatile: bool,
        prot: Protection,
    },
    /// Insert CPU pages via `vm_insert_page` for `masks.cpu_insert` STRICTLY after `CeCopyToCpuAndWait`
    /// (uvm_va_block.c:8138-8152; I1, I3). `major_fault` selects `VM_FAULT_NOPAGE | VM_FAULT_MAJOR` vs
    /// `VM_FAULT_NOPAGE`.
    InsertCpuPages { major_fault: bool },
    /// Step 7: push `MEM_OP` upgrade invalidate, followed by `REPLAY` when `replay` is true (I5).
    InvalidateAndReplay {
        replay: bool,
        membar: InvalidateMembar,
    },
    /// Teardown: wait until `UvmCh` progress passes `target_payload` before freeing chunks (I4).
    WaitUvmChTracker { target_payload: u64 },
    /// Teardown: DMA-unmap and free the block's CPU chunk(s) (only after invalidate `Done` + tracker passed, I4).
    FreeCpuChunks,
    /// Teardown: return VRAM chunk via `release_backing` (only after invalidate `Done` + healthy `UvmCh` + tracker
    /// passed, I4).
    ReleaseVramChunk { chunk: VramChunk },
    /// Teardown: keep VRAM chunk permanently quarantined (never returned to RM `Table`, because `UvmCh::Invalid` or
    /// `R620_TLB_STALE` failed invalidate, I4).
    QuarantineVramChunk { chunk: VramChunk },
    /// Teardown: invalidate was `Deferred`; retain all chunks until a later invalidate is `Done` (I4).
    DeferTeardown,
    /// Stage S6 eviction: detach the victim's 2 MiB VRAM chunk and either recycle it to a waiting requester
    /// (`recycle = true`; `scrub_full_chunk = true` whenever victim and target belong to DIFFERENT owners so CE
    /// `memset_8(0)` scrubs all 2 MiB before reuse — zero cross-process VRAM leakage!) or release it back to RM
    /// (`recycle = false`).
    RecycleOrReleaseVramChunk {
        chunk: VramChunk,
        recycle: bool,
        scrub_full_chunk: bool,
    },
}

/// Maximum number of steps in any single [`MigrationPlan`].
pub const MAX_PLAN_STEPS: usize = 8;

/// Ordered sequence of [`PlanStep`]s emitted by the S5 planners (`size_of::<MigrationPlan>() <= 256`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MigrationPlan {
    steps: [PlanStep; MAX_PLAN_STEPS],
    len: u8,
    outcome: PlanOutcome,
}

impl MigrationPlan {
    pub const fn empty(outcome: PlanOutcome) -> Self {
        Self {
            steps: [PlanStep::KickVramPoolRefill; MAX_PLAN_STEPS],
            len: 0,
            outcome,
        }
    }

    pub fn init_in_place(&mut self, outcome: PlanOutcome) {
        self.len = 0;
        self.outcome = outcome;
    }

    fn set_outcome(&mut self, outcome: PlanOutcome) {
        self.outcome = outcome;
    }

    fn push(&mut self, step: PlanStep) {
        let idx = self.len as usize;
        debug_assert!(idx < MAX_PLAN_STEPS);
        if idx < MAX_PLAN_STEPS {
            self.steps[idx] = step;
            self.len += 1;
        }
    }

    pub fn steps(&self) -> &[PlanStep] {
        &self.steps[..self.len as usize]
    }

    pub const fn len(&self) -> usize {
        self.len as usize
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub const fn outcome(&self) -> PlanOutcome {
        self.outcome
    }
}

/// Exact window-relative 512-bit masks accompanying a [`MigrationPlan`].
///
/// Mirrors stock's `uvm_va_block_context_t` (uvm_va_block_types.h:160-163): kept off the kernel stack (e.g. in a
/// heap-allocated per-operation scratch buffer) and always passed by `&mut PlanMasks`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanMasks {
    pub cpu_unmap: PageMask,
    pub gpu_revoke: PageMask,
    pub zero_pages: PageMask,
    pub copy_pages: PageMask,
    pub residency_migrated: PageMask,
    pub gpu_map_vid: PageMask,
    pub gpu_map_sys: PageMask,
    pub cpu_insert: PageMask,
}

impl PlanMasks {
    pub const fn empty() -> Self {
        Self {
            cpu_unmap: PageMask::empty(),
            gpu_revoke: PageMask::empty(),
            zero_pages: PageMask::empty(),
            copy_pages: PageMask::empty(),
            residency_migrated: PageMask::empty(),
            gpu_map_vid: PageMask::empty(),
            gpu_map_sys: PageMask::empty(),
            cpu_insert: PageMask::empty(),
        }
    }

    /// Clears every mask word-by-word in place with zero stack temporary.
    pub fn clear_in_place(&mut self) {
        self.cpu_unmap.clear_all_in_place();
        self.gpu_revoke.clear_all_in_place();
        self.zero_pages.clear_all_in_place();
        self.copy_pages.clear_all_in_place();
        self.residency_migrated.clear_all_in_place();
        self.gpu_map_vid.clear_all_in_place();
        self.gpu_map_sys.clear_all_in_place();
        self.cpu_insert.clear_all_in_place();
    }
}

/// Inputs for [`plan_make_resident_gpu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuMigrateContext {
    /// Whether `UvmCh` is `Ready` (not `Invalid`).
    pub uvm_ch_valid: bool,
    /// Whether `UvmPmmPool` currently has a free chunk available (ignored when `state.vram_chunk.is_some()`).
    pub pool_has_chunk: bool,
    /// Current PDE0 slot state of this block's window in the target GPU's page tree.
    pub target_slot: SlotState,
    /// When `target_slot == SlotState::Table`, whether every page in `target & live` already has a valid 4 KiB PTE in
    /// the target GPU's page tree (checked via [`window_mask_mapped`] under `PtGuard`, avoiding redundant 4 KiB
    /// re-maps and TLB invalidates while still mapping a second VA-space tree whose table lacks those entries).
    pub target_mapped: bool,
    /// `true` for fault servicing (emits replay in step 7); `false` for `UVM_MIGRATE`.
    pub is_fault_service: bool,
    /// Whether 2 MiB remote SYS PTEs may be used in the pool-empty fallback (`uvm_managed_sys2m` + 2M-aligned IOVA).
    pub can_sys_2m: bool,
}

/// Plans `make_resident` to GPU (`uvm_va_block.c:4752-4867, 12005-12102`) directly into `plan` and `masks`,
/// obeying invariants I1–I5 and using <= 256 B of stack.
///
/// Normal VRAM path step order:
/// 1. `UnmapCpu` (`uvm_va_block.c:5845-5878`, I1/I2)
/// 2. `RevokeGpuRemote` (`ACK_GLOBALLY | SYSMEMBAR`, `:6549-6559`, I2)
/// 3. `EnsureVramChunk` (partial edge block takes a 2 MiB root and maps covered pages 4 KiB, `:1175-1204`)
/// 4. `CePopulateAndWait` (`memset_8(0)` + `COHERENT_SYSMEM -> LOCAL_FB` `memcopy` + sysmembar release + wait, I3)
/// 5. `UpdateResidencyGpu`
/// 6. (`MergePrepare2M` if promoting a `Table` slot to 2 MiB, `:6478-6520`, then) `MapGpuVid` (`0x06`, `VOL=0`, `RWA`,
///    `uvm_turing_mmu.c:241-314`)
/// 7. `InvalidateAndReplay` (I5)
///
/// Pool-empty single fallback policy: when `state.vram_chunk.is_none() && !ctx.pool_has_chunk`, emits
/// `KickVramPoolRefill` -> `EnsureCpuChunk` -> `UpdateResidencyCpu` -> (`MergePrepare2M` ->) `MapGpuSysRemote` ->
/// `InvalidateAndReplay`, so faults are never left unserviced.
pub fn plan_make_resident_gpu_into(
    block: &Block,
    live: &PageMask,
    target: &PageMask,
    state: &BlockResidency,
    ctx: &GpuMigrateContext,
    masks: &mut PlanMasks,
    plan: &mut MigrationPlan,
) {
    masks.clear_in_place();
    if state.lost_on_session_stop {
        plan.init_in_place(PlanOutcome::LostOnSessionStop);
        return;
    }
    if !ctx.uvm_ch_valid {
        plan.init_in_place(PlanOutcome::ChannelInvalid);
        return;
    }
    if state.unquiesced_session_fence {
        plan.init_in_place(PlanOutcome::BackingRetained);
        return;
    }

    // Pool-empty single fallback policy: map remotely to sysmem and kick refill.
    if state.vram_chunk.is_none() && !ctx.pool_has_chunk {
        let mut any_pages = false;
        let mut any_nowhere = false;
        let mut any_need_map = false;
        let mut new_cpu_full = true;
        let mut new_sys_map_full = true;
        for w in 0..8 {
            let p = target.words[w] & live.words[w];
            let c = state.cpu_resident.words[w];
            let gs = state.gpu_mapped_sys.words[w];
            let nowhere = p & !c;
            masks.zero_pages.words[w] = nowhere;
            masks.residency_migrated.words[w] = nowhere;
            masks.gpu_map_sys.words[w] = p;
            if p != 0 {
                any_pages = true;
            }
            if nowhere != 0 {
                any_nowhere = true;
            }
            if (p & !gs) != 0 {
                any_need_map = true;
            }
            if (c | nowhere) != u64::MAX {
                new_cpu_full = false;
            }
            if (gs | p) != u64::MAX {
                new_sys_map_full = false;
            }
        }
        if !any_pages {
            plan.init_in_place(PlanOutcome::NoOp);
            return;
        }
        plan.init_in_place(PlanOutcome::PoolEmptySysmemFallback);
        plan.push(PlanStep::KickVramPoolRefill);
        let order9 = if state.has_cpu_chunk {
            state.cpu_chunk_order9
        } else {
            lazy_chunk_order(block, live) == 9
        };
        if !state.has_cpu_chunk || any_nowhere {
            plan.push(PlanStep::EnsureCpuChunk {
                allocate: !state.has_cpu_chunk,
                zero_nowhere: any_nowhere,
                account: !ctx.is_fault_service,
                order9,
            });
        }
        if any_nowhere {
            plan.push(PlanStep::UpdateResidencyCpu {
                fallback_from_pool_empty: true,
            });
        }
        let want_2m = ctx.can_sys_2m
            && block.is_full_window()
            && live.is_full()
            && order9
            && new_cpu_full
            && new_sys_map_full;
        if want_2m {
            // A 2 MiB PTE covers the entire 512-page window: fill the map mask so `map_window`
            // writes the 2 MiB PTE (never falling back to partial 4 KiB after `MergePrepare2M`).
            masks.gpu_map_sys.fill_all_in_place(u64::MAX);
        }
        let promote_2m = want_2m && ctx.target_slot == SlotState::Table;
        // Another VA-space tree may have set `state.gpu_mapped_sys`, while this target tree's
        // PDE0 slot is still `Empty` (or `Table` missing some of `target`'s 4 KiB PTEs).
        let slot_needs_map = match ctx.target_slot {
            SlotState::Empty => true,
            SlotState::Pte2M(_) => false,
            SlotState::Table => !ctx.target_mapped,
        };
        if any_need_map || promote_2m || slot_needs_map {
            if promote_2m {
                plan.push(PlanStep::MergePrepare2M);
            }
            plan.push(PlanStep::MapGpuSysRemote {
                pte_size: if want_2m {
                    PteSize::Pte2M
                } else {
                    PteSize::Pte4K
                },
                kind: super::mmu_v2::PTE_KIND_PITCH as u8,
                volatile: true,
                prot: Protection::ReadWriteAtomic,
            });
            plan.push(PlanStep::InvalidateAndReplay {
                replay: ctx.is_fault_service,
                membar: InvalidateMembar::None,
            });
        } else if ctx.is_fault_service {
            plan.push(PlanStep::InvalidateAndReplay {
                replay: true,
                membar: InvalidateMembar::None,
            });
        }
        return;
    }

    // Normal VRAM path.
    let mut any_pages = false;
    let mut zero_count = 0u16;
    let mut copy_count = 0u16;
    let mut any_need_vid_map = false;
    let mut new_gpu_full = true;
    let mut new_vid_map_full = true;
    for w in 0..8 {
        let p = target.words[w] & live.words[w];
        let g = state.gpu_resident.words[w];
        let c = state.cpu_resident.words[w];
        let cm = state.cpu_mapped.words[w];
        let gs = state.gpu_mapped_sys.words[w];
        let gv = state.gpu_mapped_vid.words[w];

        let to_mig = p & !g;
        let from_cpu = to_mig & c;
        let from_nowhere = to_mig & !c;

        masks.cpu_unmap.words[w] = p & cm;
        masks.gpu_revoke.words[w] = p & gs;
        masks.zero_pages.words[w] = from_nowhere;
        masks.copy_pages.words[w] = from_cpu;
        masks.residency_migrated.words[w] = to_mig;
        masks.gpu_map_vid.words[w] = p;

        if p != 0 {
            any_pages = true;
        }
        zero_count += from_nowhere.count_ones() as u16;
        copy_count += from_cpu.count_ones() as u16;
        if (p & !gv) != 0 {
            any_need_vid_map = true;
        }
        if (g | to_mig) != u64::MAX {
            new_gpu_full = false;
        }
        if (gv | p) != u64::MAX {
            new_vid_map_full = false;
        }
    }

    if !any_pages {
        plan.init_in_place(PlanOutcome::NoOp);
        return;
    }

    let full_window = block.is_full_window() && live.is_full();
    let want_2m = full_window && new_gpu_full && new_vid_map_full;
    if want_2m {
        // A 2 MiB VID PTE maps all 512 resident pages of the window: fill `masks.gpu_map_vid` so
        // `map_window(..., &masks.gpu_map_vid, Some(pte_2m), ...)` always takes the 2 MiB path
        // (including after `MergePrepare2M` detaches the old 4 KiB table).
        masks.gpu_map_vid.fill_all_in_place(u64::MAX);
    }
    let promote_2m = want_2m && ctx.target_slot == SlotState::Table;
    let slot_needs_map = match ctx.target_slot {
        SlotState::Empty => true,
        SlotState::Pte2M(_) => false,
        SlotState::Table => !ctx.target_mapped,
    };
    let need_migrate = zero_count != 0 || copy_count != 0;
    let need_map = any_need_vid_map || promote_2m || slot_needs_map;

    if !need_migrate && !need_map {
        if ctx.is_fault_service {
            plan.init_in_place(PlanOutcome::Planned);
            plan.push(PlanStep::InvalidateAndReplay {
                replay: true,
                membar: InvalidateMembar::None,
            });
        } else {
            plan.init_in_place(PlanOutcome::NoOp);
        }
        return;
    }

    plan.init_in_place(PlanOutcome::Planned);

    // 1) UnmapCpu: zap CPU mappings synchronously before data leaves CPU or becomes VRAM-resident (I1, I2).
    if let Some(region) = masks.cpu_unmap.bounds() {
        plan.push(PlanStep::UnmapCpu { region });
    }
    // 2) RevokeGpuRemote: clear remote SYS PTEs in every tree + downgrade invalidate ACK_GLOBALLY|SYSMEMBAR + wait (I2).
    if let Some(region) = masks.gpu_revoke.bounds() {
        plan.push(PlanStep::RevokeGpuRemote {
            region,
            ack_globally: true,
            sysmembar: true,
        });
    }
    // 3) EnsureVramChunk: pop a 2 MiB root from UvmPmmPool (partial edge blocks map covered pages 4K, :1175-1204).
    if state.vram_chunk.is_none() {
        plan.push(PlanStep::EnsureVramChunk {
            partial_edge: !full_window,
        });
    }
    // 4) CePopulateAndWait: single push memset_8(0) + COHERENT_SYSMEM->LOCAL_FB memcopy + sysmembar release + wait (I3).
    if need_migrate {
        plan.push(PlanStep::CePopulateAndWait {
            zero_count,
            copy_count,
            coalesce_contiguous: state.cpu_chunk_order9,
        });
        // 5) UpdateResidencyGpu (strictly after CE wait, strictly before VID PTE write).
        plan.push(PlanStep::UpdateResidencyGpu);
    }
    // 6) MapGpuVid: GENERIC_MEMORY 0x06, VOL=0, RWA; 2M merge sequence (clear -> invalidate -> write_2m, :6478-6520).
    if need_map {
        if promote_2m {
            plan.push(PlanStep::MergePrepare2M);
        }
        plan.push(PlanStep::MapGpuVid {
            pte_size: if want_2m {
                PteSize::Pte2M
            } else {
                PteSize::Pte4K
            },
            kind: PTE_KIND_GENERIC_MEMORY as u8,
            volatile: false,
            prot: Protection::ReadWriteAtomic,
        });
    }
    // 7) InvalidateAndReplay (I5).
    plan.push(PlanStep::InvalidateAndReplay {
        replay: ctx.is_fault_service,
        membar: InvalidateMembar::None,
    });
}

/// Convenience wrapper returning a [`MigrationPlan`] (<= 256 B) for `make_resident` to GPU.
pub fn plan_make_resident_gpu(
    block: &Block,
    live: &PageMask,
    target: &PageMask,
    state: &BlockResidency,
    ctx: &GpuMigrateContext,
    masks: &mut PlanMasks,
) -> MigrationPlan {
    let mut plan = MigrationPlan::empty(PlanOutcome::NoOp);
    plan_make_resident_gpu_into(block, live, target, state, ctx, masks, &mut plan);
    plan
}

/// Inputs for [`plan_make_resident_cpu`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuMigrateContext {
    /// Whether `UvmCh` is `Ready` (not `Invalid`).
    pub uvm_ch_valid: bool,
    /// `true` for CPU `.fault`/`.page_mkwrite` and `UVM_MIGRATE` (`MAKE_RESIDENT_AND_MAP`, uvm_migrate.c:268);
    /// `false` for future S6 eviction without CPU mapping.
    pub map_cpu: bool,
    /// Whether the caller has a process `mm` to charge (`__GFP_ACCOUNT`).
    pub account: bool,
}

/// Plans `make_resident` to CPU (CPU fault or `UVM_MIGRATE` to CPU) directly into `plan` and `masks`, obeying
/// invariants I1–I4:
/// 1. `RevokeGpuVid` (clear VID PTEs in every tree, downgrade invalidate `ACK_GLOBALLY | SYSMEMBAR`, wait)
/// 2. `EnsureCpuChunk` (skips zeroing when the whole requested region is copied from VRAM)
/// 3. `CeCopyToCpuAndWait` (`LOCAL_FB -> COHERENT_SYSMEM` memcopy + sysmembar release + wait)
/// 4. `UpdateResidencyCpu`
/// 5. `InsertCpuPages` (`vm_insert_page` ONLY after CE wait, uvm_va_block.c:8138-8152; `VM_FAULT_NOPAGE |
///    VM_FAULT_MAJOR` when pages migrated from VRAM)
///
/// If `state.lost_on_session_stop` is set, OR if `!ctx.uvm_ch_valid` (`UvmCh::Invalid`) and any requested page is
/// VRAM-resident, returns [`PlanOutcome::Sigbus`] (NEVER BAR1 CPU copy-back while CE may still be running!).
pub fn plan_make_resident_cpu_into(
    block: &Block,
    live: &PageMask,
    target: &PageMask,
    state: &BlockResidency,
    ctx: &CpuMigrateContext,
    masks: &mut PlanMasks,
    plan: &mut MigrationPlan,
) {
    masks.clear_in_place();
    if state.lost_on_session_stop {
        plan.init_in_place(PlanOutcome::Sigbus);
        return;
    }

    let mut any_pages = false;
    let mut copy_count = 0u16;
    let mut zero_count = 0u16;
    let mut any_insert = false;
    for w in 0..8 {
        let p = target.words[w] & live.words[w];
        let g = state.gpu_resident.words[w];
        let c = state.cpu_resident.words[w];
        let gv = state.gpu_mapped_vid.words[w];
        let cm = state.cpu_mapped.words[w];

        let from_gpu = p & g;
        let from_nowhere = p & !g & !c;
        let to_mig = from_gpu | from_nowhere;
        let to_insert = if ctx.map_cpu { p & !cm } else { 0 };

        masks.gpu_revoke.words[w] = from_gpu & gv;
        masks.copy_pages.words[w] = from_gpu;
        masks.zero_pages.words[w] = from_nowhere;
        masks.residency_migrated.words[w] = to_mig;
        masks.cpu_insert.words[w] = to_insert;

        if p != 0 {
            any_pages = true;
        }
        copy_count += from_gpu.count_ones() as u16;
        zero_count += from_nowhere.count_ones() as u16;
        if to_insert != 0 {
            any_insert = true;
        }
    }

    if !any_pages {
        plan.init_in_place(PlanOutcome::NoOp);
        return;
    }

    // UvmCh::Invalid on VRAM-resident pages: SIGBUS (never BAR1 copy-back while CE may still be running!).
    if !ctx.uvm_ch_valid && copy_count != 0 {
        masks.clear_in_place();
        plan.init_in_place(PlanOutcome::Sigbus);
        return;
    }

    if copy_count == 0 && zero_count == 0 && !any_insert {
        plan.init_in_place(PlanOutcome::NoOp);
        return;
    }

    plan.init_in_place(PlanOutcome::Planned);

    // 1) RevokeGpuVid: clear VID PTEs in every owner tree + downgrade invalidate ACK_GLOBALLY|SYSMEMBAR + wait (I2).
    // Note: pages already on CPU leave GPU remote SYS mappings untouched (uvm_va_block.c:4792-4804).
    if let Some(region) = masks.gpu_revoke.bounds() {
        plan.push(PlanStep::RevokeGpuVid {
            region,
            ack_globally: true,
            sysmembar: true,
        });
    }
    // 2) EnsureCpuChunk: skip zeroing when the whole requested region is copied from VRAM (zero_count == 0).
    let order9 = if state.has_cpu_chunk {
        state.cpu_chunk_order9
    } else {
        lazy_chunk_order(block, live) == 9
    };
    if !state.has_cpu_chunk || zero_count != 0 {
        plan.push(PlanStep::EnsureCpuChunk {
            allocate: !state.has_cpu_chunk,
            zero_nowhere: zero_count != 0,
            account: ctx.account,
            order9,
        });
    }
    // 3) CeCopyToCpuAndWait: LOCAL_FB -> COHERENT_SYSMEM memcopy + wait (I3).
    if copy_count != 0 {
        plan.push(PlanStep::CeCopyToCpuAndWait {
            copy_count,
            coalesce_contiguous: order9,
        });
    }
    // 4) UpdateResidencyCpu (strictly after CE wait, strictly before vm_insert_page).
    if copy_count != 0 || zero_count != 0 {
        plan.push(PlanStep::UpdateResidencyCpu {
            fallback_from_pool_empty: false,
        });
    }
    // 5) InsertCpuPages: vm_insert_page strictly after CE wait (uvm_va_block.c:8138-8152; I1, I3).
    if any_insert {
        plan.push(PlanStep::InsertCpuPages {
            major_fault: copy_count != 0,
        });
    }
}

/// Convenience wrapper returning a [`MigrationPlan`] (<= 256 B) for `make_resident` to CPU.
pub fn plan_make_resident_cpu(
    block: &Block,
    live: &PageMask,
    target: &PageMask,
    state: &BlockResidency,
    ctx: &CpuMigrateContext,
    masks: &mut PlanMasks,
) -> MigrationPlan {
    let mut plan = MigrationPlan::empty(PlanOutcome::NoOp);
    plan_make_resident_cpu_into(block, live, target, state, ctx, masks, &mut plan);
    plan
}

/// Inputs for [`plan_block_teardown`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TeardownContext {
    /// Whether `UvmCh` is `Ready` (`false` = `UvmCh::Invalid`, quarantining VRAM chunks forever).
    pub uvm_ch_valid: bool,
    /// Active GSP session identifier matching `BlockResidency::last_ce_session`.
    pub uvm_ch_session: u64,
    /// Last completed `UvmCh` semaphore payload observed by the host in `uvm_ch_session`.
    pub uvm_ch_progress: u64,
    /// Invalidate outcome when resolving post-invalidate release/quarantine (`None` plans the full teardown sequence
    /// assuming `FlushOutcome::Done` at execution time, gated by `uvm_ch_valid`).
    pub flush: Option<FlushOutcome>,
}

/// Plans block teardown (`closing` pages leaving a VMA, with `remaining_live` pages still live in the block)
/// directly into `plan` and `masks`, enforcing invariant I4:
/// 1. `UnmapCpu` (if closing pages are CPU-mapped)
/// 2. `RevokeAllGpuTrees` (clear VID + SYS PTEs in every owner tree + downgrade invalidate)
/// 3. If `remaining_live` is empty:
///    - `FlushOutcome::Failed`: quarantine VRAM chunk (`R620_TLB_STALE`), NEVER free CPU or VRAM chunks!
///    - `FlushOutcome::Deferred`: `DeferTeardown` (keep all chunks until a later invalidate is `Done`)
///    - `FlushOutcome::Done` (or pre-flush plan):
///      - `WaitUvmChTracker` if `uvm_ch_valid` and `last_ce_payload` not yet passed
///      - `FreeCpuChunks` if `has_cpu_chunk` and either `uvm_ch_valid` or `last_ce_payload` already passed
///      - `ReleaseVramChunk` if `uvm_ch_valid`, else `QuarantineVramChunk` (NEVER return to RM `Table` when Invalid!)
pub fn plan_block_teardown_into(
    closing: &PageMask,
    remaining_live: &PageMask,
    state: &BlockResidency,
    ctx: &TeardownContext,
    masks: &mut PlanMasks,
    plan: &mut MigrationPlan,
) {
    masks.clear_in_place();
    let full_teardown = remaining_live.is_empty();
    for w in 0..8 {
        let c = closing.words[w];
        masks.cpu_unmap.words[w] = c & state.cpu_mapped.words[w];
        masks.gpu_revoke.words[w] =
            c & (state.gpu_mapped_vid.words[w] | state.gpu_mapped_sys.words[w]);
    }

    plan.init_in_place(PlanOutcome::Planned);

    if let Some(region) = masks.cpu_unmap.bounds() {
        plan.push(PlanStep::UnmapCpu { region });
    }
    if let Some(region) = masks.gpu_revoke.bounds() {
        plan.push(PlanStep::RevokeAllGpuTrees {
            region,
            ack_globally: true,
            sysmembar: true,
        });
    }

    if !full_teardown {
        if plan.is_empty() {
            plan.init_in_place(PlanOutcome::NoOp);
        }
        return;
    }

    let flush = ctx.flush.unwrap_or(FlushOutcome::Done);
    match flush {
        FlushOutcome::Failed => {
            // R620_TLB_STALE: a GPU TLB may still translate to these chunks -> keep CPU chunks and quarantine VRAM.
            if let Some(chunk) = state.vram_chunk {
                plan.push(PlanStep::QuarantineVramChunk { chunk });
            }
            if state.has_cpu_chunk || state.vram_chunk.is_some() {
                plan.set_outcome(PlanOutcome::BackingRetained);
            } else if plan.is_empty() {
                plan.init_in_place(PlanOutcome::NoOp);
            }
            return;
        }
        FlushOutcome::Deferred => {
            if state.has_cpu_chunk || state.vram_chunk.is_some() {
                plan.push(PlanStep::DeferTeardown);
            } else if plan.is_empty() {
                plan.init_in_place(PlanOutcome::NoOp);
            }
            return;
        }
        FlushOutcome::Done => {}
    }

    let has_fence = state.last_ce_payload != 0;
    let foreign_session_fence = has_fence && state.last_ce_session != ctx.uvm_ch_session;
    let same_session = !has_fence || state.last_ce_session == ctx.uvm_ch_session;
    let unresolved_foreign_fence = state.unquiesced_session_fence || foreign_session_fence;
    let ce_done = !has_fence
        || (same_session && ce_payload_reached(ctx.uvm_ch_progress, state.last_ce_payload));
    // Free CPU chunks only when CE is guaranteed not to be DMA-ing into them (I4):
    // never wait on or trust a different GSP session's semaphore progress for an unquiesced fence.
    let can_free_cpu = !unresolved_foreign_fence && (ce_done || (same_session && ctx.uvm_ch_valid));
    // Release VRAM only when UvmCh is healthy AND no unresolved foreign-session fence remains (I4);
    // otherwise quarantine forever so the chunk is never returned to RM while DMA may still target it.
    let can_release_vram =
        state.vram_chunk.is_some() && ctx.uvm_ch_valid && !unresolved_foreign_fence;
    let wait_enables_release = (state.has_cpu_chunk && can_free_cpu) || can_release_vram;
    if same_session && ctx.uvm_ch_valid && !ce_done && wait_enables_release {
        plan.push(PlanStep::WaitUvmChTracker {
            target_payload: state.last_ce_payload,
        });
    }

    let mut backing_retained = false;
    if state.has_cpu_chunk {
        if can_free_cpu {
            plan.push(PlanStep::FreeCpuChunks);
        } else {
            backing_retained = true;
        }
    }

    if let Some(chunk) = state.vram_chunk {
        if can_release_vram {
            plan.push(PlanStep::ReleaseVramChunk { chunk });
        } else {
            plan.push(PlanStep::QuarantineVramChunk { chunk });
            backing_retained = true;
        }
    }

    if backing_retained {
        plan.set_outcome(PlanOutcome::BackingRetained);
    } else if plan.is_empty() {
        plan.init_in_place(PlanOutcome::NoOp);
    }
}

/// Convenience wrapper returning a [`MigrationPlan`] (<= 256 B) for block teardown.
pub fn plan_block_teardown(
    closing: &PageMask,
    remaining_live: &PageMask,
    state: &BlockResidency,
    ctx: &TeardownContext,
    masks: &mut PlanMasks,
) -> MigrationPlan {
    let mut plan = MigrationPlan::empty(PlanOutcome::NoOp);
    plan_block_teardown_into(closing, remaining_live, state, ctx, masks, &mut plan);
    plan
}

/// Plans `UVM_SET_ACCESSED_BY` for a GPU (`uvm_policy.c:439-465`, managed plan S5): maps remotely to the current
/// residency without migrating or populating pages resident nowhere (`uvm_va_block.c:11086-11088`).
pub fn plan_set_accessed_by_gpu_into(
    block: &Block,
    live: &PageMask,
    state: &BlockResidency,
    target_slot: SlotState,
    can_sys_2m: bool,
    masks: &mut PlanMasks,
    plan: &mut MigrationPlan,
) {
    masks.clear_in_place();
    if state.lost_on_session_stop {
        plan.init_in_place(PlanOutcome::LostOnSessionStop);
        return;
    }
    if state.unquiesced_session_fence {
        plan.init_in_place(PlanOutcome::BackingRetained);
        return;
    }

    let mut any_vid_resident = false;
    let mut any_sys_resident = false;
    let mut any_vid = false;
    let mut any_sys = false;
    let mut vid_full = true;
    let mut sys_full = true;
    for w in 0..8 {
        let l = live.words[w];
        let g = state.gpu_resident.words[w] & l;
        let c = state.cpu_resident.words[w] & l;
        let need_vid = g & !state.gpu_mapped_vid.words[w];
        let need_sys = c & !state.gpu_mapped_sys.words[w];
        masks.gpu_map_vid.words[w] = g;
        masks.gpu_map_sys.words[w] = c;
        if g != 0 {
            any_vid_resident = true;
        }
        if c != 0 {
            any_sys_resident = true;
        }
        if need_vid != 0 {
            any_vid = true;
        }
        if need_sys != 0 {
            any_sys = true;
        }
        if g != u64::MAX {
            vid_full = false;
        }
        if c != u64::MAX {
            sys_full = false;
        }
    }

    let full_window = block.is_full_window() && live.is_full();
    let want_vid_2m = full_window && vid_full && state.vram_chunk.is_some();
    let want_sys_2m = full_window && sys_full && can_sys_2m && state.cpu_chunk_order9;
    let promote_2m = (want_vid_2m || want_sys_2m) && target_slot == SlotState::Table;
    let slot_unmapped = !matches!(target_slot, SlotState::Pte2M(_));
    let do_vid = any_vid || (any_vid_resident && (slot_unmapped || promote_2m));
    let do_sys = any_sys || (any_sys_resident && (slot_unmapped || promote_2m));

    if !do_vid && !do_sys {
        plan.init_in_place(PlanOutcome::NoOp);
        return;
    }

    plan.init_in_place(PlanOutcome::Planned);
    if promote_2m {
        plan.push(PlanStep::MergePrepare2M);
    }
    if do_vid {
        plan.push(PlanStep::MapGpuVid {
            pte_size: if want_vid_2m {
                PteSize::Pte2M
            } else {
                PteSize::Pte4K
            },
            kind: PTE_KIND_GENERIC_MEMORY as u8,
            volatile: false,
            prot: Protection::ReadWriteAtomic,
        });
    }
    if do_sys {
        plan.push(PlanStep::MapGpuSysRemote {
            pte_size: if want_sys_2m {
                PteSize::Pte2M
            } else {
                PteSize::Pte4K
            },
            kind: super::mmu_v2::PTE_KIND_PITCH as u8,
            volatile: true,
            prot: Protection::ReadWriteAtomic,
        });
    }
    plan.push(PlanStep::InvalidateAndReplay {
        replay: false,
        membar: InvalidateMembar::None,
    });
}

/// Convenience wrapper returning a [`MigrationPlan`] (<= 256 B) for `SET_ACCESSED_BY(GPU)`.
pub fn plan_set_accessed_by_gpu(
    block: &Block,
    live: &PageMask,
    state: &BlockResidency,
    target_slot: SlotState,
    can_sys_2m: bool,
    masks: &mut PlanMasks,
) -> MigrationPlan {
    let mut plan = MigrationPlan::empty(PlanOutcome::NoOp);
    plan_set_accessed_by_gpu_into(
        block,
        live,
        state,
        target_slot,
        can_sys_2m,
        masks,
        &mut plan,
    );
    plan
}

// ---------------------------------------------------------------------------------------------------------------
// Stage S6 (`uvm_managed=4`): Pure LRU VRAM eviction state (`VramLruHeader` / `VramLru`), pure victim eviction
// planner (`plan_evict_block_to_cpu_into`, I1–I4 + cross-owner full-chunk scrub), and stock-faithful thrashing
// detection & mitigation (`ThrashingConfig`, `BlockThrashingState`, `uvm_perf_thrashing.c`).
// ---------------------------------------------------------------------------------------------------------------

/// Sentinel slot index indicating a block is not currently tracked in [`VramLruHeader`].
pub const VRAM_LRU_NONE: u32 = u32::MAX;
/// Capacity of the kernel's per-GPU S6 LRU tracker (16384 * 2 MiB = 32 GiB, matching `PENDING_CHUNK_CAP`).
pub const VRAM_LRU_CAP: usize = 16384;
/// Bounded number of skipped candidates per eviction pass before falling back to sysmem (prevents unbounded scans).
pub const VRAM_EVICT_MAX_ATTEMPTS: usize = 16;

pub const LRU_STATE_FREE: u8 = 0;
pub const LRU_STATE_USED: u8 = 1;
pub const LRU_STATE_UNUSED: u8 = 2;
pub const LRU_STATE_IN_EVICTION: u8 = 3;
pub const LRU_STATE_QUARANTINED: u8 = 4;

/// One slot in the S6 LRU VRAM eviction table (56 bytes; kept off the kernel stack in a `kvzalloc` array).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramLruEntry {
    pub chunk: VramChunk,
    /// Owning UVM file / VA space identifier (`owner as u64`).
    pub owner: u64,
    /// Unique start VA of the owning block (`block.start`, page-aligned; `block_align_down(block_start)` is its window).
    pub block_start: u64,
    /// Non-zero unique reservation token assigned on [`VramLruHeader::pick_victim`] while `state == LRU_STATE_IN_EVICTION`.
    pub reservation: u64,
    pub prev: u32,
    pub next: u32,
    /// Non-zero while the owning block is busy/migrating/pinned (stock `chunk_is_root_chunk_pinned`,
    /// `uvm_pmm_gpu.c:1405`); pinned entries are unlinked from the evictable lists so they are never evicted.
    pub pin_count: u16,
    pub state: u8,
    /// Non-zero while `state == LRU_STATE_IN_EVICTION` if the victim was popped from the `UNUSED` priority list, so
    /// [`VramLruHeader::abort_eviction`] restores it to its original list class rather than demoting it to `USED`.
    pub evicted_from_unused: u8,
    /// Highest eviction pass ID (`VramLruHeader::begin_eviction_pass`) in which this slot was aborted as contended,
    /// enabling O(1) per-candidate skip checks in [`VramLruHeader::pick_victim_for_pass`] without demoting `UNUSED`
    /// entries or rescanning an exclusion list.
    pub skip_pass: u32,
}

impl VramLruEntry {
    pub const EMPTY: Self = Self {
        chunk: VramChunk::EMPTY,
        owner: 0,
        block_start: 0,
        reservation: 0,
        prev: VRAM_LRU_NONE,
        next: VRAM_LRU_NONE,
        pin_count: 0,
        state: LRU_STATE_FREE,
        evicted_from_unused: 0,
        skip_pass: 0,
    };
}

/// Generation-aware token identifying a single eviction pass across [`VramLruHeader::begin_eviction_pass`],
/// [`VramLruHeader::pick_victim_for_pass`], and [`VramLruHeader::abort_eviction_for_pass`].
///
/// Carrying `generation` prevents an in-flight pre-wrap reservation from pass `u32::MAX` from writing its stale
/// skip tag into the post-wrap generation (`1..`) if aborted after a subsequent pass wraps the 32-bit counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvictionPass {
    /// Non-zero pass identifier within `generation` (`0` in [`Self::NONE`] disables pass-scoped skipping).
    pub id: u32,
    /// Monotonic wrap epoch incremented whenever `next_evict_pass` wraps from `u32::MAX` back to `1` or on reset.
    pub generation: u64,
}

impl EvictionPass {
    /// Sentinel pass token that disables pass-scoped skip checks and skip tagging.
    pub const NONE: Self = Self {
        id: 0,
        generation: 0,
    };
}

/// Victim candidate popped by [`VramLruHeader::pick_victim`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramLruCandidate {
    pub slot: u32,
    pub chunk: VramChunk,
    pub owner: u64,
    pub block_start: u64,
    /// Monotonic non-zero reservation token uniquely identifying this eviction pick across slot and slab-ID reuse.
    pub reservation: u64,
    /// `true` if the chunk was on the `UNUSED` priority list (idle chunk with empty `gpu_resident`, zero CE copy).
    pub was_unused: bool,
}

/// Pure, O(1)-initialized doubly-linked LRU eviction tracker for in-use 2 MiB VRAM chunks (`uvm_pmm_gpu.c:1396-1565`).
///
/// Maintains two evictable priority lists mirroring stock `UVM_PMM_ALLOC_LIST_UNUSED` (checked first — idle chunks
/// whose pages already migrated to CPU, requiring zero CE copy) and `UVM_PMM_ALLOC_LIST_USED` (coldest at head,
/// hottest/MRU at tail). Pinned (`pin_count > 0`), mid-eviction (`InEviction`), and quarantined (`invalid`) chunks are
/// never linked on either evictable list and can never be picked by [`Self::pick_victim`].
///
/// Protected in the kernel by the strict leaf spinlock [`super::lock_order::Lock::VramPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VramLruHeader {
    unused_head: u32,
    unused_tail: u32,
    used_head: u32,
    used_tail: u32,
    free_head: u32,
    next_fresh: u32,
    active_count: u32,
    pinned_count: u32,
    in_eviction_count: u32,
    quarantined_count: u32,
    next_evict_pass: u32,
    evict_pass_gen: u64,
    next_reservation: u64,
    invalid: bool,
}

impl Default for VramLruHeader {
    fn default() -> Self {
        Self::new()
    }
}

impl VramLruHeader {
    pub const fn new() -> Self {
        Self {
            unused_head: VRAM_LRU_NONE,
            unused_tail: VRAM_LRU_NONE,
            used_head: VRAM_LRU_NONE,
            used_tail: VRAM_LRU_NONE,
            free_head: VRAM_LRU_NONE,
            next_fresh: 0,
            active_count: 0,
            pinned_count: 0,
            in_eviction_count: 0,
            quarantined_count: 0,
            next_evict_pass: 0,
            evict_pass_gen: 0,
            next_reservation: 0,
            invalid: false,
        }
    }

    /// O(1) in-place reset for a fresh GSP session (does not require sweeping the backing slice).
    /// Preserves `next_reservation` and advances `evict_pass_gen` monotonically so stale reservation or pass tokens
    /// can never alias across resets.
    pub fn init_in_place(&mut self) {
        self.unused_head = VRAM_LRU_NONE;
        self.unused_tail = VRAM_LRU_NONE;
        self.used_head = VRAM_LRU_NONE;
        self.used_tail = VRAM_LRU_NONE;
        self.free_head = VRAM_LRU_NONE;
        self.next_fresh = 0;
        self.active_count = 0;
        self.pinned_count = 0;
        self.in_eviction_count = 0;
        self.quarantined_count = 0;
        self.next_evict_pass = 0;
        self.evict_pass_gen = self.evict_pass_gen.wrapping_add(1);
        self.invalid = false;
    }

    pub const fn active_count(&self) -> u32 {
        self.active_count
    }

    pub const fn pinned_count(&self) -> u32 {
        self.pinned_count
    }

    pub const fn in_eviction_count(&self) -> u32 {
        self.in_eviction_count
    }

    pub const fn quarantined_count(&self) -> u32 {
        self.quarantined_count
    }

    pub const fn is_invalid(&self) -> bool {
        self.invalid
    }

    /// Number of immediately evictable chunks (active minus pinned minus currently in-eviction).
    pub const fn evictable_count(&self) -> u32 {
        if self.invalid {
            return 0;
        }
        self.active_count
            .saturating_sub(self.pinned_count)
            .saturating_sub(self.in_eviction_count)
    }

    /// True if no chunk is currently evictable, yet active chunks are transiently pinned or in-flight
    /// (stock `uvm_pmm_gpu.c:1552-1559`: `NV_ERR_MORE_PROCESSING_REQUIRED`).
    pub const fn has_transient_busy(&self) -> bool {
        !self.invalid && (self.pinned_count > 0 || self.in_eviction_count > 0)
    }

    fn alloc_slot(&mut self, entries: &mut [VramLruEntry]) -> Option<u32> {
        if self.free_head != VRAM_LRU_NONE {
            let slot = self.free_head;
            if (slot as usize) < entries.len() {
                self.free_head = entries[slot as usize].next;
                return Some(slot);
            }
            self.free_head = VRAM_LRU_NONE;
        }
        let cap = entries.len().min(u32::MAX as usize - 1) as u32;
        if self.next_fresh < cap {
            let slot = self.next_fresh;
            self.next_fresh += 1;
            return Some(slot);
        }
        None
    }

    fn free_slot(&mut self, entries: &mut [VramLruEntry], slot: u32) {
        let idx = slot as usize;
        if idx >= entries.len() {
            return;
        }
        entries[idx] = VramLruEntry::EMPTY;
        entries[idx].next = self.free_head;
        self.free_head = slot;
    }

    fn list_link_tail(&mut self, entries: &mut [VramLruEntry], slot: u32, unused: bool) {
        let (head, tail) = if unused {
            (&mut self.unused_head, &mut self.unused_tail)
        } else {
            (&mut self.used_head, &mut self.used_tail)
        };
        let idx = slot as usize;
        entries[idx].prev = *tail;
        entries[idx].next = VRAM_LRU_NONE;
        if *tail != VRAM_LRU_NONE {
            entries[*tail as usize].next = slot;
        } else {
            *head = slot;
        }
        *tail = slot;
    }

    fn list_link_head(&mut self, entries: &mut [VramLruEntry], slot: u32, unused: bool) {
        let (head, tail) = if unused {
            (&mut self.unused_head, &mut self.unused_tail)
        } else {
            (&mut self.used_head, &mut self.used_tail)
        };
        let idx = slot as usize;
        entries[idx].prev = VRAM_LRU_NONE;
        entries[idx].next = *head;
        if *head != VRAM_LRU_NONE {
            entries[*head as usize].prev = slot;
        } else {
            *tail = slot;
        }
        *head = slot;
    }

    fn list_unlink(&mut self, entries: &mut [VramLruEntry], slot: u32, unused: bool) {
        let (head, tail) = if unused {
            (&mut self.unused_head, &mut self.unused_tail)
        } else {
            (&mut self.used_head, &mut self.used_tail)
        };
        let idx = slot as usize;
        let prev = entries[idx].prev;
        let next = entries[idx].next;
        if prev != VRAM_LRU_NONE {
            entries[prev as usize].next = next;
        } else if *head == slot {
            *head = next;
        }
        if next != VRAM_LRU_NONE {
            entries[next as usize].prev = prev;
        } else if *tail == slot {
            *tail = prev;
        }
        entries[idx].prev = VRAM_LRU_NONE;
        entries[idx].next = VRAM_LRU_NONE;
    }

    fn is_linked(&self, entries: &[VramLruEntry], slot: u32, unused: bool) -> bool {
        let head = if unused {
            self.unused_head
        } else {
            self.used_head
        };
        let idx = slot as usize;
        entries[idx].prev != VRAM_LRU_NONE || entries[idx].next != VRAM_LRU_NONE || head == slot
    }

    /// Registers a newly attached in-use VRAM chunk for `(owner, block_start)`.
    /// When `pinned == true`, the entry starts unlinked (protected while migration is in flight) until [`Self::unpin`].
    pub fn register(
        &mut self,
        entries: &mut [VramLruEntry],
        chunk: VramChunk,
        owner: u64,
        block_start: u64,
        pinned: bool,
    ) -> Option<u32> {
        if self.invalid {
            return None;
        }
        let slot = self.alloc_slot(entries)?;
        let idx = slot as usize;
        entries[idx] = VramLruEntry {
            chunk,
            owner,
            block_start,
            reservation: 0,
            prev: VRAM_LRU_NONE,
            next: VRAM_LRU_NONE,
            pin_count: u16::from(pinned),
            state: LRU_STATE_USED,
            evicted_from_unused: 0,
            skip_pass: 0,
        };
        self.active_count = self.active_count.saturating_add(1);
        if pinned {
            self.pinned_count = self.pinned_count.saturating_add(1);
        } else {
            self.list_link_tail(entries, slot, false);
        }
        Some(slot)
    }

    /// Pins an active entry so it cannot be picked for eviction while its block is actively faulting/migrating.
    pub fn pin(&mut self, entries: &mut [VramLruEntry], slot: u32, expected_slab_id: u32) -> bool {
        let idx = slot as usize;
        if self.invalid || idx >= entries.len() || slot >= self.next_fresh {
            return false;
        }
        let st = entries[idx].state;
        if (st != LRU_STATE_USED && st != LRU_STATE_UNUSED)
            || entries[idx].chunk.slab_id != expected_slab_id
        {
            return false;
        }
        if entries[idx].pin_count == 0 {
            let was_unused = st == LRU_STATE_UNUSED;
            if self.is_linked(entries, slot, was_unused) {
                self.list_unlink(entries, slot, was_unused);
            }
            self.pinned_count = self.pinned_count.saturating_add(1);
        }
        entries[idx].pin_count = entries[idx].pin_count.saturating_add(1);
        true
    }

    /// Releases one pin on an active entry. When `pin_count` drops to `0`, links the entry at the MRU tail of the
    /// `USED` list (or the `UNUSED` priority list when `mark_unused` is true, stock `uvm_pmm_gpu_mark_root_chunk_unused`).
    pub fn unpin(
        &mut self,
        entries: &mut [VramLruEntry],
        slot: u32,
        expected_slab_id: u32,
        mark_unused: bool,
    ) -> bool {
        let idx = slot as usize;
        if idx >= entries.len() || slot >= self.next_fresh {
            return false;
        }
        let st = entries[idx].state;
        if (st != LRU_STATE_USED && st != LRU_STATE_UNUSED)
            || entries[idx].chunk.slab_id != expected_slab_id
            || entries[idx].pin_count == 0
        {
            return false;
        }
        entries[idx].pin_count -= 1;
        if entries[idx].pin_count == 0 {
            self.pinned_count = self.pinned_count.saturating_sub(1);
            if !self.invalid {
                entries[idx].state = if mark_unused {
                    LRU_STATE_UNUSED
                } else {
                    LRU_STATE_USED
                };
                self.list_link_tail(entries, slot, mark_unused);
            }
        }
        true
    }

    /// Promotes an active entry to MRU (`USED` list tail; stock `uvm_pmm_gpu_mark_root_chunk_used`,
    /// `uvm_pmm_gpu.c:1452-1455`).
    pub fn touch(
        &mut self,
        entries: &mut [VramLruEntry],
        slot: u32,
        expected_slab_id: u32,
    ) -> bool {
        let idx = slot as usize;
        if self.invalid || idx >= entries.len() || slot >= self.next_fresh {
            return false;
        }
        let st = entries[idx].state;
        if (st != LRU_STATE_USED && st != LRU_STATE_UNUSED)
            || entries[idx].chunk.slab_id != expected_slab_id
        {
            return false;
        }
        if entries[idx].pin_count > 0 {
            entries[idx].state = LRU_STATE_USED;
            return true;
        }
        let was_unused = st == LRU_STATE_UNUSED;
        if self.is_linked(entries, slot, was_unused) {
            self.list_unlink(entries, slot, was_unused);
        }
        entries[idx].state = LRU_STATE_USED;
        self.list_link_tail(entries, slot, false);
        true
    }

    /// Moves an active entry with no remaining `gpu_resident` pages onto the `UNUSED` priority list so eviction
    /// reclaims idle VRAM chunks first with zero CE copy (`uvm_pmm_gpu_mark_root_chunk_unused`, `uvm_pmm_gpu.c:1457`).
    pub fn mark_unused(
        &mut self,
        entries: &mut [VramLruEntry],
        slot: u32,
        expected_slab_id: u32,
    ) -> bool {
        let idx = slot as usize;
        if self.invalid || idx >= entries.len() || slot >= self.next_fresh {
            return false;
        }
        let st = entries[idx].state;
        if (st != LRU_STATE_USED && st != LRU_STATE_UNUSED)
            || entries[idx].chunk.slab_id != expected_slab_id
        {
            return false;
        }
        if entries[idx].pin_count > 0 {
            entries[idx].state = LRU_STATE_UNUSED;
            return true;
        }
        let was_unused = st == LRU_STATE_UNUSED;
        if self.is_linked(entries, slot, was_unused) {
            self.list_unlink(entries, slot, was_unused);
        }
        entries[idx].state = LRU_STATE_UNUSED;
        self.list_link_tail(entries, slot, true);
        true
    }

    #[cfg(test)]
    pub(crate) fn set_next_evict_pass_for_test(&mut self, next: u32) {
        self.next_evict_pass = next;
    }

    /// Starts a new eviction pass and returns its generation-aware pass token for O(1) per-candidate
    /// contended-victim skip checks across [`Self::pick_victim_for_pass`] and [`Self::abort_eviction_for_pass`].
    pub fn begin_eviction_pass(&mut self, entries: &mut [VramLruEntry]) -> EvictionPass {
        if self.next_evict_pass == u32::MAX {
            let limit = (self.next_fresh as usize).min(entries.len());
            let mut i = 0usize;
            while i < limit {
                entries[i].skip_pass = 0;
                i += 1;
            }
            self.evict_pass_gen = self.evict_pass_gen.wrapping_add(1);
            self.next_evict_pass = 0;
        }
        self.next_evict_pass += 1;
        EvictionPass {
            id: self.next_evict_pass,
            generation: self.evict_pass_gen,
        }
    }

    /// Returns `true` iff `pass` is a live non-zero pass token belonging to the current wrap epoch
    /// (`pass.id != 0 && pass.generation == evict_pass_gen && pass.id <= next_evict_pass`).
    pub const fn is_pass_current(&self, pass: EvictionPass) -> bool {
        pass.id != 0 && pass.generation == self.evict_pass_gen && pass.id <= self.next_evict_pass
    }

    /// Picks the coldest evictable chunk for `gpu_id` (checking `UNUSED` before `USED`), skipping `exclude` and
    /// any entry marked contended in the current wrap epoch at or after `pass.id` (`e.skip_pass >= pass.id` when
    /// `pass.id != 0`) in O(1) per candidate, unlinks it, and transitions it to `InEviction`
    /// (`uvm_pmm_gpu.c:1417-1537`).
    ///
    /// Non-zero pass tokens that are stale (from an earlier wrap epoch or pre-reset session) or out of range
    /// (`!self.is_pass_current(pass)`) are rejected with `None` before scanning so retry callers restart cleanly
    /// with a fresh [`Self::begin_eviction_pass`] instead of looping on untagged contended entries; pass
    /// [`EvictionPass::NONE`] (`pass.id == 0`) for unscoped single-attempt picks.
    ///
    /// Guarantees a pass encountering multiple contended `UNUSED` victims progresses cleanly into `USED` chunks
    /// without allocating or scanning an exclusion list and while preserving `UNUSED` entries for later passes.
    /// Each per-candidate tag check is O(1); because each pick restarts from the `UNUSED` then `USED` list heads,
    /// repeated picks stay O(1) while untried candidates remain at the head (e.g. under `move_to_tail = true`),
    /// and scan previously tagged entries when crossing an exhausted `UNUSED` list or after `move_to_tail = false`
    /// head restores.
    pub fn pick_victim_for_pass(
        &mut self,
        entries: &mut [VramLruEntry],
        gpu_id: u32,
        exclude: Option<(u64, u64)>,
        pass: EvictionPass,
    ) -> Option<VramLruCandidate> {
        if self.invalid {
            return None;
        }
        let check_skip = if pass.id == 0 {
            false
        } else if self.is_pass_current(pass) {
            true
        } else {
            return None;
        };
        for unused in [true, false] {
            let mut cur = if unused {
                self.unused_head
            } else {
                self.used_head
            };
            while cur != VRAM_LRU_NONE && (cur as usize) < entries.len() {
                let e = entries[cur as usize];
                let next = e.next;
                if check_skip && e.skip_pass >= pass.id {
                    cur = next;
                    continue;
                }
                if e.chunk.gpu_id == gpu_id && exclude != Some((e.owner, e.block_start)) {
                    self.list_unlink(entries, cur, unused);
                    let mut reservation = self.next_reservation.wrapping_add(1);
                    if reservation == 0 {
                        reservation = 1;
                    }
                    self.next_reservation = reservation;
                    entries[cur as usize].state = LRU_STATE_IN_EVICTION;
                    entries[cur as usize].reservation = reservation;
                    entries[cur as usize].evicted_from_unused = u8::from(unused);
                    self.in_eviction_count = self.in_eviction_count.saturating_add(1);
                    return Some(VramLruCandidate {
                        slot: cur,
                        chunk: e.chunk,
                        owner: e.owner,
                        block_start: e.block_start,
                        reservation,
                        was_unused: unused,
                    });
                }
                cur = next;
            }
        }
        None
    }

    /// Convenience wrapper over [`Self::pick_victim_for_pass`] for single-attempt picks ([`EvictionPass::NONE`]).
    pub fn pick_victim(
        &mut self,
        entries: &mut [VramLruEntry],
        gpu_id: u32,
        exclude: Option<(u64, u64)>,
    ) -> Option<VramLruCandidate> {
        self.pick_victim_for_pass(entries, gpu_id, exclude, EvictionPass::NONE)
    }

    /// Completes a successful eviction after the victim block has detached its `vram_chunk`: validates `(slot,
    /// expected_slab_id, reservation)` and frees the LRU slot.
    ///
    /// If the pool became `invalid` after victim selection, transitions the entry to `LRU_STATE_QUARANTINED` (without
    /// freeing the slot), accounts for it in `quarantined_count`, and returns `false` so the caller does not hand off
    /// or recycle the invalidated chunk.
    pub fn finish_eviction_reclaimed(
        &mut self,
        entries: &mut [VramLruEntry],
        slot: u32,
        expected_slab_id: u32,
        reservation: u64,
    ) -> bool {
        let idx = slot as usize;
        if idx >= entries.len() || slot >= self.next_fresh || reservation == 0 {
            return false;
        }
        if entries[idx].state != LRU_STATE_IN_EVICTION
            || entries[idx].chunk.slab_id != expected_slab_id
            || entries[idx].reservation != reservation
        {
            return false;
        }
        self.in_eviction_count = self.in_eviction_count.saturating_sub(1);
        self.active_count = self.active_count.saturating_sub(1);
        if self.invalid {
            entries[idx].state = LRU_STATE_QUARANTINED;
            entries[idx].reservation = 0;
            entries[idx].evicted_from_unused = 0;
            self.quarantined_count = self.quarantined_count.saturating_add(1);
            return false;
        }
        self.free_slot(entries, slot);
        true
    }

    /// Aborts an in-flight eviction (e.g. victim `BlockGuard::try_lock` contended or CPU alloc failed), validating
    /// `(slot, expected_slab_id, reservation)`, restoring the entry to its original list class (`UNUSED` or `USED`)
    /// at tail or head, and when `pass` belongs to the current wrap epoch (`pass.id != 0`,
    /// `pass.generation == evict_pass_gen`, `pass.id <= next_evict_pass`), tagging `skip_pass` so
    /// [`Self::pick_victim_for_pass`] skips this entry in O(1) for the rest of `pass` while keeping it in its
    /// original class for later passes. An abort with a valid reservation from an earlier wrap epoch still restores
    /// the victim without writing a stale skip tag into the current generation. If the pool became `invalid`
    /// concurrently, transitions the entry to `Quarantined`.
    pub fn abort_eviction_for_pass(
        &mut self,
        entries: &mut [VramLruEntry],
        slot: u32,
        expected_slab_id: u32,
        reservation: u64,
        move_to_tail: bool,
        pass: EvictionPass,
    ) -> bool {
        let idx = slot as usize;
        if idx >= entries.len() || slot >= self.next_fresh || reservation == 0 {
            return false;
        }
        if entries[idx].state != LRU_STATE_IN_EVICTION
            || entries[idx].chunk.slab_id != expected_slab_id
            || entries[idx].reservation != reservation
        {
            return false;
        }
        let restore_unused = entries[idx].evicted_from_unused != 0;
        entries[idx].reservation = 0;
        entries[idx].evicted_from_unused = 0;
        if self.is_pass_current(pass) && pass.id > entries[idx].skip_pass {
            entries[idx].skip_pass = pass.id;
        }
        self.in_eviction_count = self.in_eviction_count.saturating_sub(1);
        if self.invalid {
            entries[idx].state = LRU_STATE_QUARANTINED;
            self.active_count = self.active_count.saturating_sub(1);
            self.quarantined_count = self.quarantined_count.saturating_add(1);
            return true;
        }
        entries[idx].state = if restore_unused {
            LRU_STATE_UNUSED
        } else {
            LRU_STATE_USED
        };
        if entries[idx].pin_count == 0 {
            if move_to_tail {
                self.list_link_tail(entries, slot, restore_unused);
            } else {
                self.list_link_head(entries, slot, restore_unused);
            }
        }
        true
    }

    /// Convenience wrapper over [`Self::abort_eviction_for_pass`] without a pass skip tag ([`EvictionPass::NONE`]).
    pub fn abort_eviction(
        &mut self,
        entries: &mut [VramLruEntry],
        slot: u32,
        expected_slab_id: u32,
        reservation: u64,
        move_to_tail: bool,
    ) -> bool {
        self.abort_eviction_for_pass(
            entries,
            slot,
            expected_slab_id,
            reservation,
            move_to_tail,
            EvictionPass::NONE,
        )
    }

    /// Removes a block's chunk from the LRU tracker on teardown, `UVM_MIGRATE(CPU)`, or quarantine.
    /// Safely handles active (used/unused), pinned, and concurrently `InEviction` slots via `expected_slab_id`.
    pub fn unregister(
        &mut self,
        entries: &mut [VramLruEntry],
        slot: u32,
        expected_slab_id: u32,
        quarantine: bool,
    ) -> bool {
        let idx = slot as usize;
        if idx >= entries.len() || slot >= self.next_fresh {
            return false;
        }
        let st = entries[idx].state;
        if st == LRU_STATE_FREE
            || st == LRU_STATE_QUARANTINED
            || entries[idx].chunk.slab_id != expected_slab_id
        {
            return false;
        }
        match st {
            LRU_STATE_USED | LRU_STATE_UNUSED => {
                let was_unused = st == LRU_STATE_UNUSED;
                if entries[idx].pin_count > 0 {
                    self.pinned_count = self.pinned_count.saturating_sub(1);
                } else if self.is_linked(entries, slot, was_unused) {
                    self.list_unlink(entries, slot, was_unused);
                }
                self.active_count = self.active_count.saturating_sub(1);
            }
            LRU_STATE_IN_EVICTION => {
                self.in_eviction_count = self.in_eviction_count.saturating_sub(1);
                self.active_count = self.active_count.saturating_sub(1);
            }
            _ => return false,
        }
        if quarantine || self.invalid {
            self.quarantined_count = self.quarantined_count.saturating_add(1);
        }
        self.free_slot(entries, slot);
        true
    }

    /// Permanently disables eviction when `UvmCh` becomes `Invalid` (invariant I4): clears both evictable lists so
    /// [`Self::pick_victim`] always returns `None` and no chunk touched by a dead channel can ever be evicted or reused.
    pub fn invalidate_all(&mut self) {
        self.invalid = true;
        self.unused_head = VRAM_LRU_NONE;
        self.unused_tail = VRAM_LRU_NONE;
        self.used_head = VRAM_LRU_NONE;
        self.used_tail = VRAM_LRU_NONE;
    }

    /// Structural consistency check for unit and fuzz testing: verifies doubly-linked list symmetry, counts, and no
    /// pinned/in-eviction/free entries appear on any evictable list.
    pub fn check_invariants(&self, entries: &[VramLruEntry]) -> bool {
        let mut active = 0u32;
        let mut pinned = 0u32;
        let mut in_evict = 0u32;
        let limit = (self.next_fresh as usize).min(entries.len());
        for e in &entries[..limit] {
            match e.state {
                LRU_STATE_USED | LRU_STATE_UNUSED => {
                    active += 1;
                    if e.pin_count > 0 {
                        pinned += 1;
                    }
                }
                LRU_STATE_IN_EVICTION => {
                    active += 1;
                    in_evict += 1;
                }
                LRU_STATE_FREE | LRU_STATE_QUARANTINED => {}
                _ => return false,
            }
        }
        if active != self.active_count
            || pinned != self.pinned_count
            || in_evict != self.in_eviction_count
        {
            return false;
        }
        if self.invalid {
            return self.unused_head == VRAM_LRU_NONE
                && self.unused_tail == VRAM_LRU_NONE
                && self.used_head == VRAM_LRU_NONE
                && self.used_tail == VRAM_LRU_NONE;
        }
        let mut linked_total = 0u32;
        for (unused, head, tail) in [
            (true, self.unused_head, self.unused_tail),
            (false, self.used_head, self.used_tail),
        ] {
            let expected_state = if unused {
                LRU_STATE_UNUSED
            } else {
                LRU_STATE_USED
            };
            if (head == VRAM_LRU_NONE) != (tail == VRAM_LRU_NONE) {
                return false;
            }
            let mut prev = VRAM_LRU_NONE;
            let mut cur = head;
            let mut steps = 0usize;
            while cur != VRAM_LRU_NONE {
                if (cur as usize) >= limit || steps > limit {
                    return false;
                }
                let e = entries[cur as usize];
                if e.state != expected_state || e.pin_count != 0 || e.prev != prev {
                    return false;
                }
                prev = cur;
                cur = e.next;
                linked_total += 1;
                steps += 1;
            }
            if prev != tail {
                return false;
            }
        }
        linked_total == self.evictable_count()
    }
}

/// Self-contained fixed-capacity [`VramLruHeader`] wrapper for offline unit and fuzz tests.
#[derive(Clone, Debug)]
pub struct VramLru<const CAP: usize> {
    pub hdr: VramLruHeader,
    pub entries: [VramLruEntry; CAP],
}

impl<const CAP: usize> Default for VramLru<CAP> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const CAP: usize> VramLru<CAP> {
    pub const fn new() -> Self {
        Self {
            hdr: VramLruHeader::new(),
            entries: [VramLruEntry::EMPTY; CAP],
        }
    }

    pub fn register(
        &mut self,
        chunk: VramChunk,
        owner: u64,
        block_start: u64,
        pinned: bool,
    ) -> Option<u32> {
        self.hdr
            .register(&mut self.entries, chunk, owner, block_start, pinned)
    }

    pub fn pin(&mut self, slot: u32, expected_slab_id: u32) -> bool {
        self.hdr.pin(&mut self.entries, slot, expected_slab_id)
    }

    pub fn unpin(&mut self, slot: u32, expected_slab_id: u32, mark_unused: bool) -> bool {
        self.hdr
            .unpin(&mut self.entries, slot, expected_slab_id, mark_unused)
    }

    pub fn touch(&mut self, slot: u32, expected_slab_id: u32) -> bool {
        self.hdr.touch(&mut self.entries, slot, expected_slab_id)
    }

    pub fn mark_unused(&mut self, slot: u32, expected_slab_id: u32) -> bool {
        self.hdr
            .mark_unused(&mut self.entries, slot, expected_slab_id)
    }

    pub fn begin_eviction_pass(&mut self) -> EvictionPass {
        self.hdr.begin_eviction_pass(&mut self.entries)
    }

    pub const fn is_pass_current(&self, pass: EvictionPass) -> bool {
        self.hdr.is_pass_current(pass)
    }

    pub fn pick_victim_for_pass(
        &mut self,
        gpu_id: u32,
        exclude: Option<(u64, u64)>,
        pass: EvictionPass,
    ) -> Option<VramLruCandidate> {
        self.hdr
            .pick_victim_for_pass(&mut self.entries, gpu_id, exclude, pass)
    }

    pub fn pick_victim(
        &mut self,
        gpu_id: u32,
        exclude: Option<(u64, u64)>,
    ) -> Option<VramLruCandidate> {
        self.hdr.pick_victim(&mut self.entries, gpu_id, exclude)
    }

    pub fn finish_eviction_reclaimed(
        &mut self,
        slot: u32,
        expected_slab_id: u32,
        reservation: u64,
    ) -> bool {
        self.hdr
            .finish_eviction_reclaimed(&mut self.entries, slot, expected_slab_id, reservation)
    }

    pub fn abort_eviction_for_pass(
        &mut self,
        slot: u32,
        expected_slab_id: u32,
        reservation: u64,
        move_to_tail: bool,
        pass: EvictionPass,
    ) -> bool {
        self.hdr.abort_eviction_for_pass(
            &mut self.entries,
            slot,
            expected_slab_id,
            reservation,
            move_to_tail,
            pass,
        )
    }

    pub fn abort_eviction(
        &mut self,
        slot: u32,
        expected_slab_id: u32,
        reservation: u64,
        move_to_tail: bool,
    ) -> bool {
        self.hdr.abort_eviction(
            &mut self.entries,
            slot,
            expected_slab_id,
            reservation,
            move_to_tail,
        )
    }

    pub fn unregister(&mut self, slot: u32, expected_slab_id: u32, quarantine: bool) -> bool {
        self.hdr
            .unregister(&mut self.entries, slot, expected_slab_id, quarantine)
    }

    pub fn invalidate_all(&mut self) {
        self.hdr.invalidate_all();
    }

    pub fn check_invariants(&self) -> bool {
        self.hdr.check_invariants(&self.entries)
    }
}

/// Inputs for [`plan_evict_block_to_cpu_into`] (managed plan S6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvictContext {
    /// Whether `UvmCh` is `Ready` (not `Invalid`). When `false`, eviction MUST NOT proceed (invariant I4).
    pub uvm_ch_valid: bool,
    /// `true` when the evicted chunk will be recycled directly to a waiting target block; `false` to release to RM.
    pub recycle: bool,
    /// `true` when the victim block and the target block belong to DIFFERENT owners (or when returning to a shared
    /// cross-owner pool): forces full 2 MiB CE `memset_8(0)` before reuse (zero cross-process VRAM leakage).
    pub cross_owner: bool,
}

/// Plans S6 eviction of a cold VRAM victim block to CPU without mapping CPU (`uvm_va_block_evict_chunks`,
/// `uvm_va_block.c:12982-13150`), strictly enforcing invariants I1–I4:
/// 1. `RevokeGpuVid` (`ACK_GLOBALLY | SYSMEMBAR`, clears VID PTEs in all trees of the victim owner — I2).
/// 2. `EnsureCpuChunk` (`account = false`, `zero_nowhere = false`, allocates CPU backing only if needed).
/// 3. `CeCopyToCpuAndWait` (`LOCAL_FB -> COHERENT_SYSMEM` memcopy of `gpu_resident & live` + sysmembar wait — I3).
/// 4. `UpdateResidencyCpu` (transitions evicted pages from VRAM to CPU).
/// 5. `RecycleOrReleaseVramChunk` (detaches `vram_chunk`; sets `scrub_full_chunk = recycle && cross_owner`).
///
/// Invariant I1: `masks.cpu_unmap` and `masks.cpu_insert` are ALWAYS empty (VRAM pages are never CPU-mapped, so
/// eviction never needs `mmap_lock` or `unmap_mapping_range`).
/// Idle-chunk fast path: if the block retains `vram_chunk` with empty `gpu_resident`, skips CPU alloc and CE copy!
pub fn plan_evict_block_to_cpu_into(
    block: &Block,
    live: &PageMask,
    state: &BlockResidency,
    ctx: &EvictContext,
    masks: &mut PlanMasks,
    plan: &mut MigrationPlan,
) {
    masks.clear_in_place();
    if state.lost_on_session_stop {
        plan.init_in_place(PlanOutcome::LostOnSessionStop);
        return;
    }
    if !ctx.uvm_ch_valid {
        plan.init_in_place(PlanOutcome::ChannelInvalid);
        return;
    }
    if state.unquiesced_session_fence {
        plan.init_in_place(PlanOutcome::BackingRetained);
        return;
    }
    let Some(chunk) = state.vram_chunk else {
        plan.init_in_place(PlanOutcome::NoOp);
        return;
    };

    let mut copy_count = 0u16;
    for w in 0..8 {
        let g = state.gpu_resident.words[w] & live.words[w];
        let gv = state.gpu_mapped_vid.words[w];
        masks.gpu_revoke.words[w] = gv;
        masks.copy_pages.words[w] = g;
        masks.residency_migrated.words[w] = g;
        copy_count += g.count_ones() as u16;
    }

    plan.init_in_place(PlanOutcome::Planned);

    // 1) RevokeGpuVid: clear VID PTEs in every victim tree + downgrade invalidate ACK_GLOBALLY|SYSMEMBAR + wait (I2).
    if let Some(region) = masks.gpu_revoke.bounds() {
        plan.push(PlanStep::RevokeGpuVid {
            region,
            ack_globally: true,
            sysmembar: true,
        });
    }

    // 2-4) EnsureCpuChunk -> CeCopyToCpuAndWait -> UpdateResidencyCpu (skipped on idle chunks with 0 VRAM pages).
    if copy_count != 0 {
        let order9 = if state.has_cpu_chunk {
            state.cpu_chunk_order9
        } else {
            lazy_chunk_order(block, live) == 9
        };
        if !state.has_cpu_chunk {
            plan.push(PlanStep::EnsureCpuChunk {
                allocate: true,
                zero_nowhere: false,
                account: false,
                order9,
            });
        }
        plan.push(PlanStep::CeCopyToCpuAndWait {
            copy_count,
            coalesce_contiguous: order9,
        });
        plan.push(PlanStep::UpdateResidencyCpu {
            fallback_from_pool_empty: false,
        });
    }

    // 5) RecycleOrReleaseVramChunk: detach VRAM chunk via `BlockResidency::apply_detach_vram_chunk` (which also
    //    clears any closed pages' leftover `gpu_resident` bits without copying them); cross-owner reuse mandates
    //    full 2 MiB CE scrub (zero leakage).
    plan.push(PlanStep::RecycleOrReleaseVramChunk {
        chunk,
        recycle: ctx.recycle,
        scrub_full_chunk: ctx.recycle && ctx.cross_owner,
    });
}

/// Convenience wrapper returning a [`MigrationPlan`] (<= 256 B) for S6 victim eviction.
pub fn plan_evict_block_to_cpu(
    block: &Block,
    live: &PageMask,
    state: &BlockResidency,
    ctx: &EvictContext,
    masks: &mut PlanMasks,
) -> MigrationPlan {
    let mut plan = MigrationPlan::empty(PlanOutcome::NoOp);
    plan_evict_block_to_cpu_into(block, live, state, ctx, masks, &mut plan);
    plan
}

/// Stock `uvm_perf_thrashing_threshold` default (`uvm_perf_thrashing.c:249`).
pub const THRASHING_THRESHOLD_DEFAULT: u8 = 3;
/// Stock `UVM_PERF_THRASHING_THRESHOLD_MAX` (`uvm_perf_thrashing.c:250`: 3-bit saturating counter).
pub const THRASHING_THRESHOLD_MAX: u8 = 7;
/// Stock `UVM_PERF_THRASHING_LAPSE_USEC_DEFAULT` in nanoseconds (`uvm_perf_thrashing.c:267`: 500 us).
pub const THRASHING_LAPSE_NS_STOCK_DEFAULT: u64 = 500_000;
/// S6 block-level lapse window in nanoseconds (50 ms, within stock's `[5 us, 500 ms]` range at `:270-271`, accommodating
/// discrete-PCIe 2 MiB CE copy + sync round trips without false positives on non-thrashing sequential workloads).
pub const THRASHING_LAPSE_NS_S6_DEFAULT: u64 = 50_000_000;
/// Stock `UVM_PERF_THRASHING_EPOCH_DEFAULT * 500 us` (`uvm_perf_thrashing.c:290`: 1.0 s).
pub const THRASHING_EPOCH_NS_DEFAULT: u64 = 1_000_000_000;
/// Stock `UVM_PERF_THRASHING_PIN_DEFAULT * 500 us` (`uvm_perf_thrashing.c:304`: 150 ms).
pub const THRASHING_PIN_NS_DEFAULT: u64 = 150_000_000;
/// Stock `UVM_PERF_THRASHING_MAX_RESETS_DEFAULT` (`uvm_perf_thrashing.c:314`).
pub const THRASHING_MAX_RESETS_DEFAULT: u8 = 4;

/// Tunables for stock-faithful thrashing detection & mitigation (`uvm_perf_thrashing.c:244-343`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThrashingConfig {
    pub enabled: bool,
    /// Consecutive cross-processor fault/migration events within `lapse_ns` before mitigating (`1..=7`, default 3).
    pub threshold: u8,
    /// Maximum interval (ns) between two cross-processor events on a block to count as thrashing.
    pub lapse_ns: u64,
    /// Quiet period (ns) after last thrashing event before resetting block state (up to `max_resets`).
    pub epoch_ns: u64,
    /// Duration (ns) a thrashing block stays pinned before speculative unpin (`0` = pinned until explicit migrate/reset).
    pub pin_ns: u64,
    /// Maximum epoch resets per block (`uvm_perf_thrashing.c:314`, default 4).
    pub max_resets: u8,
}

impl ThrashingConfig {
    /// Exact stock microsecond defaults (`uvm_perf_thrashing.c:244-316`).
    pub const STOCK_DEFAULT: Self = Self {
        enabled: true,
        threshold: THRASHING_THRESHOLD_DEFAULT,
        lapse_ns: THRASHING_LAPSE_NS_STOCK_DEFAULT,
        epoch_ns: THRASHING_EPOCH_NS_DEFAULT,
        pin_ns: THRASHING_PIN_NS_DEFAULT,
        max_resets: THRASHING_MAX_RESETS_DEFAULT,
    };

    /// Stage S6 (`uvm_managed=4`) defaults tuned for 2 MiB discrete-PCIe block migrations.
    pub const S6_DEFAULT: Self = Self {
        enabled: true,
        threshold: THRASHING_THRESHOLD_DEFAULT,
        lapse_ns: THRASHING_LAPSE_NS_S6_DEFAULT,
        epoch_ns: THRASHING_EPOCH_NS_DEFAULT,
        pin_ns: THRASHING_PIN_NS_DEFAULT,
        max_resets: THRASHING_MAX_RESETS_DEFAULT,
    };

    /// Validates out-of-range tunables back to stock defaults (`INIT_THRASHING_PARAMETER_*`, `uvm_perf_thrashing.c:355`).
    pub const fn validated(
        enabled: bool,
        threshold: u8,
        lapse_ns: u64,
        epoch_ns: u64,
        pin_ns: u64,
        max_resets: u8,
    ) -> Self {
        let threshold = if threshold >= 1 && threshold <= THRASHING_THRESHOLD_MAX {
            threshold
        } else {
            THRASHING_THRESHOLD_DEFAULT
        };
        let lapse_ns = if lapse_ns >= 5_000 && lapse_ns <= 500_000_000 {
            lapse_ns
        } else {
            THRASHING_LAPSE_NS_S6_DEFAULT
        };
        let epoch_ns = if epoch_ns > 0 {
            epoch_ns
        } else {
            THRASHING_EPOCH_NS_DEFAULT
        };
        Self {
            enabled,
            threshold,
            lapse_ns,
            epoch_ns,
            pin_ns,
            max_resets,
        }
    }
}

/// Per-block thrashing detection and mitigation state (`block_thrashing_info_t`, `uvm_perf_thrashing.c:91-120`).
///
/// Lives inside `S5Block` (heap-allocated per range, never built on the kernel stack) and is protected exclusively by
/// the block's mutex (`BlockGuard`). Tracks per-page cross-processor fault history (`page_last_event_ns`,
/// `page_last_proc`, `page_consecutive`, `page_procs`) within `lapse_ns` so disjoint-page accesses never trigger
/// false positives; pins on the common accessible residency (`ProcessorId::Cpu` on discrete PCIe) once a page hits
/// `threshold`, returns `ThrashingHint::MapRemote` to remote processors (GPU -> remote SYS_COH PTE) and
/// `ThrashingHint::Pin` to the pinned residency processor (CPU), and feeds `thrashing_pages` into
/// [`prefetch_get_hint_va_block`] so stock prefetch never prefetches thrashing pages (`uvm_perf_prefetch.c:448-449`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockThrashingState {
    pub last_event_ns: u64,
    pub last_thrashing_ns: u64,
    pub pin_deadline_ns: u64,
    pub last_processor: Option<ProcessorId>,
    pub pinned_residency: Option<ProcessorId>,
    pub thrashing_processors: ProcessorMask,
    pub consecutive_events: u8,
    pub reset_count: u8,
    pub pinned: bool,
    pub thrashing_pages: PageMask,
    pub pinned_pages: PageMask,
    page_last_event_ns: [u64; PAGES_PER_BLOCK],
    page_procs: [ProcessorMask; PAGES_PER_BLOCK],
    page_last_proc: [u16; PAGES_PER_BLOCK],
    page_consecutive: [u8; PAGES_PER_BLOCK],
}

impl Default for BlockThrashingState {
    fn default() -> Self {
        Self::empty()
    }
}

impl BlockThrashingState {
    pub const fn empty() -> Self {
        Self {
            last_event_ns: 0,
            last_thrashing_ns: 0,
            pin_deadline_ns: 0,
            last_processor: None,
            pinned_residency: None,
            thrashing_processors: ProcessorMask(0),
            consecutive_events: 0,
            reset_count: 0,
            pinned: false,
            thrashing_pages: PageMask::empty(),
            pinned_pages: PageMask::empty(),
            page_last_event_ns: [0; PAGES_PER_BLOCK],
            page_procs: [ProcessorMask(0); PAGES_PER_BLOCK],
            page_last_proc: [0; PAGES_PER_BLOCK],
            page_consecutive: [0; PAGES_PER_BLOCK],
        }
    }

    const fn encode_proc(p: ProcessorId) -> u16 {
        match p {
            ProcessorId::Cpu => 1,
            ProcessorId::Gpu(id) => 2 + id as u16,
        }
    }

    const fn decode_proc(code: u16) -> Option<ProcessorId> {
        if code == 1 {
            Some(ProcessorId::Cpu)
        } else if code >= 2 && code <= 2 + u8::MAX as u16 {
            Some(ProcessorId::Gpu((code - 2) as u8))
        } else {
            None
        }
    }

    fn clear_page_history(&mut self) {
        let mut i = 0usize;
        while i < PAGES_PER_BLOCK {
            self.page_last_event_ns[i] = 0;
            self.page_procs[i] = ProcessorMask(0);
            self.page_last_proc[i] = 0;
            self.page_consecutive[i] = 0;
            i += 1;
        }
        // Keep active pin exclusions while pinned; otherwise clear expired prefetch exclusions with history.
        if !self.pinned {
            self.thrashing_pages.clear_all_in_place();
        }
    }

    /// Zeroes all tracking fields in place without building a stack temporary.
    pub fn init_in_place(&mut self) {
        self.last_event_ns = 0;
        self.last_thrashing_ns = 0;
        self.pin_deadline_ns = 0;
        self.last_processor = None;
        self.pinned_residency = None;
        self.thrashing_processors = ProcessorMask(0);
        self.consecutive_events = 0;
        self.reset_count = 0;
        self.pinned = false;
        self.thrashing_pages.clear_all_in_place();
        self.pinned_pages.clear_all_in_place();
        self.clear_page_history();
    }

    /// Clears thrashing history (called on explicit user `UVM_MIGRATE` or policy updates, matching stock
    /// `thrashing_reset_pages_in_region`, `uvm_perf_thrashing.c:1303-1310`).
    pub fn reset(&mut self) {
        self.init_in_place();
    }

    pub const fn is_pinned(&self) -> bool {
        self.pinned
    }

    /// Returns `Some(&self.thrashing_pages)` when any page in this block is thrashing (for
    /// [`prefetch_get_hint_va_block`], matching `uvm_perf_thrashing_get_thrashing_pages`, `uvm_perf_thrashing.c:1854`).
    pub fn thrashing_pages_opt(&self) -> Option<&PageMask> {
        (!self.thrashing_pages.is_empty()).then_some(&self.thrashing_pages)
    }

    /// Chooses the common residency accessible by all thrashing processors on discrete PCIe
    /// (`get_hint_for_migration_thrashing` / `thrashing_processors_common_locations`, `uvm_perf_thrashing.c:1516-1619`).
    fn choose_pin_residency(
        thrashing_processors: ProcessorMask,
        requester: ProcessorId,
        preferred_location: Option<ProcessorId>,
    ) -> ProcessorId {
        let all_can_access = |target: ProcessorId| -> bool {
            let cpu_ok = !thrashing_processors.test(ProcessorId::Cpu)
                || pcie_accessible_from(target, ProcessorId::Cpu);
            if !cpu_ok {
                return false;
            }
            // Any GPU bit set in bits 1..64 requires `pcie_accessible_from(target, Gpu(id))`.
            let gpu_bits = thrashing_processors.0 >> 1;
            if gpu_bits == 0 {
                return true;
            }
            match target {
                ProcessorId::Cpu => true,
                ProcessorId::Gpu(id) => id < 63 && gpu_bits == (1u64 << id),
            }
        };
        if let Some(pref) = preferred_location
            && all_can_access(pref)
        {
            return pref;
        }
        // On discrete PCIe, CPU is the universal common location accessible from both CPU and every GPU.
        if all_can_access(ProcessorId::Cpu) {
            return ProcessorId::Cpu;
        }
        requester
    }

    /// Records a fault/migration event by `requester` on `pages` at monotonic timestamp `now_ns`, writes the exact
    /// subset of `pages` covered by the returned mitigation hint into `mitigated_pages`, and returns
    /// `(hint, newly_detected)`.
    ///
    /// - History (`last_event_ns`, `last_proc`, `consecutive_events`, `page_procs`) is tracked per page so disjoint
    ///   pages touched by different processors never false-trigger thrashing.
    /// - Only pages already present in `self.pinned_pages` (while pinned) receive an active pin's hint directly;
    ///   unrelated faulting pages still pass through per-page detection and enter `pinned_pages` / `thrashing_pages`
    ///   ONLY if they reach `cfg.threshold`.
    /// - Same-processor repeated faults do NOT advance a page's `consecutive_events`.
    /// - Cross-processor faults on the same page within `cfg.lapse_ns` increment that page's counter (saturating at 7).
    /// - Reaching `cfg.threshold` pins on the common accessible residency (`Cpu` on discrete PCIe) and returns
    ///   `ThrashingHint::MapRemote { residency: Cpu }` to remote requesters or `ThrashingHint::Pin { residency: Cpu }`
    ///   to local requesters, scoped strictly to `mitigated_pages`.
    /// - Pin expiry clears pin state, `thrashing_pages` prefetch exclusions, and detection counters so re-pinning
    ///   requires fresh cross-processor faults.
    /// - Explicit eviction (`UVM_MAKE_RESIDENT_CAUSE_EVICTION`) must NOT call this method (`uvm_perf_thrashing.c:1278`).
    pub fn record_fault_and_get_hint_into(
        &mut self,
        cfg: &ThrashingConfig,
        now_ns: u64,
        requester: ProcessorId,
        pages: &PageMask,
        preferred_location: Option<ProcessorId>,
        mitigated_pages: &mut PageMask,
    ) -> (ThrashingHint, bool) {
        mitigated_pages.clear_all_in_place();
        if !cfg.enabled || pages.is_empty() {
            return (ThrashingHint::None, false);
        }

        // 1) Speculative unpin after pin_ns deadline (uvm_perf_thrashing.c:300-309, 1874-1910):
        //    reset detection counts and stale prefetch exclusions along with pin state so same-processor traffic
        //    cannot immediately re-pin and expired pages no longer block prefetch.
        if self.pinned && cfg.pin_ns > 0 && now_ns >= self.pin_deadline_ns {
            self.pinned = false;
            self.pinned_residency = None;
            self.pin_deadline_ns = 0;
            self.pinned_pages.clear_all_in_place();
            self.last_event_ns = 0;
            self.last_processor = None;
            self.thrashing_processors = ProcessorMask(0);
            self.consecutive_events = 0;
            self.clear_page_history();
        }

        // 2) Epoch reset when block has been quiet for > epoch_ns and resets < max_resets (:1696-1724).
        if !self.pinned
            && self.last_thrashing_ns != 0
            && now_ns.saturating_sub(self.last_thrashing_ns) > cfg.epoch_ns
            && self.reset_count < cfg.max_resets
        {
            self.reset_count = self.reset_count.saturating_add(1);
            self.last_event_ns = 0;
            self.last_thrashing_ns = 0;
            self.last_processor = None;
            self.thrashing_processors = ProcessorMask(0);
            self.consecutive_events = 0;
            self.clear_page_history();
        }

        // 3) Partition `pages` into pages already covered by an active pin vs unpinned pages that must go through
        //    per-page detection (never pull unrelated faulting pages into an active pin!).
        let mut already_pinned = PageMask::empty();
        let mut any_already_pinned = false;
        let mut any_unpinned = false;
        if self.pinned && self.pinned_residency.is_some() {
            for w in 0..8 {
                let ap = pages.words[w] & self.pinned_pages.words[w];
                already_pinned.words[w] = ap;
                if ap != 0 {
                    any_already_pinned = true;
                }
                if (pages.words[w] & !ap) != 0 {
                    any_unpinned = true;
                }
            }
        } else {
            any_unpinned = true;
        }

        if any_already_pinned {
            self.last_thrashing_ns = now_ns;
            self.thrashing_processors = self.thrashing_processors.with(requester);
        }

        // 4) Track per-page cross-processor transitions within `lapse_ns` (:1341-1399) for unpinned pages only.
        let mut newly_thrashing = PageMask::empty();
        let mut triggered_procs = ProcessorMask(0);
        if any_unpinned {
            let req_code = Self::encode_proc(requester);
            let mut max_consecutive = 0u8;
            for page in 0..PAGES_PER_BLOCK {
                if !pages.test(page) || already_pinned.test(page) {
                    continue;
                }
                let prev_ns = self.page_last_event_ns[page];
                let prev_code = self.page_last_proc[page];
                if prev_ns != 0 {
                    let delta = now_ns.saturating_sub(prev_ns);
                    if prev_code != req_code {
                        if delta <= cfg.lapse_ns {
                            self.page_consecutive[page] = self.page_consecutive[page]
                                .saturating_add(1)
                                .min(THRASHING_THRESHOLD_MAX);
                            if let Some(prev) = Self::decode_proc(prev_code) {
                                self.page_procs[page] = self.page_procs[page].with(prev);
                            }
                            self.page_procs[page] = self.page_procs[page].with(requester);
                        } else {
                            self.page_consecutive[page] = 0;
                            self.page_procs[page] = ProcessorMask::default().with(requester);
                            self.thrashing_pages.clear(page);
                        }
                    } else if delta > cfg.lapse_ns {
                        self.page_consecutive[page] = 0;
                        self.page_procs[page] = ProcessorMask::default().with(requester);
                        self.thrashing_pages.clear(page);
                    }
                } else {
                    self.page_consecutive[page] = 0;
                    self.page_procs[page] = ProcessorMask::default().with(requester);
                }
                self.page_last_event_ns[page] = now_ns;
                self.page_last_proc[page] = req_code;
                let c = self.page_consecutive[page];
                if c > max_consecutive {
                    max_consecutive = c;
                }
                if c >= cfg.threshold {
                    newly_thrashing.set(page);
                    triggered_procs.0 |= self.page_procs[page].0;
                }
            }
            self.consecutive_events = max_consecutive;
        }

        self.last_event_ns = now_ns;
        self.last_processor = Some(requester);

        // 5) Threshold reached on at least one unpinned page -> engage or extend pinning / remote mapping mitigation.
        let newly_detected = !newly_thrashing.is_empty();
        if newly_detected {
            self.thrashing_processors.0 |= triggered_procs.0;
            let pin_res = Self::choose_pin_residency(
                self.thrashing_processors,
                requester,
                preferred_location,
            );
            self.pinned = true;
            self.pinned_residency = Some(pin_res);
            self.pin_deadline_ns = if cfg.pin_ns > 0 {
                let d = now_ns.saturating_add(cfg.pin_ns);
                if self.pin_deadline_ns > d {
                    self.pin_deadline_ns
                } else {
                    d
                }
            } else {
                0
            };
            self.last_thrashing_ns = now_ns;
            for w in 0..8 {
                self.thrashing_pages.words[w] |= newly_thrashing.words[w];
                self.pinned_pages.words[w] |= newly_thrashing.words[w];
            }
        }

        let mut any_mitigated = false;
        for w in 0..8 {
            let m = already_pinned.words[w] | newly_thrashing.words[w];
            mitigated_pages.words[w] = m;
            if m != 0 {
                any_mitigated = true;
            }
        }

        if any_mitigated && let Some(mut pin_res) = self.pinned_residency {
            if !newly_detected && requester != pin_res && !pcie_accessible_from(pin_res, requester)
            {
                pin_res = Self::choose_pin_residency(
                    self.thrashing_processors,
                    requester,
                    preferred_location,
                );
                self.pinned_residency = Some(pin_res);
            }
            let hint = if requester != pin_res && pcie_accessible_from(pin_res, requester) {
                ThrashingHint::MapRemote { residency: pin_res }
            } else {
                ThrashingHint::Pin { residency: pin_res }
            };
            return (hint, newly_detected);
        }

        (ThrashingHint::None, false)
    }

    /// Convenience wrapper over [`Self::record_fault_and_get_hint_into`] for uniform (e.g. single-page) fault masks.
    ///
    /// Returns a non-[`ThrashingHint::None`] mitigation hint only when every page in `pages` is covered by the active
    /// pin; for mixed fault masks containing both pinned and non-thrashing pages, callers should use
    /// [`Self::record_fault_and_get_hint_into`] to split `mitigated_pages` from unmitigated pages before applying it.
    pub fn record_fault_and_get_hint(
        &mut self,
        cfg: &ThrashingConfig,
        now_ns: u64,
        requester: ProcessorId,
        pages: &PageMask,
        preferred_location: Option<ProcessorId>,
    ) -> (ThrashingHint, bool) {
        let mut mitigated = PageMask::empty();
        let (hint, newly_detected) = self.record_fault_and_get_hint_into(
            cfg,
            now_ns,
            requester,
            pages,
            preferred_location,
            &mut mitigated,
        );
        let mut all_covered = true;
        for w in 0..8 {
            if mitigated.words[w] != pages.words[w] {
                all_covered = false;
                break;
            }
        }
        if all_covered {
            (hint, newly_detected)
        } else {
            (ThrashingHint::None, newly_detected)
        }
    }
}
