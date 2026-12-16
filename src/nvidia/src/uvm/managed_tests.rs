//! Tests of `managed`: block geometry against stock's formulas (uvm_va_range.c:118-134, 2026-2052), page masks,
//! and `block_select_processor_residency` branch by branch (uvm_va_block.c:11283-11446).
use super::managed::*;
use super::va_space::{ProcessorId, ReadDuplicationPolicy};

const MIB: u64 = 1 << 20;

fn geometry(start: u64, len: u64) -> RangeGeometry {
    RangeGeometry::new(start, start + len - 1).unwrap()
}

/// Stock's arithmetic, written out independently: `(ALIGN_UP(end) - ALIGN_DOWN(start)) / 2M`.
fn stock_num_blocks(start: u64, end: u64) -> u64 {
    let a = start & !(VA_BLOCK_SIZE - 1);
    let b = (end + VA_BLOCK_SIZE - 1) & !(VA_BLOCK_SIZE - 1);
    (b - a) / VA_BLOCK_SIZE
}

#[test]
fn block_geometry_matches_stock_formulas() {
    let cases = [
        (0x7f00_0000_0000u64, 16 * MIB),      // aligned, 8 full blocks
        (0x7f00_0010_0000, 16 * MIB),         // 1 MiB into a window: 9 blocks, both edges partial
        (0x7f00_0000_0000, 3 * MIB + 0x3000), // partial last block
        (0x7f00_001f_f000, 0x2000),           // two pages straddling a window boundary
        (0x7f00_0000_5000, 0x1000),           // one page
        (0x7f00_0000_0000, 2 * MIB),          // exactly one window
        (0x7f00_0000_1000, 2 * MIB - 0x2000), // inside one window, both edges trimmed
        (0x2_0000_0000, 256 * MIB),           // the bench's 256 MiB
    ];
    for (start, len) in cases {
        let g = geometry(start, len);
        let end = start + len - 1;
        assert_eq!(
            g.num_blocks() as u64,
            stock_num_blocks(start, end),
            "{start:#x}+{len:#x}"
        );
        let mut next = start;
        for i in 0..g.num_blocks() {
            let b = g.block(i).unwrap();
            // block_calc_start / block_calc_end
            let window = (start & !(VA_BLOCK_SIZE - 1)) + i as u64 * VA_BLOCK_SIZE;
            assert_eq!(b.start, start.max(window));
            assert_eq!(b.end, end.min(window + VA_BLOCK_SIZE - 1));
            assert_eq!(b.window(), window);
            // contiguous and covering
            assert_eq!(b.start, next);
            next = b.end + 1;
            assert_eq!(g.block_index(b.start), Some(i));
            assert_eq!(g.block_index(b.end), Some(i));
            assert_eq!(b.num_pages() as u64 * PAGE_SIZE, b.size());
            assert_eq!(b.is_full_window(), b.size() == VA_BLOCK_SIZE);
            assert_eq!(b.window_mask().weight() as usize, b.num_pages());
            assert_eq!(b.window_page(0) as u64, (b.start - window) / PAGE_SIZE);
        }
        assert_eq!(next, end + 1);
        assert!(g.block(g.num_blocks()).is_none());
        assert_eq!(g.block_index(start.wrapping_sub(1)), None);
        assert_eq!(g.block_index(end + 1), None);
    }
}

#[test]
fn block_page_index_and_regions() {
    let g = geometry(0x7f00_0010_0000, 4 * MIB);
    let b = g.block(0).unwrap();
    assert_eq!(b.start, 0x7f00_0010_0000);
    assert_eq!(b.end, 0x7f00_001f_ffff);
    assert_eq!(b.num_pages(), 256);
    assert_eq!(b.page_index(0x7f00_0010_0000), Some(0));
    assert_eq!(b.page_index(0x7f00_001f_f123), Some(255));
    assert_eq!(b.page_index(0x7f00_0020_0000), None);
    assert_eq!(b.page_address(3), 0x7f00_0010_3000);
    assert_eq!(b.window_page(0), 256);
    assert_eq!(b.region(), BlockRegion::new(0, 256));
    assert_eq!(
        b.region_from_start_end(0x7f00_0010_2000, 0x7f00_0010_4fff),
        Some(BlockRegion::new(2, 5))
    );
    assert_eq!(
        b.region_from_start_end(0x7f00_0000_0000, 0x7f00_0010_0fff),
        Some(BlockRegion::new(0, 1))
    );
    assert_eq!(
        b.region_from_start_end(0x7f00_0020_0000, 0x7f00_0030_0000),
        None
    );
    assert!(BlockRegion::new(0, 10).contains_region(BlockRegion::new(2, 10)));
    assert!(!BlockRegion::new(0, 10).contains_region(BlockRegion::new(2, 11)));
}

#[test]
fn page_mask_operations() {
    let mut m = PageMask::empty();
    assert!(m.is_empty());
    assert_eq!(m.bounds(), None);
    m.region_fill(BlockRegion::new(60, 70));
    assert_eq!(m.weight(), 10);
    assert!(m.test(60) && m.test(63) && m.test(64) && m.test(69));
    assert!(!m.test(59) && !m.test(70));
    assert_eq!(m.bounds(), Some(BlockRegion::new(60, 70)));
    m.clear(64);
    assert_eq!(m.weight(), 9);
    let full = PageMask::of_region(BlockRegion::new(0, PAGES_PER_BLOCK));
    assert!(full.is_full());
    assert_eq!(full.weight() as usize, PAGES_PER_BLOCK);
    assert_eq!(full.and_not(&m).weight() as usize, PAGES_PER_BLOCK - 9);
    assert_eq!(full.and(&m), m);
    m.region_clear(BlockRegion::new(0, PAGES_PER_BLOCK));
    assert!(m.is_empty());
    // out-of-range pages are ignored, as no block has them
    m.set(PAGES_PER_BLOCK);
    assert!(m.is_empty());
    assert!(!m.test(PAGES_PER_BLOCK));
}

#[test]
fn access_type_mask_highest_and_lowest() {
    let m = access_bit(AccessType::Read) | access_bit(AccessType::AtomicWeak);
    assert_eq!(access_mask_highest(m), Some(AccessType::AtomicWeak));
    assert_eq!(access_mask_lowest(m), Some(AccessType::Read));
    assert_eq!(
        access_mask_highest(access_bit(AccessType::Prefetch)),
        Some(AccessType::Prefetch)
    );
    assert_eq!(access_mask_highest(0), None);
    assert_eq!(access_mask_lowest(1 << 5), None);
}

const CPU: ProcessorId = ProcessorId::Cpu;
const GPU0: ProcessorId = ProcessorId::Gpu(0);
const GPU1: ProcessorId = ProcessorId::Gpu(1);

fn all_access(_: ProcessorId, _: ProcessorId) -> bool {
    true
}

fn no_access_to_gpu1(mem: ProcessorId, from: ProcessorId) -> bool {
    mem != GPU1 || from == GPU1
}

fn no_atomics(_: ProcessorId, _: ProcessorId) -> bool {
    false
}

fn nvlink_atomics(res: ProcessorId, p: ProcessorId) -> bool {
    matches!((res, p), (ProcessorId::Gpu(_), ProcessorId::Gpu(_)))
}

fn query<'a>(
    processor: ProcessorId,
    access: AccessType,
    resident: &'a [ProcessorId],
) -> ResidencyQuery<'a> {
    ResidencyQuery {
        processor,
        access_type_mask: access_bit(access),
        read_duplication: ReadDuplicationPolicy::Unset,
        preferred_location: None,
        accessed_by: ProcessorMask::default(),
        page_read_duplicated: false,
        thrashing_hint: ThrashingHint::None,
        operation: ServiceOperation::ReplayableFaults,
        force_sysmem: false,
        resident_closest_first: resident,
        accessible_from: &all_access,
        has_native_atomics: &no_atomics,
        map_remote_on_native_atomics_fault: false,
        remote_mm: false,
    }
}

#[test]
fn residency_force_sysmem_and_read_duplication() {
    let mut q = query(GPU0, AccessType::Write, &[CPU]);
    q.force_sysmem = true;
    assert_eq!(select_processor_residency(&q), (CPU, false));

    // read duplication enabled: a read duplicates to the faulting processor, a write moves there without it
    let mut q = query(GPU0, AccessType::Read, &[CPU]);
    q.read_duplication = ReadDuplicationPolicy::Enabled;
    assert_eq!(select_processor_residency(&q), (GPU0, true));
    q.access_type_mask = access_bit(AccessType::Prefetch);
    assert_eq!(select_processor_residency(&q), (GPU0, true));
    q.access_type_mask = access_bit(AccessType::Write) | access_bit(AccessType::Read);
    assert_eq!(select_processor_residency(&q), (GPU0, false));

    // an already read-duplicated page: duplicated again unless the policy is Disabled or the page is pinned
    let mut q = query(GPU0, AccessType::Read, &[CPU]);
    q.page_read_duplicated = true;
    assert_eq!(select_processor_residency(&q), (GPU0, true));
    q.read_duplication = ReadDuplicationPolicy::Disabled;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    q.read_duplication = ReadDuplicationPolicy::Unset;
    q.thrashing_hint = ThrashingHint::Pin { residency: CPU };
    assert_eq!(select_processor_residency(&q), (CPU, false));
}

#[test]
fn residency_preferred_location_and_pin() {
    // the faulting processor is the preferred location: always migrate there
    let mut q = query(GPU0, AccessType::Read, &[CPU]);
    q.preferred_location = Some(GPU0);
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    // a pin hint keeps the pinned residency
    let mut q = query(GPU0, AccessType::Write, &[CPU]);
    q.thrashing_hint = ThrashingHint::Pin { residency: CPU };
    assert_eq!(select_processor_residency(&q), (CPU, false));
    // throttle is not a pin
    q.thrashing_hint = ThrashingHint::Throttle;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
}

#[test]
fn residency_not_resident_anywhere() {
    // nowhere: the preferred location when the faulting processor can reach it, else the faulting processor
    let mut q = query(CPU, AccessType::Write, &[]);
    assert_eq!(select_processor_residency(&q), (CPU, false));
    q.preferred_location = Some(GPU0);
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    q.preferred_location = Some(GPU1);
    q.accessible_from = &no_access_to_gpu1;
    assert_eq!(select_processor_residency(&q), (CPU, false));
    // a GPU's first touch of an unpopulated page: the GPU
    let q = query(GPU0, AccessType::Write, &[]);
    assert_eq!(select_processor_residency(&q), (GPU0, false));
}

#[test]
fn residency_accessed_by_keeps_the_copy() {
    let mut q = query(GPU0, AccessType::Write, &[CPU]);
    q.accessed_by = ProcessorMask::default().with(GPU0);
    assert_eq!(select_processor_residency(&q), (CPU, false));
    // not for access counters
    q.operation = ServiceOperation::AccessCounters;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    // not when the copy is out of reach
    let mut q = query(GPU0, AccessType::Write, &[GPU1]);
    q.accessed_by = ProcessorMask::default().with(GPU0);
    q.accessible_from = &no_access_to_gpu1;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
}

#[test]
fn residency_remote_atomics() {
    let mut q = query(GPU0, AccessType::AtomicStrong, &[GPU1]);
    q.has_native_atomics = &nvlink_atomics;
    // the module parameter is off by default: migrate
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    q.map_remote_on_native_atomics_fault = true;
    assert_eq!(select_processor_residency(&q), (GPU1, false));
    // a mask with a non-atomic access does not count
    q.access_type_mask |= access_bit(AccessType::Write);
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    // never toward sysmem
    let mut q = query(GPU0, AccessType::AtomicStrong, &[CPU]);
    q.has_native_atomics = &all_access;
    q.map_remote_on_native_atomics_fault = true;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
}

#[test]
fn residency_preferred_elsewhere_and_remote_cpu_fault() {
    // resident on the CPU, preferred on GPU1, GPU0 faults: move to the preferred location
    let mut q = query(GPU0, AccessType::Read, &[CPU]);
    q.preferred_location = Some(GPU1);
    assert_eq!(select_processor_residency(&q), (GPU1, false));
    // already resident on the faulting processor: stays
    let mut q = query(GPU0, AccessType::Read, &[GPU0]);
    q.preferred_location = Some(GPU1);
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    // a CPU fault from another mm keeps a GPU copy in place
    let mut q = query(CPU, AccessType::Read, &[GPU0]);
    q.remote_mm = true;
    assert_eq!(select_processor_residency(&q), (GPU0, false));
    q.remote_mm = false;
    assert_eq!(select_processor_residency(&q), (CPU, false));
}

// ---- block-level PTE operations (S1) ----

use super::mmu_v2;
use super::va_space::Protection;
extern crate std;
use std::collections::{BTreeMap, BTreeSet};
use std::{vec, vec::Vec};

/// A model of the PDE0 slots of one GPU page tree: the low half (a 2 MiB PTE or 0), the attached 4 KiB table, and
/// tables a merge detached (reused by the next attach, as the kernel tree keeps them). It records every 4 KiB write
/// made while the slot's 2 MiB PTE is valid (H1), and checks that an attach from a 2 MiB PTE never changes any
/// page's translation between its two steps.
#[derive(Default)]
struct FakeTree {
    low: BTreeMap<u64, u64>,
    table: BTreeMap<u64, usize>,
    detached: BTreeMap<u64, usize>,
    tables: Vec<[u64; PAGES_PER_BLOCK]>,
    /// Windows whose 4 KiB table was detached via `clear_slot` and MUST observe a TLB invalidate
    /// before any 2 MiB PTE may be installed (`managed.rs:695-701`).
    pending_merge_inval: BTreeSet<u64>,
    invalidates: u64,
    /// attaches that may still allocate a new table; `None`: unlimited
    budget: Option<usize>,
    writes_under_2m: usize,
}

impl FakeTree {
    fn invalidate(&mut self) {
        self.pending_merge_inval.clear();
        self.invalidates += 1;
    }
    fn effective(&self, window: u64, page: usize) -> Option<u64> {
        let low = self.low.get(&window).copied().unwrap_or(0);
        let pte = if low & mmu_v2::PTE_VALID_TRUE != 0 {
            mmu_v2::split_2m_pte(low, page)
        } else if let Some(&t) = self.table.get(&window) {
            self.tables[t][page]
        } else {
            return None;
        };
        (pte & mmu_v2::PTE_VALID_TRUE != 0).then_some(pte)
    }
    fn snapshot(&self, window: u64) -> Vec<Option<u64>> {
        (0..PAGES_PER_BLOCK)
            .map(|p| self.effective(window, p))
            .collect()
    }
}

impl WindowTables for FakeTree {
    fn slot(&self, window: u64) -> SlotState {
        let low = self.low.get(&window).copied().unwrap_or(0);
        if low & mmu_v2::PTE_VALID_TRUE != 0 {
            SlotState::Pte2M(low)
        } else if self.table.contains_key(&window) {
            SlotState::Table
        } else {
            SlotState::Empty
        }
    }
    fn set_2m(&mut self, window: u64, pte: u64) -> Result<(), NoMemory> {
        assert!(
            !self.table.contains_key(&window),
            "a 2 MiB PTE written over an attached table"
        );
        assert!(
            !self.pending_merge_inval.contains(&window),
            "a 2 MiB PTE written after detaching a 4 KiB table without an intervening TLB invalidate"
        );
        self.low.insert(window, pte);
        Ok(())
    }
    fn clear_slot(&mut self, window: u64) {
        self.low.remove(&window);
        if let Some(t) = self.table.remove(&window) {
            self.detached.insert(window, t);
            self.pending_merge_inval.insert(window);
        }
    }
    fn attach_table(&mut self, window: u64, fill: &dyn Fn(usize) -> u64) -> Result<(), NoMemory> {
        assert!(!self.table.contains_key(&window));
        let before = self.snapshot(window);
        let t = match self.detached.remove(&window) {
            Some(t) => t,
            None => {
                if let Some(b) = self.budget.as_mut() {
                    if *b == 0 {
                        return Err(NoMemory);
                    }
                    *b -= 1;
                }
                self.tables.push([0; PAGES_PER_BLOCK]);
                self.tables.len() - 1
            }
        };
        for (p, e) in self.tables[t].iter_mut().enumerate() {
            *e = fill(p);
        }
        // step 1: the small PDE goes in while the 2 MiB PTE (if any) still decides the walk
        self.table.insert(window, t);
        let was_2m = self
            .low
            .get(&window)
            .is_some_and(|l| l & mmu_v2::PTE_VALID_TRUE != 0);
        if was_2m {
            assert_eq!(
                self.snapshot(window),
                before,
                "translations changed while splitting"
            );
        }
        // step 2: the 2 MiB PTE goes
        self.low.remove(&window);
        if was_2m {
            assert_eq!(
                self.snapshot(window),
                before,
                "a split changed a translation"
            );
        }
        Ok(())
    }
    fn read_4k(&self, window: u64, page: usize) -> u64 {
        self.table.get(&window).map_or(0, |&t| self.tables[t][page])
    }
    fn write_4k(&mut self, window: u64, page: usize, pte: u64) {
        if matches!(self.slot(window), SlotState::Pte2M(_)) {
            self.writes_under_2m += 1;
        }
        if let Some(&t) = self.table.get(&window) {
            self.tables[t][page] = pte;
        }
    }
}

const WIN: u64 = 0x7f00_0020_0000;

fn sys_pte(phys: u64) -> u64 {
    mmu_v2::make_pte_4k_kind(
        phys,
        false,
        Protection::ReadWriteAtomic,
        false,
        mmu_v2::PTE_KIND_PITCH,
    )
}

fn pte_2m() -> u64 {
    sys_pte(0x3_0000_0000)
}

fn pte_4k(page: usize) -> u64 {
    sys_pte(0x5_0000_0000 + page as u64 * 0x1000 * 3)
}

fn full() -> PageMask {
    PageMask::of_region(BlockRegion::new(0, PAGES_PER_BLOCK))
}

#[test]
fn split_2m_pte_matches_a_4k_pte_of_the_same_page() {
    // the 2 MiB PTE advanced to page p is exactly make_pte of the page's address, for every aperture and kind
    for &(phys, video, kind) in &[
        (0x3_0000_0000u64, false, mmu_v2::PTE_KIND_PITCH),
        (0x7fe0_0000, true, 0x06),
        (0x1_2000_0000, true, mmu_v2::PTE_KIND_GENERIC_16BX2),
    ] {
        let big = mmu_v2::make_pte_4k_kind(phys, video, Protection::ReadWrite, video, kind);
        for p in [0usize, 1, 255, 511] {
            let small = mmu_v2::make_pte_4k_kind(
                phys + p as u64 * 0x1000,
                video,
                Protection::ReadWrite,
                video,
                kind,
            );
            assert_eq!(mmu_v2::split_2m_pte(big, p), small);
        }
    }
}

#[test]
fn map_window_chooses_2m_only_for_a_full_window() {
    let mut t = FakeTree::default();
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped2M)
    );
    assert_eq!(t.slot(WIN), SlotState::Pte2M(pte_2m()));
    assert_eq!(
        translation(&t, WIN, 7),
        Some(mmu_v2::split_2m_pte(pte_2m(), 7))
    );
    // mapping it again is a no-op
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped2M)
    );
    assert!(t.tables.is_empty());

    // a partial window never gets a 2 MiB PTE, whatever the backing
    let mut t = FakeTree::default();
    let mask = PageMask::of_region(BlockRegion::new(10, 20));
    assert_eq!(
        map_window(&mut t, WIN, &mask, Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped4K)
    );
    for p in 0..PAGES_PER_BLOCK {
        assert_eq!(translation(&t, WIN, p), mask.test(p).then(|| pte_4k(p)));
    }
    // no 2 MiB backing: 4 KiB PTEs over the full window
    let mut t = FakeTree::default();
    assert_eq!(
        map_window(&mut t, WIN, &full(), None, &pte_4k),
        Ok(MapResult::Mapped4K)
    );
    assert_eq!(translation(&t, WIN, 511), Some(pte_4k(511)));
}

#[test]
fn a_4k_write_under_a_2m_pte_splits_it_first_h1() {
    let mut t = FakeTree::default();
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    // remap 3 pages with other PTEs: the 509 others keep the 2 MiB-equivalent translation (H1: before, the 4 KiB
    // table write zeroed the 2 MiB PTE and unmapped them)
    let mask = PageMask::of_region(BlockRegion::new(100, 103));
    assert_eq!(
        map_window(&mut t, WIN, &mask, None, &pte_4k),
        Ok(MapResult::Mapped4K)
    );
    assert_eq!(t.writes_under_2m, 0);
    for p in 0..PAGES_PER_BLOCK {
        let want = if mask.test(p) {
            pte_4k(p)
        } else {
            mmu_v2::split_2m_pte(pte_2m(), p)
        };
        assert_eq!(translation(&t, WIN, p), Some(want), "page {p}");
    }
}

#[test]
fn a_partial_unmap_of_a_2m_pte_keeps_the_rest_h2() {
    let mut t = FakeTree::default();
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    let mask = PageMask::of_region(BlockRegion::new(0, 256));
    assert_eq!(unmap_window(&mut t, WIN, &mask), UnmapResult::Unmapped);
    for p in 0..PAGES_PER_BLOCK {
        let want = (!mask.test(p)).then(|| mmu_v2::split_2m_pte(pte_2m(), p));
        assert_eq!(translation(&t, WIN, p), want, "page {p}");
    }
    // the rest goes too: nothing translates, and no 2 MiB PTE survived (H2: before, unmap_page_4k skipped it)
    unmap_window(&mut t, WIN, &full().and_not(&mask));
    assert!((0..PAGES_PER_BLOCK).all(|p| translation(&t, WIN, p).is_none()));
    // a full unmap of a 2 MiB PTE clears the slot without a table
    let mut t = FakeTree::default();
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    assert_eq!(unmap_window(&mut t, WIN, &full()), UnmapResult::Unmapped);
    assert_eq!(t.slot(WIN), SlotState::Empty);
    assert!(t.tables.is_empty());
}

#[test]
fn a_split_without_memory_clears_the_whole_window() {
    let mut t = FakeTree {
        budget: Some(0),
        ..FakeTree::default()
    };
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    let mask = PageMask::of_region(BlockRegion::new(5, 6));
    assert_eq!(unmap_window(&mut t, WIN, &mask), UnmapResult::OverUnmapped);
    assert!((0..PAGES_PER_BLOCK).all(|p| translation(&t, WIN, p).is_none()));
    // and a 4 KiB map that cannot split fails without touching the 2 MiB PTE
    let mut t = FakeTree {
        budget: Some(0),
        ..FakeTree::default()
    };
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    assert_eq!(map_window(&mut t, WIN, &mask, None, &pte_4k), Err(NoMemory));
    assert_eq!(t.slot(WIN), SlotState::Pte2M(pte_2m()));
}

#[test]
fn merge_needs_an_empty_table_and_two_phases() {
    // live 4 KiB entries under the slot: no merge, 4 KiB PTEs (HasSubtable fallback)
    let mut t = FakeTree::default();
    map_window(
        &mut t,
        WIN,
        &PageMask::of_region(BlockRegion::new(0, 1)),
        None,
        &pte_4k,
    )
    .unwrap();
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped4K)
    );
    assert_eq!(translation(&t, WIN, 300), Some(pte_4k(300)));

    // an attached table whose entries were all cleared: clear, (invalidate,) then the 2 MiB PTE
    let mut t = FakeTree::default();
    map_window(&mut t, WIN, &full(), None, &pte_4k).unwrap();
    unmap_window(&mut t, WIN, &full());
    assert_eq!(t.slot(WIN), SlotState::Table);
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::NeedsMerge)
    );
    assert_eq!(t.slot(WIN), SlotState::Table, "NeedsMerge changes nothing");
    merge_prepare(&mut t, WIN);
    assert_eq!(t.slot(WIN), SlotState::Empty);
    t.invalidate();
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped2M)
    );
    // the detached table is reused by the next split: no new allocation
    let tables = t.tables.len();
    unmap_window(&mut t, WIN, &PageMask::of_region(BlockRegion::new(1, 2)));
    assert_eq!(t.tables.len(), tables);
    assert_eq!(
        translation(&t, WIN, 2),
        Some(mmu_v2::split_2m_pte(pte_2m(), 2))
    );
    assert_eq!(translation(&t, WIN, 1), None);
}

#[test]
fn split_and_merge_round_trip_keep_translations() {
    let mut t = FakeTree::default();
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    let before = t.snapshot(WIN);
    split_2m(&mut t, WIN).unwrap();
    assert_eq!(t.slot(WIN), SlotState::Table);
    assert_eq!(t.snapshot(WIN), before);
    // back to 2 MiB: the 4 KiB entries go (unmapped, invalidated), then the merge
    unmap_window(&mut t, WIN, &full());
    merge_prepare(&mut t, WIN);
    t.invalidate();
    map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k).unwrap();
    assert_eq!(t.snapshot(WIN), before);
}

/// A deterministic xorshift for the fuzz loops.
fn rng(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[test]
fn fuzz_block_operations_keep_the_model() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for round in 0..200 {
        let mut t = FakeTree {
            budget: (round % 7 == 0).then_some(3),
            ..FakeTree::default()
        };
        // what each page must translate to
        let mut model: Vec<Option<u64>> = vec![None; PAGES_PER_BLOCK];
        for _ in 0..60 {
            let r = rng(&mut seed);
            let first = (r % 512) as usize;
            let len = 1 + ((r >> 9) % 512) as usize;
            let mask = if r & (1 << 20) != 0 {
                full()
            } else {
                PageMask::of_region(BlockRegion::new(first, first + len))
            };
            let salt = (r >> 24) & 0xfff;
            let four_k = move |p: usize| sys_pte(0x9_0000_0000 + (salt * 512 + p as u64) * 0x1000);
            let big = sys_pte(0xa_0000_0000 + salt * 0x20_0000);
            match (r >> 21) % 3 {
                0 => {
                    let want_2m = (r & (1 << 23) != 0).then_some(big);
                    match map_window(&mut t, WIN, &mask, want_2m, &four_k) {
                        Ok(MapResult::Mapped2M) => {
                            for (p, m) in model.iter_mut().enumerate() {
                                *m = Some(mmu_v2::split_2m_pte(big, p));
                            }
                        }
                        Ok(MapResult::Mapped4K) => {
                            for (p, m) in model.iter_mut().enumerate() {
                                if mask.test(p) {
                                    *m = Some(four_k(p));
                                }
                            }
                        }
                        Ok(MapResult::NeedsMerge) => {
                            assert!(model.iter().all(Option::is_none), "a merge with live pages");
                            merge_prepare(&mut t, WIN);
                            t.invalidate();
                            assert_eq!(
                                map_window(&mut t, WIN, &mask, want_2m, &four_k),
                                Ok(MapResult::Mapped2M)
                            );
                            for (p, m) in model.iter_mut().enumerate() {
                                *m = Some(mmu_v2::split_2m_pte(big, p));
                            }
                        }
                        Err(NoMemory) => {}
                    }
                }
                1 => match unmap_window(&mut t, WIN, &mask) {
                    UnmapResult::Unmapped => {
                        for (p, m) in model.iter_mut().enumerate() {
                            if mask.test(p) {
                                *m = None;
                            }
                        }
                    }
                    UnmapResult::OverUnmapped => model.iter_mut().for_each(|m| *m = None),
                },
                _ => {
                    if split_2m(&mut t, WIN).is_err() {
                        assert!(matches!(t.slot(WIN), SlotState::Pte2M(_)));
                    }
                }
            }
            assert_eq!(
                t.writes_under_2m, 0,
                "a 4 KiB write under a valid 2 MiB PTE"
            );
            for (p, m) in model.iter().enumerate() {
                assert_eq!(translation(&t, WIN, p), *m, "round {round} page {p}");
            }
        }
    }
}

#[test]
fn backing_is_freed_only_after_a_done_invalidate() {
    assert_eq!(backing_fate(FlushOutcome::Done), BackingFate::Free);
    assert_eq!(backing_fate(FlushOutcome::Deferred), BackingFate::Wait);
    assert_eq!(backing_fate(FlushOutcome::Failed), BackingFate::Leak);
    // the worst outcome of several trees decides
    assert_eq!(
        FlushOutcome::Done.max(FlushOutcome::Failed),
        FlushOutcome::Failed
    );
    assert_eq!(
        FlushOutcome::Deferred.max(FlushOutcome::Done),
        FlushOutcome::Deferred
    );
}

#[test]
fn closing_masks_split_a_range_exactly() {
    // a 9-block range, closed in random pieces: every page closes exactly once, and the pieces cover the range
    let g = geometry(0x7f00_0010_0000, 16 * MIB);
    let mut seed = 0x1234_5678_9abc_def1u64;
    for _ in 0..50 {
        let mut live: Vec<PageMask> = (0..g.num_blocks())
            .map(|i| g.block(i).unwrap().window_mask())
            .collect();
        let total: u32 = live.iter().map(PageMask::weight).sum();
        let mut closed = 0u32;
        let mut cuts = vec![g.start, g.end + 1];
        for _ in 0..6 {
            let r = rng(&mut seed);
            cuts.push(g.start + (r % ((g.end + 1 - g.start) / PAGE_SIZE)) * PAGE_SIZE);
        }
        cuts.sort_unstable();
        cuts.dedup();
        // close the pieces in a scrambled order, and one twice
        let mut pieces: Vec<(u64, u64)> = cuts.windows(2).map(|w| (w[0], w[1])).collect();
        let shift = (rng(&mut seed) % pieces.len() as u64) as usize;
        pieces.rotate_left(shift);
        pieces.push(pieces[0]);
        for (s, e) in pieces {
            for (i, l) in live.iter_mut().enumerate() {
                let b = g.block(i).unwrap();
                let m = closing_mask(&b, l, s, e);
                assert_eq!(
                    m.and_not(&b.window_mask()),
                    PageMask::empty(),
                    "outside the block"
                );
                closed += m.weight();
                *l = l.and_not(&m);
            }
        }
        assert_eq!(closed, total);
        assert!(live.iter().all(PageMask::is_empty));
    }
}

// The stock prefetch heuristic's own output (tools/gen_uvm_prefetch_vectors.py).
include!("prefetch_vectors.rs");

#[test]
fn prefetch_matches_the_stock_heuristic() {
    let mut prefetched = 0;
    for (i, c) in PREFETCH_CASES.iter().enumerate() {
        let faulted = PageMask { words: c.faulted };
        let resident = c.resident.map(|words| PageMask { words });
        let out = prefetch_compute(
            c.threshold,
            &faulted,
            BlockRegion::new(
                usize::from(c.faulted_region.0),
                usize::from(c.faulted_region.1),
            ),
            BlockRegion::new(usize::from(c.max_region.0), usize::from(c.max_region.1)),
            resident.as_ref(),
        );
        assert_eq!(out.words, c.prefetch, "case {i}");
        prefetched += usize::from(out.and_not(&faulted).weight() != 0);
    }
    // the vectors exercise real prefetching, not only faulted pages
    assert!(prefetched > PREFETCH_CASES.len() / 4, "{prefetched}");
    assert_eq!(PREFETCH_THRESHOLD_DEFAULT, 51);
}

// ---- stage S4b: lazy population (`uvm_managed=2`) ----

#[test]
fn the_mmap_bound_is_gone_for_lazy_ranges_only() {
    // plan S4b: "managed_alloc_1g and an 8 GiB allocation succeed"; eager modes keep the 256 MiB bound
    for len in [256 * MIB, 1024 * MIB, 8192 * MIB, 4096] {
        assert!(mmap_length_ok(true, len), "lazy {len:#x}");
    }
    assert!(mmap_length_ok(false, 256 * MIB));
    for len in [256 * MIB + 4096, 1024 * MIB, 8192 * MIB] {
        assert!(!mmap_length_ok(false, len), "eager {len:#x}");
    }
    for lazy in [false, true] {
        assert!(!mmap_length_ok(lazy, 0));
        assert!(!mmap_length_ok(lazy, 4095));
        assert!(!mmap_length_ok(lazy, MIB + 1));
    }
    // the range's page count is a u32: 16 TiB of VA
    assert!(mmap_length_ok(true, RANGE_MAX_PAGES * PAGE_SIZE));
    assert!(!mmap_length_ok(true, (RANGE_MAX_PAGES + 1) * PAGE_SIZE));
    assert_eq!(EAGER_MAX_BYTES, 256 * MIB);
}

#[test]
fn mode_2_needs_faults_mode_3_else_it_runs_as_1() {
    assert_eq!(managed_mode(2, 3), (2, None));
    for faults in [0, 1, 2] {
        assert_eq!(
            managed_mode(2, faults),
            (1, Some(LazyFallback::FaultsMode(faults)))
        );
    }
    // modes 0 and 1 are what they were, whatever the fault buffer does
    for param in [0, 1] {
        for faults in 0..4 {
            assert_eq!(managed_mode(param, faults), (param, None));
        }
    }
}

const READY: TreeService = TreeService {
    r620: true,
    servicing: true,
    non_replayable: true,
    channel: true,
};

#[test]
fn a_lazy_mmap_needs_every_tree_of_the_process_ready() {
    assert_eq!(
        lazy_choice(2, []),
        Ok(true),
        "no tree yet: decided at the tree's creation"
    );
    assert_eq!(lazy_choice(2, [READY, READY]), Ok(true));
    for mode in [0, 1] {
        assert_eq!(lazy_choice(mode, [READY]), Ok(false));
        assert_eq!(lazy_choice(mode, []), Ok(false));
    }
    let not_serviced = TreeService {
        servicing: false,
        ..READY
    };
    let no_channel = TreeService {
        channel: false,
        ..READY
    };
    let other_gpu = TreeService {
        r620: false,
        ..READY
    };
    assert_eq!(
        lazy_choice(2, [READY, not_serviced]),
        Err(NotReady::FaultBuffer)
    );
    assert_eq!(lazy_choice(2, [no_channel]), Err(NotReady::Channel));
    assert_eq!(
        lazy_choice(2, [other_gpu, no_channel]),
        Err(NotReady::NotR620)
    );
    // the fault buffer decides before the channel: a registered buffer needs a Ready channel anyway
    assert_eq!(
        tree_ready(TreeService {
            servicing: false,
            channel: false,
            ..READY
        }),
        Err(NotReady::FaultBuffer)
    );
    assert_eq!(tree_ready(READY), Ok(()));
}

/// The replayable buffer serviced but not the non-replayable shadow buffer (`nr_register` failed under memory pressure,
/// its RPC failed, no size from the probe, or the queue's header went unreadable): a copy-engine access to an
/// unpopulated lazy block would be a non-replayable fault that GSP-RM handles itself (an RC), so the GPU takes no lazy
/// range and a new tree of it gets the process's lazy ranges populated and mapped. Stock has no such half state
/// (uvm_gpu_replayable_faults.c:247-282, :272-274).
#[test]
fn a_gpu_without_its_non_replayable_buffer_takes_no_lazy_range() {
    let no_nr = TreeService {
        non_replayable: false,
        ..READY
    };
    assert_eq!(tree_ready(no_nr), Err(NotReady::NonReplayable));
    assert_eq!(lazy_choice(2, [no_nr]), Err(NotReady::NonReplayable));
    assert_eq!(lazy_choice(2, [READY, no_nr]), Err(NotReady::NonReplayable));
    // mode 1 is what it was
    assert_eq!(lazy_choice(1, [no_nr]), Ok(false));
    // the replayable buffer decides first, the channel after the shadow buffer
    assert_eq!(
        tree_ready(TreeService {
            servicing: false,
            non_replayable: false,
            ..READY
        }),
        Err(NotReady::FaultBuffer)
    );
    assert_eq!(
        tree_ready(TreeService {
            non_replayable: false,
            channel: false,
            ..READY
        }),
        Err(NotReady::NonReplayable)
    );
    // its code in the klog line (`lazy_fallback_note`)
    assert_eq!(NotReady::NonReplayable as u32, 4);
    // a new tree of such a GPU: every live lazy block is populated (zeroed) and mapped into it
    let ready = tree_ready(no_nr).is_ok();
    assert!(!ready);
    let s = steps(Need::NewTree { ready }, true, false, false).unwrap();
    assert!(s.populate.is_some_and(|p| p.zero));
    assert!(s.map);
    assert!(!s.insert_cpu);
}

#[test]
fn a_lazy_block_takes_one_chunk_only_when_whole_and_untouched_by_a_munmap() {
    let full = geometry(0x7f00_0000_0000, 4 * MIB);
    let b = full.block(0).unwrap();
    assert_eq!(lazy_chunk_order(&b, &b.window_mask()), 9);
    let mut cut = b.window_mask();
    cut.clear(17);
    assert_eq!(lazy_chunk_order(&b, &cut), 0);
    let edge = geometry(0x7f00_0010_0000, 2 * MIB).block(0).unwrap();
    assert_eq!(lazy_chunk_order(&edge, &edge.window_mask()), 0);
}

/// Where a lazily populated block is, as the plan names the states: nowhere, populated (system memory, no GPU tree),
/// mapped in some trees (a bit per tree).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LazyState {
    Nowhere,
    Populated,
    Mapped(u8),
}

const TREES: usize = 3;

const NOTHING_STEPS: Steps = Steps {
    populate: None,
    map: false,
    insert_cpu: false,
};

/// One block driven through `steps` as the kernel drives it: populate (zeroed), then map in the request's tree, then
/// insert CPU pages. Its backing holds one value; a processor reads it only through a mapping.
#[derive(Clone, Debug)]
struct ModelBlock {
    lazy: bool,
    populated: bool,
    /// What the backing holds; `None`: there is none.
    data: Option<u32>,
    /// The memcg charge of the population (`Populate::account`).
    account: Option<bool>,
    populations: u32,
    mapped: [bool; TREES],
    cpu: bool,
}

impl ModelBlock {
    fn new(lazy: bool) -> Self {
        // an eagerly backed block is populated (and zeroed) at mmap, mapped in every tree that exists then
        Self {
            lazy,
            populated: !lazy,
            data: (!lazy).then_some(0),
            account: (!lazy).then_some(true),
            populations: u32::from(!lazy),
            mapped: [!lazy; TREES],
            cpu: false,
        }
    }

    fn state(&self) -> LazyState {
        let mask = (0..TREES).fold(0u8, |m, t| m | (u8::from(self.mapped[t]) << t));
        match (self.populated, mask) {
            (false, _) => LazyState::Nowhere,
            (true, 0) => LazyState::Populated,
            (true, m) => LazyState::Mapped(m),
        }
    }

    /// `need` from tree `tree` (ignored by the CPU's needs).
    fn apply(&mut self, need: Need, tree: usize) -> Option<Steps> {
        let complete = self.mapped[tree];
        let s = steps(need, self.lazy, self.populated, complete)?;
        if let Some(p) = s.populate {
            assert!(!self.populated, "populated twice");
            assert!(p.zero, "a population that is not zeroed");
            self.populated = true;
            self.data = Some(0);
            self.account = Some(p.account);
            self.populations += 1;
        }
        if s.map {
            // zero-before-map: no tree ever translates to a block without zeroed backing
            assert!(
                self.populated && self.data.is_some(),
                "{need:?} mapped an unpopulated block"
            );
            self.mapped[tree] = true;
        }
        if s.insert_cpu {
            assert!(
                self.populated && self.data.is_some(),
                "{need:?} inserted an unpopulated block"
            );
            self.cpu = true;
        }
        Some(s)
    }

    /// A read through tree `tree` (or the CPU): only through a mapping, and it sees the backing.
    fn read(&self, tree: Option<usize>) -> Option<u32> {
        let mapped = tree.map_or(self.cpu, |t| self.mapped[t]);
        mapped.then(|| self.data.expect("a mapping without backing"))
    }

    fn write(&mut self, tree: Option<usize>, v: u32) -> bool {
        let mapped = tree.map_or(self.cpu, |t| self.mapped[t]);
        if mapped {
            self.data = Some(v);
        }
        mapped
    }
}

#[test]
fn lazy_state_machine_first_cpu_then_gpu() {
    let mut b = ModelBlock::new(true);
    assert_eq!(b.state(), LazyState::Nowhere);
    assert_eq!(b.read(None), None);
    // the CPU's first touch populates (charged to the process) and inserts; no GPU tree is mapped
    let s = b.apply(Need::CpuFault, 0).unwrap();
    assert_eq!(
        s,
        Steps {
            populate: Some(Populate {
                zero: true,
                account: true
            }),
            map: false,
            insert_cpu: true
        }
    );
    assert_eq!(b.state(), LazyState::Populated);
    assert_eq!(b.read(None), Some(0), "first touch reads zero");
    assert!(b.write(None, 7));
    // the GPU of tree 1 faults: no population, its tree alone is mapped
    let s = b.apply(Need::GpuFault, 1).unwrap();
    assert_eq!((s.populate, s.map, s.insert_cpu), (None, true, false));
    assert_eq!(b.state(), LazyState::Mapped(0b010));
    assert_eq!(b.read(Some(1)), Some(7));
    assert_eq!(b.read(Some(0)), None, "another tree maps on its own fault");
    // a duplicate fault finds the block complete in its tree
    let s = b.apply(Need::GpuFault, 1).unwrap();
    assert_eq!((s.populate, s.map), (None, false));
    b.apply(Need::GpuFault, 0).unwrap();
    assert_eq!(b.state(), LazyState::Mapped(0b011));
    assert_eq!(b.populations, 1);
}

#[test]
fn lazy_state_machine_first_gpu_then_cpu() {
    let mut b = ModelBlock::new(true);
    // the GPU's first touch populates from the servicer (no process mm: no memcg charge) and maps its tree only
    let s = b.apply(Need::GpuFault, 2).unwrap();
    assert_eq!(
        s,
        Steps {
            populate: Some(Populate {
                zero: true,
                account: false
            }),
            map: true,
            insert_cpu: false
        }
    );
    assert_eq!(b.state(), LazyState::Mapped(0b100));
    assert_eq!(b.read(Some(2)), Some(0), "the GPU's first read is zero");
    assert!(b.write(Some(2), 9));
    assert!(!b.cpu);
    // the CPU's fault finds the backing and inserts it
    let s = b.apply(Need::CpuFault, 0).unwrap();
    assert_eq!((s.populate, s.map, s.insert_cpu), (None, false, true));
    assert_eq!(b.read(None), Some(9));
    assert_eq!(b.populations, 1);
    assert_eq!(b.account, Some(false));
}

#[test]
fn migrate_and_accessed_by_on_a_lazy_block() {
    // SET_ACCESSED_BY populates nothing and maps nothing on a block resident nowhere
    let mut b = ModelBlock::new(true);
    assert_eq!(b.apply(Need::AccessedBy, 0), Some(NOTHING_STEPS));
    assert_eq!(b.state(), LazyState::Nowhere);
    // UVM_MIGRATE to the CPU populates, maps no GPU and leaves the CPU's mapping to its fault
    let s = b.apply(Need::MigrateToCpu, 0).unwrap();
    assert_eq!(
        (s.populate.map(|p| p.account), s.map, s.insert_cpu),
        (Some(true), false, false)
    );
    assert_eq!(b.state(), LazyState::Populated);
    // now SET_ACCESSED_BY maps the populated block in that GPU's tree
    let s = b.apply(Need::AccessedBy, 0).unwrap();
    assert_eq!((s.populate, s.map), (None, true));
    // UVM_MIGRATE to the CPU again copies nothing and revokes nothing (system-memory residency)
    let s = b.apply(Need::MigrateToCpu, 0).unwrap();
    assert_eq!(s, NOTHING_STEPS);
    assert_eq!(b.state(), LazyState::Mapped(0b001));
    // UVM_MIGRATE to a GPU populates (charged to the process) and maps that GPU
    let mut c = ModelBlock::new(true);
    let s = c.apply(Need::MigrateToGpu, 1).unwrap();
    assert_eq!((s.populate.map(|p| p.account), s.map), (Some(true), true));
    assert_eq!(c.state(), LazyState::Mapped(0b010));
    let s = c.apply(Need::MigrateToGpu, 1).unwrap();
    assert_eq!(s, NOTHING_STEPS, "complete: nothing written, no invalidate");
}

#[test]
fn a_new_tree_maps_lazy_blocks_only_when_its_gpu_does_not_service_faults() {
    let mut b = ModelBlock::new(true);
    assert_eq!(
        b.apply(Need::NewTree { ready: true }, 0),
        Some(NOTHING_STEPS)
    );
    assert_eq!(b.state(), LazyState::Nowhere);
    // a GPU that is not ready: the block is populated and mapped now, as mode 1 would have it
    let s = b.apply(Need::NewTree { ready: false }, 1).unwrap();
    assert_eq!((s.populate.is_some(), s.map), (true, true));
    assert_eq!(b.state(), LazyState::Mapped(0b010));
    // an eagerly backed block is mapped into every new tree (hazard H4), ready or not
    for ready in [false, true] {
        let mut e = ModelBlock::new(false);
        e.mapped = [false; TREES];
        let s = e.apply(Need::NewTree { ready }, 2).unwrap();
        assert_eq!((s.populate, s.map), (None, true));
    }
}

#[test]
fn an_eager_block_without_backing_is_not_managed_memory() {
    // modes 0 and 1: a live page always has backing; one without is answered as before stage S4b
    for need in [
        Need::CpuFault,
        Need::GpuFault,
        Need::MigrateToGpu,
        Need::MigrateToCpu,
        Need::AccessedBy,
        Need::NewTree { ready: true },
        Need::NewTree { ready: false },
    ] {
        assert_eq!(steps(need, false, false, false), None, "{need:?}");
        // and with backing nothing is ever populated again
        let s = steps(need, false, true, false).unwrap();
        assert_eq!(s.populate, None, "{need:?}");
    }
    // an eager block found complete in a tree needs no write (the S4a servicer's duplicate case)
    assert_eq!(
        steps(Need::GpuFault, false, true, true),
        Some(NOTHING_STEPS)
    );
}

#[test]
fn fuzz_lazy_blocks_are_zeroed_before_any_mapping() {
    let needs = |r: u64| match r % 7 {
        0 => Need::CpuFault,
        1 | 2 => Need::GpuFault,
        3 => Need::MigrateToGpu,
        4 => Need::MigrateToCpu,
        5 => Need::AccessedBy,
        _ => Need::NewTree { ready: r & 8 != 0 },
    };
    let mut seed = 0x5eed_0f5a_4b00_u64;
    let mut seen = [false; 3];
    for _ in 0..4000 {
        let mut b = ModelBlock::new(true);
        // the first read anywhere is zero, later reads see the last write
        let mut last_written: Option<u32> = None;
        for _ in 0..24 {
            let r = rng(&mut seed);
            let tree = (r >> 8) as usize % TREES;
            match r % 5 {
                0 | 1 => {
                    let need = needs(r >> 16);
                    let before = b.mapped;
                    b.apply(need, tree).unwrap();
                    // a GPU's own fault or migrate maps that tree and no other
                    if matches!(need, Need::GpuFault | Need::MigrateToGpu) {
                        assert!(b.mapped[tree]);
                    }
                    for t in 0..TREES {
                        if t != tree {
                            assert_eq!(b.mapped[t], before[t], "{need:?} mapped another tree");
                        }
                    }
                    if matches!(need, Need::CpuFault) {
                        assert!(b.cpu);
                    }
                }
                2 => {
                    // an access by a processor: through a mapping, it sees zero or the last write
                    let who = (r & 4 != 0).then_some(tree);
                    if let Some(v) = b.read(who) {
                        assert_eq!(v, last_written.unwrap_or(0));
                        seen[0] = true;
                    }
                }
                3 => {
                    let who = (r & 4 != 0).then_some(tree);
                    let v = (r >> 32) as u32 | 1;
                    if b.write(who, v) {
                        last_written = Some(v);
                        seen[1] = true;
                    }
                }
                _ => {
                    if b.state() != LazyState::Nowhere {
                        seen[2] = true;
                    }
                }
            }
            assert!(b.populations <= 1, "a block is populated once");
            if b.populated {
                assert!(b.data.is_some());
            } else {
                assert!(!b.cpu && b.mapped.iter().all(|m| !m));
            }
        }
    }
    assert!(
        seen.iter().all(|s| *s),
        "the fuzz reached reads, writes and populated blocks: {seen:?}"
    );
}

// ===============================================================================================================
// Stage S5 (`uvm_managed=3`): mode validation, `UvmPmmPool`, `BlockResidency`, migration/teardown planners,
// residency selection with CPU fallback, `SET_PREFERRED_LOCATION` / `SET_ACCESSED_BY` / `QUERY_RESIDENCY`,
// block-level prefetch policy, and multi-seed invariant fuzzing (I1–I7).
// ===============================================================================================================

use super::va_space::ManagedPolicy;

#[test]
fn s5_types_stay_compact_for_kernel_stack_budget() {
    assert_eq!(core::mem::size_of::<VramChunk>(), 16);
    assert!(
        core::mem::size_of::<PlanStep>() <= 24,
        "PlanStep size {}",
        core::mem::size_of::<PlanStep>()
    );
    assert!(
        core::mem::size_of::<MigrationPlan>() <= 256,
        "MigrationPlan size {}",
        core::mem::size_of::<MigrationPlan>()
    );
    assert_eq!(MANAGED_MODE_DEFAULT, 2);
    assert_eq!(MANAGED_MODE_VRAM, 3);
    assert_eq!(MANAGED_MODE_EVICT, 4);
    assert_eq!(MANAGED_MODE_MAX, 4);
    assert_eq!(VRAM_POOL_HIGH_WATER, 256);
    assert_eq!(VRAM_POOL_LOW_WATER, 128);
    assert_eq!(core::mem::size_of::<VramLruEntry>(), 56);
}

#[test]
fn s5_mode_validation_and_failsafe_downgrades() {
    for m in 0..=4 {
        assert!(managed_mode_valid(m), "mode {m}");
    }
    for bad in [5, 99, u32::MAX] {
        assert!(!managed_mode_valid(bad), "mode {bad}");
    }
    assert!(!is_vram_mode(2));
    assert!(is_vram_mode(3));
    assert!(is_vram_mode(4));
    assert!(!is_evict_mode(3));
    assert!(is_evict_mode(4));

    // Legacy managed_mode keeps mode 2 exact and validates modes 3 and 4 against faults_mode == 3.
    assert_eq!(managed_mode(3, 3), (3, None));
    assert_eq!(managed_mode(4, 3), (4, None));
    for m in [3, 4] {
        for f in [0, 1, 2] {
            assert_eq!(managed_mode(m, f), (1, Some(LazyFallback::FaultsMode(f))));
        }
    }
    assert_eq!(lazy_choice(3, [READY, READY]), Ok(true));
    assert_eq!(lazy_choice(4, [READY, READY]), Ok(true));
    assert_eq!(
        lazy_choice(
            3,
            [TreeService {
                channel: false,
                ..READY
            }]
        ),
        Err(NotReady::Channel)
    );
    assert_eq!(
        lazy_choice(
            4,
            [TreeService {
                non_replayable: false,
                ..READY
            }]
        ),
        Err(NotReady::NonReplayable)
    );
    assert_eq!(lazy_choice(5, [READY]), Ok(false));

    let all_ready = S5Readiness {
        faults_mode: 3,
        fault_buffers_ready: true,
        uvm_ch_ready: true,
        pool_ready: true,
    };
    assert_eq!(resolve_s5_mode(0, all_ready), Some((0, None)));
    assert_eq!(resolve_s5_mode(1, all_ready), Some((1, None)));
    assert_eq!(resolve_s5_mode(2, all_ready), Some((2, None)));
    assert_eq!(resolve_s5_mode(3, all_ready), Some((3, None)));
    assert_eq!(resolve_s5_mode(4, all_ready), Some((4, None)));
    assert_eq!(resolve_s5_mode(5, all_ready), None);

    // Pool unavailable downgrades modes 3 and 4 -> 2 (lazy sysmem), while mode 2 stays 2.
    let no_pool = S5Readiness {
        pool_ready: false,
        ..all_ready
    };
    for m in [3, 4] {
        assert_eq!(
            resolve_s5_mode(m, no_pool),
            Some((2, Some(VramModeFallback::PoolUnavailable)))
        );
    }
    assert_eq!(resolve_s5_mode(2, no_pool), Some((2, None)));

    // Missing UvmCh or fault buffers or faults_mode != 3 downgrades modes 2, 3, and 4 -> 1.
    for param in [2, 3, 4] {
        assert_eq!(
            resolve_s5_mode(
                param,
                S5Readiness {
                    uvm_ch_ready: false,
                    ..all_ready
                }
            ),
            Some((1, Some(VramModeFallback::ChannelUnavailable)))
        );
        assert_eq!(
            resolve_s5_mode(
                param,
                S5Readiness {
                    fault_buffers_ready: false,
                    ..all_ready
                }
            ),
            Some((1, Some(VramModeFallback::FaultBufferUnavailable)))
        );
        assert_eq!(
            resolve_s5_mode(
                param,
                S5Readiness {
                    faults_mode: 2,
                    ..all_ready
                }
            ),
            Some((1, Some(VramModeFallback::FaultsMode(2))))
        );
    }
}

#[test]
fn s5_vram_pool_ring_watermarks_cap_and_quarantine() {
    // 1024 MiB cap -> 512 chunks of 2 MiB; HIGH_WATER = 256, LOW_WATER = 128.
    let mut pool = UvmPmmPool::new(1024);
    assert_eq!(pool.cap_chunks(), 512);
    assert!(pool.is_ready());
    assert!(pool.needs_refill());
    assert_eq!(pool.refill_budget(), VRAM_POOL_HIGH_WATER);
    assert!(pool.try_arm_refill());
    assert!(!pool.try_arm_refill(), "deduplicates concurrent kicks");

    // Fill to HIGH_WATER = 256.
    for i in 0..VRAM_POOL_HIGH_WATER as u32 {
        assert_eq!(
            pool.push_refilled(VramChunk::new(0, i + 1, u64::from(i + 1) * VA_BLOCK_SIZE)),
            Ok(())
        );
    }
    pool.finish_refill();
    assert_eq!(pool.free_count(), 256);
    assert!(!pool.needs_refill());
    assert_eq!(pool.refill_budget(), 0);
    assert_eq!(
        pool.push_refilled(VramChunk::new(0, 999, 0x1_0000_0000)),
        Err(PoolPushError::Full)
    );

    // Pop 128 chunks -> 128 remain (at LOW_WATER: no refill yet); 129th pop -> 127 (< LOW_WATER -> needs_refill).
    let mut popped = Vec::new();
    for i in 0..128u32 {
        let c = pool.pop_chunk().unwrap();
        assert_eq!(c.slab_id, i + 1, "FIFO order");
        popped.push(c);
    }
    assert_eq!(pool.free_count(), 128);
    assert!(!pool.needs_refill());
    let c129 = pool.pop_chunk().unwrap();
    assert_eq!(c129.slab_id, 129);
    popped.push(c129);
    assert_eq!(pool.free_count(), 127);
    assert!(pool.needs_refill());
    assert_eq!(pool.refill_budget(), 256 - 127);

    // Push 129 more chunks -> tests ring wrap-around past slot 256.
    for i in 0..129u32 {
        let id = 300 + i;
        assert_eq!(
            pool.push_refilled(VramChunk::new(0, id, u64::from(id) * VA_BLOCK_SIZE)),
            Ok(())
        );
    }
    assert_eq!(pool.free_count(), 256);
    assert_eq!(pool.in_use_count(), 129);
    assert_eq!(pool.total_held(), 385);

    // Release paths while healthy: Deferred keeps in_use, Done releases to RM, Failed quarantines forever.
    assert_eq!(
        pool.release_in_use_chunk(popped[0], FlushOutcome::Deferred),
        ChunkReleaseAction::DeferUntilFlush
    );
    assert_eq!(pool.in_use_count(), 129);
    assert_eq!(
        pool.release_in_use_chunk(popped[0], FlushOutcome::Done),
        ChunkReleaseAction::ReleaseToRm(popped[0])
    );
    assert_eq!(pool.in_use_count(), 128);
    assert_eq!(
        pool.release_in_use_chunk(popped[1], FlushOutcome::Failed),
        ChunkReleaseAction::QuarantineForever
    );
    assert_eq!(pool.in_use_count(), 127);
    assert_eq!(pool.quarantined_count(), 1);

    // UvmCh::Invalid: quarantine_all_on_invalid moves all 256 free chunks to quarantine and NEVER returns any
    // chunk to RM Table again (neither via release_in_use_chunk nor via drain_for_session_stop).
    let newly_q = pool.quarantine_all_on_invalid();
    assert_eq!(newly_q, 256);
    assert!(pool.is_invalid());
    assert!(!pool.is_ready());
    assert_eq!(pool.free_count(), 0);
    assert_eq!(pool.quarantined_count(), 257);
    assert_eq!(pool.pop_chunk(), None);
    assert!(!pool.needs_refill());
    assert_eq!(pool.refill_budget(), 0);
    assert_eq!(
        pool.push_refilled(VramChunk::new(0, 777, 0x2_0000_0000)),
        Err(PoolPushError::Invalid)
    );
    assert_eq!(
        pool.release_in_use_chunk(popped[2], FlushOutcome::Done),
        ChunkReleaseAction::QuarantineForever
    );
    let mut released_on_stop = 0u32;
    let stats = pool.drain_for_session_stop(|_| released_on_stop += 1);
    assert_eq!(released_on_stop, 0);
    assert_eq!(stats.released, 0);
    assert_eq!(stats.quarantined, 258);
    assert_eq!(stats.in_use_abandoned, 126);

    // Fresh session via init_in_place with a small cap (16 MiB = 8 chunks < LOW_WATER) and healthy drain.
    pool.init_in_place(16);
    assert_eq!(pool.cap_chunks(), 8);
    assert_eq!(pool.refill_budget(), 8);
    for i in 0..8u32 {
        assert_eq!(
            pool.push_refilled(VramChunk::new(0, i + 1, u64::from(i + 1) * VA_BLOCK_SIZE)),
            Ok(())
        );
    }
    assert!(!pool.needs_refill(), "cap reached: must not spin refilling");
    assert_eq!(
        pool.push_refilled(VramChunk::new(0, 9, 9 * VA_BLOCK_SIZE)),
        Err(PoolPushError::CapExceeded)
    );
    let mut drained = Vec::new();
    let stats = pool.drain_for_session_stop(|c| drained.push(c.slab_id));
    assert_eq!(stats.released, 8);
    assert_eq!(drained, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert!(
        pool.is_invalid(),
        "drained pool stays closed until init_in_place"
    );
}

#[test]
fn s5_vid_pte_matches_turing_ada_encoding() {
    // uvm_turing_mmu.c:241-314: VALID=1, APERTURE=VID(0), VOL=0 (cached), RO=0, ATOMIC_DISABLE=0, KIND=0x06.
    let pte = make_vid_pte(0x1_2000_0000, Protection::ReadWriteAtomic);
    assert_eq!(pte & mmu_v2::PTE_VALID_TRUE, mmu_v2::PTE_VALID_TRUE);
    assert_eq!(pte & (3 << 1), mmu_v2::PTE_APERTURE_VIDEO_MEMORY);
    assert_eq!(pte & mmu_v2::PTE_VOL_TRUE, 0, "VRAM is cached (VOL=0)");
    assert_eq!(pte & mmu_v2::PTE_READ_ONLY_TRUE, 0);
    assert_eq!(pte & mmu_v2::PTE_ATOMIC_DISABLE_TRUE, 0);
    assert_eq!(pte >> 56, PTE_KIND_GENERIC_MEMORY);
    assert_eq!(pte, 0x0600_0000_1200_0001);
}

#[test]
fn s5_plan_make_resident_gpu_obeys_exact_7_step_order_and_2m_merge() {
    let g = geometry(0x7f00_0000_0000, 2 * MIB);
    let blk = g.block(0).unwrap();
    let live = blk.window_mask();

    // Half CPU-resident (and CPU-mapped + GPU-remote-SYS-mapped), half resident nowhere, PDE0 holds 4K Table.
    let mut state = BlockResidency::empty();
    let first_half = PageMask::of_region(BlockRegion::new(0, 256));
    state.has_cpu_chunk = true;
    state.cpu_chunk_order9 = true;
    state.cpu_resident = first_half;
    state.cpu_mapped = first_half;
    state.gpu_mapped_sys = first_half;
    assert_eq!(state.check_invariants(), Ok(()));

    let ctx = GpuMigrateContext {
        uvm_ch_valid: true,
        pool_has_chunk: true,
        target_slot: SlotState::Table,
        target_mapped: false,
        is_fault_service: true,
        can_sys_2m: true,
    };
    let mut masks = PlanMasks::empty();
    let plan = plan_make_resident_gpu(&blk, &live, &live, &state, &ctx, &mut masks);
    assert_eq!(plan.outcome(), PlanOutcome::Planned);
    assert_eq!(
        plan.steps(),
        &[
            PlanStep::UnmapCpu {
                region: BlockRegion::new(0, 256)
            },
            PlanStep::RevokeGpuRemote {
                region: BlockRegion::new(0, 256),
                ack_globally: true,
                sysmembar: true,
            },
            PlanStep::EnsureVramChunk {
                partial_edge: false
            },
            PlanStep::CePopulateAndWait {
                zero_count: 256,
                copy_count: 256,
                coalesce_contiguous: true,
            },
            PlanStep::UpdateResidencyGpu,
            PlanStep::MergePrepare2M,
            PlanStep::MapGpuVid {
                pte_size: PteSize::Pte2M,
                kind: 0x06,
                volatile: false,
                prot: Protection::ReadWriteAtomic,
            },
            PlanStep::InvalidateAndReplay {
                replay: true,
                membar: InvalidateMembar::None,
            },
        ]
    );
    assert_eq!(masks.cpu_unmap, first_half);
    assert_eq!(masks.gpu_revoke, first_half);
    assert_eq!(masks.copy_pages, first_half);
    assert_eq!(masks.zero_pages, live.and_not(&first_half));
    assert_eq!(masks.gpu_map_vid, live);

    // Partial edge block takes a 2 MiB root chunk (partial_edge=true) and maps ONLY covered pages with 4K VID PTEs.
    let edge_g = geometry(0x7f00_0010_0000, MIB);
    let edge_blk = edge_g.block(0).unwrap();
    let edge_live = edge_blk.window_mask();
    let edge_state = BlockResidency::empty();
    let edge_ctx = GpuMigrateContext {
        target_slot: SlotState::Empty,
        ..ctx
    };
    let edge_plan = plan_make_resident_gpu(
        &edge_blk,
        &edge_live,
        &edge_live,
        &edge_state,
        &edge_ctx,
        &mut masks,
    );
    assert_eq!(edge_plan.outcome(), PlanOutcome::Planned);
    assert_eq!(
        edge_plan.steps(),
        &[
            PlanStep::EnsureVramChunk { partial_edge: true },
            PlanStep::CePopulateAndWait {
                zero_count: 256,
                copy_count: 0,
                coalesce_contiguous: false,
            },
            PlanStep::UpdateResidencyGpu,
            PlanStep::MapGpuVid {
                pte_size: PteSize::Pte4K,
                kind: 0x06,
                volatile: false,
                prot: Protection::ReadWriteAtomic,
            },
            PlanStep::InvalidateAndReplay {
                replay: true,
                membar: InvalidateMembar::None,
            },
        ]
    );
    assert_eq!(masks.gpu_map_vid, edge_live);
}

#[test]
fn s5_pool_empty_falls_back_to_sysmem_remote_map_and_refill_kick() {
    let g = geometry(0x7f00_0000_0000, 2 * MIB);
    let blk = g.block(0).unwrap();
    let live = blk.window_mask();
    let state = BlockResidency::empty();
    let ctx = GpuMigrateContext {
        uvm_ch_valid: true,
        pool_has_chunk: false,
        target_slot: SlotState::Empty,
        target_mapped: false,
        is_fault_service: true,
        can_sys_2m: true,
    };
    let mut masks = PlanMasks::empty();
    let plan = plan_make_resident_gpu(&blk, &live, &live, &state, &ctx, &mut masks);
    assert_eq!(plan.outcome(), PlanOutcome::PoolEmptySysmemFallback);
    assert_eq!(
        plan.steps(),
        &[
            PlanStep::KickVramPoolRefill,
            PlanStep::EnsureCpuChunk {
                allocate: true,
                zero_nowhere: true,
                account: false,
                order9: true,
            },
            PlanStep::UpdateResidencyCpu {
                fallback_from_pool_empty: true,
            },
            PlanStep::MapGpuSysRemote {
                pte_size: PteSize::Pte2M,
                kind: 0x00,
                volatile: true,
                prot: Protection::ReadWriteAtomic,
            },
            PlanStep::InvalidateAndReplay {
                replay: true,
                membar: InvalidateMembar::None,
            },
        ]
    );
    assert_eq!(masks.zero_pages, live);
    assert_eq!(masks.gpu_map_sys, live);

    // A block that ALREADY owns a vram_chunk does NOT hit the pool-empty fallback.
    let mut owned = BlockResidency::empty();
    owned.vram_chunk = Some(VramChunk::new(0, 7, 0x2000_0000));
    let plan2 = plan_make_resident_gpu(&blk, &live, &live, &owned, &ctx, &mut masks);
    assert_eq!(plan2.outcome(), PlanOutcome::Planned);
    assert!(!plan2.steps().contains(&PlanStep::KickVramPoolRefill));
}

#[test]
fn s5_plan_make_resident_cpu_skips_zero_when_copied_and_sigbuses_on_invalid_or_lost() {
    let g = geometry(0x7f00_0000_0000, 2 * MIB);
    let blk = g.block(0).unwrap();
    let live = blk.window_mask();

    // Full block in VRAM, no CPU chunk yet: skip CPU zeroing because all 512 pages are copied from VRAM.
    let mut state = BlockResidency::empty();
    state.vram_chunk = Some(VramChunk::new(0, 1, 0x1000_0000));
    state.gpu_resident = live;
    state.gpu_mapped_vid = live;
    let ctx = CpuMigrateContext {
        uvm_ch_valid: true,
        map_cpu: true,
        account: true,
    };
    let mut masks = PlanMasks::empty();
    let plan = plan_make_resident_cpu(&blk, &live, &live, &state, &ctx, &mut masks);
    assert_eq!(plan.outcome(), PlanOutcome::Planned);
    assert_eq!(
        plan.steps(),
        &[
            PlanStep::RevokeGpuVid {
                region: BlockRegion::new(0, PAGES_PER_BLOCK),
                ack_globally: true,
                sysmembar: true,
            },
            PlanStep::EnsureCpuChunk {
                allocate: true,
                zero_nowhere: false,
                account: true,
                order9: true,
            },
            PlanStep::CeCopyToCpuAndWait {
                copy_count: 512,
                coalesce_contiguous: true,
            },
            PlanStep::UpdateResidencyCpu {
                fallback_from_pool_empty: false,
            },
            PlanStep::InsertCpuPages { major_fault: true },
        ]
    );
    assert!(masks.zero_pages.is_empty());
    assert_eq!(masks.copy_pages, live);
    assert_eq!(masks.cpu_insert, live);

    // UvmCh::Invalid on VRAM-resident block -> SIGBUS (never BAR1 copy-back!).
    let invalid_ctx = CpuMigrateContext {
        uvm_ch_valid: false,
        ..ctx
    };
    let sigbus_plan = plan_make_resident_cpu(&blk, &live, &live, &state, &invalid_ctx, &mut masks);
    assert_eq!(sigbus_plan.outcome(), PlanOutcome::Sigbus);
    assert!(sigbus_plan.is_empty());

    // Lost on session stop (r620_unpublish) -> SIGBUS even if channel is healthy again,
    // and check_invariants() + page_residency() remain consistent after mark_lost_on_session_stop().
    let mut lost_state = state.clone();
    lost_state.mark_lost_on_session_stop(true);
    assert!(lost_state.lost_on_session_stop);
    assert_eq!(lost_state.check_invariants(), Ok(()));
    assert_eq!(lost_state.page_residency(0, 0, 2), None);
    let lost_plan = plan_make_resident_cpu(&blk, &live, &live, &lost_state, &ctx, &mut masks);
    assert_eq!(lost_plan.outcome(), PlanOutcome::Sigbus);
    assert!(lost_plan.is_empty());

    // Already CPU-resident with remote GPU SYS mapping: CPU fault does NOT revoke GPU SYS PTEs.
    let mut cpu_state = BlockResidency::empty();
    cpu_state.has_cpu_chunk = true;
    cpu_state.cpu_chunk_order9 = true;
    cpu_state.cpu_resident = live;
    cpu_state.gpu_mapped_sys = live;
    let cpu_plan = plan_make_resident_cpu(&blk, &live, &live, &cpu_state, &invalid_ctx, &mut masks);
    assert_eq!(cpu_plan.outcome(), PlanOutcome::Planned);
    assert_eq!(
        cpu_plan.steps(),
        &[PlanStep::InsertCpuPages { major_fault: false }]
    );
}

#[test]
fn s5_plan_block_teardown_enforces_i4_tracker_flush_and_quarantine() {
    let live = full();
    let chunk = VramChunk::new(0, 42, 0x4000_0000);
    let mut state = BlockResidency::empty();
    state.vram_chunk = Some(chunk);
    state.has_cpu_chunk = true;
    state.gpu_resident = live;
    state.gpu_mapped_vid = live;
    state.last_ce_payload = 100;
    state.last_ce_session = 1;

    let mut masks = PlanMasks::empty();

    // 1. Healthy + Done + CE in flight (progress 99 < 100): revoke -> wait tracker -> free CPU -> release VRAM.
    let p = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &state,
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 1,
            uvm_ch_progress: 99,
            flush: Some(FlushOutcome::Done),
        },
        &mut masks,
    );
    assert_eq!(
        p.steps(),
        &[
            PlanStep::RevokeAllGpuTrees {
                region: BlockRegion::new(0, PAGES_PER_BLOCK),
                ack_globally: true,
                sysmembar: true,
            },
            PlanStep::WaitUvmChTracker {
                target_payload: 100
            },
            PlanStep::FreeCpuChunks,
            PlanStep::ReleaseVramChunk { chunk },
        ]
    );

    // 2. Failed invalidate (R620_TLB_STALE): NEVER free CPU, NEVER release VRAM -> quarantine!
    let p_fail = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &state,
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 1,
            uvm_ch_progress: 200,
            flush: Some(FlushOutcome::Failed),
        },
        &mut masks,
    );
    assert!(!p_fail.steps().contains(&PlanStep::FreeCpuChunks));
    assert!(!p_fail
        .steps()
        .contains(&PlanStep::ReleaseVramChunk { chunk }));
    assert!(p_fail
        .steps()
        .contains(&PlanStep::QuarantineVramChunk { chunk }));

    // 3. Deferred invalidate: DeferTeardown, nothing freed yet.
    let p_def = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &state,
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 1,
            uvm_ch_progress: 200,
            flush: Some(FlushOutcome::Deferred),
        },
        &mut masks,
    );
    assert!(p_def.steps().contains(&PlanStep::DeferTeardown));
    assert!(!p_def.steps().contains(&PlanStep::FreeCpuChunks));
    assert!(!p_def
        .steps()
        .contains(&PlanStep::ReleaseVramChunk { chunk }));

    // 4. UvmCh::Invalid: VRAM chunk quarantined forever; CPU chunk NOT freed while CE payload unreached.
    let p_inv_inflight = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &state,
        &TeardownContext {
            uvm_ch_valid: false,
            uvm_ch_session: 1,
            uvm_ch_progress: 99,
            flush: Some(FlushOutcome::Done),
        },
        &mut masks,
    );
    assert!(!p_inv_inflight.steps().contains(&PlanStep::FreeCpuChunks));
    assert!(!p_inv_inflight
        .steps()
        .contains(&PlanStep::ReleaseVramChunk { chunk }));
    assert!(p_inv_inflight
        .steps()
        .contains(&PlanStep::QuarantineVramChunk { chunk }));

    // 5. Partial close (remaining_live non-empty): ONLY unmaps closing pages, frees NOTHING.
    let half = PageMask::of_region(BlockRegion::new(0, 256));
    let other_half = live.and_not(&half);
    let p_partial = plan_block_teardown(
        &half,
        &other_half,
        &state,
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 1,
            uvm_ch_progress: 200,
            flush: Some(FlushOutcome::Done),
        },
        &mut masks,
    );
    assert_eq!(
        p_partial.steps(),
        &[PlanStep::RevokeAllGpuTrees {
            region: BlockRegion::new(0, 256),
            ack_globally: true,
            sysmembar: true,
        }]
    );
}

#[test]
fn s5_residency_policy_cpu_fallback_and_set_accessed_by() {
    let mut pol = ManagedPolicy::default_policy();
    let mut state = BlockResidency::empty();
    state.has_cpu_chunk = true;
    state.cpu_chunk_order9 = true;
    state.cpu_resident = full();

    // Default policy on GPU fault with VRAM available -> migrates to GPU0.
    let r = select_block_page_residency(
        &pol,
        &state,
        0,
        GPU0,
        access_bit(AccessType::Write),
        ServiceOperation::ReplayableFaults,
        0,
        true,
        0,
    );
    assert_eq!(r.processor, GPU0);

    // CPU fallback (uvm_va_block.c:11515-11519): GPU has no memory -> falls back to CPU!
    pol.read_duplication = ReadDuplicationPolicy::Enabled;
    let r_fb = select_block_page_residency(
        &pol,
        &state,
        0,
        GPU0,
        access_bit(AccessType::Read),
        ServiceOperation::ReplayableFaults,
        0,
        false,
        2,
    );
    assert_eq!(r_fb.processor, CPU);
    assert!(!r_fb.read_duplicate);

    // SET_PREFERRED_LOCATION(CPU): GPU fault stays on CPU (remote mapping).
    pol.read_duplication = ReadDuplicationPolicy::Unset;
    pol.preferred_location = Some(CPU);
    let r_pref_cpu = select_block_page_residency(
        &pol,
        &state,
        0,
        GPU0,
        access_bit(AccessType::Write),
        ServiceOperation::ReplayableFaults,
        0,
        true,
        0,
    );
    assert_eq!(r_pref_cpu.processor, CPU);

    // SET_ACCESSED_BY(GPU0) on CPU-resident page keeps CPU residency on GPU fault.
    pol.preferred_location = None;
    pol.set_accessed_by(GPU0, true);
    let r_acc = select_block_page_residency(
        &pol,
        &state,
        0,
        GPU0,
        access_bit(AccessType::Write),
        ServiceOperation::ReplayableFaults,
        0,
        true,
        0,
    );
    assert_eq!(r_acc.processor, CPU);

    // CPU fault on GPU-resident page ALWAYS picks CPU even with preferred_location=GPU0 (PCIe, I1).
    let mut vram_state = BlockResidency::empty();
    vram_state.vram_chunk = Some(VramChunk::new(0, 1, 0x1000_0000));
    vram_state.gpu_resident = full();
    pol.preferred_location = Some(GPU0);
    let r_cpu = select_block_page_residency(
        &pol,
        &vram_state,
        0,
        CPU,
        access_bit(AccessType::Read),
        ServiceOperation::ReplayableFaults,
        0,
        true,
        1,
    );
    assert_eq!(r_cpu.processor, CPU);
    assert_eq!(r_cpu.dest_nid, 1);

    // plan_set_accessed_by_gpu maps remotely to current residency and populates nothing on Nowhere blocks.
    let g = geometry(0x7f00_0000_0000, 2 * MIB);
    let blk = g.block(0).unwrap();
    let live = blk.window_mask();
    let mut masks = PlanMasks::empty();
    let empty_plan = plan_set_accessed_by_gpu(
        &blk,
        &live,
        &BlockResidency::empty(),
        SlotState::Empty,
        true,
        &mut masks,
    );
    assert_eq!(empty_plan.outcome(), PlanOutcome::NoOp);
    assert!(empty_plan.is_empty());

    let sys_plan =
        plan_set_accessed_by_gpu(&blk, &live, &state, SlotState::Empty, true, &mut masks);
    assert_eq!(
        sys_plan.steps(),
        &[
            PlanStep::MapGpuSysRemote {
                pte_size: PteSize::Pte2M,
                kind: 0x00,
                volatile: true,
                prot: Protection::ReadWriteAtomic,
            },
            PlanStep::InvalidateAndReplay {
                replay: false,
                membar: InvalidateMembar::None,
            },
        ]
    );
    let vid_plan =
        plan_set_accessed_by_gpu(&blk, &live, &vram_state, SlotState::Empty, true, &mut masks);
    assert_eq!(
        vid_plan.steps(),
        &[
            PlanStep::MapGpuVid {
                pte_size: PteSize::Pte2M,
                kind: 0x06,
                volatile: false,
                prot: Protection::ReadWriteAtomic,
            },
            PlanStep::InvalidateAndReplay {
                replay: false,
                membar: InvalidateMembar::None,
            },
        ]
    );
}

#[test]
fn s5_block_prefetch_policy_64k_growth_preferred_and_min_faults() {
    let g = geometry(0x7f00_0000_0000, 2 * MIB);
    let blk = g.block(0).unwrap();
    let cfg = PrefetchConfig::DEFAULT;
    assert_eq!(cfg.threshold, 51);
    assert_eq!(cfg.min_faults, 1);
    assert_eq!(
        PrefetchConfig::validated(true, 101, 0),
        PrefetchConfig::DEFAULT
    );

    // 1. Single page fault in a 2 MiB block grows to the 64 KiB big page (16 pages -> 15 prefetched).
    let state = BlockResidency::empty();
    let pol = ManagedPolicy::default_policy();
    let mut info = BlockPrefetchInfo::default();
    let mut faulted = PageMask::empty();
    faulted.set(5);
    let mut out = PageMask::empty();
    let res = prefetch_get_hint_va_block(
        &cfg, &blk, &pol, &state, &mut info, GPU0, &faulted, None, &mut out,
    );
    assert_eq!(res, Some(GPU0));
    assert_eq!(out.weight(), 15);
    assert!(!out.test(5), "faulted page excluded from prefetch mask");
    assert!(out.test(0) && out.test(15) && !out.test(16));

    // 2. First-touch preferred location fast path populates the whole 2 MiB block (511 prefetched).
    let mut pref_pol = ManagedPolicy::default_policy();
    pref_pol.preferred_location = Some(GPU0);
    let mut info2 = BlockPrefetchInfo::default();
    let res2 = prefetch_get_hint_va_block(
        &cfg, &blk, &pref_pol, &state, &mut info2, GPU0, &faulted, None, &mut out,
    );
    assert_eq!(res2, Some(GPU0));
    assert_eq!(out.weight(), 511);

    // 3. Preferred location mismatch suppresses prefetching out of preferred location.
    let mut cpu_res_state = BlockResidency::empty();
    cpu_res_state.has_cpu_chunk = true;
    cpu_res_state.cpu_resident = full();
    let mut pref_cpu = ManagedPolicy::default_policy();
    pref_cpu.preferred_location = Some(CPU);
    let mut info3 = BlockPrefetchInfo::default();
    assert_eq!(
        prefetch_get_hint_va_block(
            &cfg,
            &blk,
            &pref_cpu,
            &cpu_res_state,
            &mut info3,
            GPU0,
            &faulted,
            None,
            &mut out
        ),
        None
    );

    // 4. min_faults = 2 suppresses first single-page fault, fires on second, and resets on processor switch.
    let cfg2 = PrefetchConfig::validated(true, 51, 2);
    let mut info4 = BlockPrefetchInfo::default();
    assert_eq!(
        prefetch_get_hint_va_block(
            &cfg2, &blk, &pol, &state, &mut info4, GPU0, &faulted, None, &mut out
        ),
        None
    );
    assert_eq!(info4.fault_migrations_to_last_proc, 1);
    let mut f2 = PageMask::empty();
    f2.set(20);
    assert_eq!(
        prefetch_get_hint_va_block(
            &cfg2, &blk, &pol, &state, &mut info4, GPU0, &f2, None, &mut out
        ),
        Some(GPU0)
    );
    // Switch to CPU resets counter to 0 before adding 1 -> gated again.
    assert_eq!(
        prefetch_get_hint_va_block(&cfg2, &blk, &pol, &state, &mut info4, CPU, &f2, None, &mut out),
        None
    );
    assert_eq!(info4.fault_migrations_to_last_proc, 1);

    // 5. Dense faults crossing 51% threshold grow to the entire 2 MiB block.
    let mut dense = PageMask::empty();
    for bp in 0..17 {
        dense.set(bp * PAGES_PER_BIG_PAGE);
    }
    let mut info5 = BlockPrefetchInfo::default();
    assert_eq!(
        prefetch_get_hint_va_block(
            &cfg, &blk, &pol, &state, &mut info5, GPU0, &dense, None, &mut out
        ),
        Some(GPU0)
    );
    assert_eq!(out.weight() + dense.weight(), PAGES_PER_BLOCK as u32);

    // 6. CPU prefetch excludes pages already CPU-resident AND CPU-mapped.
    let mut cpu_map_state = BlockResidency::empty();
    cpu_map_state.has_cpu_chunk = true;
    cpu_map_state.cpu_resident = PageMask::of_region(BlockRegion::new(0, 16));
    cpu_map_state.cpu_mapped = PageMask::of_region(BlockRegion::new(0, 8));
    let mut f_cpu = PageMask::empty();
    f_cpu.set(9);
    let mut info6 = BlockPrefetchInfo::default();
    assert_eq!(
        prefetch_get_hint_va_block(
            &cfg,
            &blk,
            &pol,
            &cpu_map_state,
            &mut info6,
            CPU,
            &f_cpu,
            None,
            &mut out
        ),
        Some(CPU)
    );
    for p in 0..8 {
        assert!(!out.test(p), "already CPU-mapped page {p} excluded");
    }
    assert!(out.test(8) && !out.test(9) && out.test(15));

    // 7. Partial edge block unaligned to 64 KiB (starts at +5 pages = 0x5000, ends at +64 pages = 0x40000):
    // full 64 KiB big pages [16, 32), [32, 48), [48, 64) align to true 64 KiB VA boundaries via bitmap_tree.offset=5!
    let unaligned_g = geometry(0x7f00_0000_5000, 59 * PAGE_SIZE);
    let unaligned_blk = unaligned_g.block(0).unwrap();
    assert_eq!(unaligned_blk.window_page(0), 5);
    assert_eq!(
        big_page_region_subset(&unaligned_blk, unaligned_blk.region()),
        BlockRegion::new(11, 59)
    );
    let mut f_big = PageMask::empty();
    f_big.set(20); // window page 20 (inside 64 KiB-aligned big page [16, 32))
    let mut info7 = BlockPrefetchInfo::default();
    assert_eq!(
        prefetch_get_hint_va_block(
            &cfg,
            &unaligned_blk,
            &pol,
            &state,
            &mut info7,
            GPU0,
            &f_big,
            None,
            &mut out
        ),
        Some(GPU0)
    );
    assert_eq!(
        out.weight(),
        15,
        "64 KiB big page [16, 32) minus faulted page 20"
    );
    for p in 16..32 {
        assert_eq!(out.test(p), p != 20, "window page {p}");
    }
    assert!(!out.test(15) && !out.test(32));
    // And a fault in the unaligned prefix [5, 16) follows stock's compute_prefetch_region clamp
    // (uvm_perf_prefetch.c:124-127: first < offset clamps to offset=5 -> block [5, 11) -> window [10, 16)).
    let mut f_prefix = PageMask::empty();
    f_prefix.set(7);
    let mut info7b = BlockPrefetchInfo::default();
    assert_eq!(
        prefetch_get_hint_va_block(
            &cfg,
            &unaligned_blk,
            &pol,
            &state,
            &mut info7b,
            GPU0,
            &f_prefix,
            None,
            &mut out
        ),
        Some(GPU0)
    );
    assert_eq!(out.weight(), 6);
    for p in 10..16 {
        assert!(out.test(p), "window page {p}");
    }

    // 8. Wrapping CE payload tracker arithmetic near u64::MAX.
    assert!(ce_payload_reached(0, 0));
    assert!(ce_payload_reached(10, 10));
    assert!(ce_payload_reached(11, 10));
    assert!(!ce_payload_reached(9, 10));
    assert!(ce_payload_reached(0, u64::MAX));
    assert!(!ce_payload_reached(u64::MAX - 1, u64::MAX));
}

#[test]
fn s5_2m_merge_from_partial_4k_fills_full_mask_for_both_vid_and_sys() {
    let g = geometry(0x7f00_0000_0000, 2 * MIB);
    let blk = g.block(0).unwrap();
    let win = blk.window();
    let live = blk.window_mask();
    let first_half = PageMask::of_region(BlockRegion::new(0, 256));
    let second_half = live.and_not(&first_half);
    let chunk = VramChunk::new(0, 11, 0x2_0000_0000);

    // 1. Normal VRAM path: pages 0..256 already GPU-resident & 4K VID-mapped (SlotState::Table);
    //    target = 256..512 triggers 2 MiB merge. masks.gpu_map_vid MUST be full() so map_window writes Pte2M!
    let mut state = BlockResidency::empty();
    state.vram_chunk = Some(chunk);
    state.gpu_resident = first_half;
    state.gpu_mapped_vid = first_half;
    let mut tree = FakeTree::default();
    let r0 = map_window(&mut tree, win, &first_half, None, &|p| {
        make_vid_pte(
            chunk.phys_base + p as u64 * PAGE_SIZE,
            Protection::ReadWriteAtomic,
        )
    })
    .unwrap();
    assert_eq!(r0, MapResult::Mapped4K);
    assert_eq!(tree.slot(win), SlotState::Table);

    let ctx = GpuMigrateContext {
        uvm_ch_valid: true,
        pool_has_chunk: true,
        target_slot: tree.slot(win),
        target_mapped: window_mask_mapped(&tree, win, &second_half),
        is_fault_service: true,
        can_sys_2m: true,
    };
    let mut masks = PlanMasks::empty();
    let plan = plan_make_resident_gpu(&blk, &live, &second_half, &state, &ctx, &mut masks);
    assert_eq!(plan.outcome(), PlanOutcome::Planned);
    assert!(plan.steps().contains(&PlanStep::MergePrepare2M));
    assert!(plan.steps().contains(&PlanStep::MapGpuVid {
        pte_size: PteSize::Pte2M,
        kind: 0x06,
        volatile: false,
        prot: Protection::ReadWriteAtomic,
    }));
    assert!(
        masks.gpu_map_vid.is_full(),
        "2M merge must fill full window mask, not only newly faulted half"
    );
    // Execute merge + mandatory TLB invalidate + map_window against FakeTree and verify real Pte2M covering all 512 pages.
    unmap_window(&mut tree, win, &full());
    merge_prepare(&mut tree, win);
    assert!(tree.pending_merge_inval.contains(&win));
    let inv_before = tree.invalidates;
    tree.invalidate();
    assert_eq!(tree.invalidates, inv_before + 1);
    let res = map_window(
        &mut tree,
        win,
        &masks.gpu_map_vid,
        Some(make_vid_pte(chunk.phys_base, Protection::ReadWriteAtomic)),
        &|p| {
            make_vid_pte(
                chunk.phys_base + p as u64 * PAGE_SIZE,
                Protection::ReadWriteAtomic,
            )
        },
    )
    .unwrap();
    assert_eq!(res, MapResult::Mapped2M);
    for p in 0..PAGES_PER_BLOCK {
        assert_eq!(
            translation(&tree, win, p),
            Some(make_vid_pte(
                chunk.phys_base + p as u64 * PAGE_SIZE,
                Protection::ReadWriteAtomic
            )),
            "page {p} lost translation after 2M VID merge"
        );
    }

    // 2. Pool-empty sysmem fallback path: pages 0..256 already CPU-resident & 4K SYS-mapped (Table);
    //    target = 256..512 triggers 2 MiB SYS merge. masks.gpu_map_sys MUST be full()!
    let mut sys_state = BlockResidency::empty();
    sys_state.has_cpu_chunk = true;
    sys_state.cpu_chunk_order9 = true;
    sys_state.cpu_resident = first_half;
    sys_state.gpu_mapped_sys = first_half;
    let mut sys_tree = FakeTree::default();
    map_window(&mut sys_tree, win, &first_half, None, &|p| {
        make_sys_pte(
            0x3_0000_0000 + p as u64 * PAGE_SIZE,
            Protection::ReadWriteAtomic,
        )
    })
    .unwrap();
    assert_eq!(sys_tree.slot(win), SlotState::Table);

    let fb_ctx = GpuMigrateContext {
        uvm_ch_valid: true,
        pool_has_chunk: false,
        target_slot: sys_tree.slot(win),
        target_mapped: window_mask_mapped(&sys_tree, win, &second_half),
        is_fault_service: true,
        can_sys_2m: true,
    };
    let fb_plan =
        plan_make_resident_gpu(&blk, &live, &second_half, &sys_state, &fb_ctx, &mut masks);
    assert_eq!(fb_plan.outcome(), PlanOutcome::PoolEmptySysmemFallback);
    assert!(fb_plan.steps().contains(&PlanStep::MergePrepare2M));
    assert!(fb_plan.steps().contains(&PlanStep::MapGpuSysRemote {
        pte_size: PteSize::Pte2M,
        kind: 0x00,
        volatile: true,
        prot: Protection::ReadWriteAtomic,
    }));
    assert!(masks.gpu_map_sys.is_full());
    unmap_window(&mut sys_tree, win, &full());
    merge_prepare(&mut sys_tree, win);
    assert!(sys_tree.pending_merge_inval.contains(&win));
    let sys_inv_before = sys_tree.invalidates;
    sys_tree.invalidate();
    assert_eq!(sys_tree.invalidates, sys_inv_before + 1);
    let sys_res = map_window(
        &mut sys_tree,
        win,
        &masks.gpu_map_sys,
        Some(make_sys_pte(0x3_0000_0000, Protection::ReadWriteAtomic)),
        &|p| {
            make_sys_pte(
                0x3_0000_0000 + p as u64 * PAGE_SIZE,
                Protection::ReadWriteAtomic,
            )
        },
    )
    .unwrap();
    assert_eq!(sys_res, MapResult::Mapped2M);
    for p in 0..PAGES_PER_BLOCK {
        assert_eq!(
            translation(&sys_tree, win, p),
            Some(make_sys_pte(
                0x3_0000_0000 + p as u64 * PAGE_SIZE,
                Protection::ReadWriteAtomic
            )),
            "page {p} lost translation after 2M SYS merge"
        );
    }
}

#[test]
fn s5_second_empty_va_space_tree_maps_already_mapped_block() {
    let g = geometry(0x7f00_0000_0000, 2 * MIB);
    let blk = g.block(0).unwrap();
    let live = blk.window_mask();
    let mut one_page = PageMask::empty();
    one_page.set(17);

    // Block already fully GPU-resident & mapped in Tree A (`gpu_mapped_vid = full`),
    // while Tree B has `target_slot == SlotState::Empty`.
    let mut vid_state = BlockResidency::empty();
    vid_state.vram_chunk = Some(VramChunk::new(0, 5, 0x4_0000_0000));
    vid_state.gpu_resident = live;
    vid_state.gpu_mapped_vid = live;

    let mut masks = PlanMasks::empty();
    let tree_b_ctx = GpuMigrateContext {
        uvm_ch_valid: true,
        pool_has_chunk: true,
        target_slot: SlotState::Empty,
        target_mapped: false,
        is_fault_service: true,
        can_sys_2m: true,
    };
    let p_vid = plan_make_resident_gpu(&blk, &live, &one_page, &vid_state, &tree_b_ctx, &mut masks);
    assert_eq!(p_vid.outcome(), PlanOutcome::Planned);
    assert_eq!(
        p_vid.steps(),
        &[
            PlanStep::MapGpuVid {
                pte_size: PteSize::Pte2M,
                kind: 0x06,
                volatile: false,
                prot: Protection::ReadWriteAtomic,
            },
            PlanStep::InvalidateAndReplay {
                replay: true,
                membar: InvalidateMembar::None,
            },
        ]
    );
    assert!(masks.gpu_map_vid.is_full());

    // SET_ACCESSED_BY on Tree B (`SlotState::Empty`) must map (NOT NoOp!).
    let p_acc =
        plan_set_accessed_by_gpu(&blk, &live, &vid_state, SlotState::Empty, true, &mut masks);
    assert_eq!(p_acc.outcome(), PlanOutcome::Planned);
    assert_eq!(
        p_acc.steps(),
        &[
            PlanStep::MapGpuVid {
                pte_size: PteSize::Pte2M,
                kind: 0x06,
                volatile: false,
                prot: Protection::ReadWriteAtomic,
            },
            PlanStep::InvalidateAndReplay {
                replay: false,
                membar: InvalidateMembar::None,
            },
        ]
    );
    assert!(masks.gpu_map_vid.is_full());

    // Same on Tree A (`SlotState::Pte2M`) -> genuinely already mapped, so duplicate fault only replays and
    // SET_ACCESSED_BY is NoOp!
    let pte_2m_vid = make_vid_pte(0x4_0000_0000, Protection::ReadWriteAtomic);
    let tree_a_ctx = GpuMigrateContext {
        target_slot: SlotState::Pte2M(pte_2m_vid),
        target_mapped: true,
        ..tree_b_ctx
    };
    let p_dup = plan_make_resident_gpu(&blk, &live, &one_page, &vid_state, &tree_a_ctx, &mut masks);
    assert_eq!(
        p_dup.steps(),
        &[PlanStep::InvalidateAndReplay {
            replay: true,
            membar: InvalidateMembar::None,
        }]
    );
    let p_acc_dup = plan_set_accessed_by_gpu(
        &blk,
        &live,
        &vid_state,
        SlotState::Pte2M(pte_2m_vid),
        true,
        &mut masks,
    );
    assert_eq!(p_acc_dup.outcome(), PlanOutcome::NoOp);

    // Pool-empty sysmem fallback on Tree B (`SlotState::Empty`) when Tree A already mapped all 512 pages SYS.
    let mut sys_state = BlockResidency::empty();
    sys_state.has_cpu_chunk = true;
    sys_state.cpu_chunk_order9 = true;
    sys_state.cpu_resident = live;
    sys_state.gpu_mapped_sys = live;
    let fb_b_ctx = GpuMigrateContext {
        pool_has_chunk: false,
        target_slot: SlotState::Empty,
        ..tree_b_ctx
    };
    let p_sys = plan_make_resident_gpu(&blk, &live, &one_page, &sys_state, &fb_b_ctx, &mut masks);
    assert_eq!(p_sys.outcome(), PlanOutcome::PoolEmptySysmemFallback);
    assert_eq!(
        p_sys.steps(),
        &[
            PlanStep::KickVramPoolRefill,
            PlanStep::MapGpuSysRemote {
                pte_size: PteSize::Pte2M,
                kind: 0x00,
                volatile: true,
                prot: Protection::ReadWriteAtomic,
            },
            PlanStep::InvalidateAndReplay {
                replay: true,
                membar: InvalidateMembar::None,
            },
        ]
    );
    assert!(masks.gpu_map_sys.is_full());
}

#[test]
fn s5_session_stop_preserves_healthy_cpu_block_with_idle_vram_chunk() {
    let g = geometry(0x7f00_0000_0000, 2 * MIB);
    let blk = g.block(0).unwrap();
    let live = blk.window_mask();

    // Block previously visited VRAM (retaining an idle vram_chunk per S5 chunk lifetime),
    // then migrated back to CPU (`cpu_resident = full`, `gpu_resident = empty`).
    let mut state = BlockResidency::empty();
    state.vram_chunk = Some(VramChunk::new(0, 9, 0x5_0000_0000));
    state.has_cpu_chunk = true;
    state.cpu_chunk_order9 = true;
    state.cpu_resident = live;
    state.cpu_mapped = live;
    state.gpu_mapped_sys = live;
    assert_eq!(state.check_invariants(), Ok(()));

    // Session stop drops the idle vram_chunk and zaps mappings, but MUST NOT mark intact CPU data lost!
    state.mark_lost_on_session_stop(true);
    assert!(!state.lost_on_session_stop);
    assert_eq!(state.vram_chunk, None);
    assert_eq!(state.cpu_resident, live);
    assert!(state.cpu_mapped.is_empty());
    assert!(state.gpu_mapped_sys.is_empty());
    assert_eq!(state.check_invariants(), Ok(()));
    assert_eq!(state.page_residency(0, 0, 1), Some((CPU, 1)));

    // Future CPU fault cleanly re-inserts the intact CPU pages (NO false SIGBUS!).
    let mut masks = PlanMasks::empty();
    let cpu_ctx = CpuMigrateContext {
        uvm_ch_valid: false,
        map_cpu: true,
        account: true,
    };
    let plan = plan_make_resident_cpu(&blk, &live, &live, &state, &cpu_ctx, &mut masks);
    assert_eq!(plan.outcome(), PlanOutcome::Planned);
    assert_eq!(
        plan.steps(),
        &[PlanStep::InsertCpuPages { major_fault: false }]
    );

    // Contrast: a block with live VRAM-resident data IS marked lost, clears gpu_resident + vram_chunk
    // so check_invariants() stays Ok(()), reports None residency, and SIGBUSes on CPU fault.
    let mut vram_state = BlockResidency::empty();
    vram_state.vram_chunk = Some(VramChunk::new(0, 10, 0x6_0000_0000));
    vram_state.gpu_resident = live;
    vram_state.gpu_mapped_vid = live;
    vram_state.mark_lost_on_session_stop(true);
    assert!(vram_state.lost_on_session_stop);
    assert_eq!(vram_state.vram_chunk, None);
    assert!(vram_state.gpu_resident.is_empty());
    assert_eq!(vram_state.check_invariants(), Ok(()));
    assert_eq!(vram_state.page_residency(0, 0, 1), None);
    let sigbus = plan_make_resident_cpu(&blk, &live, &live, &vram_state, &cpu_ctx, &mut masks);
    assert_eq!(sigbus.outcome(), PlanOutcome::Sigbus);
    assert!(sigbus.is_empty());
}

/// Multi-seed invariant fuzz of the S5 migration & teardown planners (`plan_make_resident_gpu`,
/// `plan_make_resident_cpu`, `plan_block_teardown`, `plan_set_accessed_by_gpu`) plus `UvmPmmPool` and `FakeTree`
/// across 300 seeds x 64 ops (19,200+ operations), checking:
/// - exact step ordering: `revoke -> populate/copy -> wait -> update_residency -> [merge_prepare] -> map -> replay`;
/// - isolation / zero-or-copy-before-map (I3): no mapped page ever reads stale poison (`0xDEAD_BEEF`);
/// - I1: no CPU mapping ever exists concurrently with VRAM residency (checked after every single step);
/// - I2: no CE copy/zero runs while any CPU or GPU mapping still points at a page leaving its source;
/// - I4: nothing freed before invalidate `Done` + `UvmCh` tracker passed; after `UvmCh::Invalid`, ZERO VRAM chunks
///   ever return to RM `Table`, and every CPU fault on a VRAM-resident block returns `Sigbus`;
/// - pool-empty fallback services faults cleanly via remote sysmem map + refill kick.
#[test]
fn fuzz_s5_planner_invariants() {
    const POISON: u32 = 0xDEAD_BEEF;

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
    enum Phase {
        Revoke = 0,
        Ensure = 1,
        CeAndWait = 2,
        UpdateResidency = 3,
        MergePrepare = 4,
        Map = 5,
        InvalidateReplay = 6,
    }

    let assert_tree_matches_state =
        |tree: &FakeTree, win: u64, state: &BlockResidency, ctx: &str| {
            for p in 0..PAGES_PER_BLOCK {
                let tr = translation(tree, win, p);
                let want_vid = state.gpu_mapped_vid.test(p);
                let want_sys = state.gpu_mapped_sys.test(p);
                assert!(
                    !(want_vid && want_sys),
                    "{ctx}: page {p} mapped both VID and SYS"
                );
                match (want_vid, want_sys, tr) {
                    (true, false, Some(pte)) => {
                        assert_eq!(
                            pte & (3 << 1),
                            mmu_v2::PTE_APERTURE_VIDEO_MEMORY,
                            "{ctx}: page {p}"
                        );
                        assert_eq!(pte & mmu_v2::PTE_VOL_TRUE, 0, "{ctx}: page {p} VID cached");
                        assert_eq!(pte >> 56, PTE_KIND_GENERIC_MEMORY, "{ctx}: page {p}");
                    }
                    (false, true, Some(pte)) => {
                        assert_eq!(
                            pte & (3 << 1),
                            mmu_v2::PTE_APERTURE_SYSTEM_COHERENT_MEMORY,
                            "{ctx}: page {p}"
                        );
                        assert_eq!(
                            pte & mmu_v2::PTE_VOL_TRUE,
                            mmu_v2::PTE_VOL_TRUE,
                            "{ctx}: page {p} SYS volatile"
                        );
                    }
                    (false, false, None) => {}
                    other => panic!("{ctx}: page {p} hardware translation mismatch: {other:?}"),
                }
            }
        };

    let mut seed = 0x55a5_f00d_c0de_1337u64;
    let mut cov_gpu_vram = 0u64;
    let mut cov_cpu_mig = 0u64;
    let mut cov_merge_2m = 0u64;
    let mut cov_pool_empty_fallback = 0u64;
    let mut cov_invalid_sigbus = 0u64;
    let mut cov_session_stop_sigbus = 0u64;
    let mut cov_failed_flush_quarantine = 0u64;
    let mut cov_deferred_teardown = 0u64;
    let mut cov_accessed_by = 0u64;

    for round in 0..300u64 {
        let partial_edge = round % 5 == 0;
        let g = if partial_edge {
            geometry(0x7f00_0010_0000, MIB)
        } else {
            geometry(0x7f00_0000_0000, 2 * MIB)
        };
        let blk = g.block(0).unwrap();
        let win = blk.window();
        let mut live = blk.window_mask();

        let cap_mb = match round % 4 {
            0 => 4, // tiny cap (2 chunks) -> forces frequent pool-empty fallbacks!
            1 => 16,
            _ => 64,
        };
        let mut pool = UvmPmmPool::new(cap_mb);
        let mut next_slab_id = 1u32;
        let mut rm_returned_after_invalid = 0u32;
        let mut uvm_ch_valid = true;
        let mut uvm_ch_submitted = 0u64;
        let mut uvm_ch_completed = 0u64;

        // Pre-fill some chunks.
        let init_fill = (rng(&mut seed) as usize % 4).min(pool.refill_budget());
        for _ in 0..init_fill {
            let id = next_slab_id;
            next_slab_id += 1;
            pool.push_refilled(VramChunk::new(
                0,
                id,
                0x1_0000_0000 + u64::from(id) * VA_BLOCK_SIZE,
            ))
            .unwrap();
        }

        let mut state = BlockResidency::empty();
        let mut tree = FakeTree::default();
        let mut masks = PlanMasks::empty();
        let mut logical = [0u32; PAGES_PER_BLOCK];
        let mut cpu_mem = [POISON; PAGES_PER_BLOCK];
        let mut vram_mem = [POISON; PAGES_PER_BLOCK];

        for step_idx in 0..64u64 {
            let r = rng(&mut seed);
            let op = r % 10;

            // Random window-relative target subset inside `live`.
            let target = if r & (1 << 12) != 0 {
                live
            } else {
                let win_first = blk.window_page(0);
                let n = blk.num_pages();
                let a = win_first + ((r >> 16) as usize % n);
                let len = 1 + ((r >> 25) as usize % n.min(64));
                PageMask::of_region(BlockRegion::new(a, (a + len).min(win_first + n))).and(&live)
            };

            match op {
                // Background refill work item (runs only when healthy).
                0 => {
                    if !pool.is_invalid() && pool.needs_refill() {
                        let budget = pool.refill_budget().min(4);
                        for _ in 0..budget {
                            let id = next_slab_id;
                            next_slab_id += 1;
                            pool.push_refilled(VramChunk::new(
                                0,
                                id,
                                0x1_0000_0000 + u64::from(id) * VA_BLOCK_SIZE,
                            ))
                            .unwrap();
                        }
                    }
                }
                // GPU fault or UVM_MIGRATE to GPU.
                1..=3 => {
                    let is_fault = op != 3;
                    let target_live = target.and(&live);
                    let ctx = GpuMigrateContext {
                        uvm_ch_valid,
                        pool_has_chunk: pool.free_count() > 0,
                        target_slot: tree.slot(win),
                        target_mapped: window_mask_mapped(&tree, win, &target_live),
                        is_fault_service: is_fault,
                        can_sys_2m: true,
                    };
                    let plan =
                        plan_make_resident_gpu(&blk, &live, &target, &state, &ctx, &mut masks);

                    if state.lost_on_session_stop {
                        assert_eq!(plan.outcome(), PlanOutcome::LostOnSessionStop);
                        continue;
                    }
                    if !uvm_ch_valid {
                        assert_eq!(plan.outcome(), PlanOutcome::ChannelInvalid);
                        continue;
                    }

                    // Verify strict monotonic phase order across the entire plan.
                    let mut last_phase: Option<Phase> = None;
                    let mut saw_ce_wait = false;
                    let mut saw_merge_prepare = false;
                    for &s in plan.steps() {
                        let phase = match s {
                            PlanStep::UnmapCpu { .. } | PlanStep::RevokeGpuRemote { .. } => {
                                Phase::Revoke
                            }
                            PlanStep::EnsureVramChunk { .. }
                            | PlanStep::KickVramPoolRefill
                            | PlanStep::EnsureCpuChunk { .. } => Phase::Ensure,
                            PlanStep::CePopulateAndWait { .. } => Phase::CeAndWait,
                            PlanStep::UpdateResidencyGpu | PlanStep::UpdateResidencyCpu { .. } => {
                                Phase::UpdateResidency
                            }
                            PlanStep::MergePrepare2M => Phase::MergePrepare,
                            PlanStep::MapGpuVid { .. } | PlanStep::MapGpuSysRemote { .. } => {
                                Phase::Map
                            }
                            PlanStep::InvalidateAndReplay { .. } => Phase::InvalidateReplay,
                            other => panic!("unexpected step in GPU plan: {other:?}"),
                        };
                        if let Some(prev) = last_phase {
                            assert!(
                                prev <= phase,
                                "round {round} step {step_idx}: out-of-order {prev:?} -> {phase:?}"
                            );
                        }
                        last_phase = Some(phase);

                        match s {
                            PlanStep::UnmapCpu { .. } => {
                                state.apply_unmap_cpu(&masks.cpu_unmap);
                            }
                            PlanStep::RevokeGpuRemote {
                                ack_globally,
                                sysmembar,
                                ..
                            } => {
                                assert!(
                                    ack_globally && sysmembar,
                                    "I2 downgrade requires ACK_GLOBALLY|SYSMEMBAR"
                                );
                                unmap_window(&mut tree, win, &masks.gpu_revoke);
                                state.apply_revoke_gpu_sys(&masks.gpu_revoke);
                            }
                            PlanStep::EnsureVramChunk { .. } => {
                                let c = pool.pop_chunk().expect("pool_has_chunk was true");
                                // Fresh VRAM chunk is poisoned with stale bytes (zero=false from RM!).
                                vram_mem.fill(POISON);
                                state.apply_vram_chunk(c);
                            }
                            PlanStep::KickVramPoolRefill => {
                                cov_pool_empty_fallback += 1;
                            }
                            PlanStep::EnsureCpuChunk {
                                allocate,
                                zero_nowhere,
                                order9,
                                ..
                            } => {
                                if allocate {
                                    cpu_mem.fill(POISON);
                                    state.apply_cpu_chunk(order9);
                                }
                                if zero_nowhere {
                                    for (p, slot) in cpu_mem.iter_mut().enumerate() {
                                        if masks.zero_pages.test(p) {
                                            *slot = 0;
                                        }
                                    }
                                }
                            }
                            PlanStep::CePopulateAndWait { .. } => {
                                // I1 & I2: no CPU mapping and no GPU remote mapping may point at pages being populated!
                                assert!(
                                    !state.cpu_mapped.intersects(&masks.residency_migrated),
                                    "I1/I2 violated before CE populate"
                                );
                                assert!(
                                    !state.gpu_mapped_sys.intersects(&masks.residency_migrated),
                                    "I2 violated: remote SYS PTE still live before CE copy"
                                );
                                uvm_ch_submitted += 1;
                                for p in 0..PAGES_PER_BLOCK {
                                    if masks.zero_pages.test(p) {
                                        vram_mem[p] = 0;
                                    }
                                    if masks.copy_pages.test(p) {
                                        assert_ne!(
                                            cpu_mem[p], POISON,
                                            "copied uninitialized CPU page {p}"
                                        );
                                        vram_mem[p] = cpu_mem[p];
                                    }
                                }
                                uvm_ch_completed = uvm_ch_submitted;
                                saw_ce_wait = true;
                            }
                            PlanStep::UpdateResidencyGpu => {
                                assert!(saw_ce_wait, "I3: residency updated before CE wait");
                                state.apply_residency_gpu(
                                    &masks.residency_migrated,
                                    uvm_ch_submitted,
                                    1,
                                );
                                cov_gpu_vram += 1;
                            }
                            PlanStep::UpdateResidencyCpu { .. } => {
                                state.apply_residency_cpu(&masks.residency_migrated, None, 1);
                            }
                            PlanStep::MergePrepare2M => {
                                assert_eq!(tree.slot(win), SlotState::Table);
                                unmap_window(&mut tree, win, &full());
                                merge_prepare(&mut tree, win);
                                assert_eq!(tree.slot(win), SlotState::Empty);
                                assert!(tree.pending_merge_inval.contains(&win));
                                tree.invalidate();
                                saw_merge_prepare = true;
                                cov_merge_2m += 1;
                            }
                            PlanStep::MapGpuVid {
                                pte_size,
                                kind,
                                volatile,
                                prot,
                            } => {
                                assert_eq!(kind, 0x06);
                                assert!(!volatile);
                                assert_eq!(prot, Protection::ReadWriteAtomic);
                                let chunk = state
                                    .vram_chunk
                                    .expect("VRAM chunk required before MapGpuVid");
                                // I3 isolation: every page being mapped MUST have exact logical data (never POISON)!
                                for p in 0..PAGES_PER_BLOCK {
                                    if masks.gpu_map_vid.test(p) {
                                        assert_ne!(
                                            vram_mem[p], POISON,
                                            "I3 violated: mapped stale VRAM page {p}"
                                        );
                                        assert_eq!(
                                            vram_mem[p], logical[p],
                                            "VRAM data mismatch page {p}"
                                        );
                                    }
                                }
                                let pte_2m = (pte_size == PteSize::Pte2M)
                                    .then(|| make_vid_pte(chunk.phys_base, prot));
                                if pte_size == PteSize::Pte2M && tree.slot(win) == SlotState::Table
                                {
                                    assert!(
                                        saw_merge_prepare,
                                        "2M over Table without MergePrepare2M"
                                    );
                                }
                                let res =
                                    map_window(&mut tree, win, &masks.gpu_map_vid, pte_2m, &|p| {
                                        make_vid_pte(chunk.phys_base + p as u64 * PAGE_SIZE, prot)
                                    })
                                    .unwrap();
                                assert_ne!(
                                    res,
                                    MapResult::NeedsMerge,
                                    "planner missed MergePrepare2M"
                                );
                                if pte_size == PteSize::Pte2M {
                                    assert_eq!(
                                        res,
                                        MapResult::Mapped2M,
                                        "round {round} step {step_idx}: VID Pte2M fell back to {res:?}"
                                    );
                                }
                                state.apply_map_gpu_vid(&masks.gpu_map_vid);
                            }
                            PlanStep::MapGpuSysRemote {
                                pte_size,
                                volatile,
                                prot,
                                ..
                            } => {
                                assert!(volatile);
                                for p in 0..PAGES_PER_BLOCK {
                                    if masks.gpu_map_sys.test(p) {
                                        assert_ne!(
                                            cpu_mem[p], POISON,
                                            "I3 violated: mapped stale sysmem page {p}"
                                        );
                                        assert_eq!(
                                            cpu_mem[p], logical[p],
                                            "sysmem data mismatch page {p}"
                                        );
                                    }
                                }
                                let pte_2m = (pte_size == PteSize::Pte2M)
                                    .then(|| make_sys_pte(0x3_0000_0000, prot));
                                let res =
                                    map_window(&mut tree, win, &masks.gpu_map_sys, pte_2m, &|p| {
                                        make_sys_pte(0x3_0000_0000 + p as u64 * PAGE_SIZE, prot)
                                    })
                                    .unwrap();
                                assert_ne!(res, MapResult::NeedsMerge);
                                if pte_size == PteSize::Pte2M {
                                    assert_eq!(
                                        res,
                                        MapResult::Mapped2M,
                                        "round {round} step {step_idx}: SYS Pte2M fell back to {res:?}"
                                    );
                                }
                                state.apply_map_gpu_sys(&masks.gpu_map_sys);
                            }
                            PlanStep::InvalidateAndReplay { .. } => {}
                            _ => unreachable!(),
                        }
                        // Invariant I1 & residency invariants checked after EVERY SINGLE STEP!
                        assert_eq!(
                            state.check_invariants(),
                            Ok(()),
                            "round {round} step {step_idx}: invariant broken after {s:?}"
                        );
                    }
                    assert_tree_matches_state(&tree, win, &state, "after GPU plan");

                    // GPU writes a fresh non-poison value to one mapped page to prove data survives migrations!
                    if let Some(p) = (0..PAGES_PER_BLOCK)
                        .find(|p| state.gpu_mapped_vid.test(*p) || state.gpu_mapped_sys.test(*p))
                    {
                        let val = ((round << 16) ^ (step_idx << 4) ^ (p as u64)) as u32 | 1;
                        if val != POISON {
                            logical[p] = val;
                            if state.gpu_mapped_vid.test(p) {
                                vram_mem[p] = val;
                            } else {
                                cpu_mem[p] = val;
                            }
                        }
                    }
                }
                // CPU fault or UVM_MIGRATE to CPU.
                4 | 5 => {
                    let ctx = CpuMigrateContext {
                        uvm_ch_valid,
                        map_cpu: true,
                        account: true,
                    };
                    let plan =
                        plan_make_resident_cpu(&blk, &live, &target, &state, &ctx, &mut masks);

                    if state.lost_on_session_stop {
                        assert_eq!(plan.outcome(), PlanOutcome::Sigbus);
                        assert!(plan.is_empty());
                        cov_session_stop_sigbus += 1;
                        continue;
                    }
                    if !uvm_ch_valid && target.intersects(&state.gpu_resident) {
                        assert_eq!(plan.outcome(), PlanOutcome::Sigbus);
                        assert!(plan.is_empty());
                        cov_invalid_sigbus += 1;
                        continue;
                    }

                    let mut last_phase: Option<Phase> = None;
                    let mut saw_ce_wait = false;
                    let mut expected_ce = false;
                    for &s in plan.steps() {
                        let phase = match s {
                            PlanStep::RevokeGpuVid { .. } => Phase::Revoke,
                            PlanStep::EnsureCpuChunk { .. } => Phase::Ensure,
                            PlanStep::CeCopyToCpuAndWait { .. } => Phase::CeAndWait,
                            PlanStep::UpdateResidencyCpu { .. } => Phase::UpdateResidency,
                            PlanStep::InsertCpuPages { .. } => Phase::Map,
                            other => panic!("unexpected step in CPU plan: {other:?}"),
                        };
                        if let Some(prev) = last_phase {
                            assert!(prev <= phase, "CPU plan out-of-order {prev:?} -> {phase:?}");
                        }
                        last_phase = Some(phase);

                        match s {
                            PlanStep::RevokeGpuVid {
                                ack_globally,
                                sysmembar,
                                ..
                            } => {
                                assert!(ack_globally && sysmembar);
                                unmap_window(&mut tree, win, &masks.gpu_revoke);
                                state.apply_revoke_gpu_vid(&masks.gpu_revoke);
                            }
                            PlanStep::EnsureCpuChunk {
                                allocate,
                                zero_nowhere,
                                order9,
                                ..
                            } => {
                                if allocate {
                                    cpu_mem.fill(POISON);
                                    state.apply_cpu_chunk(order9);
                                }
                                if zero_nowhere {
                                    for (p, slot) in cpu_mem.iter_mut().enumerate() {
                                        if masks.zero_pages.test(p) {
                                            *slot = 0;
                                        }
                                    }
                                }
                            }
                            PlanStep::CeCopyToCpuAndWait { .. } => {
                                expected_ce = true;
                                assert!(
                                    !state.gpu_mapped_vid.intersects(&masks.copy_pages),
                                    "I2: VID PTE still live before D2H CE copy"
                                );
                                uvm_ch_submitted += 1;
                                for p in 0..PAGES_PER_BLOCK {
                                    if masks.copy_pages.test(p) {
                                        assert_ne!(
                                            vram_mem[p], POISON,
                                            "copied stale VRAM page {p}"
                                        );
                                        cpu_mem[p] = vram_mem[p];
                                    }
                                }
                                uvm_ch_completed = uvm_ch_submitted;
                                saw_ce_wait = true;
                            }
                            PlanStep::UpdateResidencyCpu { .. } => {
                                if expected_ce {
                                    assert!(saw_ce_wait);
                                }
                                state.apply_residency_cpu(
                                    &masks.residency_migrated,
                                    expected_ce.then_some(uvm_ch_submitted),
                                    1,
                                );
                                if expected_ce {
                                    cov_cpu_mig += 1;
                                }
                            }
                            PlanStep::InsertCpuPages { major_fault } => {
                                assert_eq!(major_fault, expected_ce);
                                assert!(
                                    !state.gpu_resident.intersects(&masks.cpu_insert),
                                    "I1 violated: CPU insert on GPU-resident page"
                                );
                                for p in 0..PAGES_PER_BLOCK {
                                    if masks.cpu_insert.test(p) {
                                        assert_ne!(
                                            cpu_mem[p], POISON,
                                            "I3: CPU inserted uninitialized page {p}"
                                        );
                                        assert_eq!(
                                            cpu_mem[p], logical[p],
                                            "CPU data mismatch page {p}"
                                        );
                                    }
                                }
                                state.apply_insert_cpu(&masks.cpu_insert);
                            }
                            _ => unreachable!(),
                        }
                        assert_eq!(
                            state.check_invariants(),
                            Ok(()),
                            "round {round} step {step_idx}: CPU invariant broken after {s:?}"
                        );
                    }
                    assert_tree_matches_state(&tree, win, &state, "after CPU plan");

                    // CPU writes a fresh value through its CPU mapping.
                    if let Some(p) = (0..PAGES_PER_BLOCK).find(|p| state.cpu_mapped.test(*p)) {
                        let val = ((round << 12) ^ (step_idx << 5) ^ (p as u64) ^ 0x55) as u32 | 1;
                        if val != POISON {
                            logical[p] = val;
                            cpu_mem[p] = val;
                        }
                    }
                }
                // SET_ACCESSED_BY(GPU)
                6 => {
                    if !state.lost_on_session_stop && uvm_ch_valid {
                        let plan = plan_set_accessed_by_gpu(
                            &blk,
                            &live,
                            &state,
                            tree.slot(win),
                            true,
                            &mut masks,
                        );
                        for &s in plan.steps() {
                            match s {
                                PlanStep::MergePrepare2M => {
                                    unmap_window(&mut tree, win, &full());
                                    merge_prepare(&mut tree, win);
                                    tree.invalidate();
                                }
                                PlanStep::MapGpuVid { pte_size, prot, .. } => {
                                    let c = state.vram_chunk.unwrap();
                                    let pte_2m = (pte_size == PteSize::Pte2M)
                                        .then(|| make_vid_pte(c.phys_base, prot));
                                    let res = map_window(
                                        &mut tree,
                                        win,
                                        &masks.gpu_map_vid,
                                        pte_2m,
                                        &|p| make_vid_pte(c.phys_base + p as u64 * PAGE_SIZE, prot),
                                    )
                                    .unwrap();
                                    if pte_size == PteSize::Pte2M {
                                        assert_eq!(res, MapResult::Mapped2M);
                                    }
                                    state.apply_map_gpu_vid(&masks.gpu_map_vid);
                                    cov_accessed_by += 1;
                                }
                                PlanStep::MapGpuSysRemote { pte_size, prot, .. } => {
                                    let pte_2m = (pte_size == PteSize::Pte2M)
                                        .then(|| make_sys_pte(0x3_0000_0000, prot));
                                    let res = map_window(
                                        &mut tree,
                                        win,
                                        &masks.gpu_map_sys,
                                        pte_2m,
                                        &|p| {
                                            make_sys_pte(0x3_0000_0000 + p as u64 * PAGE_SIZE, prot)
                                        },
                                    )
                                    .unwrap();
                                    if pte_size == PteSize::Pte2M {
                                        assert_eq!(res, MapResult::Mapped2M);
                                    }
                                    state.apply_map_gpu_sys(&masks.gpu_map_sys);
                                    cov_accessed_by += 1;
                                }
                                PlanStep::InvalidateAndReplay { .. } => {}
                                other => panic!("unexpected step in SET_ACCESSED_BY: {other:?}"),
                            }
                            assert_eq!(state.check_invariants(), Ok(()));
                        }
                        assert_tree_matches_state(&tree, win, &state, "after SET_ACCESSED_BY");
                    }
                }
                // Fault injection: UvmCh::Invalid (every ~12% of rounds late in the round).
                7 if uvm_ch_valid && step_idx > 20 && (r >> 32).is_multiple_of(8) => {
                    uvm_ch_valid = false;
                    pool.quarantine_all_on_invalid();
                }
                // Fault injection: r620_unpublish session stop (late in some rounds).
                8 if !state.lost_on_session_stop
                    && step_idx > 30
                    && (r >> 32).is_multiple_of(10) =>
                {
                    state.mark_lost_on_session_stop(uvm_ch_valid);
                    assert_eq!(
                        state.check_invariants(),
                        Ok(()),
                        "round {round} step {step_idx}: mark_lost_on_session_stop broke invariants"
                    );
                    unmap_window(&mut tree, win, &full());
                    assert_tree_matches_state(&tree, win, &state, "after session stop");
                    let was_invalid = pool.is_invalid();
                    pool.drain_for_session_stop(|_| {
                        if was_invalid {
                            rm_returned_after_invalid += 1;
                        }
                    });
                    assert_eq!(rm_returned_after_invalid, 0);
                }
                // Teardown probe (check I4 without destroying the live round unless final step).
                _ => {
                    let flush = match (r >> 40) % 3 {
                        0 => FlushOutcome::Done,
                        1 => FlushOutcome::Deferred,
                        _ => FlushOutcome::Failed,
                    };
                    let progress = if r & (1 << 45) != 0 {
                        uvm_ch_completed.saturating_sub(1)
                    } else {
                        uvm_ch_completed
                    };
                    let td_plan = plan_block_teardown(
                        &live,
                        &PageMask::empty(),
                        &state,
                        &TeardownContext {
                            uvm_ch_valid,
                            uvm_ch_session: 1,
                            uvm_ch_progress: progress,
                            flush: Some(flush),
                        },
                        &mut masks,
                    );
                    let mut saw_wait = false;
                    for &s in td_plan.steps() {
                        match s {
                            PlanStep::WaitUvmChTracker { target_payload } => {
                                assert!(uvm_ch_valid);
                                assert_eq!(target_payload, state.last_ce_payload);
                                saw_wait = true;
                            }
                            PlanStep::FreeCpuChunks => {
                                assert_eq!(flush, FlushOutcome::Done, "I4: freed CPU on {flush:?}");
                                assert!(
                                    ce_payload_reached(progress, state.last_ce_payload) || saw_wait,
                                    "I4: freed CPU before UvmCh tracker passed"
                                );
                            }
                            PlanStep::ReleaseVramChunk { chunk } => {
                                assert_eq!(
                                    flush,
                                    FlushOutcome::Done,
                                    "I4: released VRAM on {flush:?}"
                                );
                                assert!(uvm_ch_valid, "I4: released VRAM after UvmCh::Invalid!");
                                assert!(
                                    ce_payload_reached(progress, state.last_ce_payload) || saw_wait,
                                    "I4: released VRAM before UvmCh tracker passed"
                                );
                                assert_eq!(Some(chunk), state.vram_chunk);
                            }
                            PlanStep::QuarantineVramChunk { .. } => {
                                assert!(!uvm_ch_valid || flush == FlushOutcome::Failed);
                                if flush == FlushOutcome::Failed {
                                    cov_failed_flush_quarantine += 1;
                                }
                            }
                            PlanStep::DeferTeardown => {
                                assert_eq!(flush, FlushOutcome::Deferred);
                                cov_deferred_teardown += 1;
                            }
                            PlanStep::UnmapCpu { .. } | PlanStep::RevokeAllGpuTrees { .. } => {}
                            other => panic!("unexpected teardown step: {other:?}"),
                        }
                    }
                    // Also check pool.release_in_use_chunk never returns to RM after Invalid!
                    if !uvm_ch_valid && let Some(c) = state.vram_chunk {
                        let mut pool_clone = pool.clone();
                        assert_eq!(
                            pool_clone.release_in_use_chunk(c, FlushOutcome::Done),
                            ChunkReleaseAction::QuarantineForever
                        );
                    }
                }
            }
        }

        // End-of-round teardown: execute full teardown and verify zero RM returns after Invalid.
        let end_td = plan_block_teardown(
            &live,
            &PageMask::empty(),
            &state,
            &TeardownContext {
                uvm_ch_valid,
                uvm_ch_session: 1,
                uvm_ch_progress: uvm_ch_completed,
                flush: Some(FlushOutcome::Done),
            },
            &mut masks,
        );
        for &s in end_td.steps() {
            match s {
                PlanStep::UnmapCpu { .. } => state.apply_unmap_cpu(&masks.cpu_unmap),
                PlanStep::RevokeAllGpuTrees { .. } => {
                    unmap_window(&mut tree, win, &masks.gpu_revoke);
                    state.apply_revoke_all_gpu(&masks.gpu_revoke);
                }
                PlanStep::ReleaseVramChunk { chunk } => {
                    assert!(uvm_ch_valid, "I4: VRAM released after Invalid");
                    let act = pool.release_in_use_chunk(chunk, FlushOutcome::Done);
                    assert_eq!(act, ChunkReleaseAction::ReleaseToRm(chunk));
                }
                PlanStep::QuarantineVramChunk { chunk } => {
                    let act = pool.release_in_use_chunk(chunk, FlushOutcome::Done);
                    assert_eq!(act, ChunkReleaseAction::QuarantineForever);
                }
                PlanStep::FreeCpuChunks | PlanStep::WaitUvmChTracker { .. } => {}
                other => panic!("unexpected end teardown step: {other:?}"),
            }
        }
        if !uvm_ch_valid {
            pool.drain_for_session_stop(|_| rm_returned_after_invalid += 1);
        }
        assert_eq!(rm_returned_after_invalid, 0);
        // Zero live GPU translations remain after teardown.
        assert!((0..PAGES_PER_BLOCK).all(|p| translation(&tree, win, p).is_none()));
        live.clear_all_in_place();
    }

    // Prove every S5 path and failure mode was meaningfully exercised across the 300 seeds.
    assert!(cov_gpu_vram > 100, "cov_gpu_vram={cov_gpu_vram}");
    assert!(cov_cpu_mig > 50, "cov_cpu_mig={cov_cpu_mig}");
    assert!(cov_merge_2m > 10, "cov_merge_2m={cov_merge_2m}");
    assert!(
        cov_pool_empty_fallback > 50,
        "cov_pool_empty_fallback={cov_pool_empty_fallback}"
    );
    assert!(
        cov_invalid_sigbus > 10,
        "cov_invalid_sigbus={cov_invalid_sigbus}"
    );
    assert!(
        cov_session_stop_sigbus > 10,
        "cov_session_stop_sigbus={cov_session_stop_sigbus}"
    );
    assert!(
        cov_failed_flush_quarantine > 50,
        "cov_failed_flush_quarantine={cov_failed_flush_quarantine}"
    );
    assert!(
        cov_deferred_teardown > 50,
        "cov_deferred_teardown={cov_deferred_teardown}"
    );
    assert!(cov_accessed_by > 20, "cov_accessed_by={cov_accessed_by}");
}

#[test]
fn s5_window_mask_mapped_tracks_empty_2m_and_partial_4k_tables() {
    let win = 0x7f00_0020_0000u64;
    let mut tree = FakeTree::default();
    let subset = PageMask::of_region(BlockRegion::new(16, 48));
    let mut extra = subset;
    extra.set(48);

    // SlotState::Empty -> always false (even for empty mask or subset).
    assert!(!window_mask_mapped(&tree, win, &subset));
    assert!(!window_mask_mapped(&tree, win, &PageMask::empty()));

    // SlotState::Table with only pages 16..48 mapped -> true for subset and single page in 16..48,
    // false if any page outside 16..48 is requested.
    map_window(&mut tree, win, &subset, None, &|p| {
        make_vid_pte(
            0x2_0000_0000 + p as u64 * PAGE_SIZE,
            Protection::ReadWriteAtomic,
        )
    })
    .unwrap();
    assert_eq!(tree.slot(win), SlotState::Table);
    assert!(window_mask_mapped(&tree, win, &subset));
    assert!(window_mask_mapped(&tree, win, &PageMask::empty()));
    let mut single = PageMask::empty();
    single.set(31);
    assert!(window_mask_mapped(&tree, win, &single));
    assert!(!window_mask_mapped(&tree, win, &extra));
    let mut outside = PageMask::empty();
    outside.set(511);
    assert!(!window_mask_mapped(&tree, win, &outside));

    // SlotState::Pte2M -> true for any mask in the window.
    unmap_window(&mut tree, win, &full());
    merge_prepare(&mut tree, win);
    tree.invalidate();
    map_window(
        &mut tree,
        win,
        &full(),
        Some(make_vid_pte(0x2_0000_0000, Protection::ReadWriteAtomic)),
        &|_| unreachable!(),
    )
    .unwrap();
    assert!(matches!(tree.slot(win), SlotState::Pte2M(_)));
    assert!(window_mask_mapped(&tree, win, &extra));
    assert!(window_mask_mapped(&tree, win, &full()));
}

#[test]
fn s5_table_slot_target_mapped_skips_redundant_4k_remap_and_maps_missing_tree_b() {
    // Partial/sub-2M block (cannot promote to 2M, so slot stays SlotState::Table).
    let g = geometry(0x7f00_0010_0000, MIB);
    let blk = g.block(0).unwrap();
    let live = blk.window_mask();
    let win = blk.window();
    let mut fault_mask = PageMask::empty();
    fault_mask.set(260);
    fault_mask.set(300);

    let mut vid_state = BlockResidency::empty();
    vid_state.vram_chunk = Some(VramChunk::new(0, 11, 0x3_0000_0000));
    vid_state.gpu_resident = fault_mask;
    vid_state.gpu_mapped_vid = fault_mask;

    // Tree A already has those 4K PTEs mapped (`SlotState::Table`, `target_mapped = true`):
    // duplicate fault must NOT re-emit `MapGpuVid` (only `InvalidateAndReplay`), and migrate is NoOp.
    let mut tree_a = FakeTree::default();
    map_window(&mut tree_a, win, &fault_mask, None, &|p| {
        make_vid_pte(
            0x3_0000_0000 + p as u64 * PAGE_SIZE,
            Protection::ReadWriteAtomic,
        )
    })
    .unwrap();
    assert_eq!(tree_a.slot(win), SlotState::Table);
    assert!(window_mask_mapped(&tree_a, win, &fault_mask));

    let mut masks = PlanMasks::empty();
    let dup_ctx = GpuMigrateContext {
        uvm_ch_valid: true,
        pool_has_chunk: true,
        target_slot: tree_a.slot(win),
        target_mapped: window_mask_mapped(&tree_a, win, &fault_mask),
        is_fault_service: true,
        can_sys_2m: true,
    };
    let dup_plan =
        plan_make_resident_gpu(&blk, &live, &fault_mask, &vid_state, &dup_ctx, &mut masks);
    assert_eq!(dup_plan.outcome(), PlanOutcome::Planned);
    assert_eq!(
        dup_plan.steps(),
        &[PlanStep::InvalidateAndReplay {
            replay: true,
            membar: InvalidateMembar::None,
        }],
        "already-mapped 4K table slot must skip redundant MapGpuVid"
    );
    let mig_dup_ctx = GpuMigrateContext {
        is_fault_service: false,
        ..dup_ctx
    };
    let mig_dup = plan_make_resident_gpu(
        &blk,
        &live,
        &fault_mask,
        &vid_state,
        &mig_dup_ctx,
        &mut masks,
    );
    assert_eq!(mig_dup.outcome(), PlanOutcome::NoOp);

    // Tree B has a `SlotState::Table` (with an unrelated page 256 mapped), missing `fault_mask`
    // (`target_mapped = false`): must emit `MapGpuVid { Pte4K }` even though `gpu_mapped_vid` has `fault_mask`.
    let mut tree_b = FakeTree::default();
    let mut other = PageMask::empty();
    other.set(256);
    map_window(&mut tree_b, win, &other, None, &|p| {
        make_vid_pte(
            0x3_0000_0000 + p as u64 * PAGE_SIZE,
            Protection::ReadWriteAtomic,
        )
    })
    .unwrap();
    assert_eq!(tree_b.slot(win), SlotState::Table);
    assert!(!window_mask_mapped(&tree_b, win, &fault_mask));

    let tree_b_ctx = GpuMigrateContext {
        uvm_ch_valid: true,
        pool_has_chunk: true,
        target_slot: tree_b.slot(win),
        target_mapped: window_mask_mapped(&tree_b, win, &fault_mask),
        is_fault_service: true,
        can_sys_2m: true,
    };
    let tree_b_plan = plan_make_resident_gpu(
        &blk,
        &live,
        &fault_mask,
        &vid_state,
        &tree_b_ctx,
        &mut masks,
    );
    assert_eq!(tree_b_plan.outcome(), PlanOutcome::Planned);
    assert_eq!(
        tree_b_plan.steps(),
        &[
            PlanStep::MapGpuVid {
                pte_size: PteSize::Pte4K,
                kind: 0x06,
                volatile: false,
                prot: Protection::ReadWriteAtomic,
            },
            PlanStep::InvalidateAndReplay {
                replay: true,
                membar: InvalidateMembar::None,
            },
        ]
    );
    assert_eq!(masks.gpu_map_vid, fault_mask);

    // Same distinction on PoolEmptySysmemFallback (`SlotState::Table` with `target_mapped=true` vs `false`).
    let mut sys_state = BlockResidency::empty();
    sys_state.has_cpu_chunk = true;
    sys_state.cpu_chunk_order9 = false;
    sys_state.cpu_resident = fault_mask;
    sys_state.gpu_mapped_sys = fault_mask;

    let fb_dup_ctx = GpuMigrateContext {
        pool_has_chunk: false,
        ..dup_ctx
    };
    let fb_dup = plan_make_resident_gpu(
        &blk,
        &live,
        &fault_mask,
        &sys_state,
        &fb_dup_ctx,
        &mut masks,
    );
    assert_eq!(fb_dup.outcome(), PlanOutcome::PoolEmptySysmemFallback);
    assert_eq!(
        fb_dup.steps(),
        &[
            PlanStep::KickVramPoolRefill,
            PlanStep::InvalidateAndReplay {
                replay: true,
                membar: InvalidateMembar::None,
            },
        ]
    );

    let fb_b_ctx = GpuMigrateContext {
        pool_has_chunk: false,
        ..tree_b_ctx
    };
    let fb_b = plan_make_resident_gpu(&blk, &live, &fault_mask, &sys_state, &fb_b_ctx, &mut masks);
    assert_eq!(fb_b.outcome(), PlanOutcome::PoolEmptySysmemFallback);
    assert_eq!(
        fb_b.steps(),
        &[
            PlanStep::KickVramPoolRefill,
            PlanStep::MapGpuSysRemote {
                pte_size: PteSize::Pte4K,
                kind: 0x00,
                volatile: true,
                prot: Protection::ReadWriteAtomic,
            },
            PlanStep::InvalidateAndReplay {
                replay: true,
                membar: InvalidateMembar::None,
            },
        ]
    );
    assert_eq!(masks.gpu_map_sys, fault_mask);
}

// ===============================================================================================================
// Stage S6 (`uvm_managed=4`): LRU VRAM eviction state, pure victim eviction planner (I1–I4 + cross-owner scrub),
// stock-faithful thrashing detection & mitigation, and multi-seed oversubscription + isolation fuzzing.
// ===============================================================================================================

#[test]
fn s6_vram_lru_ordering_pinning_unused_priority_and_quarantine() {
    let mut lru: VramLru<8> = VramLru::new();
    assert!(lru.check_invariants());
    assert_eq!(lru.pick_victim(0, None), None);

    let c0 = VramChunk::new(0, 10, 0x1000_0000);
    let c1 = VramChunk::new(0, 11, 0x1020_0000);
    let c2 = VramChunk::new(0, 12, 0x1040_0000);
    let c3 = VramChunk::new(0, 13, 0x1060_0000);

    let s0 = lru.register(c0, 1, 0x2000_0000, false).unwrap();
    let s1 = lru.register(c1, 1, 0x2020_0000, true).unwrap(); // pinned while migrating
    let s2 = lru.register(c2, 2, 0x2040_0000, false).unwrap();
    let s3 = lru.register(c3, 2, 0x2060_0000, false).unwrap();
    assert!(lru.check_invariants());
    assert_eq!(lru.hdr.active_count(), 4);
    assert_eq!(lru.hdr.pinned_count(), 1);
    assert_eq!(lru.hdr.evictable_count(), 3);

    // Promote s0 to MRU -> order of USED is now [s2, s3, s0], while s1 is pinned (unlinked).
    assert!(lru.touch(s0, c0.slab_id));
    assert!(lru.check_invariants());

    // Mark s3 as UNUSED (idle VRAM chunk after CPU migration) -> must be evicted FIRST!
    assert!(lru.mark_unused(s3, c3.slab_id));
    assert!(lru.check_invariants());

    let v = lru.pick_victim(0, None).unwrap();
    assert_eq!(v.slot, s3);
    assert_eq!(v.chunk, c3);
    assert!(v.was_unused);
    assert_eq!(lru.hdr.in_eviction_count(), 1);
    assert!(lru.check_invariants());

    // Complete eviction of s3.
    assert!(lru.finish_eviction_reclaimed(s3, c3.slab_id, v.reservation));
    assert_eq!(lru.hdr.in_eviction_count(), 0);
    assert_eq!(lru.hdr.active_count(), 3);
    assert!(lru.check_invariants());

    // Next victim from USED is s2 (oldest), NOT s1 (pinned) and NOT s0 (touched MRU).
    // If s2 is excluded, s0 is picked instead; if s2 is not excluded, s2 is picked.
    let v2 = lru.pick_victim(0, None).unwrap();
    assert_eq!(v2.slot, s2);
    assert!(!v2.was_unused);
    // Simulate busy victim trylock skip -> abort_eviction(move_to_tail = true) moves s2 behind s0!
    assert!(lru.abort_eviction(s2, c2.slab_id, v2.reservation, true));
    assert!(lru.check_invariants());

    // Now s0 is oldest!
    let v3 = lru.pick_victim(0, None).unwrap();
    assert_eq!(v3.slot, s0);
    // Concurrent teardown / migrate_to_cpu unregisters s0 while InEviction -> ABA-safe!
    assert!(lru.unregister(s0, c0.slab_id, false));
    assert!(!lru.abort_eviction(s0, c0.slab_id, v3.reservation, true));
    assert!(!lru.finish_eviction_reclaimed(s0, c0.slab_id, v3.reservation));
    assert!(lru.check_invariants());

    // Pin s2 as well -> now ALL active chunks (s1, s2) are pinned -> pick_victim returns None, has_transient_busy = true.
    assert!(lru.pin(s2, c2.slab_id));
    assert_eq!(lru.pick_victim(0, None), None);
    assert!(lru.hdr.has_transient_busy());
    assert!(lru.check_invariants());

    // Unpin s1 -> becomes evictable!
    assert!(lru.unpin(s1, c1.slab_id, false));
    let v4 = lru.pick_victim(0, None).unwrap();
    assert_eq!(v4.slot, s1);
    assert!(lru.abort_eviction(s1, c1.slab_id, v4.reservation, false));
    assert!(lru.check_invariants());

    // UvmCh::Invalid -> invalidate_all quarantines LRU permanently: pick_victim ALWAYS returns None!
    lru.invalidate_all();
    assert!(lru.hdr.is_invalid());
    assert_eq!(lru.pick_victim(0, None), None);
    assert_eq!(lru.register(c3, 1, 0x2080_0000, false), None);
    assert!(lru.check_invariants());
}

#[test]
fn s6_plan_evict_block_to_cpu_enforces_i1_to_i4_and_cross_owner_scrub() {
    let blk = Block {
        start: 0x4000_0000,
        end: 0x401f_ffff,
    };
    let live = blk.window_mask();
    let chunk = VramChunk::new(0, 77, 0x3000_0000);
    let mut masks = PlanMasks::empty();

    // 1. Full VRAM-resident block without CPU chunk, cross-owner recycle -> full 2 MiB scrub!
    let mut st = BlockResidency::empty();
    st.vram_chunk = Some(chunk);
    st.gpu_resident = live;
    st.gpu_mapped_vid = live;
    assert_eq!(st.check_invariants(), Ok(()));

    let plan = plan_evict_block_to_cpu(
        &blk,
        &live,
        &st,
        &EvictContext {
            uvm_ch_valid: true,
            recycle: true,
            cross_owner: true,
        },
        &mut masks,
    );
    assert_eq!(plan.outcome(), PlanOutcome::Planned);
    assert!(masks.cpu_unmap.is_empty(), "I1: eviction never unmaps CPU");
    assert!(masks.cpu_insert.is_empty(), "eviction never maps CPU");
    assert_eq!(masks.gpu_revoke, live);
    assert_eq!(masks.copy_pages, live);
    assert_eq!(masks.residency_migrated, live);
    assert_eq!(
        plan.steps(),
        &[
            PlanStep::RevokeGpuVid {
                region: BlockRegion::new(0, PAGES_PER_BLOCK),
                ack_globally: true,
                sysmembar: true,
            },
            PlanStep::EnsureCpuChunk {
                allocate: true,
                zero_nowhere: false,
                account: false,
                order9: true,
            },
            PlanStep::CeCopyToCpuAndWait {
                copy_count: PAGES_PER_BLOCK as u16,
                coalesce_contiguous: true,
            },
            PlanStep::UpdateResidencyCpu {
                fallback_from_pool_empty: false,
            },
            PlanStep::RecycleOrReleaseVramChunk {
                chunk,
                recycle: true,
                scrub_full_chunk: true,
            },
        ]
    );

    // 2. Same-owner recycle: scrub_full_chunk is false (target ce_populate_vram zeroes/copies every page).
    let same_owner = plan_evict_block_to_cpu(
        &blk,
        &live,
        &st,
        &EvictContext {
            uvm_ch_valid: true,
            recycle: true,
            cross_owner: false,
        },
        &mut masks,
    );
    assert_eq!(
        same_owner.steps().last(),
        Some(&PlanStep::RecycleOrReleaseVramChunk {
            chunk,
            recycle: true,
            scrub_full_chunk: false,
        })
    );

    // 3. Mixed block (existing CPU chunk with pages 64..128 CPU-mapped, pages 0..64 in VRAM):
    // skips EnsureCpuChunk, copies ONLY pages 0..64, preserves CPU pages & CPU mappings untouched!
    let mut mixed = BlockResidency::empty();
    let vram_pages = PageMask::of_region(BlockRegion::new(0, 64));
    let cpu_pages = PageMask::of_region(BlockRegion::new(64, 128));
    mixed.vram_chunk = Some(chunk);
    mixed.has_cpu_chunk = true;
    mixed.cpu_chunk_order9 = true;
    mixed.gpu_resident = vram_pages;
    mixed.gpu_mapped_vid = vram_pages;
    mixed.cpu_resident = cpu_pages;
    mixed.cpu_mapped = cpu_pages;
    assert_eq!(mixed.check_invariants(), Ok(()));

    let mixed_plan = plan_evict_block_to_cpu(
        &blk,
        &live,
        &mixed,
        &EvictContext {
            uvm_ch_valid: true,
            recycle: true,
            cross_owner: true,
        },
        &mut masks,
    );
    assert_eq!(masks.copy_pages, vram_pages);
    assert_eq!(masks.gpu_revoke, vram_pages);
    assert!(masks.cpu_unmap.is_empty());
    assert_eq!(
        mixed_plan.steps(),
        &[
            PlanStep::RevokeGpuVid {
                region: BlockRegion::new(0, 64),
                ack_globally: true,
                sysmembar: true,
            },
            PlanStep::CeCopyToCpuAndWait {
                copy_count: 64,
                coalesce_contiguous: true,
            },
            PlanStep::UpdateResidencyCpu {
                fallback_from_pool_empty: false,
            },
            PlanStep::RecycleOrReleaseVramChunk {
                chunk,
                recycle: true,
                scrub_full_chunk: true,
            },
        ]
    );

    // 4. Idle retained VRAM chunk (empty gpu_resident): zero CE copy, direct RecycleOrReleaseVramChunk!
    let mut idle = BlockResidency::empty();
    idle.vram_chunk = Some(chunk);
    idle.has_cpu_chunk = true;
    idle.cpu_resident = live;
    assert_eq!(idle.check_invariants(), Ok(()));
    let idle_plan = plan_evict_block_to_cpu(
        &blk,
        &live,
        &idle,
        &EvictContext {
            uvm_ch_valid: true,
            recycle: true,
            cross_owner: true,
        },
        &mut masks,
    );
    assert_eq!(
        idle_plan.steps(),
        &[PlanStep::RecycleOrReleaseVramChunk {
            chunk,
            recycle: true,
            scrub_full_chunk: true,
        }]
    );

    // 5. UvmCh::Invalid (I4): refuses eviction completely!
    let inv = plan_evict_block_to_cpu(
        &blk,
        &live,
        &st,
        &EvictContext {
            uvm_ch_valid: false,
            recycle: true,
            cross_owner: false,
        },
        &mut masks,
    );
    assert_eq!(inv.outcome(), PlanOutcome::ChannelInvalid);
    assert!(inv.is_empty());

    // 6. Session stop lost block: refuses eviction!
    let mut lost = st.clone();
    lost.mark_lost_on_session_stop(true);
    let lost_plan = plan_evict_block_to_cpu(
        &blk,
        &live,
        &lost,
        &EvictContext {
            uvm_ch_valid: true,
            recycle: true,
            cross_owner: false,
        },
        &mut masks,
    );
    assert_eq!(lost_plan.outcome(), PlanOutcome::LostOnSessionStop);
    assert!(lost_plan.is_empty());
}

#[test]
fn s6_thrashing_detection_mitigation_pin_expiry_and_prefetch_exclusion() {
    let cfg = ThrashingConfig::S6_DEFAULT;
    let mut thrash = BlockThrashingState::empty();
    let p0 = PageMask::of_region(BlockRegion::new(0, 1));
    let p1 = PageMask::of_region(BlockRegion::new(1, 2));
    let gpu0 = ProcessorId::Gpu(0);

    // 1. Sequential GPU-only faults within lapse_ns MUST NOT trigger thrashing!
    for step in 0..20u64 {
        let (hint, detected) =
            thrash.record_fault_and_get_hint(&cfg, 1_000_000 + step * 100_000, gpu0, &p0, None);
        assert_eq!(hint, ThrashingHint::None);
        assert!(!detected);
    }
    assert!(!thrash.is_pinned());
    assert_eq!(thrash.thrashing_pages_opt(), None);

    // 2. Slow CPU<->GPU alternation (> lapse_ns) resets and does NOT trigger thrashing.
    let mut slow = BlockThrashingState::empty();
    for step in 0..8u64 {
        let proc_id = if step % 2 == 0 {
            ProcessorId::Cpu
        } else {
            gpu0
        };
        let (hint, detected) = slow.record_fault_and_get_hint(
            &cfg,
            10_000_000 + step * (cfg.lapse_ns + 1_000_000),
            proc_id,
            &p0,
            None,
        );
        assert_eq!(hint, ThrashingHint::None);
        assert!(!detected);
    }
    assert!(!slow.is_pinned());

    // 3. Rapid CPU<->GPU ping-pong within lapse_ns hits threshold=3 -> MapRemote(Cpu) for GPU!
    let mut ping = BlockThrashingState::empty();
    let t0 = 100_000_000u64;
    // CPU touch (event 0) -> GPU touch (event 1) -> CPU touch (event 2) -> GPU touch (event 3 => detected!)
    assert_eq!(
        ping.record_fault_and_get_hint(&cfg, t0, ProcessorId::Cpu, &p0, None),
        (ThrashingHint::None, false)
    );
    assert_eq!(
        ping.record_fault_and_get_hint(&cfg, t0 + 1_000_000, gpu0, &p0, None),
        (ThrashingHint::None, false)
    );
    assert_eq!(
        ping.record_fault_and_get_hint(&cfg, t0 + 2_000_000, ProcessorId::Cpu, &p0, None),
        (ThrashingHint::None, false)
    );
    let (hint, detected) = ping.record_fault_and_get_hint(&cfg, t0 + 3_000_000, gpu0, &p0, None);
    assert!(detected);
    assert_eq!(
        hint,
        ThrashingHint::MapRemote {
            residency: ProcessorId::Cpu
        }
    );
    assert!(ping.is_pinned());
    assert!(ping.thrashing_pages_opt().unwrap().test(0));

    // Subsequent GPU fault while pinned keeps MapRemote without re-counting `detected`.
    assert_eq!(
        ping.record_fault_and_get_hint(&cfg, t0 + 4_000_000, gpu0, &p0, None),
        (
            ThrashingHint::MapRemote {
                residency: ProcessorId::Cpu
            },
            false
        )
    );
    // CPU fault while pinned returns Pin(Cpu).
    assert_eq!(
        ping.record_fault_and_get_hint(&cfg, t0 + 5_000_000, ProcessorId::Cpu, &p0, None),
        (
            ThrashingHint::Pin {
                residency: ProcessorId::Cpu
            },
            false
        )
    );

    // Residency selection respects ThrashingHint::MapRemote { residency: Cpu } -> chooses Cpu (remote SYS map)!
    let blk = Block {
        start: 0x2000_0000,
        end: 0x201f_ffff,
    };
    let mut state = BlockResidency::empty();
    state.has_cpu_chunk = true;
    state.cpu_resident = blk.window_mask();
    let sel = select_block_page_residency_with_hint(
        &ManagedPolicy::default_policy(),
        &state,
        0,
        gpu0,
        access_bit(AccessType::Write),
        ServiceOperation::ReplayableFaults,
        0,
        true,
        0,
        ThrashingHint::MapRemote {
            residency: ProcessorId::Cpu,
        },
    );
    assert_eq!(sel.processor, ProcessorId::Cpu);

    // Stock prefetch excludes thrashing pages (`uvm_perf_prefetch.c:448`).
    let mut pf_info = BlockPrefetchInfo::default();
    let mut pf_out = PageMask::empty();
    let _ = prefetch_get_hint_va_block(
        &PrefetchConfig::DEFAULT,
        &blk,
        &ManagedPolicy::default_policy(),
        &state,
        &mut pf_info,
        gpu0,
        &p1,
        ping.thrashing_pages_opt(),
        &mut pf_out,
    );
    assert!(
        !pf_out.test(0),
        "prefetch must exclude thrashing page 0 (uvm_perf_prefetch.c:448)"
    );

    // 4. Pin expiry after pin_ns + epoch reset after epoch_ns (up to max_resets).
    let after_pin = t0 + 5_000_000 + cfg.pin_ns + 1;
    let after_epoch = after_pin + cfg.epoch_ns + 1;
    let (h_after, det_after) = ping.record_fault_and_get_hint(&cfg, after_epoch, gpu0, &p0, None);
    assert_eq!(h_after, ThrashingHint::None);
    assert!(!det_after);
    assert!(!ping.is_pinned());
    assert_eq!(ping.reset_count, 1);

    // 5. Explicit reset clears everything (UVM_MIGRATE / policy update).
    ping.reset();
    assert_eq!(ping, BlockThrashingState::empty());
}

/// Multi-seed invariant fuzz test for Stage S6: simulates 2 competing owners sharing a tiny 4-chunk VRAM cap across
/// 12 blocks (3x oversubscribed) with per-page data values, checking:
/// - I1: zero CPU mapping while VRAM-resident;
/// - I2/I3: exact data preservation across every GPU migration, CPU migration, and LRU victim eviction;
/// - Cross-owner confidentiality: ZERO bytes of Owner A EVER become visible to Owner B on chunk reuse;
/// - Pinned/busy victims are skipped cleanly;
/// - `UvmCh::Invalid` mid-run quarantines all chunks and prevents any further eviction or recycling (I4);
/// - Thrashing detection engages on rapid CPU<->GPU ping-pong without data loss.
#[test]
fn s6_fuzz_oversubscription_eviction_isolation_quarantine_and_thrashing() {
    const NUM_BLOCKS: usize = 12; // 6 blocks per owner across 2 owners
    const CAP_CHUNKS: usize = 4; // 3x oversubscribed
    const TEST_PAGES: usize = 8; // test 8 pages per block for fast multi-seed coverage

    #[derive(Clone)]
    struct SimBlock {
        owner: u64,
        block: Block,
        live: PageMask,
        res: BlockResidency,
        thrash: BlockThrashingState,
        lru_slot: u32,
        cpu_data: [u32; TEST_PAGES],
        expected: [u32; TEST_PAGES],
    }

    for seed in 1u64..=16 {
        let mut rng = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x517c_c1b7_2722_0a95;
        let mut next_u64 = || -> u64 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut pool = UvmPmmPool::new((CAP_CHUNKS as u32) * VRAM_CHUNK_MB);
        let mut lru: VramLru<16> = VramLru::new();
        let mut vram_mem = [[0u32; TEST_PAGES]; CAP_CHUNKS];
        for slab in 0..CAP_CHUNKS {
            let c = VramChunk::new(
                0,
                slab as u32,
                0x1_0000_0000 + (slab as u64) * VA_BLOCK_SIZE,
            );
            assert_eq!(pool.push_refilled(c), Ok(()));
        }

        let mut blocks: std::vec::Vec<SimBlock> = (0..NUM_BLOCKS)
            .map(|i| {
                let owner = (i / 6) as u64 + 1;
                let base = 0x2000_0000 + (i as u64) * VA_BLOCK_SIZE;
                let block = Block {
                    start: base,
                    end: base + VA_BLOCK_SIZE - 1,
                };
                SimBlock {
                    owner,
                    block,
                    live: block.window_mask(),
                    res: BlockResidency::empty(),
                    thrash: BlockThrashingState::empty(),
                    lru_slot: VRAM_LRU_NONE,
                    cpu_data: [0xdead_beef; TEST_PAGES], // poison until allocated/zeroed
                    expected: [0; TEST_PAGES],
                }
            })
            .collect();

        let mut masks = PlanMasks::empty();
        let mut plan = MigrationPlan::empty(PlanOutcome::NoOp);
        let mut now_ns = 1_000_000u64;
        let mut evictions = 0u32;
        let mut cross_owner_scrubs = 0u32;
        let mut thrash_events = 0u32;
        let mut uvm_ch_valid = true;

        for step in 0..250u32 {
            now_ns += 500_000; // 0.5 ms per step
            let bi = (next_u64() as usize) % NUM_BLOCKS;
            let op = (next_u64() % 10) as u32;

            // Inject UvmCh::Invalid near the end of half the seeds to test quarantine invariant I4!
            if seed % 2 == 0 && step == 200 {
                uvm_ch_valid = false;
                let _ = pool.quarantine_all_on_invalid();
                lru.invalidate_all();
                assert_eq!(lru.pick_victim(0, None), None);
                assert_eq!(pool.pop_chunk(), None);
            }

            if op < 5 {
                // GPU write fault on one page of block `bi`.
                let p = (next_u64() as usize) % TEST_PAGES;
                let mut fmask = PageMask::empty();
                fmask.set(p);
                let (hint, newly) = blocks[bi].thrash.record_fault_and_get_hint(
                    &ThrashingConfig::S6_DEFAULT,
                    now_ns,
                    ProcessorId::Gpu(0),
                    &fmask,
                    None,
                );
                if newly {
                    thrash_events += 1;
                }
                if matches!(hint, ThrashingHint::MapRemote { .. }) {
                    // Thrashing mitigation -> keep/move on CPU and verify data stays exact.
                    continue;
                }

                // If block needs a VRAM chunk and pool is empty & at cap, run S6 LRU eviction!
                if uvm_ch_valid && blocks[bi].res.vram_chunk.is_none() && pool.at_cap_and_empty() {
                    let target_owner = blocks[bi].owner;
                    let exclude = Some((target_owner, blocks[bi].block.start));
                    // Occasionally pin a random active block to exercise pinned-skip!
                    let pinned_bi = (next_u64() as usize) % NUM_BLOCKS;
                    let did_pin = if blocks[pinned_bi].lru_slot != VRAM_LRU_NONE {
                        let sid = blocks[pinned_bi].res.vram_chunk.unwrap().slab_id;
                        lru.pin(blocks[pinned_bi].lru_slot, sid)
                    } else {
                        false
                    };

                    if let Some(cand) = lru.pick_victim(0, exclude) {
                        let vi = blocks
                            .iter()
                            .position(|b| {
                                b.owner == cand.owner && b.block.start == cand.block_start
                            })
                            .unwrap();
                        assert_ne!(
                            vi, pinned_bi,
                            "pinned block must NEVER be picked for eviction"
                        );
                        let cross_owner = cand.owner != target_owner;
                        plan_evict_block_to_cpu_into(
                            &blocks[vi].block,
                            &blocks[vi].live,
                            &blocks[vi].res,
                            &EvictContext {
                                uvm_ch_valid,
                                recycle: true,
                                cross_owner,
                            },
                            &mut masks,
                            &mut plan,
                        );
                        assert_eq!(plan.outcome(), PlanOutcome::Planned);
                        assert!(masks.cpu_unmap.is_empty());
                        assert!(masks.cpu_insert.is_empty());

                        let mut saw_revoke = false;
                        let mut saw_copy = false;
                        for &st in plan.steps() {
                            match st {
                                PlanStep::RevokeGpuVid {
                                    ack_globally,
                                    sysmembar,
                                    ..
                                } => {
                                    assert!(ack_globally && sysmembar);
                                    assert!(!saw_copy, "I2: revoke must precede copy");
                                    blocks[vi].res.apply_revoke_gpu_vid(&masks.gpu_revoke);
                                    saw_revoke = true;
                                }
                                PlanStep::EnsureCpuChunk {
                                    allocate, order9, ..
                                } => {
                                    if allocate {
                                        blocks[vi].cpu_data = [0; TEST_PAGES];
                                        blocks[vi].res.apply_cpu_chunk(order9);
                                    }
                                }
                                PlanStep::CeCopyToCpuAndWait { .. } => {
                                    assert!(
                                        masks.gpu_revoke.is_empty() || saw_revoke,
                                        "I2: VID must be revoked before CE copy"
                                    );
                                    let slab = cand.chunk.slab_id as usize;
                                    for pg in 0..TEST_PAGES {
                                        if masks.copy_pages.test(pg) {
                                            blocks[vi].cpu_data[pg] = vram_mem[slab][pg];
                                        }
                                    }
                                    saw_copy = true;
                                }
                                PlanStep::UpdateResidencyCpu { .. } => {
                                    blocks[vi].res.apply_residency_cpu(
                                        &masks.residency_migrated,
                                        None,
                                        1,
                                    );
                                }
                                PlanStep::RecycleOrReleaseVramChunk {
                                    chunk,
                                    recycle,
                                    scrub_full_chunk,
                                } => {
                                    assert!(recycle);
                                    assert_eq!(scrub_full_chunk, cross_owner);
                                    blocks[vi].res.apply_detach_vram_chunk();
                                    blocks[vi].lru_slot = VRAM_LRU_NONE;
                                    assert_eq!(blocks[vi].res.check_invariants(), Ok(()));
                                    assert!(lru.finish_eviction_reclaimed(
                                        cand.slot,
                                        chunk.slab_id,
                                        cand.reservation
                                    ));
                                    if scrub_full_chunk {
                                        vram_mem[chunk.slab_id as usize] = [0; TEST_PAGES];
                                        cross_owner_scrubs += 1;
                                    }
                                    // Attach to faulting block `bi`!
                                    blocks[bi].res.apply_vram_chunk(chunk);
                                    blocks[bi].lru_slot = lru
                                        .register(
                                            chunk,
                                            blocks[bi].owner,
                                            blocks[bi].block.start,
                                            true,
                                        )
                                        .unwrap();
                                    evictions += 1;
                                }
                                other => panic!("unexpected evict step: {other:?}"),
                            }
                        }
                    }

                    if did_pin && blocks[pinned_bi].lru_slot != VRAM_LRU_NONE {
                        let sid = blocks[pinned_bi].res.vram_chunk.unwrap().slab_id;
                        assert!(lru.unpin(blocks[pinned_bi].lru_slot, sid, false));
                    }
                }

                // Now plan GPU migration for block `bi` page `p`.
                let pool_has_chunk = blocks[bi].res.vram_chunk.is_some() || pool.free_count() > 0;
                let ctx = GpuMigrateContext {
                    uvm_ch_valid,
                    pool_has_chunk,
                    target_slot: SlotState::Empty,
                    target_mapped: false,
                    is_fault_service: true,
                    can_sys_2m: true,
                };
                plan_make_resident_gpu_into(
                    &blocks[bi].block,
                    &blocks[bi].live,
                    &fmask,
                    &blocks[bi].res,
                    &ctx,
                    &mut masks,
                    &mut plan,
                );
                if !uvm_ch_valid {
                    assert_eq!(plan.outcome(), PlanOutcome::ChannelInvalid);
                    continue;
                }
                if plan.outcome() == PlanOutcome::Planned {
                    for &st in plan.steps() {
                        match st {
                            PlanStep::UnmapCpu { .. } => {
                                blocks[bi].res.apply_unmap_cpu(&masks.cpu_unmap);
                            }
                            PlanStep::RevokeGpuRemote { .. } => {
                                blocks[bi].res.apply_revoke_gpu_sys(&masks.gpu_revoke);
                            }
                            PlanStep::EnsureVramChunk { .. } => {
                                let c = pool.pop_chunk().unwrap();
                                vram_mem[c.slab_id as usize] = [0; TEST_PAGES];
                                blocks[bi].res.apply_vram_chunk(c);
                                blocks[bi].lru_slot = lru
                                    .register(c, blocks[bi].owner, blocks[bi].block.start, true)
                                    .unwrap();
                            }
                            PlanStep::CePopulateAndWait { .. } => {
                                let slab = blocks[bi].res.vram_chunk.unwrap().slab_id as usize;
                                for pg in 0..TEST_PAGES {
                                    if masks.zero_pages.test(pg) {
                                        vram_mem[slab][pg] = 0;
                                    }
                                    if masks.copy_pages.test(pg) {
                                        vram_mem[slab][pg] = blocks[bi].cpu_data[pg];
                                    }
                                }
                            }
                            PlanStep::UpdateResidencyGpu => {
                                blocks[bi]
                                    .res
                                    .apply_residency_gpu(&masks.residency_migrated, 0, 1);
                            }
                            PlanStep::MapGpuVid { .. } => {
                                blocks[bi].res.apply_map_gpu_vid(&masks.gpu_map_vid);
                            }
                            _ => {}
                        }
                    }
                    // Unpin if pinned, or touch to MRU.
                    let sid = blocks[bi].res.vram_chunk.unwrap().slab_id;
                    let slot = blocks[bi].lru_slot;
                    if !lru.unpin(slot, sid, false) {
                        assert!(lru.touch(slot, sid));
                    }
                    // Verify zero cross-owner leakage: read must equal expected BEFORE GPU writes new value!
                    let slab = blocks[bi].res.vram_chunk.unwrap().slab_id as usize;
                    assert_eq!(
                        vram_mem[slab][p], blocks[bi].expected[p],
                        "seed={seed} step={step} bi={bi} p={p}: VRAM data corruption / cross-owner leak!"
                    );
                    let new_val = ((blocks[bi].owner as u32) << 24) ^ (step << 8) ^ (p as u32);
                    vram_mem[slab][p] = new_val;
                    blocks[bi].expected[p] = new_val;
                }
            } else {
                // CPU fault on page `p` of block `bi`.
                let p = (next_u64() as usize) % TEST_PAGES;
                let mut fmask = PageMask::empty();
                fmask.set(p);
                let (_hint, newly) = blocks[bi].thrash.record_fault_and_get_hint(
                    &ThrashingConfig::S6_DEFAULT,
                    now_ns,
                    ProcessorId::Cpu,
                    &fmask,
                    None,
                );
                if newly {
                    thrash_events += 1;
                }
                plan_make_resident_cpu_into(
                    &blocks[bi].block,
                    &blocks[bi].live,
                    &fmask,
                    &blocks[bi].res,
                    &CpuMigrateContext {
                        uvm_ch_valid,
                        map_cpu: true,
                        account: true,
                    },
                    &mut masks,
                    &mut plan,
                );
                if !uvm_ch_valid && blocks[bi].res.gpu_resident.test(p) {
                    assert_eq!(plan.outcome(), PlanOutcome::Sigbus);
                    continue;
                }
                if plan.outcome() == PlanOutcome::Planned {
                    for &st in plan.steps() {
                        match st {
                            PlanStep::RevokeGpuVid { .. } => {
                                blocks[bi].res.apply_revoke_gpu_vid(&masks.gpu_revoke);
                            }
                            PlanStep::EnsureCpuChunk {
                                allocate,
                                zero_nowhere,
                                order9,
                                ..
                            } => {
                                if allocate {
                                    blocks[bi].cpu_data = [0; TEST_PAGES];
                                    blocks[bi].res.apply_cpu_chunk(order9);
                                }
                                if zero_nowhere {
                                    for (pg, word) in blocks[bi].cpu_data.iter_mut().enumerate() {
                                        if masks.zero_pages.test(pg) {
                                            *word = 0;
                                        }
                                    }
                                }
                            }
                            PlanStep::CeCopyToCpuAndWait { .. } => {
                                let slab = blocks[bi].res.vram_chunk.unwrap().slab_id as usize;
                                for pg in 0..TEST_PAGES {
                                    if masks.copy_pages.test(pg) {
                                        blocks[bi].cpu_data[pg] = vram_mem[slab][pg];
                                    }
                                }
                            }
                            PlanStep::UpdateResidencyCpu { .. } => {
                                blocks[bi].res.apply_residency_cpu(
                                    &masks.residency_migrated,
                                    None,
                                    1,
                                );
                            }
                            PlanStep::InsertCpuPages { .. } => {
                                blocks[bi].res.apply_insert_cpu(&masks.cpu_insert);
                            }
                            _ => {}
                        }
                    }
                    // If block is now idle on VRAM, move its LRU entry to UNUSED priority!
                    if blocks[bi].res.gpu_resident.is_empty()
                        && let Some(c) = blocks[bi].res.vram_chunk
                        && blocks[bi].lru_slot != VRAM_LRU_NONE
                    {
                        let _ = lru.mark_unused(blocks[bi].lru_slot, c.slab_id);
                    }
                }
                assert_eq!(
                    blocks[bi].cpu_data[p], blocks[bi].expected[p],
                    "seed={seed} step={step} bi={bi} p={p}: CPU data mismatch!"
                );
                let new_val =
                    ((blocks[bi].owner as u32) << 24) ^ 0x0080_0000 ^ (step << 8) ^ (p as u32);
                blocks[bi].cpu_data[p] = new_val;
                blocks[bi].expected[p] = new_val;
            }

            // Every step: check ALL block residency invariants (I1!) and ALL LRU structural invariants!
            assert!(
                lru.check_invariants(),
                "seed={seed} step={step}: LRU invariant broken"
            );
            for b in &blocks {
                assert_eq!(
                    b.res.check_invariants(),
                    Ok(()),
                    "seed={seed} step={step}: BlockResidency invariant broken"
                );
            }
        }
        assert!(
            evictions > 0,
            "seed={seed}: expected oversubscription evictions"
        );
        assert!(
            cross_owner_scrubs > 0,
            "seed={seed}: expected cross-owner VRAM scrubs"
        );
        let _ = thrash_events;
    }
}

#[test]
fn prefetch_compute_guards_empty_and_out_of_bounds_regions() {
    let mut faulted = PageMask::empty();
    faulted.set(0);
    faulted.set(16);
    faulted.set(63);

    // Empty max_region -> empty mask, no underflow.
    assert_eq!(
        prefetch_compute(
            51,
            &faulted,
            BlockRegion::new(0, 16),
            BlockRegion::new(0, 0),
            None,
        ),
        PageMask::empty()
    );
    assert_eq!(
        prefetch_compute(
            51,
            &faulted,
            BlockRegion::new(10, 10),
            BlockRegion::new(10, 10),
            None,
        ),
        PageMask::empty()
    );
    // Inverted max_region -> empty mask, no underflow.
    assert_eq!(
        prefetch_compute(
            51,
            &faulted,
            BlockRegion::new(0, 16),
            BlockRegion {
                first: 32,
                outer: 16,
            },
            None,
        ),
        PageMask::empty()
    );
    // Oversized max_region -> empty mask.
    assert_eq!(
        prefetch_compute(
            51,
            &faulted,
            BlockRegion::new(0, 16),
            BlockRegion {
                first: 0,
                outer: 600,
            },
            None,
        ),
        PageMask::empty()
    );
    // faulted_region outside max_region (before and after) -> empty mask, no wrap/underflow.
    assert_eq!(
        prefetch_compute(
            51,
            &faulted,
            BlockRegion::new(0, 16),
            BlockRegion::new(32, 64),
            None,
        ),
        PageMask::empty()
    );
    assert_eq!(
        prefetch_compute(
            51,
            &faulted,
            BlockRegion::new(32, 96),
            BlockRegion::new(32, 64),
            None,
        ),
        PageMask::empty()
    );
}

#[test]
fn s6_thrashing_choose_pin_residency_guards_high_gpu_ids() {
    let cfg = ThrashingConfig::validated(true, 2, 1_000_000, 10_000_000, 10_000_000, 4);
    let mut pages = PageMask::empty();
    pages.set(0);

    // Preferred GPU IDs >= 63 (including 63, 64, 128, 255) must never panic on shift overflow
    // and must fall back cleanly to CPU when GPU0 and GPU1 thrash.
    for bad_gpu in [63u8, 64, 128, u8::MAX] {
        let mut st = BlockThrashingState::empty();
        let pref = Some(ProcessorId::Gpu(bad_gpu));
        let (h1, _) = st.record_fault_and_get_hint(&cfg, 1_000, ProcessorId::Gpu(0), &pages, pref);
        assert_eq!(h1, ThrashingHint::None);
        let (h2, _) = st.record_fault_and_get_hint(&cfg, 2_000, ProcessorId::Gpu(1), &pages, pref);
        assert_eq!(h2, ThrashingHint::None);
        let (h3, detected) =
            st.record_fault_and_get_hint(&cfg, 3_000, ProcessorId::Gpu(0), &pages, pref);
        assert!(detected, "bad_gpu={bad_gpu}");
        assert_eq!(
            h3,
            ThrashingHint::MapRemote {
                residency: ProcessorId::Cpu,
            },
            "bad_gpu={bad_gpu}"
        );
    }
}

#[test]
fn unmap_window_empty_mask_preserves_2m_pte_without_table_budget() {
    let mut t = FakeTree {
        budget: Some(0),
        ..FakeTree::default()
    };
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped2M)
    );
    assert_eq!(
        unmap_window(&mut t, WIN, &PageMask::empty()),
        UnmapResult::Unmapped
    );
    assert_eq!(t.slot(WIN), SlotState::Pte2M(pte_2m()));
    assert_eq!(
        translation(&t, WIN, 0),
        Some(mmu_v2::split_2m_pte(pte_2m(), 0))
    );
    assert_eq!(
        translation(&t, WIN, 511),
        Some(mmu_v2::split_2m_pte(pte_2m(), 511))
    );
}

#[test]
fn prefetch_compute_large_threshold_does_not_overflow() {
    let mut faulted = PageMask::empty();
    faulted.set(0);
    for thresh in [101u32, 0x8000_0000, u32::MAX] {
        assert_eq!(
            prefetch_compute(
                thresh,
                &faulted,
                BlockRegion::new(0, 2),
                BlockRegion::new(0, 2),
                None,
            ),
            PageMask::empty(),
            "threshold={thresh:#x}"
        );
    }
}

#[test]
fn s5_ce_payload_is_scoped_to_gsp_session_across_session_stop() {
    let live = full();
    let chunk = VramChunk::new(0, 42, 0x4000_0000);
    let mut masks = PlanMasks::empty();

    // 1. Clean session stop (`ce_quiesced = true`): clears old session's CE payload so the next healthy
    //    session (starting at progress 0) does NOT wait on old payload 100 and frees CPU backing cleanly.
    let mut clean = BlockResidency::empty();
    clean.has_cpu_chunk = true;
    clean.vram_chunk = Some(chunk);
    clean.apply_residency_cpu(&live, Some(100), 1);
    assert_eq!((clean.last_ce_payload, clean.last_ce_session), (100, 1));
    clean.mark_lost_on_session_stop(true);
    assert_eq!((clean.last_ce_payload, clean.last_ce_session), (0, 0));
    let p_clean = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &clean,
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 2,
            uvm_ch_progress: 0,
            flush: Some(FlushOutcome::Done),
        },
        &mut masks,
    );
    assert_eq!(p_clean.steps(), &[PlanStep::FreeCpuChunks]);

    // 2. Unquiesced session stop (`ce_quiesced = false`): preserves old session 1 fence so session 2
    //    NEVER emits a bogus cross-session WaitUvmChTracker(100), NEVER frees CPU backing prematurely,
    //    and reports PlanOutcome::BackingRetained (NOT NoOp!) while CPU backing remains attached.
    let mut unquiesced = BlockResidency::empty();
    unquiesced.has_cpu_chunk = true;
    unquiesced.vram_chunk = Some(chunk);
    unquiesced.apply_residency_cpu(&live, Some(100), 1);
    unquiesced.mark_lost_on_session_stop(false);
    assert!(unquiesced.unquiesced_session_fence);
    assert_eq!(
        (unquiesced.last_ce_payload, unquiesced.last_ce_session),
        (100, 1)
    );
    for progress in [0u64, 200] {
        let p = plan_block_teardown(
            &live,
            &PageMask::empty(),
            &unquiesced,
            &TeardownContext {
                uvm_ch_valid: true,
                uvm_ch_session: 2,
                uvm_ch_progress: progress,
                flush: Some(FlushOutcome::Done),
            },
            &mut masks,
        );
        assert_eq!(
            p.outcome(),
            PlanOutcome::BackingRetained,
            "retained CPU backing under foreign fence must report BackingRetained, not NoOp (progress={progress})"
        );
        assert!(
            !p.steps()
                .iter()
                .any(|s| matches!(s, PlanStep::WaitUvmChTracker { .. })),
            "must not emit cross-session WaitUvmChTracker (progress={progress})"
        );
        assert!(
            !p.steps().contains(&PlanStep::FreeCpuChunks),
            "must not free CPU backing while old session's unquiesced DMA fence remains"
        );
    }

    // 3. Nothing left to tear down (no CPU chunk, no VRAM chunk, no mappings): preserves PlanOutcome::NoOp.
    let empty_td = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &BlockResidency::empty(),
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 2,
            uvm_ch_progress: 0,
            flush: Some(FlushOutcome::Done),
        },
        &mut masks,
    );
    assert_eq!(empty_td.outcome(), PlanOutcome::NoOp);
    assert!(empty_td.is_empty());

    // 4. Successor session cannot migrate a block with an unquiesced prior-session fence to GPU, and even if a
    //    VRAM chunk is attached (with a zero-payload or successor-session CE update), teardown STILL refuses to
    //    release VRAM (quarantining it instead) and STILL retains CPU backing with PlanOutcome::BackingRetained.
    let blk = Block {
        start: 0x2000_0000,
        end: 0x201f_ffff,
    };
    let mig_after_unquiesced = plan_make_resident_gpu(
        &blk,
        &live,
        &live,
        &unquiesced,
        &GpuMigrateContext {
            uvm_ch_valid: true,
            pool_has_chunk: true,
            target_slot: SlotState::Empty,
            target_mapped: false,
            is_fault_service: false,
            can_sys_2m: true,
        },
        &mut masks,
    );
    assert_eq!(mig_after_unquiesced.outcome(), PlanOutcome::BackingRetained);
    assert!(mig_after_unquiesced.is_empty());

    // 4a. Attached VRAM chunk + zero-payload update keeping foreign session-1 fence -> QuarantineVramChunk (never Release).
    let chunk2 = VramChunk::new(0, 43, 0x4020_0000);
    let mut foreign_vram = unquiesced.clone();
    foreign_vram.apply_vram_chunk(chunk2);
    foreign_vram.apply_residency_gpu(&live, 0, 2);
    let p_foreign_vram = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &foreign_vram,
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 2,
            uvm_ch_progress: 500,
            flush: Some(FlushOutcome::Done),
        },
        &mut masks,
    );
    assert_eq!(p_foreign_vram.outcome(), PlanOutcome::BackingRetained);
    assert!(
        !p_foreign_vram
            .steps()
            .contains(&PlanStep::ReleaseVramChunk { chunk: chunk2 }),
        "must not release VRAM chunk while foreign-session fence is unresolved"
    );
    assert!(p_foreign_vram
        .steps()
        .contains(&PlanStep::QuarantineVramChunk { chunk: chunk2 }));
    assert!(!p_foreign_vram.steps().contains(&PlanStep::FreeCpuChunks));

    // 4b. Even if a successor-session CE payload (5, session 2) is committed on top of an unquiesced session-1
    //     fence, unquiesced_session_fence remains sticky so teardown STILL protects CPU backing, quarantines VRAM,
    //     and skips useless WaitUvmChTracker(5) (even when session 2 progress < 5) since no release can proceed.
    let mut successor_ce = unquiesced.clone();
    successor_ce.apply_vram_chunk(chunk2);
    successor_ce.apply_residency_gpu(&live, 5, 2);
    assert!(successor_ce.unquiesced_session_fence);
    for progress in [0u64, 100] {
        let p_succ = plan_block_teardown(
            &live,
            &PageMask::empty(),
            &successor_ce,
            &TeardownContext {
                uvm_ch_valid: true,
                uvm_ch_session: 2,
                uvm_ch_progress: progress,
                flush: Some(FlushOutcome::Done),
            },
            &mut masks,
        );
        assert_eq!(p_succ.outcome(), PlanOutcome::BackingRetained);
        assert!(
            !p_succ
                .steps()
                .iter()
                .any(|s| matches!(s, PlanStep::WaitUvmChTracker { .. })),
            "must not emit useless tracker wait when unquiesced prior fence already blocks all releases (progress={progress})"
        );
        assert!(!p_succ.steps().contains(&PlanStep::FreeCpuChunks));
        assert!(!p_succ
            .steps()
            .contains(&PlanStep::ReleaseVramChunk { chunk: chunk2 }));
        assert!(p_succ
            .steps()
            .contains(&PlanStep::QuarantineVramChunk { chunk: chunk2 }));
    }

    // 4c. Starting with a clear retention flag and a recorded session-1 payload, overwriting from session 2 via
    //     EITHER apply_residency_gpu OR apply_residency_cpu MUST flip unquiesced_session_fence to true and retain
    //     backing on teardown!
    let mut overwrite_gpu = BlockResidency::empty();
    overwrite_gpu.has_cpu_chunk = true;
    overwrite_gpu.apply_vram_chunk(chunk2);
    overwrite_gpu.apply_residency_gpu(&live, 100, 1);
    assert!(!overwrite_gpu.unquiesced_session_fence);
    overwrite_gpu.apply_residency_gpu(&live, 5, 2);
    assert!(overwrite_gpu.unquiesced_session_fence);
    let p_ov_gpu = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &overwrite_gpu,
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 2,
            uvm_ch_progress: 100,
            flush: Some(FlushOutcome::Done),
        },
        &mut masks,
    );
    assert_eq!(p_ov_gpu.outcome(), PlanOutcome::BackingRetained);
    assert!(!p_ov_gpu.steps().contains(&PlanStep::FreeCpuChunks));
    assert!(p_ov_gpu
        .steps()
        .contains(&PlanStep::QuarantineVramChunk { chunk: chunk2 }));

    let mut overwrite_cpu = BlockResidency::empty();
    overwrite_cpu.has_cpu_chunk = true;
    overwrite_cpu.apply_residency_cpu(&live, Some(100), 1);
    assert!(!overwrite_cpu.unquiesced_session_fence);
    overwrite_cpu.apply_residency_cpu(&live, Some(6), 2);
    assert!(overwrite_cpu.unquiesced_session_fence);
    let p_ov_cpu = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &overwrite_cpu,
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 2,
            uvm_ch_progress: 100,
            flush: Some(FlushOutcome::Done),
        },
        &mut masks,
    );
    assert_eq!(p_ov_cpu.outcome(), PlanOutcome::BackingRetained);
    assert!(!p_ov_cpu.steps().contains(&PlanStep::FreeCpuChunks));

    // 4d. VRAM-only teardown (has_cpu_chunk == false) that can only quarantine VRAM (foreign fence OR failed flush)
    //     MUST also report PlanOutcome::BackingRetained alongside QuarantineVramChunk.
    let mut vram_only = BlockResidency::empty();
    vram_only.vram_chunk = Some(chunk2);
    vram_only.last_ce_payload = 100;
    vram_only.last_ce_session = 1;
    let p_vram_foreign = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &vram_only,
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 2,
            uvm_ch_progress: 200,
            flush: Some(FlushOutcome::Done),
        },
        &mut masks,
    );
    assert_eq!(p_vram_foreign.outcome(), PlanOutcome::BackingRetained);
    assert_eq!(
        p_vram_foreign.steps(),
        &[PlanStep::QuarantineVramChunk { chunk: chunk2 }]
    );
    let p_vram_failed_flush = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &vram_only,
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 1,
            uvm_ch_progress: 200,
            flush: Some(FlushOutcome::Failed),
        },
        &mut masks,
    );
    assert_eq!(p_vram_failed_flush.outcome(), PlanOutcome::BackingRetained);
    assert_eq!(
        p_vram_failed_flush.steps(),
        &[PlanStep::QuarantineVramChunk { chunk: chunk2 }]
    );

    // 5. Same-session invalid channel with CPU chunk and unreached CE payload -> BackingRetained (not NoOp).
    let mut inv_cpu_only = BlockResidency::empty();
    inv_cpu_only.has_cpu_chunk = true;
    inv_cpu_only.apply_residency_cpu(&live, Some(50), 1);
    let p_inv_cpu = plan_block_teardown(
        &live,
        &PageMask::empty(),
        &inv_cpu_only,
        &TeardownContext {
            uvm_ch_valid: false,
            uvm_ch_session: 1,
            uvm_ch_progress: 10,
            flush: Some(FlushOutcome::Done),
        },
        &mut masks,
    );
    assert_eq!(p_inv_cpu.outcome(), PlanOutcome::BackingRetained);
    assert!(p_inv_cpu.is_empty());
}

#[test]
fn s6_vram_lru_reservation_prevents_slot_reuse_aliasing_and_invalidation_quarantines() {
    let mut lru: VramLru<4> = VramLru::new();
    let recycled = VramChunk::new(0, 7, 0x1000_0000);

    // 1. Pick A, unregister A while InEviction, register B with the SAME recycled slab_id (gets same slot!),
    //    and pick B: stale completion and abort from A MUST be rejected and leave B InEviction.
    let slot_a = lru.register(recycled, 1, 0x2000_0000, false).unwrap();
    let cand_a = lru.pick_victim(0, None).unwrap();
    assert_eq!(cand_a.slot, slot_a);
    assert_ne!(cand_a.reservation, 0);
    assert!(lru.unregister(slot_a, recycled.slab_id, false));

    let slot_b = lru.register(recycled, 2, 0x3000_0000, false).unwrap();
    assert_eq!(slot_b, slot_a, "free list must exercise slot reuse");
    let cand_b = lru.pick_victim(0, None).unwrap();
    assert_eq!(cand_b.slot, slot_b);
    assert_ne!(cand_b.reservation, cand_a.reservation);

    // Stale operations from A fail and leave B untouched in InEviction.
    assert!(!lru.finish_eviction_reclaimed(slot_a, recycled.slab_id, cand_a.reservation));
    assert!(!lru.abort_eviction(slot_a, recycled.slab_id, cand_a.reservation, true));
    assert_eq!(lru.hdr.in_eviction_count(), 1);
    assert_eq!(lru.hdr.active_count(), 1);
    assert!(lru.check_invariants());

    // B's own reservation succeeds.
    assert!(lru.finish_eviction_reclaimed(slot_b, recycled.slab_id, cand_b.reservation));
    assert_eq!(lru.hdr.in_eviction_count(), 0);
    assert_eq!(lru.hdr.active_count(), 0);
    assert!(lru.check_invariants());

    // 2. Invalidation after victim pick: finish_eviction_reclaimed must return false, leave the entry
    //    quarantined (slot NOT freed), account for it in quarantined_count, and reject retries.
    let c2 = VramChunk::new(0, 9, 0x1020_0000);
    let slot_c = lru.register(c2, 3, 0x4000_0000, false).unwrap();
    let cand_c = lru.pick_victim(0, None).unwrap();
    lru.invalidate_all();
    assert!(!lru.finish_eviction_reclaimed(slot_c, c2.slab_id, cand_c.reservation));
    assert_eq!(lru.entries[slot_c as usize].chunk, c2);
    assert_eq!(lru.entries[slot_c as usize].owner, 3);
    assert_eq!(lru.entries[slot_c as usize].state, LRU_STATE_QUARANTINED);
    assert_eq!(lru.hdr.in_eviction_count(), 0);
    assert_eq!(lru.hdr.active_count(), 0);
    assert_eq!(lru.hdr.quarantined_count(), 1);
    assert!(lru.check_invariants());
    // Retrying completion does not double-count quarantine.
    assert!(!lru.finish_eviction_reclaimed(slot_c, c2.slab_id, cand_c.reservation));
    assert_eq!(lru.hdr.quarantined_count(), 1);
    assert_eq!(lru.entries[slot_c as usize].chunk, c2);
    assert_eq!(lru.entries[slot_c as usize].state, LRU_STATE_QUARANTINED);
}

#[test]
fn s6_vram_lru_abort_restores_unused_victim_to_unused_list_with_position() {
    let mut lru: VramLru<4> = VramLru::new();
    let c1 = VramChunk::new(0, 11, 0x1000_0000);
    let c2 = VramChunk::new(0, 12, 0x1020_0000);
    let c3 = VramChunk::new(0, 13, 0x1040_0000);

    let s1 = lru.register(c1, 1, 0x2000_0000, false).unwrap();
    let s2 = lru.register(c2, 1, 0x2020_0000, false).unwrap();
    let _s3 = lru.register(c3, 1, 0x2040_0000, false).unwrap();
    assert!(lru.mark_unused(s1, c1.slab_id));
    assert!(lru.mark_unused(s2, c2.slab_id));
    assert!(lru.check_invariants());

    // Pick oldest UNUSED victim c1, abort with move_to_tail = false -> restores to HEAD of UNUSED
    // so c1 is STILL picked ahead of later-marked UNUSED c2 and USED c3.
    let cand1 = lru.pick_victim(0, None).unwrap();
    assert_eq!(cand1.chunk, c1);
    assert!(cand1.was_unused);
    assert!(lru.abort_eviction(cand1.slot, c1.slab_id, cand1.reservation, false));
    assert_eq!(lru.entries[s1 as usize].state, LRU_STATE_UNUSED);
    assert!(lru.check_invariants());

    let cand1_again = lru.pick_victim(0, None).unwrap();
    assert_eq!(cand1_again.chunk, c1);
    assert!(cand1_again.was_unused);

    // Abort with move_to_tail = true -> restores to TAIL of UNUSED, behind c2 but STILL ahead of USED c3!
    assert!(lru.abort_eviction(cand1_again.slot, c1.slab_id, cand1_again.reservation, true));
    assert_eq!(lru.entries[s1 as usize].state, LRU_STATE_UNUSED);
    assert!(lru.check_invariants());

    let pick_a = lru.pick_victim(0, None).unwrap();
    assert_eq!(pick_a.chunk, c2);
    assert!(pick_a.was_unused);
    let pick_b = lru.pick_victim(0, None).unwrap();
    assert_eq!(pick_b.chunk, c1);
    assert!(pick_b.was_unused);
    let pick_c = lru.pick_victim(0, None).unwrap();
    assert_eq!(pick_c.chunk, c3);
    assert!(!pick_c.was_unused);
    assert!(lru.check_invariants());
}

#[test]
fn s6_vram_lru_contended_unused_victims_progress_to_used_while_preserving_unused_class() {
    let mut lru: VramLru<8> = VramLru::new();
    let a1 = VramChunk::new(0, 21, 0x1000_0000);
    let a2 = VramChunk::new(0, 22, 0x1020_0000);
    let b = VramChunk::new(0, 23, 0x1040_0000);

    // Register `b` at the SAME block address (0x2000_0000) as `a1` under owner 2 so excluding
    // owner 1's block at 0x2000_0000 verifies both `owner` and `block_start` are compared.
    let sa1 = lru.register(a1, 1, 0x2000_0000, false).unwrap();
    let sa2 = lru.register(a2, 1, 0x2020_0000, false).unwrap();
    let _sb = lru.register(b, 2, 0x2000_0000, false).unwrap();
    assert!(lru.mark_unused(sa1, a1.slab_id));
    assert!(lru.mark_unused(sa2, a2.slab_id));
    assert!(lru.check_invariants());

    // Fresh pass (before any contention skip tags exist): verify explicit exclusion independently of `skip_pass`.
    // 1. A1 (owner 1, 0x2000_0000) is at UNUSED head; excluding (1, 0x2000_0000) must skip A1 and select A2
    //    (owner 1, 0x2020_0000).
    // 2. With A2 still reserved, the same exclusion must still skip A1 yet permit B at A1's address under owner 2.
    let pass0 = lru.begin_eviction_pass();
    let ex1 = lru
        .pick_victim_for_pass(0, Some((1, 0x2000_0000)), pass0)
        .unwrap();
    assert_eq!(ex1.chunk, a2);
    assert!(ex1.was_unused);
    let ex2 = lru
        .pick_victim_for_pass(0, Some((1, 0x2000_0000)), pass0)
        .unwrap();
    assert_eq!(ex2.chunk, b);
    assert!(!ex2.was_unused);
    assert!(lru.abort_eviction_for_pass(
        ex2.slot,
        b.slab_id,
        ex2.reservation,
        false,
        EvictionPass::NONE,
    ));
    assert!(lru.abort_eviction_for_pass(
        ex1.slot,
        a2.slab_id,
        ex1.reservation,
        true,
        EvictionPass::NONE,
    ));
    assert!(lru.check_invariants());

    // Pass 1: O(1) per-candidate pass-scoped skip tags let two contended UNUSED victims (A1, A2) progress cleanly
    // to USED chunk B without cycling A1 <-> A2 and without demoting A1/A2 out of the UNUSED class.
    let pass1 = lru.begin_eviction_pass();
    let c1 = lru
        .pick_victim_for_pass(0, Some((99, 0x9000_0000)), pass1)
        .unwrap();
    assert_eq!(c1.chunk, a1);
    assert!(c1.was_unused);
    assert!(lru.abort_eviction_for_pass(c1.slot, a1.slab_id, c1.reservation, true, pass1));

    let c2 = lru
        .pick_victim_for_pass(0, Some((99, 0x9000_0000)), pass1)
        .unwrap();
    assert_eq!(c2.chunk, a2);
    assert!(c2.was_unused);
    assert!(lru.abort_eviction_for_pass(c2.slot, a2.slab_id, c2.reservation, true, pass1));

    // Reaches USED chunk B (even while excluding owner 1's block at the same 0x2000_0000 address)!
    let c3 = lru
        .pick_victim_for_pass(0, Some((1, 0x2000_0000)), pass1)
        .unwrap();
    assert_eq!(c3.chunk, b);
    assert!(!c3.was_unused);
    assert!(lru.abort_eviction_for_pass(
        c3.slot,
        b.slab_id,
        c3.reservation,
        false,
        EvictionPass::NONE,
    ));
    assert!(lru.check_invariants());

    // Pass 2 (fresh pass): A1 and A2 BOTH retained their UNUSED class and are picked ahead of B!
    assert_eq!(lru.entries[sa1 as usize].state, LRU_STATE_UNUSED);
    assert_eq!(lru.entries[sa2 as usize].state, LRU_STATE_UNUSED);
    let pass2 = lru.begin_eviction_pass();
    let next1 = lru.pick_victim_for_pass(0, None, pass2).unwrap();
    assert!(next1.was_unused);
    assert!(next1.chunk == a1 || next1.chunk == a2);
    let next2 = lru.pick_victim_for_pass(0, None, pass2).unwrap();
    assert!(next2.was_unused);
    assert_ne!(next2.chunk, next1.chunk);
    let next3 = lru.pick_victim_for_pass(0, None, pass2).unwrap();
    assert_eq!(next3.chunk, b);
    assert!(!next3.was_unused);
    assert!(lru.check_invariants());
}

#[test]
fn s6_vram_lru_pre_wrap_abort_restores_victim_without_poisoning_post_wrap_pass() {
    let mut lru: VramLru<4> = VramLru::new();
    let v = VramChunk::new(0, 31, 0x2000_0000);
    let b = VramChunk::new(0, 32, 0x2020_0000);
    let sv = lru.register(v, 7, 0x4000_0000, false).unwrap();
    let _sb = lru.register(b, 8, 0x5000_0000, false).unwrap();
    assert!(lru.mark_unused(sv, v.slab_id));

    // Tag `v` with a nonzero pre-wrap skip_pass (`u32::MAX - 1`) via a contended abort first so the wrap below
    // actually has a nonzero tag to sweep back to 0.
    lru.hdr.set_next_evict_pass_for_test(u32::MAX - 2);
    let pass_prev = lru.begin_eviction_pass();
    assert_eq!(pass_prev.id, u32::MAX - 1);
    assert_eq!(pass_prev.generation, 0);
    let prev_cand = lru.pick_victim_for_pass(0, None, pass_prev).unwrap();
    assert_eq!(prev_cand.chunk, v);
    assert!(lru.abort_eviction_for_pass(
        prev_cand.slot,
        v.slab_id,
        prev_cand.reservation,
        false,
        pass_prev,
    ));
    assert_eq!(lru.entries[sv as usize].skip_pass, u32::MAX - 1);

    // Start pass u32::MAX in generation 0 and reserve `v` (eligible because skip_pass < u32::MAX; its nonzero
    // pre-wrap skip_pass remains u32::MAX - 1 until the wrap sweeps it).
    let pass_pre = lru.begin_eviction_pass();
    assert_eq!(pass_pre.id, u32::MAX);
    assert_eq!(pass_pre.generation, 0);
    assert!(lru.is_pass_current(pass_pre));
    let cand = lru.pick_victim_for_pass(0, None, pass_pre).unwrap();
    assert_eq!(cand.chunk, v);
    assert!(cand.was_unused);

    // Another caller begins a pass that wraps 32-bit pass IDs into generation 1, sweeping `v`'s nonzero pre-wrap
    // skip_pass back to 0 while leaving pass_pre's reservation intact.
    let pass_post = lru.begin_eviction_pass();
    assert_eq!(pass_post.id, 1);
    assert_eq!(pass_post.generation, 1);
    assert!(!lru.is_pass_current(pass_pre));
    assert!(lru.is_pass_current(pass_post));
    assert_eq!(
        lru.entries[sv as usize].skip_pass, 0,
        "wrap must sweep nonzero pre-wrap skip_pass back to 0"
    );

    // Pre-wrap caller aborts `v` to head with its still-valid reservation: must restore `v` to UNUSED WITHOUT
    // writing stale u32::MAX into generation 1's skip_pass!
    assert!(lru.abort_eviction_for_pass(cand.slot, v.slab_id, cand.reservation, false, pass_pre));
    assert_eq!(lru.entries[sv as usize].state, LRU_STATE_UNUSED);
    assert_eq!(lru.entries[sv as usize].skip_pass, 0);
    assert!(lru.check_invariants());

    // Stale pre-wrap pass MUST be rejected before scanning (even though `v` and `b` are evictable) so retry
    // callers restart cleanly with a fresh pass instead of looping on an untagged contended victim.
    assert!(lru.pick_victim_for_pass(0, None, pass_pre).is_none());

    // Unscoped `pick_victim` (`EvictionPass::NONE`) still works cleanly, and post-wrap `pass_post` immediately
    // selects the restored victim `v` ahead of `b`.
    let picked = lru.pick_victim_for_pass(0, None, pass_post).unwrap();
    assert_eq!(picked.chunk, v);
    assert!(picked.was_unused);

    // A fabricated future pass ID in the current generation is rejected by both pick and abort-tagging.
    let future_pass = EvictionPass {
        id: 99,
        generation: pass_post.generation,
    };
    assert!(!lru.is_pass_current(future_pass));
    assert!(lru.pick_victim_for_pass(0, None, future_pass).is_none());
    assert!(lru.abort_eviction_for_pass(
        picked.slot,
        v.slab_id,
        picked.reservation,
        false,
        future_pass,
    ));
    assert_eq!(lru.entries[sv as usize].skip_pass, 0);
    assert_eq!(
        lru.pick_victim_for_pass(0, None, pass_post).unwrap().chunk,
        v
    );
    assert!(lru.check_invariants());
}

#[test]
fn s6_evict_partial_closed_pages_clears_vram_residency_without_copying_closed_pages() {
    let blk = Block {
        start: 0x4000_0000,
        end: 0x401f_ffff,
    };
    let chunk = VramChunk::new(0, 55, 0x3000_0000);
    let mut p0 = PageMask::empty();
    p0.set(0);
    let mut p1 = PageMask::empty();
    p1.set(1);
    let both = p0.or(&p1);

    let mut st = BlockResidency::empty();
    st.vram_chunk = Some(chunk);
    st.gpu_resident = both;
    st.gpu_mapped_vid = both;
    assert_eq!(st.check_invariants(), Ok(()));

    // Close page 0 via partial teardown: revokes page 0's VID mapping, leaves page 0's gpu_resident bit set.
    let mut masks = PlanMasks::empty();
    let td = plan_block_teardown(
        &p0,
        &p1,
        &st,
        &TeardownContext {
            uvm_ch_valid: true,
            uvm_ch_session: 1,
            uvm_ch_progress: 0,
            flush: Some(FlushOutcome::Done),
        },
        &mut masks,
    );
    assert_eq!(td.outcome(), PlanOutcome::Planned);
    st.apply_revoke_all_gpu(&masks.gpu_revoke);
    assert_eq!(st.check_invariants(), Ok(()));

    // Now evict with only page 1 still live: copy/migrate ONLY page 1, never page 0, and detaching
    // the chunk clears page 0's remaining VRAM residency so invariants hold.
    let ev = plan_evict_block_to_cpu(
        &blk,
        &p1,
        &st,
        &EvictContext {
            uvm_ch_valid: true,
            recycle: true,
            cross_owner: true,
        },
        &mut masks,
    );
    assert_eq!(ev.outcome(), PlanOutcome::Planned);
    assert_eq!(masks.copy_pages, p1);
    assert_eq!(masks.residency_migrated, p1);
    assert!(!masks.copy_pages.test(0));

    st.apply_revoke_gpu_vid(&masks.gpu_revoke);
    st.apply_cpu_chunk(false);
    st.apply_residency_cpu(&masks.residency_migrated, None, 1);
    st.apply_detach_vram_chunk();
    assert_eq!(st.check_invariants(), Ok(()));
    assert_eq!(st.vram_chunk, None);
    assert!(st.gpu_resident.is_empty());
    assert_eq!(st.cpu_resident, p1);
    assert!(!st.cpu_resident.test(0));
}

#[test]
fn s6_thrashing_pin_expiry_resets_count_and_disjoint_pages_do_not_thrash() {
    let cfg = ThrashingConfig::S6_DEFAULT;
    let gpu0 = ProcessorId::Gpu(0);
    let mut p0 = PageMask::empty();
    p0.set(0);
    let mut p1 = PageMask::empty();
    p1.set(1);
    let mut p2 = PageMask::empty();
    p2.set(2);
    let mut p3 = PageMask::empty();
    p3.set(3);

    // 1. Disjoint pages touched by alternating CPU/GPU within lapse_ns MUST NOT trigger thrashing.
    let mut disjoint = BlockThrashingState::empty();
    let t0 = 10_000_000u64;
    assert_eq!(
        disjoint.record_fault_and_get_hint(&cfg, t0, ProcessorId::Cpu, &p0, None),
        (ThrashingHint::None, false)
    );
    assert_eq!(
        disjoint.record_fault_and_get_hint(&cfg, t0 + 1_000_000, gpu0, &p1, None),
        (ThrashingHint::None, false)
    );
    assert_eq!(
        disjoint.record_fault_and_get_hint(&cfg, t0 + 2_000_000, ProcessorId::Cpu, &p2, None),
        (ThrashingHint::None, false)
    );
    assert_eq!(
        disjoint.record_fault_and_get_hint(&cfg, t0 + 3_000_000, gpu0, &p3, None),
        (ThrashingHint::None, false)
    );
    assert!(!disjoint.is_pinned());

    // 2. Pin expiry resets detection counts: same-GPU faults every 10 ms through pin_deadline_ns
    //    MUST NOT immediately re-pin after expiry.
    let mut st = BlockThrashingState::empty();
    let _ = st.record_fault_and_get_hint(&cfg, t0, ProcessorId::Cpu, &p0, None);
    let _ = st.record_fault_and_get_hint(&cfg, t0 + 1_000_000, gpu0, &p0, None);
    let _ = st.record_fault_and_get_hint(&cfg, t0 + 2_000_000, ProcessorId::Cpu, &p0, None);
    let (h, detected) = st.record_fault_and_get_hint(&cfg, t0 + 3_000_000, gpu0, &p0, None);
    assert!(detected);
    assert_eq!(
        h,
        ThrashingHint::MapRemote {
            residency: ProcessorId::Cpu
        }
    );
    let deadline = st.pin_deadline_ns;
    // Issue same-GPU faults every 10 ms up to just before deadline: remains pinned.
    let mut ts = t0 + 13_000_000;
    while ts < deadline {
        let (hp, det) = st.record_fault_and_get_hint(&cfg, ts, gpu0, &p0, None);
        assert!(!det);
        assert_eq!(
            hp,
            ThrashingHint::MapRemote {
                residency: ProcessorId::Cpu
            }
        );
        ts += 10_000_000;
    }
    // At deadline: pin expires, detection count AND stale thrashing_pages prefetch exclusions clear;
    // a fault on another page (or same GPU on p0) must return None and leave thrashing_pages_opt() == None!
    let (after_h, after_det) = st.record_fault_and_get_hint(&cfg, deadline, gpu0, &p1, None);
    assert_eq!(after_h, ThrashingHint::None);
    assert!(!after_det);
    assert!(!st.is_pinned());
    assert_eq!(
        st.thrashing_pages_opt(),
        None,
        "pin expiry must clear stale thrashing_pages prefetch exclusions"
    );
    // Same-GPU fault on p0 after pin expiry still returns None (not re-pinned).
    assert_eq!(
        st.record_fault_and_get_hint(&cfg, deadline + 1_000_000, gpu0, &p0, None),
        (ThrashingHint::None, false)
    );
    assert!(!st.is_pinned());
    assert_eq!(st.thrashing_pages_opt(), None);
}

#[test]
fn s6_thrashing_active_pin_keeps_unrelated_pages_unpinned_and_scopes_mixed_masks() {
    let cfg = ThrashingConfig::S6_DEFAULT;
    let gpu0 = ProcessorId::Gpu(0);
    let mut p0 = PageMask::empty();
    p0.set(0);
    let mut p1 = PageMask::empty();
    p1.set(1);
    let p01 = p0.or(&p1);
    let t0 = 10_000_000u64;

    // 1. Pin page 0 via rapid CPU<->GPU ping-pong.
    let mut st = BlockThrashingState::empty();
    let _ = st.record_fault_and_get_hint(&cfg, t0, ProcessorId::Cpu, &p0, None);
    let _ = st.record_fault_and_get_hint(&cfg, t0 + 1_000_000, gpu0, &p0, None);
    let _ = st.record_fault_and_get_hint(&cfg, t0 + 2_000_000, ProcessorId::Cpu, &p0, None);
    let (h0, det0) = st.record_fault_and_get_hint(&cfg, t0 + 3_000_000, gpu0, &p0, None);
    assert!(det0);
    assert_eq!(
        h0,
        ThrashingHint::MapRemote {
            residency: ProcessorId::Cpu
        }
    );
    assert!(st.is_pinned());
    assert!(st.pinned_pages.test(0));
    assert!(!st.pinned_pages.test(1));
    assert!(st.thrashing_pages_opt().unwrap().test(0));
    assert!(!st.thrashing_pages_opt().unwrap().test(1));

    // 2. While page 0 is pinned, a first GPU fault on unrelated page 1 MUST NOT receive MapRemote
    //    and MUST NOT enter pinned_pages or thrashing_pages.
    let (h1, det1) = st.record_fault_and_get_hint(&cfg, t0 + 4_000_000, gpu0, &p1, None);
    assert_eq!(h1, ThrashingHint::None);
    assert!(!det1);
    assert!(st.pinned_pages.test(0));
    assert!(!st.pinned_pages.test(1));
    assert!(!st.thrashing_pages.test(1));

    // 3. Mixed fault mask {p0 (pinned), p1 (unpinned, below threshold)}:
    //    - record_fault_and_get_hint_into scopes the returned hint strictly to mitigated_pages == {p0},
    //      advances p1's per-page detection without pinning p1;
    //    - convenience wrapper record_fault_and_get_hint refuses to return a blanket MapRemote over p1.
    let mut mitigated = PageMask::empty();
    let (hm, detm) = st.record_fault_and_get_hint_into(
        &cfg,
        t0 + 5_000_000,
        ProcessorId::Cpu,
        &p01,
        None,
        &mut mitigated,
    );
    assert!(!detm);
    assert_eq!(
        hm,
        ThrashingHint::Pin {
            residency: ProcessorId::Cpu
        }
    );
    assert_eq!(
        mitigated, p0,
        "mixed mask hint must cover ONLY pinned page 0"
    );
    assert!(!st.pinned_pages.test(1));
    assert!(!st.thrashing_pages.test(1));

    // Convenience wrapper on mixed {p0, p1} (GPU fault -> p1 consecutive becomes 2 < 3) returns None (no blanket hint)
    // and keeps p1 out of pinned_pages/thrashing_pages.
    let (hm_wrap, det_wrap) = st.record_fault_and_get_hint(&cfg, t0 + 6_000_000, gpu0, &p01, None);
    assert_eq!(hm_wrap, ThrashingHint::None);
    assert!(!det_wrap);
    assert!(!st.pinned_pages.test(1));
    assert!(!st.thrashing_pages.test(1));

    // 4. Next CPU fault on p1 reaches threshold 3 -> ONLY now does p1 enter pinned_pages/thrashing_pages with newly_detected=true!
    let (h1_pin, det1_pin) = st.record_fault_and_get_hint_into(
        &cfg,
        t0 + 7_000_000,
        ProcessorId::Cpu,
        &p01,
        None,
        &mut mitigated,
    );
    assert!(det1_pin);
    assert_eq!(
        h1_pin,
        ThrashingHint::Pin {
            residency: ProcessorId::Cpu
        }
    );
    assert_eq!(mitigated, p01);
    assert!(st.pinned_pages.test(0) && st.pinned_pages.test(1));
    assert!(st.thrashing_pages.test(0) && st.thrashing_pages.test(1));
}

#[test]
fn s5_merge_2m_requires_pre_install_invalidate_in_fake_tree() {
    let mut t = FakeTree::default();
    map_window(&mut t, WIN, &full(), None, &pte_4k).unwrap();
    unmap_window(&mut t, WIN, &full());
    merge_prepare(&mut t, WIN);
    assert!(t.pending_merge_inval.contains(&WIN));

    // Installing a 2 MiB PTE before invalidating the detached 4 KiB table MUST be rejected.
    let rejected = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k);
    }));
    assert!(
        rejected.is_err(),
        "FakeTree must reject 2 MiB install without pre-install invalidate"
    );

    // Once invalidated, installing the 2 MiB PTE succeeds cleanly.
    t.invalidate();
    assert_eq!(
        map_window(&mut t, WIN, &full(), Some(pte_2m()), &pte_4k),
        Ok(MapResult::Mapped2M)
    );
}
