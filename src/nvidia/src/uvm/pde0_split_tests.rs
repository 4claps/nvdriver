//! `pde0_split` on a model PDE0 entry that also tracks what the GPU walk translates and whether its TLB may still
//! hold a 2 MiB PTE, and, for sequences of writes and unmaps, against what stock's block state would map.
extern crate std;

use super::mmu_v2::{self, PTE_KIND_GENERIC_16BX2, PTE_KIND_PITCH, PTE_VALID_TRUE};
use super::mmu_v3::{self, Aperture};
use super::pde0_split::{
    split_2m, unmap_2m, unmap_4k, unmap_4k_now, write_2m, write_4k, Pde0Entry, Split2m, Unmap4k,
    Write2m, Write4k,
};
use super::va_space::Protection;
use std::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Begin,
    Alloc(usize),
    Free(usize),
    Pte(usize, u16),
    Clear,
    Pde(usize),
    Invalidate,
    End,
    Pte2m,
    Mark(u16),
    Forget,
}

/// One PDE0 entry and its 4 KiB tables.
struct Model {
    /// The tree's entries are in MMU format version 3.
    v3: bool,
    low: u64,
    pde: Option<usize>,
    tables: Vec<[u64; 512]>,
    /// Tables that can still be allocated.
    memory: usize,
    /// Whether `begin_split` is granted.
    invalidates: bool,
    /// Bit `n` set: the `n`-th invalidate (from 0) does not complete.
    failing_invalidates: u32,
    issued_invalidates: u32,
    in_split: bool,
    /// The entry held a valid 2 MiB PTE since the last invalidate: the TLB may still cache it.
    tlb_2m: bool,
    /// Whether the second invalidate of a split failed after publishing `pde`.
    pending_invalidate: bool,
    /// The pages `set_unmapped` recorded, whether it can record one, and whether one was lost.
    unmapped: Vec<bool>,
    record_memory: bool,
    unmapped_lost: bool,
    /// Every page's translation before the write and the one expected after it.
    before: Vec<Option<u64>>,
    after: Vec<Option<u64>>,
    ops: Vec<Op>,
}

impl Model {
    fn empty() -> Self {
        Self {
            v3: false,
            low: 0,
            pde: None,
            tables: Vec::new(),
            memory: 4,
            invalidates: true,
            failing_invalidates: 0,
            issued_invalidates: 0,
            in_split: false,
            tlb_2m: false,
            pending_invalidate: false,
            unmapped: std::vec![false; 512],
            record_memory: true,
            unmapped_lost: false,
            before: std::vec![None; 512],
            after: std::vec![None; 512],
            ops: Vec::new(),
        }
    }

    fn with_2m(pte_2m: u64) -> Self {
        Self::with_2m_in(false, pte_2m)
    }

    /// [`Self::with_2m`] in a tree of MMU format version 3 when `v3`.
    fn with_2m_in(v3: bool, pte_2m: u64) -> Self {
        let mut m = Self::empty();
        m.v3 = v3;
        m.low = pte_2m;
        m.tlb_2m = true;
        m.before = (0..512).map(|i| Some(m.split(pte_2m, i))).collect();
        m.after = m.before.clone();
        m
    }

    /// What the GPU walk translates page `page` of a window held by the 2 MiB PTE `pte_2m` to, in the model's format.
    fn split(&self, pte_2m: u64, page: usize) -> u64 {
        if self.v3 {
            mmu_v3::split_2m_pte(pte_2m, page)
        } else {
            mmu_v2::split_2m_pte(pte_2m, page)
        }
    }

    /// The write under test is page `index` to `pte`.
    fn expect(&mut self, index: u16, pte: u64) {
        self.after = self.before.clone();
        self.after[usize::from(index)] = (pte & PTE_VALID_TRUE != 0).then_some(pte);
    }

    /// What the GPU walk finds for page `page` of the window.
    fn translate(&self, page: usize) -> Option<u64> {
        if self.low & PTE_VALID_TRUE != 0 {
            return Some(self.split(self.low, page));
        }
        let pte = self.tables[self.pde?][page];
        (pte & PTE_VALID_TRUE != 0).then_some(pte)
    }

    /// No page ever translates to anything but its old or its new PTE.
    fn check_walk(&self) {
        for page in 0..512 {
            let now = self.translate(page);
            assert!(
                now.is_none() || now == self.before[page] || now == self.after[page],
                "page {page} translates to {now:x?} after {:?}",
                self.ops.last()
            );
        }
    }

    fn check_done(&self) {
        for page in 0..512 {
            assert_eq!(self.translate(page), self.after[page], "page {page}");
        }
        assert!(!self.in_split);
    }

    /// Every page's translation now.
    fn view(&self) -> Vec<Option<u64>> {
        (0..512).map(|page| self.translate(page)).collect()
    }

    /// The TLB invalidate the tree's callers issue after an unmap (`flush_gpu_tlb` after `unmap_range`).
    fn caller_flush(&mut self) {
        self.tlb_2m = self.low & PTE_VALID_TRUE != 0;
    }
}

impl Pde0Entry for Model {
    type Table = usize;

    fn v3(&self) -> bool {
        self.v3
    }

    fn table(&self) -> Option<usize> {
        self.pde
    }

    fn low(&self) -> Option<u64> {
        Some(self.low)
    }

    fn unmapped(&self) -> [u64; 8] {
        let mut set = [0u64; 8];
        for (page, _) in self.unmapped.iter().enumerate().filter(|(_, u)| **u) {
            set[page / 64] |= 1 << (page % 64);
        }
        set
    }

    fn unmapped_known(&self) -> bool {
        !self.unmapped_lost
    }

    fn set_unmapped(&mut self, index: u16) -> bool {
        self.ops.push(Op::Mark(index));
        if !self.record_memory {
            self.unmapped_lost = true;
            return false;
        }
        self.unmapped[usize::from(index)] = true;
        true
    }

    fn forget_unmapped(&mut self) {
        self.unmapped.fill(false);
        self.ops.push(Op::Forget);
    }

    fn alloc_table(&mut self) -> Option<usize> {
        self.memory = self.memory.checked_sub(1)?;
        self.tables.push([0; 512]);
        self.ops.push(Op::Alloc(self.tables.len() - 1));
        Some(self.tables.len() - 1)
    }

    fn free_table(&mut self, table: usize) {
        // only the last table allocated, which nothing links, is ever freed
        assert_eq!(table + 1, self.tables.len());
        assert_ne!(self.pde, Some(table));
        self.tables.pop();
        self.memory += 1;
        self.ops.push(Op::Free(table));
    }

    fn write_pte(&mut self, table: usize, index: u16, pte: u64) {
        self.tables[table][usize::from(index)] = pte;
        self.ops.push(Op::Pte(table, index));
        self.check_walk();
    }

    fn write_2m(&mut self, pte: u64) {
        assert_eq!(self.pde, None, "2 MiB PTE written over a 4 KiB table");
        self.low = pte;
        self.tlb_2m |= pte & PTE_VALID_TRUE != 0;
        self.ops.push(Op::Pte2m);
        self.check_walk();
    }

    fn clear(&mut self) {
        self.low = 0;
        self.pde = None;
        self.ops.push(Op::Clear);
        self.check_walk();
    }

    fn write_pde(&mut self, table: usize) {
        // a PDE replaces only an invalid entry whose 2 MiB PTE the TLB no longer holds (uvm_va_block.c:6646-6676)
        assert!(
            !self.tlb_2m,
            "PDE written while the TLB may hold the 2 MiB PTE"
        );
        self.low = 0;
        self.pde = Some(table);
        self.ops.push(Op::Pde(table));
        self.check_walk();
    }

    fn begin_split(&mut self) -> bool {
        if self.invalidates {
            self.in_split = true;
            self.ops.push(Op::Begin);
        }
        self.invalidates
    }

    fn invalidate(&mut self) -> bool {
        assert!(self.in_split, "invalidate outside begin_split/end_split");
        let n = self.issued_invalidates;
        self.issued_invalidates += 1;
        self.ops.push(Op::Invalidate);
        if self.failing_invalidates >> n & 1 != 0 {
            // the TLB keeps whatever it held
            return false;
        }
        self.tlb_2m = self.low & PTE_VALID_TRUE != 0;
        true
    }

    fn pending_invalidate(&self) -> bool {
        self.pending_invalidate
    }

    fn set_pending_invalidate(&mut self, pending: bool) {
        self.pending_invalidate = pending;
    }

    fn end_split(&mut self) {
        assert!(self.in_split);
        self.in_split = false;
        self.ops.push(Op::End);
    }
}

fn sys(phys: u64) -> u64 {
    mmu_v2::make_pte_4k_kind(
        phys,
        false,
        Protection::ReadWriteAtomic,
        false,
        PTE_KIND_PITCH,
    )
}

/// A 2 MiB PTE over contiguous system memory (the replayable-fault mapper's 2 MiB path), then one 4 KiB write inside
/// the window (managed_prefetch_gpu). The PDE0 attach used to clear the low half and point the entry at a table
/// holding only the new PTE, so pages 0..512 other than 7 lost their translation.
#[test]
fn a_4k_write_under_a_2m_pte_keeps_the_other_511_pages() {
    let base = 0x4000_0000;
    let pte = sys(0x7_1234_5000);
    let mut m = Model::with_2m(sys(base));
    m.expect(7, pte);
    let result = write_4k(&mut m, 7, pte);
    for page in 0..512u64 {
        let want = if page == 7 {
            pte
        } else {
            sys(base + page * 0x1000)
        };
        assert_eq!(m.translate(page as usize), Some(want), "page {page}");
    }
    assert_eq!(result, Write4k::Split);
    m.check_done();
}

/// `block_gpu_map_split_2m` + `block_gpu_pte_finish_split_2m`: every PTE of the new table while the 2 MiB PTE is
/// valid, clear, invalidate, PDE, invalidate; the new PTE goes into the table once both invalidates completed.
#[test]
fn the_split_follows_stock_order() {
    let mut m = Model::with_2m(sys(0x20_0000));
    m.expect(300, sys(0x9000));
    assert_eq!(write_4k(&mut m, 300, sys(0x9000)), Write4k::Split);
    let mut want = std::vec![Op::Begin, Op::Alloc(0)];
    want.extend((0..512).map(|i| Op::Pte(0, i)));
    want.extend([
        Op::Clear,
        Op::Invalidate,
        Op::Pde(0),
        Op::Forget,
        Op::Invalidate,
        Op::Pte(0, 300),
        Op::End,
    ]);
    assert_eq!(m.ops, want);
    m.check_done();
}

/// The first invalidate of a split does not complete (a GSP-RM or register timeout): the TLB may still hold the 2 MiB
/// PTE, so the entry gets it back instead of a PDE, the record of unmapped pages stays, and the new PTE is not written.
#[test]
fn a_failed_first_invalidate_writes_the_2m_pte_back() {
    let pte_2m = sys(0x4000_0000);
    let mut s = Seq::new(pte_2m);
    assert_eq!(s.unmap(3), Unmap4k::Recorded);
    s.m.failing_invalidates = 0b01;
    s.m.ops.clear();
    assert_eq!(s.write(7, sys(0x9000)), Write4k::InvalidateFailed);
    let mut want = std::vec![Op::Begin, Op::Alloc(0)];
    want.extend((0..512).map(|i| Op::Pte(0, i)));
    want.extend([Op::Clear, Op::Invalidate, Op::Pte2m, Op::Free(0), Op::End]);
    assert_eq!(s.m.ops, want);
    assert_eq!((s.m.low, s.m.pde), (pte_2m, None));
    // the table the split allocated is released, so a repeated failure does not keep one page each time
    assert!(s.m.tables.is_empty());
    assert!(s.m.unmapped[3]);
    assert_eq!(s.m.translate(7), Some(sys(0x4000_7000)));
    // the next write splits the window
    s.m.failing_invalidates = 0;
    assert_eq!(s.write(7, sys(0x9000)), Write4k::Split);
    assert_eq!(s.m.translate(3), None);
    assert_eq!(s.m.translate(7), Some(sys(0x9000)));
}

/// The second invalidate of a split does not complete: the entry already points at the new table, which translates
/// every page as the 2 MiB PTE did (0 for a recorded page); the new PTE is not written, pending_invalidate stays
/// armed across retries until an invalidate completes, and only then does the next write publish the replacement PTE.
#[test]
fn a_failed_second_invalidate_leaves_the_old_translations() {
    let mut s = Seq::new(sys(0x4000_0000));
    assert_eq!(s.unmap(3), Unmap4k::Recorded);
    // Invalidate 0 succeeds, invalidate 1 (post-PDE) fails, and retry invalidate 2 also fails.
    s.m.failing_invalidates = 0b110;
    s.m.ops.clear();
    assert_eq!(s.write(7, sys(0x9000)), Write4k::InvalidateFailed);
    assert_eq!(
        s.m.ops[s.m.ops.len() - 4..],
        [Op::Pde(0), Op::Forget, Op::Invalidate, Op::End]
    );
    assert_eq!(s.m.pde, Some(0));
    assert!(s.m.pending_invalidate);
    assert_eq!(s.m.translate(7), Some(sys(0x4000_7000)));
    // Next write takes the ordinary table path: rechecks the pending invalidate and still refuses while it fails.
    s.m.ops.clear();
    assert_eq!(s.write(7, sys(0x9000)), Write4k::InvalidateFailed);
    assert_eq!(s.m.ops, [Op::Begin, Op::Invalidate, Op::End]);
    assert!(s.m.pending_invalidate);
    assert_eq!(s.m.translate(7), Some(sys(0x4000_7000)));
    // Once invalidate succeeds, pending_invalidate clears and the replacement PTE is published.
    s.m.ops.clear();
    assert_eq!(s.write(7, sys(0x9000)), Write4k::Written);
    assert_eq!(s.m.ops, [Op::Begin, Op::Invalidate, Op::End, Op::Pte(0, 7)]);
    assert!(!s.m.pending_invalidate);
    assert_eq!(s.m.translate(7), Some(sys(0x9000)));
}

#[test]
fn without_memory_the_2m_pte_stays() {
    let mut m = Model::with_2m(sys(0x4000_0000));
    m.memory = 0;
    assert_eq!(write_4k(&mut m, 1, sys(0x9000)), Write4k::NoMemory);
    assert_eq!(m.ops, [Op::Begin, Op::End]);
    assert_eq!(m.low, sys(0x4000_0000));
    m.after = m.before.clone();
    m.check_done();
}

#[test]
fn without_invalidates_the_2m_pte_stays() {
    let mut m = Model::with_2m(sys(0x4000_0000));
    m.invalidates = false;
    assert_eq!(write_4k(&mut m, 1, sys(0x9000)), Write4k::SplitUnavailable);
    assert!(m.ops.is_empty());
    assert!(m.tables.is_empty());
    m.after = m.before.clone();
    m.check_done();
}

/// An empty entry, or one whose low half is not a valid PTE (a sparse PTE): the tree's order before the split
/// existed, with no invalidate.
#[test]
fn an_entry_without_a_2m_pte_gets_a_new_table() {
    for low in [0, mmu_v2::make_sparse_pte()] {
        let mut m = Model::empty();
        m.low = low;
        m.expect(5, sys(0x9000));
        assert_eq!(write_4k(&mut m, 5, sys(0x9000)), Write4k::Written);
        assert_eq!(m.ops, [Op::Alloc(0), Op::Pde(0), Op::Pte(0, 5)]);
        m.check_done();
    }
}

#[test]
fn a_write_after_the_split_goes_into_its_table() {
    let mut m = Model::with_2m(sys(0x4000_0000));
    m.expect(7, sys(0x9000));
    assert_eq!(write_4k(&mut m, 7, sys(0x9000)), Write4k::Split);
    m.before = m.after.clone();
    m.ops.clear();
    m.expect(8, 0);
    assert_eq!(write_4k(&mut m, 8, 0), Write4k::Written);
    assert_eq!(m.ops, [Op::Pte(0, 8)]);
    assert_eq!(m.tables.len(), 1);
    m.check_done();
}

/// `split_2m_pte` is `make_pte` of the page's address for every aperture, protection, caching and kind, up to the top
/// of each address field (`ADDRESS_VID` 32:8, `ADDRESS_SYS` 53:8).
#[test]
fn split_2m_pte_is_make_pte_of_each_page() {
    let prots = [
        Protection::ReadOnly,
        Protection::ReadWrite,
        Protection::ReadWriteAtomic,
    ];
    let kinds = [PTE_KIND_PITCH, PTE_KIND_GENERIC_16BX2, 0x06];
    for prot in prots {
        for cached in [false, true] {
            for kind in kinds {
                for base in [0, 0x20_0000, 0x1_2000_0000, 0x1f_ffe0_0000] {
                    let vid = mmu_v2::make_pte_4k_kind(base, true, prot, cached, kind);
                    let peer = mmu_v2::make_pte_peer_4k_kind(base, 5, prot, cached, kind);
                    for page in 0..512 {
                        let phys = base + page as u64 * 0x1000;
                        let want = mmu_v2::make_pte_4k_kind(phys, true, prot, cached, kind);
                        assert_eq!(mmu_v2::split_2m_pte(vid, page), want);
                        let want = mmu_v2::make_pte_peer_4k_kind(phys, 5, prot, cached, kind);
                        assert_eq!(mmu_v2::split_2m_pte(peer, page), want);
                    }
                }
                for base in [0x4000_0000, 0x3ff_ffff_ffe0_0000] {
                    let pte = mmu_v2::make_pte_4k_kind(base, false, prot, cached, kind);
                    for page in 0..512 {
                        let phys = base + page as u64 * 0x1000;
                        let want = mmu_v2::make_pte_4k_kind(phys, false, prot, cached, kind);
                        assert_eq!(mmu_v2::split_2m_pte(pte, page), want);
                    }
                }
            }
        }
    }
}

/// Random 2 MiB PTEs and 4 KiB writes: no page ever translates to a third value, and the TLB never holds the 2 MiB
/// PTE when the PDE goes in.
#[test]
fn random_splits_keep_every_translation() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..200 {
        let prot = [
            Protection::ReadOnly,
            Protection::ReadWrite,
            Protection::ReadWriteAtomic,
        ][(next() % 3) as usize];
        let cached = next() & 1 != 0;
        let base = (next() % 0x1_0000) << 21;
        let pte_2m = match next() % 3 {
            0 => mmu_v2::make_pte_4k_kind(base, false, prot, cached, PTE_KIND_PITCH),
            1 => mmu_v2::make_pte_4k_kind(base, true, prot, cached, PTE_KIND_GENERIC_16BX2),
            _ => mmu_v2::make_pte_peer_4k_kind(base, (next() % 8) as u8, prot, cached, 0),
        };
        let index = (next() % 512) as u16;
        let pte = sys((next() % 0x10_0000) << 12);
        let mut m = Model::with_2m(pte_2m);
        m.expect(index, pte);
        assert_eq!(write_4k(&mut m, index, pte), Write4k::Split);
        m.check_done();
    }
}

/// `mmu_v3::split_2m_pte` is `make_pte_hopper` of the page's address for every aperture, protection, caching and
/// access-counter setting, up to the top of each address field (`ADDRESS_VID` 39:12, `ADDRESS` 51:12); and it is the
/// V3 form (`from_v2_pte`, which the tree's `ga10x_kind` applies on a V3 GPU) of the V2 split of the same PTE.
#[test]
fn v3_split_2m_pte_is_make_pte_of_each_page() {
    let prots = [
        Protection::ReadOnly,
        Protection::ReadWrite,
        Protection::ReadWriteAtomic,
    ];
    for prot in prots {
        for cached in [false, true] {
            for counters in [false, true] {
                for (aperture, bases) in [
                    (Aperture::Video, &[0, 0x20_0000, 0xff_ffe0_0000][..]),
                    (Aperture::Peer(5), &[0, 0x4000_0000, 0xf_ffff_ffe0_0000][..]),
                    (
                        Aperture::SystemCoherent,
                        &[0x4000_0000, 0xf_ffff_ffe0_0000][..],
                    ),
                    (
                        Aperture::SystemNonCoherent,
                        &[0x20_0000, 0xf_ffff_ffe0_0000][..],
                    ),
                ] {
                    for &base in bases {
                        let pte_2m = mmu_v3::make_pte(aperture, base, prot, cached, counters);
                        for page in 0..512 {
                            let phys = base + page as u64 * 0x1000;
                            let want = mmu_v3::make_pte(aperture, phys, prot, cached, counters);
                            assert_eq!(mmu_v3::split_2m_pte(pte_2m, page), want, "{base:x} {page}");
                        }
                    }
                }
            }
            for base in [0x20_0000, 0x1_2000_0000] {
                let v2 = mmu_v2::make_pte_4k_kind(base, true, prot, cached, 0x06);
                let sys = mmu_v2::make_pte_4k_kind(base << 4, false, prot, cached, 0x06);
                for page in 0..512 {
                    assert_eq!(
                        mmu_v3::split_2m_pte(mmu_v3::from_v2_pte(v2), page),
                        mmu_v3::from_v2_pte(mmu_v2::split_2m_pte(v2, page))
                    );
                    assert_eq!(
                        mmu_v3::split_2m_pte(mmu_v3::from_v2_pte(sys), page),
                        mmu_v3::from_v2_pte(mmu_v2::split_2m_pte(sys, page))
                    );
                }
            }
        }
    }
}

/// A split in a tree of MMU format version 3 (a GSP-RM GPU from Hopper on): every page the 2 MiB PTE maps keeps its
/// V3 4 KiB PTE. The V2 split would OR the page index into the V3 kind (11:8) and the address bits 16:12.
#[test]
fn a_v3_split_keeps_the_other_511_pages() {
    let base = 0x3_4000_0000;
    let pte_2m = mmu_v3::make_pte(
        Aperture::Video,
        base,
        Protection::ReadWriteAtomic,
        true,
        true,
    );
    let pte = mmu_v3::make_pte(
        Aperture::SystemCoherent,
        0x7_1234_5000,
        Protection::ReadWrite,
        false,
        true,
    );
    let mut m = Model::with_2m_in(true, pte_2m);
    m.expect(300, pte);
    assert_eq!(write_4k(&mut m, 300, pte), Write4k::Split);
    for page in 0..512u64 {
        let want = if page == 300 {
            pte
        } else {
            mmu_v3::make_pte(
                Aperture::Video,
                base + page * 0x1000,
                Protection::ReadWriteAtomic,
                true,
                true,
            )
        };
        assert_eq!(m.tables[0][page as usize], want, "page {page}");
    }
    m.check_done();
}

/// A model entry and what stock's block state maps for each page after the same calls: `block_unmap_gpu` and
/// `block_map_gpu_to` change exactly the pages they are given, whether the window is held by a 2 MiB PTE or not.
struct Seq {
    m: Model,
    stock: Vec<Option<u64>>,
}

impl Seq {
    fn new(pte_2m: u64) -> Self {
        let m = Model::with_2m(pte_2m);
        let stock = m.view();
        Self { m, stock }
    }

    /// While a valid 2 MiB PTE holds the window, every page stock maps translates through it and every page stock does
    /// not map is recorded as unmapped; otherwise the walk is exactly stock's.
    fn check(&self) {
        let leaf = self.m.low & PTE_VALID_TRUE != 0;
        for page in 0..512 {
            let now = self.m.translate(page);
            match self.stock[page] {
                Some(_) => assert_eq!(now, self.stock[page], "page {page}"),
                None if leaf => assert!(
                    self.m.unmapped[page] || self.m.unmapped_lost,
                    "page {page} is unmapped but not recorded"
                ),
                None => assert_eq!(now, None, "page {page}"),
            }
        }
        if !leaf {
            assert!(
                self.m.unmapped.iter().all(|u| !u),
                "record kept without a 2 MiB PTE"
            );
        }
    }

    fn unmap(&mut self, index: u16) -> Unmap4k {
        self.m.before = self.m.view();
        self.m.after = self.m.before.clone();
        self.m.after[usize::from(index)] = None;
        let result = unmap_4k(&mut self.m, index);
        self.stock[usize::from(index)] = None;
        self.check();
        result
    }

    /// [`unmap_4k_now`], then the caller's TLB invalidate of the range.
    fn unmap_now(&mut self, index: u16) -> Unmap4k {
        self.m.before = self.m.view();
        self.m.after = self.m.before.clone();
        self.m.after[usize::from(index)] = None;
        let result = unmap_4k_now(&mut self.m, index);
        self.m.caller_flush();
        self.stock[usize::from(index)] = None;
        self.check();
        result
    }

    fn write(&mut self, index: u16, pte: u64) -> Write4k {
        let mut want = self.stock.clone();
        want[usize::from(index)] = (pte & PTE_VALID_TRUE != 0).then_some(pte);
        self.m.before = self.m.view();
        self.m.after = want.clone();
        let result = write_4k(&mut self.m, index, pte);
        if matches!(result, Write4k::Written | Write4k::Split) {
            self.stock = want;
            self.m.check_done();
        }
        self.check();
        result
    }

    fn write_2m(&mut self, pte_2m: u64) -> Write2m {
        self.m.before = self.m.view();
        self.m.after = (0..512)
            .map(|page| Some(self.m.split(pte_2m, page)))
            .collect();
        let result = write_2m(&mut self.m, pte_2m);
        if result == Write2m::Written {
            self.stock = self.m.after.clone();
        }
        self.check();
        result
    }

    fn unmap_2m(&mut self) {
        self.m.before = self.m.view();
        self.m.after = std::vec![None; 512];
        unmap_2m(&mut self.m);
        self.m.caller_flush();
        self.stock = std::vec![None; 512];
        self.check();
    }
}

/// A 2 MiB PTE, an unmap of page 3 inside its window, then a 4 KiB write of page 7. Stock splits the 2 MiB PTE on the
/// unmap and leaves page 3 unmapped; here the split happens on the write and must leave page 3 unmapped as well, while
/// every other page keeps the 2 MiB PTE's mapping.
#[test]
fn a_4k_write_after_a_4k_unmap_leaves_the_unmapped_page_unmapped() {
    let base = 0x4000_0000;
    let pte = sys(0x7_1234_5000);
    let mut s = Seq::new(sys(base));
    assert_eq!(s.unmap(3), Unmap4k::Recorded);
    assert_eq!(s.m.ops, [Op::Mark(3)]);
    assert_eq!(s.write(7, pte), Write4k::Split);
    for page in 0..512u64 {
        let want = match page {
            3 => None,
            7 => Some(pte),
            _ => Some(sys(base + page * 0x1000)),
        };
        assert_eq!(s.m.translate(page as usize), want, "page {page}");
    }
    assert_eq!(s.m.tables[0][3], 0);
    // an unmap after the split writes the page's PTE in the new table
    s.m.ops.clear();
    assert_eq!(s.unmap(9), Unmap4k::Cleared);
    assert_eq!(s.m.ops, [Op::Pte(0, 9)]);
}

/// Several unmapped pages, one of them written afterwards: the write maps that page, the others stay unmapped.
#[test]
fn a_4k_write_into_an_unmapped_page_maps_only_that_page() {
    let mut s = Seq::new(sys(0x20_0000));
    for page in [0, 7, 511] {
        assert_eq!(s.unmap(page), Unmap4k::Recorded);
    }
    assert_eq!(s.write(7, sys(0x9000)), Write4k::Split);
    assert_eq!(s.m.translate(0), None);
    assert_eq!(s.m.translate(7), Some(sys(0x9000)));
    assert_eq!(s.m.translate(511), None);
    assert_eq!(s.m.translate(1), Some(sys(0x20_1000)));
}

/// A new 2 MiB PTE maps the whole window again: the pages unmapped under the old one are no longer recorded.
#[test]
fn a_new_2m_pte_drops_the_unmapped_pages() {
    let mut s = Seq::new(sys(0x4000_0000));
    assert_eq!(s.unmap(3), Unmap4k::Recorded);
    s.m.ops.clear();
    assert_eq!(s.write_2m(sys(0x8000_0000)), Write2m::Written);
    assert_eq!(s.m.ops, [Op::Forget, Op::Pte2m]);
    assert_eq!(s.write(7, sys(0x9000)), Write4k::Split);
    assert_eq!(s.m.translate(3), Some(sys(0x8000_3000)));
}

/// A whole-window unmap of a 2 MiB PTE clears the entry and drops its record; a 4 KiB write then starts a new table
/// holding only its page, without a split.
#[test]
fn a_whole_window_unmap_drops_the_unmapped_pages() {
    let mut s = Seq::new(sys(0x4000_0000));
    assert_eq!(s.unmap(3), Unmap4k::Recorded);
    s.m.ops.clear();
    s.unmap_2m();
    assert_eq!(s.m.ops, [Op::Clear, Op::Forget]);
    s.m.ops.clear();
    assert_eq!(s.write(7, sys(0x9000)), Write4k::Written);
    assert_eq!(s.m.ops, [Op::Alloc(0), Op::Pde(0), Op::Pte(0, 7)]);
}

/// A whole-window unmap of a split window writes 0 to every PTE of its table and keeps the table, as master's
/// `unmap_range` did; a 2 MiB PTE is then refused.
#[test]
fn a_whole_window_unmap_of_a_table_clears_every_pte() {
    let mut s = Seq::new(sys(0x4000_0000));
    assert_eq!(s.write(7, sys(0x9000)), Write4k::Split);
    s.m.ops.clear();
    s.unmap_2m();
    let want: Vec<Op> = (0..512).map(|i| Op::Pte(0, i)).collect();
    assert_eq!(s.m.ops, want);
    assert_eq!(s.m.pde, Some(0));
    assert_eq!(s.write_2m(sys(0x8000_0000)), Write2m::HasTable);
}

/// Without memory to record an unmapped page, a 2 MiB PTE is not split afterwards: the 4 KiB write fails and the
/// 2 MiB PTE stays.
#[test]
fn without_memory_for_the_record_the_2m_pte_is_not_split() {
    let mut s = Seq::new(sys(0x4000_0000));
    s.m.record_memory = false;
    assert_eq!(s.unmap(3), Unmap4k::NoMemory);
    s.m.ops.clear();
    assert_eq!(s.write(7, sys(0x9000)), Write4k::UnmappedUnknown);
    assert!(s.m.ops.is_empty());
    assert_eq!(s.m.low, sys(0x4000_0000));
}

#[test]
fn an_unmap_of_an_entry_without_a_2m_pte_does_nothing() {
    let mut m = Model::empty();
    assert_eq!(unmap_4k(&mut m, 3), Unmap4k::NotMapped);
    m.low = mmu_v2::make_sparse_pte();
    assert_eq!(unmap_4k(&mut m, 3), Unmap4k::NotMapped);
    assert!(m.ops.is_empty());
}

/// Random sequences of 2 MiB writes, 4 KiB writes, 4 KiB unmaps and whole-window unmaps, starting from a 2 MiB PTE:
/// after each call the walk matches stock's block state as `Seq::check` states it, no page ever translates to a
/// third value, and the TLB never holds the 2 MiB PTE when a PDE goes in.
#[test]
fn random_sequences_match_stock() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..300 {
        let mut s = Seq::new(sys((next() % 0x1_0000) << 21));
        for _ in 0..(next() % 24) {
            let page = (next() % 512) as u16;
            match next() % 16 {
                0..=7 => {
                    s.unmap(page);
                }
                8..=12 => {
                    let pte = sys((next() % 0x10_0000) << 12);
                    assert!(matches!(
                        s.write(page, pte),
                        Write4k::Written | Write4k::Split
                    ));
                }
                13 | 14 => {
                    s.write_2m(sys((next() % 0x1_0000) << 21));
                }
                _ => s.unmap_2m(),
            }
        }
    }
}

/// Stock splits the 2 MiB PTE on a 4 KiB unmap (`block_gpu_unmap_split_2m`): once the caller's flush completes, page 3
/// is unmapped and every other page keeps its translation; the entry waits for an invalidate before the next write.
#[test]
fn a_4k_unmap_under_a_2m_pte_splits_now_and_unmaps_only_that_page() {
    let base = 0x4000_0000;
    let mut s = Seq::new(sys(base));
    assert_eq!(s.unmap_now(3), Unmap4k::Split);
    for page in 0..512usize {
        let want = (page != 3).then(|| sys(base + page as u64 * 0x1000));
        assert_eq!(s.m.translate(page), want, "page {page}");
    }
    assert!(
        !s.m.pending_invalidate(),
        "the split invalidated the 2 MiB PTE itself"
    );
    assert!(
        s.m.unmapped.iter().all(|u| !u),
        "record kept after the split"
    );
    // a later unmap goes into the table
    assert_eq!(s.unmap_now(9), Unmap4k::Cleared);
    assert_eq!(s.m.translate(9), None);
    assert_eq!(s.m.translate(10), Some(sys(base + 10 * 0x1000)));
}

/// Pages an earlier `unmap_4k` recorded stay unmapped through the split.
#[test]
fn a_split_on_unmap_keeps_the_recorded_pages_unmapped() {
    let base = 0x20_0000;
    let mut s = Seq::new(sys(base));
    assert_eq!(s.unmap(7), Unmap4k::Recorded);
    assert_eq!(s.unmap_now(511), Unmap4k::Split);
    assert_eq!(s.m.translate(7), None);
    assert_eq!(s.m.translate(511), None);
    assert_eq!(s.m.translate(8), Some(sys(base + 8 * 0x1000)));
}

/// Without the record of unmapped pages, a table, or the split's TLB lock, the whole window goes: an over-unmap,
/// never a page that stays mapped.
#[test]
fn a_4k_unmap_without_a_table_clears_the_whole_2m_window() {
    let cleared = |m: &Model| (0..512).all(|page| m.translate(page).is_none());
    let mut m = Model::with_2m(sys(0x4000_0000));
    m.memory = 0;
    assert_eq!(unmap_4k_now(&mut m, 3), Unmap4k::NoMemory);
    assert!(cleared(&m) && !m.pending_invalidate());
    let mut m = Model::with_2m(sys(0x4000_0000));
    m.record_memory = false;
    assert_eq!(unmap_4k_now(&mut m, 3), Unmap4k::NoMemory);
    assert!(cleared(&m));
    let mut m = Model::with_2m(sys(0x4000_0000));
    m.invalidates = false;
    assert_eq!(unmap_4k_now(&mut m, 3), Unmap4k::NoMemory);
    assert!(cleared(&m));
    // The first invalidate of the split fails: the table goes back, the window stays unmapped.
    let mut m = Model::with_2m(sys(0x4000_0000));
    m.failing_invalidates = 1;
    assert_eq!(unmap_4k_now(&mut m, 3), Unmap4k::NoMemory);
    assert!(cleared(&m) && m.tables.is_empty() && m.memory == 4);
}

/// A failed second invalidate leaves the split in place and waits for the next write's retry.
#[test]
fn a_split_on_unmap_with_a_failed_second_invalidate_waits_for_the_next_write() {
    let base = 0x4000_0000;
    let mut m = Model::with_2m(sys(base));
    m.failing_invalidates = 2;
    assert_eq!(unmap_4k_now(&mut m, 3), Unmap4k::Split);
    assert!(m.pending_invalidate());
    assert_eq!(m.translate(3), None);
    assert_eq!(m.translate(4), Some(sys(base + 4 * 0x1000)));
}

/// `split_2m` (a boundary split before a partial unmap, or before replacing part of a 2 MiB mapping) is `write_4k`'s
/// split without the new PTE: the same stock order, every page keeps the 2 MiB PTE's translation and a recorded page
/// becomes 0.
#[test]
fn split_2m_keeps_every_translation_in_stock_order() {
    let mut s = Seq::new(sys(0x4000_0000));
    assert_eq!(s.unmap(3), Unmap4k::Recorded);
    s.m.ops.clear();
    s.m.before = s.m.view();
    s.m.after = s.stock.clone();
    assert_eq!(split_2m(&mut s.m), Split2m::Split);
    let mut want = std::vec![Op::Begin, Op::Alloc(0)];
    want.extend((0..512).map(|i| Op::Pte(0, i)));
    want.extend([
        Op::Clear,
        Op::Invalidate,
        Op::Pde(0),
        Op::Forget,
        Op::Invalidate,
        Op::End,
    ]);
    assert_eq!(s.m.ops, want);
    s.m.check_done();
    s.check();
    assert_eq!(s.m.translate(3), None);
    assert_eq!(s.m.translate(4), Some(sys(0x4000_4000)));
    // the window has a table now: nothing more to split, and a 4 KiB write goes into it
    s.m.ops.clear();
    assert_eq!(split_2m(&mut s.m), Split2m::NotNeeded);
    assert!(s.m.ops.is_empty());
    assert_eq!(s.write(7, sys(0x9000)), Write4k::Written);
    assert_eq!(s.m.ops, [Op::Pte(0, 7)]);
}

/// `split_2m` fails as `write_4k`'s split does, and every page then translates as before the call.
#[test]
fn split_2m_failures_leave_the_window_as_it_was() {
    let pte_2m = sys(0x4000_0000);
    let mut m = Model::empty();
    assert_eq!(split_2m(&mut m), Split2m::NotNeeded);
    assert!(m.ops.is_empty());

    let mut m = Model::with_2m(pte_2m);
    m.memory = 0;
    assert_eq!(split_2m(&mut m), Split2m::NoMemory);
    assert_eq!(m.ops, [Op::Begin, Op::End]);
    m.check_done();

    let mut m = Model::with_2m(pte_2m);
    m.invalidates = false;
    assert_eq!(split_2m(&mut m), Split2m::SplitUnavailable);
    assert!(m.ops.is_empty());
    m.check_done();

    let mut m = Model::with_2m(pte_2m);
    m.failing_invalidates = 0b01;
    assert_eq!(split_2m(&mut m), Split2m::InvalidateFailed);
    assert_eq!((m.low, m.pde), (pte_2m, None));
    assert!(m.tables.is_empty());
    m.check_done();

    let mut m = Model::with_2m(pte_2m);
    m.failing_invalidates = 0b10;
    assert_eq!(split_2m(&mut m), Split2m::InvalidateFailed);
    assert_eq!(m.pde, Some(0));
    assert!(m.pending_invalidate);
    m.check_done();

    let mut s = Seq::new(pte_2m);
    s.m.record_memory = false;
    assert_eq!(s.unmap(3), Unmap4k::NoMemory);
    s.m.ops.clear();
    assert_eq!(split_2m(&mut s.m), Split2m::UnmappedUnknown);
    assert!(s.m.ops.is_empty());
    assert_eq!(s.m.low, pte_2m);
}
