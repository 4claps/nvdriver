//! The writes into the 2 MiB window of one PDE0 entry (16 bytes: `mmu_v2` depth 3, `mmu_v3` depth 4): a 2 MiB PTE, a
//! 4 KiB PTE (including into a window whose entry holds a valid 2 MiB PTE), and the 4 KiB and whole-window unmaps.
//!
//! Both MMU formats keep a 2 MiB PTE in the low 8 bytes of the entry (`MMU_BIG` 0: 580.178.04 uvm_pascal_mmu.c:46,
//! uvm_hopper_mmu.c:48) with `VALID` in bit 0 (`NV_MMU_VER2_PTE_VALID` and `NV_MMU_VER3_PTE_VALID` 0:0), so only the
//! 4 KiB PTE a split derives from it depends on the format ([`Pde0Entry::v3`]).
//!
//! Stock never writes 4 KiB PTEs under a valid 2 MiB PTE: when a map covers part of a 2 MiB mapping,
//! `block_map_gpu_to` takes `block_gpu_map_split_2m` (580.178.04 uvm_va_block.c:8528-8531, :6822-6918), which writes
//! a 4 KiB page table where the pages it maps get the new PTE and every other page inherits the 2 MiB mapping, and
//! only then switches the entry to a PDE. Clearing the entry and pointing it at a table that holds only the new PTE
//! would drop the translation of the other 511 pages of the window.
//!
//! A page "inherits the 2 MiB mapping" in stock only while it is mapped: stock's block state
//! (`gpu_state->pte_is_2m`) says the 2 MiB PTE maps every page of the window, and a partial unmap splits it first
//! (`block_gpu_unmap_split_2m`, :7314, chosen at :8054-8058). The kernel page tree keeps no such state. So
//! [`unmap_4k`] records the pages it unmaps from a window held by a valid 2 MiB PTE ([`Pde0Entry::set_unmapped`]),
//! and [`write_4k`]'s split writes those pages as unmapped, as `block_gpu_unmap_split_2m` would have left them. A new
//! 2 MiB PTE ([`write_2m`]) or clearing the entry drops the record.
//!
//! A split that cannot confirm a TLB invalidate stops: stock has no such path (it queues the clear, both invalidates
//! and the PDE in one push, `block_gpu_pte_finish_split_2m`, uvm_va_block.c:6636-6677, and a push that fails is a
//! channel error that makes UVM fatal, uvm_channel.c:2091-2124). Here the invalidate is a register or GSP-RM request
//! that reports a timeout ([`Pde0Entry::invalidate`]), and [`write_4k`] then leaves every page of the window with the
//! translation it had before the call (see [`Write4k::InvalidateFailed`]).
//!
//! The kernel page tree (`kernel/uvm_node.rs`, `SysmemPageTree`) implements [`Pde0Entry`]; the order of the writes
//! and TLB invalidates is decided here, where host tests check it.

use super::{mmu_v2, mmu_v3};

/// The PDE0 entry of one 2 MiB window of a GPU page tree, and the writes the functions of this module need.
pub trait Pde0Entry {
    /// A 4 KiB page table of the tree.
    type Table: Copy;

    /// Whether the tree's entries are in MMU format version 3 (Hopper and later); version 2 otherwise.
    fn v3(&self) -> bool;
    /// The 4 KiB page table the entry's small PDE points at, if any.
    fn table(&self) -> Option<Self::Table>;
    /// The low 8 bytes of the entry: a 2 MiB PTE when bit 0 (`NV_MMU_VER2_PTE_VALID`, `NV_MMU_VER3_PTE_VALID`) is set.
    /// `None`: those bytes could not be read. That is not an empty entry.
    fn low(&self) -> Option<u64>;
    /// The pages [`unmap_4k`] recorded since the entry's 2 MiB PTE was written: bit `i % 64` of word `i / 64` for
    /// page `i` (0..512), all 0 without a record. [`write_4k`] reads it once per split.
    fn unmapped(&self) -> [u64; 8];
    /// `false` once [`Self::set_unmapped`] failed: [`Self::unmapped`] may then miss a page.
    fn unmapped_known(&self) -> bool;
    /// Records page `index` (0..512) as unmapped; `false` without memory for the record.
    fn set_unmapped(&mut self, index: u16) -> bool;
    /// Drops the entry's record of unmapped pages.
    fn forget_unmapped(&mut self);
    /// A zeroed 4 KiB page table that no PDE points at yet, as stock's `uvm_page_tree_alloc_table` table "will not
    /// be written to the GPU page tree" (uvm_mmu.h:447-455); `None` without memory.
    fn alloc_table(&mut self) -> Option<Self::Table>;
    /// Releases `table`, which [`Self::alloc_table`] gave and no PDE points at.
    fn free_table(&mut self, table: Self::Table);
    /// Writes PTE `index` (0..512) of `table`.
    fn write_pte(&mut self, table: Self::Table, index: u16, pte: u64);
    /// Writes the 2 MiB PTE `pte` to the low half of the entry and 0 to the high half.
    fn write_2m(&mut self, pte: u64);
    /// Writes 0 to both halves of the entry (`block_gpu_pte_clear_2m`: "both halves must be 0",
    /// uvm_va_block.c:6533-6537).
    fn clear(&mut self);
    /// Points the entry at `table`: the low half 0 (`IS_PDE` TRUE, no 64 KiB table), the high half the small PDE of
    /// `table` (`make_pde_pascal`, uvm_pascal_mmu.c:144-170; `make_pde_hopper`, uvm_hopper_mmu.c:479-505).
    fn write_pde(&mut self, table: Self::Table);
    /// Makes [`Self::invalidate`] usable for one split; `false` when it cannot run in the caller's context.
    fn begin_split(&mut self) -> bool;
    /// A GPU TLB invalidate covering the window: `true` once the GPU completed it, `false` when it timed out or could
    /// not be issued, so that the GPU may still use translations it cached before.
    fn invalidate(&mut self) -> bool;
    /// Whether an earlier split published this entry's 4 KiB table with an uncompleted TLB invalidate.
    fn pending_invalidate(&self) -> bool;
    /// Records or clears an uncompleted TLB invalidate for this entry's published 4 KiB table.
    fn set_pending_invalidate(&mut self, pending: bool);
    /// Ends what [`Self::begin_split`] started.
    fn end_split(&mut self);
    /// Whether all page-table stores since the start of the operation landed cleanly.
    /// Defaults to `true` for infallible system-memory tables; video-memory tables override
    /// this so a failed BAR1 store aborts a 2 MiB split before clearing or restores the 2 MiB PTE.
    fn stores_ok(&self) -> bool {
        true
    }
}

/// The result of [`write_2m`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Write2m {
    /// The 2 MiB PTE was written.
    Written,
    /// The entry points at a 4 KiB table: nothing was written.
    HasTable,
}

/// Writes the 2 MiB PTE `pte` into an entry without a 4 KiB table. The new PTE maps every page of the window, so the
/// record of unmapped pages is dropped first.
pub fn write_2m<E: Pde0Entry>(entry: &mut E, pte: u64) -> Write2m {
    if entry.table().is_some() {
        return Write2m::HasTable;
    }
    entry.forget_unmapped();
    entry.write_2m(pte);
    Write2m::Written
}

/// The result of [`unmap_4k`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unmap4k {
    /// The page's PTE in the entry's 4 KiB table was written to 0.
    Cleared,
    /// The entry holds a valid 2 MiB PTE: the page was recorded as unmapped ([`Pde0Entry::set_unmapped`]).
    Recorded,
    /// The entry holds a valid 2 MiB PTE and there was no memory to record the page.
    NoMemory,
    /// The entry maps nothing.
    NotMapped,
    /// The low 8 bytes could not be read ([`Pde0Entry::low`]). Nothing was written. An unread entry is not an empty one.
    Unreadable,
    /// The entry held a valid 2 MiB PTE ([`unmap_4k_now`]): it was split into a 4 KiB table in which the page is 0.
    Split,
}

/// Unmaps 4 KiB page `index` (0..512) of the window of `entry`.
///
/// - An entry with a 4 KiB table: the page's PTE is written to 0.
/// - A valid 2 MiB PTE: the page is recorded, and a later [`write_4k`] split writes it as unmapped. Splitting on
///   unmap, as stock's `block_gpu_unmap_split_2m` does, is out of scope here.
/// - An empty entry: nothing.
/// - An entry whose low 8 bytes could not be read: nothing ([`Unmap4k::Unreadable`]). That is not an empty entry.
pub fn unmap_4k<E: Pde0Entry>(entry: &mut E, index: u16) -> Unmap4k {
    if let Some(table) = entry.table() {
        entry.write_pte(table, index, 0);
        return Unmap4k::Cleared;
    }
    let Some(low) = entry.low() else {
        return Unmap4k::Unreadable;
    };
    if low & mmu_v2::PTE_VALID_TRUE == 0 {
        return Unmap4k::NotMapped;
    }
    if entry.set_unmapped(index) {
        Unmap4k::Recorded
    } else {
        Unmap4k::NoMemory
    }
}

/// Unmaps 4 KiB page `index` (0..512) of the window of `entry` so that no PTE maps it once the caller's TLB invalidate
/// of the range completes.
///
/// - An entry with a 4 KiB table, or without a mapping: [`unmap_4k`].
/// - A valid 2 MiB PTE: the window is split now, as stock's `block_gpu_unmap_split_2m` (uvm_va_block.c:7389-7396)
///   does. The new table gets 0 at `index` and at every page [`unmap_4k`] recorded, and the 2 MiB PTE's page at every
///   other one; then the entry points at the table. The split's own invalidates are the caller's invalidate of the
///   whole range, so the entry is marked ([`Pde0Entry::set_pending_invalidate`]): a later [`write_4k`] invalidates
///   first. Without memory for the table, or without the record of unmapped pages, the whole window is cleared
///   ([`unmap_2m`]): an over-unmap, never a page that stays mapped.
pub fn unmap_4k_now<E: Pde0Entry>(entry: &mut E, index: u16) -> Unmap4k {
    let result = unmap_4k(entry, index);
    if !matches!(result, Unmap4k::Recorded | Unmap4k::NoMemory) {
        return result;
    }
    // ponytail: without the record, a table or the split's TLB lock the whole window goes (an
    // over-unmap, never a page that stays mapped) and the caller's flush stands alone.
    if !entry.unmapped_known() || !entry.begin_split() {
        unmap_2m(entry);
        return Unmap4k::NoMemory;
    }
    let Some(pte_2m) = entry.low() else {
        entry.end_split();
        return Unmap4k::Unreadable;
    };
    let Some(table) = entry.alloc_table() else {
        entry.end_split();
        unmap_2m(entry);
        return Unmap4k::NoMemory;
    };
    let unmapped = entry.unmapped();
    for i in 0..512u16 {
        let value = if i == index || unmapped[usize::from(i / 64)] >> (i % 64) & 1 != 0 {
            0
        } else {
            split_pte(entry, pte_2m, i)
        };
        entry.write_pte(table, i, value);
    }
    entry.clear();
    if !entry.invalidate() {
        // The 2 MiB PTE is gone and stays gone: the window is unmapped until a later write.
        entry.free_table(table);
        entry.forget_unmapped();
        entry.set_pending_invalidate(false);
        entry.end_split();
        return Unmap4k::NoMemory;
    }
    entry.forget_unmapped();
    entry.write_pde(table);
    // A failed second invalidate waits for the next write's retry (`write_4k`).
    let invalidated = entry.invalidate();
    entry.set_pending_invalidate(!invalidated);
    entry.end_split();
    Unmap4k::Split
}

/// Unmaps the whole window of `entry`: every PTE of its 4 KiB table is written to 0, or, without a table, both halves
/// of the entry are written to 0 and the record of unmapped pages is dropped.
pub fn unmap_2m<E: Pde0Entry>(entry: &mut E) {
    if let Some(table) = entry.table() {
        for i in 0..512u16 {
            entry.write_pte(table, i, 0);
        }
    } else {
        entry.clear();
        entry.forget_unmapped();
        entry.set_pending_invalidate(false);
    }
}

/// The result of [`write_4k`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Write4k {
    /// The PTE was written into the entry's 4 KiB table, or into a new one for an empty entry.
    Written,
    /// The entry held a valid 2 MiB PTE: it was split into a 4 KiB table holding the PTE.
    Split,
    /// The entry held a valid 2 MiB PTE and a TLB invalidate of the split did not complete ([`Pde0Entry::invalidate`]):
    /// the PTE was not written, and every page of the window translates as before the call. After the first
    /// invalidate the 2 MiB PTE was written back, its record of unmapped pages kept, and the new table left out of the
    /// tree. After the second one the entry points at the new table, whose PTEs are the 2 MiB PTE's pages and 0 for
    /// the recorded ones.
    InvalidateFailed,
    /// No memory for a page table: nothing was written.
    NoMemory,
    /// The entry holds a valid 2 MiB PTE and the split's invalidates cannot run in the caller's context
    /// ([`Pde0Entry::begin_split`]): nothing was written.
    SplitUnavailable,
    /// The entry holds a valid 2 MiB PTE and an earlier [`unmap_4k`] could not record its page
    /// ([`Pde0Entry::unmapped_known`]): a split could not tell which pages to leave unmapped, so nothing was written.
    UnmappedUnknown,
    /// The low 8 bytes could not be read ([`Pde0Entry::low`]). Nothing was written. An unread entry is not an empty one.
    Unreadable,
    /// A page-table store failed during a 2 MiB split ([`Pde0Entry::stores_ok`]). The previous 2 MiB entry was kept
    /// or restored and the new table was not published.
    StoreFailed,
}

/// The 4 KiB PTE of page `page` of the window that the 2 MiB PTE `pte_2m` maps, in the format of `entry`'s tree.
fn split_pte<E: Pde0Entry>(entry: &E, pte_2m: u64, page: u16) -> u64 {
    if entry.v3() {
        mmu_v3::split_2m_pte(pte_2m, usize::from(page))
    } else {
        mmu_v2::split_2m_pte(pte_2m, usize::from(page))
    }
}

/// Writes 4 KiB PTE `index` (0..512) of the window of `entry` as `pte`.
///
/// - An entry with a 4 KiB table: the PTE is written into it.
/// - An entry whose low 8 bytes could not be read: nothing ([`Write4k::Unreadable`]). That is not an empty entry.
/// - An empty entry: a new table is pointed at by the entry, then the PTE is written into it.
/// - A valid 2 MiB PTE `p` (low half, bit 0): `block_gpu_map_split_2m` (uvm_va_block.c:6822-6918) with one page
///   to write. The new table gets 0 at every page [`unmap_4k`] recorded (stock writes an unmapped page under a split
///   as 0: `block_gpu_pte_big_split_write_4k`, :6286, from `block_gpu_unmap_split_2m`, :7389-7396), and
///   `mmu_v2::split_2m_pte(p, i)` (`mmu_v3::split_2m_pte` in version 3) at every other `i` (the pages "inherit the
///   mapping of the current 2M PTE", :6816-6817). The table is written while the 2 MiB PTE is still valid ("the GPU
///   MMU can't fetch entries from the lower levels", :6849-6851). Then `block_gpu_pte_finish_split_2m`
///   (:6636-6677): the entry is cleared and invalidated ("We can't directly transition from a valid 2M PTE to valid
///   lower PTEs", :6646-6670), then switched from invalid to a PDE and invalidated again (`block_gpu_write_pde`,
///   :6601-6627, :6672-6676). Last, `pte` is written at `index` of the table.
///
///   Stock writes the new PTE into the table with the others, before the entry changes. Here it goes in only once
///   both invalidates completed: until then every PTE the GPU can reach or cache translates as before the call, so a
///   failed invalidate ([`Write4k::InvalidateFailed`]) leaves no new translation for the caller to roll back. As
///   after every 4 KiB write into a table, the caller's own TLB invalidate makes `pte` visible.
pub fn write_4k<E: Pde0Entry>(entry: &mut E, index: u16, pte: u64) -> Write4k {
    if let Some(table) = entry.table() {
        if entry.pending_invalidate() {
            if !entry.begin_split() {
                return Write4k::SplitUnavailable;
            }
            let ok = entry.invalidate();
            entry.end_split();
            if !ok {
                return Write4k::InvalidateFailed;
            }
            entry.set_pending_invalidate(false);
        }
        entry.write_pte(table, index, pte);
        return if entry.stores_ok() {
            Write4k::Written
        } else {
            Write4k::StoreFailed
        };
    }
    let Some(pte_2m) = entry.low() else {
        return Write4k::Unreadable;
    };
    if pte_2m & mmu_v2::PTE_VALID_TRUE == 0 {
        let Some(table) = entry.alloc_table() else {
            return Write4k::NoMemory;
        };
        entry.write_pde(table);
        if !entry.stores_ok() {
            return Write4k::StoreFailed;
        }
        entry.write_pte(table, index, pte);
        return if entry.stores_ok() {
            Write4k::Written
        } else {
            Write4k::StoreFailed
        };
    }
    let table = match split_valid_2m(entry, pte_2m) {
        Ok(table) => table,
        Err(result) => return result,
    };
    entry.write_pte(table, index, pte);
    entry.end_split();
    if !entry.stores_ok() {
        return Write4k::StoreFailed;
    }
    Write4k::Split
}

/// The result of [`split_2m`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split2m {
    /// The entry holds no valid 2 MiB PTE (a 4 KiB table, or nothing): nothing was written.
    NotNeeded,
    /// The 2 MiB PTE was split into a 4 KiB table that translates every page as the 2 MiB PTE did.
    Split,
    /// As [`Write4k::InvalidateFailed`]: every page of the window translates as before the call.
    InvalidateFailed,
    /// No memory for the 4 KiB table: nothing was written.
    NoMemory,
    /// As [`Write4k::SplitUnavailable`]: nothing was written.
    SplitUnavailable,
    /// As [`Write4k::UnmappedUnknown`]: nothing was written.
    UnmappedUnknown,
}

/// Splits the valid 2 MiB PTE of `entry`, if it holds one, with no page changed: [`write_4k`]'s split without the new
/// PTE. Every page gets the 4 KiB PTE of the 2 MiB mapping, 0 for a page [`unmap_4k`] recorded, in the same order of
/// table writes, clear, TLB invalidate, PDE and TLB invalidate (`block_gpu_pte_finish_split_2m`,
/// uvm_va_block.c:6636-6677). A caller that must not fail on a page-table allocation after it changed a mapping
/// splits first, as stock's `block_gpu_unmap_split_2m` (:7314) splits before it unmaps part of a 2 MiB PTE.
pub fn split_2m<E: Pde0Entry>(entry: &mut E) -> Split2m {
    if entry.table().is_some() {
        return Split2m::NotNeeded;
    }
    let Some(pte_2m) = entry.low() else {
        return Split2m::UnmappedUnknown;
    };
    if pte_2m & mmu_v2::PTE_VALID_TRUE == 0 {
        return Split2m::NotNeeded;
    }
    match split_valid_2m(entry, pte_2m) {
        Ok(_) => {
            entry.end_split();
            Split2m::Split
        }
        Err(Write4k::InvalidateFailed) => Split2m::InvalidateFailed,
        Err(Write4k::NoMemory | Write4k::StoreFailed) => Split2m::NoMemory,
        Err(Write4k::SplitUnavailable) => Split2m::SplitUnavailable,
        Err(_) => Split2m::UnmappedUnknown,
    }
}

/// The split of [`write_4k`] for an entry holding the valid 2 MiB PTE `pte_2m`, up to and including the second TLB
/// invalidate. On success the entry points at the returned table and the caller ends the split
/// ([`Pde0Entry::end_split`]); on failure the split has ended and the error is [`write_4k`]'s result.
fn split_valid_2m<E: Pde0Entry>(entry: &mut E, pte_2m: u64) -> Result<E::Table, Write4k> {
    if !entry.unmapped_known() {
        return Err(Write4k::UnmappedUnknown);
    }
    if !entry.begin_split() {
        return Err(Write4k::SplitUnavailable);
    }
    let Some(table) = entry.alloc_table() else {
        entry.end_split();
        return Err(Write4k::NoMemory);
    };
    let unmapped = entry.unmapped();
    for i in 0..512u16 {
        let value = if unmapped[usize::from(i / 64)] >> (i % 64) & 1 != 0 {
            0
        } else {
            split_pte(entry, pte_2m, i)
        };
        entry.write_pte(table, i, value);
    }
    if !entry.stores_ok() {
        // A child-table store failed while the 2 MiB PTE is still valid: leave the 2 MiB entry untouched.
        entry.free_table(table);
        entry.end_split();
        return Err(Write4k::StoreFailed);
    }
    entry.clear();
    if !entry.stores_ok() {
        entry.write_2m(pte_2m);
        entry.free_table(table);
        entry.end_split();
        return Err(Write4k::StoreFailed);
    }
    if !entry.invalidate() {
        // the TLB may still hold the 2 MiB PTE: the entry gets it back, so that it says what the GPU may use, and the
        // new table, which no PDE points at, goes again
        entry.write_2m(pte_2m);
        entry.free_table(table);
        entry.end_split();
        return Err(Write4k::InvalidateFailed);
    }
    entry.write_pde(table);
    if !entry.stores_ok() {
        entry.write_2m(pte_2m);
        entry.free_table(table);
        entry.end_split();
        return Err(Write4k::StoreFailed);
    }
    entry.forget_unmapped();
    if !entry.invalidate() {
        entry.set_pending_invalidate(true);
        entry.end_split();
        return Err(Write4k::InvalidateFailed);
    }
    entry.set_pending_invalidate(false);
    Ok(table)
}
