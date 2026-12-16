//! Safe `no_std` growable slot table (`Slab<T, CAP, A>`) and dynamic vector (`DynVec<T, A>`)
//! for RM API object tables.
//!
//! Zero `unsafe` code and zero dependency on `extern crate alloc` in kernel builds (avoiding
//! sysroot `RtLibUseGOT` GOT relocations): kernel builds plug in a `kvzalloc`/`kvfree`
//! backend (`RmAlloc`) from `rmapi_node.rs`, while host unit tests default to `HostAlloc`
//! backed by `std::vec::Vec`.
//!
//! When `CAP == 0` (production kernel node), tables grow without any static cap; when
//! `CAP > 0` (unit tests asserting table-full behavior), growth stops at `CAP` slots.
#[cfg(test)]
extern crate std;

use core::ops::{Deref, DerefMut, Index, IndexMut};
use core::slice;

/// Backing slot storage for `Slab<T, CAP, A>`.
pub trait SlotStorage<T>: Sized {
    const EMPTY: Self;
    fn as_slice(&self) -> &[Option<T>];
    fn as_mut_slice(&mut self) -> &mut [Option<T>];
    fn push_none(&mut self) -> Option<usize>;
}

/// Backing contiguous vector storage for `DynVec<T, A>`.
pub trait VecStorage<T>: Sized {
    const EMPTY: Self;
    fn as_slice(&self) -> &[T];
    fn as_mut_slice(&mut self) -> &mut [T];
    fn clear(&mut self);
    fn clear_and_free(&mut self) {
        self.clear();
    }
    fn try_push(&mut self, value: T) -> bool;
    fn pop(&mut self) -> Option<T>;
    fn reserve_total(&mut self, min_cap: usize) -> bool;
}

/// Pluggable allocator family providing dynamic storage for all RM tables.
pub trait RmAlloc {
    type Slots<T>: SlotStorage<T>;
    type Vec<T>: VecStorage<T>;
}

/// Fallback zero-sized allocator used only when compiling `nv_rs_core` as a standalone
/// `no_std` library without a concrete kernel allocator.
#[cfg(not(test))]
pub struct NoAlloc;

#[cfg(not(test))]
pub struct EmptySlots<T>(core::marker::PhantomData<T>);
#[cfg(not(test))]
pub struct EmptyVec<T>(core::marker::PhantomData<T>);

#[cfg(not(test))]
impl<T> SlotStorage<T> for EmptySlots<T> {
    const EMPTY: Self = Self(core::marker::PhantomData);
    #[inline]
    fn as_slice(&self) -> &[Option<T>] {
        &[]
    }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [Option<T>] {
        &mut []
    }
    #[inline]
    fn push_none(&mut self) -> Option<usize> {
        None
    }
}

#[cfg(not(test))]
impl<T> VecStorage<T> for EmptyVec<T> {
    const EMPTY: Self = Self(core::marker::PhantomData);
    #[inline]
    fn as_slice(&self) -> &[T] {
        &[]
    }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        &mut []
    }
    #[inline]
    fn clear(&mut self) {}
    #[inline]
    fn try_push(&mut self, _value: T) -> bool {
        false
    }
    #[inline]
    fn pop(&mut self) -> Option<T> {
        None
    }
    #[inline]
    fn reserve_total(&mut self, min_cap: usize) -> bool {
        min_cap == 0
    }
}

#[cfg(not(test))]
impl RmAlloc for NoAlloc {
    type Slots<T> = EmptySlots<T>;
    type Vec<T> = EmptyVec<T>;
}

#[cfg(test)]
pub struct HostAlloc;

/// Host allocation failure on demand: every `HostAlloc` storage whose type name contains the pattern refuses to grow,
/// and counts the refusal, until cleared.
#[cfg(test)]
pub mod fail {
    use core::cell::Cell;
    extern crate std;

    std::thread_local! {
        static FAIL: Cell<Option<(&'static str, u32)>> = const { Cell::new(None) };
    }

    pub fn set(pattern: Option<&'static str>) {
        FAIL.with(|fail| fail.set(pattern.map(|pattern| (pattern, 0))));
    }

    /// The refusals since [`set`].
    pub fn hits() -> u32 {
        FAIL.with(|fail| fail.get().map_or(0, |(_, hits)| hits))
    }

    pub(super) fn refused<S>() -> bool {
        FAIL.with(|fail| match fail.get() {
            Some((pattern, hits)) if core::any::type_name::<S>().contains(pattern) => {
                fail.set(Some((pattern, hits + 1)));
                true
            }
            _ => false,
        })
    }
}

#[cfg(test)]
impl<T> SlotStorage<T> for std::vec::Vec<Option<T>> {
    const EMPTY: Self = Self::new();
    #[inline]
    fn as_slice(&self) -> &[Option<T>] {
        self.as_slice()
    }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [Option<T>] {
        self.as_mut_slice()
    }
    #[inline]
    fn push_none(&mut self) -> Option<usize> {
        if fail::refused::<Self>() {
            return None;
        }
        self.try_reserve(1).ok()?;
        let idx = self.len();
        self.push(None);
        Some(idx)
    }
}

#[cfg(test)]
impl<T> VecStorage<T> for std::vec::Vec<T> {
    const EMPTY: Self = Self::new();
    #[inline]
    fn as_slice(&self) -> &[T] {
        self.as_slice()
    }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
    #[inline]
    fn clear(&mut self) {
        std::vec::Vec::clear(self);
    }
    #[inline]
    fn clear_and_free(&mut self) {
        std::vec::Vec::clear(self);
        std::vec::Vec::shrink_to_fit(self);
    }
    #[inline]
    fn try_push(&mut self, value: T) -> bool {
        if fail::refused::<Self>() || self.try_reserve(1).is_err() {
            return false;
        }
        self.push(value);
        true
    }
    #[inline]
    fn pop(&mut self) -> Option<T> {
        std::vec::Vec::pop(self)
    }
    #[inline]
    fn reserve_total(&mut self, min_cap: usize) -> bool {
        if self.capacity() >= min_cap {
            return true;
        }
        self.try_reserve(min_cap - self.len()).is_ok()
    }
}

#[cfg(test)]
impl RmAlloc for HostAlloc {
    type Slots<T> = std::vec::Vec<Option<T>>;
    type Vec<T> = std::vec::Vec<T>;
}

#[cfg(test)]
pub type DefaultAlloc = HostAlloc;

/// Host test allocator with at most N slots per slab.
#[cfg(test)]
pub(crate) struct LimitedAlloc<const N: usize>;

#[cfg(test)]
pub(crate) struct LimitedSlots<T, const N: usize>(std::vec::Vec<Option<T>>);

#[cfg(test)]
impl<T, const N: usize> SlotStorage<T> for LimitedSlots<T, N> {
    const EMPTY: Self = Self(std::vec::Vec::new());

    fn as_slice(&self) -> &[Option<T>] {
        self.0.as_slice()
    }

    fn as_mut_slice(&mut self) -> &mut [Option<T>] {
        self.0.as_mut_slice()
    }

    fn push_none(&mut self) -> Option<usize> {
        if self.0.len() == N {
            return None;
        }
        self.0.push_none()
    }
}

#[cfg(test)]
impl<const N: usize> RmAlloc for LimitedAlloc<N> {
    type Slots<T> = LimitedSlots<T, N>;
    type Vec<T> = std::vec::Vec<T>;
}

#[cfg(not(test))]
pub type DefaultAlloc = NoAlloc;

/// Growable slot table with optional compile-time cap (`CAP == 0` means unbounded).
pub struct Slab<T, const CAP: usize = 0, A: RmAlloc = DefaultAlloc> {
    slots: A::Slots<T>,
    /// Next slot index likely to be free (O(1) allocation when removals use `clear_slot`).
    free_hint: usize,
    /// Allocations since `alloc_slot` last looked behind `free_hint`.
    since_search: usize,
}

impl<T, const CAP: usize, A: RmAlloc> Default for Slab<T, CAP, A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const CAP: usize, A: RmAlloc> Slab<T, CAP, A> {
    pub const fn new() -> Self {
        Self {
            slots: A::Slots::<T>::EMPTY,
            free_hint: 0,
            since_search: 0,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.slots.as_slice().len()
    }

    #[inline]
    pub fn get(&self, index: usize) -> Option<T>
    where
        T: Copy,
    {
        self.slots.as_slice().get(index).copied().flatten()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.as_slice().is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[Option<T>] {
        self.slots.as_slice()
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Option<T>] {
        self.slots.as_mut_slice()
    }

    #[inline]
    pub fn iter(&self) -> slice::Iter<'_, Option<T>> {
        self.slots.as_slice().iter()
    }

    #[inline]
    pub fn iter_mut(&mut self) -> slice::IterMut<'_, Option<T>> {
        self.slots.as_mut_slice().iter_mut()
    }

    #[inline]
    pub fn count(&self) -> usize {
        self.slots.as_slice().iter().flatten().count()
    }

    /// Whether at least one more element can be inserted (respecting `CAP` when non-zero).
    #[inline]
    pub fn has_room(&self) -> bool {
        CAP == 0
            || self.slots.as_slice().len() < CAP
            || self.slots.as_slice().iter().any(Option::is_none)
    }

    /// Number of additional slots available up to `max_report` (useful when `CAP == 0`).
    #[inline]
    pub fn free_slots_capped(&self, max_report: usize) -> usize {
        if CAP == 0 {
            return max_report;
        }
        let s = self.slots.as_slice();
        let free = CAP.saturating_sub(s.len()) + s.iter().filter(|slot| slot.is_none()).count();
        free.min(max_report)
    }

    /// Returns the index of a free (`None`) slot, growing the backing slab if needed.
    /// Returns `None` if `CAP != 0` is reached or memory allocation fails.
    pub fn alloc_slot(&mut self) -> Option<usize> {
        let len = self.slots.as_slice().len();
        let hint = self.free_hint.min(len);
        self.since_search += 1;
        if let Some(rel) = self.slots.as_slice()[hint..]
            .iter()
            .position(Option::is_none)
        {
            let idx = hint + rel;
            self.free_hint = idx + 1;
            return Some(idx);
        }
        // Slots that were cleared in place (`*slot = None`) are behind the hint. Looking for them costs up to `len`, so
        // it waits until half as many allocations were made since the last time: O(1) amortized, and the slab stays
        // within twice the most slots ever in use.
        let search = self.since_search > len / 2;
        if search {
            self.since_search = 0;
            if let Some(idx) = self.free_before(hint) {
                return Some(idx);
            }
        }
        if CAP == 0 || len < CAP {
            if let Some(idx) = self.slots.push_none() {
                self.free_hint = idx + 1;
                return Some(idx);
            }
        }
        if search {
            return None;
        }
        self.free_before(hint)
    }

    /// The first free slot before `hint`, which then becomes the start of the next search.
    fn free_before(&mut self, hint: usize) -> Option<usize> {
        let idx = self.slots.as_slice()[..hint]
            .iter()
            .position(Option::is_none)?;
        self.free_hint = idx + 1;
        Some(idx)
    }

    /// Removes and returns the value at `idx`, updating the O(1) free-slot hint.
    #[inline]
    pub fn clear_slot(&mut self, idx: usize) -> Option<T> {
        let taken = self.slots.as_mut_slice().get_mut(idx)?.take();
        if taken.is_some() && idx < self.free_hint {
            self.free_hint = idx;
        }
        taken
    }

    /// Like `alloc_slot`, but begins searching for a free (`None`) slot at `start_hint`
    /// so multi-segment allocations avoid quadratic rescans over already-filled slots.
    pub fn alloc_slot_from(&mut self, start_hint: usize) -> Option<usize> {
        let slice = self.slots.as_slice();
        let start = start_hint.min(slice.len());
        if let Some(rel) = slice[start..].iter().position(Option::is_none) {
            return Some(start + rel);
        }
        if CAP != 0 && slice.len() >= CAP {
            return None;
        }
        self.slots.push_none()
    }

    /// Inserts `value` into a free slot (growing if needed) and returns its index.
    pub fn insert(&mut self, value: T) -> Option<usize> {
        let idx = self.alloc_slot()?;
        self.slots.as_mut_slice()[idx] = Some(value);
        Some(idx)
    }

    /// Ensures at least `extra` free (`None`) slots exist in the slab before mutating state.
    /// Returns `false` if `CAP != 0` would be exceeded or allocation fails.
    pub fn reserve_extra(&mut self, extra: usize) -> bool {
        let mut free = self.slots.as_slice().iter().filter(|s| s.is_none()).count();
        while free < extra {
            if CAP != 0 && self.slots.as_slice().len() >= CAP {
                return false;
            }
            if self.slots.push_none().is_none() {
                return false;
            }
            free += 1;
        }
        true
    }

    /// Reserves space and returns a mutable reference to a free (`None`) slot.
    pub fn ensure_slot(&mut self) -> Option<&mut Option<T>> {
        let idx = self.alloc_slot()?;
        Some(&mut self.slots.as_mut_slice()[idx])
    }
}

impl<T, const CAP: usize, A: RmAlloc> Deref for Slab<T, CAP, A> {
    type Target = [Option<T>];
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.slots.as_slice()
    }
}

impl<T, const CAP: usize, A: RmAlloc> DerefMut for Slab<T, CAP, A> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.slots.as_mut_slice()
    }
}

impl<T, const CAP: usize, A: RmAlloc> Index<usize> for Slab<T, CAP, A> {
    type Output = Option<T>;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.slots.as_slice()[index]
    }
}

impl<T, const CAP: usize, A: RmAlloc> IndexMut<usize> for Slab<T, CAP, A> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.slots.as_mut_slice()[index]
    }
}

/// Safe growable vector wrapper with fallible `try_push` (no OOM panic).
pub struct DynVec<T, A: RmAlloc = DefaultAlloc> {
    items: A::Vec<T>,
}

impl<T, A: RmAlloc> Default for DynVec<T, A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, A: RmAlloc> DynVec<T, A> {
    pub const fn new() -> Self {
        Self {
            items: A::Vec::<T>::EMPTY,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.items.as_slice().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.as_slice().is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.items.clear();
    }

    #[inline]
    pub fn clear_and_free(&mut self) {
        self.items.clear_and_free();
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        self.items.as_slice()
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        self.items.as_mut_slice()
    }

    #[inline]
    pub fn iter(&self) -> slice::Iter<'_, T> {
        self.items.as_slice().iter()
    }

    #[inline]
    pub fn iter_mut(&mut self) -> slice::IterMut<'_, T> {
        self.items.as_mut_slice().iter_mut()
    }

    pub fn try_push(&mut self, value: T) -> bool {
        self.items.try_push(value)
    }

    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        self.items.pop()
    }

    #[inline]
    pub fn reserve_total(&mut self, min_cap: usize) -> bool {
        self.items.reserve_total(min_cap)
    }
}

impl<T, A: RmAlloc> Deref for DynVec<T, A> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &Self::Target {
        self.items.as_slice()
    }
}

impl<T, A: RmAlloc> DerefMut for DynVec<T, A> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.items.as_mut_slice()
    }
}

impl<T, A: RmAlloc> Index<usize> for DynVec<T, A> {
    type Output = T;
    #[inline]
    fn index(&self, index: usize) -> &Self::Output {
        &self.items.as_slice()[index]
    }
}

impl<T, A: RmAlloc> IndexMut<usize> for DynVec<T, A> {
    #[inline]
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        &mut self.items.as_mut_slice()[index]
    }
}

/// Number of hash buckets for [`HandleIndex`] (power of two; 16 KiB lazily heap-allocated).
const HANDLE_INDEX_BUCKETS: usize = 4096;

/// O(1) chained hash index mapping `(u32, u32) -> slab_slot`, backed by two lazily-allocated
/// [`DynVec`] tables. Zero stack footprint, zero changes to stored entry structs, and seamless
/// fallback to linear scan if allocation fails.
pub struct HandleIndex<A: RmAlloc = DefaultAlloc> {
    buckets: DynVec<u32, A>,
    next: DynVec<u32, A>,
    disabled: bool,
}

impl<A: RmAlloc> Default for HandleIndex<A> {
    fn default() -> Self {
        Self::new()
    }
}

impl<A: RmAlloc> HandleIndex<A> {
    pub const fn new() -> Self {
        Self {
            buckets: DynVec::new(),
            next: DynVec::new(),
            disabled: false,
        }
    }

    #[inline(always)]
    fn bucket(k0: u32, k1: u32) -> usize {
        let h = k0
            .wrapping_mul(0x9e37_79b1)
            .wrapping_add(k1.wrapping_mul(0x85eb_ca77));
        ((h ^ (h >> 16)) as usize) & (HANDLE_INDEX_BUCKETS - 1)
    }

    /// Returns `true` when the index is populated and authoritative for all live entries.
    #[inline(always)]
    pub fn is_active(&self) -> bool {
        !self.disabled && self.buckets.len() == HANDLE_INDEX_BUCKETS
    }

    /// Inserts `slot` under key `(k0, k1)`. On OOM, disables the index so callers fall back
    /// cleanly to scanning the backing `Slab`.
    pub fn insert(&mut self, k0: u32, k1: u32, slot: usize) {
        if self.disabled {
            return;
        }
        if self.buckets.is_empty() {
            for _ in 0..HANDLE_INDEX_BUCKETS {
                if !self.buckets.try_push(0) {
                    self.disabled = true;
                    return;
                }
            }
        }
        while self.next.len() <= slot {
            if !self.next.try_push(0) {
                self.disabled = true;
                return;
            }
        }
        let b = Self::bucket(k0, k1);
        let head = self.buckets[b];
        self.next[slot] = head;
        self.buckets[b] = (slot as u32) + 1;
    }

    /// Unlinks `slot` from bucket `(k0, k1)`.
    pub fn remove(&mut self, k0: u32, k1: u32, slot: usize) {
        if !self.is_active() || slot >= self.next.len() {
            return;
        }
        let b = Self::bucket(k0, k1);
        let target = (slot as u32) + 1;
        let head = self.buckets[b];
        if head == target {
            self.buckets[b] = self.next[slot];
            self.next[slot] = 0;
            return;
        }
        let mut cur = head;
        let mut guard = self.next.len() + 1;
        while cur != 0 && guard > 0 {
            guard -= 1;
            let idx = (cur - 1) as usize;
            if idx >= self.next.len() {
                break;
            }
            let nxt = self.next[idx];
            if nxt == target {
                self.next[idx] = self.next[slot];
                self.next[slot] = 0;
                return;
            }
            cur = nxt;
        }
    }

    /// Walks the chain for `(k0, k1)` and returns the first slot where `matches(slot)` is true.
    /// Caller must check `self.is_active()` first (or fall back to linear scan when inactive).
    #[inline]
    pub fn find(&self, k0: u32, k1: u32, mut matches: impl FnMut(usize) -> bool) -> Option<usize> {
        let b = Self::bucket(k0, k1);
        let mut cur = self.buckets[b];
        let mut guard = self.next.len() + 1;
        while cur != 0 && guard > 0 {
            guard -= 1;
            let slot = (cur - 1) as usize;
            if matches(slot) {
                return Some(slot);
            }
            if slot >= self.next.len() {
                break;
            }
            cur = self.next[slot];
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_cleared_in_place_are_reused() {
        // One at a time, as the waiter of a fence that signals before the next one is made.
        let mut slab: Slab<u32> = Slab::new();
        for value in 0..1000 {
            let idx = slab.insert(value).unwrap();
            assert_eq!(slab[idx], Some(value));
            slab[idx] = None;
        }
        assert_eq!(slab.len(), 1);

        // Up to 100 in use, the oldest cleared first.
        let mut slab: Slab<u32> = Slab::new();
        for value in 0..10_000u32 {
            slab.insert(value).unwrap();
            for slot in slab.iter_mut() {
                if slot.is_some_and(|old| old + 100 <= value) {
                    *slot = None;
                }
            }
        }
        assert_eq!(slab.count(), 100);
        assert!(slab.len() <= 200, "{}", slab.len());
    }

    #[test]
    fn a_nearly_full_slab_is_not_searched_every_time() {
        let mut slab: Slab<u32> = Slab::new();
        for value in 0..1024 {
            slab.insert(value).unwrap();
        }
        // The last slot is cleared in place and replaced. An index that does not go up means a search from the start.
        let (mut last, mut searches) = (1023, 0);
        for value in 0..10_000 {
            slab[last] = None;
            let idx = slab.insert(value).unwrap();
            searches += usize::from(idx <= last);
            last = idx;
        }
        assert!(searches <= 20, "{searches}");
        assert!(slab.len() <= 2048, "{}", slab.len());
    }

    #[test]
    fn a_full_capped_slab_refuses_and_reuses() {
        let mut slab: Slab<u32, 4> = Slab::new();
        for value in 0..4 {
            assert!(slab.insert(value).is_some());
        }
        assert_eq!(slab.insert(4), None);
        slab[1] = None;
        assert_eq!(slab.insert(5), Some(1));
        assert_eq!(slab.insert(6), None);
    }
}
