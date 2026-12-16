//! Reusable `no_std` growable kernel slab (`KernelVec<T>`) backed by a kernel
//! [`Heap`]: `nv_rs_uvm_kvzalloc` / `nv_rs_uvm_kvfree` unless named otherwise.
//!
//! Growth and insertion copy bytes using byte-wise volatile reads/writes on
//! `MaybeUninit<u8>` so LLVM never emits `memcpy`/`memset`/`memmove` GOT
//! relocations or SIMD vector instructions in `nvidia_rs.ko`.
use core::ffi::c_void;
use core::marker::PhantomData;
use core::mem::{self, MaybeUninit};
use core::{ptr, slice};

unsafe extern "C" {
    fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void;
    fn nv_rs_uvm_kvfree(ptr: *mut c_void);
}

/// The kernel allocator a [`KernelVec`] grows in.
///
/// # Safety
/// [`KernelVec`] builds typed slices over what [`Heap::alloc`] returns and
/// copies into it unchecked, and [`AutoKernelVec`] may be dropped on another
/// thread than the one that allocated. An implementation must guarantee:
/// - `alloc(bytes)` returns null or a block of `bytes` zero-filled bytes,
///   aligned to at least 8 bytes, that nothing else uses until it is passed
///   to [`Heap::free`] of the same heap;
/// - `free` releases such a block from any thread.
///
/// [`KernelVec`] still refuses a block that is not aligned for its `T`.
pub unsafe trait Heap {
    /// Capacity of the first allocation.
    const INITIAL_CAP: usize;
    /// Zeroed memory of `bytes` bytes, or null.
    fn alloc(bytes: usize) -> *mut c_void;
    /// # Safety
    /// `pointer` came from [`Heap::alloc`] of the same heap and is not used again.
    unsafe fn free(pointer: *mut c_void);
}

/// `nv_rs_uvm_kvzalloc` / `nv_rs_uvm_kvfree`.
pub struct UvmHeap;
// SAFETY: `kvzalloc(GFP_KERNEL)` returns exclusive zeroed memory or NULL,
// aligned to at least `ARCH_KMALLOC_MINALIGN` (8) or a page; `kvfree` takes it
// from any thread.
unsafe impl Heap for UvmHeap {
    const INITIAL_CAP: usize = 8;
    #[inline]
    fn alloc(bytes: usize) -> *mut c_void {
        // SAFETY: returns zeroed `kvzalloc` memory or NULL on OOM.
        unsafe { nv_rs_uvm_kvzalloc(bytes) }
    }
    #[inline]
    unsafe fn free(pointer: *mut c_void) {
        unsafe { nv_rs_uvm_kvfree(pointer) }
    }
}

/// Growable kernel-heap array with zero static BSS footprint.
pub struct KernelVec<T, H: Heap = UvmHeap> {
    ptr: *mut T,
    len: usize,
    cap: usize,
    heap: PhantomData<H>,
}

impl<T> KernelVec<T> {
    pub const fn new() -> Self {
        Self::empty()
    }
}

impl<T, H: Heap> KernelVec<T, H> {
    pub const fn empty() -> Self {
        Self {
            ptr: ptr::null_mut(),
            len: 0,
            cap: 0,
            heap: PhantomData,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[allow(dead_code)]
    pub fn cap(&self) -> usize {
        self.cap
    }

    #[inline]
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        if self.ptr.is_null() || self.len == 0 {
            &[]
        } else {
            // SAFETY: `self.ptr` points to `self.cap >= self.len` initialized elements
            // allocated via `H::alloc`.
            unsafe { slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        if self.ptr.is_null() || self.len == 0 {
            &mut []
        } else {
            // SAFETY: exclusive `&mut self`; `self.ptr` holds `self.len` initialized elements.
            unsafe { slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }

    #[inline]
    pub fn iter(&self) -> slice::Iter<'_, T> {
        self.as_slice().iter()
    }

    #[inline]
    pub fn iter_mut(&mut self) -> slice::IterMut<'_, T> {
        self.as_mut_slice().iter_mut()
    }

    /// Grows the backing buffer until `self.cap >= required`, doubling capacity each step
    /// (starting from `H::INITIAL_CAP`) and copying existing elements byte-wise.
    /// Returns `false` if allocation fails, `size_of::<T>() == 0`, or size arithmetic overflows.
    #[inline(never)]
    fn grow_to(&mut self, required: usize) -> bool {
        if self.cap >= required {
            return true;
        }
        let elem_size = mem::size_of::<T>();
        if elem_size == 0 {
            return false;
        }
        let mut new_cap = if self.cap == 0 {
            H::INITIAL_CAP
        } else {
            self.cap
        };
        while new_cap < required {
            new_cap = match new_cap.checked_mul(2) {
                Some(c) => c,
                None => required,
            };
        }
        let Some(new_bytes) = new_cap.checked_mul(elem_size) else {
            return false;
        };
        let new_raw = H::alloc(new_bytes);
        if new_raw.is_null() {
            return false;
        }
        if !new_raw.cast::<T>().is_aligned() {
            // SAFETY: `new_raw` came from `H::alloc` and is not used again.
            unsafe { H::free(new_raw) };
            return false;
        }
        if !self.ptr.is_null() && self.len > 0 {
            let old_bytes = self.len * elem_size;
            let src = self.ptr.cast::<MaybeUninit<u8>>();
            let dst = new_raw.cast::<MaybeUninit<u8>>();
            // Byte-wise volatile copy prevents LLVM from emitting `memcpy` GOT relocations
            // or SIMD instructions while preserving any struct padding bytes.
            for i in 0..old_bytes {
                // SAFETY: `src` has `old_bytes` valid bytes and `dst` has `new_bytes >= old_bytes`
                // writable bytes; allocations are disjoint.
                unsafe {
                    ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
                }
            }
        }
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `H::alloc`.
            unsafe { H::free(self.ptr.cast()) };
        }
        self.ptr = new_raw.cast::<T>();
        self.cap = new_cap;
        true
    }

    /// Ensures capacity for at least one additional element, doubling capacity on growth.
    /// Returns `false` if allocation fails or overflows.
    #[inline(never)]
    pub fn reserve_one(&mut self) -> bool {
        let Some(required) = self.len.checked_add(1) else {
            return false;
        };
        self.grow_to(required)
    }

    /// Ensures capacity for at least `additional` more elements beyond `self.len`.
    /// Returns `false` if allocation fails or overflows.
    #[inline(never)]
    #[allow(dead_code)]
    pub fn reserve(&mut self, additional: usize) -> bool {
        let Some(required) = self.len.checked_add(additional) else {
            return false;
        };
        self.grow_to(required)
    }

    /// Appends `value` to the end of the slab, growing if needed, and returns its index.
    #[inline(never)]
    pub fn push(&mut self, value: T) -> Option<usize> {
        if !self.reserve_one() {
            return None;
        }
        let idx = self.len;
        let elem_size = mem::size_of::<T>();
        let src = ptr::addr_of!(value).cast::<MaybeUninit<u8>>();
        // SAFETY: `idx < self.cap` and `self.ptr` is valid for `self.cap` elements.
        let dst = unsafe { self.ptr.add(idx) }.cast::<MaybeUninit<u8>>();
        for i in 0..elem_size {
            // SAFETY: copying `elem_size` bytes from live local `value` into disjoint slot.
            unsafe {
                ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
            }
        }
        mem::forget(value);
        self.len += 1;
        Some(idx)
    }

    /// Reserves one slot and runs `init` to initialize it in place before incrementing `len`,
    /// avoiding large stack temporaries and LLVM `memset`/`memcpy` libcalls.
    ///
    /// # Safety
    /// `init` must fully initialize the `T` at the provided pointer before returning.
    #[inline(never)]
    #[allow(dead_code)]
    pub unsafe fn push_with(&mut self, init: impl FnOnce(*mut T)) -> Option<usize> {
        if !self.reserve_one() {
            return None;
        }
        let idx = self.len;
        // SAFETY: `idx < self.cap` and `self.ptr` is valid for `self.cap` elements.
        let dst = unsafe { self.ptr.add(idx) };
        init(dst);
        self.len += 1;
        Some(idx)
    }

    /// Appends a new element initialized in place on volatile-zeroed backing storage (no
    /// by-value stack copy, so large structs never lower to `memcpy`/`memset` in kernel objects).
    #[inline(never)]
    #[allow(dead_code)]
    pub fn push_zeroed_with(&mut self, init: impl FnOnce(&mut MaybeUninit<T>)) -> Option<usize> {
        if !self.reserve_one() {
            return None;
        }
        let idx = self.len;
        let elem_size = mem::size_of::<T>();
        // SAFETY: `idx < self.cap` and `self.ptr` is valid for `self.cap` elements.
        let dst = unsafe { self.ptr.add(idx) }.cast::<u8>();
        for i in 0..elem_size {
            // SAFETY: writing zero to every byte of the freshly reserved slot.
            unsafe {
                ptr::write_volatile(dst.add(i), 0);
            }
        }
        // SAFETY: `self.ptr.add(idx)` is properly aligned and exclusive for `MaybeUninit<T>`.
        let slot = unsafe { &mut *self.ptr.add(idx).cast::<MaybeUninit<T>>() };
        init(slot);
        self.len += 1;
        Some(idx)
    }

    /// Resets the logical length to 0 while keeping the allocated backing buffer and capacity.
    /// Caller is responsible for releasing any resources owned by elements first.
    #[inline]
    #[allow(dead_code)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Frees the backing kernel allocation and resets length/capacity to 0.
    /// Caller is responsible for releasing any resources owned by elements first.
    pub fn clear_and_free(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: `self.ptr` was allocated by `H::alloc`.
            unsafe { H::free(self.ptr.cast()) };
        }
        self.ptr = ptr::null_mut();
        self.len = 0;
        self.cap = 0;
    }

    /// Resets `len` to 0 while keeping the allocated buffer for reuse.
    #[inline]
    pub fn clear_len(&mut self) {
        self.len = 0;
    }

    /// Ensures capacity for at least `min_cap` elements without modifying `len`.
    #[inline(never)]
    pub fn reserve_total(&mut self, min_cap: usize) -> bool {
        self.grow_to(min_cap)
    }

    #[inline(never)]
    pub fn retain_unordered(&mut self, mut keep: impl FnMut(&mut T) -> bool) {
        for i in (0..self.len).rev() {
            let entry = unsafe { self.ptr.add(i) };
            if unsafe { keep(&mut *entry) } {
                continue;
            }
            self.len -= 1;
            let removed = unsafe { self.ptr.add(self.len) };
            if entry != removed {
                let entry = entry.cast::<MaybeUninit<u8>>();
                let removed = removed.cast::<MaybeUninit<u8>>();
                for byte in 0..mem::size_of::<T>() {
                    unsafe {
                        let saved = ptr::read_volatile(entry.add(byte));
                        ptr::write_volatile(entry.add(byte), ptr::read_volatile(removed.add(byte)));
                        ptr::write_volatile(removed.add(byte), saved);
                    }
                }
            }
            unsafe { ptr::drop_in_place(removed) };
        }
    }

    /// Pops and returns the last element using byte-wise volatile reads (no `memcpy` libcall).
    #[inline(never)]
    pub fn pop_owned(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        let idx = self.len - 1;
        let elem_size = mem::size_of::<T>();
        let mut out = MaybeUninit::<T>::uninit();
        let src = unsafe { self.ptr.add(idx) }.cast::<MaybeUninit<u8>>();
        let dst = out.as_mut_ptr().cast::<MaybeUninit<u8>>();
        for i in 0..elem_size {
            // SAFETY: `idx < self.len <= self.cap`; copying `elem_size` bytes into disjoint local.
            unsafe {
                ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
            }
        }
        self.len = idx;
        // SAFETY: all `elem_size` bytes of the initialized element at `idx` were copied.
        Some(unsafe { out.assume_init() })
    }
}

impl<T: Copy, H: Heap> KernelVec<T, H> {
    /// Pops and returns the last element, if non-empty.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        self.pop_owned()
    }

    /// Retains only elements satisfying `keep`, preserving order in-place without
    /// reallocating or emitting `memcpy`/`memmove` relocations.
    #[inline(never)]
    pub fn retain<F: FnMut(&T) -> bool>(&mut self, mut keep: F) {
        if self.ptr.is_null() || self.len == 0 {
            return;
        }
        let elem_size = mem::size_of::<T>();
        if elem_size == 0 {
            return;
        }
        let mut write = 0usize;
        for read in 0..self.len {
            // SAFETY: `read < self.len <= self.cap` and `self.ptr` is valid.
            let keep_elem = unsafe { keep(&*self.ptr.add(read)) };
            if keep_elem {
                if write != read {
                    // SAFETY: `write < read < self.len <= self.cap`, so source and destination
                    // slots are disjoint within `self.ptr[..self.cap]`.
                    let src = unsafe { self.ptr.add(read) }.cast::<MaybeUninit<u8>>();
                    let dst = unsafe { self.ptr.add(write) }.cast::<MaybeUninit<u8>>();
                    for i in 0..elem_size {
                        unsafe {
                            ptr::write_volatile(dst.add(i), ptr::read_volatile(src.add(i)));
                        }
                    }
                }
                write += 1;
            }
        }
        self.len = write;
    }
}

/// Scope-guarded [`KernelVec`] that frees its kernel allocation when dropped.
pub struct AutoKernelVec<T, H: Heap = UvmHeap>(pub KernelVec<T, H>);

// SAFETY: the vector owns its allocation alone, as `Vec<T>` does; elements
// are reached only through `&self`/`&mut self`, and the `Heap` contract lets
// any thread free the block.
unsafe impl<T: Send, H: Heap> Send for AutoKernelVec<T, H> {}
unsafe impl<T: Sync, H: Heap> Sync for AutoKernelVec<T, H> {}

impl<T> AutoKernelVec<T> {
    pub const fn new() -> Self {
        Self::empty()
    }
}

impl<T, H: Heap> AutoKernelVec<T, H> {
    pub const fn empty() -> Self {
        Self(KernelVec::empty())
    }

    pub fn clear(&mut self) {
        let len = mem::take(&mut self.0.len);
        if len != 0 && mem::needs_drop::<T>() {
            unsafe { ptr::drop_in_place(ptr::slice_from_raw_parts_mut(self.0.ptr, len)) };
        }
    }
}

impl<T, H: Heap> Drop for AutoKernelVec<T, H> {
    fn drop(&mut self) {
        self.clear();
        self.0.clear_and_free();
    }
}

impl KernelVec<usize> {
    /// Allocates a zero-initialized slab of `count` `usize` elements (for which the all-zero
    /// bit pattern is always valid). Returns `None` on zero length, overflow, or OOM.
    #[inline(never)]
    pub fn new_zeroed(count: usize) -> Option<Self> {
        if count == 0 {
            return None;
        }
        let bytes = count.checked_mul(mem::size_of::<usize>())?;
        // Zeroed memory or NULL on OOM, and `0usize` is valid.
        let raw = UvmHeap::alloc(bytes);
        if raw.is_null() {
            return None;
        }
        Some(Self {
            ptr: raw.cast::<usize>(),
            len: count,
            cap: count,
            heap: PhantomData,
        })
    }
}

#[cfg(test)]
pub(crate) mod test_oom {
    use core::cell::Cell;

    std::thread_local! {
        static FAIL_REMAINING: Cell<Option<usize>> = const { Cell::new(None) };
    }

    pub(crate) fn should_fail() -> bool {
        FAIL_REMAINING.with(|cell| cell.get() == Some(0))
    }

    pub(crate) fn record_success() {
        FAIL_REMAINING.with(|cell| cell.set(cell.get().map(|remaining| remaining - 1)));
    }

    pub(crate) struct FailAfterGuard(Option<usize>);

    impl FailAfterGuard {
        /// Fails all `nv_rs_uvm_kvzalloc` calls on the current thread after `succeed_count`
        /// allocations succeed, restoring the prior state on drop.
        pub(crate) fn fail_after(succeed_count: usize) -> Self {
            let prev = FAIL_REMAINING.with(|cell| cell.replace(Some(succeed_count)));
            Self(prev)
        }
    }

    impl Drop for FailAfterGuard {
        fn drop(&mut self) {
            FAIL_REMAINING.with(|cell| cell.set(self.0));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::{Layout, alloc_zeroed, dealloc};

    const HDR: usize = mem::size_of::<usize>() * 2;
    const INITIAL_CAP: usize = UvmHeap::INITIAL_CAP;

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_uvm_kvzalloc(size: usize) -> *mut c_void {
        if size == 0 {
            return ptr::null_mut();
        }
        let Some(total) = size.checked_add(HDR) else {
            return ptr::null_mut();
        };
        let Ok(layout) = Layout::from_size_align(total, 16) else {
            return ptr::null_mut();
        };
        if test_oom::should_fail() {
            return ptr::null_mut();
        }
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            return ptr::null_mut();
        }
        test_oom::record_success();
        unsafe {
            *(raw.cast::<usize>()) = total;
            raw.add(HDR).cast::<c_void>()
        }
    }

    #[unsafe(no_mangle)]
    extern "C" fn nv_rs_uvm_kvfree(p: *mut c_void) {
        if p.is_null() {
            return;
        }
        unsafe {
            let base = p.cast::<u8>().sub(HDR);
            let total = *(base.cast::<usize>());
            let layout = Layout::from_size_align_unchecked(total, 16);
            dealloc(base, layout);
        }
    }

    #[test]
    fn reserve_grows_when_spare_capacity_is_smaller_than_additional() {
        let mut v: KernelVec<(u64, u64)> = KernelVec::new();
        assert!(v.reserve(1));
        assert_eq!(v.len(), 0);
        assert_eq!(v.cap(), INITIAL_CAP);

        // Regression for PRRT_kwDOV-kH5s7AV85H: `0 < cap - len < additional` (`len=0, cap=8, add=9`)
        // previously looped forever because `reserve_one` returned early when `len < cap`.
        assert!(v.reserve(INITIAL_CAP + 1));
        assert!(v.cap() >= INITIAL_CAP + 1);
        assert_eq!(v.len(), 0);

        for i in 0..(INITIAL_CAP as u64 + 2) {
            assert_eq!(v.push((i + 1, i + 100)), Some(i as usize));
        }
        assert_eq!(v.len(), INITIAL_CAP + 2);
        let cap_before_clear = v.cap();
        assert!(v.reserve(cap_before_clear));
        assert!(v.cap() >= v.len() + cap_before_clear);
        for (i, &(a, b)) in v.as_slice().iter().enumerate() {
            assert_eq!((a, b), (i as u64 + 1, i as u64 + 100));
        }

        // `clear` keeps reserved capacity; overflow returns `false`.
        let cap_kept = v.cap();
        v.clear();
        assert_eq!(v.len(), 0);
        assert_eq!(v.cap(), cap_kept);
        assert!(!v.reserve(usize::MAX));

        v.clear_and_free();
        assert_eq!(v.len(), 0);
        assert_eq!(v.cap(), 0);
    }

    #[test]
    fn auto_vec_clear_drops_entries_and_keeps_capacity() {
        struct Tracked<'a>(&'a std::cell::Cell<u8>);

        impl Drop for Tracked<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }

        let drops = std::cell::Cell::new(0);
        let mut entries = AutoKernelVec::new();
        assert_eq!(entries.0.push(Tracked(&drops)), Some(0));
        let cap = entries.0.cap();

        entries.clear();
        assert_eq!(drops.get(), 1);
        assert!(entries.0.is_empty());
        assert_eq!(entries.0.cap(), cap);

        assert_eq!(entries.0.push(Tracked(&drops)), Some(0));
        drop(entries);
        assert_eq!(drops.get(), 2);
    }

    #[test]
    fn retain_unordered_removes_last() {
        let mut entries = AutoKernelVec::new();
        for value in [1, 2, 3] {
            assert!(entries.0.push(value).is_some());
        }
        entries.0.retain_unordered(|value| *value != 3);
        assert_eq!(entries.0.as_slice(), &[1, 2]);
    }

    #[test]
    fn retain_unordered_removes_none_then_all() {
        let mut entries = AutoKernelVec::new();
        for value in [1, 2, 3] {
            assert!(entries.0.push(value).is_some());
        }
        let cap = entries.0.cap();
        entries.0.retain_unordered(|_| true);
        assert_eq!(entries.0.as_slice(), &[1, 2, 3]);
        entries.0.retain_unordered(|_| false);
        assert!(entries.0.is_empty());
        assert_eq!(entries.0.cap(), cap);
    }

    #[test]
    fn retain_unordered_drops_each_element_once() {
        struct Tracked<'a> {
            id: usize,
            drops: &'a std::cell::Cell<u8>,
        }

        impl Drop for Tracked<'_> {
            fn drop(&mut self) {
                self.drops.set(self.drops.get() + 1);
            }
        }

        let drops = [const { std::cell::Cell::new(0) }; 5];
        {
            let mut entries = AutoKernelVec::new();
            for (id, drops) in drops.iter().enumerate() {
                assert!(entries.0.push(Tracked { id, drops }).is_some());
            }
            entries.0.retain_unordered(|entry| entry.id % 2 == 1);
            assert_eq!(entries.0.len(), 2);
            assert!(entries.0.as_slice().iter().any(|entry| entry.id == 1));
            assert!(entries.0.as_slice().iter().any(|entry| entry.id == 3));
            assert_eq!(drops.each_ref().map(std::cell::Cell::get), [1, 0, 1, 0, 1]);
        }
        assert_eq!(drops.each_ref().map(std::cell::Cell::get), [1, 1, 1, 1, 1]);
    }

    #[test]
    fn failed_allocation_does_not_consume_the_success_allowance() {
        let _oom = test_oom::FailAfterGuard::fail_after(1);
        let mut entries = AutoKernelVec::<u8>::new();
        assert!(!entries.0.reserve(usize::MAX));
        assert!(!entries.0.reserve(isize::MAX as usize));
        assert!(entries.0.reserve(1));
        assert!(!entries.0.reserve(INITIAL_CAP + 1));
    }

    #[test]
    fn retain_compacts_in_place_without_reallocation() {
        let mut v: KernelVec<(u64, u64)> = KernelVec::new();
        for i in 0..6u64 {
            assert_eq!(v.push((i, i * 10)), Some(i as usize));
        }
        let cap_before = v.cap();
        {
            let _oom = test_oom::FailAfterGuard::fail_after(0);
            v.retain(|&(k, _)| k % 2 == 1);
        }
        assert_eq!(v.cap(), cap_before);
        assert_eq!(v.as_slice(), &[(1, 10), (3, 30), (5, 50)]);
        v.retain(|_| false);
        assert!(v.is_empty());
        assert_eq!(v.cap(), cap_before);
        v.clear_and_free();
    }
}
