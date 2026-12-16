//! Operating-system side of the RM API memory objects on the driver's own nodes
//! (`rmapi::memory::OsMemory`), backed by `kernel-open/nvidia/rmapi_node.c`.
//!
//! No hardware is touched: pages come from the kernel's page allocator and are mapped into
//! the CPU's address spaces only. What the original additionally does for the GPU (DMA/IOMMU
//! mapping of pages, page-table memory, BAR1 mappings, the cache flush registers) is
//! answered NOT_SUPPORTED or is a no-op here; each method says which.
//!
//! The provider holds no state. Allocations are records the C side keeps (bounded in total
//! pages) and names by a token; every call runs with the node mutex held.
use core::ffi::c_void;
use core::ptr;
use core::sync::atomic::{AtomicU64, Ordering};
use nv_rs_abi::NvStatus;
use nv_rs_core::rmapi::alloc_registry::{
    pinned_area_bytes, sysmem_make_uncached, sysmem_may_release, AllocLedger, AllocRecord,
    DmaMapLedger, DmaMapRecord, FileMappingLedger, FileMappingRecord, FreshTrimPlan, GpuSlotLedger,
    PinnedRangeCache, PinnedSources, SysmemPageAttrs, SysmemPagePool, SysmemUncached,
    UvmCpuDmaLedger, UvmCpuDmaRecord, UvmCpuDmaSlot,
};
use nv_rs_core::rmapi::memory::{Extent, MappingContext, OsMemory, OsToken};
use nv_rs_core::rmapi::status;

use crate::kernel_vec::{AutoKernelVec, KernelVec};

unsafe extern "C" {
    fn nv_rs_rmapi_gp104_ce_config(gpu: u32, value: *mut u32) -> bool;
    fn nv_rs_rmapi_os_alloc_pages(
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        token: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_free_pages(token: u64);
    fn nv_rs_rmapi_os_retain_pages(token: u64) -> u32;
    fn nv_rs_rmapi_os_release_retained(token: u64);
    fn nv_rs_rmapi_os_abandon_pages(token: u64);
    fn nv_rs_rmapi_os_alloc_rusd(gpu_id: u32, count: u64, token_out: *mut u64, dma_out: *mut u64)
    -> u32;
    fn nv_rs_rmapi_os_unlock_user_pages(token: u64);
    fn nv_rs_rmapi_os_kernel_map(token: u64, size: u64) -> u32;
    fn nv_rs_rmapi_os_kernel_address(token: u64) -> u64;
    fn nv_rs_rmapi_os_kernel_unmap(token: u64);
    fn nv_rs_rmapi_os_user_map(
        token: u64,
        page_index: u64,
        page_offset: u32,
        address: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_match_offset(token: u64, address: u64, page_index: *mut u64) -> u32;
    fn nv_rs_rmapi_os_add_context(
        descriptor: i32,
        protection: u32,
        token: u64,
        page_index: u64,
        caching: u32,
    ) -> u32;
    fn nv_rs_rmapi_os_map_register(
        gpu_id: u32,
        offset: u64,
        length: u64,
        write_only: bool,
        descriptor: i32,
        address: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_map_doorbell(
        gpu: u32,
        offset: u64,
        length: u64,
        descriptor: i32,
        address: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_map_video(
        gpu_id: u32,
        offset: u64,
        length: u64,
        descriptor: i32,
        address: *mut u64,
        owner: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_map_video_scatter(
        gpu_id: u32,
        bar1_base: u64,
        extents: *const Extent,
        count: usize,
        descriptor: i32,
        address: *mut u64,
        owner: *mut u64,
    ) -> u32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_os_map_video_dyn(
        gpu_id: u32,
        extents: *const Extent,
        count: usize,
        read_only: bool,
        bar1_cookie: u64,
        descriptor: i32,
        address: *mut u64,
    ) -> u32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_os_revoke_bar1_cookie(gpu_id: u32, bar1_cookie: u64);
    fn nv_rs_rmapi_os_kernel_map_va(token: u64, offset: u64, length: u64, address: *mut u64)
        -> u32;
    fn nv_rs_rmapi_os_kernel_map_register(
        gpu_id: u32,
        offset: u64,
        length: u64,
        address: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_kernel_map_video(
        gpu_id: u32,
        offset: u64,
        length: u64,
        address: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_kernel_unmap_video(address: u64);
    fn nv_rs_rmapi_os_kernel_video_phys(
        gpu_id: u32,
        offset: u64,
        length: u64,
        phys_out: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_kernel_read_u64(token: u64, offset: u64, val_out: *mut u64) -> u32;
    fn nv_rs_rmapi_os_kernel_read_u64_status(
        gpu_id: u32,
        token: u64,
        offset: u64,
        val_out: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_kernel_read_u32_status(
        gpu_id: u32,
        token: u64,
        offset: u64,
        val_out: *mut u32,
    ) -> u32;
    fn nv_rs_rmapi_os_kernel_unmap_io(address: u64);
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_os_map_pascal_userd(
        gpu_id: u32,
        offset: u64,
        length: u64,
        descriptor: i32,
        owner: u64,
        block: u32,
        address: *mut u64,
        cookie: *mut u64,
    ) -> u32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_rmapi_os_unmap_pascal_userd(cookie: u64);
    fn nv_rs_rmapi_os_kernel_write(
        gpu_id: u32,
        token: u64,
        offset: u64,
        bytes: *const u8,
        length: usize,
    ) -> u32;
    fn nv_rs_rmapi_os_kernel_read(
        gpu_id: u32,
        token: u64,
        offset: u64,
        bytes: *mut u8,
        length: usize,
    ) -> u32;
    fn nv_rs_rmapi_os_mem_check_atomic(gpu_id: u32, token: u64, offset: u64, length: u64) -> u32;
    fn nv_rs_rmapi_os_mem_pin_atomic(gpu_id: u32, token: u64, offset: u64, length: u64) -> u32;
    fn nv_rs_rmapi_os_mem_unpin_atomic(token: u64);
    fn nv_rs_rmapi_os_kernel_cmpxchg_u64(
        gpu_id: u32,
        token: u64,
        offset: u64,
        expected: u64,
        desired: u64,
        prev_out: *mut u64,
    ) -> u32;
    fn nv_rs_rmapi_os_kernel_cmpxchg_u32(
        gpu_id: u32,
        token: u64,
        offset: u64,
        expected: u32,
        desired: u32,
        prev_out: *mut u32,
    ) -> u32;
    fn nv_rs_rmapi_os_page_dma(gpu_id: u32, token: u64, page_index: u64, dma_out: *mut u64) -> u32;
    fn nv_rs_rmapi_os_flush_gpu_cache();
    fn nv_rs_rmapi_os_ctl_fd_owner(descriptor: i32) -> u64;
    fn nv_rs_rmapi_os_ns_pid(pid: u32) -> u32;
    fn nv_rs_rmapi_os_acquire_cap(expected_minor: u32, fd: i32, token_out: *mut u64) -> u32;
    fn nv_rs_rmapi_os_release_cap(token: u64);
    fn nv_rs_rmapi_os_pages_uc(pages: *mut c_void, count: u64) -> bool;
    fn nv_rs_rmapi_os_pages_wb(pages: *mut c_void, count: u64) -> bool;
    fn nv_rs_rmapi_file_post(owner: u64);
    fn nv_rs_rmapi_os_sleep_us(microseconds: u32);
}

const KERNEL_WRITE_BUSY_MAX_RETRIES: u32 = 20;

/// Alloc-lock-synchronized (`nv_rs_rmapi_alloc_lock`) sysmem write with bounded `BUSY_RETRY`
/// backoff. Safe to call without `nv_rs_rmapi_lock` (e.g. lock-decoupled `0x00da` fast path).
pub(crate) fn alloc_locked_kernel_write(
    gpu: u32,
    pages: OsToken,
    offset: u64,
    bytes: &[u8],
) -> NvStatus {
    let mut attempt = 0u32;
    loop {
        // SAFETY: `nv_rs_rmapi_os_kernel_write` synchronizes via `nv_rs_rmapi_alloc_lock` and
        // returns `BUSY_RETRY` only before writing any bytes when an overlapping DMA unmap is
        // in flight, so bounded retries with a short sleep are idempotent.
        let st = NvStatus(unsafe {
            nv_rs_rmapi_os_kernel_write(gpu, pages, offset, bytes.as_ptr(), bytes.len())
        });
        if st != status::BUSY_RETRY || attempt >= KERNEL_WRITE_BUSY_MAX_RETRIES {
            return st;
        }
        attempt += 1;
        unsafe { nv_rs_rmapi_os_sleep_us(50) };
    }
}

/// Alloc-lock-synchronized (`nv_rs_rmapi_alloc_lock`) sysmem read; does not require `nv_rs_rmapi_lock`.
pub(crate) fn alloc_locked_kernel_read(
    gpu: u32,
    pages: OsToken,
    offset: u64,
    bytes: &mut [u8],
) -> NvStatus {
    NvStatus(unsafe {
        nv_rs_rmapi_os_kernel_read(gpu, pages, offset, bytes.as_mut_ptr(), bytes.len())
    })
}

/// Alloc-lock-synchronized (`nv_rs_rmapi_alloc_lock`) 64-bit atomic compare-and-swap with
/// bounded `BUSY_RETRY` backoff. Safe to call without `nv_rs_rmapi_lock`.
pub(crate) fn alloc_locked_cmpxchg_u64(
    gpu: u32,
    pages: OsToken,
    offset: u64,
    expected: u64,
    desired: u64,
) -> Result<u64, NvStatus> {
    let mut attempt = 0u32;
    loop {
        let mut prev = 0u64;
        // SAFETY: `prev` is a live local; C bridge synchronizes via `nv_rs_rmapi_alloc_lock`.
        let st = NvStatus(unsafe {
            nv_rs_rmapi_os_kernel_cmpxchg_u64(gpu, pages, offset, expected, desired, &mut prev)
        });
        if st == status::OK {
            return Ok(prev);
        }
        if st != status::BUSY_RETRY || attempt >= KERNEL_WRITE_BUSY_MAX_RETRIES {
            return Err(st);
        }
        attempt += 1;
        unsafe { nv_rs_rmapi_os_sleep_us(50) };
    }
}

/// Alloc-lock-synchronized (`nv_rs_rmapi_alloc_lock`) 32-bit atomic compare-and-swap with
/// bounded `BUSY_RETRY` backoff. Safe to call without `nv_rs_rmapi_lock`.
pub(crate) fn alloc_locked_cmpxchg_u32(
    gpu: u32,
    pages: OsToken,
    offset: u64,
    expected: u32,
    desired: u32,
) -> Result<u32, NvStatus> {
    let mut attempt = 0u32;
    loop {
        let mut prev = 0u32;
        // SAFETY: `prev` is a live local; C bridge synchronizes via `nv_rs_rmapi_alloc_lock`.
        let st = NvStatus(unsafe {
            nv_rs_rmapi_os_kernel_cmpxchg_u32(gpu, pages, offset, expected, desired, &mut prev)
        });
        if st == status::OK {
            return Ok(prev);
        }
        if st != status::BUSY_RETRY || attempt >= KERNEL_WRITE_BUSY_MAX_RETRIES {
            return Err(st);
        }
        attempt += 1;
        unsafe { nv_rs_rmapi_os_sleep_us(50) };
    }
}

/// Releases one atomic-CAS pin acquired via `KernelOs::pin_atomic_backing`.
pub(crate) fn alloc_locked_unpin_atomic(pages: OsToken) {
    unsafe { nv_rs_rmapi_os_mem_unpin_atomic(pages) };
}

/// Reads `(func, arg)` from a `NVOS10_EVENT_KERNEL_CALLBACK_EX` kernel pointer.
pub(crate) fn read_kernel_callback_ex_ptr(addr: u64) -> Option<(u64, u64)> {
    if addr == 0 {
        return None;
    }
    unsafe {
        let p = addr as *const u64;
        let func = core::ptr::read_unaligned(p);
        let arg = core::ptr::read_unaligned(p.add(1));
        Some((func, arg))
    }
}

/// The kernel's memory services for the RM API nodes. Use only under the node mutex.
pub struct KernelOs;

/// The offset inside BAR1 of a video-memory mapping request (`offset` is the video-memory
/// byte offset, or a channel USERD offset), refusing requests outside the identity window.
fn bar1_window_offset(gpu: u32, offset: u64, length: u64) -> Result<u64, NvStatus> {
    #[cfg(not(nv_rs_edu_guest))]
    {
        if super::pascal_userd_bar1_active(gpu) || super::bar1_identity_unmapped(gpu) {
            // The dedicated root or failed runtime BAR1 setup has no framebuffer identity mapping.
            return Err(status::NOT_SUPPORTED);
        }
        let bar1_base = super::bar1_identity_base(gpu);
        let id_bytes = super::bar1_identity_bytes(gpu);
        let (gsp_bar1_base, gsp_bar1_len) = crate::gsp_bringup::bar1_identity_window_locked(gpu);
        if gsp_bar1_base != 0
            && bar1_base == gsp_bar1_base
            && id_bytes == gsp_bar1_len
            && offset
                .checked_add(length)
                .is_none_or(|end| end > gsp_bar1_len)
        {
            return Err(status::NOT_SUPPORTED);
        }
        // `mmu::bar1_setup` maps aperture `base + v` to VRAM `v` for `v < identity_bytes`:
        // the identity window starts at `base` (the instance-block/mailbox area below it
        // is reserved) and ends at `base + identity_bytes` (on 256 MiB BAR1 boards, the
        // top 2 MiB of the PCI BAR is sparse). Check `[offset, offset + length)` against
        // `identity_bytes` when a runtime-managed identity window is active; guest/legacy/
        // uninitialized GSP paths have `identity_bytes == 0` and keep their existing checks
        // unchanged.
        let bar1_offset = nv_rs_core::mmu::bar1_setup::bar1_identity_offset_checked(
            offset,
            length,
            bar1_base,
            id_bytes,
        )
        .ok_or(status::INVALID_ADDRESS)?;
        if crate::gsp_route::bar1_doorbell(gpu)
            .is_some_and(|d| bar1_offset.checked_add(length).is_none_or(|end| end > d))
        {
            // The doorbell's slot of the window is not video memory.
            return Err(status::INVALID_ADDRESS);
        }
        Ok(bar1_offset)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        let _ = gpu;
        Ok(offset)
    }
}

/// [`OsMemory::map_video`], and the owner token of the device file that holds the record.
fn map_video_owned(gpu: u32, offset: u64, length: u64, descriptor: i32) -> Result<(u64, u64), NvStatus> {
    let mut address = 0u64;
    let mut owner = 0u64;
    let bar1_offset = bar1_window_offset(gpu, offset, length)?;
    // SAFETY: out pointers are live locals; node mutex is held. The C side refuses a
    // descriptor whose device node is not `gpu`.
    match unsafe {
        nv_rs_rmapi_os_map_video(gpu, bar1_offset, length, descriptor, &mut address, &mut owner)
    } {
        0 => Ok((address, owner)),
        error => Err(NvStatus(error)),
    }
}

/// [`OsMemory::map_video_scatter`], and the owner token of the device file.
fn map_video_scatter_owned(gpu: u32, extents: &[Extent], descriptor: i32) -> Result<(u64, u64), NvStatus> {
    let mut address = 0u64;
    let mut owner = 0u64;
    #[cfg(not(nv_rs_edu_guest))]
    if super::pascal_userd_bar1_active(gpu) || super::bar1_identity_unmapped(gpu) {
        // The dedicated root or failed runtime BAR1 setup has no framebuffer identity mapping.
        return Err(status::NOT_SUPPORTED);
    }
    #[cfg(not(nv_rs_edu_guest))]
    let bar1_base = super::bar1_identity_base(gpu);
    #[cfg(not(nv_rs_edu_guest))]
    {
        let id_bytes = super::bar1_identity_bytes(gpu);
        let (gsp_bar1_base, gsp_bar1_len) =
            crate::gsp_bringup::bar1_identity_window_locked(gpu);
        let use_gsp_window =
            gsp_bar1_base != 0 && bar1_base == gsp_bar1_base && id_bytes == gsp_bar1_len;
        let doorbell = crate::gsp_route::bar1_doorbell(gpu);
        for ext in extents {
            if ext.last < ext.base {
                return Err(status::INVALID_ARGUMENT);
            }
            let seg_len = (ext.last - ext.base)
                .checked_add(1)
                .ok_or(status::INVALID_ARGUMENT)?;
            if use_gsp_window
                && ext
                    .base
                    .checked_add(seg_len)
                    .is_none_or(|end| end > gsp_bar1_len)
            {
                return Err(status::NOT_SUPPORTED);
            }
            let bar1_offset = nv_rs_core::mmu::bar1_setup::bar1_identity_offset_checked(
                ext.base, seg_len, bar1_base, id_bytes,
            )
            .ok_or(status::INVALID_ADDRESS)?;
            let bar1_end = bar1_offset
                .checked_add(seg_len)
                .ok_or(status::INVALID_ADDRESS)?;
            if doorbell.is_some_and(|d| bar1_end > d) {
                // The doorbell's slot of the window is not video memory.
                return Err(status::INVALID_ADDRESS);
            }
        }
    }
    #[cfg(nv_rs_edu_guest)]
    let bar1_base = 0u64;
    // SAFETY: `extents` is a valid slice for the call duration; node mutex is held.
    match unsafe {
        nv_rs_rmapi_os_map_video_scatter(
            gpu,
            bar1_base,
            extents.as_ptr(),
            extents.len(),
            descriptor,
            &mut address,
            &mut owner,
        )
    } {
        0 => Ok((address, owner)),
        error => Err(NvStatus(error)),
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn map_video_dynamic_user(
    gpu: u32,
    pairs: &[(u64, u64)],
    read_only: bool,
    descriptor: i32,
) -> Result<(u64, u64), NvStatus> {
    let mut bar1_extents = AutoKernelVec::new();
    let cookie = super::bar1_dynamic_map(gpu, pairs, read_only, true, &mut bar1_extents.0)?;
    let mut address = 0u64;
    // SAFETY: `bar1_extents` is live for the call duration; caller holds the RM API node mutex.
    let rc = unsafe {
        nv_rs_rmapi_os_map_video_dyn(
            gpu,
            bar1_extents.0.as_slice().as_ptr(),
            bar1_extents.0.len(),
            read_only,
            cookie,
            descriptor,
            &mut address,
        )
    };
    if rc == 0 {
        Ok((address, cookie))
    } else {
        super::bar1_dynamic_unmap(gpu, cookie);
        Err(NvStatus(rc))
    }
}

impl OsMemory for KernelOs {
    fn gp104_ce_config(&mut self, gpu: u32) -> Option<u32> {
        let mut value = 0;
        unsafe { nv_rs_rmapi_gp104_ce_config(gpu, &mut value) }.then_some(value)
    }

    /// One zeroed kernel page per 4 KiB page. Big and huge granules and contiguous runs of
    /// more than one page are NOT_SUPPORTED; past the node's page budget NO_MEMORY (0x51).
    /// On x86 an allocation of cache type 1 (uncached) or 2 (write-combined) gets an uncached
    /// kernel mapping (`nv_rs_sysmem_make_uncached`) and user mappings of its type; elsewhere,
    /// or when that change fails and is undone, it stays cached.
    fn alloc_pages(
        &mut self,
        _gpu: u32,
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        _node: i32,
    ) -> Result<OsToken, NvStatus> {
        let mut token = 0u64;
        // SAFETY: the out pointer is a live local; the caller holds the node mutex.
        match unsafe { nv_rs_rmapi_os_alloc_pages(count, page, contiguous, cache, &mut token) } {
            0 => Ok(token),
            error => Err(NvStatus(error)),
        }
    }
    /// Drops the object's hold on the pages. A file that carries a mapping context of the
    /// allocation keeps the record, and user mappings keep their pages, until they go.
    fn free_pages(&mut self, _gpu: u32, pages: OsToken, _: u64, _: bool, _: u32) {
        // SAFETY: tokens are looked up, not dereferenced; node mutex held.
        unsafe { nv_rs_rmapi_os_free_pages(pages) }
    }
    /// One DMA-coherent range (`dma_alloc_coherent`), mapped to userspace with `dma_mmap_coherent`: GSP-RM's
    /// telemetry writes are visible to readers without a sync, bounce buffering included.
    fn alloc_shared_data(&mut self, gpu: u32, count: u64) -> Result<OsToken, NvStatus> {
        let (mut token, mut dma) = (0u64, 0u64);
        // SAFETY: the out pointers are live locals; the C side takes the registry's lock.
        match unsafe { nv_rs_rmapi_os_alloc_rusd(gpu, count, &mut token, &mut dma) } {
            0 => Ok(token),
            error => Err(NvStatus(error)),
        }
    }
    fn retain_shared_pages(&mut self, pages: OsToken) -> NvStatus {
        NvStatus(unsafe { nv_rs_rmapi_os_retain_pages(pages) })
    }
    fn release_shared_pages(&mut self, pages: OsToken) {
        unsafe { nv_rs_rmapi_os_release_retained(pages) }
    }
    /// The record leaves the allocation registry with its pages still allocated, so the module-exit drain
    /// (`nv_rs_alloc_reg_pop_any`) cannot free them either.
    fn abandon_pages(&mut self, _gpu: u32, pages: OsToken) {
        // SAFETY: tokens are looked up, not dereferenced; the C side takes the registry's lock.
        unsafe { nv_rs_rmapi_os_abandon_pages(pages) }
    }
    /// A kernel mapping of the whole allocation (the page's own address for one page,
    /// `vmap` for more).
    fn kernel_map(&mut self, _gpu: u32, pages: OsToken, size: u64) -> Result<(), NvStatus> {
        // SAFETY: as for `free_pages`.
        match unsafe { nv_rs_rmapi_os_kernel_map(pages, size) } {
            0 => Ok(()),
            error => Err(NvStatus(error)),
        }
    }
    fn kernel_unmap(&mut self, _gpu: u32, pages: OsToken) {
        // SAFETY: as for `free_pages`.
        unsafe { nv_rs_rmapi_os_kernel_unmap(pages) }
    }
    /// The address of the kernel mapping made by [`Self::kernel_map`] (`alloc->kernel` on
    /// the C side; `page_address` for one page, the `vmap` address for more).
    fn kernel_address(&mut self, pages: OsToken) -> Result<u64, NvStatus> {
        // SAFETY: as for `free_pages`.
        match unsafe { nv_rs_rmapi_os_kernel_address(pages) } {
            0 => Err(status::INVALID_STATE),
            address => Ok(address),
        }
    }
    /// As the original's open layer: the physical address of the page plus the offset.
    /// Nothing is mapped until the process calls mmap on the file of the mapping context.
    fn user_map(
        &mut self,
        pages: OsToken,
        page_index: u64,
        page_offset: u32,
        _size: u64,
        _protection: u32,
    ) -> Result<u64, NvStatus> {
        let mut address = 0u64;
        // SAFETY: the out pointer is a live local; node mutex held.
        match unsafe { nv_rs_rmapi_os_user_map(pages, page_index, page_offset, &mut address) } {
            0 => Ok(address),
            error => Err(NvStatus(error)),
        }
    }
    /// Nothing to undo on Linux (`nv_free_user_mapping` is empty).
    fn user_unmap(&mut self, _: OsToken, _: u64) {}
    fn match_offset(&mut self, pages: OsToken, address: u64) -> Option<u64> {
        let mut index = 0u64;
        // SAFETY: the out pointer is a live local; node mutex held.
        (unsafe { nv_rs_rmapi_os_match_offset(pages, address, &mut index) } == 0).then_some(index)
    }
    /// Stores the context in the control file the descriptor names, for its mmap handler.
    fn add_context(&mut self, context: &MappingContext) -> NvStatus {
        // SAFETY: plain values; node mutex held; the C side takes and drops its own
        // reference to the file.
        NvStatus(unsafe {
            nv_rs_rmapi_os_add_context(
                context.descriptor,
                context.protection,
                context.pages,
                context.page_index,
                context.caching,
            )
        })
    }
    /// The ioctl supplies the descriptor's pin before acquiring the node mutex.
    fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
        Err(status::INVALID_STATE)
    }
    fn unlock_user_pages(&mut self, pages: OsToken, _: u64, _: bool) {
        // SAFETY: the token is looked up, not dereferenced; the C helper takes nv_rs_rmapi_alloc_lock itself.
        unsafe { nv_rs_rmapi_os_unlock_user_pages(pages) }
    }
    fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn register_user_pages(
        &mut self,
        _gpu: u32,
        lock: OsToken,
        _pages: u64,
        _writable: bool,
    ) -> Result<OsToken, NvStatus> {
        Ok(lock)
    }
    fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
    /// Page-table reservations for RM-managed virtual ranges (`NV50_MEMORY_VIRTUAL`):
    /// page tables are backed lazily by the runtime MMU/engine layer.
    fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
        status::OK
    }
    /// Counts the request and touches nothing. The original writes 1 to BAR0 0x70000,
    /// 0x70010 and 0x70004 and polls each; that needs the GPU's register mapping.
    fn flush_gpu_cache(&mut self, _gpu: u32) {
        // SAFETY: no arguments; node mutex held.
        unsafe { nv_rs_rmapi_os_flush_gpu_cache() }
    }
    fn ctl_fd_owner(&self, fd: i32) -> Option<u64> {
        // SAFETY: node mutex held; C helper validates fd via fget/fput.
        let owner = unsafe { nv_rs_rmapi_os_ctl_fd_owner(fd) };
        (owner != 0).then_some(owner)
    }
    fn caller_ns_pid(&self, pid: u32) -> u32 {
        // SAFETY: plain value; the C helper looks the pid up under RCU.
        unsafe { nv_rs_rmapi_os_ns_pid(pid) }
    }
    fn acquire_cap(&mut self, minor: u32, fd: i32) -> Result<u64, NvStatus> {
        let mut token = 0u64;
        // SAFETY: `token` is a live local out-pointer; node mutex is held; C helper validates `fd`
        // via `fget` against `nv_rs_caps_fops` and retains a `struct file *` ref on `NV_OK`.
        match unsafe { nv_rs_rmapi_os_acquire_cap(minor, fd, &mut token) } {
            0 => Ok(token),
            err => Err(NvStatus(err)),
        }
    }
    fn release_cap(&mut self, token: u64) {
        if token != 0 {
            // SAFETY: `token` was returned by `nv_rs_rmapi_os_acquire_cap` and released at most once.
            unsafe { nv_rs_rmapi_os_release_cap(token) };
        }
    }
    /// BAR1 video-memory mapping (`0x40` video memory / USERD).
    fn map_video(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        descriptor: i32,
    ) -> Result<u64, NvStatus> {
        map_video_owned(gpu, offset, length, descriptor).map(|(address, _)| address)
    }
    fn map_video_with_cookie(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        read_only: bool,
        descriptor: i32,
    ) -> Result<(u64, u64, u64), NvStatus> {
        #[cfg(not(nv_rs_edu_guest))]
        if super::bar1_dynamic_active(gpu) {
            return map_video_dynamic_user(gpu, &[(offset, length)], read_only, descriptor)
                .map(|(address, cookie)| (address, cookie, 0));
        }
        let _ = read_only;
        // A static-window map: the file keeps the record, so the caller pins the memory.
        map_video_owned(gpu, offset, length, descriptor).map(|(address, owner)| (address, 0, owner))
    }
    /// A kernel CPU mapping of the BAR1 window for a kernel client (`nvidia-modeset`): the
    /// original's kernel `nv_map_memory` entry point ioremaps the aperture, where the user
    /// entry point attaches an mmap context to a device-node file.
    fn kernel_map_video(&mut self, gpu: u32, offset: u64, length: u64) -> Result<u64, NvStatus> {
        let mut address = 0u64;
        let bar1_offset = bar1_window_offset(gpu, offset, length)?;
        // SAFETY: out pointer is a live local; node mutex is held.
        match unsafe { nv_rs_rmapi_os_kernel_map_video(gpu, bar1_offset, length, &mut address) } {
            0 => Ok(address),
            error => Err(NvStatus(error)),
        }
    }
    fn kernel_map_video_with_cookie(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        read_only: bool,
    ) -> Result<(u64, u64), NvStatus> {
        #[cfg(not(nv_rs_edu_guest))]
        if super::bar1_dynamic_active(gpu) {
            let (bar1_offset, cookie) =
                super::bar1_dynamic_map_contiguous(gpu, offset, length, read_only)?;
            let mut address = 0u64;
            match unsafe { nv_rs_rmapi_os_kernel_map_video(gpu, bar1_offset, length, &mut address) }
            {
                0 => return Ok((address, cookie)),
                error => {
                    super::bar1_dynamic_unmap(gpu, cookie);
                    return Err(NvStatus(error));
                }
            }
        }
        let _ = read_only;
        self.kernel_map_video(gpu, offset, length)
            .map(|addr| (addr, 0))
    }
    /// BAR1 scatter-gather video-memory mapping (`scatter_id != 0`).
    fn map_video_scatter(
        &mut self,
        gpu: u32,
        extents: &[Extent],
        descriptor: i32,
    ) -> Result<u64, NvStatus> {
        map_video_scatter_owned(gpu, extents, descriptor).map(|(address, _)| address)
    }
    fn map_video_scatter_with_cookie(
        &mut self,
        gpu: u32,
        extents: &[Extent],
        read_only: bool,
        descriptor: i32,
    ) -> Result<(u64, u64, u64), NvStatus> {
        #[cfg(not(nv_rs_edu_guest))]
        if super::bar1_dynamic_active(gpu) {
            let mut pairs = KernelVec::new();
            for ext in extents {
                if ext.last < ext.base {
                    pairs.clear_and_free();
                    return Err(status::INVALID_ARGUMENT);
                }
                let Some(seg_len) = (ext.last - ext.base).checked_add(1) else {
                    pairs.clear_and_free();
                    return Err(status::INVALID_ARGUMENT);
                };
                if pairs.push((ext.base, seg_len)).is_none() {
                    pairs.clear_and_free();
                    return Err(status::NO_MEMORY);
                }
            }
            let res = map_video_dynamic_user(gpu, pairs.as_slice(), read_only, descriptor);
            pairs.clear_and_free();
            return res.map(|(address, cookie)| (address, cookie, 0));
        }
        let _ = read_only;
        // A static-window map: the file keeps the record, so the caller pins the memory.
        map_video_scatter_owned(gpu, extents, descriptor).map(|(address, owner)| (address, 0, owner))
    }
    fn kernel_unmap_video(&mut self, _gpu: u32, address: u64) {
        // SAFETY: `address` was returned by `kernel_map_video` and is unmapped once.
        unsafe { nv_rs_rmapi_os_kernel_unmap_video(address) }
    }
    #[cfg(not(nv_rs_edu_guest))]
    fn map_pascal_userd(
        &mut self,
        gpu: u32,
        address: u64,
        length: u64,
        descriptor: i32,
        owner: u64,
        block: u32,
    ) -> Result<(u64, u64), NvStatus> {
        let offset = super::pascal_userd_offset(gpu, address, length, block)
            .ok_or(status::INVALID_ADDRESS)?;
        let mut address = 0;
        let mut cookie = 0;
        // The RM node mutex protects the engine and caller's owner token.
        match unsafe {
            nv_rs_rmapi_os_map_pascal_userd(
                gpu,
                offset,
                length,
                descriptor,
                owner,
                block,
                &mut address,
                &mut cookie,
            )
        } {
            0 => Ok((address, cookie)),
            error => Err(NvStatus(error)),
        }
    }

    #[cfg(not(nv_rs_edu_guest))]
    fn unmap_pascal_userd(&mut self, cookie: u64) {
        unsafe { nv_rs_rmapi_os_unmap_pascal_userd(cookie) };
    }
    fn unmap_video(&mut self, _: u32, _: u64) {}
    fn unmap_video_cookie(&mut self, gpu: u32, _address: u64, bar1_cookie: u64) {
        #[cfg(not(nv_rs_edu_guest))]
        if bar1_cookie != 0 {
            // Revoke user VMA and any unconsumed fd context synchronously BEFORE freeing
            // dynamic BAR1 PTEs/VA so no stale CPU VMA can alias a recycled BAR1 VA span.
            unsafe { nv_rs_rmapi_os_revoke_bar1_cookie(gpu, bar1_cookie) };
            super::bar1_dynamic_unmap(gpu, bar1_cookie);
        }
        #[cfg(nv_rs_edu_guest)]
        let _ = (gpu, bar1_cookie);
    }
    fn bar1_aperture_stats(&self, gpu: u32) -> Option<(u64, u64)> {
        #[cfg(not(nv_rs_edu_guest))]
        {
            super::bar1_dynamic_stats(gpu)
        }
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = gpu;
            None
        }
    }
    /// BAR0 register-window mapping (`0xc361` usermode doorbell, `0x90e6` PMC page).
    fn map_register(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        write_only: bool,
        descriptor: i32,
    ) -> Result<u64, NvStatus> {
        let mut address = 0u64;
        // SAFETY: out pointer is a live local; node mutex is held. The C side refuses a
        // descriptor whose device node is not `gpu`.
        match unsafe {
            nv_rs_rmapi_os_map_register(gpu, offset, length, write_only, descriptor, &mut address)
        } {
            0 => Ok(address),
            error => Err(NvStatus(error)),
        }
    }
    #[cfg(not(nv_rs_edu_guest))]
    fn map_doorbell(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        descriptor: i32,
    ) -> Result<u64, NvStatus> {
        let base = crate::gsp_route::bar1_doorbell(gpu).ok_or(status::NOT_SUPPORTED)?;
        let mut address = 0u64;
        // SAFETY: as in `map_register`.
        match unsafe {
            nv_rs_rmapi_os_map_doorbell(gpu, base + offset, length, descriptor, &mut address)
        } {
            0 => Ok(address),
            error => Err(NvStatus(error)),
        }
    }
    fn unmap_register(&mut self, _: u32, _: u64) {}
    fn kernel_write_retries_busy(&self) -> bool {
        true
    }
    fn kernel_write(&mut self, gpu: u32, pages: OsToken, offset: u64, bytes: &[u8]) -> NvStatus {
        alloc_locked_kernel_write(gpu, pages, offset, bytes)
    }
    fn kernel_read(&mut self, gpu: u32, pages: OsToken, offset: u64, bytes: &mut [u8]) -> NvStatus {
        alloc_locked_kernel_read(gpu, pages, offset, bytes)
    }
    fn check_atomic_backing(
        &self,
        gpu: u32,
        pages: OsToken,
        offset: u64,
        len: u64,
    ) -> Result<(), NvStatus> {
        // SAFETY: C bridge validates token and byte range under `nv_rs_rmapi_alloc_lock`.
        match unsafe { nv_rs_rmapi_os_mem_check_atomic(gpu, pages, offset, len) } {
            0 => Ok(()),
            error => Err(NvStatus(error)),
        }
    }
    fn pin_atomic_backing(
        &mut self,
        gpu: u32,
        pages: OsToken,
        offset: u64,
        len: u64,
    ) -> Result<(), NvStatus> {
        // SAFETY: C bridge validates token and byte range and increments pin count under lock.
        match unsafe { nv_rs_rmapi_os_mem_pin_atomic(gpu, pages, offset, len) } {
            0 => Ok(()),
            error => Err(NvStatus(error)),
        }
    }
    fn unpin_atomic_backing(&mut self, _gpu: u32, pages: OsToken) {
        alloc_locked_unpin_atomic(pages);
    }
    fn kernel_cmpxchg_u64(
        &mut self,
        gpu: u32,
        pages: OsToken,
        offset: u64,
        expected: u64,
        desired: u64,
    ) -> Result<u64, NvStatus> {
        let mut prev = 0u64;
        // SAFETY: `prev` is a live local; caller holds the node mutex.
        match unsafe {
            nv_rs_rmapi_os_kernel_cmpxchg_u64(gpu, pages, offset, expected, desired, &mut prev)
        } {
            0 => Ok(prev),
            error => Err(NvStatus(error)),
        }
    }
    fn kernel_cmpxchg_u32(
        &mut self,
        gpu: u32,
        pages: OsToken,
        offset: u64,
        expected: u32,
        desired: u32,
    ) -> Result<u32, NvStatus> {
        let mut prev = 0u32;
        // SAFETY: `prev` is a live local; caller holds the node mutex.
        match unsafe {
            nv_rs_rmapi_os_kernel_cmpxchg_u32(gpu, pages, offset, expected, desired, &mut prev)
        } {
            0 => Ok(prev),
            error => Err(NvStatus(error)),
        }
    }
    fn read_kernel_callback_ex(&self, addr: u64) -> Option<(u64, u64)> {
        read_kernel_callback_ex_ptr(addr)
    }
    fn kernel_map_va(
        &mut self,
        _gpu: u32,
        pages: OsToken,
        offset: u64,
        length: u64,
    ) -> Result<u64, NvStatus> {
        let mut address = 0u64;
        match unsafe { nv_rs_rmapi_os_kernel_map_va(pages, offset, length, &mut address) } {
            0 => Ok(address),
            error => Err(NvStatus(error)),
        }
    }
    fn kernel_video_phys(&mut self, gpu: u32, offset: u64, length: u64) -> Result<u64, NvStatus> {
        let mut phys = 0u64;
        // Same identity-window rule as kernel_map_video.
        let bar1_offset = bar1_window_offset(gpu, offset, length)?;
        match unsafe { nv_rs_rmapi_os_kernel_video_phys(gpu, bar1_offset, length, &mut phys) } {
            0 => Ok(phys),
            error => Err(NvStatus(error)),
        }
    }
    fn kernel_video_phys_with_cookie(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        read_only: bool,
    ) -> Result<(u64, u64), NvStatus> {
        #[cfg(not(nv_rs_edu_guest))]
        if super::bar1_dynamic_active(gpu) {
            let (bar1_offset, cookie) =
                super::bar1_dynamic_map_contiguous(gpu, offset, length, read_only)?;
            let mut phys = 0u64;
            match unsafe {
                nv_rs_rmapi_os_kernel_video_phys(gpu, bar1_offset, length, &mut phys)
            } {
                0 => return Ok((phys, cookie)),
                error => {
                    super::bar1_dynamic_unmap(gpu, cookie);
                    return Err(NvStatus(error));
                }
            }
        }
        let _ = read_only;
        self.kernel_video_phys(gpu, offset, length)
            .map(|phys| (phys, 0))
    }
    fn kernel_read_u64(&self, pages: OsToken, offset: u64) -> Option<u64> {
        let mut val = 0u64;
        if unsafe { nv_rs_rmapi_os_kernel_read_u64(pages, offset, &mut val) } == 0 {
            Some(val)
        } else {
            None
        }
    }
    fn kernel_read_u64_status(
        &mut self,
        gpu: u32,
        pages: OsToken,
        offset: u64,
    ) -> Result<u64, NvStatus> {
        let mut val = 0u64;
        // SAFETY: `val` is a live local; caller holds the node mutex.
        match unsafe { nv_rs_rmapi_os_kernel_read_u64_status(gpu, pages, offset, &mut val) } {
            0 => Ok(val),
            error => Err(NvStatus(error)),
        }
    }
    fn kernel_read_u32_status(
        &mut self,
        gpu: u32,
        pages: OsToken,
        offset: u64,
    ) -> Result<u32, NvStatus> {
        let mut val = 0u32;
        // SAFETY: `val` is a live local; caller holds the node mutex.
        match unsafe { nv_rs_rmapi_os_kernel_read_u32_status(gpu, pages, offset, &mut val) } {
            0 => Ok(val),
            error => Err(NvStatus(error)),
        }
    }
    fn kernel_map_register(&mut self, gpu: u32, offset: u64, length: u64) -> Result<u64, NvStatus> {
        let mut address = 0u64;
        match unsafe { nv_rs_rmapi_os_kernel_map_register(gpu, offset, length, &mut address) } {
            0 => Ok(address),
            error => Err(NvStatus(error)),
        }
    }
    fn kernel_unmap_io(&mut self, address: u64) {
        unsafe { nv_rs_rmapi_os_kernel_unmap_io(address) }
    }
    fn cancel_kernel_event(&mut self, gpu: u32, client: u32, handle: u32) {
        #[cfg(not(nv_rs_edu_guest))]
        crate::gsp_route::cancel_kernel_event(gpu, client, handle);
        #[cfg(nv_rs_edu_guest)]
        {
            let _ = (gpu, client, handle);
        }
    }
    fn page_dma(&mut self, gpu: u32, pages: OsToken, page_index: u64) -> Result<u64, NvStatus> {
        let mut dma = 0u64;
        // SAFETY: the out pointer is a live local; the caller holds the node mutex.
        match unsafe { nv_rs_rmapi_os_page_dma(gpu, pages, page_index, &mut dma) } {
            0 => Ok(dma),
            error => Err(NvStatus(error)),
        }
    }
    fn post_os_event_file(&mut self, file: u64) {
        if file != 0 {
            // SAFETY: caller holds `nv_rs_rmapi_lock` so `file` remains valid.
            unsafe { nv_rs_rmapi_file_post(file) };
        }
    }
}

// ---------------------------------------------------------------------------
// Issue #142 Phase 1: Rust-owned allocation/refcount/budget registry
// (replaces manual `list_head`, `alloc->users`, `alloc->freed`, and page
// budget globals in `kernel-open/nvidia/rmapi_node.c`).
//
// All entry points below are serialized by `nv_rs_rmapi_alloc_lock` in C.
// ---------------------------------------------------------------------------

static mut ALLOC_LEDGER: AllocLedger = AllocLedger::new();
static mut ALLOC_SLOTS: KernelVec<Option<AllocRecord>> = KernelVec::new();

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_can_admit(
    count: u64,
    user_pinned: bool,
    pool_reuse: bool,
    pool_pages: u64,
    total_max: u64,
    mem_max: u64,
) -> bool {
    let ledger = unsafe { &*ptr::addr_of!(ALLOC_LEDGER) };
    ledger.can_admit(count, user_pinned, pool_reuse, pool_pages, total_max, mem_max)
}

/// Admits `count` pages and keeps them reserved until `nv_rs_alloc_reg_insert` takes the reservation over or
/// `nv_rs_alloc_reg_unreserve` returns it; `nv_rs_alloc_reg_can_admit` only reads the budget.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_reserve(
    count: u64,
    user_pinned: bool,
    pool_reuse: bool,
    pool_pages: u64,
    total_max: u64,
    mem_max: u64,
) -> bool {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    ledger.reserve(count, user_pinned, pool_reuse, pool_pages, total_max, mem_max)
}

/// Admits the encoded addresses of a record's first per-device DMA map beside the record whose admission is being
/// prepared (`AllocLedger::reserve_map`): they are reserved until `nv_rs_alloc_reg_insert` takes them over or
/// `nv_rs_alloc_reg_unreserve_map` returns them, so a record admitted up to a ceiling can still be mapped.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_reserve_map(
    pages: u64,
    user_pinned: bool,
    pool_pages: u64,
    total_max: u64,
    mem_max: u64,
) -> bool {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    ledger.reserve_map(pages, user_pinned, pool_pages, total_max, mem_max)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_unreserve_map(pages: u64, user_pinned: bool) {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    ledger.unreserve_map(pages, user_pinned);
}

/// Pages left the page pool (`nv_rs_sysmem_pool_pop_pages`, `nv_rs_rmapi_trim_page_pools`): the claim a driver
/// reservation had on them ends.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_pool_popped(pages: u64) {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    ledger.pool_popped(pages);
}

/// Returns an admission whose pages were never registered. Per-pool claim credit is retired
/// explicitly by C via `nv_rs_alloc_reg_pool_popped`, so `unreserve` leaves `pool_claim` intact
/// to avoid double-debiting another pool's in-flight claim.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_unreserve(count: u64, user_pinned: bool) {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    ledger.unreserve_with_claim(count, user_pinned, 0);
}

/// Pool pages currently claimed by in-flight driver reservations in the aggregate ledger.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_pool_claim() -> u64 {
    let ledger = unsafe { &*ptr::addr_of!(ALLOC_LEDGER) };
    ledger.pool_claim()
}

/// Pages admitted and reserved whose record does not exist yet (0 while the driver is idle).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_reserved_pages() -> u64 {
    let ledger = unsafe { &*ptr::addr_of!(ALLOC_LEDGER) };
    ledger.reserved_pages()
}

/// The pool size the driver should trim to before retrying a failed admission, or `false` when no trim can help
/// (`AllocLedger::pool_trim_target`). Called with `nv_rs_rmapi_alloc_lock` held: the target is a function of the
/// ledger state and the current pool, which the caller read under the same lock. `*out_target` is set only when the
/// function returns `true`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_pool_trim_target(
    count: u64,
    map_pages: u64,
    pool_pages: u64,
    total_max: u64,
    mem_max: u64,
    out_target: *mut u64,
) -> bool {
    let ledger = unsafe { &*ptr::addr_of!(ALLOC_LEDGER) };
    let Some(target) = ledger.pool_trim_target(count, map_pages, pool_pages, total_max, mem_max) else {
        return false;
    };
    if !out_target.is_null() {
        unsafe { *out_target = target };
    }
    true
}

/// Plans pool trimming before retrying a failed fresh charge of `pages` (which cannot reuse
/// pooled pages), returning `true` when the charge can fit (setting `*out_target = pool_pages`
/// when it already fits after concurrent reclaim, or `*out_target < pool_pages` when trimming to
/// that size is needed) and `false` only when even an empty pool cannot admit `pages`.
/// Called with `nv_rs_rmapi_alloc_lock` held.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_pool_trim_target_fresh(
    pages: u64,
    user_pinned: bool,
    pool_pages: u64,
    total_max: u64,
    mem_max: u64,
    out_target: *mut u64,
) -> bool {
    let ledger = unsafe { &*ptr::addr_of!(ALLOC_LEDGER) };
    let target = match ledger.fresh_trim_plan(pages, user_pinned, pool_pages, total_max, mem_max) {
        FreshTrimPlan::CannotFit => return false,
        FreshTrimPlan::AlreadyFits => pool_pages,
        FreshTrimPlan::TrimTo(t) => t,
    };
    if !out_target.is_null() {
        unsafe { *out_target = target };
    }
    true
}

/// Admits and charges `pages` that no record carries: a shared-file extent's pages, a record's per-device DMA map.
/// `nv_rs_alloc_reg_uncharge_extra` returns them when what they paid for goes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_charge_extra(
    pages: u64,
    user_pinned: bool,
    pool_pages: u64,
    total_max: u64,
    mem_max: u64,
) -> bool {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    if !ledger.admits_fresh(pages, user_pinned, pool_pages, total_max, mem_max) {
        return false;
    }
    ledger.charge_detached(pages, user_pinned);
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_uncharge_extra(pages: u64, user_pinned: bool) {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    ledger.uncharge_detached(pages, user_pinned);
}

/// Drops the charge a removed record handed back (`nv_rs_alloc_reg_put_ptr`, `nv_rs_alloc_reg_mark_freed_and_put`,
/// `nv_rs_alloc_reg_pop_any`) once its pages are pooled or freed (`AllocLedger::release_charge`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_release_charge(charge: u64, user_pinned: bool) {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    ledger.release_charge(charge, user_pinned);
}

/// Charges `pages` for the arrays of the per-device DMA map of the record at `alloc_ptr`: the record's own map
/// reservation first, a fresh admission for the rest, or nothing at all when that does not fit
/// (`AllocLedger::charge_map`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_charge_map(
    token: u64,
    pages: u64,
    user_pinned: bool,
    pool_pages: u64,
    total_max: u64,
    mem_max: u64,
    out_taken: *mut u64,
) -> bool {
    if token == 0 {
        return false;
    }
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    let Some(taken) = ledger.charge_map(
        slots.as_mut_slice(),
        token,
        pages,
        user_pinned,
        pool_pages,
        total_max,
        mem_max,
    ) else {
        return false;
    };
    if !out_taken.is_null() {
        unsafe { *out_taken = taken };
    }
    true
}

/// Returns the fresh page count `nv_rs_alloc_reg_charge_map` needs beyond the record's own
/// remaining map reservation (0 when `token` is absent/stale or `pages == 0`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_map_fresh_need(token: u64, pages: u64) -> u64 {
    if token == 0 || pages == 0 {
        return 0;
    }
    let ledger = unsafe { &*ptr::addr_of!(ALLOC_LEDGER) };
    let slots = unsafe { &*ptr::addr_of!(ALLOC_SLOTS) };
    ledger.map_fresh_need(slots.as_slice(), token, pages)
}

/// Gives back a map charge that never reached a map: what the record named by `token` had reserved for it returns
/// to its reservation, or to the budget when the record is gone (`AllocLedger::return_map_charge`). A token, not the
/// record's address: the map outlives the critical section that created it, and its record's address can be taken by
/// another record before the map is destroyed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_return_map_charge(
    token: u64,
    pages: u64,
    user_pinned: bool,
) {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    ledger.return_map_charge(slots.as_mut_slice(), token, pages, user_pinned);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_charge_shared(
    pages: u64,
    pool_pages: u64,
    total_max: u64,
    mem_max: u64,
) -> bool {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    ledger.charge_shared(pages, pool_pages, total_max, mem_max)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_uncharge_shared(pages: u64) {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    ledger.uncharge_shared(pages);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_insert(
    alloc_ptr: *mut c_void,
    count: u64,
    charge: u64,
    map_charge: u64,
    user_pinned: bool,
    out_token: *mut u64,
) -> bool {
    if alloc_ptr.is_null() || out_token.is_null() {
        return false;
    }
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    if let Some(tok) = ledger.insert_with_claim(
        slots.as_mut_slice(),
        alloc_ptr as usize,
        count,
        charge,
        map_charge,
        user_pinned,
        0,
    ) {
        unsafe { *out_token = tok };
        return true;
    }
    if slots.push(None).is_none() {
        return false;
    }
    if let Some(tok) = ledger.insert_with_claim(
        slots.as_mut_slice(),
        alloc_ptr as usize,
        count,
        charge,
        map_charge,
        user_pinned,
        0,
    ) {
        unsafe { *out_token = tok };
        return true;
    }
    false
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_find(token: u64) -> *mut c_void {
    let ledger = unsafe { &*ptr::addr_of!(ALLOC_LEDGER) };
    let slots = unsafe { &*ptr::addr_of!(ALLOC_SLOTS) };
    ledger.find_live(slots.as_slice(), token) as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_retain(token: u64) -> *mut c_void {
    let ledger = unsafe { &*ptr::addr_of!(ALLOC_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    ledger.retain_live(slots.as_mut_slice(), token) as *mut c_void
}

/// Retains an allocation by `token` whether or not its RM object has already marked it `freed`
/// (`AllocLedger::retain_any`); dropped with `nv_rs_alloc_reg_put_ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_retain_any(token: u64) -> *mut c_void {
    let ledger = unsafe { &*ptr::addr_of!(ALLOC_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    ledger.retain_any(slots.as_mut_slice(), token) as *mut c_void
}

/// A use of the allocation at `alloc_ptr`, freed by its RM object or not, for the pinned range (class 0x71) that was
/// pinned through a user mapping of it (`AllocLedger::retain_ptr`); dropped with `nv_rs_alloc_reg_put_ptr`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_retain_ptr(alloc_ptr: *mut c_void) -> bool {
    let ledger = unsafe { &*ptr::addr_of!(ALLOC_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    ledger.retain_ptr(slots.as_mut_slice(), alloc_ptr as usize)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_mark_freed_and_put(
    token: u64,
    out_ptr: *mut *mut c_void,
    out_charge: *mut u64,
) -> bool {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    let res = ledger.mark_freed_and_put(slots.as_mut_slice(), token);
    if !out_ptr.is_null() {
        unsafe { *out_ptr = res.ptr as *mut c_void };
    }
    if !out_charge.is_null() {
        unsafe { *out_charge = res.charge };
    }
    res.destroy
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_put_token(
    token: u64,
    out_ptr: *mut *mut c_void,
    out_charge: *mut u64,
) -> bool {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    let res = ledger.put_token(slots.as_mut_slice(), token);
    if !out_ptr.is_null() {
        unsafe { *out_ptr = res.ptr as *mut c_void };
    }
    if !out_charge.is_null() {
        unsafe { *out_charge = res.charge };
    }
    res.destroy
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_put_ptr(
    alloc_ptr: *mut c_void,
    out_charge: *mut u64,
) -> bool {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    match ledger.put_ptr(slots.as_mut_slice(), alloc_ptr as usize) {
        Some(charge) => {
            if !out_charge.is_null() {
                unsafe { *out_charge = charge };
            }
            true
        }
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_for_each(
    cb: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    ctx: *mut c_void,
) {
    let Some(cb) = cb else {
        return;
    };
    let slots = unsafe { &*ptr::addr_of!(ALLOC_SLOTS) };
    for rec in slots.iter().flatten() {
        unsafe { cb(rec.ptr as *mut c_void, ctx) };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_total_pages() -> u64 {
    let ledger = unsafe { &*ptr::addr_of!(ALLOC_LEDGER) };
    ledger.total_pages()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_pop_any(out_charge: *mut u64) -> *mut c_void {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    match ledger.pop_any(slots.as_mut_slice()) {
        Some((ptr, charge)) => {
            if !out_charge.is_null() {
                unsafe { *out_charge = charge };
            }
            ptr as *mut c_void
        }
        None => core::ptr::null_mut(),
    }
}

/// Forgets the record of `token` with its pages still allocated (`AllocLedger::abandon`); the caller holds
/// `nv_rs_rmapi_alloc_lock`. The record's C pointer when a record went, else null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_abandon(token: u64) -> *mut c_void {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(ALLOC_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    ledger.abandon(slots.as_mut_slice(), token) as *mut c_void
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_alloc_reg_release_storage() {
    let slots = unsafe { &mut *ptr::addr_of_mut!(ALLOC_SLOTS) };
    slots.clear_and_free();
    let dma_slots = unsafe { &mut *ptr::addr_of_mut!(DMA_MAP_SLOTS) };
    dma_slots.clear_and_free();
    unsafe {
        DMA_MAP_COUNT = 0;
        DMA_MAP_NEEDS_SYNC_COUNT = 0;
    }
    let file_maps = unsafe { &mut *ptr::addr_of_mut!(FILE_MAP_SLOTS) };
    file_maps.clear_and_free();
}

static mut DMA_MAP_SLOTS: KernelVec<Option<DmaMapRecord>> = KernelVec::new();
static mut DMA_MAP_COUNT: usize = 0;
static mut DMA_MAP_NEEDS_SYNC_COUNT: usize = 0;
static mut FILE_MAP_SLOTS: KernelVec<Option<FileMappingRecord>> = KernelVec::new();
static mut GPU_SLOTS: GpuSlotLedger = GpuSlotLedger::new();

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_find(
    alloc_ptr: *mut c_void,
    gpu_id: u32,
    dev_ptr: *mut c_void,
) -> *mut c_void {
    let slots = unsafe { &*ptr::addr_of!(DMA_MAP_SLOTS) };
    DmaMapLedger::find(
        slots.as_slice(),
        alloc_ptr as usize,
        gpu_id,
        dev_ptr as usize,
    ) as *mut c_void
}

/// Doubles the DMA-map table (64 slots at least) and moves its records. `false` without memory.
fn dma_map_grow(slots: &mut KernelVec<Option<DmaMapRecord>>) -> bool {
    let want = slots.len().saturating_mul(2).max(64);
    let mut next = KernelVec::new();
    while next.len() < want {
        if next.push(None).is_none() {
            next.clear_and_free();
            return false;
        }
    }
    if !DmaMapLedger::rehash(slots.as_slice(), next.as_mut_slice()) {
        next.clear_and_free();
        return false;
    }
    slots.clear_and_free();
    *slots = next;
    true
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_can_admit(
    alloc_ptr: *mut c_void,
    exclude_dm: *mut c_void,
    needs_sync: bool,
) -> bool {
    let slots = unsafe { &*ptr::addr_of!(DMA_MAP_SLOTS) };
    DmaMapLedger::can_admit(
        slots.as_slice(),
        alloc_ptr as usize,
        exclude_dm as usize,
        needs_sync,
    )
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_insert(
    alloc_ptr: *mut c_void,
    gpu_id: u32,
    dev_ptr: *mut c_void,
    dm_ptr: *mut c_void,
    needs_sync: bool,
) -> u32 {
    use nv_rs_core::rmapi::alloc_registry::DmaMapInsertError;
    use nv_rs_core::rmapi::status;

    if alloc_ptr.is_null() || dev_ptr.is_null() || dm_ptr.is_null() {
        return status::NO_MEMORY.0;
    }
    let slots = unsafe { &mut *ptr::addr_of_mut!(DMA_MAP_SLOTS) };
    let count = unsafe { &mut *ptr::addr_of_mut!(DMA_MAP_COUNT) };
    // Keep the table at most half full; if it cannot grow, a free slot is still used.
    if (*count + 1) * 2 > slots.len() {
        let _ = dma_map_grow(slots);
    }
    match DmaMapLedger::insert_with_sync(
        slots.as_mut_slice(),
        alloc_ptr as usize,
        gpu_id,
        dev_ptr as usize,
        dm_ptr as usize,
        needs_sync,
    ) {
        Ok(()) => {
            *count += 1;
            if needs_sync {
                unsafe { DMA_MAP_NEEDS_SYNC_COUNT += 1 };
            }
            0
        }
        Err(DmaMapInsertError::Conflict) => status::NOT_SUPPORTED.0,
        Err(
            DmaMapInsertError::Invalid | DmaMapInsertError::Duplicate | DmaMapInsertError::Full,
        ) => status::NO_MEMORY.0,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_mark_needs_sync(
    alloc_ptr: *mut c_void,
    gpu_id: u32,
    dev_ptr: *mut c_void,
) -> bool {
    let slots = unsafe { &mut *ptr::addr_of_mut!(DMA_MAP_SLOTS) };
    match DmaMapLedger::mark_needs_sync_checked(
        slots.as_mut_slice(),
        alloc_ptr as usize,
        gpu_id,
        dev_ptr as usize,
    ) {
        Some(true) => {
            unsafe { DMA_MAP_NEEDS_SYNC_COUNT += 1 };
            true
        }
        Some(false) => true,
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_clear_needs_sync(
    alloc_ptr: *mut c_void,
    gpu_id: u32,
    dev_ptr: *mut c_void,
) -> bool {
    let slots = unsafe { &mut *ptr::addr_of_mut!(DMA_MAP_SLOTS) };
    match DmaMapLedger::clear_needs_sync_checked(
        slots.as_mut_slice(),
        alloc_ptr as usize,
        gpu_id,
        dev_ptr as usize,
    ) {
        Some(true) => {
            unsafe {
                DMA_MAP_NEEDS_SYNC_COUNT = DMA_MAP_NEEDS_SYNC_COUNT.saturating_sub(1);
            }
            true
        }
        Some(false) => true,
        None => false,
    }
}

/// O(1) check for whether any active DMA mapping in the registry requires explicit
/// synchronization (`needs_sync == true`). Used by `rmapi_node.c` to keep coherent
/// multi-GPU sharing O(1) while enforcing bounced exclusivity across physical-page aliases.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_has_any_needs_sync() -> bool {
    unsafe { DMA_MAP_NEEDS_SYNC_COUNT > 0 }
}

/// Returns the current table slot capacity for iterating active entries with
/// `nv_rs_dma_reg_entry_at` under `nv_rs_rmapi_alloc_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_slot_len() -> usize {
    let slots = unsafe { &*ptr::addr_of!(DMA_MAP_SLOTS) };
    slots.len()
}

/// Reads the occupied DMA-map entry at `idx`, returning `true` iff the slot is occupied.
/// Caller MUST hold `nv_rs_rmapi_alloc_lock`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_entry_at(
    idx: usize,
    out_alloc_ptr: *mut *mut c_void,
    out_dev_ptr: *mut *mut c_void,
    out_dm_ptr: *mut *mut c_void,
    out_needs_sync: *mut bool,
) -> bool {
    let slots = unsafe { &*ptr::addr_of!(DMA_MAP_SLOTS) };
    let Some(rec) = DmaMapLedger::entry_at(slots.as_slice(), idx) else {
        return false;
    };
    if !out_alloc_ptr.is_null() {
        unsafe { *out_alloc_ptr = rec.alloc_ptr as *mut c_void };
    }
    if !out_dev_ptr.is_null() {
        unsafe { *out_dev_ptr = rec.dev_ptr as *mut c_void };
    }
    if !out_dm_ptr.is_null() {
        unsafe { *out_dm_ptr = rec.dm_ptr as *mut c_void };
    }
    if !out_needs_sync.is_null() {
        unsafe { *out_needs_sync = rec.needs_sync };
    }
    true
}

/// Takes a record removed from the DMA map ledger off the live counters and returns its `dm_ptr`, or null when
/// nothing was removed.
fn retire_dma_record(rec: Option<DmaMapRecord>) -> *mut c_void {
    match rec {
        Some(rec) => {
            unsafe {
                DMA_MAP_COUNT -= 1;
                if rec.needs_sync {
                    DMA_MAP_NEEDS_SYNC_COUNT -= 1;
                }
            }
            rec.dm_ptr as *mut c_void
        }
        None => ptr::null_mut(),
    }
}

/// Removes the map registered for `(alloc_ptr, gpu_id, dev_ptr)`, for a map this call created and mapped no page.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_remove(
    alloc_ptr: *mut c_void,
    gpu_id: u32,
    dev_ptr: *mut c_void,
) -> *mut c_void {
    let slots = unsafe { &mut *ptr::addr_of_mut!(DMA_MAP_SLOTS) };
    retire_dma_record(DmaMapLedger::remove_record(
        slots.as_mut_slice(),
        alloc_ptr as usize,
        gpu_id,
        dev_ptr as usize,
    ))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_pop_for_alloc(alloc_ptr: *mut c_void) -> *mut c_void {
    let slots = unsafe { &mut *ptr::addr_of_mut!(DMA_MAP_SLOTS) };
    retire_dma_record(DmaMapLedger::pop_for_alloc_record(slots.as_mut_slice(), alloc_ptr as usize))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_pop_for_dev(dev_ptr: *mut c_void) -> *mut c_void {
    let slots = unsafe { &mut *ptr::addr_of_mut!(DMA_MAP_SLOTS) };
    retire_dma_record(DmaMapLedger::pop_for_dev_record(slots.as_mut_slice(), dev_ptr as usize))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_dma_reg_for_each_alloc(
    alloc_ptr: *mut c_void,
    cb: Option<unsafe extern "C" fn(*mut c_void, *mut c_void)>,
    ctx: *mut c_void,
) {
    let Some(cb) = cb else {
        return;
    };
    let slots = unsafe { &*ptr::addr_of!(DMA_MAP_SLOTS) };
    DmaMapLedger::for_each_for_alloc(slots.as_slice(), alloc_ptr as usize, |dm_ptr| unsafe {
        cb(dm_ptr as *mut c_void, ctx);
    });
}

fn insert_file_map(
    mut insert: impl FnMut(&mut [Option<FileMappingRecord>]) -> Result<(), bool>,
) -> i32 {
    let slots = unsafe { &mut *ptr::addr_of_mut!(FILE_MAP_SLOTS) };
    match insert(slots.as_mut_slice()) {
        Ok(()) => 0,
        Err(true) => 1,
        Err(false) => {
            if slots.push(None).is_none() {
                return -12;
            }
            match insert(slots.as_mut_slice()) {
                Ok(()) => 0,
                Err(true) => 1,
                Err(false) => -12,
            }
        }
    }
}

/// Inserts a system-memory file mapping context for `owner`.
/// Returns 0 on success, 1 if `owner` already has a mapping (`STATE_IN_USE`), or -12 on OOM.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_file_map_insert_alloc(
    owner: u64,
    alloc_ptr: *mut c_void,
    page_index: u64,
    protection: u32,
    caching: u32,
) -> i32 {
    insert_file_map(|slots| {
        FileMappingLedger::insert_alloc(
            slots,
            owner,
            alloc_ptr as usize,
            page_index,
            protection,
            caching,
        )
    })
}

/// Inserts a BAR0/BAR1 IO file mapping context for `owner`.
/// Returns 0 on success, 1 if `owner` already has a mapping (`STATE_IN_USE`), or -12 on OOM.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_file_map_insert_io(
    owner: u64,
    io_phys: u64,
    io_bytes: u64,
    protection: u32,
    caching: u32,
) -> i32 {
    insert_file_map(|slots| {
        FileMappingLedger::insert_io(slots, owner, io_phys, io_bytes, protection, caching)
    })
}

/// Inserts a scatter-gather BAR1 IO file mapping context for `owner`.
/// Returns 0 on success, 1 if `owner` already has a mapping (`STATE_IN_USE`), or -12 on OOM.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_file_map_insert_io_scatter(
    owner: u64,
    scatter_ptr: *mut c_void,
    io_bytes: u64,
    protection: u32,
    caching: u32,
) -> i32 {
    insert_file_map(|slots| {
        FileMappingLedger::insert_io_scatter(
            slots,
            owner,
            scatter_ptr as usize,
            io_bytes,
            protection,
            caching,
        )
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_file_map_get(owner: u64, out: *mut FileMappingRecord) -> bool {
    let slots = unsafe { &*ptr::addr_of!(FILE_MAP_SLOTS) };
    match FileMappingLedger::get(slots.as_slice(), owner) {
        Some(rec) => {
            if !out.is_null() {
                unsafe { *out = rec };
            }
            true
        }
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_file_map_take(owner: u64, out: *mut FileMappingRecord) -> bool {
    let slots = unsafe { &mut *ptr::addr_of_mut!(FILE_MAP_SLOTS) };
    match FileMappingLedger::remove(slots.as_mut_slice(), owner) {
        Some(rec) => {
            if !out.is_null() {
                unsafe { *out = rec };
            }
            true
        }
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_file_map_remove(owner: u64) -> *mut c_void {
    let slots = unsafe { &mut *ptr::addr_of_mut!(FILE_MAP_SLOTS) };
    match FileMappingLedger::remove(slots.as_mut_slice(), owner) {
        Some(rec) if !rec.is_io => rec.alloc_ptr as *mut c_void,
        _ => ptr::null_mut(),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_slot_activate(
    minor: u32,
    gpu_id: u32,
    bar0: u64,
    bar0_size: u64,
    bar1: u64,
    bar1_size: u64,
) -> u32 {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(GPU_SLOTS) };
    ledger
        .activate(minor as usize, gpu_id, bar0, bar0_size, bar1, bar1_size)
        .unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_slot_deactivate(minor: u32) -> u32 {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(GPU_SLOTS) };
    ledger.deactivate(minor as usize).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_slot_is_live_gen(minor: u32, generation: u32) -> bool {
    let ledger = unsafe { &*ptr::addr_of!(GPU_SLOTS) };
    ledger.is_live_gen(minor as usize, generation)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_slot_set_numa(minor: u32, status: i32) -> bool {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(GPU_SLOTS) };
    ledger.set_numa_status(minor as usize, status)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_slot_validate_bar0(
    minor: u32,
    generation: u32,
    offset: u64,
    length: u64,
    out_phys: *mut u64,
) -> bool {
    let ledger = unsafe { &*ptr::addr_of!(GPU_SLOTS) };
    match ledger.validate_bar0_map(minor as usize, generation, offset, length) {
        Some(phys) => {
            if !out_phys.is_null() {
                unsafe { *out_phys = phys };
            }
            true
        }
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_slot_validate_bar1(
    minor: u32,
    generation: u32,
    aligned_off: u64,
    aligned_len: u64,
    raw_off: u64,
    out_io_phys: *mut u64,
    out_user_addr: *mut u64,
) -> bool {
    let ledger = unsafe { &*ptr::addr_of!(GPU_SLOTS) };
    match ledger.validate_bar1_map(
        minor as usize,
        generation,
        aligned_off,
        aligned_len,
        raw_off,
    ) {
        Some((io_phys, user_addr)) => {
            if !out_io_phys.is_null() {
                unsafe { *out_io_phys = io_phys };
            }
            if !out_user_addr.is_null() {
                unsafe { *out_user_addr = user_addr };
            }
            true
        }
        None => false,
    }
}

// ---------------------------------------------------------------------------
// Issue #142 Phase 2/3: Rust-owned system-memory page pool (`SysmemPagePool`)
// and UVM CPU-to-DMA mapping registry (`UvmCpuDmaLedger`).
//
// `SYSMEM_POOL*` is serialized by `nv_rs_sysmem_pool_lock` in `rmapi_node.c`;
// `SYSMEM_POOL_LEN` provides a lock-free atomic snapshot for budget checks.
// `UVM_CPU_DMA_SLOTS` is serialized by `nv_rs_uvm_cpu_dma_lock` in `uvm_node.c`.
// ---------------------------------------------------------------------------

static mut SYSMEM_POOL: SysmemPagePool = SysmemPagePool::new();
static mut SYSMEM_POOL_SLOTS: KernelVec<usize> = KernelVec::new();
static SYSMEM_POOL_LEN: AtomicU64 = AtomicU64::new(0);

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_pool_len() -> u64 {
    SYSMEM_POOL_LEN.load(Ordering::Acquire)
}

/// Pushes a `struct page *` into the Rust-owned page pool.
/// Returns `true` if pooled, or `false` on OOM / null pointer (caller should `__free_page`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_pool_push(page: *mut c_void) -> bool {
    let page_addr = page as usize;
    if page_addr == 0 {
        return false;
    }
    let pool = unsafe { &mut *ptr::addr_of_mut!(SYSMEM_POOL) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(SYSMEM_POOL_SLOTS) };
    match pool.push(slots.as_mut_slice(), page_addr) {
        Ok(()) => {
            SYSMEM_POOL_LEN.store(pool.len() as u64, Ordering::Release);
            true
        }
        Err(false) => false,
        Err(true) => {
            let cur_cap = slots.len();
            let new_cap = if cur_cap == 0 {
                64
            } else {
                match cur_cap.checked_mul(2) {
                    Some(c) => c,
                    None => return false,
                }
            };
            let Some(mut grown) = KernelVec::<usize>::new_zeroed(new_cap) else {
                return false;
            };
            if !pool.repack(slots.as_slice(), grown.as_mut_slice()) {
                grown.clear_and_free();
                return false;
            }
            slots.clear_and_free();
            *slots = grown;
            if pool.push(slots.as_mut_slice(), page_addr).is_ok() {
                SYSMEM_POOL_LEN.store(pool.len() as u64, Ordering::Release);
                true
            } else {
                false
            }
        }
    }
}

/// Transfers up to `limit` hottest pages into caller-owned output storage.
/// The C caller holds the pool mutex and clears every returned page outside it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_pool_pop_batch(out: *mut *mut c_void, limit: u32) -> u32 {
    if out.is_null() || limit == 0 {
        return 0;
    }
    let pool = unsafe { &mut *ptr::addr_of_mut!(SYSMEM_POOL) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(SYSMEM_POOL_SLOTS) };
    let mut written = 0;
    let count = pool.pop_hot_batch(slots.as_mut_slice(), limit as usize, |page| {
        // SAFETY: caller supplies limit writable page-pointer slots.
        unsafe { out.add(written).write(page as *mut c_void) };
        written += 1;
    });
    SYSMEM_POOL_LEN.store(pool.len() as u64, Ordering::Release);
    count as u32
}

/// Evicts one coldest `struct page *` while pooled count exceeds `retain_pages`, or NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_pool_pop_for_trim(retain_pages: u64) -> *mut c_void {
    let pool = unsafe { &mut *ptr::addr_of_mut!(SYSMEM_POOL) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(SYSMEM_POOL_SLOTS) };
    let retain = usize::try_from(retain_pages).unwrap_or(usize::MAX);
    let page = pool
        .pop_cold_for_trim(slots.as_mut_slice(), retain)
        .unwrap_or(0);
    SYSMEM_POOL_LEN.store(pool.len() as u64, Ordering::Release);
    page as *mut c_void
}

/// Frees the backing storage of the Rust-owned sysmem page pool on node exit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_pool_release_storage() {
    let pool = unsafe { &mut *ptr::addr_of_mut!(SYSMEM_POOL) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(SYSMEM_POOL_SLOTS) };
    pool.reset();
    slots.clear_and_free();
    SYSMEM_POOL_LEN.store(0, Ordering::Release);
}

/// The `struct page *` array of one allocation in `rmapi_node.c`, whose kernel mapping
/// `nv_rs_rmapi_os_pages_uc` / `nv_rs_rmapi_os_pages_wb` change.
struct OsPages {
    pages: *mut c_void,
    count: u64,
}

impl SysmemPageAttrs for OsPages {
    fn set_uncached(&mut self) -> bool {
        // SAFETY: `pages` is the caller's array of `count` pages, which it owns for the call.
        unsafe { nv_rs_rmapi_os_pages_uc(self.pages, self.count) }
    }
    fn set_write_back(&mut self) -> bool {
        // SAFETY: as in `set_uncached`.
        unsafe { nv_rs_rmapi_os_pages_wb(self.pages, self.count) }
    }
}

/// Makes the kernel mapping of a new allocation that is not cached uncached
/// (`sysmem_make_uncached`): 0 uncached, 1 cached everywhere (a failed change was undone),
/// -1 the pages could not be restored and the caller leaks them.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_make_uncached(pages: *mut c_void, count: u64) -> i32 {
    match sysmem_make_uncached(&mut OsPages { pages, count }) {
        SysmemUncached::Uncached => 0,
        SysmemUncached::Cached => 1,
        SysmemUncached::Leak => -1,
    }
}

/// Before an allocation's pages go back to the pool or the page allocator
/// (`sysmem_may_release`): `false` when they must be leaked instead.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_sysmem_may_release(
    pages: *mut c_void,
    count: u64,
    kernel_uc: bool,
) -> bool {
    sysmem_may_release(kernel_uc, &mut OsPages { pages, count })
}

/// The bytes of the range `[start, end)` being pinned for class 0x71 inside the user area `[vm_start, vm_end)`
/// (`pinned_area_bytes`).
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pinned_area_bytes(start: u64, end: u64, vm_start: u64, vm_end: u64) -> u64 {
    pinned_area_bytes(start, end, vm_start, vm_end)
}

/// The cache type of a range pinned for class 0x71 from its length and the bytes of it inside uncached and
/// write-combined user mappings of this node's allocations (`PinnedRangeCache::of`): `NV_MEMORY_*` 0 cached,
/// 1 uncached, 2 write-combined; `u32::MAX` refused (NV_ERR_INVALID_ADDRESS).
#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_pinned_range_cache(
    range_bytes: u64,
    uncached_bytes: u64,
    write_combined_bytes: u64,
) -> u32 {
    PinnedRangeCache::of(range_bytes, uncached_bytes, write_combined_bytes)
        .memory_type()
        .unwrap_or(u32::MAX)
}

/// One user area of a range being pinned for class 0x71, which maps the allocation `owner` (`nv_rs_rmapi_pin_scan`):
/// adds it, and what a record pinned through it holds for it (`held[..held_count]`: `owner` itself, or the allocations
/// a pinned record holds), to the sorted sets `owners[..*owner_count]` and `sources[..*source_count]`, each with room
/// for `capacity` (`PinnedSources::add_area`), so the record holds each allocation once. `false`: the range would
/// exceed that room and is refused (NV_ERR_INSUFFICIENT_RESOURCES).
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nv_rs_pinned_sources_add(
    owners: *mut *mut c_void,
    owner_count: *mut u64,
    sources: *mut *mut c_void,
    source_count: *mut u64,
    capacity: u64,
    owner: *mut c_void,
    held: *const *mut c_void,
    held_count: u64,
) -> bool {
    if owners.is_null()
        || owner_count.is_null()
        || sources.is_null()
        || source_count.is_null()
        || (held.is_null() && held_count != 0)
    {
        return false;
    }
    let (Ok(capacity), Ok(held_count)) = (usize::try_from(capacity), usize::try_from(held_count))
    else {
        return false;
    };
    // SAFETY: the caller gives two arrays of `capacity` pointers (pointer-sized, as `usize` is), the counts it keeps
    // for them, and `held_count` pointers at `held`, all its own for the call; the sets and `held` do not overlap.
    let (owners, sources, held, owner_count, source_count) = unsafe {
        (
            core::slice::from_raw_parts_mut(owners.cast::<usize>(), capacity),
            core::slice::from_raw_parts_mut(sources.cast::<usize>(), capacity),
            if held_count == 0 {
                &[][..]
            } else {
                core::slice::from_raw_parts(held.cast::<usize>(), held_count)
            },
            &mut *owner_count,
            &mut *source_count,
        )
    };
    let (Ok(owners_now), Ok(sources_now)) = (
        usize::try_from(*owner_count),
        usize::try_from(*source_count),
    ) else {
        return false;
    };
    let Some(mut set) = PinnedSources::new(owners, owners_now, sources, sources_now) else {
        return false;
    };
    let added = set.add_area(owner as usize, held).is_ok();
    *owner_count = set.owner_count() as u64;
    *source_count = set.sources().len() as u64;
    added
}

static mut UVM_CPU_DMA_LEDGER: UvmCpuDmaLedger = UvmCpuDmaLedger::new();
static mut UVM_CPU_DMA_SLOTS: KernelVec<UvmCpuDmaSlot> = KernelVec::new();

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_dma_find(
    cpu_ptr: *mut c_void,
    gpu_id: u32,
    dma_out: *mut u64,
) -> bool {
    let ledger = unsafe { &*ptr::addr_of!(UVM_CPU_DMA_LEDGER) };
    let slots = unsafe { &*ptr::addr_of!(UVM_CPU_DMA_SLOTS) };
    match ledger.find(slots.as_slice(), cpu_ptr as usize, gpu_id) {
        Some(dma) => {
            if !dma_out.is_null() {
                unsafe { *dma_out = dma };
            }
            true
        }
        None => false,
    }
}

/// Inserts a UVM CPU-to-DMA mapping record in O(1) average time.
/// Returns:
/// - `0`: inserted
/// - `1`: `(cpu_ptr, gpu_id)` already mapped (`*existing_dma_out` populated)
/// - `-12` (`-ENOMEM`): backing slab allocation failed
/// - `-22` (`-EINVAL`): null pointer input
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_dma_insert(
    cpu_ptr: *mut c_void,
    page: *mut c_void,
    gpu_id: u32,
    dev: *mut c_void,
    dma: u64,
    existing_dma_out: *mut u64,
) -> i32 {
    if cpu_ptr.is_null() || page.is_null() || dev.is_null() {
        return -22;
    }
    let rec = UvmCpuDmaRecord {
        cpu_ptr: cpu_ptr as usize,
        page: page as usize,
        gpu_id,
        dev: dev as usize,
        dma,
    };
    let ledger = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_SLOTS) };
    match ledger.insert_reusing(slots.as_mut_slice(), rec) {
        Ok(()) => 0,
        Err(Some(existing)) => {
            if !existing_dma_out.is_null() {
                unsafe { *existing_dma_out = existing };
            }
            1
        }
        Err(None) => {
            if slots.len() >= (u32::MAX as usize) {
                return -12;
            }
            let Some(idx) = slots.push(UvmCpuDmaSlot::new_pending(rec)) else {
                return -12;
            };
            if ledger.link_appended(slots.as_mut_slice(), idx) {
                0
            } else {
                -12
            }
        }
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_dma_pop_cpu(
    cpu_ptr: *mut c_void,
    out: *mut UvmCpuDmaRecord,
) -> bool {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_SLOTS) };
    match ledger.pop_for_cpu(slots.as_mut_slice(), cpu_ptr as usize) {
        Some(rec) => {
            if !out.is_null() {
                unsafe { *out = rec };
            }
            true
        }
        None => false,
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_dma_detach_dev(dev: *mut c_void) -> u32 {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_SLOTS) };
    ledger.detach_for_dev(slots.as_mut_slice(), dev as usize)
}

/// Drain only the caller-owned detached chain under the existing UVM DMA mutex.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_dma_pop_detached_batch(
    head: *mut u32,
    out: *mut UvmCpuDmaRecord,
    capacity: u32,
) -> u32 {
    if head.is_null() || out.is_null() || capacity == 0 || capacity > 16 {
        return 0;
    }
    let ledger = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_SLOTS) };
    let mut cur = unsafe { *head };
    // SAFETY: the C caller supplies capacity initialized, exclusive records.
    let out = unsafe { core::slice::from_raw_parts_mut(out, capacity as usize) };
    let count = ledger.pop_detached_batch(slots.as_mut_slice(), &mut cur, out);
    unsafe { *head = cur };
    count as u32
}

/// Drain a bounded batch of initialized output records under the existing
/// UVM DMA mutex. No allocation or DMA unmapping occurs in this function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_dma_pop_batch(
    out: *mut UvmCpuDmaRecord,
    capacity: u32,
) -> u32 {
    if out.is_null() || capacity == 0 || capacity > 16 {
        return 0;
    }
    let ledger = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_SLOTS) };
    // SAFETY: the C caller supplies capacity initialized, exclusive records.
    let out = unsafe { core::slice::from_raw_parts_mut(out, capacity as usize) };
    ledger.pop_batch(slots.as_mut_slice(), out) as u32
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_uvm_dma_release_storage() {
    let ledger = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_LEDGER) };
    let slots = unsafe { &mut *ptr::addr_of_mut!(UVM_CPU_DMA_SLOTS) };
    ledger.reset();
    slots.clear_and_free();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_pool_trim_target_fresh_and_map_fresh_need_reclaim_path() {
        unsafe {
            assert_eq!(nv_rs_alloc_reg_total_pages(), 0);
            assert_eq!(nv_rs_alloc_reg_reserved_pages(), 0);

            assert!(nv_rs_alloc_reg_reserve(64, false, false, 0, 1000, 98));
            assert!(nv_rs_alloc_reg_reserve_map(2, false, 0, 1000, 98));
            let mut tok = 0u64;
            assert!(nv_rs_alloc_reg_insert(
                0x1000usize as *mut c_void,
                64,
                64,
                2,
                false,
                &mut tok
            ));
            let mut taken = 0u64;
            assert!(nv_rs_alloc_reg_charge_map(
                tok, 2, false, 0, 1000, 98, &mut taken
            ));
            assert_eq!(taken, 2);

            // Second-device DMA map blocked by 32 idle PAT pool pages at mem_max = 98.
            assert!(!nv_rs_alloc_reg_charge_map(
                tok, 2, false, 32, 1000, 98, &mut taken
            ));
            let need = nv_rs_alloc_reg_map_fresh_need(tok, 2);
            assert_eq!(need, 2);
            let mut target = u64::MAX;
            assert!(nv_rs_alloc_reg_pool_trim_target_fresh(
                need,
                false,
                32,
                1000,
                98,
                &mut target
            ));
            assert_eq!(target, 30);
            // After reclaiming the 32-page idle chunk, second-device DMA map succeeds.
            assert!(nv_rs_alloc_reg_charge_map(
                tok, 2, false, 0, 1000, 98, &mut taken
            ));
            assert_eq!(taken, 0);

            // User-pinned registration ignores mem_max and trims against total_max.
            assert!(nv_rs_alloc_reg_pool_trim_target_fresh(
                150,
                true,
                32,
                240,
                98,
                &mut target
            ));
            assert_eq!(target, 22);
            // Concurrent shrinker already reclaimed the pool -> AlreadyFits returns true with target == pool_pages.
            assert!(nv_rs_alloc_reg_pool_trim_target_fresh(
                150,
                true,
                0,
                240,
                98,
                &mut target
            ));
            assert_eq!(target, 0);
            // Exceeding total_max even with an empty pool -> CannotFit returns false.
            assert!(!nv_rs_alloc_reg_pool_trim_target_fresh(
                200,
                true,
                0,
                240,
                98,
                &mut target
            ));

            // Per-pool claim isolation through FFI: unreserve does not wipe sibling pool_claim.
            assert!(nv_rs_alloc_reg_reserve(16, false, true, 32, 1000, 200));
            assert_eq!(nv_rs_alloc_reg_pool_claim(), 16);
            assert!(nv_rs_alloc_reg_reserve(8, false, false, 32, 1000, 200));
            nv_rs_alloc_reg_unreserve(8, false);
            assert_eq!(nv_rs_alloc_reg_pool_claim(), 16);
            nv_rs_alloc_reg_pool_popped(16);
            nv_rs_alloc_reg_unreserve(16, false);
            assert_eq!(nv_rs_alloc_reg_pool_claim(), 0);

            // Clean up all charges and records.
            nv_rs_alloc_reg_uncharge_extra(2, false);
            nv_rs_alloc_reg_return_map_charge(tok, 2, false);
            let mut ptr_out: *mut c_void = core::ptr::null_mut();
            let mut charge = 0u64;
            assert!(nv_rs_alloc_reg_mark_freed_and_put(
                tok,
                &mut ptr_out,
                &mut charge
            ));
            nv_rs_alloc_reg_release_charge(charge, false);
            nv_rs_alloc_reg_release_storage();
            assert_eq!(nv_rs_alloc_reg_total_pages(), 0);
            assert_eq!(nv_rs_alloc_reg_reserved_pages(), 0);
        }
    }
}
