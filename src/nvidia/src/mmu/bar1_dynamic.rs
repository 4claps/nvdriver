//! Dynamic BAR1 Virtual-Address Aperture Allocator & Reuse Database (`580.178.04` parity).
//!
//! Matches NVIDIA `580.178.04` `kbusInitBar1_GM107` (`_nv039462rm`),
//! `kbusMapFbAperture_GM107` (`_nv039502rm` / `reusemappingdb`), and
//! `kbusUnmapFbAperture_GM107` (`_nv039630rm`) for GPUs whose PCI BAR1 aperture
//! is smaller than usable VRAM — notably Quadro GV100 (`10de:1dba`, 256 MiB BAR1 /
//! 32 GiB HBM2) and TITAN V (`10de:1d81`, 256 MiB BAR1 / 12 GiB HBM2).
//!
//! Key stock `580.178.04` invariants:
//! - VA range: `[0x8_0000, align_down(aperture - 0x1000, 64 KiB))`, reserving the
//!   bottom 512 KiB (`MAILBOX_BYTES`) for the GV100 PCIe P2P write mailbox and
//!   excluding the top 4 KiB page (`heap_limit = aperture - 0x1000`).
//! - `bBar1Force64KBMapping`: enabled whenever PCI BAR1 `<= 256 MiB`, forcing the
//!   maximum BAR1 mapping page size to 64 KiB so small/medium mappings do not
//!   consume 2 MiB VA slots or fragment a 256 MiB aperture.
//! - Minimum BAR1 VA reservation granularity is 64 KiB (`BAR1_VA_GRANULE`) so each
//!   active mapping owns disjoint 64 KiB PDE0 groups (`0..32`).
//! - Containment reuse & refcounting keyed by `(vram_phys, len, read_only)`: mapping
//!   an already-covered VRAM range with matching `read_only` reuses the existing BAR1
//!   VA span and increments `refcount` without touching hardware PTEs.
//! - Discontiguous fallback (`allow_discontig`): when the aperture is fragmented,
//!   splits the mapping across maximal 64 KiB-aligned free blocks (keeping all
//!   internal segment boundaries 4 KiB-page-aligned for contiguous `remap_pfn_range`
//!   with `pgprot_writecombine`).
//! - Exhaustion returns `NV_ERR_NO_MEMORY` (`0x51`) with full transactional rollback.

use crate::mmu::bar1_setup::{dual_entry_words, MAILBOX_BYTES};
use crate::mmu::bar2_setup::SPARSE_PTE;
use crate::mmu::v2_map::encode_v2_pte;
use crate::rmapi::slab::{DefaultAlloc, DynVec, RmAlloc};
use crate::rmapi::status;
use core::sync::atomic::{AtomicU64, Ordering};
use nv_rs_abi::NvStatus;

/// Cookie layout: bits `[63:32]` carry a globally unique non-zero allocator instance
/// generation (allocated once per [`DynamicBar1Allocator::init`] across all engine slots);
/// bits `[31:0]` carry a per-activation non-zero monotonic sequence number. Neither field
/// wraps: exhaustion fails closed with `NV_ERR_INSUFFICIENT_RESOURCES`.
const COOKIE_GEN_SHIFT: u32 = 32;
const COOKIE_GEN_MAX: u64 = u32::MAX as u64;
const COOKIE_SEQ_MASK: u64 = u32::MAX as u64;

/// Process/module-wide monotonic allocator instance counter so stale cookies held across clean
/// retirement and cross-slot GPU re-activation (e.g. surviving NVKMS entries) can never match a
/// successor engine slot's allocator.
static NEXT_ALLOC_GENERATION: AtomicU64 = AtomicU64::new(1);

fn alloc_global_generation() -> Result<u32, NvStatus> {
    let generation = NEXT_ALLOC_GENERATION
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
            (cur <= COOKIE_GEN_MAX).then_some(cur + 1)
        })
        .map_err(|_| status::INSUFFICIENT_RESOURCES)?;
    Ok(generation as u32)
}

/// Bottom VA bytes reserved for GV100 PCIe P2P write mailbox (`_nv039280rm`, 512 KiB).
pub const BAR1_MAILBOX_RESERVED: u64 = MAILBOX_BYTES;
/// Top guard excluded from BAR1 heap (`_nv039462rm`: `heap_limit = aperture - 0x1000`).
pub const BAR1_TOP_GUARD: u64 = 0x1000;
/// Threshold at or below which `bBar1Force64KBMapping` is enabled (`256 MiB`).
pub const BAR1_FORCE_64K_THRESHOLD: u64 = 0x1000_0000;
/// Minimum BAR1 VA reservation granularity (64 KiB = one PDE0 big-page group).
pub const BAR1_VA_GRANULE: u64 = 0x1_0000;
/// Standard MMU v2 page sizes supported in BAR1.
pub const BAR1_PAGE_4K: u64 = 0x1000;
pub const BAR1_PAGE_64K: u64 = 0x1_0000;
pub const BAR1_PAGE_2M: u64 = 0x20_0000;
/// MMU v2 sparse PDE/PTE word (`VOL=1, VALID=0`): reads return 0, writes drop silently.
pub const BAR1_SPARSE_ENTRY: u64 = SPARSE_PTE;

/// Returns `true` when `aperture_bytes` cannot cover the full client VRAM window
/// `[0, video_last]` with `bar1_bringup`'s static 2 MiB huge-page 1:1 identity map
/// (`aperture - 4 MiB`, aligned down to 2 MiB), requiring dynamic BAR1 VA management
/// (e.g. Quadro GV100 256 MiB BAR1 / 32 GiB VRAM, TITAN V 256 MiB / 12 GiB).
#[inline]
pub const fn should_use_dynamic_bar1(aperture_bytes: u64, video_last: u64) -> bool {
    let static_cap = aperture_bytes.saturating_sub(0x40_0000) & !(BAR1_PAGE_2M - 1);
    aperture_bytes >= 0x40_0000 && video_last.saturating_add(1) > static_cap
}

/// Stock `bBar1Force64KBMapping` policy (`virt_mem_allocator_gm107.c`): `true` when
/// PCI BAR1 `<= 256 MiB` (Quadro GV100 / TITAN V), `false` on larger ReBAR/Tesla apertures.
#[inline]
pub const fn force_64k_for_aperture(aperture_bytes: u64) -> bool {
    aperture_bytes <= BAR1_FORCE_64K_THRESHOLD
}

/// MMU v2 page size selected for one BAR1 VA span.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bar1PageSize {
    K4 = 0,
    K64 = 1,
    M2 = 2,
}

impl Bar1PageSize {
    #[inline]
    pub const fn bytes(self) -> u64 {
        match self {
            Self::K4 => BAR1_PAGE_4K,
            Self::K64 => BAR1_PAGE_64K,
            Self::M2 => BAR1_PAGE_2M,
        }
    }

    /// VA reservation alignment for this page size: at least 64 KiB (`BAR1_VA_GRANULE`)
    /// so every span owns disjoint 64 KiB groups in its `PDE0` slot.
    #[inline]
    pub const fn va_align(self) -> u64 {
        match self {
            Self::K4 | Self::K64 => BAR1_VA_GRANULE,
            Self::M2 => BAR1_PAGE_2M,
        }
    }
}

/// Chooses the MMU v2 page size for a contiguous VRAM segment `[vram_phys, vram_phys + len)`
/// honoring `bBar1Force64KBMapping` (`force_64k`).
#[inline]
pub const fn select_page_size(vram_phys: u64, len: u64, force_64k: bool) -> Bar1PageSize {
    if !force_64k
        && (vram_phys & (BAR1_PAGE_2M - 1)) == 0
        && len != 0
        && (len & (BAR1_PAGE_2M - 1)) == 0
    {
        Bar1PageSize::M2
    } else if (vram_phys & (BAR1_PAGE_64K - 1)) == 0 && len != 0 && (len & (BAR1_PAGE_64K - 1)) == 0
    {
        Bar1PageSize::K64
    } else {
        Bar1PageSize::K4
    }
}

/// Encodes an MMU v2 `PDE0` dual entry `(lo, hi)` pointing to optional 64 KiB (`pt64k`,
/// 256-byte aligned) and 4 KiB (`pt4k`, 4 KiB aligned) page tables in `VID_MEM`.
#[inline]
pub const fn dual_pde_words(pt64k: Option<u64>, pt4k: Option<u64>) -> (u64, u64) {
    dual_entry_words(pt64k, pt4k)
}

/// Encodes an MMU v2 2 MiB huge-page `PDE0` entry `(lo, hi)` targeting `VID_MEM`.
#[inline]
pub const fn huge_pde_words(phys_2m: u64, read_only: bool) -> (u64, u64) {
    (encode_v2_pte(phys_2m, 0, 0, read_only, false), 0)
}

/// Encodes an MMU v2 leaf PTE (64 KiB or 4 KiB) targeting `VID_MEM` (`KIND=0, VOL=0`).
#[inline]
pub const fn leaf_pte(phys: u64, read_only: bool) -> u64 {
    encode_v2_pte(phys, 0, 0, read_only, false)
}

/// One free contiguous VA range in `[BAR1_MAILBOX_RESERVED, va_limit)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VaRange {
    base: u64,
    bytes: u64,
}

/// One active refcounted BAR1 hardware translation span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Bar1Span {
    span_id: u64,
    bar1_va: u64,
    va_bytes: u64,
    vram_phys_aligned: u64,
    mapped_bytes: u64,
    page_size: Bar1PageSize,
    read_only: bool,
    refcount: u32,
}

/// Links one caller `bar1_cookie` to one referenced `Bar1Span`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CookieEntry {
    cookie: u64,
    span_id: u64,
}

/// One BAR1 aperture byte slice returned to the OS mapping layer (`mmap` / `ioremap_wc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar1Chunk {
    pub bar1_offset: u64,
    pub length: u64,
}

/// Hardware PTE install or unmap operation produced by [`DynamicBar1Allocator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar1PteOp {
    pub bar1_va: u64,
    pub va_bytes: u64,
    pub vram_phys_aligned: u64,
    pub mapped_bytes: u64,
    pub page_size: Bar1PageSize,
    pub read_only: bool,
}

#[inline]
const fn align_up(v: u64, align: u64) -> Option<u64> {
    let rem = v & (align - 1);
    if rem == 0 {
        Some(v)
    } else {
        v.checked_add(align - rem)
    }
}

#[inline]
const fn align_down(v: u64, align: u64) -> u64 {
    v & !(align - 1)
}

#[inline]
fn next_nonzero(counter: &mut u64, mask: u64) -> u64 {
    let mut val = *counter & mask;
    if val == 0 {
        val = 1;
    }
    let next = val.wrapping_add(1) & mask;
    *counter = if next == 0 { 1 } else { next };
    val
}

#[inline]
fn swap_remove<T: Copy, A: RmAlloc>(vec: &mut DynVec<T, A>, idx: usize) {
    let last = vec.len() - 1;
    if idx != last {
        let tail = vec.as_slice()[last];
        vec.as_mut_slice()[idx] = tail;
    }
    let _ = vec.pop();
}

/// Pure `#![no_std]` dynamic BAR1 VA range allocator and refcounted reuse database.
///
/// The hardware layer owns the actual MMU v2 page-table writes and TLB invalidations:
/// - On map: call [`Self::reserve`], install each returned [`Bar1PteOp`], flush + invalidate
///   BAR1 TLB. On hardware install failure, call [`Self::begin_unmap`], undo any written PTEs,
///   flush + invalidate, then call [`Self::finish_unmap_va`].
/// - On unmap: call [`Self::begin_unmap`], re-sparsify each returned [`Bar1PteOp`], flush +
///   invalidate BAR1 TLB, then call [`Self::finish_unmap_va`] so no VA range is recycled while
///   a stale TLB entry could still reference it.
pub struct DynamicBar1Allocator<A: RmAlloc = DefaultAlloc> {
    active: bool,
    force_64k: bool,
    aperture_bytes: u64,
    va_start: u64,
    va_end: u64,
    /// Globally unique non-zero runtime activation generation encoded in cookie bits `[63:32]`;
    /// allocated from [`NEXT_ALLOC_GENERATION`] on every [`Self::init`] so stale cookies from any
    /// earlier activation or engine slot can never collide with a successor allocator instance.
    generation: u32,
    next_span_id: u64,
    next_cookie: u64,
    /// Number of spans removed from `spans` by `begin_unmap` whose VA ranges have not yet been
    /// returned via `finish_unmap_va` (e.g. awaiting TLB invalidation or quarantined for retry).
    in_flight_unmaps: usize,
    free_ranges: DynVec<VaRange, A>,
    spans: DynVec<Bar1Span, A>,
    cookies: DynVec<CookieEntry, A>,
}

impl<A: RmAlloc> DynamicBar1Allocator<A> {
    pub const fn new() -> Self {
        Self {
            active: false,
            force_64k: false,
            aperture_bytes: 0,
            va_start: 0,
            va_end: 0,
            generation: 0,
            next_span_id: 1,
            next_cookie: 1,
            in_flight_unmaps: 0,
            free_ranges: DynVec::new(),
            spans: DynVec::new(),
            cookies: DynVec::new(),
        }
    }

    /// Initializes the dynamic BAR1 VA arena `[0x8_0000, align_down(aperture - 0x1000, 64 KiB))`.
    pub fn init(&mut self, aperture_bytes: u64, force_64k: bool) -> Result<(), NvStatus> {
        self.clear_and_free();
        let va_start = BAR1_MAILBOX_RESERVED;
        let va_end = align_down(
            aperture_bytes.saturating_sub(BAR1_TOP_GUARD),
            BAR1_VA_GRANULE,
        );
        if va_end <= va_start {
            return Err(status::INVALID_ARGUMENT);
        }
        if !self.free_ranges.try_push(VaRange {
            base: va_start,
            bytes: va_end - va_start,
        }) {
            return Err(status::NO_MEMORY);
        }
        let generation = match alloc_global_generation() {
            Ok(generation) => generation,
            Err(err) => {
                self.free_ranges.clear_and_free();
                return Err(err);
            }
        };
        self.generation = generation;
        self.active = true;
        self.force_64k = force_64k;
        self.aperture_bytes = aperture_bytes;
        self.va_start = va_start;
        self.va_end = va_end;
        self.next_span_id = 1;
        self.next_cookie = 1;
        Ok(())
    }

    /// Releases all dynamic host storage and marks the allocator inactive.
    pub fn clear_and_free(&mut self) {
        self.active = false;
        self.force_64k = false;
        self.aperture_bytes = 0;
        self.va_start = 0;
        self.va_end = 0;
        self.generation = 0;
        self.in_flight_unmaps = 0;
        self.free_ranges.clear_and_free();
        self.spans.clear_and_free();
        self.cookies.clear_and_free();
    }

    #[inline]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    #[inline]
    pub const fn force_64k(&self) -> bool {
        self.force_64k
    }

    #[inline]
    pub const fn aperture_bytes(&self) -> u64 {
        self.aperture_bytes
    }

    #[inline]
    pub fn active_span_count(&self) -> usize {
        self.spans.len()
    }

    /// Visits `(vram_phys_aligned, mapped_bytes)` for every active BAR1 translation span.
    /// Returns `false` if `visit` stops early.
    pub fn visit_active_vram_ranges(&self, mut visit: impl FnMut(u64, u64) -> bool) -> bool {
        for span in self.spans.as_slice() {
            if span.mapped_bytes != 0 && !visit(span.vram_phys_aligned, span.mapped_bytes) {
                return false;
            }
        }
        true
    }

    #[inline]
    fn cookie_matches_generation(&self, cookie: u64) -> bool {
        self.active
            && self.generation != 0
            && cookie != 0
            && (cookie >> COOKIE_GEN_SHIFT) == u64::from(self.generation)
    }

    /// Allocation-free rollback for a reservation whose PTEs have not been installed in hardware.
    pub fn rollback_uninstalled(&mut self, cookie: u64) {
        if !self.cookie_matches_generation(cookie) {
            return;
        }
        self.rollback_cookie(cookie);
    }

    /// Total free dynamic BAR1 VA bytes (`NV2080_CTRL_FB_INFO_INDEX_BAR1_AVAIL_SIZE`, `0x1d`).
    pub fn avail_bytes(&self) -> u64 {
        let mut total = 0u64;
        for r in self.free_ranges.as_slice() {
            total = total.saturating_add(r.bytes);
        }
        total
    }

    /// Largest single contiguous free BAR1 VA block (`BAR1_MAX_CONTIGUOUS_AVAIL_SIZE`, `0x1f`).
    pub fn max_contiguous_avail_bytes(&self) -> u64 {
        let mut best = 0u64;
        for r in self.free_ranges.as_slice() {
            if r.bytes > best {
                best = r.bytes;
            }
        }
        best
    }

    /// Looks up an already-mapped BAR1 offset covering `[vram_phys, vram_phys + len)` with
    /// matching `read_only` without allocating or altering refcounts.
    pub fn lookup_mapped(&self, vram_phys: u64, len: u64, read_only: bool) -> Option<u64> {
        if !self.active || len == 0 {
            return None;
        }
        let end = vram_phys.checked_add(len)?;
        for s in self.spans.as_slice() {
            let s_end = s.vram_phys_aligned.checked_add(s.mapped_bytes)?;
            if s.read_only == read_only && s.vram_phys_aligned <= vram_phys && end <= s_end {
                return Some(s.bar1_va + (vram_phys - s.vram_phys_aligned));
            }
        }
        None
    }

    /// Reserves dynamic BAR1 VA chunk(s) for one or more contiguous VRAM `(vram_phys, len)`
    /// segments, reusing existing matching spans where possible and falling back to
    /// 64 KiB-aligned discontiguous chunks when `allow_discontig` is true.
    ///
    /// On success, writes the ordered BAR1 chunks to `out_chunks`, writes any newly created
    /// hardware PTE install ops to `out_new_spans`, and returns the non-zero `bar1_cookie`.
    /// On failure (`NO_MEMORY` `0x51` on exhaustion, `INVALID_ARGUMENT`, or `NOT_SUPPORTED`),
    /// rolls back every span/VA/refcount change and leaves `out_chunks` and `out_new_spans` empty.
    #[inline(never)]
    pub fn reserve(
        &mut self,
        extents: &[(u64, u64)],
        read_only: bool,
        allow_discontig: bool,
        out_chunks: &mut DynVec<Bar1Chunk, A>,
        out_new_spans: &mut DynVec<Bar1PteOp, A>,
    ) -> Result<u64, NvStatus> {
        out_chunks.clear();
        out_new_spans.clear();
        if !self.active {
            return Err(status::NOT_SUPPORTED);
        }
        if extents.is_empty() {
            return Err(status::INVALID_ARGUMENT);
        }
        // Validate every VRAM extent upfront (and page-aligned internal boundaries for multi-extent).
        let n = extents.len();
        let mut idx = 0usize;
        while idx < n {
            let (phys, len) = extents[idx];
            let Some(end) = phys.checked_add(len) else {
                return Err(status::INVALID_ARGUMENT);
            };
            if len == 0 {
                return Err(status::INVALID_ARGUMENT);
            }
            if n > 1 {
                if idx > 0 && (phys & (BAR1_PAGE_4K - 1)) != 0 {
                    return Err(status::NOT_SUPPORTED);
                }
                if idx + 1 < n && (end & (BAR1_PAGE_4K - 1)) != 0 {
                    return Err(status::NOT_SUPPORTED);
                }
            }
            idx += 1;
        }

        let cookie = self.alloc_cookie()?;
        let mut i = 0usize;
        while i < n {
            let (vram_phys, len) = extents[i];
            if let Err(err) = self.reserve_one_extent(
                cookie,
                vram_phys,
                len,
                read_only,
                allow_discontig,
                out_chunks,
                out_new_spans,
            ) {
                self.rollback_cookie(cookie);
                out_chunks.clear();
                out_new_spans.clear();
                return Err(err);
            }
            i += 1;
        }
        Ok(cookie)
    }

    /// Begins unmapping `cookie`: guarantees output capacity in `out_unmap` first, then
    /// removes its cookie entries, decrements refcounts, and collects every span whose
    /// refcount dropped to zero into `out_unmap`.
    ///
    /// Returns `Ok(true)` if `cookie` was known and consumed, `Ok(false)` if `cookie` was
    /// unknown/stale, or `Err(status::NO_MEMORY)` if `out_unmap` could not grow (leaving
    /// `cookie`, span refcounts, and `in_flight_unmaps` untouched for retry).
    ///
    /// Caller MUST re-sparsify and TLB-invalidate every op in `out_unmap` before calling
    /// [`Self::finish_unmap_va`].
    pub fn begin_unmap(
        &mut self,
        cookie: u64,
        out_unmap: &mut DynVec<Bar1PteOp, A>,
    ) -> Result<bool, NvStatus> {
        out_unmap.clear();
        if !self.cookie_matches_generation(cookie) {
            return Ok(false);
        }
        let mut needed = 0usize;
        let mut i = 0usize;
        while i < self.cookies.len() {
            if self.cookies.as_slice()[i].cookie == cookie {
                needed += 1;
            }
            i += 1;
        }
        if needed == 0 {
            return Ok(false);
        }
        if !out_unmap.reserve_total(needed) {
            return Err(status::NO_MEMORY);
        }
        let mut i = 0usize;
        while i < self.cookies.len() {
            if self.cookies.as_slice()[i].cookie == cookie {
                let span_id = self.cookies.as_slice()[i].span_id;
                swap_remove(&mut self.cookies, i);
                if let Some(op) = self.dec_span_ref(span_id) {
                    let pushed = out_unmap.try_push(op);
                    debug_assert!(pushed);
                    if pushed {
                        self.in_flight_unmaps = self.in_flight_unmaps.saturating_add(1);
                    }
                }
            } else {
                i += 1;
            }
        }
        Ok(true)
    }

    /// Returns the VA ranges of hardware-unmapped and TLB-invalidated spans back to the
    /// coalescing free list.
    pub fn finish_unmap_va(&mut self, unmapped: &[Bar1PteOp]) {
        if !self.active {
            return;
        }
        for op in unmapped {
            if self.release_va_range(op.bar1_va, op.va_bytes) {
                self.in_flight_unmaps = self.in_flight_unmaps.saturating_sub(1);
            }
        }
    }

    /// Guarantees free-list capacity upfront so releasing any active or in-flight/quarantined
    /// span later (even between two live mappings under host memory pressure) never needs to
    /// grow `free_ranges`. Because each new span adds at most one split free entry and one span
    /// entry while releasing a span turns one active/in-flight entry into at most one free entry,
    /// maintaining `free_ranges.capacity() >= free_ranges.len() + spans.len() + in_flight_unmaps + 2`
    /// keeps `free_ranges.len() + spans.len() + in_flight_unmaps <= free_ranges.capacity()`
    /// across every reserve, rollback, quarantine, and release sequence.
    #[inline]
    fn ensure_free_list_cap(&mut self) -> bool {
        let needed = self
            .free_ranges
            .len()
            .saturating_add(self.spans.len())
            .saturating_add(self.in_flight_unmaps)
            .saturating_add(2);
        self.free_ranges.reserve_total(needed)
    }

    fn alloc_cookie(&mut self) -> Result<u64, NvStatus> {
        if self.generation == 0 || self.next_cookie == 0 || self.next_cookie > COOKIE_SEQ_MASK {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        let seq = self.next_cookie;
        self.next_cookie = seq.saturating_add(1);
        Ok((u64::from(self.generation) << COOKIE_GEN_SHIFT) | seq)
    }

    fn alloc_span_id(&mut self) -> u64 {
        next_nonzero(&mut self.next_span_id, u64::MAX)
    }

    #[allow(clippy::too_many_arguments)]
    fn reserve_one_extent(
        &mut self,
        cookie: u64,
        vram_phys: u64,
        len: u64,
        read_only: bool,
        allow_discontig: bool,
        out_chunks: &mut DynVec<Bar1Chunk, A>,
        out_new_spans: &mut DynVec<Bar1PteOp, A>,
    ) -> Result<(), NvStatus> {
        let end = vram_phys.checked_add(len).ok_or(status::INVALID_ARGUMENT)?;

        // 1) Containment reuse (`reusemappingdb`): reuse an existing span with matching
        //    `read_only` whose mapped range wholly covers `[vram_phys, end)`.
        let mut s_idx = 0usize;
        while s_idx < self.spans.len() {
            let s = self.spans.as_slice()[s_idx];
            if s.read_only == read_only
                && s.refcount < u32::MAX
                && s.vram_phys_aligned <= vram_phys
                && s.vram_phys_aligned
                    .checked_add(s.mapped_bytes)
                    .is_some_and(|s_end| end <= s_end)
            {
                let bar1_offset = s.bar1_va + (vram_phys - s.vram_phys_aligned);
                if !self.cookies.try_push(CookieEntry {
                    cookie,
                    span_id: s.span_id,
                }) {
                    return Err(status::NO_MEMORY);
                }
                if !out_chunks.try_push(Bar1Chunk {
                    bar1_offset,
                    length: len,
                }) {
                    let last = self.cookies.len() - 1;
                    swap_remove(&mut self.cookies, last);
                    return Err(status::NO_MEMORY);
                }
                self.spans.as_mut_slice()[s_idx].refcount += 1;
                return Ok(());
            }
            s_idx += 1;
        }

        // 2) Single contiguous BAR1 VA reservation.
        let ps = select_page_size(vram_phys, len, self.force_64k);
        let page_bytes = ps.bytes();
        let phys_aligned = align_down(vram_phys, page_bytes);
        let in_page_off = vram_phys - phys_aligned;
        let mapped_bytes = align_up(
            in_page_off
                .checked_add(len)
                .ok_or(status::INVALID_ARGUMENT)?,
            page_bytes,
        )
        .ok_or(status::INVALID_ARGUMENT)?;
        let va_align = ps.va_align();
        let va_bytes = align_up(mapped_bytes, va_align).ok_or(status::INVALID_ARGUMENT)?;

        if !self.ensure_free_list_cap() {
            return Err(status::NO_MEMORY);
        }

        if let Some(bar1_va) = self.alloc_va_first_fit(va_bytes, va_align) {
            return self.commit_new_span(
                cookie,
                bar1_va,
                va_bytes,
                phys_aligned,
                mapped_bytes,
                ps,
                read_only,
                in_page_off,
                len,
                out_chunks,
                out_new_spans,
            );
        }

        // If a 2 MiB-aligned huge-page VA fit failed only because available contiguous free
        // space is 64 KiB-aligned (e.g. starting at the 512 KiB mailbox end), retry contiguously
        // with 64 KiB pages before falling back to discontiguous chunks or returning NO_MEMORY.
        if ps == Bar1PageSize::M2 {
            if let Some(bar1_va) = self.alloc_va_first_fit(mapped_bytes, BAR1_VA_GRANULE) {
                return self.commit_new_span(
                    cookie,
                    bar1_va,
                    mapped_bytes,
                    phys_aligned,
                    mapped_bytes,
                    Bar1PageSize::K64,
                    read_only,
                    in_page_off,
                    len,
                    out_chunks,
                    out_new_spans,
                );
            }
        }

        if !allow_discontig {
            return Err(status::NO_MEMORY);
        }

        // 3) Discontiguous fallback: greedily split across largest 64 KiB-aligned free blocks,
        //    keeping every internal split point 4 KiB-aligned for `remap_pfn_range`.
        let mut cur_phys = vram_phys;
        let mut remaining = len;
        while remaining > 0 {
            if !self.ensure_free_list_cap() {
                return Err(status::NO_MEMORY);
            }
            let chunk_ps = select_page_size(cur_phys, remaining, self.force_64k);
            // If cur_phys is not 64 KiB aligned, we must use 4 KiB pages for this chunk.
            let chunk_ps = if (cur_phys & (BAR1_PAGE_64K - 1)) != 0 {
                Bar1PageSize::K4
            } else {
                chunk_ps
            };
            let pbytes = chunk_ps.bytes();
            let p_aligned = align_down(cur_phys, pbytes);
            let off = cur_phys - p_aligned;
            let full_mapped = align_up(
                off.checked_add(remaining).ok_or(status::INVALID_ARGUMENT)?,
                pbytes,
            )
            .ok_or(status::INVALID_ARGUMENT)?;
            let full_va = align_up(full_mapped, BAR1_VA_GRANULE).ok_or(status::INVALID_ARGUMENT)?;

            // Pick the largest free range with at least one 64 KiB block available.
            let Some((range_idx, avail_aligned)) = self.largest_free_64k_range() else {
                return Err(status::NO_MEMORY);
            };
            let use_va = full_va.min(avail_aligned);
            // If the chosen block covers the whole remaining extent, take it all; otherwise
            // end on a 4 KiB boundary (`(off + take_bytes) & 0xfff == 0`) so both the BAR1
            // chunk end and the next VRAM chunk start are 4 KiB page-aligned for `remap_pfn_range`.
            let take_bytes = if use_va >= full_va {
                remaining
            } else {
                let end_in_span = align_down(use_va, BAR1_PAGE_4K);
                if end_in_span <= off {
                    return Err(status::NO_MEMORY);
                }
                end_in_span - off
            };
            let eff_ps = select_page_size(cur_phys, take_bytes, self.force_64k);
            let eff_pbytes = eff_ps.bytes();
            let eff_phys_aligned = align_down(cur_phys, eff_pbytes);
            let eff_off = cur_phys - eff_phys_aligned;
            let eff_mapped = align_up(
                eff_off
                    .checked_add(take_bytes)
                    .ok_or(status::INVALID_ARGUMENT)?,
                eff_pbytes,
            )
            .ok_or(status::INVALID_ARGUMENT)?;
            let eff_va_bytes =
                align_up(eff_mapped, BAR1_VA_GRANULE).ok_or(status::INVALID_ARGUMENT)?;
            // For discontiguous slices, keep 64 KiB page tables when a 2 MiB slice is not
            // 2 MiB-aligned at the free range base.
            let range_base = self.free_ranges.as_slice()[range_idx].base;
            let (final_ps, final_va_align) =
                if eff_ps == Bar1PageSize::M2 && (range_base & (BAR1_PAGE_2M - 1)) != 0 {
                    (Bar1PageSize::K64, BAR1_VA_GRANULE)
                } else {
                    (eff_ps, eff_ps.va_align())
                };
            let final_va = align_up(eff_mapped, final_va_align).ok_or(status::INVALID_ARGUMENT)?;
            let bar1_va = self
                .take_va_from_index(range_idx, final_va, final_va_align)
                .or_else(|| self.alloc_va_first_fit(eff_va_bytes, BAR1_VA_GRANULE))
                .ok_or(status::NO_MEMORY)?;
            let actual_ps = if (bar1_va & (final_va_align - 1)) == 0 && final_va == eff_va_bytes {
                final_ps
            } else if final_ps == Bar1PageSize::M2 {
                Bar1PageSize::K64
            } else {
                final_ps
            };
            self.commit_new_span(
                cookie,
                bar1_va,
                eff_va_bytes,
                eff_phys_aligned,
                eff_mapped,
                actual_ps,
                read_only,
                eff_off,
                take_bytes,
                out_chunks,
                out_new_spans,
            )?;
            cur_phys += take_bytes;
            remaining -= take_bytes;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_new_span(
        &mut self,
        cookie: u64,
        bar1_va: u64,
        va_bytes: u64,
        vram_phys_aligned: u64,
        mapped_bytes: u64,
        page_size: Bar1PageSize,
        read_only: bool,
        in_page_off: u64,
        chunk_len: u64,
        out_chunks: &mut DynVec<Bar1Chunk, A>,
        out_new_spans: &mut DynVec<Bar1PteOp, A>,
    ) -> Result<(), NvStatus> {
        let span_id = self.alloc_span_id();
        let span = Bar1Span {
            span_id,
            bar1_va,
            va_bytes,
            vram_phys_aligned,
            mapped_bytes,
            page_size,
            read_only,
            refcount: 1,
        };
        if !self.spans.try_push(span) {
            self.release_va_range(bar1_va, va_bytes);
            return Err(status::NO_MEMORY);
        }
        if !self.cookies.try_push(CookieEntry { cookie, span_id }) {
            let last = self.spans.len() - 1;
            swap_remove(&mut self.spans, last);
            self.release_va_range(bar1_va, va_bytes);
            return Err(status::NO_MEMORY);
        }
        let op = Bar1PteOp {
            bar1_va,
            va_bytes,
            vram_phys_aligned,
            mapped_bytes,
            page_size,
            read_only,
        };
        if !out_new_spans.try_push(op) {
            let c_last = self.cookies.len() - 1;
            swap_remove(&mut self.cookies, c_last);
            let s_last = self.spans.len() - 1;
            swap_remove(&mut self.spans, s_last);
            self.release_va_range(bar1_va, va_bytes);
            return Err(status::NO_MEMORY);
        }
        if !out_chunks.try_push(Bar1Chunk {
            bar1_offset: bar1_va + in_page_off,
            length: chunk_len,
        }) {
            let _ = out_new_spans.pop();
            let c_last = self.cookies.len() - 1;
            swap_remove(&mut self.cookies, c_last);
            let s_last = self.spans.len() - 1;
            swap_remove(&mut self.spans, s_last);
            self.release_va_range(bar1_va, va_bytes);
            return Err(status::NO_MEMORY);
        }
        Ok(())
    }

    fn rollback_cookie(&mut self, cookie: u64) {
        // Walk in reverse so prefix-carved ranges coalesce back into the free list without
        // needing an intermediate split allocation.
        let mut i = self.cookies.len();
        while i > 0 {
            i -= 1;
            if self.cookies.as_slice()[i].cookie == cookie {
                let span_id = self.cookies.as_slice()[i].span_id;
                swap_remove(&mut self.cookies, i);
                if let Some(op) = self.dec_span_ref(span_id) {
                    self.release_va_range(op.bar1_va, op.va_bytes);
                }
            }
        }
    }

    fn dec_span_ref(&mut self, span_id: u64) -> Option<Bar1PteOp> {
        let mut i = 0usize;
        while i < self.spans.len() {
            if self.spans.as_slice()[i].span_id == span_id {
                let s = &mut self.spans.as_mut_slice()[i];
                if s.refcount > 1 {
                    s.refcount -= 1;
                    return None;
                }
                let removed = *s;
                swap_remove(&mut self.spans, i);
                return Some(Bar1PteOp {
                    bar1_va: removed.bar1_va,
                    va_bytes: removed.va_bytes,
                    vram_phys_aligned: removed.vram_phys_aligned,
                    mapped_bytes: removed.mapped_bytes,
                    page_size: removed.page_size,
                    read_only: removed.read_only,
                });
            }
            i += 1;
        }
        None
    }

    fn remove_free_range_at(&mut self, idx: usize) {
        let len = self.free_ranges.len();
        let slice = self.free_ranges.as_mut_slice();
        let mut j = idx;
        while j + 1 < len {
            slice[j] = slice[j + 1];
            j += 1;
        }
        let _ = self.free_ranges.pop();
    }

    fn insert_free_range_at(&mut self, idx: usize, range: VaRange) -> bool {
        if !self.free_ranges.try_push(range) {
            return false;
        }
        let len = self.free_ranges.len();
        let slice = self.free_ranges.as_mut_slice();
        let mut j = len - 1;
        while j > idx {
            slice[j] = slice[j - 1];
            j -= 1;
        }
        slice[idx] = range;
        true
    }

    fn alloc_va_first_fit(&mut self, bytes: u64, align: u64) -> Option<u64> {
        let mut i = 0usize;
        while i < self.free_ranges.len() {
            if let Some(va) = self.take_va_from_index(i, bytes, align) {
                return Some(va);
            }
            i += 1;
        }
        None
    }

    fn largest_free_64k_range(&self) -> Option<(usize, u64)> {
        let mut best: Option<(usize, u64)> = None;
        let mut i = 0usize;
        while i < self.free_ranges.len() {
            let r = self.free_ranges.as_slice()[i];
            let aligned_base = match align_up(r.base, BAR1_VA_GRANULE) {
                Some(b) => b,
                None => {
                    i += 1;
                    continue;
                }
            };
            let end = r.base.saturating_add(r.bytes);
            if aligned_base < end {
                let avail = align_down(end - aligned_base, BAR1_VA_GRANULE);
                if avail >= BAR1_VA_GRANULE && best.is_none_or(|(_, b)| avail > b) {
                    best = Some((i, avail));
                }
            }
            i += 1;
        }
        best
    }

    fn take_va_from_index(&mut self, idx: usize, bytes: u64, align: u64) -> Option<u64> {
        let r = self.free_ranges.as_slice()[idx];
        let aligned = align_up(r.base, align)?;
        let end = aligned.checked_add(bytes)?;
        let r_end = r.base.checked_add(r.bytes)?;
        if end > r_end {
            return None;
        }
        let prefix = aligned - r.base;
        let suffix = r_end - end;
        match (prefix > 0, suffix > 0) {
            (false, false) => {
                self.remove_free_range_at(idx);
            }
            (true, false) => {
                self.free_ranges.as_mut_slice()[idx].bytes = prefix;
            }
            (false, true) => {
                let slot = &mut self.free_ranges.as_mut_slice()[idx];
                slot.base = end;
                slot.bytes = suffix;
            }
            (true, true) => {
                // Split into prefix + suffix; fail cleanly without mutating if host OOM.
                if !self.insert_free_range_at(
                    idx + 1,
                    VaRange {
                        base: end,
                        bytes: suffix,
                    },
                ) {
                    return None;
                }
                self.free_ranges.as_mut_slice()[idx].bytes = prefix;
            }
        }
        Some(aligned)
    }

    fn release_va_range(&mut self, base: u64, bytes: u64) -> bool {
        if bytes == 0 || base < self.va_start {
            return false;
        }
        let Some(end) = base.checked_add(bytes) else {
            return false;
        };
        if end > self.va_end {
            return false;
        }
        // Find sorted insertion position and refuse overlapping duplicate releases.
        let mut pos = 0usize;
        while pos < self.free_ranges.len() && self.free_ranges.as_slice()[pos].base < base {
            pos += 1;
        }
        if pos > 0
            && self.free_ranges.as_slice()[pos - 1]
                .base
                .saturating_add(self.free_ranges.as_slice()[pos - 1].bytes)
                > base
        {
            return false;
        }
        if pos < self.free_ranges.len() && end > self.free_ranges.as_slice()[pos].base {
            return false;
        }
        let merge_left = pos > 0
            && self.free_ranges.as_slice()[pos - 1]
                .base
                .saturating_add(self.free_ranges.as_slice()[pos - 1].bytes)
                == base;
        let merge_right =
            pos < self.free_ranges.len() && end == self.free_ranges.as_slice()[pos].base;

        match (merge_left, merge_right) {
            (true, true) => {
                let right_bytes = self.free_ranges.as_slice()[pos].bytes;
                self.free_ranges.as_mut_slice()[pos - 1].bytes += bytes + right_bytes;
                self.remove_free_range_at(pos);
                true
            }
            (true, false) => {
                self.free_ranges.as_mut_slice()[pos - 1].bytes += bytes;
                true
            }
            (false, true) => {
                let slot = &mut self.free_ranges.as_mut_slice()[pos];
                slot.base = base;
                slot.bytes += bytes;
                true
            }
            (false, false) => self.insert_free_range_at(pos, VaRange { base, bytes }),
        }
    }
}

impl<A: RmAlloc> Default for DynamicBar1Allocator<A> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_bar1_policy_matches_quadro_gv100_vs_tesla_v100() {
        // Quadro GV100: 256 MiB BAR1, 32 GiB VRAM -> dynamic + force_64k.
        assert!(should_use_dynamic_bar1(0x1000_0000, 0x7_f000_0000 - 1));
        assert!(force_64k_for_aperture(0x1000_0000));
        // TITAN V: 256 MiB BAR1, 12 GiB VRAM -> dynamic + force_64k.
        assert!(should_use_dynamic_bar1(0x1000_0000, 0x2_f000_0000 - 1));
        // Tesla V100 PCIe 16GB: 16 GiB BAR1, ~15.8 GiB usable -> static identity.
        assert!(!should_use_dynamic_bar1(0x4_0000_0000, 0x3_f800_0000 - 1));
        assert!(!force_64k_for_aperture(0x4_0000_0000));
        // Tesla V100 SXM2 32GB: 32 GiB BAR1, ~31.8 GiB usable -> static identity.
        assert!(!should_use_dynamic_bar1(0x8_0000_0000, 0x7_f800_0000 - 1));
        // 16 GiB BAR1 with 32 GiB VRAM -> dynamic, 2 MiB pages allowed.
        assert!(should_use_dynamic_bar1(0x4_0000_0000, 0x7_f000_0000 - 1));
        assert!(!force_64k_for_aperture(0x4_0000_0000));
    }

    #[test]
    fn pde_and_pte_encodings_match_stock_mmu_v2() {
        let (lo, hi) = dual_pde_words(Some(0x1_2345_6700), Some(0x1_2345_8000));
        assert_eq!(lo, ((0x1_2345_6700u64 >> 8) << 4) | 2);
        assert_eq!(hi, ((0x1_2345_8000u64 >> 12) << 8) | 2);

        let (h_lo, h_hi) = huge_pde_words(0x7_8000_0000, false);
        assert_eq!(h_lo, ((0x7_8000_0000u64 >> 12) << 8) | 1);
        assert_eq!(h_hi, 0);

        let pte_rw = leaf_pte(0x7_c123_0000, false);
        let pte_ro = leaf_pte(0x7_c123_0000, true);
        assert_eq!(pte_rw, ((0x7_c123_0000u64 >> 12) << 8) | 1);
        assert_eq!(pte_ro, pte_rw | (1 << 6));
    }

    #[test]
    fn quadro_gv100_256m_bar1_maps_high_32g_vram_with_64k_pages_and_reuses_aliases() {
        let mut alloc = DynamicBar1Allocator::<DefaultAlloc>::new();
        alloc.init(0x1000_0000, true).unwrap(); // 256 MiB BAR1, force_64k = true
        let initial_avail = alloc.avail_bytes();
        // [0x8_0000, 0x0fff_0000) = 255 MiB + 448 KiB (4087 × 64 KiB slots).
        assert_eq!(initial_avail, 0x0fff_0000 - 0x8_0000);
        assert_eq!(alloc.max_contiguous_avail_bytes(), initial_avail);

        let mut chunks = DynVec::<Bar1Chunk, DefaultAlloc>::new();
        let mut ops = DynVec::<Bar1PteOp, DefaultAlloc>::new();

        // 1) Map 4 MiB buffer at 30 GiB VRAM (way above 256 MiB BAR1): forced to 64 KiB pages!
        let vram_30g = 0x7_8000_0000u64;
        let c1 = alloc
            .reserve(&[(vram_30g, 0x40_0000)], false, true, &mut chunks, &mut ops)
            .unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks.as_slice()[0].bar1_offset, 0x8_0000);
        assert_eq!(chunks.as_slice()[0].length, 0x40_0000);
        assert_eq!(ops.len(), 1);
        assert_eq!(ops.as_slice()[0].page_size, Bar1PageSize::K64);
        assert_eq!(ops.as_slice()[0].vram_phys_aligned, vram_30g);
        assert_eq!(alloc.avail_bytes(), initial_avail - 0x40_0000);

        // 2) Containment alias: mapping a 64 KiB subrange inside the 4 MiB buffer reuses c1!
        let c2 = alloc
            .reserve(
                &[(vram_30g + 0x10_0000, 0x1_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks.as_slice()[0].bar1_offset, 0x8_0000 + 0x10_0000);
        assert_eq!(ops.len(), 0); // zero new PTE writes!
        assert_eq!(alloc.avail_bytes(), initial_avail - 0x40_0000);

        // 3) Read-only alias of same VRAM does NOT share RW span (prevents RO/RW privilege leak).
        let c_ro = alloc
            .reserve(&[(vram_30g, 0x1_0000)], true, true, &mut chunks, &mut ops)
            .unwrap();
        assert_eq!(ops.len(), 1);
        assert!(ops.as_slice()[0].read_only);
        assert_eq!(chunks.as_slice()[0].bar1_offset, 0x8_0000 + 0x40_0000);

        // 4) Sub-page USERD mappings (512 B at +0x000 and +0x200 in same 4 KiB page @ 31 GiB)
        //    share ONE 4 KiB span / ONE 64 KiB BAR1 VA slot!
        let userd_page = 0x7_c000_1000u64;
        let u1 = alloc
            .reserve(&[(userd_page, 0x200)], false, false, &mut chunks, &mut ops)
            .unwrap();
        assert_eq!(ops.len(), 1);
        assert_eq!(ops.as_slice()[0].page_size, Bar1PageSize::K4);
        assert_eq!(ops.as_slice()[0].va_bytes, BAR1_VA_GRANULE);
        assert_eq!(ops.as_slice()[0].mapped_bytes, BAR1_PAGE_4K);
        let u1_off = chunks.as_slice()[0].bar1_offset;

        let u2 = alloc
            .reserve(
                &[(userd_page + 0x200, 0x200)],
                false,
                false,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        assert_eq!(ops.len(), 0); // reused!
        assert_eq!(chunks.as_slice()[0].bar1_offset, u1_off + 0x200);
        assert_eq!(
            alloc.lookup_mapped(userd_page + 0x200, 0x200, false),
            Some(u1_off + 0x200)
        );

        // 5) Unmapping c1 keeps the 4 MiB span alive while c2 still holds refcount == 1!
        let mut unmap = DynVec::<Bar1PteOp, DefaultAlloc>::new();
        assert_eq!(alloc.begin_unmap(c1, &mut unmap), Ok(true));
        assert_eq!(unmap.len(), 0);
        assert_eq!(alloc.begin_unmap(c2, &mut unmap), Ok(true));
        assert_eq!(unmap.len(), 1);
        assert_eq!(unmap.as_slice()[0].bar1_va, 0x8_0000);
        // VA is not returned until finish_unmap_va (after TLB invalidate).
        let before_finish = alloc.avail_bytes();
        alloc.finish_unmap_va(unmap.as_slice());
        assert_eq!(alloc.avail_bytes(), before_finish + 0x40_0000);

        // Unmap everything else and verify complete coalescing back to initial_avail!
        for c in [c_ro, u1, u2] {
            assert_eq!(alloc.begin_unmap(c, &mut unmap), Ok(true));
            alloc.finish_unmap_va(unmap.as_slice());
        }
        assert_eq!(alloc.avail_bytes(), initial_avail);
        assert_eq!(alloc.max_contiguous_avail_bytes(), initial_avail);
    }

    #[test]
    fn fragmentation_discontiguous_split_exhaustion_and_coalescing() {
        // Small 16 MiB BAR1 aperture for deterministic fragmentation stress.
        let mut alloc = DynamicBar1Allocator::<DefaultAlloc>::new();
        alloc.init(0x100_0000, true).unwrap();
        let initial = alloc.avail_bytes(); // 0x00ff_0000 - 0x8_0000 = 0x00f7_0000 (15.4375 MiB)

        let mut chunks = DynVec::<Bar1Chunk, DefaultAlloc>::new();
        let mut ops = DynVec::<Bar1PteOp, DefaultAlloc>::new();
        let mut unmap = DynVec::<Bar1PteOp, DefaultAlloc>::new();

        // Carve 3 × 4 MiB blocks + 1 × 3 MiB block, then punch holes at blocks 0 and 2.
        let b0 = alloc
            .reserve(
                &[(0x1_0000_0000, 0x40_0000)],
                false,
                false,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        let b1 = alloc
            .reserve(
                &[(0x1_1000_0000, 0x40_0000)],
                false,
                false,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        let b2 = alloc
            .reserve(
                &[(0x1_2000_0000, 0x40_0000)],
                false,
                false,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        let b3 = alloc
            .reserve(
                &[(0x1_3000_0000, 0x30_0000)],
                false,
                false,
                &mut chunks,
                &mut ops,
            )
            .unwrap();

        assert_eq!(alloc.begin_unmap(b0, &mut unmap), Ok(true));
        alloc.finish_unmap_va(unmap.as_slice());
        assert_eq!(alloc.begin_unmap(b2, &mut unmap), Ok(true));
        alloc.finish_unmap_va(unmap.as_slice());

        // Free space: 4 MiB (hole 0) + 4 MiB (hole 2) + 448 KiB (tail) = 8 MiB + 448 KiB,
        // max contiguous = 4 MiB!
        assert_eq!(alloc.max_contiguous_avail_bytes(), 0x40_0000);
        assert_eq!(alloc.avail_bytes(), 0x87_0000);

        // Contiguous-only 6 MiB request fails with NV_ERR_NO_MEMORY (0x51) without mutating state.
        assert_eq!(
            alloc.reserve(
                &[(0x2_0000_0000, 0x60_0000)],
                false,
                false,
                &mut chunks,
                &mut ops
            ),
            Err(status::NO_MEMORY)
        );
        assert_eq!(alloc.avail_bytes(), 0x87_0000);

        // Discontiguous 6 MiB request succeeds across the two 4 MiB holes (4 MiB + 2 MiB)!
        let big = alloc
            .reserve(
                &[(0x2_0000_0000, 0x60_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(
            chunks.as_slice()[0].length + chunks.as_slice()[1].length,
            0x60_0000
        );
        assert_eq!(chunks.as_slice()[0].bar1_offset & 0xfff, 0);
        assert_eq!(chunks.as_slice()[1].bar1_offset & 0xfff, 0);
        assert_eq!(alloc.avail_bytes(), 0x27_0000);

        // Unmap `big`, then verify discontiguous split of a sub-page-aligned VRAM address
        // (`+0x200`) keeps internal split boundaries 4 KiB-aligned for `remap_pfn_range`!
        assert_eq!(alloc.begin_unmap(big, &mut unmap), Ok(true));
        alloc.finish_unmap_va(unmap.as_slice());
        let big_unaligned = alloc
            .reserve(
                &[(0x2_1000_0200, 0x50_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks.as_slice()[0].bar1_offset & 0xfff, 0x200);
        assert_eq!(
            (chunks.as_slice()[0].bar1_offset + chunks.as_slice()[0].length) & 0xfff,
            0
        );
        assert_eq!(chunks.as_slice()[1].bar1_offset & 0xfff, 0);
        assert_eq!(
            chunks.as_slice()[0].length + chunks.as_slice()[1].length,
            0x50_0000
        );
        assert_eq!(alloc.begin_unmap(big_unaligned, &mut unmap), Ok(true));
        alloc.finish_unmap_va(unmap.as_slice());

        // Re-map `big` to exercise exhaustion rollback below.
        let big = alloc
            .reserve(
                &[(0x2_0000_0000, 0x60_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        assert_eq!(alloc.avail_bytes(), 0x27_0000);

        // Exhaustion (requesting 4 MiB when only 2.4375 MiB free) fails cleanly with 0x51
        // and rolls back partial discontiguous slices completely!
        assert_eq!(
            alloc.reserve(
                &[(0x3_0000_0000, 0x40_0000)],
                false,
                true,
                &mut chunks,
                &mut ops
            ),
            Err(status::NO_MEMORY)
        );
        assert_eq!(alloc.avail_bytes(), 0x27_0000);
        assert!(chunks.is_empty());
        assert!(ops.is_empty());

        // Tear down all active mappings -> coalesces back into a single full free block.
        for c in [big, b1, b3] {
            assert_eq!(alloc.begin_unmap(c, &mut unmap), Ok(true));
            alloc.finish_unmap_va(unmap.as_slice());
        }
        assert_eq!(alloc.avail_bytes(), initial);
        assert_eq!(alloc.max_contiguous_avail_bytes(), initial);
    }

    #[test]
    fn large_aperture_uses_2m_huge_pages_when_aligned_and_not_forced_64k() {
        let mut alloc = DynamicBar1Allocator::<DefaultAlloc>::new();
        alloc.init(0x4_0000_0000, false).unwrap(); // 16 GiB BAR1, force_64k = false
        let mut chunks = DynVec::<Bar1Chunk, DefaultAlloc>::new();
        let mut ops = DynVec::<Bar1PteOp, DefaultAlloc>::new();
        let _c = alloc
            .reserve(
                &[(0x7_8000_0000, 0x40_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        assert_eq!(ops.len(), 1);
        assert_eq!(ops.as_slice()[0].page_size, Bar1PageSize::M2);
        assert_eq!(ops.as_slice()[0].bar1_va & (BAR1_PAGE_2M - 1), 0);
    }

    #[test]
    fn adversarial_edge_cases_m2_m3_m6_c3_and_mixed_reuse_rollback() {
        // M3: 256 MiB BAR1 static window maps 252 MiB (`aperture - 4 MiB`); 252 MiB fits statically,
        // 252 MiB + 1 byte requires dynamic BAR1 (eliminating the 2 MiB unmappable gap).
        assert!(!should_use_dynamic_bar1(0x1000_0000, 0x0fc0_0000 - 1));
        assert!(should_use_dynamic_bar1(0x1000_0000, 0x0fc0_0000));

        // M2: Contiguous-only 2 MiB request on an unaligned 3 MiB free range ([0x8_0000..0x38_0000))
        // with `force_64k = false` falls back to contiguous 64 KiB pages instead of spurious NO_MEMORY.
        let mut alloc = DynamicBar1Allocator::<DefaultAlloc>::new();
        alloc.init(0x39_0000, false).unwrap(); // va_start = 0x8_0000, va_end = 0x38_0000 (3 MiB, no 2 MiB-aligned 2 MiB slot!)
        let mut chunks = DynVec::<Bar1Chunk, DefaultAlloc>::new();
        let mut ops = DynVec::<Bar1PteOp, DefaultAlloc>::new();
        let mut unmap = DynVec::<Bar1PteOp, DefaultAlloc>::new();
        let c_m2 = alloc
            .reserve(
                &[(0x1_0000_0000, BAR1_PAGE_2M)],
                false,
                false, // allow_discontig = false!
                &mut chunks,
                &mut ops,
            )
            .expect("contiguous 2 MiB must fall back to 64 KiB on unaligned free space");
        assert_eq!(chunks.len(), 1);
        assert_eq!(ops.len(), 1);
        assert_eq!(ops.as_slice()[0].page_size, Bar1PageSize::K64);
        assert_eq!(ops.as_slice()[0].bar1_va, BAR1_MAILBOX_RESERVED);

        // N6: Multi-extent reserve mixing containment reuse (extent 0) + exhaustion on extent 1
        // must restore the reused span's refcount and leave avail_bytes untouched.
        let avail_before = alloc.avail_bytes();
        assert_eq!(
            alloc.reserve(
                &[(0x1_0000_0000, 0x1_0000), (0x2_0000_0000, 0x20_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            ),
            Err(status::NO_MEMORY)
        );
        assert_eq!(alloc.avail_bytes(), avail_before);
        // Unmapping `c_m2` MUST drop refcount to 0 (proving failed reuse didn't leak a refcount).
        assert_eq!(alloc.begin_unmap(c_m2, &mut unmap), Ok(true));
        assert_eq!(unmap.len(), 1);
        alloc.finish_unmap_va(unmap.as_slice());
        // M6: Duplicate finish_unmap_va (overlapping range) must be ignored cleanly.
        let full_avail = alloc.avail_bytes();
        alloc.finish_unmap_va(unmap.as_slice());
        assert_eq!(alloc.avail_bytes(), full_avail);

        // C3: Stale cookie from an earlier activation generation must never collide with or
        // unmap a live cookie from a subsequent `init()` activation.
        let old_cookie = alloc
            .reserve(
                &[(0x1_0000_0000, 0x1_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        alloc.clear_and_free();
        alloc.init(0x1000_0000, true).unwrap();
        let new_cookie = alloc
            .reserve(
                &[(0x1_0000_0000, 0x1_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        assert_ne!(old_cookie, new_cookie);
        assert_ne!(
            old_cookie >> COOKIE_GEN_SHIFT,
            new_cookie >> COOKIE_GEN_SHIFT
        );
        assert_eq!(alloc.begin_unmap(old_cookie, &mut unmap), Ok(false));
        assert_eq!(alloc.begin_unmap(new_cookie, &mut unmap), Ok(true));
        assert_eq!(unmap.len(), 1);
    }

    #[test]
    fn cross_slot_allocator_instances_never_collide_on_cookie_release() {
        let mut slot_a: DynamicBar1Allocator = DynamicBar1Allocator::new();
        let mut slot_b: DynamicBar1Allocator = DynamicBar1Allocator::new();
        let mut chunks: DynVec<Bar1Chunk, DefaultAlloc> = DynVec::new();
        let mut ops: DynVec<Bar1PteOp, DefaultAlloc> = DynVec::new();
        let mut unmap: DynVec<Bar1PteOp, DefaultAlloc> = DynVec::new();

        // Activation 1 on engine slot A issues `old_cookie`, then retires cleanly.
        slot_a.init(0x1000_0000, true).unwrap();
        let old_cookie = slot_a
            .reserve(
                &[(0x1_0000_0000, 0x1_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        slot_a.clear_and_free();

        // Activation 2 of the same GPU lands on a different engine slot B.
        slot_b.init(0x1000_0000, true).unwrap();
        let new_cookie = slot_b
            .reserve(
                &[(0x1_0000_0000, 0x1_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        assert_ne!(old_cookie, new_cookie);
        assert_ne!(
            old_cookie >> COOKIE_GEN_SHIFT,
            new_cookie >> COOKIE_GEN_SHIFT
        );

        // Late release of `old_cookie` routed to slot B must NOT retire slot B's live lease.
        assert_eq!(slot_b.begin_unmap(old_cookie, &mut unmap), Ok(false));
        assert!(unmap.is_empty());
        assert_eq!(slot_b.active_span_count(), 1);
        slot_b.rollback_uninstalled(old_cookie);
        assert_eq!(slot_b.active_span_count(), 1);

        // Successor's own cookie still unmaps cleanly.
        assert_eq!(slot_b.begin_unmap(new_cookie, &mut unmap), Ok(true));
        assert_eq!(unmap.len(), 1);
        slot_b.finish_unmap_va(unmap.as_slice());
        assert_eq!(slot_b.active_span_count(), 0);

        // Per-activation sequence exhaustion fails closed instead of wrapping onto live cookies.
        slot_b.next_cookie = COOKIE_SEQ_MASK + 1;
        assert_eq!(
            slot_b.reserve(
                &[(0x1_0000_0000, 0x1_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            ),
            Err(status::INSUFFICIENT_RESOURCES)
        );
    }

    #[test]
    fn rollback_uninstalled_and_middle_release_succeed_under_oom() {
        extern crate std;
        use crate::rmapi::slab::VecStorage;
        use core::sync::atomic::{AtomicBool, Ordering};
        use std::vec::Vec;
        static DENY_GROW: AtomicBool = AtomicBool::new(false);

        struct OomVec<T>(Vec<T>);
        impl<T> VecStorage<T> for OomVec<T> {
            const EMPTY: Self = Self(Vec::new());
            fn as_slice(&self) -> &[T] {
                &self.0
            }
            fn as_mut_slice(&mut self) -> &mut [T] {
                &mut self.0
            }
            fn clear(&mut self) {
                self.0.clear();
            }
            fn clear_and_free(&mut self) {
                self.0.clear();
                self.0.shrink_to_fit();
            }
            fn try_push(&mut self, value: T) -> bool {
                if self.0.len() == self.0.capacity() && DENY_GROW.load(Ordering::Relaxed) {
                    return false;
                }
                self.0.push(value);
                true
            }
            fn pop(&mut self) -> Option<T> {
                self.0.pop()
            }
            fn reserve_total(&mut self, min_cap: usize) -> bool {
                if min_cap > self.0.capacity() {
                    if DENY_GROW.load(Ordering::Relaxed) {
                        return false;
                    }
                    self.0.reserve(min_cap - self.0.len());
                }
                true
            }
        }

        struct OomAlloc;
        impl RmAlloc for OomAlloc {
            type Slots<T> = Vec<Option<T>>;
            type Vec<T> = OomVec<T>;
        }

        DENY_GROW.store(false, Ordering::Relaxed);
        let mut alloc: DynamicBar1Allocator<OomAlloc> = DynamicBar1Allocator::new();
        alloc.init(0x1000_0000, true).unwrap();
        let initial_avail = alloc.avail_bytes();
        let mut chunks: DynVec<Bar1Chunk, OomAlloc> = DynVec::new();
        let mut ops: DynVec<Bar1PteOp, OomAlloc> = DynVec::new();
        let mut unmap: DynVec<Bar1PteOp, OomAlloc> = DynVec::new();

        // Reserve 3 adjacent spans, then pre-size unmap scratch and flip OOM ON.
        let c1 = alloc
            .reserve(
                &[(0x1_0000_0000, 0x1_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        let c2 = alloc
            .reserve(
                &[(0x1_0010_0000, 0x1_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        let c3 = alloc
            .reserve(
                &[(0x1_0020_0000, 0x1_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        let c4 = alloc
            .reserve(
                &[(0x1_0030_0000, 0x1_0000)],
                false,
                true,
                &mut chunks,
                &mut ops,
            )
            .unwrap();
        assert!(unmap.reserve_total(4));

        DENY_GROW.store(true, Ordering::Relaxed);
        // 1. Allocation-free rollback of uninstalled reservation `c4` restores its VA immediately.
        let avail_before_rb = alloc.avail_bytes();
        alloc.rollback_uninstalled(c4);
        assert_eq!(alloc.avail_bytes(), avail_before_rb + 0x1_0000);

        // 2. If `begin_unmap` fails to grow unreserved scratch under OOM, the cookie, span,
        //    and `in_flight_unmaps` remain untouched and retryable once capacity is provided.
        let mut empty_unmap: DynVec<Bar1PteOp, OomAlloc> = DynVec::new();
        assert_eq!(
            alloc.begin_unmap(c2, &mut empty_unmap),
            Err(status::NO_MEMORY)
        );
        assert!(empty_unmap.is_empty());
        assert_eq!(alloc.active_span_count(), 3);
        assert_eq!(alloc.in_flight_unmaps, 0);
        assert!(alloc
            .lookup_mapped(0x1_0010_0000, 0x1_0000, false)
            .is_some());

        // 3. Releasing middle span `c2` between live `c1` and `c3` succeeds with pre-reserved
        //    scratch and splits the free list without OOM.
        assert_eq!(alloc.begin_unmap(c2, &mut unmap), Ok(true));
        assert_eq!(unmap.len(), 1);
        assert_eq!(alloc.in_flight_unmaps, 1);
        alloc.finish_unmap_va(unmap.as_slice());
        assert_eq!(alloc.in_flight_unmaps, 0);
        assert_eq!(alloc.avail_bytes(), initial_avail - 2 * 0x1_0000);
        assert_eq!(alloc.begin_unmap(c2, &mut unmap), Ok(false));

        // 4. Releasing `c1` and `c3` coalesces back to 100% of initial free space with zero growth.
        assert_eq!(alloc.begin_unmap(c1, &mut unmap), Ok(true));
        alloc.finish_unmap_va(unmap.as_slice());
        assert_eq!(alloc.begin_unmap(c3, &mut unmap), Ok(true));
        alloc.finish_unmap_va(unmap.as_slice());
        assert_eq!(alloc.avail_bytes(), initial_avail);
        assert_eq!(alloc.max_contiguous_avail_bytes(), initial_avail);

        // 5. Quarantined (in-flight) unmaps interleaved with fresh reservations still preserve
        //    enough free-list capacity so out-of-order release under OOM never loses VA.
        DENY_GROW.store(false, Ordering::Relaxed);
        let mut alloc_q: DynamicBar1Allocator<OomAlloc> = DynamicBar1Allocator::new();
        alloc_q.init(0x1000_0000, true).unwrap();
        let mut quarantined_even = Vec::new();
        let mut quarantined_odd = Vec::new();
        for idx in 0u64..16 {
            let c_even = alloc_q
                .reserve(
                    &[(0x2_0000_0000 + idx * 0x2_0000, 0x1_0000)],
                    false,
                    true,
                    &mut chunks,
                    &mut ops,
                )
                .unwrap();
            let c_odd = alloc_q
                .reserve(
                    &[(0x2_0000_0000 + idx * 0x2_0000 + 0x1_0000, 0x1_0000)],
                    false,
                    true,
                    &mut chunks,
                    &mut ops,
                )
                .unwrap();
            assert_eq!(alloc_q.begin_unmap(c_even, &mut unmap), Ok(true));
            quarantined_even.push(unmap.as_slice()[0]);
            assert_eq!(alloc_q.begin_unmap(c_odd, &mut unmap), Ok(true));
            quarantined_odd.push(unmap.as_slice()[0]);
        }
        assert_eq!(alloc_q.active_span_count(), 0);
        // Flip OOM on and release all non-adjacent even spans first (maximizing free-list entries),
        // then all odd spans, verifying 100% VA recovery with zero growth.
        DENY_GROW.store(true, Ordering::Relaxed);
        alloc_q.finish_unmap_va(&quarantined_even);
        assert_eq!(alloc_q.avail_bytes(), initial_avail - 16 * 0x1_0000);
        alloc_q.finish_unmap_va(&quarantined_odd);
        assert_eq!(alloc_q.avail_bytes(), initial_avail);
        assert_eq!(alloc_q.max_contiguous_avail_bytes(), initial_avail);
        DENY_GROW.store(false, Ordering::Relaxed);
    }
}
