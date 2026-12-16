//! GA10x (Ampere GA102..GA107) and Turing (TU102..TU117) GSP-RM 580.178.04 on real hardware: the parts that need no
//! hardware.
//!
//! Turing boots the same way (`kgspBootstrap_TU102` serves both in 580.178.04) with its own HALs: Booter and the
//! FWSEC of a `FALCON_UCODE_DESC_V2` are loaded without the BROM, the GSP-RM heap is the LibOS2 one, and the firmware
//! is `gsp_tu10x.bin`.
//!
//! The live boot (`kernel/ga10x_gsp.rs`) runs FWSEC-FRTS from the VBIOS on the GSP falcon, Booter Load on SEC2, the
//! RISC-V bootloader and GSP-RM, then talks to GSP-RM through the shared-memory message queues. Everything here is
//! pure: locating FWSEC in the VBIOS, the FWSEC / Booter heavy-secure ucode layouts and their signature choice, the
//! FWSEC DMEM-mapper patch, the FB / WPR2 layout, the LibOS arguments, the queue headers and the RPC element framing,
//! the boot RPC payloads and the `GspStaticConfigInfo` fields the kernel side uses. Every read of firmware, VBIOS or
//! GSP-RM data is bounds-checked and fails with an [`Error`] instead of reading past the buffer.
//!
//! Sources, all MIT: nouveau (Linux 7.0 `drivers/gpu/drm/nouveau/nvkm`: `subdev/gsp/{fwsec,tu102,ga102}.c`,
//! `subdev/gsp/rm/r535/{gsp,rpc}.c`, `falcon/{fw,ga102}.c`, `subdev/bios/{base,bit,pmu}.c`), and the structure layouts
//! of NVIDIA's open-gpu-kernel-modules at tag 580.178.04 (`gsp_fw_wpr_meta.h`, `libos_init_args.h`,
//! `gsp_init_args.h`, `msgq_priv.h`, `message_queue_priv.h`, `gsp_static_config.h`, `rmRiscvUcode.h`,
//! `g_rpc-structures.h`, `nvfw/hs.h`). The sequence was checked call by call against NVIDIA's open 580.178.04 kernel
//! modules on an RTX 3090.

use super::gsp_rpc::{
    mctp_header_version, nvdm_header_vendor_id, GspAbiVersion, RpcHeader as RpcHeaderV2,
    MCTP_HEADER_VERSION_1, MCTP_MAGIC, MCTP_MSG_HEADER_VENDOR_ID_NV, MSG_ELEM_HDR_620_NO_ENC,
    NVDM_TYPE_RM_RPC,
};
use crate::gpu::gsp_boot::{GspFirmwareChipFamily, GspFwWprMeta};

pub const fn is_turing(family: GspFirmwareChipFamily) -> bool {
    matches!(
        family,
        GspFirmwareChipFamily::Tu10x | GspFirmwareChipFamily::Tu11x
    )
}

/// GA100 boots GSP-RM like Turing: the open-gpu-kernel-modules HAL tables map GA100 to the TU102
/// entries of `kgspExecuteHsFalcon`, `kflcnResetIntoRiscv`, `kflcnIsRiscvActive` and the LibOS2 heap
/// carveout (`gsp_tu10x.bin`), and its VBIOS carries a `FALCON_UCODE_DESC_V2` FWSEC.
pub const fn uses_tu_falcons(family: GspFirmwareChipFamily) -> bool {
    is_turing(family) || matches!(family, GspFirmwareChipFamily::Ga100)
}

/// `kgspIsDebugModeEnabled_HAL`: `NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS` bit 0 clear means GSP debug mode,
/// which needs debug-signed Booters and FWSEC. The register is 0x2174c on Turing
/// (`kgspIsDebugModeEnabled_TU102`) and 0x82074c on GA100 (`kgspIsDebugModeEnabled_GA100`). Gives the
/// value and whether debug mode is on, or `None` for the families this driver does not check yet. On
/// GA100 a PRI error is not a fuse value; Turing keeps the master rule (bit 0 clear is debug mode).
pub fn gsp_debug_mode(
    family: GspFirmwareChipFamily,
    read: impl FnOnce(u32) -> u32,
) -> Option<(u32, bool)> {
    let (reg, pri_ok) = match family {
        GspFirmwareChipFamily::Tu10x | GspFirmwareChipFamily::Tu11x => (0x2_174c, false),
        GspFirmwareChipFamily::Ga100 => (0x82_074c, true),
        _ => return None,
    };
    let v = read(reg);
    Some((
        v,
        v & 1 == 0 && !(pri_ok && crate::gpu::gr_golden::is_pri_error(v)),
    ))
}

/// Whether the GPU can have a display engine, so the driver may send display controls such as
/// `NV2080_CTRL_CMD_INTERNAL_DISPLAY_WRITE_INST_MEM`. Stock `kdispStatePreInitLocked` returns
/// NOT_SUPPORTED when `gpuFuseSupportsDisplay_HAL` is false, and the HAL entry for GA100, GH100,
/// and GB100/GB102/GB110/GB112 (`Gb10x`) is `gpuFuseSupportsDisplay_d69453`, a constant NV_FALSE
/// (`g_gpu_nvoc.c:2129-2151`, `_nv005980rm` in `nv-kernel.o_binary`). GB20B/GB20C (`Gb20y`) use
/// `gpuFuseSupportsDisplay_e661f0` (constant NV_TRUE); the other families read
/// NV_FUSE_STATUS_OPT_DISPLAY (see `display_fused_off`).
pub const fn has_display(family: GspFirmwareChipFamily) -> bool {
    !matches!(
        family,
        GspFirmwareChipFamily::Ga100 | GspFirmwareChipFamily::Gh100 | GspFirmwareChipFamily::Gb10x
    )
}

/// Whether display is absent, so `kgspPopulateWprMeta_TU102` does not read
/// NV_PDISP_VGA_WORKSPACE_BASE (0x625f04) and the VGA workspace is the last MiB of FB.
/// NV_FUSE_STATUS_OPT_DISPLAY is 0x21c04 on Turing and 0x820c04 on GA10x/AD10x/GB10B/GB20x; bit 0
/// set (and not a PRI error) is fused off. GA100/GH100/GB10x read no fuse (constant fused-off:
/// stock `gpuFuseSupportsDisplay_d69453`); GB20B/GB20C (`Gb20y`) read no fuse (constant present:
/// stock `gpuFuseSupportsDisplay_e661f0`).
pub fn display_fused_off(family: GspFirmwareChipFamily, mut read: impl FnMut(u32) -> u32) -> bool {
    if !has_display(family) {
        return true;
    }
    if matches!(family, GspFirmwareChipFamily::Gb20y) {
        return false;
    }
    let reg = if is_turing(family) {
        crate::gpu::display::REG_FUSE_STATUS_OPT_DISPLAY
    } else {
        crate::gpu::display::REG_FUSE_STATUS_OPT_DISPLAY_GA100
    };
    let v = read(reg);
    v >> 20 != 0xbad && v & 1 != 0
}

/// Why a firmware image, the VBIOS or a GSP-RM message was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// A record or range reaches past the buffer.
    Truncated,
    /// A signature or magic value is wrong.
    BadMagic,
    /// A version or layout this code does not know.
    Unsupported,
    /// A table entry that must exist is missing.
    NotFound,
    /// Values that do not fit together (sizes, alignments, overlapping regions).
    BadLayout,
}

pub type Result<T> = core::result::Result<T, Error>;

pub const GSP_PAGE: u64 = 0x1000;

// ---- bounds-checked little-endian access ----

pub fn rd8(b: &[u8], off: usize) -> Result<u8> {
    b.get(off).copied().ok_or(Error::Truncated)
}

pub fn rd16(b: &[u8], off: usize) -> Result<u16> {
    crate::le::get::u16(b, off).ok_or(Error::Truncated)
}

pub fn rd32(b: &[u8], off: usize) -> Result<u32> {
    crate::le::get::u32(b, off).ok_or(Error::Truncated)
}

pub fn rd64(b: &[u8], off: usize) -> Result<u64> {
    crate::le::get::u64(b, off).ok_or(Error::Truncated)
}

pub fn wr8(b: &mut [u8], off: usize, v: u8) -> Result<()> {
    *b.get_mut(off).ok_or(Error::Truncated)? = v;
    Ok(())
}

pub fn wr16(b: &mut [u8], off: usize, v: u16) -> Result<()> {
    let end = off.checked_add(2).ok_or(Error::Truncated)?;
    let s = b.get_mut(off..end).ok_or(Error::Truncated)?;
    let v = v.to_le_bytes();
    s[0] = v[0];
    s[1] = v[1];
    Ok(())
}

pub fn wr32(b: &mut [u8], off: usize, v: u32) -> Result<()> {
    let end = off.checked_add(4).ok_or(Error::Truncated)?;
    let s = b.get_mut(off..end).ok_or(Error::Truncated)?;
    let v = v.to_le_bytes();
    s[0] = v[0];
    s[1] = v[1];
    s[2] = v[2];
    s[3] = v[3];
    Ok(())
}

pub fn wr64(b: &mut [u8], off: usize, v: u64) -> Result<()> {
    wr32(b, off, v as u32)?;
    wr32(
        b,
        off.checked_add(4).ok_or(Error::Truncated)?,
        (v >> 32) as u32,
    )
}

/// `b[off..off + len]`, or [`Error::Truncated`].
pub fn span(b: &[u8], off: usize, len: usize) -> Result<&[u8]> {
    b.get(off..off.checked_add(len).ok_or(Error::Truncated)?)
        .ok_or(Error::Truncated)
}

pub fn span_mut(b: &mut [u8], off: usize, len: usize) -> Result<&mut [u8]> {
    b.get_mut(off..off.checked_add(len).ok_or(Error::Truncated)?)
        .ok_or(Error::Truncated)
}

// Byte loops instead of `copy_from_slice` / `fill` with run-time lengths: those lower to `memcpy` / `memset` calls,
// which the kernel-module gate refuses. Re-exported so the GSP/FSP/NVKV callers keep their paths.
pub use crate::le::idx::{copy, zero};

pub const fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) & !(a - 1)
}

pub const fn align_down(v: u64, a: u64) -> u64 {
    v & !(a - 1)
}

/// What one PD0 page of the BAR1 window covers: 256 PTEs of 2 MiB.
pub const BAR1_PD0_SPAN: u64 = 512 << 20;

/// What the doorbell takes from the end of the BAR1 window in MMU v3
/// (`kfifoConstructUsermodeMemdescs_GH100`): one PD0 entry (2 MiB).
pub const BAR1_DOORBELL_SLOT: u64 = 2 << 20;

/// The 1:1 video-memory window nvdriver's kernel side puts in BAR1: `(bytes, PD0 pages)`. It is as long as BAR1, but
/// no longer than video memory rounded up to one PD0. BAR1 can be shorter than one PD0 covers (256 MiB when Resizable
/// BAR is off or the resize found no room), so the page count rounds up and the last PD0 is partial. `None`: no BAR1
/// or no video memory, or more than the 512 GiB the window's single PD1 page reaches.
pub const fn bar1_identity_extent(bar1_size: u64, fb_length: u64) -> Option<(u64, usize)> {
    let Some(fb) = checked_align_up(fb_length, BAR1_PD0_SPAN) else {
        return None;
    };
    let len = if bar1_size < fb { bar1_size } else { fb };
    if len == 0 || len > (512 << 30) {
        return None;
    }
    Some((len, len.div_ceil(BAR1_PD0_SPAN) as usize))
}

/// Usable 1:1 BAR1 VRAM bytes and total BAR1 identity page-table bytes (`PD1..PD3`, `PD0[n_pd0]`,
/// plus the 4 KiB doorbell small-PT on MMU v3) for `bar1_identity`.
pub const fn bar1_usable_and_pt_bytes(
    bar1_size: u64,
    fb_length: u64,
    v3: bool,
) -> Option<(u64, u64)> {
    let Some((len, n_pd0)) = bar1_identity_extent(bar1_size, fb_length) else {
        return None;
    };
    let doorbell_bytes = if v3 { BAR1_DOORBELL_SLOT } else { 0 };
    let Some(usable) = len.checked_sub(doorbell_bytes) else {
        return None;
    };
    if usable == 0 {
        return None;
    }
    let pt_pages = (if v3 { 4u64 } else { 2u64 }) + (n_pd0 as u64);
    Some((usable, pt_pages << 12))
}

/// VRAM-resident GR0 global context buffers: `(buffer_id, fifo_engine_id)` matching 580.178.04
/// `NV0080_CTRL_FIFO_GET_ENGINE_CONTEXT_PROPERTIES_ENGINE_ID_GRAPHICS_*` (`ctrl0080fifo.h:138-145`)
/// allocated by `kgraphicsAllocGrGlobalCtxBuffers_TU102` (`kgraphics_tu102.c:150-180`) and
/// `kgraphicsAllocGrGlobalCtxBuffers_GM200` (`kgraphics_gm200.c:71-95, 156-313`). FECS event buffer
/// (`0x17`) lives in system memory (`kernel_graphics.c:181`) and is excluded here.
pub const GR_GLOBAL_VRAM_SLOTS: [(usize, usize); 6] = [
    (3, 0x11),  // BUNDLE_CB
    (4, 0x12),  // PAGEPOOL_GLOBAL
    (5, 0x13),  // ATTRIBUTE_CB
    (6, 0x14),  // RTV_CB_GLOBAL
    (10, 0x18), // PRIV_ACCESS_MAP
    (11, 0x18), // UNRESTRICTED_PRIV_ACCESS_MAP
];

const fn checked_align_up(v: u64, a: u64) -> Option<u64> {
    match v.checked_add(a - 1) {
        Some(s) => Some(s & !(a - 1)),
        None => None,
    }
}

const fn checked_page_align(raw: u64) -> Option<u64> {
    let clamped = if raw < GSP_PAGE { GSP_PAGE } else { raw };
    clamped.checked_next_power_of_two()
}

const fn gr_global_slot_geom(gr_size: &[u32], gr_align: &[u32], eng: usize) -> (u64, u64) {
    if eng >= gr_size.len() || eng >= gr_align.len() || gr_size[eng] == 0 {
        return (0, 0);
    }
    let sz = align_up(gr_size[eng] as u64, GSP_PAGE);
    let Some(eff_align) = checked_page_align(gr_align[eng] as u64) else {
        return (0, 0);
    };
    (sz, eff_align)
}

/// Computes the monotonic byte span `end - base` required to place every non-zero buffer in `order`
/// (from [`gr_global_alloc_order`]) at its aligned address starting at `base`, including both any
/// initial alignment padding from `base` and all inter-buffer alignment padding.
///
/// Because `Ga10xMem::alloc` uses first-fit from `int_floor`, any pool whose free prefix
/// `[int_floor, int_top - bar1_pt_bytes)` is at least `gr_global_order_span(order, int_floor)` is
/// guaranteed to place every GR0 global buffer without `ENOMEM`.
pub const fn gr_global_order_span(order: [(usize, u64, u64); 6], base: u64) -> Option<u64> {
    let mut cursor = base;
    let mut i = 0;
    while i < order.len() {
        let (_, sz, eff_align) = order[i];
        if sz != 0 {
            let Some(pow2_align) = checked_page_align(eff_align) else {
                return None;
            };
            let Some(aligned_sz) = checked_align_up(sz, GSP_PAGE) else {
                return None;
            };
            let Some(start) = checked_align_up(cursor, pow2_align) else {
                return None;
            };
            let Some(end) = start.checked_add(aligned_sz) else {
                return None;
            };
            cursor = end;
        }
        i += 1;
    }
    Some(cursor - base)
}

/// Computes `(aligned_span_bytes, max_eff_align)` for the 6 VRAM-resident GR0 global buffers
/// queried from `NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_CONTEXT_BUFFERS_INFO` (`0x20800a32`),
/// simulated in the exact [`gr_global_alloc_order`] sequence from a `max_eff_align`-aligned base.
///
/// Each non-zero buffer's size is rounded up to 4 KiB and its alignment is normalized the same way
/// `Ga10xMem::alloc` rounds (`align.max(4 KiB).next_power_of_two()`). Inter-buffer alignment
/// padding (for example, two 4 KiB globals that each require 32 MiB alignment) is included in
/// `aligned_span_bytes`. Zero-sized buffers are skipped so unused slots cannot inflate alignment.
pub const fn gr_global_vram_footprint(gr_size: &[u32], gr_align: &[u32]) -> (u64, u64) {
    let order = gr_global_alloc_order(gr_size, gr_align);
    let max_align = if order[0].1 != 0 { order[0].2 } else { 0 };
    let span = match gr_global_order_span(order, 0) {
        Some(s) => s,
        None => u64::MAX,
    };
    (span, max_align)
}

/// Returns the 6 VRAM-resident GR0 global buffers `(buffer_id, aligned_size, eff_align)` sorted by
/// descending `(eff_align, aligned_size)` so large-alignment buffers (such as GB205's 50 MiB
/// Attribute CB) allocate first at `int_floor + 0` with zero alignment padding waste.
pub const fn gr_global_alloc_order(gr_size: &[u32], gr_align: &[u32]) -> [(usize, u64, u64); 6] {
    let mut out = [(0usize, 0u64, 0u64); 6];
    let mut i = 0;
    while i < GR_GLOBAL_VRAM_SLOTS.len() {
        let (id, eng) = GR_GLOBAL_VRAM_SLOTS[i];
        let (sz, eff_align) = gr_global_slot_geom(gr_size, gr_align, eng);
        out[i] = (id, sz, eff_align);
        i += 1;
    }
    // Insertion sort descending by (eff_align, sz).
    let mut j = 1;
    while j < out.len() {
        let key = out[j];
        let mut k = j;
        while k > 0 {
            let prev = out[k - 1];
            if prev.2 < key.2 || (prev.2 == key.2 && prev.1 < key.1) {
                out[k] = prev;
                k -= 1;
            } else {
                break;
            }
        }
        out[k] = key;
        j += 1;
    }
    out
}

/// Inputs to [`plan_internal_vram_split`] gathered from `GET_GSP_STATIC_INFO`, PCI BAR1 geometry,
/// and `0x20800a32`/`0x20800a2a`/`0x20800a48` before initializing `Ga10xMem`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InternalVramSpec {
    pub heap_base: u64,
    pub heap_limit: u64,
    pub bar1_usable: u64,
    /// Effective downward VRAM limit in MiB (`vram_limit_mb` / `vram_limit_mb_map`; `0` = uncapped).
    /// Evaluated against bottom-of-BAR1 placement guards (falling back to top-of-heap when the
    /// capped client range cannot satisfy them) and applied to the returned `client_last`, while
    /// the internal pool remains sized from the physical heap.
    pub vram_limit_mb: u32,
    /// Alignment-padded GR0 global VRAM span from [`gr_global_vram_footprint`] in exact
    /// [`gr_global_alloc_order`] sequence from a `gr_global_max_align`-aligned base.
    pub gr_global_bytes: u64,
    pub gr_global_max_align: u64,
    pub gr_ctx_bytes: u64,
    pub bar1_pt_bytes: u64,
    pub has_display: bool,
}

/// Partition of `[heap_base, heap_limit]` into the kernel-side internal pool `[int_floor, int_top)`
/// and the user client video heap `[client_base, client_last]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InternalVramPlan {
    pub int_floor: u64,
    pub int_top: u64,
    pub client_base: u64,
    pub client_last: u64,
    pub internal_bytes: u64,
}

impl InternalVramPlan {
    /// True when `[int_floor, int_top)` lies entirely inside the 1:1 BAR1 VRAM window, allowing
    /// write-combining BAR1 page-table access (`Ga10xMem::pt_wc`).
    pub const fn pt_wc_eligible(self, bar1_usable: u64) -> bool {
        self.int_top <= bar1_usable
    }
}

/// Sizes and places the kernel-side internal VRAM pool `[int_floor, int_top)` from queried boot
/// footprints rather than a static 128–512 MiB slice:
///
/// - `req_align = gr_global_max_align.max(4 KiB).next_power_of_two()` (0 when `gr_global_bytes == 0`)
/// - `pool_align = req_align.clamp(2 MiB, 64 MiB)`
/// - `floor_pad = req_align.saturating_sub(pool_align)` (0 for alignments `<= 64 MiB`; worst-case
///   initial alignment padding from a `pool_align`-aligned `int_floor` otherwise)
/// - `fixed = align_up(gr_global_bytes, 4 KiB) + floor_pad + align_up(bar1_pt_bytes, 4 KiB)`
///   `+ (64 KiB if has_display else 0) + 64 KiB /* CE scrub + boot margin */`
/// - `headroom = (40 * gr_ctx_bytes + heap / 512).clamp(24 MiB, 256 MiB)` (heuristic sizing
///   target for GR context sets and kernel VAS page tables, not a capacity guarantee or admission
///   limit: clamping to `[24 MiB, 256 MiB]` means larger context sets or denser 4 KiB page-table
///   workloads can still exhaust the pool earlier)
/// - `raw_internal = align_up(fixed + headroom, 2 MiB)`
///
/// Placement policy:
/// - On fixed small-BAR1 GPUs (`bar1_usable < align_down(heap_limit + 1, 2 MiB)`), places the pool
///   at `[align_up(heap_base, pool_align), bot_top)` when the effective (`vram_limit_mb`-clamped)
///   client range `[bot_top, eff_client_last]` still leaves `>= raw_internal` client bytes and at
///   least 128 MiB of CPU-visible BAR1 (`min(bar1_usable, eff_client_last + 1) - bot_top >= 128 MiB`)
///   for client mappings and display scanout. This unlocks `pt_wc = true` on fixed-256 MiB BAR1 GPUs
///   (intentional trade-off under `vram_limit_mb`: crossing the 128 MiB client-BAR1 threshold moves
///   the pool from top-of-heap into `[bot_floor, bot_top)`, trading that lower span for `pt_wc`).
/// - Otherwise (ReBAR GPUs where top-of-heap already satisfies `int_top <= bar1_usable`, large
///   Attribute CB / tiny BAR1 GPUs, or low `vram_limit_mb` ceilings that would violate the bottom
///   guards), places the pool at `[align_down(top - raw_internal, pool_align), top)` with
///   `client_base = heap_base` and `client_last` clamped by `vram_limit_mb`.
///
/// Returns `None` if the heap is malformed, overflows, cannot leave at least `internal_bytes`
/// of physical client VRAM, or `vram_limit_mb` clamps below `client_base`.
pub const fn plan_internal_vram_split(spec: InternalVramSpec) -> Option<InternalVramPlan> {
    const MIB: u64 = 1 << 20;
    const PAGE_2M: u64 = 2 * MIB;
    const DISP_INSTMEM_BYTES: u64 = 0x1_0000;
    const SCRUB_AND_MARGIN_BYTES: u64 = 0x1_0000;
    const GR_CTX_HEADROOM_SLOTS: u64 = 40;
    const MIN_HEADROOM_BYTES: u64 = 24 * MIB;
    const MAX_HEADROOM_BYTES: u64 = 256 * MIB;
    const MAX_POOL_ALIGN: u64 = 64 * MIB;
    const MIN_CLIENT_BAR1_HEADROOM: u64 = 128 * MIB;

    if spec.heap_limit < spec.heap_base {
        return None;
    }
    let Some(heap_end) = spec.heap_limit.checked_add(1) else {
        return None;
    };
    let heap = heap_end - spec.heap_base;

    let req_align = if spec.gr_global_bytes == 0 || spec.gr_global_max_align == 0 {
        0
    } else {
        let Some(pow2) = checked_page_align(spec.gr_global_max_align) else {
            return None;
        };
        pow2
    };
    let pool_align = if req_align > MAX_POOL_ALIGN {
        MAX_POOL_ALIGN
    } else if req_align < PAGE_2M {
        PAGE_2M
    } else {
        req_align
    };
    let floor_pad = req_align.saturating_sub(pool_align);

    let Some(gr_global) = checked_align_up(spec.gr_global_bytes, GSP_PAGE) else {
        return None;
    };
    let Some(gr_global) = gr_global.checked_add(floor_pad) else {
        return None;
    };
    let Some(bar1_pts) = checked_align_up(spec.bar1_pt_bytes, GSP_PAGE) else {
        return None;
    };
    let disp = if spec.has_display {
        DISP_INSTMEM_BYTES
    } else {
        0
    };
    let Some(fixed) = gr_global.checked_add(bar1_pts) else {
        return None;
    };
    let Some(fixed) = fixed.checked_add(disp) else {
        return None;
    };
    let Some(fixed) = fixed.checked_add(SCRUB_AND_MARGIN_BYTES) else {
        return None;
    };

    let raw_headroom = spec
        .gr_ctx_bytes
        .saturating_mul(GR_CTX_HEADROOM_SLOTS)
        .saturating_add(heap / 512);
    let headroom = if raw_headroom < MIN_HEADROOM_BYTES {
        MIN_HEADROOM_BYTES
    } else if raw_headroom > MAX_HEADROOM_BYTES {
        MAX_HEADROOM_BYTES
    } else {
        raw_headroom
    };

    let Some(sum) = fixed.checked_add(headroom) else {
        return None;
    };
    let Some(raw_internal) = checked_align_up(sum, PAGE_2M) else {
        return None;
    };

    let top = align_down(heap_end, PAGE_2M);

    // Fixed small-BAR1 GPUs: place the internal pool at the bottom of the BAR1-visible heap when
    // it fits inside BAR1 and the effective (vram_limit_mb-clamped) client range still leaves
    // >= 128 MiB of CPU-visible BAR1 and >= raw_internal client bytes.
    if spec.bar1_usable < top {
        // Never include physical address 0 in the internal pool (`0` is the absent sentinel in
        // `ga10x_mem`/`ga10x_objects`); align up from at least 1 so `bot_floor >= pool_align > 0`.
        let min_bot_floor = if spec.heap_base == 0 {
            1
        } else {
            spec.heap_base
        };
        if let Some(bot_floor) = checked_align_up(min_bot_floor, pool_align) {
            if let Some(bot_top) = bot_floor.checked_add(raw_internal) {
                if let Some(eff_client_last) = crate::mmu::vram::clamp_client_heap_last(
                    bot_top,
                    spec.heap_limit,
                    spec.vram_limit_mb,
                ) {
                    if let Some(eff_client_end) = eff_client_last.checked_add(1) {
                        let eff_bar1_usable = if spec.bar1_usable < eff_client_end {
                            spec.bar1_usable
                        } else {
                            eff_client_end
                        };
                        if bot_top <= eff_bar1_usable
                            && eff_bar1_usable - bot_top >= MIN_CLIENT_BAR1_HEADROOM
                            && heap >= raw_internal.saturating_mul(2)
                            && eff_client_end - bot_top >= raw_internal
                        {
                            return Some(InternalVramPlan {
                                int_floor: bot_floor,
                                int_top: bot_top,
                                client_base: bot_top,
                                client_last: eff_client_last,
                                internal_bytes: raw_internal,
                            });
                        }
                    }
                }
            }
        }
    }

    // Top-of-heap placement (ReBAR GPUs already satisfy int_top <= bar1_usable, and small-BAR1 or
    // vram_limit_mb-capped GPUs that do not meet the bottom-placement guards fall back cleanly here).
    let Some(unaligned_floor) = top.checked_sub(raw_internal) else {
        return None;
    };
    let int_floor = align_down(unaligned_floor, pool_align);
    if int_floor <= spec.heap_base {
        return None;
    }
    let internal_bytes = top - int_floor;
    let client_bytes = int_floor - spec.heap_base;
    if internal_bytes == 0
        || client_bytes < internal_bytes
        || heap < internal_bytes.saturating_mul(2)
    {
        return None;
    }
    let Some(client_last) =
        crate::mmu::vram::clamp_client_heap_last(spec.heap_base, int_floor - 1, spec.vram_limit_mb)
    else {
        return None;
    };
    Some(InternalVramPlan {
        int_floor,
        int_top: top,
        client_base: spec.heap_base,
        client_last,
        internal_bytes,
    })
}

const fn bar1_probe_page_fits(
    va: u64,
    client_base: u64,
    client_last: u64,
    mapped_len: u64,
) -> bool {
    if (va & 0xfff) != 0 || va < client_base {
        return false;
    }
    match va.checked_add(0x1000) {
        Some(end) => end <= mapped_len && end - 1 <= client_last,
        None => false,
    }
}

/// Chooses the 4 KiB page for the BAR1/BAR0 loopback check inside `[client_base, client_last]`
/// and `[0, mapped_len)`. Keeps the second client page (`client_base + 4 KiB`) when it fits;
/// otherwise falls back to the first page (`client_base`) when it is 4 KiB-aligned and wholly
/// inside both the client range and BAR1.
pub const fn bar1_probe_va(client_base: u64, client_last: u64, mapped_len: u64) -> Option<u64> {
    if let Some(second) = client_base.checked_add(0x1000)
        && bar1_probe_page_fits(second, client_base, client_last, mapped_len)
    {
        return Some(second);
    }
    if bar1_probe_page_fits(client_base, client_base, client_last, mapped_len) {
        Some(client_base)
    } else {
        None
    }
}

pub const VF_MMU_INVALIDATE: u32 = 0xb8_30b0;

#[derive(Clone, Copy)]
pub enum VfTlbInvalidate {
    AllPdbs,
    VideoPdb(u64),
    TuringBar1(u64),
    AmpereBar1(u64),
}

impl VfTlbInvalidate {
    /// BAR1 invalidates select the VRAM PDB and HUBTLB. Turing additionally sets
    /// SYSMEMBAR and global ACK for downgrades; Ampere's barrier callback is a no-op.
    /// The normal BAR1 VAS selects NON_LINK_TLBS via gvaspaceInvalidateTlb_IMPL.
    /// (580.178.04: _nv040843rm, _nv040942rm, _nv040948rm/_nv040944rm, _nv040664rm).
    pub fn issue<E>(
        self,
        wait: impl Fn() -> core::result::Result<(), E>,
        mut write: impl FnMut(u32, u32),
    ) -> core::result::Result<(), E> {
        const PDB: u32 = 0xb8_30a0;
        const UPPER_PDB: u32 = 0xb8_30a4;
        const TRIGGER_ALL_VA: u32 = 0x8000_0001;
        const ALL_PDBS: u32 = 1 << 1;
        const HUBTLB_ONLY: u32 = 1 << 2;
        const NON_LINK_TLBS: u32 = 2 << 15;

        let (pdb, command) = match self {
            Self::AllPdbs => (None, TRIGGER_ALL_VA | ALL_PDBS),
            Self::VideoPdb(pdb) => (Some(pdb), TRIGGER_ALL_VA),
            Self::TuringBar1(pdb) => (Some(pdb), crate::mmu::bar1_setup::INVALIDATE_ENTRIES),
            Self::AmpereBar1(pdb) => (Some(pdb), TRIGGER_ALL_VA | HUBTLB_ONLY | NON_LINK_TLBS),
        };
        wait()?;
        if let Some(pdb) = pdb {
            // ADDR starts at bit 4, with VRAM aperture (bit 1) clear.
            write(PDB, ((pdb >> 12) as u32) << 4);
            write(UPPER_PDB, ((pdb >> 40) as u32) & 0xf_ffff);
        }
        write(VF_MMU_INVALIDATE, command);
        wait()
    }
}

/// `NV_UFLUSH_FB_FLUSH`: writing 1 starts an FB flush, which is busy while bits 1:0 are set.
pub const UFLUSH_FB_FLUSH: u32 = 0x7_0000;
const FB_FLUSH_BUSY: u32 = 0b11;
const FB_FLUSH_FAST_READS: u32 = 1000;
/// Stock polls the `NV_UFLUSH_*` busy bits until `GPU_TIMEOUT_DEFAULT` (seconds), not for a read count
/// (`kmemsysDoCacheOp_GM107`).
const FB_FLUSH_TIMEOUT_US: u64 = 100_000;

/// Waits for an FB flush started by writing 1 to [`UFLUSH_FB_FLUSH`]: [`FB_FLUSH_FAST_READS`] reads without the
/// clock, then up to [`FB_FLUSH_TIMEOUT_US`] with `pause` between reads. The second loop is the kernel's
/// `poll_busy`, taken here so host tests can drive the clock. Returns `false` if the flush is still busy.
pub fn fb_flush_wait(
    mut read: impl FnMut() -> u32,
    mut now_ns: impl FnMut() -> u64,
    mut pause: impl FnMut(),
) -> bool {
    for _ in 0..FB_FLUSH_FAST_READS {
        if read() & FB_FLUSH_BUSY == 0 {
            return true;
        }
    }
    let end = now_ns() + FB_FLUSH_TIMEOUT_US * 1000;
    loop {
        if read() & FB_FLUSH_BUSY == 0 {
            return true;
        }
        if now_ns() > end {
            return read() & FB_FLUSH_BUSY == 0;
        }
        pause();
    }
}

/// Hopper+ `NV_XAL_EP_ZB_UFLUSH_FB_FLUSH` (`XAL_BASE 0x10f000 + 0x800`) and
/// `NV_XAL_EP_ZB_UFLUSH_FB_FLUSH_COMPLETED` (`0x10f000 + 0x804`), derived from stock 580.178.04
/// `kbusSendSysmembarSingleWithXalUflush_GH100` (`kern_bus_gh100.c:3100-3160`,
/// `dev_nv_xal_ep_zb.h:36-44`, `dev_nv_xal_zb_addendum.h:29`).
pub const XAL_UFLUSH_FB_FLUSH: u32 = 0x10_f800;
pub const XAL_UFLUSH_FB_FLUSH_COMPLETED: u32 = 0x10_f804;
pub const XAL_UFLUSH_TOKEN_MASK: u32 = 0x7fff_ffff;
pub const XAL_UFLUSH_STATUS_BUSY: u32 = 1 << 31;
pub const XAL_UFLUSH_MAX_OUTSTANDING: u32 = 140;
/// `NV2080_CTRL_CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR` (0-byte payload), sent by stock 580.178.04
/// `kbusSendSysmembarSingle_KERNEL` (`kern_bus.c:433-447`) on GH100, GB100, and GB102.
pub const CMD_INTERNAL_BUS_FLUSH_WITH_SYSMEMBAR: u32 = 0x2080_0a70;

/// Per-chip sysmembar flush mechanism matching stock 580.178.04 `kbusSendSysmembarSingle`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysmembarFlush {
    /// Turing, Ampere, Ada (`NV_UFLUSH_FB_FLUSH` `0x70000`).
    LegacyUflush = 0,
    /// GB10B, GB10C, GB110, GB112, GB20x, GB20B, GB20C, Rubin (`0x10f800`/`0x10f804`).
    XalUflush = 1,
    /// GH100, GB100, GB102 (`kbusSendSysmembarSingle_KERNEL` -> GSP control `0x2080_0a70`).
    GspControl = 2,
}

impl SysmembarFlush {
    /// Selects the stock 580.178.04 `kbusSendSysmembarSingle` transport for `boot`.
    pub const fn for_boot(boot: crate::gpu::chip_arch::BootId) -> Self {
        use crate::gpu::chip_arch::ArchFamily;
        match (boot.arch_family(), boot.implementation) {
            // GH100 (0x18:0), GB100 (0x1a:0), GB102 (0x1a:2): kbusSendSysmembarSingle_KERNEL.
            (Some(ArchFamily::Hopper), 0x0) | (Some(ArchFamily::Blackwell1), 0x0 | 0x2) => {
                Self::GspControl
            }
            // GB10B/GB10C/GB110/GB112, GB20x/GB20B/GB20C, Rubin: direct XAL UFLUSH 0x10f800/0x10f804.
            (
                Some(
                    ArchFamily::Hopper
                    | ArchFamily::Blackwell1
                    | ArchFamily::Blackwell2
                    | ArchFamily::Rubin,
                ),
                _,
            ) => Self::XalUflush,
            _ => Self::LegacyUflush,
        }
    }
}

/// Returns `true` when `completed_raw` (read from [`XAL_UFLUSH_FB_FLUSH_COMPLETED`]) indicates
/// the flush started by `start_token` has completed (status bit 31 clear, or token distance
/// past [`XAL_UFLUSH_MAX_OUTSTANDING`]). Bus-loss (`u32::MAX`) is never treated as done.
pub const fn xal_uflush_completed(start_token: u32, completed_raw: u32) -> bool {
    if completed_raw == u32::MAX {
        return false;
    }
    if completed_raw & XAL_UFLUSH_STATUS_BUSY == 0 {
        return true;
    }
    let completed = completed_raw & XAL_UFLUSH_TOKEN_MASK;
    (start_token.wrapping_sub(completed) & XAL_UFLUSH_TOKEN_MASK) > XAL_UFLUSH_MAX_OUTSTANDING
}

/// Hopper/Blackwell sysmembar wait (`kbusSendSysmembarSingleWithXalUflush_GH100`):
/// takes `start_raw` read from [`XAL_UFLUSH_FB_FLUSH`], then polls [`XAL_UFLUSH_FB_FLUSH_COMPLETED`]
/// until [`xal_uflush_completed`], timeout, or bus loss (`u32::MAX`).
pub fn xal_fb_flush_wait(
    start_raw: u32,
    mut read_completed: impl FnMut() -> u32,
    mut now_ns: impl FnMut() -> u64,
    mut pause: impl FnMut(),
) -> bool {
    if start_raw == u32::MAX {
        return false;
    }
    let start_token = start_raw & XAL_UFLUSH_TOKEN_MASK;
    for _ in 0..FB_FLUSH_FAST_READS {
        let raw = read_completed();
        if raw == u32::MAX {
            return false;
        }
        if xal_uflush_completed(start_token, raw) {
            return true;
        }
    }
    let end = now_ns() + FB_FLUSH_TIMEOUT_US * 1000;
    loop {
        let raw = read_completed();
        if raw == u32::MAX {
            return false;
        }
        if xal_uflush_completed(start_token, raw) {
            return true;
        }
        if now_ns() > end {
            return xal_uflush_completed(start_token, read_completed());
        }
        pause();
    }
}

/// Which invalidate a BAR1 change uses. All-zero is [`Self::AllPdbs`], so a zeroed
/// `Ga10xMem` stays on the generic invalidate.
///
/// Turing uses [`VfTlbInvalidate::TuringBar1`]. GA10x (`ArchFamily::Ampere` with
/// `implementation != 0`) uses [`VfTlbInvalidate::AmpereBar1`]. GA100 and every other
/// family stay generic. The root write rebinds only for `Ampere`
/// (`kbusBar1InstBlkBind_TU102`, 580.178.04: `_nv039291rm`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bar1Invalidate {
    AllPdbs = 0,
    Turing = 1,
    Ampere = 2,
}

type Bar1Result = core::result::Result<(), i32>;

impl Bar1Invalidate {
    /// One arch dispatch for the root write and any later BAR1 invalidate.
    pub const fn from_boot(chip: crate::gpu::chip_arch::BootId) -> Self {
        use crate::gpu::chip_arch::ArchFamily;
        match chip.arch_family() {
            Some(ArchFamily::Turing) => Self::Turing,
            // GA100 (implementation 0) keeps the generic invalidate. GA10x does not.
            Some(ArchFamily::Ampere) if chip.implementation != 0 => Self::Ampere,
            _ => Self::AllPdbs,
        }
    }

    /// Invalidates BAR1 translations without rebinding the instance block.
    pub fn issue(self, io: &impl Bar1RootIo, pdb: u64) -> Bar1Result {
        let command = match self {
            Self::Turing => VfTlbInvalidate::TuringBar1(pdb),
            Self::Ampere => VfTlbInvalidate::AmpereBar1(pdb),
            Self::AllPdbs => VfTlbInvalidate::AllPdbs,
        };
        command.issue(
            || io.invalidate_wait(),
            |reg, value| io.write_reg(reg, value),
        )
    }

    /// Reject a saved Turing or GA10x root if either DWORD reads as all ones.
    pub const fn root_entry_readable(self, entry: u64) -> bool {
        match self {
            Self::AllPdbs => true,
            Self::Turing | Self::Ampere => {
                entry as u32 != u32::MAX && (entry >> 32) as u32 != u32::MAX
            }
        }
    }

    fn update_bar1_root(
        self,
        io: &impl Bar1RootIo,
        root: u64,
        entry: u64,
        fb_len: u64,
    ) -> Bar1Result {
        io.write_root(root, entry);
        // Drain the PRAMIN writes before rebinding or invalidating.
        if self == Self::AllPdbs {
            let _ = io.read_fb32(root);
        } else if io.read_root(root) != entry {
            return Err(EIO);
        }
        if matches!(self, Self::Ampere) {
            rebind_bar1(io, root, fb_len)?;
        }
        self.issue(io, root)
    }

    /// Restore the old root if either installation or verification fails.
    /// Return the original error and the rollback result separately.
    pub fn replace_bar1_root(
        self,
        io: &impl Bar1RootIo,
        root: u64,
        old: u64,
        new: u64,
        fb_len: u64,
        verify: impl FnOnce() -> Bar1Result,
    ) -> core::result::Result<(), (i32, Bar1Result)> {
        if let Err(e) = self
            .update_bar1_root(io, root, new, fb_len)
            .and_then(|()| verify())
        {
            return Err((e, self.update_bar1_root(io, root, old, fb_len)));
        }
        Ok(())
    }
}

const EIO: i32 = -5;
const ETIMEDOUT: i32 = -110;

/// Re-fetch the enabled video-memory instance block, which must name this PDB.
fn rebind_bar1(io: &impl Bar1RootIo, root: u64, fb_len: u64) -> Bar1Result {
    const BLOCK: u32 = 0xb8_0f40;
    let value = io.read_reg(BLOCK);
    let block = u64::from(value & 0x0fff_ffff) << 12;
    if value >> 31 != 1 || (value >> 28) & 3 != 0 || block + 0x208 > fb_len {
        return Err(EIO);
    }
    let pdb = (u64::from(io.read_fb32(block + 0x204)) << 32)
        | u64::from(io.read_fb32(block + 0x200) & 0xffff_f000);
    if pdb != root {
        return Err(EIO);
    }
    // A prior timed-out bind may still be pending when rollback gets here.
    wait_bind_idle(io)?;
    io.write_reg(BLOCK, value);
    io.flush_writes();
    wait_bind_idle(io)
}

fn wait_bind_idle(io: &impl Bar1RootIo) -> Bar1Result {
    const STATUS: u32 = 0xb8_0f50;
    let mut pri = false;
    let done = io.poll_bind(|| {
        let status = io.read_reg(STATUS);
        pri = crate::gpu::gr_golden::is_pri_error(status);
        pri || status & 3 == 0
    });
    if pri {
        Err(EIO)
    } else if done {
        Ok(())
    } else {
        Err(ETIMEDOUT)
    }
}

/// Mockable BAR1 root write, instance-block bind, and invalidate.
pub trait Bar1RootIo {
    fn read_reg(&self, reg: u32) -> u32;
    fn write_reg(&self, reg: u32, value: u32);
    /// `osFlushCpuWriteCombineBuffer` after the instance-block write.
    fn flush_writes(&self);
    fn read_fb32(&self, addr: u64) -> u32;
    fn read_root(&self, addr: u64) -> u64;
    fn write_root(&self, addr: u64, entry: u64);
    fn poll_bind(&self, done: impl FnMut() -> bool) -> bool;
    fn invalidate_wait(&self) -> Bar1Result;
}

#[cfg(test)]
#[path = "ga10x_gsp_bar1_tests.rs"]
mod bar1_tests;

/// How much of the video memory `[at, end)` to zero next through a BAR1 window that shows `[0, mapped)` 1:1: up to the
/// next multiple of 16 MiB, so that one mapping stays small. `None`: nothing left that the window shows.
pub const fn bar1_zero_len(at: u64, end: u64, mapped: u64) -> Option<u64> {
    const CHUNK: u64 = 16 << 20;
    let end = if end < mapped { end } else { mapped };
    if at >= end {
        return None;
    }
    let (left, chunk) = (end - at, CHUNK - at % CHUNK);
    Some(if left < chunk { left } else { chunk })
}

/// Zeroes the full `[phys, phys + bytes)` VRAM range using `bar1_zero` for the fast 1:1 BAR1
/// prefix below `bar1_mapped` and `bar0_fill` for both BAR1 fallbacks and any tail at or above
/// `bar1_mapped`. Fails closed on alignment/overflow errors or if `bar0_fill` fails.
pub fn zero_vram_range<E>(
    phys: u64,
    bytes: u64,
    bar1_mapped: u64,
    einval: E,
    mut bar1_zero: impl FnMut(u64, u64) -> bool,
    mut bar0_fill: impl FnMut(u64, u64) -> core::result::Result<(), E>,
) -> core::result::Result<(), E> {
    if (phys & 3) != 0 || (bytes & 3) != 0 {
        return Err(einval);
    }
    let (mut at, end) = (phys, phys.checked_add(bytes).ok_or(einval)?);
    while let Some(len) = bar1_zero_len(at, end, bar1_mapped) {
        if !bar1_zero(at, len) {
            bar0_fill(at, len)?;
        }
        at += len;
    }
    if at < end {
        bar0_fill(at, end - at)?;
    }
    Ok(())
}

/// Main GR context buffer size matching 580.178.04 `kgraphicsGetMainCtxBufferSize_IMPL`
/// (`bIncludeSubctxHeader = true`): when per-subcontext headers are supported (`0x20800a48`),
/// round `gr_size[0]` (`0x20800a32`) up to 4 KiB and append `max_subctx * 4 KiB`
/// (`0x20800a2a` offset `0x164`, `NV2080_CTRL_GR_INFO_INDEX_MAX_SUBCTX_COUNT`).
pub const fn main_ctx_buffer_size(base_size: u32, max_subctx: u32, per_subctx_header: bool) -> u64 {
    let base = base_size as u64;
    if per_subctx_header {
        align_up(base, GSP_PAGE) + ((max_subctx as u64) << 12)
    } else {
        base
    }
}

// ---- VBIOS: where FWSEC is ----

/// The FWSEC descriptor's place in the VBIOS read through the PROM window (nouveau `nvbios` + `nvkm_gsp_fwsec`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VbiosFwsec {
    /// Size of PCI image 0; addresses past it are in the expansion image (type 0xe0).
    pub image0_size: u32,
    /// Offset of the first type-0xe0 image in the ROM, 0 = none.
    pub imaged_addr: u32,
    /// Offset of `FALCON_UCODE_DESC_V3` of FWSEC (application 0x85 of the falcon ucode table), raw ROM offset.
    pub desc: u32,
}

impl VbiosFwsec {
    /// A VBIOS address as the BIT tables give it, as a ROM offset (nouveau `nvbios_addr`).
    pub fn translate(&self, a: u32) -> u32 {
        if a >= self.image0_size && self.imaged_addr != 0 {
            (a - self.image0_size).saturating_add(self.imaged_addr)
        } else {
            a
        }
    }

    fn rd8(&self, rom: &[u8], a: u32) -> Result<u8> {
        rd8(rom, self.translate(a) as usize)
    }

    fn rd16(&self, rom: &[u8], a: u32) -> Result<u16> {
        Ok(u16::from(self.rd8(rom, a)?) | u16::from(self.rd8(rom, a.wrapping_add(1))?) << 8)
    }

    fn rd32(&self, rom: &[u8], a: u32) -> Result<u32> {
        Ok(u32::from(self.rd16(rom, a)?) | u32::from(self.rd16(rom, a.wrapping_add(2))?) << 16)
    }
}

const ROM_SIG: u16 = 0xaa55;
const NPDE: u32 = 0x4544_504e;
/// `FALCON_UCODE_ENTRY_APPID_FIRMWARE_SEC_LIC` and `_FWSEC_PROD`: the production entries
/// `s_vbiosParseFwsecUcodeDescFromBit` accepts.
const FALCON_APP_FWSEC: [u8; 2] = [0x05, 0x85];

/// Where the PCI ROM image starts in the PROM. Some boards (A100 PCIe) wrap the PROM in an `"NVGI"` header and put
/// the first `0x55aa` image at a later 512-byte boundary; every other PROM starts with the image at 0. `rd32` reads
/// the little-endian word at a 4-byte-aligned PROM offset below `len`.
pub fn pci_rom_offset(rd32: impl Fn(usize) -> u32, len: usize) -> usize {
    if len < 4 || rd32(0) != u32::from_le_bytes(*b"NVGI") {
        return 0;
    }
    (0x200..=len - 4)
        .step_by(0x200)
        .find(|&o| rd32(o) & 0xffff == u32::from(ROM_SIG))
        .unwrap_or(0)
}

/// Walks the PCI images, finds the BIT table, its falcon-ucode table (`'p'` version 2) and FWSEC's descriptor in
/// it. A truncated image record ends the image walk; the BIT entries and the falcon table entries are each checked
/// to fit before they are read.
pub fn find_fwsec(rom: &[u8]) -> Result<VbiosFwsec> {
    find_fwsec_inner(rom, None)
}

/// Like [`find_fwsec`], but filters BIT FWSEC entries to V2 (`want_v2 = true`, Turing) or V3
/// (`want_v2 = false`, Ampere/Ada+) so a GA10x VBIOS carrying both descriptors never selects V2.
pub fn find_fwsec_for_arch(rom: &[u8], want_v2: bool) -> Result<VbiosFwsec> {
    find_fwsec_inner(rom, Some(want_v2))
}

/// Selects the FWSEC descriptor for `family`, returning `(vbios_fwsec, is_v2)`:
/// - Turing falcons (`Tu10x`, `Tu11x` and `Ga100`, [`uses_tu_falcons`]): V2 only. `kgspExecuteHsFalcon_TU102`
///   (580.178.04 `kernel_gsp_falcon_tu102.c`), the entry of all three in the HAL table, starts a V2 ucode through
///   the generic bootloader (`BOOT_WITH_LOADER`) and answers `NV_ERR_NOT_SUPPORTED` for a V3 one (`BOOT_FROM_HS`,
///   `s_vbiosFillFlcnUcodeFromDescV3`). A V3 entry is skipped, so a PROM with only V3 gives `NotFound`.
/// - GA10x / AD10x+: V3 only (never selects V2 when a dual-descriptor VBIOS carries both).
pub fn find_fwsec_for_family(
    rom: &[u8],
    family: GspFirmwareChipFamily,
) -> Result<(VbiosFwsec, bool)> {
    let v2 = uses_tu_falcons(family);
    find_fwsec_for_arch(rom, v2).map(|v| (v, v2))
}

fn find_fwsec_inner(rom: &[u8], want_v2: Option<bool>) -> Result<VbiosFwsec> {
    if rd16(rom, 0)? != ROM_SIG {
        return Err(Error::BadMagic);
    }
    let mut v = VbiosFwsec::default();
    let mut b = 0usize;
    for i in 0..16 {
        let Ok(sig) = rd16(rom, b) else { break };
        if sig != 0xaa55 && sig != 0xbb77 && sig != 0x4e56 {
            break;
        }
        let image = (|| -> Result<(u32, u8, bool)> {
            let p = b
                .checked_add(usize::from(rd16(
                    rom,
                    b.checked_add(0x18).ok_or(Error::Truncated)?,
                )?))
                .ok_or(Error::Truncated)?;
            let mut size =
                u32::from(rd16(rom, p.checked_add(0x10).ok_or(Error::Truncated)?)?) * 512;
            let kind = rd8(rom, p.checked_add(0x14).ok_or(Error::Truncated)?)?;
            let mut last = rd8(rom, p.checked_add(0x15).ok_or(Error::Truncated)?)? & 0x80 != 0;
            let n = p
                .checked_add(usize::from(rd16(
                    rom,
                    p.checked_add(0xa).ok_or(Error::Truncated)?,
                )?))
                .and_then(|v| v.checked_add(0xf))
                .ok_or(Error::Truncated)?
                & !0xf;
            if kind != 0x70 && rd32(rom, n).ok() == Some(NPDE) {
                size = u32::from(rd16(rom, n.checked_add(8).ok_or(Error::Truncated)?)?) * 512;
                last = rd8(rom, n.checked_add(0xa).ok_or(Error::Truncated)?)? & 0x80 != 0;
            }
            Ok((size, kind, last))
        })();
        let Ok((size, kind, last)) = image else { break };
        if i == 0 {
            v.image0_size = size;
        } else if kind == 0xe0 && v.imaged_addr == 0 {
            v.imaged_addr = b as u32;
        }
        if last || size == 0 {
            break;
        }
        b = match b.checked_add(size as usize) {
            Some(n) if n < rom.len() => n,
            _ => break,
        };
    }
    // BIT: 0xff 0xb8 "BIT"
    let bit = rom
        .windows(5)
        .position(|w| w[0] == 0xff && w[1] == 0xb8 && w[2] == b'B' && w[3] == b'I' && w[4] == b'T')
        .ok_or(Error::NotFound)?;
    let entry_len = usize::from(rd8(rom, bit.checked_add(9).ok_or(Error::Truncated)?)?);
    let entries = usize::from(rd8(rom, bit.checked_add(10).ok_or(Error::Truncated)?)?);
    if entry_len < 6 {
        return Err(Error::Unsupported);
    }
    let mut table = 0u32;
    for i in 0..entries {
        let e = i
            .checked_mul(entry_len)
            .and_then(|d| bit.checked_add(12)?.checked_add(d))
            .ok_or(Error::Truncated)?;
        let ent = span(rom, e, 6)?;
        if ent[0] == b'p' && ent[1] == 2 && rd16(ent, 2)? >= 4 {
            table = v.rd32(rom, u32::from(rd16(ent, 4)?))?;
        }
    }
    if table == 0 {
        return Err(Error::NotFound);
    }
    let header = u32::from(v.rd8(rom, table.checked_add(1).ok_or(Error::Truncated)?)?);
    let len = u32::from(v.rd8(rom, table.checked_add(2).ok_or(Error::Truncated)?)?);
    let count = u32::from(v.rd8(rom, table.checked_add(3).ok_or(Error::Truncated)?)?);
    if len < 6 {
        return Err(Error::Unsupported);
    }
    for i in 0..count {
        let e = i
            .checked_mul(len)
            .and_then(|d| table.checked_add(header)?.checked_add(d))
            .ok_or(Error::Truncated)?;
        if !FALCON_APP_FWSEC.contains(&v.rd8(rom, e)?) {
            continue;
        }
        // s_vbiosParseFwsecUcodeDescFromBit: an entry whose fixed descriptor is unreadable, unversioned, or not a V2
        // of at least 60 bytes or a V3 of at least 44 is skipped
        let data = v.rd32(rom, e.checked_add(2).ok_or(Error::Truncated)?)?;
        let desc = v.translate(data);
        let Ok(hdr) = rd32(rom, desc as usize) else {
            continue;
        };
        let fixed = match ((hdr >> 8) & 0xff, hdr >> 16, want_v2) {
            (2, 60.., None | Some(true)) => 60,
            (3, 44.., None | Some(false)) => 44,
            _ => continue,
        };
        if hdr & 1 != 0 && span(rom, desc as usize, fixed).is_ok() {
            v.desc = desc;
            return Ok(v);
        }
    }
    Err(Error::NotFound)
}

// ---- heavy-secure ucode (FWSEC from the VBIOS, the Booters) ----

/// How one heavy-secure ucode loads and boots on a GA10x falcon (nouveau `nvkm_falcon_fw`): an image in system
/// memory, IMEM / DMEM ranges of it, where the chosen signature goes, the BROM parameters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HsUcode {
    /// Bytes of the image buffer (IMEM + DMEM, DMEM padded to 256).
    pub image_len: u32,
    pub imem_base_img: u32,
    pub imem_base: u32,
    pub imem_size: u32,
    pub dmem_base_img: u32,
    pub dmem_base: u32,
    pub dmem_size: u32,
    /// `NV_PFALCON2_FALCON_BROM_PARAADDR(0)`: DMEM offset of the signature.
    pub dmem_sign: u32,
    pub boot_addr: u32,
    pub fuse_ver: u32,
    pub engine_id: u32,
    pub ucode_id: u32,
    pub sig_count: u32,
    pub sig_size: u32,
    /// Where in the image the chosen signature is written.
    pub sig_base_img: u32,
}

impl HsUcode {
    fn check(&self) -> Result<()> {
        let img = u64::from(self.image_len);
        let imem_end = u64::from(self.imem_base_img) + u64::from(self.imem_size);
        let dmem_end = u64::from(self.dmem_base_img) + u64::from(self.dmem_size);
        let sig_end = u64::from(self.sig_base_img) + u64::from(self.sig_size);
        if self.imem_size == 0
            || self.dmem_size == 0
            || self.imem_size & 0xff != 0
            || self.dmem_size & 0xff != 0
            || imem_end > img
            || dmem_end > img
            || sig_end > img
            || self.sig_count == 0
            || self.sig_size == 0
        {
            return Err(Error::BadLayout);
        }
        Ok(())
    }

    /// The fuse register whose value picks the signature (nouveau `ga100_flcn_fw_signature` /
    /// `ga102_gsp_fwsec_signature`): `NV_FUSE_OPT_FPF_*_UCODE<ucode_id>_VERSION`.
    pub fn fuse_register(&self) -> Result<u32> {
        let id = self.ucode_id.checked_sub(1).ok_or(Error::BadLayout)?;
        if id >= 16 {
            return Err(Error::BadLayout);
        }
        if self.engine_id & 0x400 != 0 {
            Ok(0x8241c0 + id * 4) // GSP
        } else if self.engine_id & 0x1 != 0 {
            Ok(0x824140 + id * 4) // SEC2
        } else if self.engine_id & 0x4 != 0 {
            Ok(0x824100 + id * 4) // NVDEC
        } else {
            Err(Error::Unsupported)
        }
    }

    /// The index of the signature to patch in, from the fuse register's value.
    pub fn signature_index(&self, fuse: u32) -> Result<u32> {
        let fls = |x: u32| 32 - x.leading_zeros();
        if self.engine_id & 0x400 != 0 {
            // FWSEC: the signature versions form a bit set; the fuse's highest set bit + 1 selects one of them
            let mut regv = 1u32.checked_shl(fls(fuse)).unwrap_or(0);
            let mut sigv = self.fuse_ver;
            if regv & sigv == 0 {
                return Err(Error::NotFound);
            }
            let mut idx = 0u32;
            while regv & sigv & 1 == 0 {
                idx += sigv & 1;
                regv >>= 1;
                sigv >>= 1;
            }
            return if idx < self.sig_count {
                Ok(idx)
            } else {
                Err(Error::NotFound)
            };
        }
        let idx = if fuse != 0 {
            self.fuse_ver
                .checked_sub(fls(fuse))
                .ok_or(Error::NotFound)?
        } else {
            self.sig_count - 1
        };
        if idx < self.sig_count {
            Ok(idx)
        } else {
            Err(Error::NotFound)
        }
    }
}

/// FWSEC in the VBIOS (`FALCON_UCODE_DESC_V3`): its layout and where image, signatures and DMEM interface are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fwsec {
    pub ucode: HsUcode,
    /// ROM offset and length of IMEM + DMEM as stored (DMEM unpadded).
    pub rom_image: u32,
    pub rom_image_len: u32,
    /// ROM offset of the signatures (`sig_count` x 384 bytes).
    pub rom_sigs: u32,
    /// DMEM offset of the application interface table.
    pub interface: u32,
}

pub const FWSEC_SIG_BYTES: u32 = 96 * 4;
pub const FWSEC_CMD_FRTS: u32 = 0x15;
pub const FWSEC_CMD_SB: u32 = 0x19;

pub fn parse_fwsec(rom: &[u8], v: &VbiosFwsec) -> Result<Fwsec> {
    let d = v.desc as usize;
    let hdr = rd32(rom, d)?;
    let size = hdr >> 16;
    if hdr & 1 == 0 || (hdr >> 8) & 0xff != 3 || size < 0x2c {
        return Err(Error::Unsupported);
    }
    let pkc = rd32(rom, d + 8)?;
    let interface = rd32(rom, d + 12)?;
    let imem_phys = rd32(rom, d + 16)?;
    let imem_load = rd32(rom, d + 20)?;
    let dmem_phys = rd32(rom, d + 28)?;
    let dmem_load = rd32(rom, d + 32)?;
    let engine_id = u32::from(rd16(rom, d + 36)?);
    let ucode_id = u32::from(rd8(rom, d + 38)?);
    let sig_count = u32::from(rd8(rom, d + 39)?);
    let fuse_ver = u32::from(rd16(rom, d + 40)?);
    let rom_sigs = v.desc.checked_add(0x2c).ok_or(Error::Truncated)?;
    span(
        rom,
        rom_sigs as usize,
        (sig_count * FWSEC_SIG_BYTES) as usize,
    )?;
    let rom_image = v.desc.checked_add(size).ok_or(Error::Truncated)?;
    let rom_image_len = imem_load.checked_add(dmem_load).ok_or(Error::Truncated)?;
    span(rom, rom_image as usize, rom_image_len as usize)?;
    let dmem_size = align_up(u64::from(dmem_load), 256) as u32;
    let ucode = HsUcode {
        image_len: imem_load.checked_add(dmem_size).ok_or(Error::BadLayout)?,
        imem_base_img: 0,
        imem_base: imem_phys,
        imem_size: imem_load,
        dmem_base_img: imem_load,
        dmem_base: dmem_phys,
        dmem_size,
        dmem_sign: pkc,
        boot_addr: 0,
        fuse_ver,
        engine_id,
        ucode_id,
        sig_count,
        sig_size: FWSEC_SIG_BYTES,
        sig_base_img: imem_load.checked_add(pkc).ok_or(Error::BadLayout)?,
    };
    ucode.check()?;
    if u64::from(interface) >= u64::from(dmem_load) {
        return Err(Error::BadLayout);
    }
    Ok(Fwsec {
        ucode,
        rom_image,
        rom_image_len,
        rom_sigs,
        interface,
    })
}

/// FWSEC in a Turing VBIOS (`FALCON_UCODE_DESC_V2`), loaded by the generic falcon bootloader from a code and a data
/// buffer in system memory (`s_vbiosFillFlcnUcodeFromDescV2`, `kernel_gsp_fwsec.c`). The ROM holds the IMEM image right
/// after the descriptor and the DMEM image `DMEMOffset` bytes into it; the signatures are already in the image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FwsecV2 {
    /// ROM offsets of the IMEM and DMEM images.
    pub rom_code: u32,
    pub rom_data: u32,
    pub imem_size: u32,
    pub imem_ns_pa: u32,
    pub imem_ns_size: u32,
    pub imem_sec_pa: u32,
    pub imem_sec_size: u32,
    pub dmem_pa: u32,
    pub dmem_size: u32,
    /// DMEM offset of the application interface table.
    pub interface: u32,
}

impl FwsecV2 {
    /// Bytes of the code buffer; the data buffer starts here (both 256-byte aligned).
    pub const fn code_bytes(&self) -> u32 {
        align_up(self.imem_size as u64, 256) as u32
    }

    pub const fn data_bytes(&self) -> u32 {
        align_up(self.dmem_size as u64, 256) as u32
    }
}

/// `s_vbiosParseFwsecUcodeDescFromBit` (V2 branch) and `s_vbiosFillFlcnUcodeFromDescV2`, with their range checks.
pub fn parse_fwsec_v2(rom: &[u8], v: &VbiosFwsec) -> Result<FwsecV2> {
    let d = v.desc as usize;
    let hdr = rd32(rom, d)?;
    let size = hdr >> 16;
    if hdr & 1 == 0 || (hdr >> 8) & 0xff != 2 || size < 60 {
        return Err(Error::Unsupported);
    }
    let f = |o: usize| rd32(rom, d + o);
    let (interface, imem_phys, imem_load, imem_virt) = (f(16)?, f(20)?, f(24)?, f(28)?);
    let (imem_sec_base, imem_sec_size, dmem_off, dmem_phys, dmem_load) =
        (f(32)?, f(36)?, f(40)?, f(44)?, f(48)?);
    let rom_code = v.desc.checked_add(size).ok_or(Error::Truncated)?;
    let rom_data = rom_code.checked_add(dmem_off).ok_or(Error::Truncated)?;
    span(rom, rom_code as usize, imem_load as usize)?;
    span(rom, rom_data as usize, dmem_load as usize)?;
    let fw = FwsecV2 {
        rom_code,
        rom_data,
        imem_size: imem_load,
        imem_ns_pa: imem_phys,
        imem_ns_size: imem_load
            .checked_sub(imem_sec_size)
            .ok_or(Error::BadLayout)?,
        imem_sec_pa: imem_sec_base
            .checked_sub(imem_virt)
            .and_then(|o| o.checked_add(imem_phys))
            .ok_or(Error::BadLayout)?,
        imem_sec_size: align_up(u64::from(imem_sec_size), 256) as u32,
        dmem_pa: dmem_phys,
        dmem_size: dmem_load,
        interface,
    };
    let fits = |pa: u32, len: u32, room: u32| {
        u64::from(pa) + u64::from(len) <= u64::from(room) && pa < room
    };
    if !fits(fw.imem_ns_pa, fw.imem_size, fw.code_bytes())
        || !fits(fw.imem_sec_pa, fw.imem_sec_size, fw.code_bytes())
        || !fits(fw.dmem_pa, fw.dmem_size, fw.data_bytes())
        || interface >= dmem_load
    {
        return Err(Error::BadLayout);
    }
    Ok(fw)
}

/// `RM_FLCN_BL_DMEM_DESC` (`rmflcnbl.h`): what the generic bootloader loads.
pub const BL_DMEM_DESC_BYTES: usize = 0x54;
/// `ctxDma` 4: the FBIF aperture `s_prepareHsFalconWithLoader` points at coherent system memory.
pub const BL_CTX_DMA: u32 = 4;

/// The bootloader's DMEM descriptor for `fw` with its code at `code_dma` and its data at `data_dma`
/// (`s_prepareHsFalconWithLoader`); reserved, signature, entry point, argc and argv are 0.
pub fn write_bl_dmem_desc(
    out: &mut [u8],
    code_dma: u64,
    data_dma: u64,
    fw: &FwsecV2,
) -> Result<()> {
    zero(span_mut(out, 0, BL_DMEM_DESC_BYTES)?);
    wr32(out, 0x20, BL_CTX_DMA)?;
    wr64(out, 0x24, code_dma)?;
    wr32(out, 0x2c, fw.imem_ns_pa)?;
    wr32(out, 0x30, fw.imem_ns_size)?;
    wr32(out, 0x34, fw.imem_sec_pa)?;
    wr32(out, 0x38, fw.imem_sec_size)?;
    wr64(out, 0x40, data_dma)?;
    wr32(out, 0x48, fw.dmem_size)
}

/// `sizeof(FALCON_APPLICATION_INTERFACE_HEADER_V1)` (`version`, `headerSize`, `entrySize`, `entryCount`).
/// 620.73.04 starts the entry walk here and ignores the declared `headerSize`.
const FALCON_APP_IFACE_HDR_BYTES: usize = 4;

/// Size of one `FALCON_APPLICATION_INTERFACE_ENTRY_V1` (`{ NvU32 id; NvU32 dmemOffset; }`).
const FALCON_APP_IFACE_ENTRY_BYTES: usize = 8;

/// `sizeof(FALCON_APPLICATION_INTERFACE_DMEM_MAPPER_V3)` at its 620.73.04 layout.
const FALCON_DMEM_MAPPER_BYTES: usize = 64;

/// `NV_PGC6_AON_FRTS_INPUT_WPR_SIZE_SECURE_SCRATCH_GROUP_03_0_WPR_SIZE_1MB_IN_4K`: the FRTS region size
/// the closed driver always programs (`kvbiosPrepareFwsecCmd_TU102`), as a register default rather
/// than from the WPR layout.
const FWSEC_FRTS_REGION_SIZE_4K: u32 = 0x100;

/// Patches FWSEC's DMEM (a copy in the image buffer, `dmem` = its DMEM part) through the DMEM-mapper application
/// interface: the command to run and its arguments (FRTS: the FRTS region, 4 KiB units). Returns the command
/// buffer's DMEM offset.
///
/// Follows 620.73.04 `kvbiosPatchFwsecCmd_TU102` exactly, including the parts that differ from nouveau:
/// at least two interface entries are required, the first entry is read at a fixed `sizeof(header)` and
/// entries are walked at a fixed 8-byte stride (neither declared size is used), the mapper's signature is
/// not checked, and the
/// command block is bounded against the *last walked entry's* `dmemOffset + cmdBufferSize` rather than
/// against the command buffer's own offset. Only the final write is additionally kept inside `dmem`,
/// where the closed driver would memcpy blind.
pub fn patch_fwsec_dmem(dmem: &mut [u8], interface: u32, cmd: u32, frts_addr: u64) -> Result<u32> {
    let ih = interface as usize;
    let count = usize::from(rd8(dmem, ih + 3)?);
    if count < 2 {
        return Err(Error::BadLayout); // "too few interface entries found for FWSEC cmd"
    }
    // `sizeof(FWSECLIC_FRTS_CMD)` / `sizeof(FWSECLIC_READ_VBIOS_DESC)`: 44 usable bytes plus the four
    // bytes of tail padding the 8-byte-aligned `NvU64` member adds; the closed driver copies the whole
    // struct, and bounds the command against that size.
    let args = if cmd == FWSEC_CMD_FRTS { 48 } else { 24 };

    let mut app = ih + FALCON_APP_IFACE_HDR_BYTES;
    let mut map: Option<usize> = None;
    let mut last_dmem_offset = 0u32;
    for _ in 0..count {
        span(dmem, app, FALCON_APP_IFACE_ENTRY_BYTES)?;
        last_dmem_offset = rd32(dmem, app + 4)?;
        if rd32(dmem, app)? == 4 {
            // FALCON_APPLICATION_INTERFACE_ENTRY_ID_DMEMMAPPER
            let m = last_dmem_offset as usize;
            span(dmem, m, FALCON_DMEM_MAPPER_BYTES)?;
            map = Some(m);
        }
        app += FALCON_APP_IFACE_ENTRY_BYTES;
    }
    let map = map.ok_or(Error::NotFound)?; // "failed to find required interface entry"

    let c = rd32(dmem, map + 8)? as usize; // cmd_in_buffer_offset
    wr32(dmem, map + 44, cmd)?; // init_cmd
    if c >= dmem.len() {
        return Err(Error::Truncated);
    }
    // The closed driver's bound (a quirk: it adds to the entry's dmemOffset, not to `c`).
    let quirk_end = last_dmem_offset
        .checked_add(args as u32)
        .ok_or(Error::Truncated)? as usize;
    if quirk_end > dmem.len() {
        return Err(Error::Truncated);
    }
    span(dmem, c, args)?; // the write itself must also stay inside dmem

    // FWSECLIC_READ_VBIOS_DESC: version 1, size 24, gfwImageOffset 0, gfwImageSize 0, flags 2
    wr32(dmem, c, 1)?;
    wr32(dmem, c + 4, 24)?;
    wr64(dmem, c + 8, 0)?;
    wr32(dmem, c + 16, 0)?;
    wr32(dmem, c + 20, 2)?;
    if cmd == FWSEC_CMD_FRTS {
        // FWSECLIC_FRTS_REGION_DESC: version 1, size 20, offset >> 12, size (1 MiB in 4K), media FB (2)
        wr32(dmem, c + 24, 1)?;
        wr32(dmem, c + 28, 20)?;
        wr32(dmem, c + 32, (frts_addr >> 12) as u32)?;
        wr32(dmem, c + 36, FWSEC_FRTS_REGION_SIZE_4K)?;
        wr32(dmem, c + 40, 2)?;
    }
    Ok(c as u32)
}

/// A Booter image (`nvfw_bin_hdr` + `nvfw_hs_header_v2` + `nvfw_hs_load_header_v2`, as nouveau and linux-firmware
/// ship them): its layout and where its data and signatures are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Booter {
    pub ucode: HsUcode,
    pub data_off: u32,
    /// Offset of the first signature in the file.
    pub sigs_off: u32,
    /// The non-secure code (`osCodeOffset` / `osCodeSize`) in the image: Turing loads it into IMEM ahead of the
    /// secure code (`s_prepareHsFalconDirect`).
    pub ns_off: u32,
    pub ns_size: u32,
}

impl Booter {
    /// `s_patchBooterUcodeSignature` (kernel_gsp_booter.c): signature 0 when there is one, else
    /// `numSigs - 1 - fuseVer`, refused when `fuseVer > numSigs - 1`. `fuseVer`
    /// (`ksec2ReadUcodeFuseVersion_GA100`) is the fuse's highest set bit + 1, or 0. `fuse` reads the
    /// fuse only when there is more than one signature; a PRI error is past the last one.
    pub fn signature_index(&self, fuse: impl FnOnce() -> Result<u32>) -> Result<u32> {
        let n = self.ucode.sig_count;
        if n <= 1 {
            return Ok(0);
        }
        (n - 1)
            .checked_sub(32 - fuse()?.leading_zeros())
            .ok_or(Error::NotFound)
    }
}

pub fn parse_booter(blob: &[u8]) -> Result<Booter> {
    if rd32(blob, 0)? != 0x10de {
        return Err(Error::BadMagic);
    }
    let hs = rd32(blob, 12)? as usize;
    let data_off = rd32(blob, 16)?;
    let data_size = rd32(blob, 20)?;
    span(blob, data_off as usize, data_size as usize)?;
    let sig_prod_off = rd32(blob, hs)?;
    let sig_prod_size = rd32(blob, hs + 4)?;
    let patch_loc = rd32(blob, rd32(blob, hs + 8)? as usize)?;
    let patch_sig = rd32(blob, rd32(blob, hs + 12)? as usize)?;
    let meta = rd32(blob, hs + 16)? as usize;
    let count = rd32(blob, rd32(blob, hs + 24)? as usize)?;
    let lh = rd32(blob, hs + 28)? as usize;
    if count == 0 || count > 16 || sig_prod_size % count != 0 {
        return Err(Error::BadLayout);
    }
    let sigs_off = sig_prod_off
        .checked_add(patch_sig)
        .ok_or(Error::Truncated)?;
    span(blob, sigs_off as usize, sig_prod_size as usize)?;
    let dmem_base_img = rd32(blob, lh + 8)?;
    let ucode = HsUcode {
        image_len: data_size,
        imem_base_img: rd32(blob, lh + 20)?,
        imem_base: 0,
        imem_size: rd32(blob, lh + 24)?,
        dmem_base_img,
        dmem_base: 0,
        dmem_size: rd32(blob, lh + 12)?,
        dmem_sign: patch_loc
            .checked_sub(dmem_base_img)
            .ok_or(Error::BadLayout)?,
        boot_addr: rd32(blob, lh + 20)?,
        fuse_ver: rd32(blob, meta)?,
        engine_id: rd32(blob, meta + 4)?,
        ucode_id: rd32(blob, meta + 8)?,
        sig_count: count,
        sig_size: sig_prod_size / count,
        sig_base_img: patch_loc,
    };
    ucode.check()?;
    let (ns_off, ns_size) = (rd32(blob, lh)?, rd32(blob, lh + 4)?);
    if u64::from(ns_off) + u64::from(ns_size) > u64::from(data_size) {
        return Err(Error::BadLayout);
    }
    Ok(Booter {
        ucode,
        data_off,
        sigs_off,
        ns_off,
        ns_size,
    })
}

// ---- FB layout (nouveau tu102_gsp_oneinit / r535_gsp_oneinit for GA102) ----

/// The FB regions of a GA10x GSP-RM boot: VGA workspace, FRTS, and the WPR2 contents below it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FbLayout {
    pub fb_size: u64,
    pub vga_addr: u64,
    pub vga_size: u64,
    pub frts_addr: u64,
    pub frts_size: u64,
    pub boot_addr: u64,
    pub boot_size: u64,
    pub elf_addr: u64,
    pub elf_size: u64,
    pub heap_addr: u64,
    pub heap_size: u64,
    pub wpr2_addr: u64,
    pub wpr2_size: u64,
    pub nonwpr_addr: u64,
    pub nonwpr_size: u64,
}

/// Turing's FB size in MiB (`kmemsysReadUsableFbSize_GP102`): `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE` (0x100ce0) gives
/// `LOWER_MAG` (9:4) << (`LOWER_SCALE` (3:0) + 20) bytes, 15/16 of it with `ECC_MODE` (30) on. A priv error reads 0
/// (refused by [`fb_layout`]).
pub fn local_memory_range_mb(reg: u32) -> u32 {
    if reg & 0xfff0_0000 == 0xbad0_0000 || reg == u32::MAX {
        return 0;
    }
    let bytes = u64::from((reg >> 4) & 0x3f) << ((reg & 0xf) + 20);
    let bytes = if reg & (1 << 30) != 0 {
        bytes / 16 * 15
    } else {
        bytes
    };
    (bytes >> 20) as u32
}

/// `NV_USABLE_FB_SIZE_IN_MB` (0x1183a4; Turing: [`local_memory_range_mb`]) and `NV_PDISP_VGA_WORKSPACE_BASE`
/// (0x625f04): the FB size, the VGA
/// workspace and the FRTS region below it.
pub fn fb_layout(usable_fb_mb: u32, vga_workspace: u32) -> Result<FbLayout> {
    fb_layout_for_family(usable_fb_mb, vga_workspace, true)
}

/// Family-aware FB layout: GA100 (`has_frts = false`) has no FWSEC-FRTS region (`frts_size = 0`,
/// matching `_nv041327rm`), whereas TU10x/GA10x/AD10x reserve 1 MiB (`0x10_0000`) below the VGA workspace.
pub fn fb_layout_for_family(
    usable_fb_mb: u32,
    vga_workspace: u32,
    has_frts: bool,
) -> Result<FbLayout> {
    if usable_fb_mb == 0 || usable_fb_mb == u32::MAX || usable_fb_mb & 0xbad0_0000 == 0xbad0_0000 {
        return Err(Error::BadLayout);
    }
    let fb_size = u64::from(usable_fb_mb) << 20;
    if fb_size < (256 << 20) {
        return Err(Error::BadLayout);
    }
    let base = fb_size - 0x10_0000;
    let vga_addr = if vga_workspace & 8 == 0 {
        base
    } else {
        let a = u64::from(vga_workspace & 0xffff_ff00) << 8;
        if a < base {
            fb_size - 0x2_0000
        } else if a < fb_size {
            a
        } else {
            return Err(Error::BadLayout);
        }
    };
    let frts_size = if has_frts { 0x10_0000 } else { 0 };
    Ok(FbLayout {
        fb_size,
        vga_addr,
        vga_size: fb_size - vga_addr,
        frts_size,
        frts_addr: align_down(vga_addr, 0x2_0000) - frts_size,
        ..FbLayout::default()
    })
}

/// GA100 `NV_PFB_PRI_MMU_LOCK_ADDR_LO`/`_HI` (0x1fa82c/0x1fa830, VAL 31:4 in 4 KiB units) under the PLM 0x1fa7c8
/// (`READ_PROTECTION_LEVEL0`, bit 0): the bottom of the FB range the VBIOS locked, if the lock is readable and set.
pub fn mmu_lock_lo(plm: u32, lo: u32, hi: u32) -> Option<u64> {
    use crate::gpu::gr_golden::is_pri_error;
    if is_pri_error(plm) || is_pri_error(lo) || is_pri_error(hi) || plm & 1 == 0 {
        return None;
    }
    let (lo, hi) = (u64::from(lo >> 4) << 12, u64::from(hi >> 4) << 12);
    (lo != 0 && hi >= lo).then_some(lo)
}

impl FbLayout {
    /// The WPR2 end (`gsp_fw_wpr_end`): the top of FRTS.
    pub const fn wpr2_end(&self) -> u64 {
        self.frts_addr + self.frts_size
    }

    /// `kgspPopulateWprMeta_TU102`: the WPR2 end (and FRTS below it) stays under a VBIOS MMU lock below the VGA
    /// workspace; the VGA workspace itself does not move. A lock too low for FRTS changes nothing.
    pub fn cap_wpr_end(&mut self, lock_lo: u64) {
        if lock_lo != 0 && lock_lo < self.vga_addr {
            if let Some(a) = align_down(lock_lo, 0x2_0000).checked_sub(self.frts_size) {
                self.frts_addr = a;
            }
        }
    }

    /// The WPR2 contents below FRTS for a bootloader of `boot_size` and a GSP-RM image of `elf_size` bytes
    /// (`kgspPopulateWprMeta_TU102` with `_kgspCalculateFwHeapSize` / `kgspGetFwHeapSize_IMPL`): the heap is the
    /// OS carveout (LibOS3 22 MiB, Turing's LibOS2 0) + 8 MiB + 96 KiB per GB of FB + 96 MiB of client allocations,
    /// at least 88 MiB (LibOS2 64 MiB), and inside the 256 MiB at the top of FB the VBIOS scrubbed.
    pub fn place_wpr2(&mut self, boot_size: u64, elf_size: u64, libos2: bool) -> Result<()> {
        let gb = self.fb_size.div_ceil(1 << 30);
        let (carveout, min) = if libos2 {
            (0, 64u64 << 20)
        } else {
            (22u64 << 20, 88u64 << 20)
        };
        let heap = (carveout
            + (8u64 << 20)
            + align_up((96u64 << 10) * gb, 1 << 20)
            + align_up((48u64 << 10) * 2048, 1 << 20))
        .max(min);
        self.boot_size = boot_size;
        self.boot_addr = align_down(
            self.frts_addr
                .checked_sub(boot_size)
                .ok_or(Error::BadLayout)?,
            0x1000,
        );
        self.elf_size = elf_size;
        self.elf_addr = align_down(
            self.boot_addr
                .checked_sub(elf_size)
                .ok_or(Error::BadLayout)?,
            0x1_0000,
        );
        let scrubbed = (256u64 << 20)
            .checked_sub((2 << 20) + align_up(self.fb_size - self.elf_addr, 1 << 20))
            .ok_or(Error::BadLayout)?;
        let heap = heap.min(align_down(scrubbed, 1 << 20));
        self.heap_addr = align_down(
            self.elf_addr.checked_sub(heap).ok_or(Error::BadLayout)?,
            0x10_0000,
        );
        self.heap_size = align_down(self.elf_addr - self.heap_addr, 0x10_0000);
        self.wpr2_addr = align_down(
            self.heap_addr.checked_sub(0x100).ok_or(Error::BadLayout)?,
            0x10_0000,
        );
        self.wpr2_size = self.frts_addr + self.frts_size - self.wpr2_addr;
        self.nonwpr_size = 0x10_0000;
        self.nonwpr_addr = self
            .wpr2_addr
            .checked_sub(self.nonwpr_size)
            .ok_or(Error::BadLayout)?;
        Ok(())
    }

    /// Fills `m` (zeroed) as the `GspFwWprMeta` for Booter Load, with the system-memory addresses of the radix3
    /// image, the bootloader and the signature (in place: the structure is 256 bytes).
    #[allow(clippy::too_many_arguments)]
    pub fn fill_wpr_meta(
        &self,
        m: &mut GspFwWprMeta,
        radix3: u64,
        image_len: u64,
        boot: u64,
        boot_len: u64,
        boot_code: u64,
        boot_data: u64,
        boot_manifest: u64,
        sig: u64,
        sig_len: u64,
    ) {
        m.magic = crate::gpu::gsp_boot::GSP_FW_WPR_META_MAGIC;
        m.revision = crate::gpu::gsp_boot::GSP_FW_WPR_META_REVISION;
        m.sysmem_addr_of_radix3_elf = radix3;
        m.size_of_radix3_elf = image_len;
        m.sysmem_addr_of_bootloader = boot;
        m.size_of_bootloader = boot_len;
        m.bootloader_code_offset = boot_code;
        m.bootloader_data_offset = boot_data;
        m.bootloader_manifest_offset = boot_manifest;
        m.sysmem_addr_of_signature = sig;
        m.size_of_signature = sig_len;
        m.gsp_fw_rsvd_start = self.nonwpr_addr;
        m.non_wpr_heap_offset = self.nonwpr_addr;
        m.non_wpr_heap_size = self.nonwpr_size;
        m.gsp_fw_wpr_start = self.wpr2_addr;
        m.gsp_fw_heap_offset = self.heap_addr;
        m.gsp_fw_heap_size = self.heap_size;
        m.gsp_fw_offset = self.elf_addr;
        m.boot_bin_offset = self.boot_addr;
        m.frts_offset = self.frts_addr;
        m.frts_size = self.frts_size;
        m.gsp_fw_wpr_end = self.wpr2_end();
        m.fb_size = self.fb_size;
        m.vga_workspace_offset = self.vga_addr;
        m.vga_workspace_size = self.vga_size;
    }
}

// ---- radix3 page table of the GSP-RM image (nouveau nvkm_gsp_radix3_sg) ----

/// Level 0 (one entry: the level-1 page), level 1 (the level-2 pages), level 2 (one entry per 4 KiB image page),
/// in one buffer: `[L0 page][L1 page][L2 pages]`.
///
/// Geometry reference for the layout documented by the original driver; the production allocation is
/// page-by-page in `kernel/ga10x_gsp.rs` / `gsp_dma_adapter.c`. Tests use this to assert the sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Radix3 {
    pub image_pages: u64,
    pub l2_pages: u64,
}

impl Radix3 {
    pub fn new(image_len: u64) -> Result<Self> {
        let image_pages = image_len.div_ceil(GSP_PAGE);
        let l2_pages = (image_pages * 8).div_ceil(GSP_PAGE);
        if image_pages == 0 || l2_pages > GSP_PAGE / 8 {
            return Err(Error::BadLayout);
        }
        Ok(Self {
            image_pages,
            l2_pages,
        })
    }

    pub const fn table_bytes(&self) -> u64 {
        (2 + self.l2_pages) * GSP_PAGE
    }

    /// Writes level 0 and level 1 into `table` (the buffer at `table_dma`); level 2 is filled per image page.
    pub fn write_upper(&self, table: &mut [u8], table_dma: u64) -> Result<()> {
        wr64(table, 0, table_dma + GSP_PAGE)?;
        for i in 0..self.l2_pages {
            wr64(
                table,
                (GSP_PAGE + i * 8) as usize,
                table_dma + (2 + i) * GSP_PAGE,
            )?;
        }
        Ok(())
    }

    /// Offset in the table buffer of image page `page`'s level-2 entry.
    pub const fn l2_entry(&self, page: u64) -> u64 {
        2 * GSP_PAGE + page * 8
    }
}

// ---- LibOS arguments, queues, RM arguments ----

pub const LIBOS_ARG_BYTES: usize = 0x20;
pub const LIBOS_LOG_BYTES: u64 = 0x1_0000;
/// R620 `GSP_OOM_REPORT_BUFFER_SIZE` (`gsp_oom_report.h`); an independent
/// contiguous SYSMEM LibOS argument, not WPR partition metadata.
pub const GSP_OOM_REPORT_BYTES: u64 = 16 * 1024;

/// LibOS region names as `id8` (big-endian ASCII packed into a u64, as `LIBOS_MEMORY_REGION_ID8`).
pub const fn libos_id8(name: &[u8]) -> u64 {
    let mut id = 0u64;
    let mut i = 0;
    while i < name.len() && i < 8 {
        id = (id << 8) | name[i] as u64;
        i += 1;
    }
    id
}

/// `LibosMemoryRegionInitArgument` number `index` in the argument page: contiguous, system memory.
pub fn write_libos_arg(page: &mut [u8], index: usize, id8: u64, pa: u64, size: u64) -> Result<()> {
    let o = index * LIBOS_ARG_BYTES;
    wr64(page, o, id8)?;
    wr64(page, o + 8, pa)?;
    wr64(page, o + 0x10, size)?;
    wr8(page, o + 0x18, 1)?; // LIBOS_MEMORY_REGION_CONTIGUOUS
    wr8(page, o + 0x19, 1) // LIBOS_MEMORY_REGION_LOC_SYSMEM
}

/// A LibOS log buffer: its first u64 is the put pointer; then the PTE of each of its pages.
pub fn write_log_ptes(buf: &mut [u8], dma: u64, len: u64) -> Result<()> {
    for i in 0..len / GSP_PAGE {
        wr64(buf, (8 + i * 8) as usize, dma + i * GSP_PAGE)?;
    }
    Ok(())
}

/// The shared memory of the two queues: the PTE array of all its pages, then the command queue, then the status
/// queue; each queue starts with its `msgqTxHeader` (and `msgqRxHeader` of the other direction) in the first page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Queues {
    pub ptes: u64,
    pub ptes_bytes: u64,
    pub cmdq: u64,
    pub msgq: u64,
    pub queue_bytes: u64,
    /// Elements (pages) per queue after the header page.
    pub count: u32,
}

/// Distance between already normalized producer and consumer cursors.
/// Queue capacity is nonzero and both cursors are in 0..count.
#[inline]
pub fn queue_used_normalized(write: u32, read: u32, count: u32) -> u32 {
    debug_assert!(write < count && read < count);
    if write >= read {
        write - read
    } else {
        count - (read - write)
    }
}

pub const MSGQ_TX_HEADER_BYTES: u64 = 0x20;

impl Queues {
    pub fn new(queue_bytes: u64) -> Self {
        let pages = 2 * queue_bytes / GSP_PAGE;
        let ptes = pages + (pages * 8).div_ceil(GSP_PAGE);
        let ptes_bytes = align_up(ptes * 8, GSP_PAGE);
        Self {
            ptes,
            ptes_bytes,
            cmdq: ptes_bytes,
            msgq: ptes_bytes + queue_bytes,
            queue_bytes,
            count: ((queue_bytes - GSP_PAGE) / GSP_PAGE) as u32,
        }
    }

    pub const fn total_bytes(&self) -> u64 {
        self.ptes_bytes + 2 * self.queue_bytes
    }

    /// The command queue's write pointer (ours).
    pub const fn cmdq_write_ptr(&self) -> u64 {
        self.cmdq + 0x10
    }

    /// The command queue's read pointer: GSP-RM's, in the status queue's `msgqRxHeader`.
    pub const fn cmdq_read_ptr(&self) -> u64 {
        self.msgq + MSGQ_TX_HEADER_BYTES
    }

    /// The status queue's write pointer (GSP-RM's).
    pub const fn msgq_write_ptr(&self) -> u64 {
        self.msgq + 0x10
    }

    /// The status queue's read pointer: ours, in the command queue's `msgqRxHeader`.
    pub const fn msgq_read_ptr(&self) -> u64 {
        self.cmdq + MSGQ_TX_HEADER_BYTES
    }

    pub const fn cmdq_entry(&self, index: u32) -> u64 {
        self.cmdq + GSP_PAGE + index as u64 * GSP_PAGE
    }

    pub const fn msgq_entry(&self, index: u32) -> u64 {
        self.msgq + GSP_PAGE + index as u64 * GSP_PAGE
    }

    /// Writes the PTE array and the command queue's `msgqTxHeader` into `shm` (the whole shared memory at `dma`).
    pub fn write_headers(&self, shm: &mut [u8], dma: u64) -> Result<()> {
        for i in 0..self.ptes {
            wr64(shm, (i * 8) as usize, dma + i * GSP_PAGE)?;
        }
        let tx = self.cmdq as usize;
        wr32(shm, tx, 0)?; // version
        wr32(shm, tx + 4, self.queue_bytes as u32)?; // size
        wr32(shm, tx + 8, GSP_PAGE as u32)?; // msgSize
        wr32(shm, tx + 12, self.count)?; // msgCount
        wr32(shm, tx + 16, 0)?; // writePtr
        wr32(shm, tx + 20, 1)?; // flags
        wr32(shm, tx + 24, MSGQ_TX_HEADER_BYTES as u32)?; // rxHdrOff
        wr32(shm, tx + 28, GSP_PAGE as u32) // entryOff
    }

    /// `GSP_ARGUMENTS_CACHED` (RMARGS): the queues' shared memory, `bDmemStack`.
    pub fn write_rm_args(&self, page: &mut [u8], dma: u64) -> Result<()> {
        wr64(page, 0, dma)?;
        wr32(page, 8, self.ptes as u32)?;
        wr64(page, 0x10, self.cmdq)?;
        wr64(page, 0x18, self.msgq)?;
        wr8(page, 0x30, 1)
    }
}

// ---- RPC framing (GSP_MSG_QUEUE_ELEMENT + rpc_message_header_v) ----

/// `GSP_MSG_QUEUE_ELEMENT` up to the RPC: auth tag (16), aad (16), checksum, seqNum, elemCount, padding.
pub const ELEMENT_HEADER_BYTES: usize = 48;
/// `rpc_message_header_v`: header version, signature, length, function, rpc_result, rpc_result_private, sequence,
/// spare.
pub const RPC_HEADER_BYTES: usize = 32;
/// The largest element this code sends or accepts: 16 pages.
pub const MAX_ELEMENT_BYTES: usize = 16 * GSP_PAGE as usize;
pub const MAX_RPC_PAYLOAD: usize = MAX_ELEMENT_BYTES - ELEMENT_HEADER_BYTES - RPC_HEADER_BYTES;

/// Builds one command-queue element in `buf` (zeroed first by the caller, at least the returned length): the RPC
/// header with `payload_len` payload bytes already at `ELEMENT_HEADER_BYTES + RPC_HEADER_BYTES`, the element header
/// with `elem_seq`, and the XOR checksum over the whole page-padded element. Returns the element length (pages x
/// 4 KiB).
pub fn frame_element(
    buf: &mut [u8],
    function: u32,
    payload_len: usize,
    rpc_seq: u32,
    elem_seq: u32,
) -> Result<usize> {
    let rpc_len = RPC_HEADER_BYTES + payload_len;
    let len = align_up((ELEMENT_HEADER_BYTES + rpc_len) as u64, GSP_PAGE) as usize;
    if len > MAX_ELEMENT_BYTES || buf.len() < len {
        return Err(Error::BadLayout);
    }
    let r = ELEMENT_HEADER_BYTES;
    wr32(buf, r, 0x0300_0000)?; // header_version
    wr32(buf, r + 4, u32::from_be_bytes(*b"CPRV"))?; // signature 'VRPC' little-endian
    wr32(buf, r + 8, rpc_len as u32)?;
    wr32(buf, r + 12, function)?;
    wr32(buf, r + 16, 0xffff_ffff)?; // rpc_result
    wr32(buf, r + 20, 0xffff_ffff)?; // rpc_result_private
    wr32(buf, r + 24, rpc_seq)?;
    wr32(buf, r + 28, 0)?;
    wr32(buf, 32, 0)?;
    wr32(buf, 36, elem_seq)?;
    wr32(buf, 40, (len / GSP_PAGE as usize) as u32)?;
    wr32(buf, 44, 0)?;
    let mut sum = 0u64;
    for i in 0..len / 8 {
        sum ^= rd64(buf, i * 8)?;
    }
    wr32(buf, 32, (sum >> 32) as u32 ^ sum as u32)?;
    Ok(len)
}

// ---- element framing per GSP-RM wire ABI ----
//
// R580 (Turing/GA100/GA10x/AD10x, `gsp_abi=580`) puts a 48-byte `GSP_MSG_QUEUE_ELEMENT` header in front of the RPC and
// page-pads the element; R620 (`gsp_abi=620`, the default, and the only ABI 620.7x firmware speaks) uses a 24-byte
// (`0x18`) MCTP + NVDM header (`GspMsgQueueSendCommand`, `message_queue_cpu.c:483`) and is not page padded on the wire. The
// queue advances by `div_ceil(length, 4 KiB)` pages in both cases.

/// Element header bytes in front of the RPC header for `abi` (48 for R580, 24 for R620).
pub const fn element_header_bytes(abi: GspAbiVersion) -> usize {
    match abi {
        GspAbiVersion::R620 => MSG_ELEM_HDR_620_NO_ENC,
        GspAbiVersion::R580 => ELEMENT_HEADER_BYTES,
    }
}

/// Largest RPC payload a single element carries for `abi`.
pub const fn max_rpc_payload(abi: GspAbiVersion) -> usize {
    MAX_ELEMENT_BYTES - element_header_bytes(abi) - RPC_HEADER_BYTES
}

/// Records of one RPC with a `len`-byte payload and `max_payload` bytes per record, as stock rpc.c
/// `_issueRpcLarge` splits it: one per `max_payload` bytes, at least one. Records after the first are
/// `CONTINUATION_RECORD`s. Returns `usize::MAX` when `max_payload == 0` and `len > 0`.
pub const fn rpc_records_for(len: usize, max_payload: usize) -> usize {
    if len == 0 {
        1
    } else if max_payload == 0 {
        usize::MAX
    } else {
        len.div_ceil(max_payload)
    }
}

/// Records of one RPC with a `len`-byte payload, as stock rpc.c `_issueRpcLarge` splits it: one per
/// [`max_rpc_payload`] bytes, at least one. Records after the first are `CONTINUATION_RECORD`s.
pub const fn rpc_records(len: usize, abi: GspAbiVersion) -> usize {
    rpc_records_for(len, max_rpc_payload(abi))
}

/// The payload bytes of record `k` of [`rpc_records_for`].
pub fn rpc_record_span_for(len: usize, k: usize, max_payload: usize) -> core::ops::Range<usize> {
    let start = k.saturating_mul(max_payload).min(len);
    start..start.saturating_add(max_payload).min(len)
}

/// The payload bytes of record `k` of [`rpc_records`].
pub fn rpc_record_span(len: usize, k: usize, abi: GspAbiVersion) -> core::ops::Range<usize> {
    rpc_record_span_for(len, k, max_rpc_payload(abi))
}

/// Function id of record `k` of [`rpc_records`]: `function` for the first, `CONTINUATION_RECORD` after it.
pub const fn rpc_record_function(function: u32, k: usize) -> u32 {
    if k == 0 {
        function
    } else {
        super::gsp_rpc::func::CONTINUATION_RECORD
    }
}

/// Where reply record lands in a `buf_len`-byte reply buffer with `got` bytes already joined.
pub fn rpc_reply_slot(buf_len: usize, got: usize) -> core::ops::Range<usize> {
    got.min(buf_len)..buf_len
}

/// Records on the queue whose replies are no longer waited for when the send stops at record `k`.
pub fn rpc_large_dropped(records: usize, k: usize, pushed: bool) -> core::ops::Range<usize> {
    if pushed {
        k.saturating_add(1).min(records)..records
    } else {
        0..k.min(records)
    }
}

/// Most records a large RPC may use: a two-element kernel scratch splits into 3 records of max_rpc_payload.
pub const RPC_LARGE_MAX_RECORDS: usize = 3;
/// Slots of the transport's stale ring: (function, sequence) of replies that are dropped when they come.
pub const RPC_STALE_SLOTS: usize = 8;

/// What the receive of a large RPC does after reply record k of n payload bytes lands at got.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LargeReply {
    /// Wait for record k + 1; this many bytes are joined.
    Next(usize),
    /// The reply is complete with this many bytes.
    Done(usize),
    /// The record does not fit the buffer: the reply bytes it needs (at most usize::MAX).
    Overflow(usize),
}

/// Why a large RPC failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LargeRpcErr {
    /// More records than RPC_LARGE_MAX_RECORDS.
    TooLarge,
    /// The send of a record failed: errno, and whether an earlier record is on the queue.
    Push(i32, bool),
    /// The wait for a reply record failed.
    Wait(i32),
    /// A reply record does not fit the buffer: the reply bytes it needs.
    Overflow(usize),
}

/// Returns the control result, or permits native fallback for an unsupported or unsent request.
pub fn route_control_reply<T>(
    reply: core::result::Result<(u32, Option<T>), (i32, bool)>,
) -> Option<core::result::Result<T, u32>> {
    use crate::rmapi::status::{INVALID_STATE, NOT_SUPPORTED};
    match reply {
        Ok((0, body)) => Some(body.ok_or(NOT_SUPPORTED.0)),
        Ok((st, _)) if st == NOT_SUPPORTED.0 => None,
        Ok((st, _)) => Some(Err(st)),
        Err((_, false)) => None,
        Err((_, true)) => Some(Err(INVALID_STATE.0)),
    }
}

/// A successful control with no parameters needs only the reply header.
pub fn route_control_copyback(
    reply: core::result::Result<(u32, bool), (i32, bool)>,
    params_len: usize,
) -> Option<core::result::Result<bool, u32>> {
    let reply = reply.map(|(st, copied)| (st, (copied || params_len == 0).then_some(copied)));
    route_control_reply(reply)
}

/// Returns `true` when GSP-RM populates output fields inside the control parameter struct
/// even on a non-zero RM status (currently `NV0073_CTRL_CMD_DP_AUXCH_CTRL` `0x0073_1341`,
/// which returns `retryTimeMs` and `replyType` on `NV_ERR_BUSY_RETRY` / `NV_ERR_TIMEOUT_RETRY`
/// per `ctrl0073dp.h:140-149`).
pub const fn control_copies_params_on_error(cmd: u32, st: u32) -> bool {
    use crate::rmapi::status::{BUSY_RETRY, TIMEOUT_RETRY};
    cmd == 0x0073_1341 && (st == BUSY_RETRY.0 || st == TIMEOUT_RETRY.0)
}

/// The transport a large RPC runs on.
pub trait LargeRpcIo {
    /// Takes the next RPC sequence.
    fn take_seq(&mut self) -> u32;
    /// Sends one record.
    fn push_record(
        &mut self,
        function: u32,
        payload: &[u8],
        seq: u32,
    ) -> core::result::Result<(), i32>;
    /// Waits for the reply record and copies up to rx.len() payload bytes to rx.
    /// Returns (rpc_result, payload bytes of the record). On an error it has marked (function, seq) stale.
    fn wait_record(
        &mut self,
        function: u32,
        seq: u32,
        rx: &mut [u8],
    ) -> core::result::Result<(u32, usize), i32>;
    /// Marks (function, seq) stale so its reply is dropped when it comes.
    fn mark_stale_record(&mut self, function: u32, seq: u32);
    /// Notes a reply that ended before tx_len bytes were joined (joined bytes, tx_len).
    fn note_early_end(&mut self, function: u32, joined: usize, tx_len: usize);
}

/// Receive step of a large RPC with `max_payload` payload bytes per record, matching rpc.c `_issueRpcLarge`.
/// The reply ends when joined bytes reach the request, on a short record, or on the last record.
pub fn rpc_large_reply_for(
    records: usize,
    tx_len: usize,
    buf_len: usize,
    k: usize,
    got: usize,
    n: usize,
    max_payload: usize,
) -> LargeReply {
    let Some(joined) = got.checked_add(n).filter(|&j| j <= buf_len) else {
        return LargeReply::Overflow(got.saturating_add(n));
    };
    // Stock stops once joined bytes reach the request size; a short record also ends the reply.
    if joined >= tx_len || n < max_payload || k + 1 >= records {
        LargeReply::Done(joined)
    } else {
        LargeReply::Next(joined)
    }
}

/// Receive step of a large RPC, matching rpc.c `_issueRpcLarge`.
/// The reply ends when joined bytes reach the request, on a short record, or on the last record.
pub fn rpc_large_reply(
    records: usize,
    tx_len: usize,
    buf_len: usize,
    k: usize,
    got: usize,
    n: usize,
    abi: GspAbiVersion,
) -> LargeReply {
    rpc_large_reply_for(records, tx_len, buf_len, k, got, n, max_rpc_payload(abi))
}

/// A request in `buf[..tx_len]` sent and received with up to `max_payload` payload bytes per record,
/// matching stock rpc.c `_issueRpcLarge`: record 0 carries `function`, records `1..records` carry
/// `CONTINUATION_RECORD` (`0x47`), each with its own sequence. The reply payload replaces the request
/// in `buf`, and receive ends by [`rpc_large_reply_for`]. Returns `(rpc_result, reply bytes)`.
pub fn rpc_large_for<T: LargeRpcIo>(
    io: &mut T,
    function: u32,
    buf: &mut [u8],
    tx_len: usize,
    max_payload: usize,
) -> core::result::Result<(u32, usize), LargeRpcErr> {
    if max_payload == 0 {
        return Err(LargeRpcErr::TooLarge);
    }
    let tx_len = tx_len.min(buf.len());
    // rpc.c 2051-2126 (580) / 2315-2526 (620): one sequence per record, record 0 carries the function
    let records = rpc_records_for(tx_len, max_payload);
    if records > RPC_LARGE_MAX_RECORDS {
        return Err(LargeRpcErr::TooLarge);
    }
    let mut first = 0u32;
    for k in 0..records {
        let f = rpc_record_function(function, k);
        let span = rpc_record_span_for(tx_len, k, max_payload);
        let seq = io.take_seq();
        if k == 0 {
            first = seq;
        }
        if let Err(e) = io.push_record(f, &buf[span], seq) {
            for j in rpc_large_dropped(records, k, false) {
                io.mark_stale_record(
                    rpc_record_function(function, j),
                    first.wrapping_add(j as u32),
                );
            }
            return Err(LargeRpcErr::Push(e, k > 0));
        }
    }

    let mut got = 0usize;
    let mut result = 0u32;
    let mut k = 0usize;
    while k < records {
        let f = rpc_record_function(function, k);
        let seq = first.wrapping_add(k as u32);
        let slot = rpc_reply_slot(buf.len(), got);
        match io.wait_record(f, seq, &mut buf[slot]) {
            Ok((res, n)) => {
                result = res;
                match rpc_large_reply_for(records, tx_len, buf.len(), k, got, n, max_payload) {
                    LargeReply::Next(joined) => {
                        got = joined;
                        k += 1;
                    }
                    LargeReply::Done(joined) => {
                        if joined < tx_len {
                            io.note_early_end(function, joined, tx_len);
                        }
                        for j in rpc_large_dropped(records, k, true) {
                            io.mark_stale_record(
                                rpc_record_function(function, j),
                                first.wrapping_add(j as u32),
                            );
                        }
                        return Ok((result, joined));
                    }
                    LargeReply::Overflow(len) => {
                        for j in rpc_large_dropped(records, k, true) {
                            io.mark_stale_record(
                                rpc_record_function(function, j),
                                first.wrapping_add(j as u32),
                            );
                        }
                        return Err(LargeRpcErr::Overflow(len));
                    }
                }
            }
            Err(e) => {
                for j in rpc_large_dropped(records, k, true) {
                    io.mark_stale_record(
                        rpc_record_function(function, j),
                        first.wrapping_add(j as u32),
                    );
                }
                return Err(LargeRpcErr::Wait(e));
            }
        }
    }
    Ok((result, got))
}

/// A request in buf[..tx_len] larger than one record, sent and received as rpc.c _issueRpcLarge does.
/// The reply payload replaces the request in buf, and receive ends by [`rpc_large_reply`].
/// Returns (rpc_result, reply bytes).
pub fn rpc_large<T: LargeRpcIo>(
    io: &mut T,
    function: u32,
    buf: &mut [u8],
    tx_len: usize,
    abi: GspAbiVersion,
) -> core::result::Result<(u32, usize), LargeRpcErr> {
    rpc_large_for(io, function, buf, tx_len, max_rpc_payload(abi))
}

/// `NV2080_CTRL_CMD_CE_UPDATE_PCE_LCE_MAPPINGS_V2` (ctrl2080ce.h): pceLceMap[32], grceConfig[4] at 0x80,
/// exposeCeMask 0x90, bUpdateNvlinkPceLce 0x94, shimInstance 0x98.
pub const CE_UPDATE_PCE_LCE_V2: u32 = 0x2080_2a0d;
pub const CE_PCE_LCE_V2_BYTES: usize = 0x9c;
/// `NV2080_CTRL_CMD_CE_GET_HUB_PCE_MASK_V2` (ctrl2080ce.h): connectingHubPceMasks[32], fbhubPceMask 0x80,
/// shimInstance 0x84.
pub const CE_GET_HUB_PCE_MASK_V2: u32 = 0x2080_2a0e;
pub const CE_HUB_PCE_V2_BYTES: usize = 0x88;
/// `NV2080_CTRL_CMD_INTERNAL_HSHUB_GET_NUM_UNITS` (ctrl2080internal.h): numHshubs.
pub const HSHUB_GET_NUM_UNITS: u32 = 0x2080_0a8b;

/// The PCE-LCE map NVIDIA's kernel side sends a single PCIe GA100 with no NVLink peer at load (OGKM 580.178.04
/// `kceTopLevelPceLceMappingsUpdate_IMPL`, kernel_ce.c:708; `kceGetMappings_GA100` and the functions it calls,
/// kernel_ce_ga100.c): FBHUB PCEs to the sysmem LCEs 2 and 3 in turn; the default async LCE 4 on the two lowest
/// hub-0 PCEs; each GRCE shares the LCE of the next FBHUB PCE if that LCE is exposed, else gets that PCE as LCE 0/1;
/// at PCIe Gen4 a shared LCE 3 moves to the lowest free HSHUB PCE. `hub` is the GET_HUB_PCE_MASK_V2 reply, `out` the
/// UPDATE_PCE_LCE_MAPPINGS_V2 params. Returns exposeCeMask. Hub masks hold disjoint PCEs, so one taken mask serves
/// all hubs.
pub fn ga100_pce_lce_map(hub: &[u8], num_hshubs: u32, gen4: bool, out: &mut [u8]) -> Result<u32> {
    const NONE: u32 = 0xf;
    const PCES: usize = 18; // NV_CE_PCE2LCE_CONFIG__SIZE_1 (ga100 dev_ce.h)
    const PCE_MASK: u32 = (1 << PCES) - 1; // a reply bit at or above PCES names no PCE
    if hub.len() < CE_HUB_PCE_V2_BYTES || out.len() < CE_PCE_LCE_V2_BYTES {
        return Err(Error::Truncated);
    }
    // CE_GET_LOWEST_AVAILABLE_IDX: no bit -> 0xffffffff; a bit of an index >= 32 wraps as on x86
    let low = |x: u32| {
        if x == 0 || x == u32::MAX {
            u32::MAX
        } else {
            x.trailing_zeros()
        }
    };
    let bit = |i: u32| 1u32.wrapping_shl(i);
    let fb = rd32(hub, 0x80)? & PCE_MASK;
    let mut map = [NONE; 32];
    let mut taken = 0u32;
    // A. sysmem over PCIe: the FBHUB PCEs to LCE 2, 3 (NV_CE_SYS_ALLOWED_LCE_MASK)
    let mut expose = 0x0cu32;
    let (mut lces, mut f) = (0x0cu32, fb);
    // When no LCE remains, the remaining PCEs keep NONE in the 4-bit PCE2LCE field.
    while f != 0 && lces != 0 {
        map[low(f) as usize] = low(lces);
        f &= f - 1;
        lces &= lces.wrapping_sub(1);
    }
    // B. no peer: the first even async LCE (4) on NV_CE_NUM_DEFAULT_PCES = 2 PCEs of hub 0
    let h0 = rd32(hub, 0)? & PCE_MASK;
    for _ in 0..2 {
        let p = low(h0 & !taken);
        taken |= bit(p);
        map[(p & 31) as usize] = 4;
    }
    expose |= 1 << 4;
    // C. the GRCEs (NV_CE_GRCE_ALLOWED_LCE_MASK) on the FBHUB PCEs again
    let mut lces = 0x3u32;
    expose |= lces;
    let mut f = fb;
    let mut grce = [0u32; 2];
    for g in grce.iter_mut() {
        if f == 0 {
            break;
        }
        let p = low(f) as usize;
        f &= !bit(p as u32);
        let l = map[p];
        if bit(l) & expose != 0 {
            *g = 1 << 30 | (l & 0xf);
            if gen4 && bit(l) & 0x8 != 0 {
                for h in 0..num_hshubs.min(32) as usize {
                    let free = rd32(hub, 4 * h)? & PCE_MASK & !taken;
                    if free != 0 {
                        let q = low(free);
                        taken |= bit(q);
                        map[q as usize] = l;
                        map[p] = NONE;
                        break;
                    }
                }
            }
        } else {
            let l = low(lces);
            map[p] = l;
            lces &= !bit(l);
        }
    }
    for (i, &m) in map.iter().enumerate() {
        wr32(out, 4 * i, if i < PCES { m } else { NONE })?;
    }
    wr32(out, 0x80, grce[0])?;
    wr32(out, 0x84, grce[1])?;
    wr32(out, 0x88, NONE)?;
    wr32(out, 0x8c, NONE)?;
    wr32(out, 0x90, expose)?;
    wr32(out, 0x94, 1)?;
    wr32(out, 0x98, 0)?;
    Ok(expose)
}

/// Builds one command-queue element for `abi`, zeroing the bytes it uses.
///
/// R580: element header + RPC header + payload, page padded, XOR checksummed ([`frame_element`]).
/// R620: MCTP + NVDM frame around the same RPC header and payload ([`super::gsp_rpc::pack_message_620`]).
pub fn frame_element_abi(
    buf: &mut [u8],
    function: u32,
    payload: &[u8],
    rpc_seq: u32,
    elem_seq: u32,
    abi: GspAbiVersion,
) -> Result<usize> {
    if payload.len() > max_rpc_payload(abi) {
        return Err(Error::BadLayout);
    }
    match abi {
        GspAbiVersion::R580 => {
            let hdr = element_header_bytes(abi);
            let total =
                align_up((hdr + RPC_HEADER_BYTES + payload.len()) as u64, GSP_PAGE) as usize;
            if total > MAX_ELEMENT_BYTES || buf.len() < total {
                return Err(Error::BadLayout);
            }
            zero(&mut buf[..total]);
            copy(
                &mut buf[hdr + RPC_HEADER_BYTES..hdr + RPC_HEADER_BYTES + payload.len()],
                payload,
            );
            frame_element(buf, function, payload.len(), rpc_seq, elem_seq)
        }
        GspAbiVersion::R620 => {
            let rpc = RpcHeaderV2::request(function, payload.len() as u32, rpc_seq, 0);
            let (total, _pages) =
                super::gsp_rpc::pack_message_620(buf, NVDM_TYPE_RM_RPC, &rpc, payload, false, None)
                    .map_err(|_| Error::BadLayout)?;
            Ok(total)
        }
    }
}

/// RPC header of a received element, read from the first byte of the element in the queue.
pub fn parse_reply_abi(head: &[u8], abi: GspAbiVersion) -> Result<RpcReply> {
    match abi {
        GspAbiVersion::R580 => {
            if head.len() < ELEMENT_HEADER_BYTES + RPC_HEADER_BYTES {
                return Err(Error::Truncated);
            }
            RpcReply::parse(&head[ELEMENT_HEADER_BYTES..])
        }
        GspAbiVersion::R620 => {
            if head.len() < MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES {
                return Err(Error::Truncated);
            }
            if rd32(head, 0)? != MCTP_MAGIC {
                return Err(Error::BadMagic);
            }
            // The envelope itself must be one the sender could have produced: MCTP version 1, the NVIDIA NVDM
            // vendor id, and an unencrypted MCTP length that is exactly the header plus the NVDM payload.
            if mctp_header_version(rd32(head, 8)?) != MCTP_HEADER_VERSION_1 as u8 {
                return Err(Error::BadLayout);
            }
            if nvdm_header_vendor_id(rd32(head, 12)?) != MCTP_MSG_HEADER_VENDOR_ID_NV as u16 {
                return Err(Error::BadMagic);
            }
            let rpc = RpcHeaderV2::decode(&head[MSG_ELEM_HDR_620_NO_ENC..])
                .map_err(|_| Error::BadLayout)?;
            if (rpc.length as usize) < RPC_HEADER_BYTES {
                return Err(Error::BadLayout);
            }
            // The MCTP and NVDM declarations have to agree with the RPC header. A frame that claims more pages
            // than its payload occupies would make the receive path walk into the message queued behind it.
            let mctp_bytes = rd32(head, 4)? as usize;
            let nvdm_bytes = rd32(head, 0x10)? as usize;
            if mctp_bytes != MSG_ELEM_HDR_620_NO_ENC + nvdm_bytes
                || mctp_bytes > MAX_ELEMENT_BYTES
                || nvdm_bytes < RPC_HEADER_BYTES
                || rpc.length as usize > nvdm_bytes
            {
                return Err(Error::BadLayout);
            }
            Ok(RpcReply {
                length: rpc.length,
                function: rpc.function,
                result: rpc.rpc_result,
                result_private: rpc.rpc_result_private,
                sequence: rpc.sequence,
            })
        }
    }
}

/// Pages an element occupies in the queue for `abi`, taken from its own header.
pub fn element_pages(head: &[u8], abi: GspAbiVersion) -> Result<u32> {
    match abi {
        GspAbiVersion::R580 => rd32(head, 40),
        GspAbiVersion::R620 => {
            // Unencrypted frames carry exactly their header plus NVDM payload; pages are derived from that
            // same extent so a frame cannot advertise pages it does not contain.
            let mctp = rd32(head, 4)? as usize;
            let nvdm = rd32(head, 0x10)? as usize;
            if mctp != MSG_ELEM_HDR_620_NO_ENC + nvdm || mctp == 0 {
                return Err(Error::BadLayout);
            }
            Ok(mctp.div_ceil(GSP_PAGE as usize) as u32)
        }
    }
}

/// The RPC header of a received message (the bytes from `rpc_message_header_v` on).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RpcReply {
    pub length: u32,
    pub function: u32,
    pub result: u32,
    pub result_private: u32,
    pub sequence: u32,
}

impl RpcReply {
    pub fn parse(rpc: &[u8]) -> Result<Self> {
        let length = rd32(rpc, 8)?;
        if (length as usize) < RPC_HEADER_BYTES {
            return Err(Error::BadLayout);
        }
        Ok(Self {
            length,
            function: rd32(rpc, 12)?,
            result: rd32(rpc, 16)?,
            result_private: rd32(rpc, 20)?,
            sequence: rd32(rpc, 24)?,
        })
    }

    pub const fn payload_len(&self) -> usize {
        self.length as usize - RPC_HEADER_BYTES
    }
}

/// RPC function and event numbers (`rpc_global_enums.h`, 580.178.04).
pub mod function {
    pub const FREE: u32 = 10;
    pub const DUP_OBJECT: u32 = 21;
    pub const UNLOADING_GUEST_DRIVER: u32 = 47;
    pub const GET_GSP_STATIC_INFO: u32 = 65;
    pub const GSP_SET_SYSTEM_INFO: u32 = 72;
    pub const SET_REGISTRY: u32 = 73;
    pub const GSP_RM_CONTROL: u32 = 76;
    pub const GSP_RM_ALLOC: u32 = 103;
    pub const EVENT_GSP_INIT_DONE: u32 = 0x1001;
    pub const EVENT_RUN_CPU_SEQUENCER: u32 = 0x1002;
    pub const EVENT_POST_EVENT: u32 = 0x1003;
    pub const EVENT_RC_TRIGGERED: u32 = 0x1004;
    pub const EVENT_MMU_FAULT_QUEUED: u32 = 0x1005;
    pub const EVENT_OS_ERROR_LOG: u32 = 0x1006;
    pub const EVENT_UCODE_LIBOS_PRINT: u32 = 0x100c;
    pub const EVENT_PERF_BRIDGELESS_INFO_UPDATE: u32 = 0x100f;
    pub const EVENT_GSP_LOCKDOWN_NOTICE: u32 = 0x101c;
    pub const EVENT_GSP_POST_NOCAT_RECORD: u32 = 0x1020;
}

/// Converts a client `NV2080_ENGINE_TYPE_*` value (`cl2080_notification.h`) into GSP-RM's
/// internal `RM_ENGINE_TYPE_*` enum (`gpu_engine_type.h` / `gpuGetRmEngineType_IMPL`, 580.126.09)
/// used to index `GspStaticConfigInfo.engineCaps` / `runlist[]`.
pub const fn nv2080_to_rm_engine_type(nv2080: u32) -> Option<usize> {
    let rm = match nv2080 {
        0x00..=0x12 => nv2080,                 // NULL, GR0..7, COPY0..9
        0x13..=0x1a => nv2080 + 0x0a,          // NVDEC0..7 -> 0x1d..0x24
        0x1b..=0x1d => nv2080 + 0x0a,          // NVENC0..2 -> 0x25..0x27
        0x1e..=0x2a => nv2080 + 0x0b,          // VP..FBFLCN -> 0x29..0x35
        0x2b..=0x32 => nv2080 + 0x0b,          // NVJPEG0..7 -> 0x36..0x3d
        0x33 => 0x3e,                          // OFA0
        0x34..=0x3d => nv2080 - 0x21,          // COPY10..19 -> 0x13..0x1c
        0x3e => 0x3f,                          // OFA1
        0x3f => 0x28,                          // NVENC3
        0x40..=0x53 => (nv2080 - 0x40) + 0x09, // COMP_DECOMP_COPY0..19 -> COPY0..19
        _ => return None,
    };
    Some(rm as usize)
}

/// Maps `NV2080_ENGINE_TYPE_*` for video/media Falcons to `ENGDESCRIPTOR`
/// (`MKENGDESC(classId(OBJ*), inst)` from `g_eng_desc_nvoc.h`, 580.126.09).
pub const fn media_eng_desc(nv2080_engine: u32) -> Option<u32> {
    match nv2080_engine {
        0x13..=0x1a => Some((0x8f_99e1 << 8) | (nv2080_engine - 0x13)), // ENG_NVDEC(0..7)
        0x1b..=0x1d => Some((0xe9_7b6c << 8) | (nv2080_engine - 0x1b)), // ENG_NVENC(0..2)
        0x3f => Some((0xe9_7b6c << 8) | 3),                             // ENG_NVENC(3)
        0x2b..=0x32 => Some((0x2b_3a54 << 8) | (nv2080_engine - 0x2b)), // ENG_NVJPG(0..7)
        0x33 => Some(0xdd_7bab << 8),                                   // ENG_OFA(0)
        0x3e => Some((0xdd_7bab << 8) | 1),                             // ENG_OFA(1)
        _ => None,
    }
}

/// Multi-generation GSP-RM media/video engine classes (Turing through Blackwell):
/// NVDEC (`*b0`), NVENC (`*b7`), NVJPG (`*d1`), and OFA (`*fa`).
pub const fn is_gsp_media_class(class: u32) -> bool {
    matches!(
        class,
        // NVDEC
        0xb8b0
            | 0xc4b0
            | 0xc6b0
            | 0xc7b0
            | 0xc9b0
            | 0xcdb0
            | 0xceb0
            | 0xcfb0
            | 0xd1b0
            // NVENC
            | 0xb4b7
            | 0xc4b7
            | 0xc7b7
            | 0xc9b7
            | 0xceb7
            | 0xcfb7
            | 0xd0b7
            | 0xd1b7
            // NVJPG
            | 0xb8d1
            | 0xc4d1
            | 0xc9d1
            | 0xcdd1
            | 0xcfd1
            // OFA
            | 0xb8fa
            | 0xc6fa
            | 0xc7fa
            | 0xc9fa
            | 0xcdfa
            | 0xcefa
            | 0xcffa
            | 0xd1fa
    )
}

/// Read-only lookup of `va`'s small-page entry: `dirs` are its entry offsets from the root down
/// (the last one the small half of a dual PD0 entry), `child` a directory entry's table.
/// Returns `(levels resolved, last entry read, PD0 big half)`; the PD0 big half is read only
/// when the walk stops at the small half, and is 0 otherwise.
pub fn walk_4k(
    dirs: &[u64],
    root: u64,
    va: u64,
    rd: impl Fn(u64) -> u64,
    child: impl Fn(u64) -> Option<u64>,
) -> (u32, u64, u64) {
    let mut t = root;
    for (i, &off) in dirs.iter().enumerate() {
        let e = rd(t + off);
        match child(e) {
            Some(c) => t = c,
            None if i + 1 == dirs.len() => return (i as u32, e, rd(t + off - 8)),
            None => return (i as u32, e, 0),
        }
    }
    (dirs.len() as u32, rd(t + ((va >> 12) & 0x1ff) * 8), 0)
}

/// Video memory holding an MMU version 3 page tree, as [`v3_set_4k`] reads, writes and grows it.
pub trait V3Tables {
    fn rd64(&self, pa: u64) -> u64;
    fn wr64(&mut self, pa: u64, v: u64);
    /// A zeroed 4 KiB table; `None` when there is no room.
    fn alloc_table(&mut self) -> Option<u64>;
}

/// `va`'s entry in each MMU version 3 directory from the root down, as byte offsets: PD4 (VA 56), PD3 (55:47),
/// PD2 (46:38), PD1 (37:29), and the small-page half of its PD0 dual entry (28:21).
pub const fn v3_dirs(va: u64) -> [u64; 5] {
    [
        ((va >> 56) & 1) * 8,
        ((va >> 47) & 0x1ff) * 8,
        ((va >> 38) & 0x1ff) * 8,
        ((va >> 29) & 0x1ff) * 8,
        ((va >> 21) & 0xff) * 16 + 8,
    ]
}

/// The version 3 4 KiB PTE for the attributes a version 2 range map takes: NVIDIA's kernel-side PTE
/// (`mmu_v3::make_rm_pte`), with the uncached PCF bit controlled explicitly by `volatile`.
pub const fn v3_range_pte(pa: u64, sys: bool, kind: u8, read_only: bool, volatile: bool) -> u64 {
    // NV_MMU_VER3_PTE_PCF bit 0 (PTE bit 3): uncached. `make_rm_pte` defaults sysmem to uncached,
    // so clear bit 3 when a cacheable sysmem mapping (`volatile == false`) is requested.
    let base = crate::uvm::mmu_v3::make_rm_pte(pa, sys, kind, false, read_only);
    if volatile {
        base | (1 << 3)
    } else {
        base & !(1 << 3)
    }
}

/// Splits a sparse MMU v3 PDE at `(t_pa, off)` (at directory level `depth`: 0=PD4..4=PD0) into a
/// freshly allocated 4 KiB child table pre-filled with sparse entries for the child level.
fn v3_split_sparse_pde<T: V3Tables>(t: &mut T, t_pa: u64, off: u64, depth: usize) -> Option<u64> {
    use crate::uvm::mmu_v3;
    let child = t.alloc_table()?;
    let fill = if depth == 4 {
        mmu_v3::make_sparse_pte()
    } else {
        mmu_v3::make_sparse_single_pde(false)
    };
    for idx in 0..512u64 {
        t.wr64(child + idx * 8, fill);
    }
    if depth == 4 {
        // Clear the 64 KiB big-page half of the PD0 dual entry before pointing the small half at
        // the new 4 KiB page table.
        t.wr64(t_pa + off - 8, 0);
    }
    t.wr64(
        t_pa + off,
        mmu_v3::make_single_pde(Some((child, true)), false),
    );
    Some(child)
}

/// Sets the `n` 4 KiB entries from `va` in the version 3 space `root` to `entry(page index, old entry)`.
/// `create`: make each missing directory and page table (splitting sparse PDEs into sparse-filled
/// child tables so sibling pages stay sparse); otherwise pages without a page table are skipped.
/// An entry that is a leaf PTE above the page table is never replaced. `Err` carries the pages already set.
pub fn v3_set_4k<T: V3Tables>(
    t: &mut T,
    root: u64,
    va: u64,
    n: u64,
    create: bool,
    mut entry: impl FnMut(u64, u64) -> u64,
) -> core::result::Result<(), u64> {
    use crate::uvm::mmu_v3;
    let mut pt_for = (u64::MAX, None);
    for i in 0..n {
        let cur = va + (i << 12);
        if cur >> 21 != pt_for.0 {
            let mut table = Some(root);
            for (depth, off) in v3_dirs(cur).into_iter().enumerate() {
                let Some(t_pa) = table else { break };
                let e = t.rd64(t_pa + off);
                table = match mmu_v3::pde_child(e) {
                    Some(child) => Some(child),
                    None if e & mmu_v3::PTE_VALID_TRUE != 0 && create => return Err(i),
                    None if !create => None,
                    None if mmu_v3::is_sparse_single_pde(e) => {
                        Some(v3_split_sparse_pde(t, t_pa, off, depth).ok_or(i)?)
                    }
                    None => {
                        let child = t.alloc_table().ok_or(i)?;
                        t.wr64(
                            t_pa + off,
                            mmu_v3::make_single_pde(Some((child, true)), false),
                        );
                        Some(child)
                    }
                };
            }
            pt_for = (cur >> 21, table);
        }
        if let Some(pt) = pt_for.1 {
            let a = pt + ((cur >> 12) & 0x1ff) * 8;
            let old = t.rd64(a);
            t.wr64(a, entry(i, old));
        }
    }
    Ok(())
}

/// Ensures the directory at `target_depth` (3 = PD1, 4 = PD0) exists for `va`.
/// Returns `Ok(Some(dir_pa))` on success, `Ok(None)` when an ancestor is already sparse or a valid
/// leaf PTE (nothing to populate), or `Err(())` when table allocation fails.
fn v3_ensure_dir<T: V3Tables>(
    t: &mut T,
    root: u64,
    va: u64,
    target_depth: usize,
) -> core::result::Result<Option<u64>, ()> {
    use crate::uvm::mmu_v3;
    let dirs = v3_dirs(va);
    let mut table = root;
    for &off in &dirs[..target_depth] {
        let e = t.rd64(table + off);
        if let Some(child) = mmu_v3::pde_child(e) {
            table = child;
        } else if mmu_v3::is_sparse_single_pde(e) || (e & mmu_v3::PTE_VALID_TRUE) != 0 {
            return Ok(None);
        } else {
            let child = t.alloc_table().ok_or(())?;
            t.wr64(
                table + off,
                mmu_v3::make_single_pde(Some((child, true)), false),
            );
            table = child;
        }
    }
    Ok(Some(table))
}

/// Marks all unmapped entries in `[va, va + pages_n * 4 KiB)` as MMU v3 sparse, using 512 MiB PD1
/// and 2 MiB PD0 sparse PDEs wherever aligned so multi-gigabyte sparse pools allocate O(1) tables.
pub fn v3_sparsify<T: V3Tables>(
    t: &mut T,
    root: u64,
    va: u64,
    pages_n: u64,
) -> core::result::Result<(), u64> {
    use crate::uvm::mmu_v3;
    let sparse_pde = mmu_v3::make_sparse_single_pde(false);
    let sparse_pte = mmu_v3::make_sparse_pte();
    let mut done = 0u64;
    while done < pages_n {
        let cur = va + (done << 12);
        let rem = pages_n - done;

        // Fast path 1: 512 MiB aligned PD1 sparse entry.
        if (cur & 0x1fff_ffff) == 0 && rem >= (1 << 17) {
            match v3_ensure_dir(t, root, cur, 3).map_err(|_| done)? {
                None => {
                    done += 1 << 17;
                    continue;
                }
                Some(pd1) => {
                    let off = v3_dirs(cur)[3];
                    let e = t.rd64(pd1 + off);
                    if e == 0 {
                        t.wr64(pd1 + off, sparse_pde);
                        done += 1 << 17;
                        continue;
                    } else if mmu_v3::is_sparse_single_pde(e) || (e & mmu_v3::PTE_VALID_TRUE) != 0 {
                        done += 1 << 17;
                        continue;
                    }
                }
            }
        }

        // Fast path 2: 2 MiB aligned PD0 sparse dual entry.
        let pd0 = match v3_ensure_dir(t, root, cur, 4).map_err(|_| done)? {
            Some(p) => p,
            None => {
                // Ancestor PD1 (or higher) is already sparse or a valid leaf PTE.
                let pd1_rem = (0x2000_0000 - (cur & 0x1fff_ffff)) >> 12;
                done += rem.min(pd1_rem);
                continue;
            }
        };
        let slot_off = ((cur >> 21) & 0xff) * 16;
        let big = t.rd64(pd0 + slot_off);
        let small = t.rd64(pd0 + slot_off + 8);
        if (cur & 0x1f_ffff) == 0 && rem >= 512 {
            if big == 0 && small == 0 {
                t.wr64(pd0 + slot_off, sparse_pde);
                t.wr64(pd0 + slot_off + 8, sparse_pde);
                done += 512;
                continue;
            } else if mmu_v3::is_sparse_single_pde(small)
                && (big == 0 || mmu_v3::is_sparse_single_pde(big))
            {
                done += 512;
                continue;
            }
        }

        let pt_idx = (cur >> 12) & 0x1ff;
        let chunk = rem.min(512 - pt_idx);
        if (mmu_v3::is_sparse_single_pde(small) && (big == 0 || mmu_v3::is_sparse_single_pde(big)))
            || (big & mmu_v3::PTE_VALID_TRUE) != 0
        {
            done += chunk;
            continue;
        }
        v3_set_4k(t, root, cur, chunk, true, |_, old| {
            if old == 0 {
                sparse_pte
            } else {
                old
            }
        })
        .map_err(|k| done + k)?;
        done += chunk;
    }
    Ok(())
}

/// Clears all sparse and valid entries in `[va, va + pages_n * 4 KiB)` back to `0` (`INVALID`).
/// Whole 512 MiB / 2 MiB sparse PDEs are cleared without allocating; partial clears split cleanly.
pub fn v3_unsparsify<T: V3Tables>(
    t: &mut T,
    root: u64,
    va: u64,
    pages_n: u64,
) -> core::result::Result<(), u64> {
    use crate::uvm::mmu_v3;
    let mut done = 0u64;
    while done < pages_n {
        let cur = va + (done << 12);
        let rem = pages_n - done;
        let dirs = v3_dirs(cur);
        let pd1_rem = (0x2000_0000 - (cur & 0x1fff_ffff)) >> 12;

        // Walk PD4 -> PD3 -> PD2 without allocating.
        let mut table = Some(root);
        for &off in &dirs[..3] {
            let Some(t_pa) = table else { break };
            table = mmu_v3::pde_child(t.rd64(t_pa + off));
        }
        let Some(pd1) = table else {
            done += rem.min(pd1_rem);
            continue;
        };

        let pd1_off = dirs[3];
        let mut pd1_e = t.rd64(pd1 + pd1_off);
        if pd1_e == 0 {
            done += rem.min(pd1_rem);
            continue;
        }
        if mmu_v3::is_sparse_single_pde(pd1_e) {
            if (cur & 0x1fff_ffff) == 0 && rem >= (1 << 17) {
                t.wr64(pd1 + pd1_off, 0);
                done += 1 << 17;
                continue;
            }
            v3_split_sparse_pde(t, pd1, pd1_off, 3).ok_or(done)?;
            pd1_e = t.rd64(pd1 + pd1_off);
        }
        let Some(pd0) = mmu_v3::pde_child(pd1_e) else {
            done += rem.min(pd1_rem);
            continue;
        };

        let slot_off = ((cur >> 21) & 0xff) * 16;
        let pt_idx = (cur >> 12) & 0x1ff;
        let step = rem.min(512 - pt_idx);
        let big = t.rd64(pd0 + slot_off);
        let small = t.rd64(pd0 + slot_off + 8);
        if mmu_v3::is_sparse_single_pde(small) || (small == 0 && mmu_v3::is_sparse_single_pde(big))
        {
            if (cur & 0x1f_ffff) == 0 && step == 512 {
                t.wr64(pd0 + slot_off, 0);
                t.wr64(pd0 + slot_off + 8, 0);
            } else {
                let pt = v3_split_sparse_pde(t, pd0, slot_off + 8, 4).ok_or(done)?;
                for idx in pt_idx..pt_idx + step {
                    t.wr64(pt + idx * 8, 0);
                }
            }
            done += step;
            continue;
        }
        if let Some(pt) = mmu_v3::pde_child(small) {
            for idx in pt_idx..pt_idx + step {
                t.wr64(pt + idx * 8, 0);
            }
        }
        done += step;
    }
    Ok(())
}

// ---- boot RPC payloads ----

/// `GspSystemInfo` (580.178.04: 0x3a8 bytes).
pub const SYSTEM_INFO_BYTES: usize = 0x3a8;

/// Parses an external GSP RISC-V bootloader firmware blob: either an `nvfw_bin_hdr` + `RM_RISCV_UCODE_DESC`
/// container (as packaged in linux-firmware `bootloader-580.bin`) or a raw flat RISC-V binary.
///
/// Returns `(image_bytes, code_offset, data_offset, manifest_offset)`.
pub fn parse_riscv_bootloader(bytes: &[u8]) -> Result<(&[u8], u32, u32, u32)> {
    if bytes.is_empty() {
        return Err(Error::Truncated);
    }
    // `nvfw_bin_hdr` (24 bytes, matching `parse_booter` and linux-firmware `bootloader-*.bin`):
    // +0 vendor_id (0x10de), +4 version (1), +8 total_size, +12 header_offset,
    // +16 data_offset, +20 data_size.
    // Check vendor magic independently of total length so truncated wrappers return Truncated
    // instead of falling through to the raw-image path.
    if bytes.len() >= 4 && rd32(bytes, 0)? == 0x10de {
        let version = rd32(bytes, 4)?;
        if version != 1 {
            return Err(Error::Unsupported);
        }
        let hdr_off = rd32(bytes, 12)? as usize;
        let data_off = rd32(bytes, 16)? as usize;
        let data_len = rd32(bytes, 20)? as usize;
        if data_len == 0 {
            return Err(Error::BadLayout);
        }
        let img = span(bytes, data_off, data_len)?;
        // `RM_RISCV_UCODE_DESC` sits at `hdr_off` (typically 0x18..0x6c, 84 bytes).
        if hdr_off != 0 && hdr_off.checked_add(0x34).is_some_and(|e| e <= data_off) {
            let desc_ver = rd32(bytes, hdr_off)?;
            if desc_ver >= 5 {
                let manifest_offset = rd32(bytes, hdr_off + 0x20)?;
                let data_offset = rd32(bytes, hdr_off + 0x28)?;
                let code_offset = rd32(bytes, hdr_off + 0x30)?;
                if manifest_offset as usize >= data_len
                    || data_offset as usize >= data_len
                    || code_offset as usize >= data_len
                {
                    return Err(Error::BadLayout);
                }
                return Ok((img, code_offset, data_offset, manifest_offset));
            }
        }
        return Ok((img, 0, 0, 0));
    }
    Ok((bytes, 0, 0, 0))
}

/// Returns `(pciConfigMirrorBase, pciConfigMirrorSize)` for `GspSystemInfo` (`+0x50/+0x54`)
/// matching stock 580.178.04 (`NV_PBUS_PCI_NV_0` = `0x88000` on Turing/Ampere/Ada, `0x92000` on Hopper).
///
/// GB20x [A] (580.178.04 kernel-open `nv-kernel.o_binary`): `rpcGspSetSystemInfo_v17_00` fills
/// `+0x50/+0x54` through `kbifGetPciConfigSpacePriMirror_HAL` (KernelBif slot `+0x298`), and
/// `__nvoc_init_funcTable_KernelBif_1` binds ChipHal group 2 bits 5..11 (`0xfe0`) to
/// `kbifGetPciConfigSpacePriMirror_GH100` (`0x92000`, `0x1000`); `__nvoc_init_halspec_ChipHal` maps
/// arch `0x1b` impl 2/3/5/6/7 (GB202/GB203/GB205/GB206/GB207) to indices `0x45..0x49`.
/// The other Blackwell families are not covered by that evidence and keep `0`.
pub const fn pci_config_mirror_for_family(
    family: crate::gpu::gsp_boot::GspFirmwareChipFamily,
) -> (u32, u32) {
    use crate::gpu::gsp_boot::GspFirmwareChipFamily;
    match family {
        GspFirmwareChipFamily::Tu10x
        | GspFirmwareChipFamily::Tu11x
        | GspFirmwareChipFamily::Ga100
        | GspFirmwareChipFamily::Ga10x
        | GspFirmwareChipFamily::Ad10x => (0x08_8000, 0x1000),
        GspFirmwareChipFamily::Gh100 | GspFirmwareChipFamily::Gb20x => (0x09_2000, 0x1000),
        GspFirmwareChipFamily::Gb10x
        | GspFirmwareChipFamily::Gb10y
        | GspFirmwareChipFamily::Gb20y
        | GspFirmwareChipFamily::Null => (0, 0),
    }
}

/// [`pci_config_mirror_for_family`] for a decoded boot ID. `GspFirmwareChipFamily::from_boot_id`
/// folds Rubin (arch `0x1c`) into `Gb20x`, but 580.178.04 has no Rubin, so the GB20x evidence
/// does not cover it and Rubin keeps `(0, 0)`.
pub const fn pci_config_mirror_for_boot(boot: &crate::gpu::chip_arch::BootId) -> (u32, u32) {
    if matches!(
        boot.arch_family(),
        Some(crate::gpu::chip_arch::ArchFamily::Rubin)
    ) {
        return (0, 0);
    }
    pci_config_mirror_for_family(crate::gpu::gsp_boot::GspFirmwareChipFamily::from_boot_id(
        boot,
    ))
}

/// `HYPERVISOR_TYPE` enum values from 580.178.04 `nv-hypervisor.h:31-38`.
/// Note that `0` is `OS_HYPERVISOR_XEN` — bare metal MUST send `HYPERVISOR_UNKNOWN` (`4`).
pub const HYPERVISOR_XEN: u32 = 0;
pub const HYPERVISOR_VMWARE: u32 = 1;
pub const HYPERVISOR_HYPERV: u32 = 2;
pub const HYPERVISOR_KVM: u32 = 3;
pub const HYPERVISOR_UNKNOWN: u32 = 4;

/// `BUSINFO` (`g_chipset_nvoc.h:220-227`, 10 bytes with trailing alignment pad): PCI IDs of the
/// first host bridge (`FHBBusInfo` at `+0x8a`) and chipset (`chipsetIDInfo` at `+0x94`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BusInfo {
    pub device_id: u16,
    pub vendor_id: u16,
    pub subdevice_id: u16,
    pub subvendor_id: u16,
    pub revision_id: u8,
}

/// What `GSP_SET_SYSTEM_INFO` carries from the PCI device (nouveau `r535_gsp_rpc_set_system_info`
/// & stock 580.178.04 `rpcGspSetSystemInfo_v17_00` / `clSyncWithGsp` / `GspSystemInfo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SystemInfo {
    pub bar0: u64,
    pub bar1: u64,
    pub bar3: u64,
    pub io: u64,
    /// `gpuEncodeDomainBusDevice(domain, bus, PCI_SLOT(devfn))`: `(domain << 32) | (bus << 8) | slot`.
    pub bdf: u64,
    pub max_user_va: u64,
    pub pci_config_mirror_base: u32,
    pub pci_config_mirror_size: u32,
    pub vendor: u16,
    pub device: u16,
    pub subsystem_vendor: u16,
    pub subsystem_device: u16,
    pub revision: u8,
    /// `OOR_ARCH` (`g_gpu_nvoc.h:362-366`): 0 = X86_64, 3 = AARCH64, 4 = NONE.
    pub oor_arch: u8,
    pub behind_bridge: bool,
    pub flr_supported: bool,
    pub bar0_64b: bool,
    pub upstream_l0s_unsupported: bool,
    pub upstream_l1_unsupported: bool,
    pub upstream_address_valid: bool,
    pub fhb_bus_info: BusInfo,
    pub chipset_id_info: BusInfo,
    /// `HYPERVISOR_TYPE` (`nv-hypervisor.h:31-38`): 4 (`HYPERVISOR_UNKNOWN`) on bare metal.
    pub hypervisor_type: u32,
    pub is_passthru: bool,
    pub link_cap: u32,
    pub host_page_size: u64,
}

impl Default for SystemInfo {
    fn default() -> Self {
        Self {
            bar0: 0,
            bar1: 0,
            bar3: 0,
            io: 0,
            bdf: 0,
            max_user_va: 0,
            pci_config_mirror_base: 0,
            pci_config_mirror_size: 0,
            vendor: 0,
            device: 0,
            subsystem_vendor: 0,
            subsystem_device: 0,
            revision: 0,
            oor_arch: 0,
            behind_bridge: false,
            flr_supported: false,
            bar0_64b: false,
            upstream_l0s_unsupported: false,
            upstream_l1_unsupported: false,
            upstream_address_valid: false,
            fhb_bus_info: BusInfo::default(),
            chipset_id_info: BusInfo::default(),
            hypervisor_type: HYPERVISOR_UNKNOWN,
            is_passthru: false,
            link_cap: 0,
            host_page_size: 0,
        }
    }
}

fn write_bus_info(out: &mut [u8], off: usize, b: &BusInfo) -> Result<()> {
    wr16(out, off, b.device_id)?;
    wr16(out, off + 2, b.vendor_id)?;
    wr16(out, off + 4, b.subdevice_id)?;
    wr16(out, off + 6, b.subvendor_id)?;
    wr8(out, off + 8, b.revision_id)
}

pub fn write_system_info(out: &mut [u8], s: &SystemInfo) -> Result<()> {
    span(out, 0, SYSTEM_INFO_BYTES)?;
    wr64(out, 0x00, s.bar0)?;
    wr64(out, 0x08, s.bar1)?;
    wr64(out, 0x10, s.bar3)?;
    wr64(out, 0x18, s.io)?;
    wr64(out, 0x20, s.bdf)?;
    wr64(out, 0x48, s.max_user_va)?;
    wr32(out, 0x50, s.pci_config_mirror_base)?; // pciConfigMirrorBase
    wr32(out, 0x54, s.pci_config_mirror_size)?; // pciConfigMirrorSize
    wr32(out, 0x58, u32::from(s.device) << 16 | u32::from(s.vendor))?;
    wr32(
        out,
        0x5c,
        u32::from(s.subsystem_device) << 16 | u32::from(s.subsystem_vendor),
    )?;
    wr32(out, 0x60, u32::from(s.revision))?;
    wr8(out, 0x68, s.oor_arch)?; // oorArch
    wr64(out, 0x70, 1)?; // clPdbProperties bit 0 (PDB_PROP_CL_PCIE_CONFIG_ACCESSIBLE)
    wr8(out, 0x7c, u8::from(s.behind_bridge))?; // bGpuBehindBridge
    wr8(out, 0x7d, u8::from(s.flr_supported))?; // bFlrSupported
    wr8(out, 0x7e, u8::from(s.bar0_64b))?; // b64bBar0Supported
    wr8(out, 0x84, u8::from(s.upstream_l0s_unsupported))?; // bUpstreamL0sUnsupported
    wr8(out, 0x85, u8::from(s.upstream_l1_unsupported))?; // bUpstreamL1Unsupported
    wr8(out, 0x89, u8::from(s.upstream_address_valid))?; // upstreamAddressValid
    write_bus_info(out, 0x8a, &s.fhb_bus_info)?; // FHBBusInfo
    write_bus_info(out, 0x94, &s.chipset_id_info)?; // chipsetIDInfo
    wr32(out, 0x344, s.hypervisor_type)?; // hypervisorType (4 = OS_HYPERVISOR_UNKNOWN)
    wr8(out, 0x34a, u8::from(s.is_passthru))?; // bIsPassthru
    wr32(out, 0x384, s.link_cap)?; // PCI_EXP_LNKCAP
    wr64(out, 0x398, s.host_page_size)
}

/// Base registry keys GSP-RM always boots with (`PACKED_REGISTRY_TABLE`: size, count, then
/// entries of nameOffset, type, data, length, then the NUL-terminated names).
pub const REGISTRY: [(&[u8], u32); 3] = [
    (b"RMSecBusResetEnable\0", 1),
    (b"RMForcePcieConfigSave\0", 1),
    (b"RMDevidCheckIgnore\0", 1),
];

/// `RmLogonRC = 1`, which both boot paths send after [`REGISTRY`] (see [`write_registry_with_options`]).
pub const LOGON_RC: (&[u8], u32) = (b"RmLogonRC\0", 1);

/// Feature-unlock options encoded into the `SET_REGISTRY` boot RPC alongside [`REGISTRY`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BootRegistryOptions {
    pub enable_resizable_bar: bool,
    pub enable_dyn_bar1_p2p: bool,
    pub unpriv_profiling: bool,
    pub disable_ecc: bool,
}

impl Default for BootRegistryOptions {
    fn default() -> Self {
        Self {
            enable_resizable_bar: true,
            enable_dyn_bar1_p2p: true,
            unpriv_profiling: true,
            disable_ecc: false,
        }
    }
}

/// Encodes only the 3 base [`REGISTRY`] keys into `out`.
pub fn write_registry(out: &mut [u8]) -> Result<usize> {
    write_registry_entries(out, &REGISTRY)
}

/// Encodes [`REGISTRY`], [`LOGON_RC`], and opt-in/default feature-unlock keys (`EnableResizableBar`,
/// `RMDynBar1P2PEnable`, `RMDisableFeatureDisablement`, `RMForceP2PType`,
/// `RMRestrictProfilingToAdminUsers`, and `RMEnableEcc = 0` when `disable_ecc` is set).
///
/// `RmLogonRC` is stock's `nv-reg.h` default (`NV_DEFINE_REG_ENTRY(__NV_RM_LOGON_RC, 1)`), which stock CPU-RM sends
/// with every other module parameter (`os_registry_init` -> `RmPackageRegistry`); GSP-RM reads it before it reports
/// Xids through `EVENT_OS_ERROR_LOG` (see [`crate::gpu::gsp_xid`]).
pub fn write_registry_with_options(out: &mut [u8], opts: &BootRegistryOptions) -> Result<usize> {
    let mut entries: [(&[u8], u32); 10] = [(b"\0", 0); 10];
    let mut n = 0usize;
    for &(name, val) in REGISTRY.iter() {
        entries[n] = (name, val);
        n += 1;
    }
    entries[n] = LOGON_RC;
    n += 1;
    if opts.enable_resizable_bar {
        entries[n] = (b"EnableResizableBar\0", 1);
        n += 1;
    }
    if opts.enable_dyn_bar1_p2p {
        entries[n] = (b"RMDynBar1P2PEnable\0", 1);
        n += 1;
        entries[n] = (b"RMDisableFeatureDisablement\0", 1);
        n += 1;
        entries[n] = (b"RMForceP2PType\0", 2);
        n += 1;
    }
    if opts.unpriv_profiling {
        entries[n] = (b"RMRestrictProfilingToAdminUsers\0", 0);
        n += 1;
    }
    if opts.disable_ecc {
        entries[n] = (b"RMEnableEcc\0", 0);
        n += 1;
    }
    write_registry_entries(out, &entries[..n])
}

fn write_registry_entries(out: &mut [u8], entries: &[(&[u8], u32)]) -> Result<usize> {
    let n = entries.len();
    let mut size = 8 + n * 16;
    for (name, _) in entries.iter() {
        size += name.len();
    }
    span(out, 0, size)?;
    wr32(out, 0, size as u32)?;
    wr32(out, 4, n as u32)?;
    let mut str_off = 8 + n * 16;
    for (i, (name, value)) in entries.iter().enumerate() {
        let e = 8 + i * 16;
        wr32(out, e, str_off as u32)?;
        wr8(out, e + 4, 1)?; // REGISTRY_TABLE_ENTRY_TYPE_DWORD
        wr32(out, e + 8, *value)?;
        wr32(out, e + 12, 4)?;
        copy(span_mut(out, str_off, name.len())?, name);
        str_off += name.len();
    }
    Ok(size)
}

/// Classification of a non-FMC Booter Unload run (`kgspExecuteBooterUnloadIfNeeded_TU102`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BooterUnloadOutcome {
    /// Booter Unload returned `mbox0 == 0` and WPR2 is cleared (`(wpr2_hi >> 4) == 0`).
    Clean,
    /// Booter Unload halted with a non-zero error code in `NV_PFALCON_FALCON_MAILBOX0`.
    MailboxError(u32),
    /// Booter Unload returned `mbox0 == 0`, but WPR2 remained active in `NV_PFB_PRI_MMU_WPR2_ADDR_HI`.
    Wpr2StillUp { lo: u32, hi: u32 },
}

/// Checks Booter Unload's mailbox status and post-unload WPR2 state against 580.178.04
/// `s_executeBooterUcode_TU102` / `kgspExecuteBooterUnloadIfNeeded_TU102`.
pub const fn classify_booter_unload(mbox0: u32, wpr2_lo: u32, wpr2_hi: u32) -> BooterUnloadOutcome {
    if mbox0 != 0 {
        return BooterUnloadOutcome::MailboxError(mbox0);
    }
    if (wpr2_hi >> 4) != 0 {
        return BooterUnloadOutcome::Wpr2StillUp {
            lo: wpr2_lo,
            hi: wpr2_hi,
        };
    }
    BooterUnloadOutcome::Clean
}

// ---- GspStaticConfigInfo (580.178.04: 0x700 bytes) ----

pub mod static_info {
    pub const BYTES: usize = 0x700;
    pub const GID: usize = 0x18;
    pub const FB_REGIONS: usize = 0x158;
    pub const FB_REGION_BYTES: usize = 0x38;
    pub const ENGINE_CAPS: usize = 0x534;
    pub const FB_LENGTH: usize = 0x548;
    pub const BAR1_PDE: usize = 0x680;
    pub const BAR2_PDE: usize = 0x688;
    /// `bIsMobile` of `GspStaticConfigInfo` (gsp_static_config.h order after `gpuNameString_Unicode`: `bGpuInternalSku`
    /// 0x66c ... `bIsTesla` 0x673, `bIsMobile` 0x674). [A] `_nv041368rm` (kgspInitRm)
    /// reads `+0x674` into GPU+0x94c (`PDB_PROP_GPU_IS_MOBILE`), `+0x675..0x677` into the RTD3 properties, in header order.
    pub const IS_MOBILE: usize = 0x674;
    /// `bIsGc6Rtd3Allowed`, `bIsGcOffRtd3Allowed` and `bIsGcoffLegacyAllowed`. [D] 580.196.07 `_nv041376rm`
    /// (`_kgspInitGpuProperties` inlined, 0x716d5e..0x716da6) stores `+0x675` in GPU+0x94e
    /// (`PDB_PROP_GPU_RTD3_GC6_SUPPORTED`), `+0x677` in GPU+0x959 (`_RTD3_GCOFF_SUPPORTED`) and `+0x678` in GPU+0x958
    /// (`_LEGACY_GCOFF_SUPPORTED`); `rm_get_power_info` tests +0x94e and the halfword at +0x958.
    pub const GC6_RTD3: usize = 0x675;
    pub const GCOFF_RTD3: usize = 0x677;
    pub const GCOFF_LEGACY: usize = 0x678;
    pub const SPLIT_VAS: usize = 0x69d;
    pub const INTERNAL_CLIENT: usize = 0x6c0;
    pub const INTERNAL_DEVICE: usize = 0x6c4;
    pub const INTERNAL_SUBDEVICE: usize = 0x6c8;
}

/// What the kernel side keeps from `GET_GSP_STATIC_INFO`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StaticInfo {
    pub fb_length: u64,
    pub bar1_pde: u64,
    pub bar2_pde: u64,
    pub split_vas: bool,
    pub client: u32,
    pub device: u32,
    pub subdevice: u32,
    pub engine_caps: [u32; 3],
    pub uuid: Option<[u8; 16]>,
    /// The client heap: the largest region that is not protected, less its reserved part.
    pub heap_base: u64,
    pub heap_limit: u64,
    /// GSP-RM 615: what the heap size the stock CPU-RM reports depends on in this region table
    /// (`fb_heap_gmc::PmaRegions::total`); all zero when not known (580).
    pub pma: crate::gpu::fb_heap_gmc::PmaRegions,
    /// GSP-RM 615: `BRANDING_IS_TESLA` of the static config (`bIsTesla`, `gpuIsTeslaBranded`); false when not
    /// decoded (580).
    pub is_tesla: bool,
    /// `BRANDING_IS_MOBILE` of the static config (`bIsMobile`, `PDB_PROP_GPU_IS_MOBILE`).
    pub is_mobile: bool,
    /// The GC6 / GC-OFF properties of the static config (`_kgspInitGpuProperties`).
    pub gcx: GcxSupport,
}

/// `PDB_PROP_GPU_RTD3_GC6_SUPPORTED`, `_RTD3_GCOFF_SUPPORTED` and `_LEGACY_GCOFF_SUPPORTED`, as GSP-RM reports them
/// in its static config. All false when not known (no GSP-RM static config).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GcxSupport {
    pub gc6_rtd3: bool,
    pub gcoff_rtd3: bool,
    pub gcoff_legacy: bool,
}

impl GcxSupport {
    /// `RmGetGpuGcxSupport(pGpu, NV_TRUE)`: the "Video Memory Self Refresh" line of `/proc/.../power`.
    pub const fn gc6(self) -> bool {
        self.gc6_rtd3
    }

    /// `RmGetGpuGcxSupport(pGpu, NV_FALSE)`: the "Video Memory Off" line, GC-OFF by RTD3 or the legacy path.
    pub const fn gcoff(self) -> bool {
        self.gcoff_rtd3 || self.gcoff_legacy
    }
}

fn hex_digit(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// Decodes an R580 `NV2080_CTRL_GPU_GET_GID_INFO_PARAMS` payload (`length` + `data[256]`) into
/// its canonical 16-byte binary GPU UUID.
///
/// Accepts a 16-byte binary GID (`length == 16`) or a canonical ASCII GID
/// `"GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"` (`length` in `40..=256`, with any trailing bytes
/// past byte 40 required to be NUL padding). Returns `None` on malformed length or syntax.
pub fn decode_gid_uuid(length: usize, data: &[u8]) -> Option<[u8; 16]> {
    if length > 256 || data.len() < length {
        return None;
    }
    let slice = &data[..length];
    if length == 16 {
        let mut u = [0u8; 16];
        copy(&mut u, slice);
        return Some(u);
    }
    if length >= 40 && slice[0] == b'G' && slice[1] == b'P' && slice[2] == b'U' && slice[3] == b'-'
    {
        if slice[12] != b'-' || slice[17] != b'-' || slice[22] != b'-' || slice[27] != b'-' {
            return None;
        }
        for &c in &slice[40..] {
            if c != 0 {
                return None;
            }
        }
        let mut u = [0u8; 16];
        let mut n = 0usize;
        let mut idx = 4usize;
        while idx < 40 {
            if idx == 12 || idx == 17 || idx == 22 || idx == 27 {
                idx += 1;
                continue;
            }
            let v = hex_digit(slice[idx])?;
            u[n / 2] |= v << if n & 1 == 0 { 4 } else { 0 };
            n += 1;
            idx += 1;
        }
        return Some(u);
    }
    None
}

pub fn parse_static_info(b: &[u8]) -> Result<StaticInfo> {
    use static_info::*;
    span(b, 0, BYTES)?;
    let mut s = StaticInfo {
        fb_length: rd64(b, FB_LENGTH)?,
        bar1_pde: rd64(b, BAR1_PDE)?,
        bar2_pde: rd64(b, BAR2_PDE)?,
        split_vas: rd8(b, SPLIT_VAS)? != 0,
        is_mobile: rd8(b, IS_MOBILE)? != 0,
        gcx: GcxSupport {
            gc6_rtd3: rd8(b, GC6_RTD3)? != 0,
            gcoff_rtd3: rd8(b, GCOFF_RTD3)? != 0,
            gcoff_legacy: rd8(b, GCOFF_LEGACY)? != 0,
        },
        client: rd32(b, INTERNAL_CLIENT)?,
        device: rd32(b, INTERNAL_DEVICE)?,
        subdevice: rd32(b, INTERNAL_SUBDEVICE)?,
        engine_caps: [
            rd32(b, ENGINE_CAPS)?,
            rd32(b, ENGINE_CAPS + 4)?,
            rd32(b, ENGINE_CAPS + 8)?,
        ],
        ..StaticInfo::default()
    };
    // gidInfo (NV2080_CTRL_GPU_GET_GID_INFO_PARAMS): index, flags, length, data[256]; binary (16 bytes) or ASCII
    // "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx"
    let glen = rd32(b, GID + 8)? as usize;
    let data = span(b, GID + 12, 256)?;
    s.uuid = decode_gid_uuid(glen, data);
    let regions = (rd32(b, FB_REGIONS)? as usize).min(16);
    let mut best = 0u64;
    for i in 0..regions {
        let e = FB_REGIONS + 8 + i * FB_REGION_BYTES;
        let (base, limit, reserved) = (rd64(b, e)?, rd64(b, e + 8)?, rd64(b, e + 16)?);
        let protected = rd8(b, e + 0x1e)? != 0;
        if protected || limit <= base {
            continue;
        }
        let len = limit - base + 1;
        if len > reserved && len - reserved > best {
            best = len - reserved;
            s.heap_base = base;
            s.heap_limit = limit - reserved;
        }
    }
    if best == 0 {
        return Err(Error::NotFound);
    }
    Ok(s)
}

/// `NV2080_CTRL_CMD_PERF_BOOST` (8 B CPU-RM control: `u32 flags @ 0`, `u32 duration @ 4`).
pub const CMD_PERF_BOOST: u32 = 0x2080_200a;
/// `NV2080_CTRL_CMD_INTERNAL_PERF_BOOST_SET_2X` (8 B physical/GSP-RM control:
/// `NvBool flags @ 0` + 3 pad bytes, `NvU32 duration @ 4`).
pub const CMD_INTERNAL_PERF_BOOST_SET_2X: u32 = 0x2080_0a9a;
pub const LEN_INTERNAL_PERF_BOOST_SET_2X: usize = 8;
/// `NV2080_CTRL_PERF_BOOST_DURATION_*` (seconds).
pub const PERF_BOOST_DURATION_MAX: u32 = 3600;
pub const PERF_BOOST_DURATION_INFINITE: u32 = 0xffff_ffff;

/// Validates `NV2080_CTRL_PERF_BOOST_PARAMS` (`params`, 8 B) and encodes
/// `NV2080_CTRL_INTERNAL_PERF_BOOST_SET_PARAMS_2X` into `out` (8 B), matching OpenRM
/// `subdeviceCtrlCmdKPerfBoost_IMPL` / `kperfBoostSet_IMPL`. Returns `(flags, duration)` on
/// success or `NV_ERR_INVALID_ARGUMENT` (`0x1f`) on invalid length or out-of-range duration.
#[inline]
pub fn translate_perf_boost_2x(
    params: &[u8],
    out: &mut [u8],
) -> core::result::Result<(u32, u32), u32> {
    const NV_ERR_INVALID_ARGUMENT: u32 = 0x1f;
    if params.len() < LEN_INTERNAL_PERF_BOOST_SET_2X || out.len() < LEN_INTERNAL_PERF_BOOST_SET_2X {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    let flags = rd32(params, 0).map_err(|_| NV_ERR_INVALID_ARGUMENT)?;
    let duration = rd32(params, 4).map_err(|_| NV_ERR_INVALID_ARGUMENT)?;
    if duration != PERF_BOOST_DURATION_INFINITE && duration > PERF_BOOST_DURATION_MAX {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    wr32(out, 0, flags & 0xff).map_err(|_| NV_ERR_INVALID_ARGUMENT)?;
    wr32(out, 4, duration).map_err(|_| NV_ERR_INVALID_ARGUMENT)?;
    Ok((flags, duration))
}

/// `NV2080_CTRL_CMD_PERF_SET_POWERSTATE` (4 B: `NvU32 powerState`, `0 = AC`, `1 = BATTERY`).
pub const CMD_PERF_SET_POWERSTATE: u32 = 0x2080_205b;
pub const PERF_POWER_SOURCE_AC: u32 = 0;
pub const PERF_POWER_SOURCE_BATTERY: u32 = 1;

/// `NV2080_CTRL_CMD_PERF_SET_AUX_POWER_STATE` (4 B: `NvU32 powerState`, `0..=4 = P0..=P4`).
pub const CMD_PERF_SET_AUX_POWER_STATE: u32 = 0x2080_2092;
/// `NV2080_CTRL_CMD_INTERNAL_PERF_GET_AUX_POWER_STATE` (4 B: `NvU32 powerState`).
pub const CMD_INTERNAL_PERF_GET_AUX_POWER_STATE: u32 = 0x2080_0a81;
pub const PERF_AUX_POWER_STATE_COUNT: u32 = 5;

/// Maps ACPI D-notifier event `0xD1..=0xD5` (`ACPI_NOTIFY_POWER_LEVEL_D1..D5`) to
/// `NV2080_CTRL_PERF_AUX_POWER_STATE_P0..=P4` (`0..=4`), matching `RmHandleDNotifierEvent`.
pub const fn aux_power_state_for_dnotifier(event_type: u32) -> Option<u32> {
    match event_type {
        0xd1..=0xd5 => Some(event_type - 0xd1),
        _ => None,
    }
}

/// Encodes `NV_ACPI_GENERIC_FUNC_CALLBACKS` `inOutData` for `_kperfSendPostPowerStateCallback`
/// (`NV_ACPI_CALLBACKS_ARG_POSTPOWERSTATE_NOTIFY` bit 2 + `CURRENTPOWERSTATE` bits 7:4).
pub const fn post_power_state_callback_arg(aux_power_state: u32) -> u32 {
    (1 << 2) | ((aux_power_state & 0xf) << 4)
}

/// `gpuSetGC6SBIOSCapabilities_IMPL` (`gpu.c:6100`): true when `NV_JT_FUNC_CAPS_JT_ENABLED`
/// (bit 0) is set and `REVISION_ID` (`bits 31:20`) is `0x103` (`1.03`) or `0x200` (`2.00`).
pub const fn jt_sbios_caps_enabled(jt_caps: u32) -> bool {
    let rev = (jt_caps >> 20) & 0xfff;
    (jt_caps & 1) != 0 && (rev == 0x103 || rev == 0x200)
}

/// `NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE` (`ctrl2080internal.h:1480`).
pub const CMD_INTERNAL_INTR_GET_KERNEL_TABLE: u32 = 0x2080_0a5c;
/// Baseline size of `NV2080_CTRL_INTERNAL_INTR_GET_KERNEL_TABLE_PARAMS` on R580 / 615.71.09
/// (`2,112` B; `620.85.02` / `621.73.03` grew to `2,128` B (`0x850`) by appending
/// `disabledGinMessage` in `ctrl2080internal.h:1497`).
pub const INTR_KERNEL_TABLE_BYTES_580: usize = 0x840;

/// Parameter-block size of `NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE` (`0x2080_0a5c`)
/// for the active RM ABI: `2,112` B (`0x840`) on R580 and `615.71.09`, `2,128` B (`0x850`) on
/// `620.85.02` and `621.73.03`, read directly from the active export table (`control_info_in`).
pub fn intr_kernel_table_param_size(gmc: bool) -> usize {
    let abi = if gmc {
        crate::rmapi::abi::Abi::Gmc
    } else {
        crate::rmapi::abi::Abi::R580
    };
    crate::rmapi::server::control_info_in(abi, CMD_INTERNAL_INTR_GET_KERNEL_TABLE)
        .map(|m| m.param_size as usize)
        .unwrap_or(INTR_KERNEL_TABLE_BYTES_580)
}

/// `MC_ENGINE_IDX_DISP` (`engine_idx.h`): unchanged across R580 and GMCAPI/R620.
pub const MC_ENGINE_IDX_DISP: u16 = 0x02;
/// `MC_ENGINE_IDX_DISP_LOW` on R580 (`580.178.04` `inc/kernel/gpu/intr/engine_idx.h:163`).
pub const MC_ENGINE_IDX_DISP_LOW_580: u16 = 177;
/// `MC_ENGINE_IDX_DISP_LOW` on GMCAPI/R620+ (`620.73.04` `inc/kernel/gpu/intr/engine_idx.h:168`),
/// shifted +4 by `MC_ENGINE_IDX_RESERVED92..95` before `MC_ENGINE_IDX_ESCHED`.
/// On R620+, index `177` (`0xb1`) is `MC_ENGINE_IDX_GSPLITE2`, so selection must be ABI-aware.
pub const MC_ENGINE_IDX_DISP_LOW_GMC: u16 = 181;

/// Returns the `MC_ENGINE_IDX_DISP_LOW` engine index for the active GSP-RM ABI
/// (`false` = R580 -> `177`/`0xb1`, `true` = GMCAPI/R620+ -> `181`/`0xb5`).
pub const fn mc_engine_idx_disp_low(gmc: bool) -> u16 {
    if gmc {
        MC_ENGINE_IDX_DISP_LOW_GMC
    } else {
        MC_ENGINE_IDX_DISP_LOW_580
    }
}

/// Resolves the Display stall interrupt vector (`SLOT_DISP`) from a GSP-RM
/// `NV2080_CTRL_CMD_INTERNAL_INTR_GET_KERNEL_TABLE` (`0x2080_0a5c`, `0x840`-byte) reply.
///
/// Prefers `MC_ENGINE_IDX_DISP_LOW` (`177`/`0xb1` on R580, `181`/`0xb5` on GMCAPI/R620+,
/// `engine_idx.h:163` / `:168`) for Ada/Hopper+ VBLANK delivery
/// (`disp_common_kern_ctrl_minimal.c:445`), falling back to `MC_ENGINE_IDX_DISP` (`0x02`) on
/// Turing/Ampere. Returns `u32::MAX` when neither entry carries a valid stall vector (`< 2048`).
pub fn resolve_disp_stall_vector(table: &[u8], gmc: bool) -> u32 {
    let n = rd32(table, 0).unwrap_or(0).min(128) as usize;
    let disp_low_idx = mc_engine_idx_disp_low(gmc);
    let mut disp_vec = u32::MAX;
    let mut disp_low_vec = u32::MAX;
    for i in 0..n {
        let r = 4 + 16 * i;
        let Ok(idx) = rd16(table, r) else {
            break;
        };
        let Ok(stall) = rd32(table, r + 8) else {
            break;
        };
        if stall == u32::MAX || stall >= 32 * 64 {
            continue;
        }
        if idx == disp_low_idx {
            disp_low_vec = stall;
        } else if idx == MC_ENGINE_IDX_DISP {
            disp_vec = stall;
        }
    }
    if disp_low_vec != u32::MAX {
        disp_low_vec
    } else {
        disp_vec
    }
}

/// `NVA06F_CTRL_CMD_SET_ERROR_NOTIFIER` (`0xa06f_0108`, 1 B: `NvBool bNotifyEachChannelInTSG`).
pub const CMD_CHANNEL_SET_ERROR_NOTIFIER: u32 = 0xa06f_0108;
/// `NVA06F_CTRL_CMD_GET_CONTEXT_ID` (`0xa06f_0113`, 4 B: `NvU32 contextId`).
pub const CMD_CHANNEL_GET_CONTEXT_ID: u32 = 0xa06f_0113;
/// `sizeof(NvNotification)` (`nvgputypes.h:57-64`).
pub const NV_NOTIFICATION_BYTES: usize = 16;
/// `ROBUST_CHANNEL_GR_EXCEPTION` (`nverror.h:37`), written to `info32` by `SET_ERROR_NOTIFIER`.
pub const ROBUST_CHANNEL_GR_EXCEPTION: u32 = 13;
/// `notifierStatus` (`0xffff`) written by `krcErrorSetNotifier_IMPL`.
pub const ERROR_NOTIFIER_STATUS: u16 = 0xffff;

/// Encodes a 16-byte `NvNotification` record matching stock `notifyFillNvNotification`
/// (`method_notification.c:154-186` in 580.178.04 & 620.73.04):
/// - `+0..+4`: `timeStamp.nanoseconds[0]` = high 32 bits of `time_ns`
/// - `+4..+8`: `timeStamp.nanoseconds[1]` = low 32 bits of `time_ns`
/// - `+8..+12`: `info32`
/// - `+12..+14`: `info16`
/// - `+14..+16`: `status` (callers must write bytes `0..14` before `14..16` with a release fence).
pub const fn encode_nv_notification(
    time_ns: u64,
    info32: u32,
    info16: u16,
    status: u16,
) -> [u8; NV_NOTIFICATION_BYTES] {
    let hi = (time_ns >> 32) as u32;
    let lo = time_ns as u32;
    [
        hi as u8,
        (hi >> 8) as u8,
        (hi >> 16) as u8,
        (hi >> 24) as u8,
        lo as u8,
        (lo >> 8) as u8,
        (lo >> 16) as u8,
        (lo >> 24) as u8,
        info32 as u8,
        (info32 >> 8) as u8,
        (info32 >> 16) as u8,
        (info32 >> 24) as u8,
        info16 as u8,
        (info16 >> 8) as u8,
        status as u8,
        (status >> 8) as u8,
    ]
}

/// Formats slot 0 of a channel's error notifier for `NVA06F_CTRL_CMD_SET_ERROR_NOTIFIER`
/// (`ROBUST_CHANNEL_GR_EXCEPTION`, `NV2080_ENGINE_TYPE_*` in `info16`, status `0xffff`).
pub const fn error_notifier_record(
    time_ns: u64,
    engine_nv2080: u32,
) -> [u8; NV_NOTIFICATION_BYTES] {
    encode_nv_notification(
        time_ns,
        ROBUST_CHANNEL_GR_EXCEPTION,
        engine_nv2080 as u16,
        ERROR_NOTIFIER_STATUS,
    )
}

/// Returns `(prefix_len, tail_len)` for writing a 16-byte `NvNotification` at `addr` so that
/// `status` (`+14..+16`) is never published before `info16` (`+12..+14`): 4-byte-aligned addresses
/// publish `info16 + status` together (`12 + 4`), while unaligned addresses write `info16` in the
/// 14-byte prefix and `status` in the 2-byte tail (`14 + 2`).
pub const fn notifier_prefix_tail(addr: u64) -> (usize, usize) {
    if addr.is_multiple_of(4) {
        (12, 4)
    } else {
        (14, 2)
    }
}

/// Writes `bytes` to VRAM starting at `addr` using checked 4-byte-aligned `rd32`/`wr32` accesses.
/// Returns the last written 4-byte-aligned address when `bytes` is non-empty.
pub fn write_vram_bytes<E>(
    mut rd32: impl FnMut(u64) -> core::result::Result<u32, E>,
    mut wr32: impl FnMut(u64, u32) -> core::result::Result<(), E>,
    addr: u64,
    bytes: &[u8],
) -> core::result::Result<Option<u64>, E> {
    let mut cur = addr;
    let mut pos = 0usize;
    let mut last_word = None;
    while pos < bytes.len() {
        let word_addr = cur & !3;
        let byte_in_word = (cur & 3) as usize;
        let take = (4 - byte_in_word).min(bytes.len() - pos);
        let word = if take == 4 {
            crate::le::idx::u32(bytes, pos)
        } else {
            let mut buf = [0u8; 4];
            crate::le::idx::put_u32(&mut buf, 0, rd32(word_addr)?);
            crate::le::idx::copy(
                &mut buf[byte_in_word..byte_in_word + take],
                &bytes[pos..pos + take],
            );
            crate::le::idx::u32(&buf, 0)
        };
        wr32(word_addr, word)?;
        last_word = Some(word_addr);
        cur = cur.saturating_add(take as u64);
        pos += take;
    }
    Ok(last_word)
}

/// Writes a 16-byte `NvNotification` record to VRAM at `addr` (aligned or unaligned) using
/// checked 4-byte-aligned `rd32`/`wr32` accesses, ordering `info16` strictly before `status`
/// with a release fence and performing a same-device readback of the final written word so
/// posted PCI writes are drained before reporting success.
pub fn write_vram_notification_ordered<E>(
    mut rd32: impl FnMut(u64) -> core::result::Result<u32, E>,
    mut wr32: impl FnMut(u64, u32) -> core::result::Result<(), E>,
    addr: u64,
    rec: &[u8; NV_NOTIFICATION_BYTES],
) -> core::result::Result<(), E> {
    let (prefix_len, _) = notifier_prefix_tail(addr);
    write_vram_bytes(&mut rd32, &mut wr32, addr, &rec[..prefix_len])?;
    core::sync::atomic::fence(core::sync::atomic::Ordering::Release);
    if let Some(last_word) = write_vram_bytes(
        &mut rd32,
        &mut wr32,
        addr + prefix_len as u64,
        &rec[prefix_len..],
    )? {
        let _ = rd32(last_word)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn ga10x_events_take_msix_then_msi_then_intx() {
        // GA100 (81:00.0) has only MSI-X (Count=6): an MSI-only request gives -EINVAL ("events off"), so the
        // non-stall events never arm. Stock takes every MSI-X line up to NV_RM_MAX_MSIX_LINES (8), then MSI,
        // then INTx (OGKM nv.c nv_start_device, nv-msi.c nv_init_msix [A]).
        let glue = include_str!("../../kernel/ga10x_events.rs");
        for pci in ["g.pci", "pci"] {
            assert!(glue.contains(&std::format!(
                "nv_rs_irq_prepare({pci}, MSIX | MSI | INTX, 8, &GA10X_OPS"
            )));
        }
        let (_, top) = glue
            .split_once("unsafe extern \"C\" fn ga10x_top(")
            .unwrap();
        let (top, _) = top.split_once("\n}").unwrap();
        for spin in ["AtomicBool", "compare_exchange", "spin_loop"] {
            assert!(!top.contains(spin));
        }

        // Serialize vectors in the IRQ adapter so forced IRQ threads get priority inheritance on RT.
        let adapter = include_str!("../../../../kernel-open/nvidia/irq_adapter.c");
        let (_, top) = adapter
            .split_once("static irqreturn_t nv_rs_irq_top(")
            .unwrap();
        let (top, _) = top.split_once("\n}").unwrap();
        let (before, after) = top
            .split_once("owner->ops.top(owner->context, v->index)")
            .unwrap();
        assert!(before.contains("spin_lock_irqsave(&owner->top_lock, flags);"));
        assert!(after.contains("spin_unlock_irqrestore(&owner->top_lock, flags);"));
    }

    extern crate std;
    use super::*;
    use std::vec;
    use std::vec::Vec;

    /// Runs [`fb_flush_wait`] against a flush that reads `busy` for `busy_reads` reads (`u64::MAX`: never completes),
    /// with a clock that `pause` advances by 1 us. Returns (completed, reads, elapsed ns).
    fn run_fb_flush_wait(busy_reads: u64, busy: u32) -> (bool, u64, u64) {
        use core::cell::Cell;
        let (reads, now) = (Cell::new(0u64), Cell::new(1_000_000u64));
        let done = fb_flush_wait(
            || {
                reads.set(reads.get() + 1);
                if reads.get() > busy_reads {
                    0
                } else {
                    busy
                }
            },
            || now.get(),
            || now.set(now.get() + 1000),
        );
        (done, reads.get(), now.get() - 1_000_000)
    }

    #[test]
    fn fb_flush_wait_idle_completes_on_first_read() {
        assert_eq!(run_fb_flush_wait(0, 0b01), (true, 1, 0));
    }

    #[test]
    fn fb_flush_wait_outlasting_the_fast_reads_still_completes() {
        let n = u64::from(FB_FLUSH_FAST_READS);
        assert_eq!(run_fb_flush_wait(n, 0b01), (true, n + 1, 0));
        // About 5 ms busy completes inside the time bound.
        assert_eq!(
            run_fb_flush_wait(n + 5000, 0b01),
            (true, n + 5001, 5_000_000)
        );
    }

    #[test]
    fn fb_flush_wait_stuck_times_out_after_the_time_bound() {
        let (done, reads, elapsed) = run_fb_flush_wait(u64::MAX, 0b01);
        assert!(!done);
        assert!(elapsed > FB_FLUSH_TIMEOUT_US * 1000);
        assert!(elapsed <= FB_FLUSH_TIMEOUT_US * 1000 + 1000);
        assert!(reads > u64::from(FB_FLUSH_FAST_READS) + FB_FLUSH_TIMEOUT_US);
    }

    #[test]
    fn fb_flush_wait_treats_bit1_as_busy() {
        assert_eq!(run_fb_flush_wait(2, 0b10), (true, 3, 0));
    }

    #[test]
    fn xal_fb_flush_wait_matches_gh100_token_and_bus_loss_rules() {
        // Bit 31 clear = idle -> immediate completion.
        assert!(xal_uflush_completed(500, 490));
        // Bit 31 set, distance <= 140 -> still busy.
        assert!(!xal_uflush_completed(500, XAL_UFLUSH_STATUS_BUSY | 500));
        assert!(!xal_uflush_completed(500, XAL_UFLUSH_STATUS_BUSY | 360));
        // Bit 31 set, completed advanced past start (unsigned wrap > 140) -> completed.
        assert!(xal_uflush_completed(500, XAL_UFLUSH_STATUS_BUSY | 501));
        assert!(xal_uflush_completed(
            XAL_UFLUSH_TOKEN_MASK,
            XAL_UFLUSH_STATUS_BUSY
        ));
        // Bus loss (0xffff_ffff) is never treated as completed.
        assert!(!xal_uflush_completed(500, u32::MAX));
        assert!(!xal_fb_flush_wait(u32::MAX, || 0, || 0, || {}));
        assert!(!xal_fb_flush_wait(500, || u32::MAX, || 0, || {}));
        let mut step = 0u32;
        let ok = xal_fb_flush_wait(
            500,
            || {
                step += 1;
                if step < 3 {
                    XAL_UFLUSH_STATUS_BUSY | 495
                } else {
                    XAL_UFLUSH_STATUS_BUSY | 501
                }
            },
            || 0,
            || {},
        );
        assert!(ok);
        assert_eq!(step, 3);
    }

    #[test]
    fn sysmembar_flush_selection_matches_stock_580_per_chip() {
        use crate::gpu::chip_arch::BootId;
        let id = |arch: u32, imp: u32| BootId::decode(0, (arch << 24) | (imp << 20));
        // Turing, Ampere, Ada -> LegacyUflush (0x70000)
        assert_eq!(
            SysmembarFlush::for_boot(id(0x16, 0x2)),
            SysmembarFlush::LegacyUflush
        );
        assert_eq!(
            SysmembarFlush::for_boot(id(0x17, 0x0)),
            SysmembarFlush::LegacyUflush
        );
        assert_eq!(
            SysmembarFlush::for_boot(id(0x19, 0x2)),
            SysmembarFlush::LegacyUflush
        );
        // GH100, GB100, GB102 -> GspControl (0x2080_0a70)
        assert_eq!(
            SysmembarFlush::for_boot(id(0x18, 0x0)),
            SysmembarFlush::GspControl
        );
        assert_eq!(
            SysmembarFlush::for_boot(id(0x1a, 0x0)),
            SysmembarFlush::GspControl
        );
        assert_eq!(
            SysmembarFlush::for_boot(id(0x1a, 0x2)),
            SysmembarFlush::GspControl
        );
        // GB10B, GB110, GB112, GB20x, GB20B -> XalUflush (0x10f800/0x10f804)
        assert_eq!(
            SysmembarFlush::for_boot(id(0x1a, 0xb)),
            SysmembarFlush::XalUflush
        );
        assert_eq!(
            SysmembarFlush::for_boot(id(0x1a, 0x6)),
            SysmembarFlush::XalUflush
        );
        assert_eq!(
            SysmembarFlush::for_boot(id(0x1b, 0x2)),
            SysmembarFlush::XalUflush
        );
        assert_eq!(
            SysmembarFlush::for_boot(id(0x1b, 0xb)),
            SysmembarFlush::XalUflush
        );
    }

    #[test]
    fn ga100_uses_the_turing_falcon_path() {
        use GspFirmwareChipFamily::*;
        for (f, tu) in [
            (Tu10x, true),
            (Tu11x, true),
            (Ga100, true),
            (Ga10x, false),
            (Ad10x, false),
        ] {
            assert_eq!(uses_tu_falcons(f), tu, "{f:?}");
        }
        assert!(!is_turing(Ga100));
    }

    #[test]
    fn ga100_has_no_display() {
        use GspFirmwareChipFamily::*;
        for (f, d) in [
            (Tu10x, true),
            (Tu11x, true),
            (Ga100, false),
            (Ga10x, true),
            (Ad10x, true),
            (Null, true),
            (Gh100, false),
            (Gb10x, false),
            (Gb20x, true),
            (Gb10y, true),
            (Gb20y, true),
        ] {
            assert_eq!(has_display(f), d, "{f:?}");
        }
    }

    #[test]
    fn display_fused_off_reads_no_fuse_on_ga100() {
        use GspFirmwareChipFamily::*;
        // stock gpuFuseSupportsDisplay_d69453: GA100, GH100, GB10x read no fuse and have no display
        for f in [Ga100, Gh100, Gb10x] {
            assert!(
                display_fused_off(f, |r| panic!("{f:?} read {r:#x}")),
                "{f:?}"
            );
        }
        // stock gpuFuseSupportsDisplay_e661f0: GB20B/GB20C (Gb20y) read no fuse and always have display
        assert!(!display_fused_off(Gb20y, |r| panic!("Gb20y read {r:#x}")));
        let fuse = |reg: u32, v: u32| {
            move |r: u32| {
                assert_eq!(r, reg);
                v
            }
        };
        assert!(!display_fused_off(Tu10x, fuse(0x2_1c04, 0)));
        assert!(!display_fused_off(Tu10x, fuse(0x2_1c04, 0xbadf_1101)));
        assert!(display_fused_off(Tu10x, fuse(0x2_1c04, 1)));
        assert!(display_fused_off(Tu11x, fuse(0x2_1c04, 1)));
        for f in [Ga10x, Ad10x, Gb20x, Gb10y] {
            assert!(display_fused_off(f, fuse(0x82_0c04, 1)), "{f:?}");
            assert!(!display_fused_off(f, fuse(0x82_0c04, 0)), "{f:?}");
            // a PRI error with bit 0 set is not fused off
            assert!(!display_fused_off(f, fuse(0x82_0c04, 0xbadf_1101)), "{f:?}");
        }
    }

    #[test]
    fn nvgi_wrapped_prom_starts_at_the_first_pci_rom_image() {
        // A100 PCIe 40 GB PROM: an "NVGI" header, then the PCI ROM image (0x55aa) at 0x5e00.
        let mut prom = vec![0u8; 0x1_0000];
        prom[..4].copy_from_slice(b"NVGI");
        prom[0x5dc..0x5de].copy_from_slice(&[0x55, 0xaa]); // unaligned 0x55aa bytes inside the header area
        prom[0x5e00..0x5e02].copy_from_slice(&[0x55, 0xaa]);
        let rd32 = |p: &[u8], o: usize| u32::from_le_bytes([p[o], p[o + 1], p[o + 2], p[o + 3]]);
        assert_eq!(pci_rom_offset(|o| rd32(&prom, o), prom.len()), 0x5e00);
        // A plain ROM (and an NVGI header with no PCI image) keeps offset 0.
        let mut plain = vec![0u8; 0x1000];
        plain[..2].copy_from_slice(&[0x55, 0xaa]);
        assert_eq!(pci_rom_offset(|o| rd32(&plain, o), plain.len()), 0);
        let mut bare = vec![0u8; 0x1000];
        bare[..4].copy_from_slice(b"NVGI");
        assert_eq!(pci_rom_offset(|o| rd32(&bare, o), bare.len()), 0);
    }

    #[test]
    fn short_prom_reads_only_whole_words_below_len() {
        // `rd32` may read only a whole word below `len`; a reader that indexes the slice panics otherwise.
        let rd32 = |p: &[u8], o: usize| {
            u32::from_le_bytes(p[o..o + 4].try_into().expect("read past the PROM"))
        };
        for len in 0..4 {
            let p = vec![0u8; len];
            assert_eq!(pci_rom_offset(|o| rd32(&p, o), len), 0);
        }
        // An NVGI PROM of 0x201 bytes: the word at 0x200 does not fit, so it is not read.
        let mut p = vec![0u8; 0x201];
        p[..4].copy_from_slice(b"NVGI");
        p[0x200] = 0x55;
        assert_eq!(pci_rom_offset(|o| rd32(&p, o), p.len()), 0);
        // The last whole word fits: an image at 0x200 in a 0x204-byte PROM is found.
        let mut p = vec![0u8; 0x204];
        p[..4].copy_from_slice(b"NVGI");
        p[0x200..0x202].copy_from_slice(&[0x55, 0xaa]);
        assert_eq!(pci_rom_offset(|o| rd32(&p, o), p.len()), 0x200);
    }

    #[test]
    fn booters_parse_as_on_the_rtx_3090() {
        let b = parse_booter(include_bytes!("ucode/booter_load_ga102.bin")).unwrap();
        assert_eq!(b.data_off, 0x378);
        assert_eq!(b.ucode.image_len, 0xec00);
        assert_eq!((b.ucode.imem_base_img, b.ucode.imem_size), (0x100, 0x8900));
        assert_eq!((b.ucode.dmem_base_img, b.ucode.dmem_size), (0x8a00, 0x6200));
        assert_eq!((b.ucode.sig_base_img, b.ucode.dmem_sign), (0x8a10, 0x10));
        assert_eq!((b.ucode.sig_count, b.ucode.sig_size), (2, 384));
        assert_eq!(
            (b.ucode.fuse_ver, b.ucode.engine_id, b.ucode.ucode_id),
            (1, 1, 3)
        );
        assert_eq!(b.ucode.fuse_register().unwrap(), 0x824148);
        // the fuse read 1 on the card: signature 0
        assert_eq!(b.ucode.signature_index(1).unwrap(), 0);
        let u = parse_booter(include_bytes!("ucode/booter_unload_ga102.bin")).unwrap();
        assert_eq!(
            (
                u.ucode.imem_size,
                u.ucode.dmem_base_img,
                u.ucode.sig_base_img
            ),
            (0x4f00, 0x5000, 0x5010)
        );
    }

    #[test]
    fn booter_signature_follows_s_patch_booter_ucode_signature() {
        // one signature: index 0, and the fuse is not read
        let mut b = parse_booter(include_bytes!("ucode/booter_load_ga100.bin")).unwrap();
        assert_eq!(b.ucode.sig_count, 1);
        assert_eq!(
            b.signature_index(|| panic!("fuse read for one signature")),
            Ok(0)
        );
        // more than one: numSigs - 1 - fuse version (highest set bit + 1), refused past the last
        b.ucode.sig_count = 3;
        assert_eq!(b.signature_index(|| Ok(0)), Ok(2));
        assert_eq!(b.signature_index(|| Ok(1)), Ok(1));
        assert_eq!(b.signature_index(|| Ok(0x3)), Ok(0));
        assert!(b.signature_index(|| Ok(0x4)).is_err());
        // a PRI error is past the last signature; a fuse register error is passed on
        assert!(b.signature_index(|| Ok(0xbadf_1100)).is_err());
        assert_eq!(
            b.signature_index(|| Err(Error::BadLayout)),
            Err(Error::BadLayout)
        );
    }

    #[test]
    fn gsp_debug_mode_reads_the_family_fuse() {
        use GspFirmwareChipFamily::*;
        // NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS: TU102 0x2174c, GA100 0x82074c; bit 0 clear is debug mode
        let at = |want: u32, v: u32| {
            move |r: u32| {
                assert_eq!(r, want);
                v
            }
        };
        assert_eq!(gsp_debug_mode(Tu10x, at(0x2_174c, 1)), Some((1, false)));
        assert_eq!(gsp_debug_mode(Tu11x, at(0x2_174c, 0)), Some((0, true)));
        assert_eq!(gsp_debug_mode(Ga100, at(0x82_074c, 1)), Some((1, false)));
        assert_eq!(gsp_debug_mode(Ga100, at(0x82_074c, 0)), Some((0, true)));
        // on GA100 a PRI error is not a fuse value
        assert_eq!(
            gsp_debug_mode(Ga100, at(0x82_074c, 0xbadf_1100)),
            Some((0xbadf_1100, false))
        );
        // Turing keeps the master rule: bit 0 clear, a PRI error included, is debug mode
        assert_eq!(
            gsp_debug_mode(Tu10x, at(0x2_174c, 0xbadf_1100)),
            Some((0xbadf_1100, true))
        );
        for f in [Ga10x, Ad10x, Gh100, Gb10x, Gb20x] {
            assert_eq!(gsp_debug_mode(f, |_| panic!("{f:?}")), None);
        }
    }

    #[test]
    fn turing_booters_parse_from_the_580_bindata() {
        // g_bindata_kgspGetBinArchiveBooterLoadUcode_TU102.c: header {0, 0x100, 0x8500, 0x6200, 1, 0x100, 0x8400},
        // patch location 0x8700, one 16-byte signature, patch meta {fuse 0, engine 1 (SEC2), ucode 0xd}
        let b = parse_booter(include_bytes!("ucode/booter_load_tu102.bin")).unwrap();
        assert_eq!((b.ns_off, b.ns_size), (0, 0x100));
        assert_eq!((b.ucode.imem_base_img, b.ucode.imem_size), (0x100, 0x8400));
        assert_eq!((b.ucode.dmem_base_img, b.ucode.dmem_size), (0x8500, 0x6200));
        assert_eq!(
            (b.ucode.sig_base_img, b.ucode.sig_count, b.ucode.sig_size),
            (0x8700, 1, 16)
        );
        assert_eq!(
            (b.ucode.fuse_ver, b.ucode.engine_id, b.ucode.ucode_id),
            (0, 1, 0xd)
        );
        // ksec2ReadUcodeFuseVersion is 0 on Turing: s_patchBooterUcodeSignature takes the last signature
        assert_eq!(b.ucode.signature_index(0).unwrap(), 0);
        let b = parse_booter(include_bytes!("ucode/booter_load_tu116.bin")).unwrap();
        assert_eq!(
            (
                b.ucode.imem_size,
                b.ucode.dmem_base_img,
                b.ucode.sig_base_img
            ),
            (0x8300, 0x8400, 0x8600)
        );
        let u = parse_booter(include_bytes!("ucode/booter_unload_tu102.bin")).unwrap();
        assert_eq!(
            (u.ns_size, u.ucode.imem_size, u.ucode.dmem_base_img),
            (0x100, 0x4b00, 0x4c00)
        );
        let u = parse_booter(include_bytes!("ucode/booter_unload_tu116.bin")).unwrap();
        assert_eq!((u.ucode.imem_size, u.ucode.sig_base_img), (0x4a00, 0x4d00));
    }

    fn rom_with_fwsec_v2(desc: &[u32; 15], len: usize) -> (Vec<u8>, VbiosFwsec) {
        let mut rom = vec![0u8; len];
        for (i, v) in desc.iter().enumerate() {
            wr32(&mut rom, 0x400 + 4 * i, *v).unwrap();
        }
        (
            rom,
            VbiosFwsec {
                desc: 0x400,
                ..VbiosFwsec::default()
            },
        )
    }

    const V2: [u32; 15] = [
        60 << 16 | 2 << 8 | 1,
        0,
        0,
        0,
        0x40,
        0,
        0x300,
        0,
        0x100,
        0x180,
        0x300,
        0,
        0x120,
        0,
        0,
    ];

    #[test]
    fn fwsec_v2_layout_follows_the_descriptor() {
        let (rom, v) = rom_with_fwsec_v2(&V2, 0x1000);
        let f = parse_fwsec_v2(&rom, &v).unwrap();
        assert_eq!((f.rom_code, f.rom_data), (0x43c, 0x73c));
        assert_eq!((f.imem_ns_pa, f.imem_ns_size), (0, 0x180));
        assert_eq!((f.imem_sec_pa, f.imem_sec_size), (0x100, 0x200));
        assert_eq!(
            (f.code_bytes(), f.data_bytes(), f.interface),
            (0x300, 0x200, 0x40)
        );
        assert!(parse_fwsec(&rom, &v).is_err());
        let mut d = [0u8; BL_DMEM_DESC_BYTES];
        write_bl_dmem_desc(&mut d, 0x1_2345_6700, 0x8900, &f).unwrap();
        assert_eq!(rd32(&d, 0x20).unwrap(), 4);
        assert_eq!(
            (rd32(&d, 0x24).unwrap(), rd32(&d, 0x28).unwrap()),
            (0x2345_6700, 1)
        );
        assert_eq!(
            (rd32(&d, 0x34).unwrap(), rd32(&d, 0x38).unwrap()),
            (0x100, 0x200)
        );
        assert_eq!(
            (rd64(&d, 0x40).unwrap(), rd32(&d, 0x48).unwrap()),
            (0x8900, 0x120)
        );
    }

    #[test]
    fn fwsec_v2_is_found_through_the_bit_table_as_app_05() {
        let mut rom = rom_with_fwsec();
        rom[0x304] = 0x05;
        for (i, v) in V2.iter().enumerate() {
            wr32(&mut rom, 0x400 + 4 * i, *v).unwrap();
        }
        let v = find_fwsec(&rom).unwrap();
        assert_eq!(v.desc, 0x400);
        assert_eq!(parse_fwsec_v2(&rom, &v).unwrap().rom_data, 0x73c);
        rom[0x304] = 0x45;
        assert!(find_fwsec(&rom).is_err());
        // a 0x05 entry with a V1 descriptor first: skipped for the 0x85 entry after it
        rom[0x303] = 2;
        rom[0x304] = 0x05;
        wr32(&mut rom, 0x306, 0x800).unwrap();
        wr32(&mut rom, 0x800, 60 << 16 | 1 << 8 | 1).unwrap();
        rom[0x30a] = 0x85;
        wr32(&mut rom, 0x30c, 0x400).unwrap();
        assert_eq!(find_fwsec(&rom).unwrap().desc, 0x400);
        rom[0x30a] = 0x45;
        assert!(find_fwsec(&rom).is_err());
        // a 0x05 entry whose V2 header is the ROM's last word: its body is missing, the 0x85 after it is taken
        rom[0x30a] = 0x85;
        let end = rom.len() - 4;
        wr32(&mut rom, 0x306, end as u32).unwrap();
        wr32(&mut rom, end, 60 << 16 | 2 << 8 | 1).unwrap();
        assert_eq!(find_fwsec(&rom).unwrap().desc, 0x400);
    }

    /// A Turing-falcon family (Turing, GA100) starts FWSEC only through the generic bootloader, which needs a V2
    /// descriptor: `kgspExecuteHsFalcon_TU102` answers `NV_ERR_NOT_SUPPORTED` for a V3 (`BOOT_FROM_HS`) ucode. So
    /// these families never select a V3 descriptor: not when the PROM has only V3, and not when V3 comes first.
    #[test]
    fn find_fwsec_for_family_never_selects_v3_on_tu_falcons() {
        // V3 only: nothing these falcons can start
        let rom = rom_with_fwsec();
        for family in [
            GspFirmwareChipFamily::Tu10x,
            GspFirmwareChipFamily::Tu11x,
            GspFirmwareChipFamily::Ga100,
        ] {
            assert!(uses_tu_falcons(family));
            assert_eq!(
                find_fwsec_for_family(&rom, family),
                Err(Error::NotFound),
                "{family:?}"
            );
        }
        // V3 first, V2 second: the V2 entry is the one selected
        let mut rom = rom_with_fwsec();
        rom[0x303] = 2;
        rom[0x30a] = 0x05;
        wr32(&mut rom, 0x30c, 0x500).unwrap();
        for (i, v) in V2.iter().enumerate() {
            wr32(&mut rom, 0x500 + 4 * i, *v).unwrap();
        }
        for family in [GspFirmwareChipFamily::Tu10x, GspFirmwareChipFamily::Ga100] {
            let (v, is_v2) = find_fwsec_for_family(&rom, family).unwrap();
            assert!(is_v2, "{family:?}");
            assert_eq!(v.desc, 0x500, "{family:?}");
        }
        // GA10x keeps V3
        let (v, is_v2) = find_fwsec_for_family(&rom, GspFirmwareChipFamily::Ga10x).unwrap();
        assert!(!is_v2);
        assert_eq!(v.desc, 0x400);
    }

    #[test]
    fn find_fwsec_for_family_selects_v2_on_tu_falcons_only() {
        let mut rom = rom_with_fwsec();
        rom[0x304] = 0x05;
        for (i, v) in V2.iter().enumerate() {
            wr32(&mut rom, 0x400 + 4 * i, *v).unwrap();
        }
        // V2-only PROM (A100 PCIe 40 GB, #584): Turing and GA100 accept V2; GA10x refuses it.
        let (v_tu, is_v2_tu) = find_fwsec_for_family(&rom, GspFirmwareChipFamily::Tu10x).unwrap();
        assert!(is_v2_tu);
        assert_eq!(v_tu.desc, 0x400);
        let (v_ga100, is_v2_ga100) =
            find_fwsec_for_family(&rom, GspFirmwareChipFamily::Ga100).unwrap();
        assert!(is_v2_ga100);
        assert_eq!(v_ga100.desc, 0x400);
        assert_eq!(
            find_fwsec_for_family(&rom, GspFirmwareChipFamily::Ga10x),
            Err(Error::NotFound)
        );
    }

    #[test]
    fn vga_workspace_past_the_end_of_fb_is_refused() {
        assert!(fb_layout(8192, u32::MAX).is_err());
        assert_eq!(
            fb_layout(8192, 0x01ff_f008).unwrap().vga_addr,
            0x1_fff0_0000
        );
    }

    #[test]
    fn fwsec_v2_out_of_range_is_refused() {
        // the DMEM image ends at 0x73c + 0x120: one byte short of ROM
        let (rom, v) = rom_with_fwsec_v2(&V2, 0x85b);
        assert!(parse_fwsec_v2(&rom, &v).is_err());
        for (field, value) in [(9usize, 0x400u32), (4, 0x120), (11, 0x100), (5, 0x10)] {
            let mut d = V2;
            d[field] = value;
            let (rom, v) = rom_with_fwsec_v2(&d, 0x1000);
            assert!(parse_fwsec_v2(&rom, &v).is_err(), "field {field}");
        }
    }

    #[test]
    fn turing_fb_size_comes_from_the_local_memory_range() {
        assert_eq!(local_memory_range_mb(8 << 4 | 10), 8192);
        assert_eq!(local_memory_range_mb(1 << 4 | 13), 8192);
        // ECC on a 16 GiB T4: 15/16
        assert_eq!(local_memory_range_mb(1 << 30 | 1 << 4 | 14), 15360);
        assert_eq!(local_memory_range_mb(0xbadf_1100), 0);
        assert!(fb_layout(local_memory_range_mb(u32::MAX), 0).is_err());
    }

    #[test]
    fn ga100_mmu_lock_decodes_and_caps_the_wpr2_end() {
        // the A100 PCIe 40 GB VBIOS locks the top 20 MiB of FB (PLM, LO, HI read on the card)
        assert_eq!(
            mmu_lock_lo(0x4cb8f, 0x9fe_c000, 0x9ff_fff0),
            Some(0x9_fec0_0000)
        );
        assert_eq!(mmu_lock_lo(0x4cb8e, 0x9fe_c000, 0x9ff_fff0), None);
        assert_eq!(mmu_lock_lo(0x4cb8f, 0xbadf_1100, 0x9ff_fff0), None);
        assert_eq!(mmu_lock_lo(0x4cb8f, 0x9fe_c000, 0xbadf_1100), None);
        assert_eq!(mmu_lock_lo(0xbadf_1100, 0x9fe_c000, 0x9ff_fff0), None);
        assert_eq!(mmu_lock_lo(0x4cb8f, 0x9ff_fff0, 0x9fe_c000), None);
        assert_eq!(mmu_lock_lo(0x4cb8f, 0, 0), None);
        // bus loss (all ones) is not a lock
        assert_eq!(mmu_lock_lo(u32::MAX, 0x9fe_c000, 0x9ff_fff0), None);
        let mut l = fb_layout_for_family(40960, 0xbadf_1100, false).unwrap();
        l.cap_wpr_end(0x9_fec0_0000);
        assert_eq!((l.frts_addr, l.frts_size), (0x9_fec0_0000, 0));
        assert_eq!((l.vga_addr, l.vga_size), (0x9_fff0_0000, 0x10_0000));
        l.place_wpr2(0x1000, 0x1d0_eea0, true).unwrap();
        assert!(l.boot_addr + l.boot_size <= 0x9_fec0_0000);
        // 0 + 8 + 4 + 96 MiB, not cut by the scrubbed 256 MiB
        assert_eq!(l.heap_size, 108 << 20);
        let mut m = GspFwWprMeta::zeroed();
        l.fill_wpr_meta(&mut m, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        assert_eq!(m.gsp_fw_wpr_end, 0x9_fec0_0000);
        assert_eq!(l.wpr2_end(), m.gsp_fw_wpr_end);
        assert_eq!(m.vga_workspace_offset, 0x9_fff0_0000);
        // a lock above the VGA workspace or at 0 changes nothing
        let mut l = fb_layout_for_family(40960, 0, false).unwrap();
        let before = l;
        l.cap_wpr_end(0xa_0000_0000);
        l.cap_wpr_end(0);
        assert_eq!(l, before);
        // a lock under the FRTS size does not wrap: the layout stays as it is
        let mut l = fb_layout_for_family(40960, 0, true).unwrap();
        let before = l;
        l.cap_wpr_end(0x8_0000);
        assert_eq!(l, before);
        // with no cap (Turing, GA10x) the WPR2 end is the old value, align_down(vga_addr, 128 KiB)
        let mut m = GspFwWprMeta::zeroed();
        l.fill_wpr_meta(&mut m, 0, 0, 0, 0, 0, 0, 0, 0, 0);
        assert_eq!(m.gsp_fw_wpr_end, align_down(l.vga_addr, 0x2_0000));
    }

    #[test]
    fn turing_heap_is_libos2() {
        // an 8 GiB TU104 with the VGA workspace at the end of FB and a 30 MB GSP-RM image
        let mut l = fb_layout(8192, 0).unwrap();
        assert_eq!(l.frts_addr, 0x1_ffe0_0000);
        l.place_wpr2(0x1000, 30_000_000, true).unwrap();
        assert_eq!((l.boot_addr, l.elf_addr), (0x1_ffdf_f000, 0x1_fe16_0000));
        // 0 + 8 + 1 + 96 MiB
        assert_eq!((l.heap_addr, l.heap_size), (0x1_f780_0000, 0x690_0000));
        assert_eq!((l.wpr2_addr, l.nonwpr_addr), (0x1_f770_0000, 0x1_f760_0000));
        // a heap that would reach below the scrubbed 256 MiB is cut to fit
        let mut l = fb_layout(8192, 0).unwrap();
        l.place_wpr2(0x1000, 200 << 20, true).unwrap();
        assert_eq!(l.heap_size, 51 << 20);
    }

    #[test]
    fn truncated_booters_are_refused() {
        let full = include_bytes!("ucode/booter_load_ga102.bin");
        for len in [0usize, 8, 0x20, 0x340, 0x356, 0x1000] {
            assert!(parse_booter(&full[..len]).is_err(), "len {len:#x}");
        }
    }

    #[test]
    fn fwsec_signature_follows_the_fuse() {
        // the RTX 3090's FWSEC: versions 0x7, three signatures, fuse 0x3 -> signature 2
        let u = HsUcode {
            engine_id: 0x400,
            ucode_id: 9,
            fuse_ver: 7,
            sig_count: 3,
            ..HsUcode::default()
        };
        assert_eq!(u.fuse_register().unwrap(), 0x8241c0 + 8 * 4);
        assert_eq!(u.signature_index(3).unwrap(), 2);
        assert_eq!(u.signature_index(0).unwrap(), 0);
        assert!(u.signature_index(0xff).is_err());
    }

    #[test]
    fn fb_layout_matches_the_rtx_3090() {
        let mut l = fb_layout(24576, 1).unwrap();
        assert_eq!((l.vga_addr, l.vga_size), (0x5_fff0_0000, 0x10_0000));
        assert_eq!(l.frts_addr, 0x5_ffe0_0000);
        l.place_wpr2(0x6000, 74_985_472, false).unwrap();
        assert_eq!(l.boot_addr, 0x5_ffdf_a000);
        assert_eq!(l.elf_addr, 0x5_fb67_0000);
        assert_eq!((l.heap_addr, l.heap_size), (0x5_f350_0000, 0x810_0000));
        assert_eq!(l.wpr2_addr, 0x5_f340_0000);
        assert_eq!(l.nonwpr_addr, 0x5_f330_0000);
        assert!(fb_layout(0xbadf_5040, 1).is_err());
    }

    #[test]
    fn normalized_queue_distance_matches_modulo_across_wrap() {
        for count in 1..=128u32 {
            for write in 0..count {
                for read in 0..count {
                    assert_eq!(
                        queue_used_normalized(write, read, count),
                        (write + count - read) % count
                    );
                }
            }
        }
        // Also exercise arithmetic at the u32 boundary without overflow.
        assert_eq!(queue_used_normalized(0, u32::MAX - 1, u32::MAX), 1);
        assert_eq!(
            queue_used_normalized(u32::MAX - 1, 0, u32::MAX),
            u32::MAX - 1
        );
    }

    #[test]
    fn queues_match_the_boot_logs() {
        let q = Queues::new(0x4_0000);
        assert_eq!(
            (q.ptes, q.cmdq, q.msgq, q.count),
            (129, 0x1000, 0x41000, 63)
        );
        let mut shm = vec![0u8; q.total_bytes() as usize];
        q.write_headers(&mut shm, 0x1000_0000).unwrap();
        assert_eq!(rd64(&shm, 8 * 128).unwrap(), 0x1000_0000 + 128 * 0x1000);
        assert_eq!(rd32(&shm, 0x1000 + 12).unwrap(), 63);
        assert_eq!(rd32(&shm, 0x1000 + 24).unwrap(), 0x20);
    }

    #[test]
    fn elements_checksum_to_zero() {
        let mut buf = vec![0u8; 2 * 0x1000];
        buf[ELEMENT_HEADER_BYTES + RPC_HEADER_BYTES] = 0x5a;
        let len = frame_element(&mut buf, function::GSP_RM_CONTROL, 0x10, 7, 3).unwrap();
        assert_eq!(len, 0x1000);
        let mut sum = 0u64;
        for i in 0..len / 8 {
            sum ^= rd64(&buf, i * 8).unwrap();
        }
        // with the folded checksum in, the 32-bit fold of the whole element is 0
        assert_eq!((sum >> 32) as u32 ^ sum as u32, 0);
        let r = RpcReply::parse(&buf[ELEMENT_HEADER_BYTES..]).unwrap();
        assert_eq!((r.function, r.sequence, r.payload_len()), (76, 7, 0x10));
        assert!(frame_element(&mut buf, 76, MAX_RPC_PAYLOAD + 1, 0, 0).is_err());
    }

    #[test]
    fn registry_layout() {
        let mut out = [0u8; 256];
        let n = write_registry(&mut out).unwrap();
        assert_eq!(rd32(&out, 0).unwrap() as usize, n);
        assert_eq!(rd32(&out, 8).unwrap(), 56);
        assert_eq!(&out[56..76], b"RMSecBusResetEnable\0");
    }

    fn rom_with_fwsec() -> Vec<u8> {
        // image 0 (64 KiB, last), BIT at 0x200 with a 'p' v2 entry -> falcon table at 0x300 -> app 0x85 -> desc 0x400
        let mut rom = vec![0u8; 0x1_0000];
        wr16(&mut rom, 0, 0xaa55).unwrap();
        wr16(&mut rom, 0x18, 0x40).unwrap();
        wr16(&mut rom, 0x40 + 0x10, 0x80).unwrap(); // 0x80 x 512 = 64 KiB
        rom[0x40 + 0x15] = 0x80;
        rom[0x200..0x205].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T']);
        rom[0x209] = 6;
        rom[0x20a] = 1;
        rom[0x20c] = b'p';
        rom[0x20d] = 2;
        wr16(&mut rom, 0x20e, 4).unwrap();
        wr16(&mut rom, 0x210, 0x280).unwrap();
        wr32(&mut rom, 0x280, 0x300).unwrap();
        rom[0x301] = 4;
        rom[0x302] = 6;
        rom[0x303] = 1;
        rom[0x304] = 0x85;
        wr32(&mut rom, 0x306, 0x400).unwrap();
        wr32(&mut rom, 0x400, 44 << 16 | 3 << 8 | 1).unwrap(); // FALCON_UCODE_DESC_V3 header
        rom
    }

    #[test]
    fn fwsec_is_found_and_bounded() {
        let rom = rom_with_fwsec();
        let v = find_fwsec(&rom).unwrap();
        assert_eq!((v.image0_size, v.desc), (0x1_0000, 0x400));
        // a ROM cut inside the BIT entries or the falcon table is refused, not read past
        for len in [0x206usize, 0x20f, 0x282, 0x305, 0x308] {
            assert!(find_fwsec(&rom[..len]).is_err(), "len {len:#x}");
        }
        // Corrupt BIT falcon-table pointer near u32::MAX must return Err(Error::Truncated), not panic.
        for bad_table in [u32::MAX, u32::MAX - 1, u32::MAX - 2] {
            let mut bad_rom = rom.clone();
            wr32(&mut bad_rom, 0x280, bad_table).unwrap();
            assert_eq!(find_fwsec(&bad_rom), Err(Error::Truncated));
        }
    }

    #[test]
    fn fwsec_dmem_patch_checks_the_command_block() {
        let mut dmem = vec![0u8; 0x800];
        // interface table at 0x100: version 1, header 4, entry 8, two entries, DMEMMAPPER at 0x200
        dmem[0x100..0x104].copy_from_slice(&[1, 4, 8, 2]);
        wr32(&mut dmem, 0x104, 4).unwrap();
        wr32(&mut dmem, 0x108, 0x200).unwrap();
        wr32(&mut dmem, 0x10c, 0x99).unwrap(); // second entry, not the mapper
        wr32(&mut dmem, 0x110, 0x300).unwrap();
        // no mapper signature is written: 620 never reads one
        wr32(&mut dmem, 0x208, 0x7c0).unwrap();
        assert_eq!(
            patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_SB, 0).unwrap(),
            0x7c0
        );
        assert!(patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_FRTS, 0x5_ffe0_0000).is_ok());
        assert_eq!(rd32(&dmem, 0x7c0 + 32).unwrap(), 0x5ffe00);
        assert_eq!(rd32(&dmem, 0x7c0 + 36).unwrap(), 0x100); // 1 MiB in 4 KiB units

        // 620 bounds the command by the last entry's dmemOffset, not by the buffer
        wr32(&mut dmem, 0x110, 0x7e0).unwrap();
        assert!(patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_FRTS, 0).is_err());
        wr32(&mut dmem, 0x110, 0x300).unwrap();
        // a command buffer that does not fit is refused
        wr32(&mut dmem, 0x208, 0x7e0).unwrap();
        assert!(patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_FRTS, 0).is_err());
        // one interface entry is too few, and a table past the end is refused
        dmem[0x103] = 1;
        assert!(patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_SB, 0).is_err());
        assert!(patch_fwsec_dmem(&mut dmem, 0x7fe, FWSEC_CMD_SB, 0).is_err());
    }

    #[test]
    fn fwsec_frts_uses_the_native_command_extent() {
        let mut dmem = vec![0u8; 0x800];
        dmem[0x100..0x104].copy_from_slice(&[1, 4, 8, 2]);
        wr32(&mut dmem, 0x104, 4).unwrap();
        wr32(&mut dmem, 0x108, 0x200).unwrap();
        wr32(&mut dmem, 0x10c, 0x99).unwrap();
        wr32(&mut dmem, 0x110, 0x300).unwrap();
        // `c = 0x7d4`: 44 bytes end exactly at 0x800, the native 48-byte struct does not.
        wr32(&mut dmem, 0x208, 0x7d4).unwrap();
        assert!(patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_FRTS, 0).is_err());
        // SB keeps its 24-byte struct, which still fits at the same offset.
        assert!(patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_SB, 0).is_ok());
    }

    #[test]
    fn fwsec_entry_walk_starts_at_the_fixed_header_size() {
        let mut dmem = vec![0u8; 0x800];
        // The declared headerSize is 8, but 620 starts the walk at the 4-byte header anyway.
        dmem[0x100..0x104].copy_from_slice(&[1, 8, 8, 2]);
        wr32(&mut dmem, 0x104, 4).unwrap(); // mapper entry immediately after the header
        wr32(&mut dmem, 0x108, 0x200).unwrap();
        wr32(&mut dmem, 0x10c, 0x99).unwrap();
        wr32(&mut dmem, 0x110, 0x300).unwrap();
        wr32(&mut dmem, 0x208, 0x7c0).unwrap();
        assert!(patch_fwsec_dmem(&mut dmem, 0x100, FWSEC_CMD_FRTS, 0).is_ok());
    }

    #[test]
    fn radix3_of_the_ga10x_image() {
        let r = Radix3::new(74_985_472).unwrap();
        assert_eq!((r.image_pages, r.l2_pages), (18307, 36));
        let mut t = vec![0u8; r.table_bytes() as usize];
        r.write_upper(&mut t, 0x10_0000).unwrap();
        assert_eq!(rd64(&t, 0).unwrap(), 0x10_1000);
        assert_eq!(rd64(&t, 0x1000 + 35 * 8).unwrap(), 0x10_0000 + 37 * 0x1000);
    }

    #[test]
    fn parse_riscv_bootloader_handles_nvfw_bin_hdr_and_raw() {
        let mut blob = vec![0u8; 0x6c + 0x5000];
        let total_len = blob.len() as u32;
        wr32(&mut blob, 0, 0x10de).unwrap();
        wr32(&mut blob, 4, 1).unwrap();
        wr32(&mut blob, 8, total_len).unwrap();
        wr32(&mut blob, 12, 0x18).unwrap(); // hdr_off
        wr32(&mut blob, 16, 0x6c).unwrap(); // data_off
        wr32(&mut blob, 20, 0x5000).unwrap(); // data_len
        wr32(&mut blob, 0x18, 5).unwrap(); // RM_RISCV_UCODE_DESC version 5
        wr32(&mut blob, 0x18 + 0x20, 0x0).unwrap(); // manifest_offset
        wr32(&mut blob, 0x18 + 0x28, 0x800).unwrap(); // data_offset
        wr32(&mut blob, 0x18 + 0x30, 0x4800).unwrap(); // code_offset
        blob[0x6c] = 0xab;
        let (img, code, data, manifest) = parse_riscv_bootloader(&blob).unwrap();
        assert_eq!(img.len(), 0x5000);
        assert_eq!(img[0], 0xab);
        assert_eq!((code, data, manifest), (0x4800, 0x800, 0x0));

        // Truncated nvfw_bin_hdr must fail with Truncated rather than falling back to raw.
        assert_eq!(parse_riscv_bootloader(&blob[..12]), Err(Error::Truncated));

        let raw = [0x11u8, 0x22, 0x33, 0x44];
        let (img2, c2, d2, m2) = parse_riscv_bootloader(&raw).unwrap();
        assert_eq!(img2, &raw);
        assert_eq!((c2, d2, m2), (0, 0, 0));
    }

    #[test]
    fn pci_config_mirror_for_boot_keeps_rubin_at_zero() {
        use crate::gpu::chip_arch::BootId;
        // GB206 as read on silicon: PMC_BOOT_0 0x1b6000a1, PMC_BOOT_42 0x1b6a1000 (arch 0x1b, impl 6).
        let gb206 = BootId::from_pmc_boot(0x1b60_00a1, 0x1b6a_1000);
        assert_eq!(pci_config_mirror_for_boot(&gb206), (0x09_2000, 0x1000));
        // Rubin (arch 0x1c) folds into GspFirmwareChipFamily::Gb20x, but 580.178.04 has no Rubin.
        let rubin = BootId::from_pmc_boot(0, 0x1c0a_1000);
        assert_eq!(pci_config_mirror_for_boot(&rubin), (0, 0));
        // Gb10x (arch 0x1a impl 0/2/3/4): __nvoc_init_halspec_ChipHal gives 0x3d/0x3e (group 1 bits
        // 29..30, 0x60000000) and 0x41/0x42 (group 2 bits 1..2, 0x6); both masks bind
        // kbifGetPciConfigSpacePriMirror_48d5a7 (0x52), so stock leaves +0x50/+0x54 zero.
        for boot42 in [0x1a00_0000, 0x1a20_0000, 0x1a30_0000, 0x1a40_0000] {
            let gb10x = BootId::from_pmc_boot(0, boot42);
            assert_eq!(pci_config_mirror_for_boot(&gb10x), (0, 0), "{boot42:#x}");
        }
    }

    #[test]
    fn system_info_and_ga100_fb_layout_match_multi_gen() {
        use crate::gpu::gsp_boot::GspFirmwareChipFamily;
        assert_eq!(
            pci_config_mirror_for_family(GspFirmwareChipFamily::Tu10x),
            (0x08_8000, 0x1000)
        );
        assert_eq!(
            pci_config_mirror_for_family(GspFirmwareChipFamily::Gh100),
            (0x09_2000, 0x1000)
        );
        // 580.178.04 kernel-open: __nvoc_init_funcTable_KernelBif_1 gives ChipHal group 2 bits 5..11
        // (0xfe0; GB202..GB207 are 0x45..0x49) kbifGetPciConfigSpacePriMirror_GH100.
        assert_eq!(
            pci_config_mirror_for_family(GspFirmwareChipFamily::Gb20x),
            (0x09_2000, 0x1000)
        );

        let ga100 = fb_layout_for_family(40960, 1, false).unwrap();
        assert_eq!(ga100.frts_size, 0);

        let mut buf = vec![0u8; SYSTEM_INFO_BYTES];
        let fhb = BusInfo {
            device_id: 0x4668,
            vendor_id: 0x8086,
            subdevice_id: 0x7d25,
            subvendor_id: 0x1462,
            revision_id: 0x02,
        };
        let chipset = BusInfo {
            device_id: 0x1c46,
            vendor_id: 0x8086,
            subdevice_id: 0x7d25,
            subvendor_id: 0x1462,
            revision_id: 0x05,
        };
        let s = SystemInfo {
            bdf: (1u64 << 32) | (0xb3 << 8) | 2,
            pci_config_mirror_base: 0x09_2000,
            pci_config_mirror_size: 0x1000,
            behind_bridge: true,
            flr_supported: true,
            bar0_64b: true,
            upstream_l0s_unsupported: true,
            upstream_l1_unsupported: false,
            upstream_address_valid: true,
            fhb_bus_info: fhb,
            chipset_id_info: chipset,
            hypervisor_type: HYPERVISOR_KVM,
            is_passthru: true,
            link_cap: 0x0043_f104,
            host_page_size: 4096,
            ..SystemInfo::default()
        };
        write_system_info(&mut buf, &s).unwrap();
        assert_eq!(rd64(&buf, 0x20).unwrap(), s.bdf);
        assert_eq!(rd32(&buf, 0x50).unwrap(), 0x09_2000);
        assert_eq!(rd32(&buf, 0x54).unwrap(), 0x1000);
        assert_eq!(rd64(&buf, 0x70).unwrap(), 1);
        assert_eq!(buf[0x7c], 1);
        assert_eq!(buf[0x7d], 1);
        assert_eq!(buf[0x7e], 1);
        assert_eq!(buf[0x84], 1);
        assert_eq!(buf[0x85], 0);
        assert_eq!(buf[0x89], 1);
        assert_eq!(rd16(&buf, 0x8a).unwrap(), 0x4668);
        assert_eq!(rd16(&buf, 0x8c).unwrap(), 0x8086);
        assert_eq!(rd16(&buf, 0x8e).unwrap(), 0x7d25);
        assert_eq!(rd16(&buf, 0x90).unwrap(), 0x1462);
        assert_eq!(buf[0x92], 0x02);
        assert_eq!(rd16(&buf, 0x94).unwrap(), 0x1c46);
        assert_eq!(rd16(&buf, 0x96).unwrap(), 0x8086);
        assert_eq!(buf[0x9c], 0x05);
        assert_eq!(rd32(&buf, 0x344).unwrap(), HYPERVISOR_KVM);
        assert_eq!(buf[0x34a], 1);
        assert_eq!(rd32(&buf, 0x384).unwrap(), 0x0043_f104);

        // Bare-metal default must encode OS_HYPERVISOR_UNKNOWN (4), never OS_HYPERVISOR_XEN (0).
        let mut bm = vec![0u8; SYSTEM_INFO_BYTES];
        write_system_info(&mut bm, &SystemInfo::default()).unwrap();
        assert_eq!(rd32(&bm, 0x344).unwrap(), HYPERVISOR_UNKNOWN);
        assert_eq!(bm[0x34a], 0);
    }

    #[test]
    fn main_ctx_buffer_size_includes_subctx_headers() {
        // AD107 (RTX 4060): 0x20800a32 engine[0]=0x9d800, max_subctx=64, per_subctx_header=true
        // -> align_up(0x9d800, 4K) + 64 * 4K = 0x9e000 + 0x40000 = 0xde000.
        assert_eq!(main_ctx_buffer_size(0x9_d800, 64, true), 0xde000);
        // GA102 (RTX 3090): 0x156000 + 64 * 4K = 0x196000.
        assert_eq!(main_ctx_buffer_size(0x15_6000, 64, true), 0x19_6000);
        // Without per-subcontext header support, keep the raw base size.
        assert_eq!(main_ctx_buffer_size(0x9_d800, 64, false), 0x9_d800);
    }

    #[test]
    fn unlocked_cmp_and_high_vram_fb_layouts_and_client_clamp_keep_wpr2_intact() {
        // Verify 12 GiB, 22 GiB, 40 GiB, 64 GiB, and 80 GiB layouts scale cleanly (#174).
        for (mb, has_frts) in [
            (12_288u32, true),  // 12 GiB (e.g. RTX 3060 / CMP)
            (22_528u32, true),  // 22 GiB modded RTX 2080 Ti
            (40_960u32, false), // 40 GiB GA100 / CMP 170HX 10GB unlocked
            (65_536u32, false), // 64 GiB GA100 / CMP 170HX 8GB unlocked
            (81_920u32, false), // 80 GiB A100 / CMP 170HX
        ] {
            let mut layout = fb_layout_for_family(mb, 1, has_frts).unwrap();
            assert_eq!(layout.fb_size, u64::from(mb) << 20);
            assert_eq!(layout.frts_size, if has_frts { 0x10_0000 } else { 0 });
            let libos2 = mb == 22_528;
            layout.place_wpr2(64 << 10, 64 << 20, libos2).unwrap();
            assert!(layout.wpr2_addr < layout.fb_size);
            assert!(layout.wpr2_addr + layout.wpr2_size <= layout.fb_size);
            assert!(layout.heap_size >= if libos2 { 64 << 20 } else { 128 << 20 });
        }

        // Verify clamping a 64 GiB CMP 170HX down to 40 GiB (40960 MiB) keeps WPR2 at
        // physical 64 GiB top-of-VRAM while restricting client_last to 40 GiB.
        let mut phys = fb_layout_for_family(65_536, 1, false).unwrap();
        phys.place_wpr2(64 << 10, 64 << 20, false).unwrap();
        let heap_base = 0x20_0000u64;
        let natural_last = phys.nonwpr_addr - 1;
        let clamped_last =
            crate::mmu::vram::clamp_client_heap_last(heap_base, natural_last, 40_960).unwrap();
        assert_eq!(clamped_last, (40_960u64 << 20) - 1);
        assert!(clamped_last < phys.nonwpr_addr);
        assert!(phys.wpr2_addr > (60u64 << 30));
    }

    #[test]
    fn frame_element_abi_r580_is_frame_element() {
        let payload = [0x11u8, 0x22, 0x33, 0x44];
        let mut abi_buf = vec![0u8; MAX_ELEMENT_BYTES];
        let mut plain = vec![0u8; MAX_ELEMENT_BYTES];
        let abi_len =
            frame_element_abi(&mut abi_buf, 76, &payload, 7, 3, GspAbiVersion::R580).unwrap();
        zero(&mut plain[..GSP_PAGE as usize]);
        copy(
            &mut plain[ELEMENT_HEADER_BYTES + RPC_HEADER_BYTES..][..payload.len()],
            &payload,
        );
        let plain_len = frame_element(&mut plain, 76, payload.len(), 7, 3).unwrap();
        assert_eq!(abi_len, plain_len);
        assert_eq!(&abi_buf[..abi_len], &plain[..plain_len]);
        assert_eq!(
            element_header_bytes(GspAbiVersion::R580),
            ELEMENT_HEADER_BYTES
        );
    }

    #[test]
    fn frame_element_abi_r620_writes_mctp_nvdm_and_round_trips() {
        // The payload `GSP_SET_SYSTEM_INFO` carries is 0x3a8 bytes; it must survive framing unchanged.
        let payload = vec![0xa5u8; 0x3a8];
        let mut buf = vec![0u8; MAX_ELEMENT_BYTES];
        let len = frame_element_abi(&mut buf, 72, &payload, 5, 0, GspAbiVersion::R620).unwrap();
        // 24-byte (0x18) MCTP+NVDM header + 32-byte RPC header + payload, not page padded.
        assert_eq!(
            len,
            MSG_ELEM_HDR_620_NO_ENC + RPC_HEADER_BYTES + payload.len()
        );
        assert_eq!(rd32(&buf, 0).unwrap(), MCTP_MAGIC);
        let (ty, rpc, got) = super::super::gsp_rpc::unpack_message_620(&buf[..len], false).unwrap();
        assert_eq!(ty, NVDM_TYPE_RM_RPC);
        assert_eq!(rpc.function, 72);
        assert_eq!(rpc.sequence, 5);
        assert_eq!(got, &payload[..]);
    }

    #[test]
    fn parse_reply_abi_reads_each_framing() {
        let payload = [0x5au8; 16];
        for abi in [GspAbiVersion::R580, GspAbiVersion::R620] {
            let mut buf = vec![0u8; MAX_ELEMENT_BYTES];
            let len = frame_element_abi(&mut buf, 65, &payload, 9, 2, abi).unwrap();
            let reply = parse_reply_abi(&buf[..len], abi).expect("reply parses");
            assert_eq!(reply.function, 65);
            assert_eq!(reply.sequence, 9);
            assert_eq!(reply.payload_len(), payload.len());
            let pages = element_pages(&buf, abi).unwrap();
            assert_eq!(pages, len.div_ceil(GSP_PAGE as usize) as u32);
        }
    }

    #[test]
    fn r620_reply_rejects_lengths_that_disagree_with_its_element_header() {
        let payload = [0x5au8; 16];
        let mut buf = vec![0u8; MAX_ELEMENT_BYTES];
        let len = frame_element_abi(&mut buf, 65, &payload, 9, 2, GspAbiVersion::R620).unwrap();
        let rpc_len = (RPC_HEADER_BYTES + payload.len()) as u32;
        assert!(parse_reply_abi(&buf[..len], GspAbiVersion::R620).is_ok());
        // The NVDM declaration no longer holds the RPC its header claims.
        let mut short_nvdm = buf.clone();
        short_nvdm[0x10..0x14].copy_from_slice(&(rpc_len - 4).to_le_bytes());
        assert!(parse_reply_abi(&short_nvdm[..len], GspAbiVersion::R620).is_err());
        // The MCTP declaration no longer holds the element header and its NVDM.
        let mut short_mctp = buf.clone();
        short_mctp[4..8].copy_from_slice(&(MSG_ELEM_HDR_620_NO_ENC as u32).to_le_bytes());
        assert!(parse_reply_abi(&short_mctp[..len], GspAbiVersion::R620).is_err());
    }

    #[test]
    fn r620_replies_reject_envelopes_the_sender_cannot_produce() {
        let payload = [0x5au8; 16];
        let mut buf = vec![0u8; MAX_ELEMENT_BYTES];
        let len = frame_element_abi(&mut buf, 65, &payload, 9, 2, GspAbiVersion::R620).unwrap();
        assert!(parse_reply_abi(&buf[..len], GspAbiVersion::R620).is_ok());

        // MCTP version 0 in an otherwise valid frame.
        let mut bad_version = buf.clone();
        bad_version[8] &= 0xf0;
        assert_eq!(
            parse_reply_abi(&bad_version[..len], GspAbiVersion::R620),
            Err(Error::BadLayout)
        );

        // An NVDM vendor id other than NVIDIA's.
        let mut bad_vendor = buf.clone();
        bad_vendor[13] = 0;
        bad_vendor[14] = 0;
        assert_eq!(
            parse_reply_abi(&bad_vendor[..len], GspAbiVersion::R620),
            Err(Error::BadMagic)
        );

        // An MCTP length that claims a page more than the payload occupies.
        let mut overlong = buf.clone();
        let mctp = rd32(&buf, 4).unwrap() + GSP_PAGE as u32;
        overlong[4..8].copy_from_slice(&mctp.to_le_bytes());
        assert_eq!(
            parse_reply_abi(&overlong[..len], GspAbiVersion::R620),
            Err(Error::BadLayout)
        );
        assert_eq!(
            element_pages(&overlong, GspAbiVersion::R620),
            Err(Error::BadLayout)
        );
    }

    #[test]
    fn short_r580_replies_are_refused_not_panicking() {
        // `RpcReply::parse` indexes from `ELEMENT_HEADER_BYTES`; a shorter head must be an error.
        assert_eq!(
            parse_reply_abi(&[], GspAbiVersion::R580).unwrap_err(),
            Error::Truncated
        );
        let head = [0u8; ELEMENT_HEADER_BYTES + RPC_HEADER_BYTES - 1];
        assert_eq!(
            parse_reply_abi(&head, GspAbiVersion::R580).unwrap_err(),
            Error::Truncated
        );
    }

    #[test]
    fn r620_payload_limit_is_one_header_smaller_than_r580() {
        assert_eq!(
            max_rpc_payload(GspAbiVersion::R620),
            max_rpc_payload(GspAbiVersion::R580) + ELEMENT_HEADER_BYTES - MSG_ELEM_HDR_620_NO_ENC
        );
        // The largest payload the 620 header allows must actually frame, and fill one 64 KiB element.
        let max_payload = vec![0u8; max_rpc_payload(GspAbiVersion::R620)];
        let mut buf = vec![0u8; MAX_ELEMENT_BYTES];
        let len = frame_element_abi(&mut buf, 76, &max_payload, 0, 0, GspAbiVersion::R620).unwrap();
        assert_eq!(len, MAX_ELEMENT_BYTES);
        let too_big = vec![0u8; max_rpc_payload(GspAbiVersion::R620) + 1];
        assert!(frame_element_abi(&mut buf, 76, &too_big, 0, 0, GspAbiVersion::R620).is_err());
    }

    #[test]
    fn boot_registry_options_encode_unlocks_and_disable_ecc() {
        let mut buf = [0u8; 512];
        let base_len = write_registry(&mut buf).unwrap();
        assert_eq!(rd32(&buf, 0).unwrap() as usize, base_len);
        assert_eq!(rd32(&buf, 4).unwrap(), 3);

        let opts = BootRegistryOptions {
            enable_resizable_bar: true,
            enable_dyn_bar1_p2p: true,
            unpriv_profiling: true,
            disable_ecc: true,
        };
        let mut full = [0u8; 512];
        let full_len = write_registry_with_options(&mut full, &opts).unwrap();
        assert_eq!(rd32(&full, 0).unwrap() as usize, full_len);
        assert_eq!(rd32(&full, 4).unwrap(), 10);
        assert!(full_len <= 512);

        // Decode every entry and confirm names + DWORD values match.
        let mut found_ecc = false;
        let mut found_p2p = false;
        let mut found_prof = false;
        let mut found_logon_rc = false;
        for i in 0..10usize {
            let e = 8 + i * 16;
            let name_off = rd32(&full, e).unwrap() as usize;
            let ty = rd8(&full, e + 4).unwrap();
            let val = rd32(&full, e + 8).unwrap();
            let len = rd32(&full, e + 12).unwrap();
            assert_eq!(ty, 1);
            assert_eq!(len, 4);
            let nul = full[name_off..full_len]
                .iter()
                .position(|&b| b == 0)
                .unwrap();
            let name = &full[name_off..name_off + nul];
            if name == b"RMEnableEcc" {
                assert_eq!(val, 0);
                found_ecc = true;
            } else if name == b"RMDynBar1P2PEnable" {
                assert_eq!(val, 1);
                found_p2p = true;
            } else if name == b"RMRestrictProfilingToAdminUsers" {
                assert_eq!(val, 0);
                found_prof = true;
            } else if name == b"RmLogonRC" {
                assert_eq!(val, 1);
                found_logon_rc = true;
            }
        }
        assert!(found_ecc && found_p2p && found_prof && found_logon_rc);

        // Buffer smaller than encoded size fails cleanly with Truncated.
        let mut small = [0u8; 64];
        assert_eq!(
            write_registry_with_options(&mut small, &opts),
            Err(Error::Truncated)
        );
    }

    #[test]
    fn classify_booter_unload_detects_mailbox_and_wpr2_failures() {
        assert_eq!(classify_booter_unload(0, 0, 0), BooterUnloadOutcome::Clean);
        // Low 4 bits of WPR2_ADDR_HI are not part of the address field (shifted >> 4).
        assert_eq!(
            classify_booter_unload(0, 0, 0xf),
            BooterUnloadOutcome::Clean
        );
        // GA104M field report (#83): mbox0 = 0x88 with WPR2 still up.
        assert_eq!(
            classify_booter_unload(0x88, 0x3f3_5000, 0x3ff_ee00),
            BooterUnloadOutcome::MailboxError(0x88)
        );
        // Zero mailbox but WPR2 still active -> Wpr2StillUp.
        assert_eq!(
            classify_booter_unload(0, 0x3f3_5000, 0x3ff_ee00),
            BooterUnloadOutcome::Wpr2StillUp {
                lo: 0x3f3_5000,
                hi: 0x3ff_ee00,
            }
        );
    }

    #[test]
    fn nv2080_to_rm_engine_type_and_media_eng_desc_match_580() {
        assert_eq!(nv2080_to_rm_engine_type(0x01), Some(0x01)); // GR0
        assert_eq!(nv2080_to_rm_engine_type(0x0b), Some(0x0b)); // COPY2
        assert_eq!(nv2080_to_rm_engine_type(0x34), Some(0x13)); // COPY10
        assert_eq!(nv2080_to_rm_engine_type(0x13), Some(0x1d)); // NVDEC0
        assert_eq!(nv2080_to_rm_engine_type(0x1a), Some(0x24)); // NVDEC7
        assert_eq!(nv2080_to_rm_engine_type(0x1b), Some(0x25)); // NVENC0
        assert_eq!(nv2080_to_rm_engine_type(0x1d), Some(0x27)); // NVENC2
        assert_eq!(nv2080_to_rm_engine_type(0x3f), Some(0x28)); // NVENC3
        assert_eq!(nv2080_to_rm_engine_type(0x1e), Some(0x29)); // VP
        assert_eq!(nv2080_to_rm_engine_type(0x22), Some(0x2d)); // SW
        assert_eq!(nv2080_to_rm_engine_type(0x26), Some(0x31)); // SEC2
        assert_eq!(nv2080_to_rm_engine_type(0x2b), Some(0x36)); // NVJPEG0
        assert_eq!(nv2080_to_rm_engine_type(0x33), Some(0x3e)); // OFA0
        assert_eq!(nv2080_to_rm_engine_type(0x3e), Some(0x3f)); // OFA1
        assert_eq!(nv2080_to_rm_engine_type(0xff), None);

        assert_eq!(media_eng_desc(0x13), Some(0x8f99_e100)); // ENG_NVDEC(0)
        assert_eq!(media_eng_desc(0x1b), Some(0xe97b_6c00)); // ENG_NVENC(0)
        assert_eq!(media_eng_desc(0x3f), Some(0xe97b_6c03)); // ENG_NVENC(3)
        assert_eq!(media_eng_desc(0x2b), Some(0x2b3a_5400)); // ENG_NVJPG(0)
        assert_eq!(media_eng_desc(0x33), Some(0xdd7b_ab00)); // ENG_OFA(0)
        assert_eq!(media_eng_desc(0x3e), Some(0xdd7b_ab01)); // ENG_OFA(1)
        assert_eq!(media_eng_desc(0x01), None);

        assert!(is_gsp_media_class(0xc7b7)); // Ampere/Ada NVENC
        assert!(is_gsp_media_class(0xc7b0)); // Ampere/Ada NVDEC
        assert!(is_gsp_media_class(0xc4d1)); // Ampere NVJPG
        assert!(is_gsp_media_class(0xc6fa)); // Ampere OFA
        assert!(!is_gsp_media_class(0xc7c0)); // Compute, not media
    }

    #[test]
    fn bar1_zero_len_covers_exactly_what_the_window_shows() {
        const MIB: u64 = 1 << 20;
        let pieces = |at: u64, end: u64, mapped: u64| {
            let (mut at, mut v) = (at, Vec::new());
            while let Some(len) = bar1_zero_len(at, end, mapped) {
                v.push((at, len));
                at += len;
            }
            v
        };
        // A cursor, and a block that starts and ends inside a 16 MiB piece.
        assert_eq!(pieces(0x5000, 0x6000, 8192 * MIB), [(0x5000, 0x1000)]);
        assert_eq!(
            pieces(15 * MIB, 33 * MIB, 8192 * MIB),
            [(15 * MIB, MIB), (16 * MIB, 16 * MIB), (32 * MIB, MIB)]
        );
        // A 256 MiB window: up to its end, and nothing above it.
        assert_eq!(pieces(255 * MIB, 300 * MIB, 256 * MIB), [(255 * MIB, MIB)]);
        assert_eq!(pieces(256 * MIB, 300 * MIB, 256 * MIB), []);
        // No window, an empty block.
        assert_eq!(pieces(0, MIB, 0), []);
        assert_eq!(pieces(MIB, MIB, 256 * MIB), []);
    }

    #[test]
    fn zero_vram_range_zeroes_tail_above_bar1_and_fails_closed_on_error() {
        const MIB: u64 = 1 << 20;
        // Straddling 256 MiB BAR1 boundary: prefix via BAR1, tail via BAR0.
        let mut bar1_ops = Vec::new();
        let mut bar0_ops = Vec::new();
        assert_eq!(
            zero_vram_range(
                255 * MIB,
                45 * MIB,
                256 * MIB,
                -22i32,
                |at, len| {
                    bar1_ops.push((at, len));
                    true
                },
                |at, len| {
                    bar0_ops.push((at, len));
                    Ok(())
                },
            ),
            Ok(())
        );
        assert_eq!(bar1_ops, vec![(255 * MIB, MIB)]);
        assert_eq!(bar0_ops, vec![(256 * MIB, 44 * MIB)]);

        // Completely above BAR1 window (or bar1_mapped == 0): full extent goes through BAR0.
        let mut bar0_only = Vec::new();
        assert_eq!(
            zero_vram_range(
                256 * MIB,
                8 * MIB,
                256 * MIB,
                -22i32,
                |_, _| panic!("BAR1 must not be called above bar1_mapped"),
                |at, len| {
                    bar0_only.push((at, len));
                    Ok(())
                },
            ),
            Ok(())
        );
        assert_eq!(bar0_only, vec![(256 * MIB, 8 * MIB)]);

        // BAR0 failure on the tail above BAR1 fails closed (never reports Ok).
        assert_eq!(
            zero_vram_range(
                255 * MIB,
                2 * MIB,
                256 * MIB,
                -22i32,
                |_, _| true,
                |_, _| Err(-5i32),
            ),
            Err(-5)
        );

        // Unaligned / overflowing spans fail closed with EINVAL before touching hardware.
        assert_eq!(
            zero_vram_range(
                0x1001,
                0x1000,
                256 * MIB,
                -22i32,
                |_, _| true,
                |_, _| Ok(())
            ),
            Err(-22)
        );
        assert_eq!(
            zero_vram_range(
                u64::MAX - 0xfff,
                0x2000,
                256 * MIB,
                -22i32,
                |_, _| true,
                |_, _| Ok(())
            ),
            Err(-22)
        );
    }

    #[test]
    fn bar1_invalidate_matches_stock_register_order() {
        use core::cell::RefCell;

        // Original R580 instruction oracle, BAR flags=1 and PTE_DOWNGRADE=1:
        // TU102 (chip HAL 0x25) adds membar/ACK; GA106 (0x2e) uses
        // NON_LINK_TLBS (scope=2), as the BAR1 caller requests.
        for (command, encoded_pdb, trigger) in [
            (
                VfTlbInvalidate::TuringBar1(0x2_b735_1000),
                0x02b7_3510,
                0x8000_00c5,
            ),
            (
                VfTlbInvalidate::AmpereBar1(0x2_f1ca_c000),
                0x02f1_cac0,
                0x8001_0005,
            ),
        ] {
            let trace = RefCell::new(std::vec::Vec::new());
            command
                .issue(
                    || {
                        trace.borrow_mut().push((0xb8_30b0, None));
                        Ok::<(), ()>(())
                    },
                    |reg, value| trace.borrow_mut().push((reg, Some(value))),
                )
                .unwrap();
            assert_eq!(
                trace.into_inner(),
                [
                    (0xb8_30b0, None),
                    (0xb8_30a0, Some(encoded_pdb)),
                    (0xb8_30a4, Some(0)),
                    (0xb8_30b0, Some(trigger)),
                    (0xb8_30b0, None),
                ]
            );
            assert_eq!(
                command.issue(|| Err(-110), |_, _| panic!("write before idle")),
                Err(-110)
            );
        }
    }

    #[test]
    fn vf_tlb_invalidate_preserves_normal_commands_and_wait_errors() {
        use core::cell::Cell;

        let mut writes = std::vec::Vec::new();
        VfTlbInvalidate::AllPdbs
            .issue(|| Ok::<(), ()>(()), |reg, value| writes.push((reg, value)))
            .unwrap();
        assert_eq!(writes, [(0xb8_30b0, 0x8000_0003)]);
        writes.clear();

        let waits = Cell::new(0);
        assert_eq!(
            VfTlbInvalidate::VideoPdb(0x1234_5678_9000).issue(
                || {
                    waits.set(waits.get() + 1);
                    if waits.get() == 1 {
                        Ok(())
                    } else {
                        Err(-110)
                    }
                },
                |reg, value| writes.push((reg, value)),
            ),
            Err(-110)
        );
        assert_eq!(
            writes,
            [
                (0xb8_30a0, 0x3456_7890),
                (0xb8_30a4, 0x12),
                (0xb8_30b0, 0x8000_0001)
            ]
        );
        assert_eq!(
            VfTlbInvalidate::TuringBar1(0x2_b735_1000).issue(
                || Err(-110),
                |_, _| {
                    panic!("unexpected write before the invalidate register was idle");
                }
            ),
            Err(-110)
        );
    }

    #[test]
    fn bar1_identity_extent_rounds_the_last_pd0_up() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        // GA107 (RTX A2000 8GB Laptop), BAR1 left at its 256 MiB power-on size: one partial PD0.
        assert_eq!(
            bar1_identity_extent(256 * MIB, 8 * GIB),
            Some((256 * MIB, 1))
        );
        // The smallest size the card's Resizable BAR capability offers.
        assert_eq!(bar1_identity_extent(64 * MIB, 8 * GIB), Some((64 * MIB, 1)));
        // Whole PD0s are counted as before.
        assert_eq!(
            bar1_identity_extent(512 * MIB, 8 * GIB),
            Some((512 * MIB, 1))
        );
        assert_eq!(bar1_identity_extent(8 * GIB, 8 * GIB), Some((8 * GIB, 16)));
        // BAR1 longer than video memory: the window stops at video memory rounded up to one PD0.
        assert_eq!(bar1_identity_extent(16 * GIB, 8 * GIB), Some((8 * GIB, 16)));
        assert_eq!(
            bar1_identity_extent(16 * GIB, 8 * GIB - 64 * MIB),
            Some((8 * GIB, 16))
        );
        // No BAR1, no video memory, or more than one PD1 page reaches.
        assert_eq!(bar1_identity_extent(0, 8 * GIB), None);
        assert_eq!(bar1_identity_extent(256 * MIB, 0), None);
        assert_eq!(bar1_identity_extent(1024 * GIB, 1024 * GIB), None);
        assert_eq!(
            bar1_identity_extent(512 * GIB, 512 * GIB),
            Some((512 * GIB, 1024))
        );
    }

    #[test]
    fn bar1_usable_and_pt_bytes_matches_v2_and_v3() {
        const KIB: u64 = 1 << 10;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // TU106 8 GiB, fixed 256 MiB BAR1 (v2): 2 upper dirs + 1 PD0 = 12 KiB.
        assert_eq!(
            bar1_usable_and_pt_bytes(256 * MIB, 8 * GIB, false),
            Some((256 * MIB, 12 * KIB))
        );
        // AD102 24 GiB, ReBAR 32 GiB (v2): 2 upper dirs + 48 PD0 = 200 KiB (0x32000).
        assert_eq!(
            bar1_usable_and_pt_bytes(32 * GIB, 24 * GIB, false),
            Some((24 * GIB, 200 * KIB))
        );
        // GB205 12 GiB, fixed 256 MiB BAR1 (v3): 2 MiB doorbell slot + 3 upper + 1 PD0 + 1 PT = 20 KiB.
        assert_eq!(
            bar1_usable_and_pt_bytes(256 * MIB, 12 * GIB, true),
            Some((254 * MIB, 20 * KIB))
        );
        // H100/B200 80 GiB, ReBAR 128 GiB (v3): 2 MiB doorbell + 3 upper + 160 PD0 + 1 PT = 656 KiB.
        assert_eq!(
            bar1_usable_and_pt_bytes(128 * GIB, 80 * GIB, true),
            Some((80 * GIB - 2 * MIB, 656 * KIB))
        );
        // Degenerate 2 MiB BAR1 on v3 leaves zero usable VRAM after doorbell slot.
        assert_eq!(bar1_usable_and_pt_bytes(2 * MIB, 8 * GIB, true), None);
        assert_eq!(bar1_usable_and_pt_bytes(0, 8 * GIB, false), None);
    }

    #[test]
    fn gr_global_footprint_and_alloc_order_places_largest_align_first() {
        const KIB: u64 = 1 << 10;
        const MIB: u64 = 1 << 20;

        let mut sz = [0u32; 0x1a];
        let mut al = [0u32; 0x1a];
        sz[0x11] = (12 * KIB) as u32; // bundle CB
        al[0x11] = 0x100;
        sz[0x12] = (128 * KIB) as u32; // pagepool
        al[0x12] = 0x1000;
        sz[0x13] = (50 * MIB) as u32; // GB205 Attribute CB
        al[0x13] = (50 * MIB) as u32; // rounds up to 64 MiB
        sz[0x14] = (512 * KIB) as u32; // RTV CB
        al[0x14] = (64 * KIB) as u32;
        sz[0x18] = (512 * KIB) as u32; // priv access map (x2: IDs 10 and 11)
        al[0x18] = (64 * KIB) as u32;

        let (total, max_align) = gr_global_vram_footprint(&sz, &al);
        assert_eq!(
            total,
            12 * KIB + 128 * KIB + 50 * MIB + 512 * KIB + 512 * KIB + 512 * KIB
        );
        assert_eq!(max_align, 64 * MIB);

        let order = gr_global_alloc_order(&sz, &al);
        // Attribute CB (id=5) has 64 MiB alignment and must allocate first at int_floor + 0.
        assert_eq!(order[0], (5, 50 * MIB, 64 * MIB));
        // Next come the 64 KiB-aligned 512 KiB buffers (RTV CB + two priv maps), then 4 KiB ones.
        assert_eq!(order[1].2, 64 * KIB);
        assert_eq!(order[2].2, 64 * KIB);
        assert_eq!(order[3].2, 64 * KIB);
        assert_eq!(order[4], (4, 128 * KIB, 4 * KIB));
        assert_eq!(order[5], (3, 12 * KIB, 4 * KIB));

        // Unused buffer with large alignment must not inflate max_align.
        sz[0x13] = 0;
        let (_, max_align_without_attr) = gr_global_vram_footprint(&sz, &al);
        assert_eq!(max_align_without_attr, 64 * KIB);
    }

    #[test]
    fn plan_internal_vram_split_tu106_8g_256m_bar1() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // Real RTX 2070 (TU106, 8 GiB, fixed 256 MiB BAR1) static info + GR0 footprints.
        let heap_base = 0x01f8_0000u64; // 31.5 MiB
        let heap_limit = 0x1_f3d6_ffffu64;
        let (bar1_usable, bar1_pt_bytes) =
            bar1_usable_and_pt_bytes(256 * MIB, 8 * GIB, false).unwrap();
        let mut sz = [0u32; 0x1a];
        let mut al = [0u32; 0x1a];
        sz[0x11] = 0x3000;
        al[0x11] = 0x100;
        sz[0x12] = 0x20000;
        al[0x12] = 0x1000;
        sz[0x13] = 0x7d8000;
        al[0x13] = 0x10000;
        sz[0x14] = 0x80000;
        al[0x14] = 0x10000;
        sz[0x18] = 0x80000; // x2 priv access maps
        al[0x18] = 0x10000;
        let (gr_global_bytes, gr_global_max_align) = gr_global_vram_footprint(&sz, &al);
        // Includes 32 KiB alignment padding after 0x7d8000 Attribute CB before 64 KiB-aligned RTV CB.
        assert_eq!(gr_global_bytes, 0x98_3000);
        assert_eq!(gr_global_max_align, 0x10000);
        let gr_ctx_bytes = 0xee000 + 0x9000 + 0x5000; // 0xfc000 (0.984 MiB)

        let plan = plan_internal_vram_split(InternalVramSpec {
            heap_base,
            heap_limit,
            bar1_usable,
            vram_limit_mb: 0,
            gr_global_bytes,
            gr_global_max_align,
            gr_ctx_bytes,
            bar1_pt_bytes,
            has_display: true,
        })
        .expect("TU106 plan");

        assert_eq!(plan.internal_bytes, 66 * MIB);
        assert_eq!(plan.int_floor, 32 * MIB);
        assert_eq!(plan.int_top, 98 * MIB);
        assert_eq!(plan.client_base, 98 * MIB);
        assert_eq!(plan.client_last, heap_limit);
        assert!(plan.pt_wc_eligible(bar1_usable));
        assert_eq!(bar1_usable - plan.client_base, 158 * MIB);
        assert!(bar1_usable - plan.client_base >= 128 * MIB);
        assert!(plan.int_floor >= heap_base);
        assert!(plan.int_top <= plan.client_base);
        assert!(plan.client_base < plan.client_last);
        // Reclaims +182 MiB compared to the old 248 MiB static reserve (heap / 32).
        assert_eq!(248 * MIB - plan.internal_bytes, 182 * MIB);
    }

    #[test]
    fn tu106_plan_accommodates_33_live_gr_tsgs_plus_globals_and_bar1_pts() {
        const KIB: u64 = 1 << 10;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // Real RTX 2070 (TU106, 8 GiB, fixed 256 MiB BAR1) boot footprints.
        let heap_base = 0x01f8_0000u64;
        let heap_limit = 0x1_f3d6_ffffu64;
        let (bar1_usable, bar1_pt_bytes) =
            bar1_usable_and_pt_bytes(256 * MIB, 8 * GIB, false).unwrap();
        let mut sz = [0u32; 0x1a];
        let mut al = [0u32; 0x1a];
        sz[0x11] = 0x3000;
        al[0x11] = 0x100;
        sz[0x12] = 0x20000;
        al[0x12] = 0x1000;
        sz[0x13] = 0x7d8000;
        al[0x13] = 0x10000;
        sz[0x14] = 0x80000;
        al[0x14] = 0x10000;
        sz[0x18] = 0x80000;
        al[0x18] = 0x10000;
        let (gr_global_bytes, gr_global_max_align) = gr_global_vram_footprint(&sz, &al);
        let ctx_parts = [0xee000u64, 0x9000, 0x5000];
        let gr_ctx_bytes = ctx_parts[0] + ctx_parts[1] + ctx_parts[2];

        let plan = plan_internal_vram_split(InternalVramSpec {
            heap_base,
            heap_limit,
            bar1_usable,
            vram_limit_mb: 0,
            gr_global_bytes,
            gr_global_max_align,
            gr_ctx_bytes,
            bar1_pt_bytes,
            has_display: true,
        })
        .expect("TU106 plan");

        // Simulate pool allocations: permanent BAR1 PTs top-down, then GR0 globals, display
        // instmem, golden context, and 33+ concurrent live GR TSGs without freeing any earlier TSG.
        let mut top = plan.int_top;
        top -= align_up(bar1_pt_bytes, 4 * KIB);

        let mut cursor = plan.int_floor;
        for (_, size, align) in gr_global_alloc_order(&sz, &al) {
            if size != 0 {
                cursor = align_up(cursor, align);
                cursor += size;
                assert!(cursor <= top, "GR0 global exceeded pool");
            }
        }
        // 64 KiB display instance memory + golden context (main + patch + inst + userd).
        cursor = align_up(cursor, 0x1_0000) + 0x1_0000;
        cursor += ctx_parts[0] + ctx_parts[2] + 8 * KIB;
        assert!(cursor <= top, "display + golden exceeded pool");

        // Allocate 33 live GR TSGs simultaneously (3 GR context buffers + 4 KiB channel inst each).
        for tsg in 0..33u32 {
            for &part in &ctx_parts {
                cursor = align_up(cursor, 4 * KIB) + part;
                assert!(cursor <= top, "OOM on live TSG #{tsg} GR ctx buffer");
            }
            cursor = align_up(cursor, 4 * KIB) + 4 * KIB; // channel inst block
            assert!(cursor <= top, "OOM on live TSG #{tsg} channel inst");
        }
        // Still > 20 MiB free for additional TSGs and kernel VAS page tables.
        assert!(top - cursor >= 20 * MIB);
    }

    #[test]
    fn query_gr_buffer_info_requires_copyback_before_planning() {
        let gpu = include_str!("../../kernel/ga10x.rs");
        let (_, body) = gpu
            .split_once("fn query_gr_buffer_info(")
            .expect("query_gr_buffer_info present");
        let (body, _) = body
            .split_once("fn alloc_gr_global_buffers(")
            .expect("alloc_gr_global_buffers follows query_gr_buffer_info");
        for cmd in ["0x2080_0a32", "0x2080_0a2a", "0x2080_0a48"] {
            assert!(
                body.contains(&std::format!("rm_control_with_copyback(c, s, {cmd}")),
                "query_gr_buffer_info must require copyback on {cmd}"
            );
        }
        let (_, a32_match) = body
            .split_once("rm_control_with_copyback(c, s, 0x2080_0a32")
            .expect("0x2080_0a32 match present");
        let (a32_match, _) = a32_match
            .split_once("self.gr_max_subctx")
            .expect("0x2080_0a32 match ends before gr_max_subctx");
        assert!(a32_match.contains("(0, true) =>"));
        assert!(a32_match.contains("(st, copied_back) =>"));
        assert!(a32_match.contains("return Err(EREMOTEIO);"));
        assert!(!body.contains("self.rm_control(c, s, 0x2080_0a2a"));
        assert!(!body.contains("self.rm_control(c, s, 0x2080_0a48"));

        // Overflowing framebuffer lengths must return None rather than panicking in align_up.
        assert_eq!(bar1_identity_extent(256 << 20, u64::MAX), None);
        assert_eq!(bar1_usable_and_pt_bytes(256 << 20, u64::MAX, false), None);
    }

    #[test]
    fn plan_internal_vram_split_gb205_12g_50m_attr_cb() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        let heap_base = 32 * MIB;
        let heap_limit = 12_032 * MIB - 1; // 12,000 MiB heap

        // ReBAR (16 GiB BAR1 on 12 GiB v3 GPU): top-of-heap placement with 64 MiB floor alignment.
        let (rebar_usable, rebar_pts) = bar1_usable_and_pt_bytes(16 * GIB, 12 * GIB, true).unwrap();
        let rebar = plan_internal_vram_split(InternalVramSpec {
            heap_base,
            heap_limit,
            bar1_usable: rebar_usable,
            vram_limit_mb: 0,
            gr_global_bytes: 55 * MIB,
            gr_global_max_align: 50 * MIB, // rounds up to 64 MiB
            gr_ctx_bytes: 2 * MIB,
            bar1_pt_bytes: rebar_pts,
            has_display: true,
        })
        .expect("GB205 ReBAR plan");

        assert_eq!(rebar.int_floor % (64 * MIB), 0);
        assert!(rebar.internal_bytes >= 160 * MIB && rebar.internal_bytes <= 192 * MIB);
        assert_eq!(rebar.int_top - rebar.int_floor, rebar.internal_bytes);
        assert_eq!(rebar.client_base, heap_base);
        assert_eq!(rebar.client_last, rebar.int_floor - 1);
        assert!(rebar.pt_wc_eligible(rebar_usable));

        // Non-ReBAR (fixed 256 MiB BAR1 -> 254 MiB usable on v3): 64 MiB floor + 160 MiB = 224 MiB,
        // leaving only 30 MiB < 128 MiB BAR1 headroom, so placement falls back cleanly to top-of-heap.
        let (small_usable, small_pts) =
            bar1_usable_and_pt_bytes(256 * MIB, 12 * GIB, true).unwrap();
        let non_rebar = plan_internal_vram_split(InternalVramSpec {
            heap_base,
            heap_limit,
            bar1_usable: small_usable,
            vram_limit_mb: 0,
            gr_global_bytes: 55 * MIB,
            gr_global_max_align: 50 * MIB,
            gr_ctx_bytes: 2 * MIB,
            bar1_pt_bytes: small_pts,
            has_display: true,
        })
        .expect("GB205 non-ReBAR plan");

        assert_eq!(non_rebar.int_floor % (64 * MIB), 0);
        assert!(non_rebar.internal_bytes >= 160 * MIB && non_rebar.internal_bytes <= 192 * MIB);
        assert_eq!(non_rebar.client_base, heap_base);
        assert_eq!(non_rebar.client_last, non_rebar.int_floor - 1);
        assert!(!non_rebar.pt_wc_eligible(small_usable));
    }

    #[test]
    fn plan_internal_vram_split_ad102_24g_rebar() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // Real RTX 4090 (AD102, 24 GiB, ReBAR 32 GiB) static info + GR0 context sizes.
        let heap_base = 0x0612_0000u64;
        let heap_limit = 0x5_ed04_ffffu64;
        let (bar1_usable, bar1_pt_bytes) =
            bar1_usable_and_pt_bytes(32 * GIB, 0x5_ff40_0000, false).unwrap();
        let gr_ctx_bytes = 0x237000 + 0x19000 + 0x6000; // 0x256000 (2.336 MiB)
        let gr_global_bytes = 32 * MIB - bar1_pt_bytes - 0x2_0000;

        let plan = plan_internal_vram_split(InternalVramSpec {
            heap_base,
            heap_limit,
            bar1_usable,
            vram_limit_mb: 0,
            gr_global_bytes,
            gr_global_max_align: 0x10000,
            gr_ctx_bytes,
            bar1_pt_bytes,
            has_display: true,
        })
        .expect("AD102 plan");

        assert_eq!(plan.internal_bytes, 174 * MIB);
        assert_eq!(plan.int_top, 0x5_ed00_0000);
        assert_eq!(plan.int_floor, plan.int_top - 174 * MIB);
        assert_eq!(plan.client_base, heap_base);
        assert_eq!(plan.client_last, plan.int_floor - 1);
        assert!(plan.pt_wc_eligible(bar1_usable));
        assert_eq!(512 * MIB - plan.internal_bytes, 338 * MIB);
    }

    #[test]
    fn plan_internal_vram_split_ga100_40g_rebar() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // GA100 40 GB guest log (#1172): heap [0xa10_0000, 0x9_f19b_ffff], 64 GiB ReBAR, display fused off.
        // Measured peak on 40 GB GA100: 30.75 MiB (1 ctx), 41.3 MiB (8 ctx), 89.6 MiB (32 concurrent inits);
        // stock 580.178.04 total_mem is 42,404,806,656 B.
        let heap_base = 0xa10_0000u64;
        let heap_limit = 0x9_f19b_ffffu64;
        let (bar1_usable, bar1_pt_bytes) =
            bar1_usable_and_pt_bytes(64 * GIB, 40 * GIB, false).unwrap();
        assert_eq!(bar1_pt_bytes, 328 << 10);

        let plan = plan_internal_vram_split(InternalVramSpec {
            heap_base,
            heap_limit,
            bar1_usable,
            vram_limit_mb: 0,
            gr_global_bytes: 25 * MIB,
            gr_global_max_align: 2 * MIB,
            gr_ctx_bytes: 2 * MIB,
            bar1_pt_bytes,
            has_display: false,
        })
        .expect("GA100 40 GB plan");

        // fixed = 25 MiB + 328 KiB + 64 KiB = 25.383 MiB;
        // headroom = 40 * 2 MiB + 40,569.4375 / 512 MiB = 159.237 MiB;
        // sum = 184.620 MiB -> align_up(2 MiB) = 186 MiB (~80 live contexts, matching #1172's
        // target while still reclaiming +6 MiB over #1172's 192 MiB heuristic and +326 MiB over 512 MiB).
        assert_eq!(plan.internal_bytes, 186 * MIB);
        assert_eq!(plan.int_top, 0x9_f180_0000);
        assert_eq!(plan.int_floor, plan.int_top - 186 * MIB);
        assert_eq!(plan.client_base, heap_base);
        assert_eq!(plan.client_last, plan.int_floor - 1);
        assert!(plan.pt_wc_eligible(bar1_usable));
        let client_extent = plan.client_last - plan.client_base + 1;
        assert_eq!(client_extent, 42_342_547_456);
        assert!(client_extent > 42_336_256_000);

        // Preserve #1172's GA100 detection in ga10x.rs for ce_pce_lce_update / ce_class_db.
        let gpu = include_str!("../../kernel/ga10x.rs");
        assert!(gpu.contains(
            "p.family == nv_rs_core::gpu::chip_arch::ArchFamily::Ampere && p.boot42_impl == 0"
        ));
    }

    #[test]
    fn plan_internal_vram_split_80g_datacenter() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        let heap_base = 32 * MIB;
        let heap_limit = 81_032 * MIB - 1; // 81,000 MiB heap
        let (bar1_usable, bar1_pt_bytes) =
            bar1_usable_and_pt_bytes(128 * GIB, 80 * GIB, true).unwrap();
        assert_eq!(bar1_pt_bytes, 656 << 10);

        let plan = plan_internal_vram_split(InternalVramSpec {
            heap_base,
            heap_limit,
            bar1_usable,
            vram_limit_mb: 0,
            gr_global_bytes: 55 * MIB,
            gr_global_max_align: 2 * MIB,
            gr_ctx_bytes: 2 * MIB + 512 * 1024, // 2.5 MiB
            bar1_pt_bytes,
            has_display: false,
        })
        .expect("80 GiB datacenter plan");

        // fixed = 55 MiB + 656 KiB + 64 KiB = 55.703 MiB;
        // headroom = clamp(40 * 2.5 MiB + 81,000 / 512 MiB = 258.203 MiB, 256 MiB) = 256 MiB;
        // sum = 311.703 MiB -> align_up(2 MiB) = 312 MiB (reclaiming +200 MiB vs 512 MiB).
        assert_eq!(plan.internal_bytes, 312 * MIB);
        assert_eq!(plan.client_base, heap_base);
        assert_eq!(plan.client_last, plan.int_floor - 1);
        assert!(plan.pt_wc_eligible(bar1_usable));
    }

    #[test]
    fn gb205_top_bar1_and_descending_gr_global_order_pack_without_oom() {
        const KIB: u64 = 1 << 10;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        let mut sz = [0u32; 0x1a];
        let mut al = [0u32; 0x1a];
        sz[0x11] = (16 * KIB) as u32;
        al[0x11] = 0x1000;
        sz[0x12] = (256 * KIB) as u32;
        al[0x12] = 0x1000;
        sz[0x13] = (50 * MIB) as u32; // 50 MiB Attribute CB
        al[0x13] = (50 * MIB) as u32; // next_power_of_two = 64 MiB
        sz[0x14] = (2 * MIB) as u32;
        al[0x14] = (64 * KIB) as u32;
        sz[0x18] = MIB as u32; // x2 priv access maps
        al[0x18] = (64 * KIB) as u32;

        let (gr_global_bytes, gr_global_max_align) = gr_global_vram_footprint(&sz, &al);
        let (bar1_usable, bar1_pt_bytes) =
            bar1_usable_and_pt_bytes(16 * GIB, 12 * GIB, true).unwrap();
        let plan = plan_internal_vram_split(InternalVramSpec {
            heap_base: 32 * MIB,
            heap_limit: 12_032 * MIB - 1,
            bar1_usable,
            vram_limit_mb: 0,
            gr_global_bytes,
            gr_global_max_align,
            gr_ctx_bytes: 2 * MIB,
            bar1_pt_bytes,
            has_display: true,
        })
        .expect("GB205 plan");

        // Top-down BAR1 PTs reserve [int_top - bar1_pt_bytes, int_top), leaving int_floor + 0 free.
        let top_limit = plan.int_top - bar1_pt_bytes;
        let mut cursor = plan.int_floor;
        let order = gr_global_alloc_order(&sz, &al);
        for (idx, (id, buf_sz, eff_align)) in order.into_iter().enumerate() {
            if buf_sz == 0 {
                continue;
            }
            let pa = align_up(cursor, eff_align);
            if idx == 0 {
                // Largest-alignment Attribute CB lands right at int_floor with zero padding waste.
                assert_eq!(id, 5);
                assert_eq!(pa, plan.int_floor);
            }
            assert_eq!(pa % eff_align, 0);
            cursor = pa + buf_sz;
            assert!(cursor <= top_limit);
        }
        // Remaining contiguous headroom holds display instmem + 16 GR TSGs + page tables.
        let remaining = top_limit - cursor;
        assert!(remaining >= 64 * KIB + 16 * 2 * MIB);
    }

    #[test]
    fn plan_internal_vram_split_alignment_padding_two_32m_aligned_4k_globals() {
        const KIB: u64 = 1 << 10;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // Regression: two 4 KiB globals that each require 32 MiB alignment on a fixed 256 MiB BAR1
        // GPU with a 32 MiB heap base. The first lands at 32 MiB and the second must land at 64 MiB;
        // without inter-buffer alignment padding, a 26 MiB pool [32 MiB, 58 MiB) would ENOMEM.
        let mut sz = [0u32; 0x1a];
        let mut al = [0u32; 0x1a];
        sz[0x11] = (4 * KIB) as u32;
        al[0x11] = (32 * MIB) as u32;
        sz[0x12] = (4 * KIB) as u32;
        al[0x12] = (32 * MIB) as u32;

        let (gr_global_bytes, gr_global_max_align) = gr_global_vram_footprint(&sz, &al);
        assert_eq!(gr_global_bytes, 32 * MIB + 4 * KIB);
        assert_eq!(gr_global_max_align, 32 * MIB);

        let (bar1_usable, bar1_pt_bytes) =
            bar1_usable_and_pt_bytes(256 * MIB, 8 * GIB, false).unwrap();
        let plan = plan_internal_vram_split(InternalVramSpec {
            heap_base: 32 * MIB,
            heap_limit: 8 * GIB - 1,
            bar1_usable,
            vram_limit_mb: 0,
            gr_global_bytes,
            gr_global_max_align,
            gr_ctx_bytes: 0,
            bar1_pt_bytes,
            has_display: false,
        })
        .expect("two 32 MiB-aligned 4 KiB globals on fixed 256 MiB BAR1");

        // fixed = 32 MiB + 4 KiB + 12 KiB + 64 KiB; headroom = 24 MiB -> 58 MiB at [32 MiB, 90 MiB).
        assert_eq!(plan.int_floor, 32 * MIB);
        assert_eq!(plan.internal_bytes, 58 * MIB);
        assert_eq!(plan.int_top, 90 * MIB);
        assert_eq!(plan.client_base, 90 * MIB);
        assert!(plan.pt_wc_eligible(bar1_usable));
        assert!(bar1_usable - plan.client_base >= 128 * MIB);

        // Verify exact allocator-order placement fits strictly below top-down BAR1 PTs.
        let order = gr_global_alloc_order(&sz, &al);
        assert_eq!(
            gr_global_order_span(order, plan.int_floor),
            Some(32 * MIB + 4 * KIB)
        );
        let top_limit = plan.int_top - bar1_pt_bytes;
        let mut cursor = plan.int_floor;
        let mut placed = [0u64; 2];
        let mut count = 0usize;
        for (_, buf_sz, eff_align) in order {
            if buf_sz == 0 {
                continue;
            }
            let pa = align_up(cursor, eff_align);
            assert_eq!(pa % eff_align, 0);
            placed[count] = pa;
            count += 1;
            cursor = pa + buf_sz;
            assert!(cursor <= top_limit);
        }
        assert_eq!(count, 2);
        assert_eq!(placed, [32 * MIB, 64 * MIB]);
        assert!(top_limit - cursor >= 24 * MIB);

        // Duplicate 0x18 slot (IDs 10 and 11) with 32 MiB alignment gets the same padded footprint.
        let mut sz_dup = [0u32; 0x1a];
        let mut al_dup = [0u32; 0x1a];
        sz_dup[0x18] = (4 * KIB) as u32;
        al_dup[0x18] = (32 * MIB) as u32;
        assert_eq!(
            gr_global_vram_footprint(&sz_dup, &al_dup),
            (32 * MIB + 4 * KIB, 32 * MIB)
        );

        // Four 32 MiB-aligned 4 KiB globals push the padded pool to 122 MiB ([32, 154) MiB),
        // leaving only 102 MiB < 128 MiB BAR1 headroom -> clean fallback to top-of-heap, all fit.
        sz[0x13] = (4 * KIB) as u32;
        al[0x13] = (32 * MIB) as u32;
        sz[0x14] = (4 * KIB) as u32;
        al[0x14] = (32 * MIB) as u32;
        let (four_bytes, four_align) = gr_global_vram_footprint(&sz, &al);
        assert_eq!(four_bytes, 96 * MIB + 4 * KIB);
        assert_eq!(four_align, 32 * MIB);
        let top_plan = plan_internal_vram_split(InternalVramSpec {
            heap_base: 32 * MIB,
            heap_limit: 8 * GIB - 1,
            bar1_usable,
            vram_limit_mb: 0,
            gr_global_bytes: four_bytes,
            gr_global_max_align: four_align,
            gr_ctx_bytes: 0,
            bar1_pt_bytes,
            has_display: false,
        })
        .expect("four 32 MiB-aligned globals fall back to top");
        assert_eq!(top_plan.client_base, 32 * MIB);
        assert!(!top_plan.pt_wc_eligible(bar1_usable));
        let four_order = gr_global_alloc_order(&sz, &al);
        let four_span = gr_global_order_span(four_order, top_plan.int_floor).unwrap();
        assert!(top_plan.int_floor + four_span <= top_plan.int_top - bar1_pt_bytes);

        // Alignment exceeding MAX_POOL_ALIGN (128 MiB > 64 MiB): worst-case floor_pad (64 MiB)
        // guarantees an aligned slot exists inside [int_floor, int_top - bar1_pt_bytes).
        let mut sz_128 = [0u32; 0x1a];
        let mut al_128 = [0u32; 0x1a];
        sz_128[0x13] = (4 * KIB) as u32;
        al_128[0x13] = (128 * MIB) as u32;
        let (span_128, align_128) = gr_global_vram_footprint(&sz_128, &al_128);
        assert_eq!((span_128, align_128), (4 * KIB, 128 * MIB));
        let plan_128 = plan_internal_vram_split(InternalVramSpec {
            heap_base: 32 * MIB,
            heap_limit: 8 * GIB - 1,
            bar1_usable,
            vram_limit_mb: 0,
            gr_global_bytes: span_128,
            gr_global_max_align: align_128,
            gr_ctx_bytes: 0,
            bar1_pt_bytes,
            has_display: false,
        })
        .expect("128 MiB-aligned global reserves floor padding");
        let order_128 = gr_global_alloc_order(&sz_128, &al_128);
        let actual_span_128 = gr_global_order_span(order_128, plan_128.int_floor).unwrap();
        assert!(plan_128.int_floor + actual_span_128 <= plan_128.int_top - bar1_pt_bytes);

        // On a tiny 96 MiB heap, the 58 MiB alignment-padded pool violates heap >= 2 * internal
        // and is rejected cleanly rather than producing an undersized pool.
        assert_eq!(
            plan_internal_vram_split(InternalVramSpec {
                heap_base: 0,
                heap_limit: 96 * MIB - 1,
                bar1_usable: 96 * MIB,
                vram_limit_mb: 0,
                gr_global_bytes,
                gr_global_max_align,
                gr_ctx_bytes: 0,
                bar1_pt_bytes,
                has_display: false,
            }),
            None
        );
    }

    #[test]
    fn plan_internal_vram_split_vram_limit_mb_bottom_to_top_fallback() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // Real RTX 2070 (TU106, 8 GiB, fixed 256 MiB BAR1): uncapped bottom placement uses
        // [32 MiB, 98 MiB), leaving client_base = 98 MiB and 158 MiB BAR1 headroom.
        let heap_base = 0x01f8_0000u64; // 31.5 MiB
        let heap_limit = 0x1_f3d6_ffffu64;
        let (bar1_usable, bar1_pt_bytes) =
            bar1_usable_and_pt_bytes(256 * MIB, 8 * GIB, false).unwrap();
        let base_spec = InternalVramSpec {
            heap_base,
            heap_limit,
            bar1_usable,
            vram_limit_mb: 0,
            gr_global_bytes: 0x98_3000,
            gr_global_max_align: 0x10000,
            gr_ctx_bytes: 0xf_c000,
            bar1_pt_bytes,
            has_display: true,
        };

        // vram_limit_mb=64: 64 MiB < bot_top (98 MiB) -> falls back to top placement, preserving
        // the 66 MiB pool sized from physical heap and client heap [31.5 MiB, 64 MiB - 1].
        let cap_64 = plan_internal_vram_split(InternalVramSpec {
            vram_limit_mb: 64,
            ..base_spec
        })
        .expect("RTX 2070 vram_limit_mb=64 falls back to top");
        assert_eq!(cap_64.internal_bytes, 66 * MIB);
        assert_eq!(cap_64.int_top, 0x1_f3c0_0000);
        assert_eq!(cap_64.int_floor, cap_64.int_top - 66 * MIB);
        assert_eq!(cap_64.client_base, heap_base);
        assert_eq!(cap_64.client_last, 64 * MIB - 1);
        assert!(!cap_64.pt_wc_eligible(bar1_usable));

        // vram_limit_mb=32, 128, and 225: capped client BAR1 headroom (< 128 MiB) fails bottom guard ->
        // falls back to top placement with full [31.5 MiB, limit - 1] client range.
        for limit_mb in [32u32, 128, 225] {
            let plan = plan_internal_vram_split(InternalVramSpec {
                vram_limit_mb: limit_mb,
                ..base_spec
            })
            .expect("below bottom-placement BAR1 guard falls back to top");
            assert_eq!(plan.internal_bytes, 66 * MIB, "limit_mb={limit_mb}");
            assert_eq!(plan.client_base, heap_base, "limit_mb={limit_mb}");
            assert_eq!(
                plan.client_last,
                u64::from(limit_mb) * MIB - 1,
                "limit_mb={limit_mb}"
            );
            assert!(!plan.pt_wc_eligible(bar1_usable));
            assert_eq!(
                bar1_probe_va(plan.client_base, plan.client_last, bar1_usable),
                Some(plan.client_base + 0x1000)
            );
        }

        // One-page capped client heap (`heap_base = 32 MiB - 4 KiB`, `vram_limit_mb = 32`):
        // top placement succeeds with a single 4 KiB page and the BAR1 probe falls back to the
        // first page (`client_base`) when aligned and wholly within both client range and BAR1.
        let one_page = plan_internal_vram_split(InternalVramSpec {
            heap_base: 32 * MIB - 0x1000,
            vram_limit_mb: 32,
            ..base_spec
        })
        .expect("one-page capped client heap");
        assert_eq!(one_page.client_base, 32 * MIB - 0x1000);
        assert_eq!(one_page.client_last, 32 * MIB - 1);
        assert_eq!(
            bar1_probe_va(one_page.client_base, one_page.client_last, bar1_usable),
            Some(one_page.client_base)
        );
        assert_eq!(
            bar1_probe_va(one_page.client_base, one_page.client_last, 32 * MIB - 1),
            None
        );
        assert_eq!(
            bar1_probe_va(
                one_page.client_base + 0x200,
                one_page.client_last + 0x2000,
                bar1_usable
            ),
            None
        );

        // Exact threshold: vram_limit_mb=226 leaves 226 - 98 = 128 MiB client BAR1 (>= 128 MiB)
        // and >= 66 MiB client bytes -> keeps bottom placement and pt_wc = true.
        let at_226 = plan_internal_vram_split(InternalVramSpec {
            vram_limit_mb: 226,
            ..base_spec
        })
        .expect("vram_limit_mb=226 keeps bottom placement");
        assert_eq!(at_226.int_floor, 32 * MIB);
        assert_eq!(at_226.int_top, 98 * MIB);
        assert_eq!(at_226.client_base, 98 * MIB);
        assert_eq!(at_226.client_last, 226 * MIB - 1);
        assert!(at_226.pt_wc_eligible(bar1_usable));

        // Larger limits (4 GiB, or oversized 16 GiB > physical FB) keep bottom placement.
        let at_4g = plan_internal_vram_split(InternalVramSpec {
            vram_limit_mb: 4096,
            ..base_spec
        })
        .expect("vram_limit_mb=4096 keeps bottom placement");
        assert_eq!(at_4g.int_floor, 32 * MIB);
        assert_eq!(at_4g.client_base, 98 * MIB);
        assert_eq!(at_4g.client_last, 4096 * MIB - 1);
        assert!(at_4g.pt_wc_eligible(bar1_usable));

        let oversized = plan_internal_vram_split(InternalVramSpec {
            vram_limit_mb: 16_384,
            ..base_spec
        })
        .expect("oversized vram_limit_mb matches uncapped");
        assert_eq!(oversized.int_floor, 32 * MIB);
        assert_eq!(oversized.client_base, 98 * MIB);
        assert_eq!(oversized.client_last, heap_limit);

        // Ceiling below heap_base (31 MiB < 31.5 MiB) still fails closed with None (ENOSPC).
        assert_eq!(
            plan_internal_vram_split(InternalVramSpec {
                vram_limit_mb: 31,
                ..base_spec
            }),
            None
        );

        // When raw_internal > 128 MiB (140 MiB on a 512 MiB fixed-BAR1 card, bot_top = 172 MiB),
        // vram_limit_mb=300 meets the 128 MiB BAR1 guard (300 - 172 = 128 MiB) but fails the
        // capped client-bytes >= raw_internal guard (128 MiB < 140 MiB) -> falls back to top.
        let client_size_guard = plan_internal_vram_split(InternalVramSpec {
            heap_base: 32 * MIB,
            heap_limit: 8 * GIB - 1,
            bar1_usable: 512 * MIB,
            vram_limit_mb: 300,
            gr_global_bytes: 114 * MIB,
            gr_global_max_align: 2 * MIB,
            gr_ctx_bytes: 0,
            bar1_pt_bytes: 20 << 10,
            has_display: true,
        })
        .expect("capped client range < raw_internal falls back to top");
        assert_eq!(client_size_guard.internal_bytes, 140 * MIB);
        assert_eq!(client_size_guard.client_base, 32 * MIB);
        assert_eq!(client_size_guard.client_last, 300 * MIB - 1);
        assert!(!client_size_guard.pt_wc_eligible(512 * MIB));
    }

    #[test]
    fn plan_internal_vram_split_tiny_bar1_falls_back_to_top() {
        const MIB: u64 = 1 << 20;

        let base_spec = InternalVramSpec {
            heap_base: 0x01f8_0000,
            heap_limit: 0x1_f3d6_ffff,
            bar1_usable: 0,
            vram_limit_mb: 0,
            gr_global_bytes: 0x97_b000,
            gr_global_max_align: 0x10000,
            gr_ctx_bytes: 0xf_c000,
            bar1_pt_bytes: 0x3000,
            has_display: true,
        };

        for tiny_bar1 in [0, 64 * MIB, 128 * MIB, 192 * MIB] {
            let plan = plan_internal_vram_split(InternalVramSpec {
                bar1_usable: tiny_bar1,
                ..base_spec
            })
            .expect("tiny BAR1 fallback");
            assert_eq!(plan.internal_bytes, 66 * MIB, "bar1={tiny_bar1:#x}");
            assert_eq!(plan.client_base, base_spec.heap_base);
            assert_eq!(plan.int_top, 0x1_f3c0_0000);
            assert_eq!(plan.client_last, plan.int_floor - 1);
            assert!(!plan.pt_wc_eligible(tiny_bar1));
        }

        // Exact boundary: 32 MiB floor + 66 MiB pool + 128 MiB BAR1 headroom = 226 MiB.
        let at_threshold = plan_internal_vram_split(InternalVramSpec {
            bar1_usable: 226 * MIB,
            ..base_spec
        })
        .expect("exact 128 MiB BAR1 headroom");
        assert_eq!(at_threshold.int_floor, 32 * MIB);
        assert_eq!(at_threshold.client_base, 98 * MIB);
        assert!(at_threshold.pt_wc_eligible(226 * MIB));

        let below_threshold = plan_internal_vram_split(InternalVramSpec {
            bar1_usable: 226 * MIB - 1,
            ..base_spec
        })
        .expect("1 byte below 128 MiB BAR1 headroom");
        assert_eq!(below_threshold.client_base, base_spec.heap_base);
        assert!(!below_threshold.pt_wc_eligible(226 * MIB - 1));
    }

    #[test]
    fn plan_internal_vram_split_clamps_headroom_and_rejects_tiny_or_invalid_heaps() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // Minimum headroom clamp (24 MiB) on a small 512 MiB heap with zero GR globals/ctx.
        let small = plan_internal_vram_split(InternalVramSpec {
            heap_base: 16 * MIB,
            heap_limit: 512 * MIB - 1,
            bar1_usable: 512 * MIB,
            vram_limit_mb: 0,
            gr_global_bytes: 0,
            gr_global_max_align: 0,
            gr_ctx_bytes: 0,
            bar1_pt_bytes: 12 << 10,
            has_display: false,
        })
        .expect("small heap");
        // fixed = 12 KiB + 64 KiB = 76 KiB, headroom clamped to 24 MiB -> align_up = 26 MiB.
        assert_eq!(small.internal_bytes, 26 * MIB);

        // Maximum headroom clamp (256 MiB) on a huge 256 GiB heap.
        let huge = plan_internal_vram_split(InternalVramSpec {
            heap_base: 32 * MIB,
            heap_limit: 256 * GIB - 1,
            bar1_usable: 256 * GIB,
            vram_limit_mb: 0,
            gr_global_bytes: 60 * MIB,
            gr_global_max_align: 2 * MIB,
            gr_ctx_bytes: 16 * MIB, // 40*16 + 512 = 1152 MiB -> clamped to 256 MiB
            bar1_pt_bytes: 2 * MIB,
            has_display: false,
        })
        .expect("huge heap");
        // fixed = 60 + 2 + 64 KiB = 62.06 MiB, headroom = 256 MiB -> 318.06 MiB -> 320 MiB.
        assert_eq!(huge.internal_bytes, 320 * MIB);

        // Tiny heap (< 2 * internal): 64 MiB heap cannot fit 52 MiB internal + 52 MiB client.
        assert_eq!(
            plan_internal_vram_split(InternalVramSpec {
                heap_base: 0,
                heap_limit: 64 * MIB - 1,
                bar1_usable: 64 * MIB,
                vram_limit_mb: 0,
                gr_global_bytes: 10 * MIB,
                gr_global_max_align: 0x1000,
                gr_ctx_bytes: MIB,
                bar1_pt_bytes: 12 << 10,
                has_display: true,
            }),
            None
        );

        // Inverted heap, overflow limit, overflow gr_global_bytes, and overflow alignment fail closed.
        assert_eq!(
            plan_internal_vram_split(InternalVramSpec {
                heap_base: 64 * MIB,
                heap_limit: 32 * MIB,
                bar1_usable: 256 * MIB,
                vram_limit_mb: 0,
                gr_global_bytes: 0,
                gr_global_max_align: 0,
                gr_ctx_bytes: 0,
                bar1_pt_bytes: 0,
                has_display: false,
            }),
            None
        );
        assert_eq!(
            plan_internal_vram_split(InternalVramSpec {
                heap_base: 0,
                heap_limit: u64::MAX,
                bar1_usable: 256 * MIB,
                vram_limit_mb: 0,
                gr_global_bytes: 0,
                gr_global_max_align: 0,
                gr_ctx_bytes: 0,
                bar1_pt_bytes: 0,
                has_display: false,
            }),
            None
        );
        assert_eq!(
            plan_internal_vram_split(InternalVramSpec {
                heap_base: 0,
                heap_limit: 8 * GIB - 1,
                bar1_usable: 256 * MIB,
                vram_limit_mb: 0,
                gr_global_bytes: u64::MAX,
                gr_global_max_align: 0,
                gr_ctx_bytes: 0,
                bar1_pt_bytes: 0,
                has_display: false,
            }),
            None
        );
        assert_eq!(
            plan_internal_vram_split(InternalVramSpec {
                heap_base: 0,
                heap_limit: 8 * GIB - 1,
                bar1_usable: 256 * MIB,
                vram_limit_mb: 0,
                gr_global_bytes: 4096,
                gr_global_max_align: u64::MAX,
                gr_ctx_bytes: 0,
                bar1_pt_bytes: 0,
                has_display: false,
            }),
            None
        );
    }

    #[test]
    fn plan_internal_vram_split_excludes_pa_zero_on_zero_based_heap() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // Zero-based 8 GiB heap, fixed 256 MiB BAR1, 2 MiB alignment: bottom placement starts at
        // `pool_align` (2 MiB) rather than 0 and still fits with >= 128 MiB BAR1 headroom.
        let plan = plan_internal_vram_split(InternalVramSpec {
            heap_base: 0,
            heap_limit: 8 * GIB - 1,
            bar1_usable: 256 * MIB,
            vram_limit_mb: 0,
            gr_global_bytes: 0x98_3000,
            gr_global_max_align: 0x1_0000,
            gr_ctx_bytes: 0xf_c000,
            bar1_pt_bytes: 0x10_0000,
            has_display: true,
        })
        .expect("zero-based bottom plan");
        assert_eq!(plan.int_floor, 2 * MIB);
        assert!(plan.int_floor > 0);
        assert!(plan.int_top <= 256 * MIB - 128 * MIB);
        assert_eq!(plan.client_base, plan.int_top);

        // When 64 MiB alignment + internal footprint plus the positive floor (`64 MiB`) leaves
        // less than 128 MiB of BAR1 client headroom (`64 + 66 = 130 > 128`), bottom placement must
        // fall back cleanly to top-of-heap placement (`int_floor > 0`).
        let fallback = plan_internal_vram_split(InternalVramSpec {
            heap_base: 0,
            heap_limit: 8 * GIB - 1,
            bar1_usable: 256 * MIB,
            vram_limit_mb: 0,
            gr_global_bytes: 16 * MIB,
            gr_global_max_align: 64 * MIB,
            gr_ctx_bytes: 0xf_c000,
            bar1_pt_bytes: 0x10_0000,
            has_display: true,
        })
        .expect("top fallback plan");
        assert!(fallback.int_floor > 0);
        assert_eq!(fallback.client_base, 0);
        assert_eq!(fallback.int_top, 8 * GIB);
    }

    #[test]
    fn ga107m_rtx3050_mobile_4gib_headless_wpr2_and_sysinfo() {
        use crate::gpu::chip_arch::BootId;
        use crate::gpu::gsp_boot::GspFirmwareChipFamily;
        use crate::gpu::gsp_ucode;

        let id = BootId::from_pmc_boot(0xb770_00a1, 0x1770_00a1);
        let family = GspFirmwareChipFamily::from_boot_id(&id);
        assert_eq!(family, GspFirmwareChipFamily::Ga10x);
        assert!(gsp_ucode::bootloader_for(family).is_some());
        let profile = id.profile().expect("GA107 profile");
        assert_eq!(profile.boot42_arch, 0x17);
        assert_eq!(profile.boot42_impl, 0x7);
        assert_eq!(profile.compute_class, 0xc7c0);
        assert_eq!(profile.three_d_class, 0xc797);
        assert_eq!(profile.channel_class, 0xc56f);
        assert_eq!(profile.copy_engine_class, 0xc7b5);
        assert_eq!(profile.usermode_class, Some(0xc461));
        assert_eq!(profile.gsp_firmware, Some("gsp_ga10x.bin"));
        assert_eq!(
            GspFirmwareChipFamily::from_boot_id(&BootId::from_pmc_boot(0x1770_00a1, 0x1770_0000)),
            GspFirmwareChipFamily::Ga10x
        );

        // Headless Optimus GA107M (4 GiB VRAM, VGA workspace register = 0):
        // VGA workspace defaults to top 1 MiB, FRTS reserves 1 MiB below it.
        let mut l = fb_layout_for_family(4096, 0, true).unwrap();
        assert_eq!(l.fb_size, 4096u64 << 20);
        assert_eq!(l.vga_addr, (4096u64 << 20) - 0x10_0000);
        assert_eq!(l.vga_size, 0x10_0000);
        assert_eq!(l.frts_size, 0x10_0000);
        assert_eq!(l.frts_addr, l.vga_addr - 0x10_0000);

        let boot_len = gsp_ucode::bootloader_for(family).unwrap().image.len() as u64;
        l.place_wpr2(boot_len, 74_985_472, false).unwrap();
        assert!(l.nonwpr_addr < l.wpr2_addr);
        assert!(l.wpr2_addr < l.heap_addr);
        assert!(l.heap_addr + l.heap_size <= l.elf_addr);
        assert!(l.elf_addr + l.elf_size <= l.boot_addr);
        assert!(l.boot_addr + l.boot_size <= l.frts_addr);
        assert_eq!(l.wpr2_addr + l.wpr2_size, l.frts_addr + l.frts_size);
        // Must leave > 3.5 GiB client VRAM below non-WPR heap on a 4 GiB card.
        assert!(l.nonwpr_addr > (3500u64 << 20));

        // 4092 MiB usable FB variant (NV_USABLE_FB_SIZE_IN_MB trimmed by 4 MiB).
        let mut l_trim = fb_layout_for_family(4092, 0, true).unwrap();
        l_trim.place_wpr2(boot_len, 74_985_472, false).unwrap();
        assert_eq!(l_trim.fb_size, 4092u64 << 20);
        assert!(l_trim.nonwpr_addr > (3500u64 << 20));

        // RTX 3050 Mobile (10de:25a2, Dell 1028:0b19, 32-bit BAR0, 4 GiB BAR1, FLR+, I/O BAR).
        let mut buf = vec![0u8; SYSTEM_INFO_BYTES];
        let s = SystemInfo {
            bar0: 0x7100_0000,
            bar1: 0x60_0000_0000,
            bar3: 0x61_0000_0000,
            io: 0x3000,
            bdf: 0x0100,
            pci_config_mirror_base: 0x08_8000,
            pci_config_mirror_size: 0x1000,
            vendor: 0x10de,
            device: 0x25a2,
            subsystem_vendor: 0x1028,
            subsystem_device: 0x0b19,
            revision: 0xa1,
            behind_bridge: true,
            flr_supported: true,
            bar0_64b: false,
            is_passthru: false,
            link_cap: 0x0043_f104,
            host_page_size: 4096,
            ..SystemInfo::default()
        };
        write_system_info(&mut buf, &s).unwrap();
        assert_eq!(rd64(&buf, 0x00).unwrap(), 0x7100_0000);
        assert_eq!(rd64(&buf, 0x08).unwrap(), 0x60_0000_0000);
        assert_eq!(rd64(&buf, 0x18).unwrap(), 0x3000);
        assert_eq!(rd16(&buf, 0x58).unwrap(), 0x10de);
        assert_eq!(rd16(&buf, 0x5a).unwrap(), 0x25a2);
        assert_eq!(rd16(&buf, 0x5c).unwrap(), 0x1028);
        assert_eq!(rd16(&buf, 0x5e).unwrap(), 0x0b19);
        assert_eq!(rd32(&buf, 0x60).unwrap(), 0xa1);
        assert_eq!(buf[0x7e], 0); // 32-bit BAR0
    }

    #[test]
    fn perf_boost_translation_matches_control_table_and_bounds() {
        const RMCTRL_ROUTE_TO_PHYSICAL: u32 = 0x40;
        const RMCTRL_INTERNAL: u32 = 0x80;

        let user_ctrl = crate::rmapi::server::control_info(CMD_PERF_BOOST).unwrap();
        assert_eq!(
            user_ctrl.param_size as usize,
            LEN_INTERNAL_PERF_BOOST_SET_2X
        );
        assert_eq!(user_ctrl.flags & RMCTRL_ROUTE_TO_PHYSICAL, 0);

        let phys_ctrl = crate::rmapi::server::control_info(CMD_INTERNAL_PERF_BOOST_SET_2X).unwrap();
        assert_eq!(
            phys_ctrl.param_size as usize,
            LEN_INTERNAL_PERF_BOOST_SET_2X
        );
        assert_ne!(phys_ctrl.flags & RMCTRL_ROUTE_TO_PHYSICAL, 0);
        assert_ne!(phys_ctrl.flags & RMCTRL_INTERNAL, 0);

        // Flags truncate to NvBool (low 8 bits) with padding bytes zeroed; INFINITE allowed.
        let mut req = [0u8; 8];
        let mut out = [0xaau8; 8];
        wr32(&mut req, 0, 0xdead_be12).unwrap();
        wr32(&mut req, 4, PERF_BOOST_DURATION_INFINITE).unwrap();
        assert_eq!(
            translate_perf_boost_2x(&req, &mut out),
            Ok((0xdead_be12, PERF_BOOST_DURATION_INFINITE))
        );
        assert_eq!(out, [0x12, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff]);

        // Max valid finite duration (3600 s) succeeds; 3601 s and 0xfffffffe fail with 0x1f.
        wr32(&mut req, 0, 0x02).unwrap();
        wr32(&mut req, 4, PERF_BOOST_DURATION_MAX).unwrap();
        assert!(translate_perf_boost_2x(&req, &mut out).is_ok());

        wr32(&mut req, 4, PERF_BOOST_DURATION_MAX + 1).unwrap();
        assert_eq!(translate_perf_boost_2x(&req, &mut out), Err(0x1f));

        wr32(&mut req, 4, PERF_BOOST_DURATION_INFINITE - 1).unwrap();
        assert_eq!(translate_perf_boost_2x(&req, &mut out), Err(0x1f));

        // Short buffers rejected.
        assert_eq!(translate_perf_boost_2x(&req[..4], &mut out), Err(0x1f));
        assert_eq!(translate_perf_boost_2x(&req, &mut out[..4]), Err(0x1f));
    }

    #[test]
    fn ga10x_large_rpc_records_and_reply_join() {
        const F: u32 = 0x2080_0001;
        let cont = super::super::gsp_rpc::func::CONTINUATION_RECORD;

        assert_eq!(rpc_record_function(F, 0), F);
        assert_eq!(rpc_record_function(F, 1), cont);
        assert_eq!(rpc_record_function(F, 2), cont);

        let first = u32::MAX;
        let records: Vec<_> = (0..3usize)
            .map(|k| (rpc_record_function(F, k), first.wrapping_add(k as u32)))
            .collect();
        assert_eq!(records[2].1, 1);

        assert!(rpc_large_dropped(3, 0, false).is_empty());
        assert_eq!(rpc_large_dropped(3, 2, false), 0..2);
        assert_eq!(rpc_large_dropped(3, 1, false), 0..1);
        assert_eq!(rpc_large_dropped(3, 0, true), 1..3);
        assert!(rpc_large_dropped(3, 2, true).is_empty());

        let dropped_pairs: Vec<_> = rpc_large_dropped(3, 2, false)
            .map(|j| (rpc_record_function(F, j), first.wrapping_add(j as u32)))
            .collect();
        assert_eq!(
            dropped_pairs,
            vec![(F, first), (cont, first.wrapping_add(1))]
        );
    }

    struct Fake {
        seq: u32,
        push_fail_at: Option<usize>,
        replies: Vec<(u32, usize)>,
        pushes: Vec<(u32, u32, usize)>,
        waits: Vec<(u32, u32)>,
        stale: Vec<(u32, u32)>,
        wait_stale: Vec<(u32, u32)>,
        notes: Vec<(u32, usize, usize)>,
    }

    impl Fake {
        fn new(seq: u32, push_fail_at: Option<usize>, replies: Vec<(u32, usize)>) -> Self {
            Self {
                seq,
                push_fail_at,
                replies,
                pushes: Vec::new(),
                waits: Vec::new(),
                stale: Vec::new(),
                wait_stale: Vec::new(),
                notes: Vec::new(),
            }
        }
    }

    impl LargeRpcIo for Fake {
        fn take_seq(&mut self) -> u32 {
            let seq = self.seq;
            self.seq = self.seq.wrapping_add(1);
            seq
        }

        fn push_record(
            &mut self,
            function: u32,
            payload: &[u8],
            seq: u32,
        ) -> core::result::Result<(), i32> {
            let call = self.pushes.len();
            if self.push_fail_at == Some(call) {
                return Err(-11);
            }
            self.pushes.push((function, seq, payload.len()));
            Ok(())
        }

        fn wait_record(
            &mut self,
            function: u32,
            seq: u32,
            rx: &mut [u8],
        ) -> core::result::Result<(u32, usize), i32> {
            self.waits.push((function, seq));
            if self.replies.is_empty() {
                self.wait_stale.push((function, seq));
                return Err(-110);
            }
            let (result, n) = self.replies.remove(0);
            let copy = n.min(rx.len());
            let fill = self.waits.len() as u8;
            rx[..copy].fill(fill);
            Ok((result, n))
        }

        fn mark_stale_record(&mut self, function: u32, seq: u32) {
            self.stale.push((function, seq));
        }

        fn note_early_end(&mut self, function: u32, joined: usize, tx_len: usize) {
            self.notes.push((function, joined, tx_len));
        }
    }

    #[test]
    fn ga10x_control_published_transport_failure_returns_error() {
        let abi = GspAbiVersion::R580;
        let len = max_rpc_payload(abi) + 1;
        let mut buf = vec![0; len];
        let mut fake = Fake::new(0, Some(1), vec![]);
        let result = rpc_large(&mut fake, function::GSP_RM_CONTROL, &mut buf, len, abi);
        let Err(LargeRpcErr::Push(errno, published)) = result else {
            panic!("expected the second send to fail");
        };
        assert_eq!(fake.pushes.len(), 1);
        let invalid = crate::rmapi::status::INVALID_STATE.0;
        for error in [(errno, published), (-110, true), (-5, true)] {
            assert_eq!(route_control_copyback(Err(error), len), Some(Err(invalid)));
            assert_eq!(route_control_reply::<()>(Err(error)), Some(Err(invalid)));
        }
    }

    #[test]
    fn ga10x_control_unpublished_oversize_allows_native_fallback() {
        let len = 3 * max_rpc_payload(GspAbiVersion::R580) + 1;
        for errno in [-7, -22] {
            assert_eq!(route_control_copyback(Err((errno, false)), len), None);
            assert_eq!(route_control_reply::<()>(Err((errno, false))), None);
        }
    }

    #[test]
    fn ga10x_control_short_success_returns_not_supported() {
        let unsupported = crate::rmapi::status::NOT_SUPPORTED.0;
        assert_eq!(
            route_control_copyback(Ok((0, false)), 16),
            Some(Err(unsupported))
        );
        assert_eq!(route_control_copyback(Ok((0, false)), 0), Some(Ok(false)));
        assert_eq!(route_control_copyback(Ok((0, true)), 16), Some(Ok(true)));
        assert_eq!(route_control_copyback(Ok((unsupported, false)), 16), None);
    }

    #[test]
    fn ga10x_control_aux_retry_preserves_error_copyback_only_for_aux_retry() {
        let busy = crate::rmapi::status::BUSY_RETRY.0;
        let timeout_retry = crate::rmapi::status::TIMEOUT_RETRY.0;
        let invalid = crate::rmapi::status::INVALID_ARGUMENT.0;
        let unsupported = crate::rmapi::status::NOT_SUPPORTED.0;

        assert!(control_copies_params_on_error(0x0073_1341, busy));
        assert!(control_copies_params_on_error(0x0073_1341, timeout_retry));
        assert!(!control_copies_params_on_error(0x0073_1341, 0));
        assert!(!control_copies_params_on_error(0x0073_1341, invalid));
        assert!(!control_copies_params_on_error(0x0073_1341, unsupported));
        assert!(!control_copies_params_on_error(0x0073_1343, busy));
        assert!(!control_copies_params_on_error(0x2080_0102, timeout_retry));
        // Retry statuses must still propagate back to the caller as RM errors (no native fallback).
        assert_eq!(
            route_control_copyback(Ok((busy, false)), 48),
            Some(Err(busy))
        );
        assert_eq!(
            route_control_copyback(Ok((timeout_retry, false)), 48),
            Some(Err(timeout_retry))
        );
    }

    #[test]
    fn ga10x_large_rpc_exact_two_records() {
        const F: u32 = 0x2080_0001;
        const C: u32 = super::super::gsp_rpc::func::CONTINUATION_RECORD;
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);
        let tx_len = 0x28 + 80904;
        let mut buf = vec![0u8; 2 * MAX_ELEMENT_BYTES];
        let mut fake = Fake::new(10, None, vec![(0, max), (0, tx_len - max)]);

        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Ok((0, tx_len))
        );
        assert_eq!(fake.pushes, vec![(F, 10, max), (C, 11, tx_len - max)]);
        assert_eq!(fake.waits, vec![(F, 10), (C, 11)]);
        assert!(fake.stale.is_empty());
        assert!(fake.wait_stale.is_empty());
        assert!(buf[..max].iter().all(|&b| b == 1));
        assert!(buf[max..tx_len].iter().all(|&b| b == 2));
    }

    #[test]
    fn ga10x_large_rpc_short_first_reply_ends_it() {
        const F: u32 = 0x2080_0001;
        const C: u32 = super::super::gsp_rpc::func::CONTINUATION_RECORD;
        let abi = GspAbiVersion::R580;
        let tx_len = 0x28 + 80904;
        let mut buf = vec![0u8; 2 * MAX_ELEMENT_BYTES];
        let mut fake = Fake::new(10, None, vec![(0, 100)]);

        assert_eq!(rpc_large(&mut fake, F, &mut buf, tx_len, abi), Ok((0, 100)));
        assert_eq!(fake.waits, vec![(F, 10)]);
        assert_eq!(fake.stale, vec![(C, 11)]);
        assert!(fake.wait_stale.is_empty());
    }

    #[test]
    fn ga10x_large_rpc_short_record_ends_it() {
        const F: u32 = 0x2080_0001;
        const C: u32 = super::super::gsp_rpc::func::CONTINUATION_RECORD;
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);
        let tx_len = 2 * max + 10;
        let mut buf = vec![0u8; 2 * MAX_ELEMENT_BYTES];
        let mut fake = Fake::new(10, None, vec![(0, max), (0, 500)]);

        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Ok((0, max + 500))
        );
        assert_eq!(fake.waits, vec![(F, 10), (C, 11)]);
        assert_eq!(fake.stale, vec![(C, 12)]);
    }

    #[test]
    fn ga10x_large_rpc_oversize_reply_is_an_error() {
        const F: u32 = 0x2080_0001;
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);

        let tx_len = max + 1000;
        let mut buf = vec![0u8; tx_len];
        let mut fake = Fake::new(10, None, vec![(0, max), (0, 2000)]);
        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Err(LargeRpcErr::Overflow(max + 2000))
        );
        assert_eq!(fake.waits.len(), 2);
        assert!(fake.stale.is_empty());

        let tx_len = 2 * max + 10;
        let mut buf = vec![0u8; tx_len];
        let mut fake = Fake::new(10, None, vec![(0, max), (0, max), (0, 11)]);
        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Err(LargeRpcErr::Overflow(2 * max + 11))
        );
    }

    #[test]
    fn ga10x_large_rpc_send_failure() {
        const F: u32 = 0x2080_0001;
        const C: u32 = super::super::gsp_rpc::func::CONTINUATION_RECORD;
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);
        let tx_len = 2 * max + 10;
        let mut buf = vec![0u8; tx_len];

        let mut fake = Fake::new(10, Some(0), vec![]);
        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Err(LargeRpcErr::Push(-11, false))
        );
        assert!(fake.stale.is_empty());
        assert!(fake.waits.is_empty());
        assert_eq!(fake.seq, 11);

        let mut fake = Fake::new(10, Some(2), vec![]);
        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Err(LargeRpcErr::Push(-11, true))
        );
        assert_eq!(fake.stale, vec![(F, 10), (C, 11)]);
        assert!(fake.waits.is_empty());
    }

    #[test]
    fn ga10x_large_rpc_wait_failure() {
        const F: u32 = 0x2080_0001;
        const C: u32 = super::super::gsp_rpc::func::CONTINUATION_RECORD;
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);
        let tx_len = 2 * max + 10;
        let mut buf = vec![0u8; tx_len];

        let mut fake = Fake::new(10, None, vec![]);
        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Err(LargeRpcErr::Wait(-110))
        );
        assert_eq!(fake.wait_stale, vec![(F, 10)]);
        assert_eq!(fake.stale, vec![(C, 11), (C, 12)]);

        let mut fake = Fake::new(10, None, vec![(0, max)]);
        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Err(LargeRpcErr::Wait(-110))
        );
        assert_eq!(fake.wait_stale, vec![(C, 11)]);
        assert_eq!(fake.stale, vec![(C, 12)]);
    }

    #[test]
    fn ga10x_large_rpc_result_is_the_last_records() {
        const F: u32 = 0x2080_0001;
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);
        let tx_len = 0x28 + 80904;
        let mut buf = vec![0u8; 2 * MAX_ELEMENT_BYTES];
        let mut fake = Fake::new(10, None, vec![(0, max), (9, tx_len - max)]);

        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Ok((9, tx_len))
        );
    }

    #[test]
    fn ga10x_large_rpc_sequences_wrap() {
        const F: u32 = 0x2080_0001;
        const C: u32 = super::super::gsp_rpc::func::CONTINUATION_RECORD;
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);
        let tx_len = 2 * max + 10;
        let mut buf = vec![0u8; tx_len];
        let mut fake = Fake::new(u32::MAX, None, vec![(0, max), (0, max), (0, 10)]);

        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Ok((0, 2 * max + 10))
        );
        assert_eq!(
            fake.pushes,
            vec![(F, u32::MAX, max), (C, 0, max), (C, 1, 10)]
        );
        assert_eq!(fake.waits, vec![(F, u32::MAX), (C, 0), (C, 1)]);
    }

    #[test]
    fn ga10x_large_rpc_too_many_records() {
        const F: u32 = 0x2080_0001;
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);
        let tx_len = 3 * max + 1;
        let mut buf = vec![0u8; tx_len];
        let mut fake = Fake::new(10, None, vec![]);

        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Err(LargeRpcErr::TooLarge)
        );
        assert!(fake.pushes.is_empty());
        assert_eq!(fake.seq, 10);
    }

    #[test]
    fn ga10x_large_rpc_overflow_marks_later_records_stale() {
        const F: u32 = 0x2080_0001;
        const C: u32 = super::super::gsp_rpc::func::CONTINUATION_RECORD;
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);
        let tx_len = 2 * max + 10;
        let mut buf = vec![0u8; tx_len];

        let mut fake = Fake::new(10, None, vec![(0, tx_len + 1)]);
        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Err(LargeRpcErr::Overflow(tx_len + 1))
        );
        assert_eq!(fake.waits, vec![(F, 10)]);
        assert_eq!(fake.stale, vec![(C, 11), (C, 12)]);

        let mut fake = Fake::new(10, None, vec![(0, max), (0, max + 11)]);
        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Err(LargeRpcErr::Overflow(2 * max + 11))
        );
        assert_eq!(fake.waits, vec![(F, 10), (C, 11)]);
        assert_eq!(fake.stale, vec![(C, 12)]);
        assert!(fake.notes.is_empty());
    }

    #[test]
    fn ga10x_large_rpc_early_end_is_noted() {
        const F: u32 = 0x2080_0001;
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);
        let tx_len = 2 * max + 10;
        let mut buf = vec![0u8; tx_len];

        // a short record before tx_len bytes: one note, same return value
        let mut fake = Fake::new(10, None, vec![(0, max), (0, 500)]);
        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Ok((0, max + 500))
        );
        assert_eq!(fake.notes, vec![(F, max + 500, tx_len)]);

        // a complete reply: no note
        let mut fake = Fake::new(10, None, vec![(0, max), (0, max), (0, 10)]);
        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Ok((0, tx_len))
        );
        assert!(fake.notes.is_empty());

        // a reply longer than the request is not an early end
        let tx_len = max + 10;
        let mut buf = vec![0u8; 2 * MAX_ELEMENT_BYTES];
        let mut fake = Fake::new(10, None, vec![(0, max), (0, max)]);
        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, tx_len, abi),
            Ok((0, 2 * max))
        );
        assert!(fake.notes.is_empty());
    }

    #[test]
    fn ga10x_large_rpc_clamps_tx_len_to_the_buffer() {
        const F: u32 = 0x2080_0001;
        const C: u32 = super::super::gsp_rpc::func::CONTINUATION_RECORD;
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);
        let mut buf = vec![0u8; 2 * max + 10];
        let mut fake = Fake::new(10, None, vec![(0, max), (0, max), (0, 10)]);

        assert_eq!(
            rpc_large(&mut fake, F, &mut buf, 3 * max + 1, abi),
            Ok((0, 2 * max + 10))
        );
        assert_eq!(fake.pushes, vec![(F, 10, max), (C, 11, max), (C, 12, 10)]);
        assert!(fake.notes.is_empty());
    }

    #[test]
    fn ga10x_large_rpc_stale_ring_holds_the_marks() {
        let abi = GspAbiVersion::R580;
        assert_eq!(
            rpc_records(2 * MAX_ELEMENT_BYTES, abi),
            RPC_LARGE_MAX_RECORDS
        );
        assert_eq!(RPC_LARGE_MAX_RECORDS, 3);
        const { assert!(2 * RPC_LARGE_MAX_RECORDS <= RPC_STALE_SLOTS) };
    }

    #[test]
    fn ga10x_large_reply_step() {
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);

        assert_eq!(
            rpc_large_reply(2, max + 10, 2 * MAX_ELEMENT_BYTES, 0, 0, max, abi),
            LargeReply::Next(max)
        );
        assert_eq!(
            rpc_large_reply(2, max + 10, 2 * MAX_ELEMENT_BYTES, 1, max, 10, abi),
            LargeReply::Done(max + 10)
        );
        assert_eq!(
            rpc_large_reply(2, max + 10, 2 * MAX_ELEMENT_BYTES, 0, 0, 100, abi),
            LargeReply::Done(100)
        );
        assert_eq!(
            rpc_large_reply(3, 2 * max + 10, 2 * max + 10, 2, 2 * max, 11, abi),
            LargeReply::Overflow(2 * max + 11)
        );
        assert_eq!(
            rpc_large_reply(2, max + 10, max + 10, 1, max, 10, abi),
            LargeReply::Done(max + 10)
        );
        assert_eq!(
            rpc_large_reply(2, 100, 2 * MAX_ELEMENT_BYTES, 0, 0, max, abi),
            LargeReply::Done(max)
        );
        assert_eq!(
            rpc_large_reply(2, max + 10, max + 10, 1, usize::MAX, 1, abi),
            LargeReply::Overflow(usize::MAX)
        );
        // never past the last sequence sent, even when bytes are still missing
        assert_eq!(
            rpc_large_reply(2, 3 * max, 4 * MAX_ELEMENT_BYTES, 1, max, max, abi),
            LargeReply::Done(2 * max)
        );
    }

    #[test]
    fn ga10x_large_controls_go_as_continuation_records() {
        // A control larger than one queue element goes as several records (rpc.c _issueRpcLarge): the first
        // carries the function, the rest are CONTINUATION_RECORD, one RPC sequence each. The reply comes back
        // the same way. 0x2080e0af (80904 B, `nvidia-smi -lgc`) needs two records.
        let abi = GspAbiVersion::R580;
        let max = max_rpc_payload(abi);
        assert_eq!(
            max + RPC_HEADER_BYTES,
            super::super::gsp_rpc::RPC_MAX_LENGTH
        );
        let hdr = super::super::gsp_rpc::RM_CONTROL_HEADER_BYTES;
        let len = hdr + 80904;
        assert_eq!(rpc_records(len, abi), 2);
        assert_eq!(rpc_record_span(len, 0, abi), 0..max);
        assert_eq!(rpc_record_span(len, 1, abi), max..len);
        assert_eq!(rpc_records(0, abi), 1);
        assert_eq!(rpc_record_span(0, 0, abi), 0..0);
        assert_eq!(rpc_records(max, abi), 1);
        assert_eq!(rpc_records(max + 1, abi), 2);

        // The kernel RPC scratch holds two elements.
        let glue = include_str!("../../kernel/ga10x.rs");
        assert!(glue.contains("const SCRATCH_BYTES: usize = 2 * fw::MAX_ELEMENT_BYTES;"));
        let gsp = include_str!("../../kernel/ga10x_gsp.rs");
        assert!(gsp.contains("fw::rpc_large("));
        assert!(gsp.contains("[(u32, u32); fw::RPC_STALE_SLOTS]"));

        // The controls `nvidia-smi` sends this way fit the scratch. A larger control still gets EINVAL from the kernel scratch and the native answer.
        let scratch = 2 * MAX_ELEMENT_BYTES;
        let methods = &crate::rmapi::control_table::METHODS;
        for cmd in [0x2080_e0af_u32, 0x2080_a0a4] {
            let m = methods.iter().find(|m| m.id == cmd).unwrap();
            assert!(hdr + m.param_size as usize <= scratch, "{cmd:#x}");
        }
    }

    #[test]
    fn gmc_large_rpc_boundary_sizes_and_profile_controls() {
        const F: u32 = function::GSP_RM_CONTROL;
        const C: u32 = super::super::gsp_rpc::func::CONTINUATION_RECORD;
        let hdr = super::super::gsp_rpc::RM_CONTROL_HEADER_BYTES;
        let scratch = 2 * MAX_ELEMENT_BYTES;

        // Every GMC profile has max_rpc_size = 0xffe8 -> max_payload = 0xffc8 (65,480 B).
        for profile in crate::profile::PROFILES {
            let max_rpc = profile.layout.gmc.max_rpc_size as usize;
            let max_payload = max_rpc - RPC_HEADER_BYTES;
            assert_eq!(max_payload, max_rpc_payload(GspAbiVersion::R620));
            assert_eq!(rpc_records_for(0, max_payload), 1);
            assert_eq!(rpc_records_for(max_payload, max_payload), 1);
            assert_eq!(rpc_records_for(max_payload + 1, max_payload), 2);
            assert_eq!(rpc_records_for(2 * max_payload, max_payload), 2);
            assert_eq!(rpc_records_for(2 * max_payload + 1, max_payload), 3);
            assert_eq!(rpc_records_for(scratch, max_payload), RPC_LARGE_MAX_RECORDS);
            assert_eq!(rpc_records_for(3 * max_payload, max_payload), 3);
            assert_eq!(rpc_records_for(3 * max_payload + 1, max_payload), 4);
            assert_eq!(
                rpc_record_span_for(max_payload + 1, 0, max_payload),
                0..max_payload
            );
            assert_eq!(
                rpc_record_span_for(max_payload + 1, 1, max_payload),
                max_payload..max_payload + 1
            );
            assert_eq!(
                rpc_record_span_for(scratch, 2, max_payload),
                2 * max_payload..scratch
            );

            // Large 615/620/621 RM controls (0x2080a613 = 79,936 B, 0x2080e0af = 80,904 B;
            // bit-15 passthroughs routed via pass_through_gmc) exceed a single element
            // but fit cleanly into 2 continuation records inside SCRATCH_BYTES.
            for (cmd, param_size) in [(0x2080_a613_u32, 79_936usize), (0x2080_e0af_u32, 80_904)] {
                assert!(
                    crate::rmapi::abi::gss_legacy(crate::rmapi::abi::Abi::Gmc, cmd),
                    "{}: {cmd:#x} should route via pass_through_gmc",
                    profile.version
                );
                let len = hdr + param_size;
                assert!(
                    len > max_payload,
                    "{}: {cmd:#x} should need continuation",
                    profile.version
                );
                assert!(
                    len <= scratch,
                    "{}: {cmd:#x} should fit scratch",
                    profile.version
                );
                assert_eq!(rpc_records_for(len, max_payload), 2);
            }
            // Any profile-table control larger than one element also fits within scratch
            // (up to RPC_LARGE_MAX_RECORDS records).
            let max_large = (max_payload * RPC_LARGE_MAX_RECORDS).min(scratch);
            for m in profile.tables.methods {
                let len = hdr + m.param_size as usize;
                if len > max_payload && len <= max_large {
                    assert!(
                        rpc_records_for(len, max_payload) <= RPC_LARGE_MAX_RECORDS,
                        "{}: {:#x}",
                        profile.version,
                        m.id
                    );
                }
            }
        }

        // max_payload == 0 must fail cleanly without touching the transport or sequence counter.
        let mut buf = vec![0u8; 64];
        let mut fake = Fake::new(7, None, vec![]);
        assert_eq!(
            rpc_large_for(&mut fake, F, &mut buf, 64, 0),
            Err(LargeRpcErr::TooLarge)
        );
        assert!(fake.pushes.is_empty());
        assert_eq!(fake.seq, 7);

        // 3 records + 1 byte is rejected with TooLarge before sending anything.
        let max_payload = max_rpc_payload(GspAbiVersion::R620);
        let mut big = vec![0u8; 3 * max_payload + 1];
        let mut fake = Fake::new(100, None, vec![]);
        assert_eq!(
            rpc_large_for(&mut fake, F, &mut big, 3 * max_payload + 1, max_payload),
            Err(LargeRpcErr::TooLarge)
        );
        assert!(fake.pushes.is_empty());
        assert_eq!(fake.seq, 100);

        // Exact 3-record boundary (2 * MAX_ELEMENT_BYTES = 131,072 B).
        let mut scratch_buf = vec![0u8; scratch];
        let tail = scratch - 2 * max_payload;
        let mut fake = Fake::new(
            u32::MAX,
            None,
            vec![(0, max_payload), (0, max_payload), (0, tail)],
        );
        assert_eq!(
            rpc_large_for(&mut fake, F, &mut scratch_buf, scratch, max_payload),
            Ok((0, scratch))
        );
        assert_eq!(
            fake.pushes,
            vec![
                (F, u32::MAX, max_payload),
                (C, 0, max_payload),
                (C, 1, tail)
            ]
        );
        assert_eq!(fake.waits, vec![(F, u32::MAX), (C, 0), (C, 1)]);
        assert!(fake.stale.is_empty());

        // Kernel rpc_gmc uses fw::rpc_large_for via rpc_gmc_large.
        let gsp = include_str!("../../kernel/ga10x_gsp.rs");
        assert!(gsp.contains("fn rpc_gmc_large("));
        assert!(gsp.contains("fw::rpc_large_for("));
    }

    #[test]
    fn gmc_large_rpc_mctp_nvdm_tx_fragmentation_and_rx_reassembly() {
        use super::super::gsp_gmc::{classify_status_record, StatusRecord};
        use super::super::gsp_rpc::{func, RpcHeader, NVDM_TYPE_RM_RPC, RM_CONTROL_HEADER_BYTES};
        use super::super::msgq_gmc::{
            receive_status_whole, send_command, Msgq, QueueMem, Received, Regs, TxHeader,
            ELEMENT_HDR_BYTES, ELEMENT_SIZE_MAX, ELEMENT_SIZE_MIN,
        };

        const CMD_Q_BYTES: usize = 0x40000;
        const STAT_Q_BYTES: usize = 0x80000;
        const ELEM_PAY: usize = ELEMENT_HDR_BYTES as usize;
        const MAX_RPC: usize = ELEMENT_SIZE_MAX as usize - ELEM_PAY;
        const MAX_PAY: usize = MAX_RPC - RPC_HEADER_BYTES;

        struct SimRegs([u32; 4]);
        impl Regs for SimRegs {
            fn read(&mut self, reg: u32) -> u32 {
                self.0[reg as usize]
            }
            fn write(&mut self, reg: u32, val: u32) {
                self.0[reg as usize] = val;
            }
        }
        struct SimMem {
            cmd: Vec<u8>,
            stat: Vec<u8>,
        }
        impl QueueMem for SimMem {
            fn read_status(&mut self, offset: u32, dst: &mut [u8]) -> bool {
                let s = offset as usize;
                dst.copy_from_slice(&self.stat[s..s + dst.len()]);
                true
            }
            fn write_status_u32(&mut self, offset: u32, value: u32) -> bool {
                let s = offset as usize;
                self.stat[s..s + 4].copy_from_slice(&value.to_le_bytes());
                true
            }
            fn write_command(&mut self, offset: u32, src: &[u8]) -> bool {
                let s = offset as usize;
                self.cmd[s..s + src.len()].copy_from_slice(src);
                true
            }
        }

        // Host TX writes to cmd (reg 0 = tx_head, reg 1 = tx_tail); GSP RX reads from cmd.
        // GSP TX writes to stat (reg 2 = rx_head, reg 3 = rx_tail); Host RX reads from stat.
        let mut regs = SimRegs([0; 4]);
        let mut mem = SimMem {
            cmd: vec![0u8; CMD_Q_BYTES],
            stat: vec![0u8; STAT_Q_BYTES],
        };
        let mut host = Msgq::new();
        let mut cmd_hdr_bytes = [0u8; super::super::msgq_gmc::TX_HEADER_BYTES];
        assert_eq!(
            host.tx_create(
                &mut regs,
                CMD_Q_BYTES as u32,
                ELEMENT_SIZE_MIN,
                4,
                12,
                0,
                1,
                |h| {
                    cmd_hdr_bytes.copy_from_slice(h);
                    true
                }
            ),
            0
        );
        let mut gsp = Msgq::new();
        let mut stat_hdr_bytes = [0u8; super::super::msgq_gmc::TX_HEADER_BYTES];
        assert_eq!(
            gsp.tx_create(
                &mut regs,
                STAT_Q_BYTES as u32,
                ELEMENT_SIZE_MIN,
                4,
                12,
                2,
                3,
                |h| {
                    stat_hdr_bytes.copy_from_slice(h);
                    true
                }
            ),
            0
        );
        let cmd_hdr = TxHeader::from_bytes(&cmd_hdr_bytes).unwrap();
        let stat_hdr = TxHeader::from_bytes(&stat_hdr_bytes).unwrap();
        assert_eq!(
            host.rx_link(
                &mut regs,
                &stat_hdr,
                STAT_Q_BYTES as u32,
                ELEMENT_SIZE_MIN,
                2,
                3
            ),
            0
        );
        assert_eq!(
            gsp.rx_link(
                &mut regs,
                &cmd_hdr,
                CMD_Q_BYTES as u32,
                ELEMENT_SIZE_MIN,
                0,
                1
            ),
            0
        );

        struct GmcSimIo<'a> {
            host: &'a mut Msgq,
            gsp: &'a mut Msgq,
            regs: &'a mut SimRegs,
            mem: &'a mut SimMem,
            seq: u32,
            elem: Vec<u8>,
            rx_tx_chunks: Vec<(u32, u32, Vec<u8>)>,
            stale: Vec<(u32, u32)>,
            dropped_stale: Vec<(u32, u32)>,
            async_events_seen: u32,
            early_notes: Vec<(u32, usize, usize)>,
            gsp_mode: GspMode,
            dispatched: bool,
        }
        #[derive(Clone, Copy)]
        enum GspMode {
            EchoFlipped { inject_async: bool },
            NoMemoryOnRecord0,
            TruncatedHeaderOnRecord1,
            OversizedRecord1,
        }

        impl GmcSimIo<'_> {
            fn gsp_drain_and_reply(&mut self) {
                if self.dispatched {
                    return;
                }
                self.dispatched = true;
                // Read every command record sent by the host from cmd queue (swap view for gsp).
                struct SwapMem<'a>(&'a mut SimMem);
                impl QueueMem for SwapMem<'_> {
                    fn read_status(&mut self, offset: u32, dst: &mut [u8]) -> bool {
                        let s = offset as usize;
                        dst.copy_from_slice(&self.0.cmd[s..s + dst.len()]);
                        true
                    }
                    fn write_status_u32(&mut self, offset: u32, value: u32) -> bool {
                        let s = offset as usize;
                        self.0.cmd[s..s + 4].copy_from_slice(&value.to_le_bytes());
                        true
                    }
                    fn write_command(&mut self, offset: u32, src: &[u8]) -> bool {
                        let s = offset as usize;
                        self.0.stat[s..s + src.len()].copy_from_slice(src);
                        true
                    }
                }
                let mut smem = SwapMem(self.mem);
                let mut gsp_elem = vec![0u8; ELEMENT_SIZE_MAX as usize];
                let mut captured = Vec::new();
                while let Ok(Received::Record(nvdm)) =
                    receive_status_whole(self.gsp, self.regs, &mut smem, &mut gsp_elem)
                {
                    assert_eq!(nvdm, NVDM_TYPE_RM_RPC);
                    let total = u32::from_le_bytes(gsp_elem[4..8].try_into().unwrap()) as usize;
                    let pay = &gsp_elem[ELEM_PAY..total];
                    let hdr = RpcHeader::decode(pay).unwrap();
                    if captured.is_empty() {
                        assert_eq!(hdr.rpc_result, super::super::gsp_rpc::RPC_RESULT_SENTINEL);
                    } else {
                        // Continuation header matches rpc.c:2382-2392 zeroed rpc_result fields.
                        assert_eq!(hdr.function, func::CONTINUATION_RECORD);
                        assert_eq!(hdr.rpc_result, 0);
                        assert_eq!(hdr.rpc_result_private, 0);
                    }
                    let data = pay[RPC_HEADER_BYTES..hdr.length as usize].to_vec();
                    captured.push((hdr.function, hdr.sequence, data));
                }
                self.rx_tx_chunks = captured.clone();

                let push_stat = |gsp: &mut Msgq,
                                 regs: &mut SimRegs,
                                 smem: &mut SwapMem<'_>,
                                 hdr: RpcHeader,
                                 body: &[u8],
                                 corrupt_len: Option<u32>| {
                    let mut stg = vec![0u8; ELEMENT_SIZE_MAX as usize];
                    let msg = &mut stg[ELEM_PAY..ELEM_PAY + MAX_RPC];
                    hdr.encode(msg).unwrap();
                    if let Some(bad) = corrupt_len {
                        msg[8..12].copy_from_slice(&bad.to_le_bytes());
                    }
                    msg[RPC_HEADER_BYTES..RPC_HEADER_BYTES + body.len()].copy_from_slice(body);
                    send_command(
                        gsp,
                        regs,
                        smem,
                        &mut stg,
                        NVDM_TYPE_RM_RPC,
                        (RPC_HEADER_BYTES + body.len()) as u32,
                        || false,
                    )
                    .unwrap();
                };

                match self.gsp_mode {
                    GspMode::EchoFlipped { inject_async } => {
                        for (idx, (func_id, seq, data)) in captured.iter().enumerate() {
                            if inject_async && idx == 1 {
                                let mut ev = RpcHeader::request(
                                    function::EVENT_PERF_BRIDGELESS_INFO_UPDATE,
                                    4,
                                    0,
                                    0,
                                );
                                ev.rpc_result = 0;
                                push_stat(self.gsp, self.regs, &mut smem, ev, &[1, 2, 3, 4], None);
                            }
                            let reply_body: Vec<u8> = data.iter().map(|b| !b).collect();
                            let mut rh =
                                RpcHeader::request(*func_id, reply_body.len() as u32, *seq, 0);
                            rh.rpc_result = 0;
                            rh.rpc_result_private = 0;
                            push_stat(self.gsp, self.regs, &mut smem, rh, &reply_body, None);
                        }
                    }
                    GspMode::NoMemoryOnRecord0 => {
                        let (func_id, seq, _) = &captured[0];
                        let mut rh = RpcHeader::request(*func_id, 0, *seq, 0);
                        rh.rpc_result = 0x51; // NV_ERR_NO_MEMORY
                        rh.rpc_result_private = 0;
                        push_stat(self.gsp, self.regs, &mut smem, rh, &[], None);
                        // Also inject a late continuation reply to prove stale-reply dropping works.
                        if let Some((cf, cseq, _)) = captured.get(1) {
                            let mut ch = RpcHeader::request(*cf, 8, *cseq, 0);
                            ch.rpc_result = 0;
                            push_stat(self.gsp, self.regs, &mut smem, ch, &[0xaa; 8], None);
                        }
                    }
                    GspMode::TruncatedHeaderOnRecord1 => {
                        let (f0, s0, d0) = &captured[0];
                        let mut r0 = RpcHeader::request(*f0, d0.len() as u32, *s0, 0);
                        r0.rpc_result = 0;
                        push_stat(self.gsp, self.regs, &mut smem, r0, d0, None);
                        let (f1, s1, _) = &captured[1];
                        let mut r1 = RpcHeader::request(*f1, 16, *s1, 0);
                        r1.rpc_result = 0;
                        // Claim RPC length exceeds the MCTP record payload length.
                        push_stat(
                            self.gsp,
                            self.regs,
                            &mut smem,
                            r1,
                            &[0u8; 16],
                            Some((RPC_HEADER_BYTES + 64) as u32),
                        );
                    }
                    GspMode::OversizedRecord1 => {
                        let (f0, s0, d0) = &captured[0];
                        let mut r0 = RpcHeader::request(*f0, d0.len() as u32, *s0, 0);
                        r0.rpc_result = 0;
                        push_stat(self.gsp, self.regs, &mut smem, r0, d0, None);
                        let (f1, s1, d1) = &captured[1];
                        let bigger = vec![0x55u8; d1.len() + 32];
                        let mut r1 = RpcHeader::request(*f1, bigger.len() as u32, *s1, 0);
                        r1.rpc_result = 0;
                        push_stat(self.gsp, self.regs, &mut smem, r1, &bigger, None);
                    }
                }
            }

            fn drain_stale(&mut self) {
                while let Ok(Received::Record(nvdm)) =
                    receive_status_whole(self.host, self.regs, self.mem, &mut self.elem)
                {
                    let total = u32::from_le_bytes(self.elem[4..8].try_into().unwrap()) as usize;
                    let pay = &self.elem[ELEM_PAY..total];
                    if let StatusRecord::RpcEvent { function, sequence } =
                        classify_status_record(nvdm, pay, u32::MAX, 0)
                    {
                        if let Some(pos) =
                            self.stale.iter().position(|&x| x == (function, sequence))
                        {
                            self.stale.remove(pos);
                            self.dropped_stale.push((function, sequence));
                        }
                    }
                }
            }
        }

        impl LargeRpcIo for GmcSimIo<'_> {
            fn take_seq(&mut self) -> u32 {
                let s = self.seq;
                self.seq = self.seq.wrapping_add(1);
                s
            }
            fn push_record(
                &mut self,
                function: u32,
                payload: &[u8],
                seq: u32,
            ) -> core::result::Result<(), i32> {
                let msg = &mut self.elem[ELEM_PAY..ELEM_PAY + MAX_RPC];
                msg.fill(0);
                let hdr = if function == func::CONTINUATION_RECORD {
                    RpcHeader::continuation(payload.len() as u32, seq)
                } else {
                    RpcHeader::request(function, payload.len() as u32, seq, 0)
                };
                hdr.encode(msg).unwrap();
                msg[RPC_HEADER_BYTES..RPC_HEADER_BYTES + payload.len()].copy_from_slice(payload);
                send_command(
                    self.host,
                    self.regs,
                    self.mem,
                    &mut self.elem,
                    NVDM_TYPE_RM_RPC,
                    (RPC_HEADER_BYTES + payload.len()) as u32,
                    || false,
                )
                .map_err(|_| -5)
            }
            fn wait_record(
                &mut self,
                function: u32,
                seq: u32,
                rx: &mut [u8],
            ) -> core::result::Result<(u32, usize), i32> {
                self.gsp_drain_and_reply();
                loop {
                    match receive_status_whole(self.host, self.regs, self.mem, &mut self.elem) {
                        Ok(Received::Record(nvdm)) => {
                            let total =
                                u32::from_le_bytes(self.elem[4..8].try_into().unwrap()) as usize;
                            let pay = &self.elem[ELEM_PAY..total];
                            match classify_status_record(nvdm, pay, function, seq) {
                                StatusRecord::Awaited => {
                                    let m = RpcReply::parse(pay).map_err(|_| -5)?;
                                    if (m.length as usize) > pay.len()
                                        || (m.length as usize) > MAX_RPC
                                    {
                                        return Err(-5);
                                    }
                                    let n = m.payload_len();
                                    let c = n.min(rx.len());
                                    rx[..c].copy_from_slice(
                                        &pay[RPC_HEADER_BYTES..RPC_HEADER_BYTES + c],
                                    );
                                    return Ok((m.result, n));
                                }
                                StatusRecord::RpcEvent { .. } => {
                                    self.async_events_seen += 1;
                                }
                                _ => panic!("unexpected record"),
                            }
                        }
                        _ => {
                            self.stale.push((function, seq));
                            return Err(-110);
                        }
                    }
                }
            }
            fn mark_stale_record(&mut self, function: u32, seq: u32) {
                self.stale.push((function, seq));
            }
            fn note_early_end(&mut self, function: u32, joined: usize, tx_len: usize) {
                self.early_notes.push((function, joined, tx_len));
            }
        }

        // 1. Full 2-record round-trip matching 0x2080a613 (79,936 B + 40 B header) with an
        //    interleaved async RPC event between record 0 and record 1.
        let tx_len = RM_CONTROL_HEADER_BYTES + 79_936;
        let orig: Vec<u8> = (0..tx_len).map(|i| ((i * 31 + 7) & 0xff) as u8).collect();
        let mut buf = vec![0u8; 2 * MAX_ELEMENT_BYTES];
        buf[..tx_len].copy_from_slice(&orig);
        let mut io = GmcSimIo {
            host: &mut host,
            gsp: &mut gsp,
            regs: &mut regs,
            mem: &mut mem,
            seq: 42,
            elem: vec![0u8; ELEMENT_SIZE_MAX as usize],
            rx_tx_chunks: Vec::new(),
            stale: Vec::new(),
            dropped_stale: Vec::new(),
            async_events_seen: 0,
            early_notes: Vec::new(),
            gsp_mode: GspMode::EchoFlipped { inject_async: true },
            dispatched: false,
        };
        assert_eq!(
            rpc_large_for(&mut io, function::GSP_RM_CONTROL, &mut buf, tx_len, MAX_PAY),
            Ok((0, tx_len))
        );
        assert_eq!(io.rx_tx_chunks.len(), 2);
        assert_eq!(io.rx_tx_chunks[0].0, function::GSP_RM_CONTROL);
        assert_eq!(io.rx_tx_chunks[0].1, 42);
        assert_eq!(io.rx_tx_chunks[0].2.len(), MAX_PAY);
        assert_eq!(io.rx_tx_chunks[1].0, func::CONTINUATION_RECORD);
        assert_eq!(io.rx_tx_chunks[1].1, 43);
        assert_eq!(io.rx_tx_chunks[1].2.len(), tx_len - MAX_PAY);
        assert_eq!(io.async_events_seen, 1);
        assert!(io.stale.is_empty());
        assert!(io.early_notes.is_empty());
        let expected: Vec<u8> = orig.iter().map(|b| !b).collect();
        assert_eq!(&buf[..tx_len], &expected[..]);

        // 2. GSP reassembly failure (NV_ERR_NO_MEMORY on record 0) ends early and marks
        //    record 1 stale so a late continuation reply is dropped cleanly.
        let tx_len = RM_CONTROL_HEADER_BYTES + 80_904;
        buf[..tx_len].fill(0x33);
        io.gsp_mode = GspMode::NoMemoryOnRecord0;
        io.dispatched = false;
        assert_eq!(
            rpc_large_for(&mut io, function::GSP_RM_CONTROL, &mut buf, tx_len, MAX_PAY),
            Ok((0x51, 0))
        );
        assert_eq!(io.stale, vec![(func::CONTINUATION_RECORD, 45)]);
        assert_eq!(io.early_notes, vec![(function::GSP_RM_CONTROL, 0, tx_len)]);
        io.drain_stale();
        assert!(io.stale.is_empty());
        assert_eq!(io.dropped_stale, vec![(func::CONTINUATION_RECORD, 45)]);

        // 3. Truncated / corrupted length on continuation record returns Wait(-5) (EIO).
        let mut exact_buf = vec![0u8; MAX_PAY + 64];
        io.gsp_mode = GspMode::TruncatedHeaderOnRecord1;
        io.dispatched = false;
        assert_eq!(
            rpc_large_for(
                &mut io,
                function::GSP_RM_CONTROL,
                &mut exact_buf,
                MAX_PAY + 64,
                MAX_PAY
            ),
            Err(LargeRpcErr::Wait(-5))
        );

        // 4. Reply exceeding caller buffer returns Overflow without out-of-bounds panic.
        io.gsp_mode = GspMode::OversizedRecord1;
        io.dispatched = false;
        assert_eq!(
            rpc_large_for(
                &mut io,
                function::GSP_RM_CONTROL,
                &mut exact_buf,
                MAX_PAY + 64,
                MAX_PAY
            ),
            Err(LargeRpcErr::Overflow(MAX_PAY + 96))
        );
    }

    #[test]
    fn ac_dc_power_state_helpers_match_openrm() {
        assert_eq!(
            crate::rmapi::server::control_info(CMD_PERF_SET_POWERSTATE)
                .unwrap()
                .param_size,
            4
        );
        assert_eq!(
            crate::rmapi::server::control_info(CMD_PERF_SET_AUX_POWER_STATE)
                .unwrap()
                .param_size,
            4
        );
        assert_eq!(
            crate::rmapi::server::control_info(CMD_INTERNAL_PERF_GET_AUX_POWER_STATE)
                .unwrap()
                .param_size,
            4
        );

        assert_eq!(aux_power_state_for_dnotifier(0xd1), Some(0));
        assert_eq!(aux_power_state_for_dnotifier(0xd4), Some(3));
        assert_eq!(aux_power_state_for_dnotifier(0xd5), Some(4));
        assert_eq!(aux_power_state_for_dnotifier(0xd0), None);
        assert_eq!(aux_power_state_for_dnotifier(0xd6), None);

        assert_eq!(post_power_state_callback_arg(3), 0x34);
        assert_eq!(post_power_state_callback_arg(0), 0x04);

        assert!(jt_sbios_caps_enabled((0x103 << 20) | 1));
        assert!(jt_sbios_caps_enabled((0x200 << 20) | 1));
        assert!(!jt_sbios_caps_enabled(0x103 << 20));
        assert!(!jt_sbios_caps_enabled((0x100 << 20) | 1));
    }

    #[test]
    fn ga100_copy_engines_get_the_stock_pce_lce_map() {
        // GET_HUB_PCE_MASK_V2 reply: connectingHubPceMasks[32], fbhubPceMask at 0x80
        let mut hub = [0u8; CE_HUB_PCE_V2_BYTES];
        wr32(&mut hub, 0, 0x00ff).unwrap();
        wr32(&mut hub, 4, 0xff00).unwrap();
        wr32(&mut hub, 0x80, 0x3_0000).unwrap();
        let mut out = [0u8; CE_PCE_LCE_V2_BYTES];
        let r32 = |o: &[u8], off: usize| rd32(o, off).unwrap();
        // PCIe link at Gen4: sysmem LCE 2 and 3 on the FBHUB PCEs, the default async LCE 4 on two hub-0 PCEs, both
        // GRCEs share (LCE 2, LCE 3), and LCE 3 moves to the lowest free HSHUB PCE (kernel_ce_ga100.c)
        assert_eq!(ga100_pce_lce_map(&hub, 2, true, &mut out), Ok(0x1f));
        let map: [u32; 18] = core::array::from_fn(|i| r32(&out, 4 * i));
        assert_eq!(
            map,
            [4, 4, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 15]
        );
        for i in 18..32 {
            assert_eq!(r32(&out, 4 * i), 0xf);
        }
        assert_eq!(r32(&out, 0x80), 0x4000_0002);
        assert_eq!(r32(&out, 0x84), 0x4000_0003);
        assert_eq!(r32(&out, 0x88), 0xf);
        assert_eq!(r32(&out, 0x8c), 0xf);
        assert_eq!(r32(&out, 0x90), 0x1f); // exposeCeMask
        assert_eq!(r32(&out, 0x94), 1); // bUpdateNvlinkPceLce
        assert_eq!(r32(&out, 0x98), 0); // shimInstance

        // below Gen4 LCE 3 keeps its FBHUB PCE
        assert_eq!(ga100_pce_lce_map(&hub, 2, false, &mut out), Ok(0x1f));
        assert_eq!((r32(&out, 4 * 2), r32(&out, 4 * 17)), (0xf, 3));
        // no HSHUB PCE free for the move: LCE 3 stays on its FBHUB PCE
        let mut tight = [0u8; CE_HUB_PCE_V2_BYTES];
        wr32(&mut tight, 0, 0x3).unwrap();
        wr32(&mut tight, 0x80, 0x3_0000).unwrap();
        assert_eq!(ga100_pce_lce_map(&tight, 1, true, &mut out), Ok(0x1f));
        assert_eq!((r32(&out, 0), r32(&out, 4), r32(&out, 4 * 17)), (4, 4, 3));
        // one FBHUB PCE: GRCE0 shares LCE 2, GRCE1 has no PCE left and is not shared
        let mut one = [0u8; CE_HUB_PCE_V2_BYTES];
        wr32(&mut one, 0, 0xf).unwrap();
        wr32(&mut one, 0x80, 0x1_0000).unwrap();
        assert_eq!(ga100_pce_lce_map(&one, 1, true, &mut out), Ok(0x1f));
        assert_eq!((r32(&out, 0x80), r32(&out, 0x84)), (0x4000_0002, 0));
        assert_eq!(r32(&out, 4 * 16), 2);
        assert!(ga100_pce_lce_map(&hub[..0x80], 2, true, &mut out).is_err());
        assert!(ga100_pce_lce_map(&hub, 2, true, &mut out[..0x98]).is_err());
        assert_eq!(
            (
                CE_UPDATE_PCE_LCE_V2,
                CE_GET_HUB_PCE_MASK_V2,
                HSHUB_GET_NUM_UNITS
            ),
            (0x2080_2a0d, 0x2080_2a0e, 0x2080_0a8b)
        );
        // the kernel sends it at boot on GA100 before the class DB sync, which then decides the exposed engines
        let glue = include_str!("../../kernel/ga10x.rs");
        assert!(glue.contains("self.ce_pce_lce_update();"));
        assert!(glue.contains("self.mem.ce_class_db = ga100"));
    }

    #[test]
    fn ga100_pce_lce_update_requires_topology_copyback() {
        let glue = include_str!("../../kernel/ga10x.rs");
        let (_, body) = glue
            .split_once("fn ce_pce_lce_update(&mut self) {")
            .unwrap();
        let (body, _) = body.split_once("\n    }").unwrap();
        assert!(body.contains(
            r#"let hubs = match self.rm_control_with_copyback(c, s, fw::HSHUB_GET_NUM_UNITS, &mut n) {
            Ok((0, true)) => u32::from_le_bytes(n),
            _ => 0,
        };"#
        ));
        assert!(body.contains(
            r#"let r = match self.rm_control_with_copyback(c, s, fw::CE_GET_HUB_PCE_MASK_V2, hub) {
            Ok((0, true)) => match fw::ga100_pce_lce_map(hub, hubs, gen4, upd) {
                Ok(_) => self.rm_control(c, s, fw::CE_UPDATE_PCE_LCE_V2, upd),
                Err(_) => Err(EINVAL),
            },
            Ok((0, false)) => Err(EINVAL),"#
        ));
    }

    #[test]
    fn ga100_pce_lce_map_takes_all_ones_reply_masks() {
        let check = |hub: &[u8], num_hshubs, gen4| {
            let mut out = [0xff; CE_PCE_LCE_V2_BYTES];
            if ga100_pce_lce_map(hub, num_hshubs, gen4, &mut out).is_ok() {
                for i in 0..32 {
                    let lce = rd32(&out, 4 * i).unwrap();
                    assert!(lce <= 0xf);
                    if i >= 18 {
                        assert_eq!(lce, 0xf);
                    }
                }
            }
        };

        let mut hub = [0u8; CE_HUB_PCE_V2_BYTES];
        wr32(&mut hub, 0x80, u32::MAX).unwrap();
        wr32(&mut hub, 0, 0x00ff).unwrap();
        wr32(&mut hub, 4, 0xff00).unwrap();
        check(&hub, 2, true);

        for i in 0..32 {
            wr32(&mut hub, 4 * i, u32::MAX).unwrap();
        }
        check(&hub, 32, true);
        check(&hub, 32, false);
    }

    #[test]
    fn ga100_pce_lce_map_gives_none_to_fbhub_pces_with_no_lce() {
        let mut hub = [0u8; CE_HUB_PCE_V2_BYTES];
        wr32(&mut hub, 0, 0x00ff).unwrap();
        wr32(&mut hub, 4, 0x7f00).unwrap();
        wr32(&mut hub, 0x80, 0x3_8000).unwrap();
        let mut out = [0u8; CE_PCE_LCE_V2_BYTES];
        assert_eq!(ga100_pce_lce_map(&hub, 2, false, &mut out), Ok(0x1f));
        assert_eq!(rd32(&out, 4 * 15).unwrap(), 2);
        assert_eq!(rd32(&out, 4 * 16).unwrap(), 3);
        assert_eq!(rd32(&out, 4 * 17).unwrap(), 0xf);
        assert_eq!(rd32(&out, 0).unwrap(), 4);
        assert_eq!(rd32(&out, 4).unwrap(), 4);
        assert_eq!(rd32(&out, 0x80).unwrap(), 0x4000_0002);
        assert_eq!(rd32(&out, 0x84).unwrap(), 0x4000_0003);
    }

    #[test]
    fn ga100_ce_map_doc_has_no_unsourced_channel_count() {
        // The boot map's effect on CUDA channels has no source, so the doc states only what the map changes.
        let glue = include_str!("../../kernel/ga10x.rs");
        assert!(!glue.contains("more channels per process"));
        assert!(!glue.contains("16 more channels"));
    }

    #[test]
    fn ga100_pce_lce_map_moves_lce3_only_to_a_real_hshub_pce() {
        let mut hub = [0u8; CE_HUB_PCE_V2_BYTES];
        wr32(&mut hub, 0, 0x3).unwrap();
        wr32(&mut hub, 4, 0xfffc_0000).unwrap();
        wr32(&mut hub, 0x80, 0x3_0000).unwrap();
        let mut out = [0u8; CE_PCE_LCE_V2_BYTES];

        // LCE 4 uses both hub 0 PCEs. Hub 1 has no physical PCE, so LCE 3 stays on FBHUB.
        assert_eq!(ga100_pce_lce_map(&hub, 2, true, &mut out), Ok(0x1f));
        assert_eq!(rd32(&out, 4 * 16).unwrap(), 2);
        assert_eq!(rd32(&out, 4 * 17).unwrap(), 3);
        assert_eq!(rd32(&out, 0).unwrap(), 4);
        assert_eq!(rd32(&out, 4).unwrap(), 4);
        for i in 18..32 {
            assert_eq!(rd32(&out, 4 * i).unwrap(), 0xf);
        }
    }

    /// A range the chunk log cannot name must not retire the channel.
    #[test]
    fn oversized_scrub_submit_does_not_retire() {
        let src = include_str!("../../kernel/ga10x_scrub.rs");
        let body = src.split_once("fn submit_range(").unwrap().1;
        let before_chunks = body.split_once("let chunks").unwrap().0;
        assert!(before_chunks.contains("bytes > max_bytes"));
        assert!(!before_chunks.contains("retire"));
    }

    /// Byte offset of each needle in `body`, in order. Panics on a missing one.
    fn glue_offsets<const N: usize>(body: &str, needles: [&str; N]) -> [usize; N] {
        needles.map(|n| body.find(n).unwrap_or_else(|| panic!("missing {n}")))
    }

    /// The first arm of a load: a fresh `Ga10xGpu` over a table that is still armed
    /// stops first; then parked frees are zeroed, the CE comes up, the gpu is armed, and
    /// only then is the heap zero queued. A failed arm or zero disarms.
    #[test]
    fn client_heap_scrub_order() {
        let src = include_str!("../../kernel/ga10x.rs");
        let body = src
            .split_once("fn start_client_heap_scrub(")
            .unwrap()
            .1
            .split_once("\n}\n")
            .unwrap()
            .0;
        let at = glue_offsets(
            body,
            [
                "ga10x_scrub::is_fresh(g)",
                "boot_dropped_spans(gpu_id, g)",
                "ga10x_scrub::activate(g)",
                "ga10x_arm_scrub(gpu_id)",
                "boot_zero_heap(gpu_id, g, base, last)",
            ],
        );
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{at:?}");
        let tail = &body[at[4]..];
        assert!(tail.contains("ga10x_disarm_scrub(gpu_id)"));
    }

    /// The body after `open` (`"fn name("`) in `src`, up to the first top-level `}`.
    fn glue_fn<'a>(src: &'a str, open: &str) -> &'a str {
        let body = src.split_once(open).unwrap().1;
        body.split_once("\n}\n").unwrap().0
    }

    /// The needles appear in order and the one at `live` is not commented out.
    fn assert_glue_order<const N: usize>(body: &str, needles: [&str; N], live: usize) {
        let at = glue_offsets(body, needles);
        assert!(at.windows(2).all(|w| w[0] < w[1]), "{at:?}");
        let line = body[..at[live]].rsplit_once('\n').unwrap().1;
        assert!(!line.contains("//"), "{} is commented out", needles[live]);
    }

    /// PCI remove ends the `Ga10xGpu`, then forgets this load's heap zero before the
    /// gpu leaves the node, so a card bound again at the BDF zeros its heap again.
    #[test]
    fn gpu_remove_forgets_heap_zero() {
        let body = glue_fn(
            include_str!("../../kernel/rmapi_node.rs"),
            "fn nv_rs_rmapi_gpu_remove(",
        );
        assert_glue_order(
            body,
            [
                "ga10x::end(gpu_id, true)",
                "memory.forget_heap_zeroed(gpu_id)",
                "gpus.remove(gpu_id)",
            ],
            1,
        );
    }

    /// PM suspend (system, hibernate, runtime) ends the `Ga10xGpu`, then forgets the heap
    /// zero under the same node lock, so the resume boot zeros the heap again. Another OS
    /// or a D3cold may have changed VRAM in between.
    #[test]
    fn pm_suspend_forgets_heap_zero() {
        let body = glue_fn(
            include_str!("../../kernel/gsp_bringup.rs"),
            "fn nv_rs_gpu_pm_suspend_cleanup(",
        );
        assert_glue_order(
            body,
            [
                "NodeLockGuard::acquire()",
                "ga10x::end(gpu_id, removing)",
                "rmapi_node::ga10x_forget_heap_zeroed(gpu_id)",
                "teardown_gsp_rm(gpu_id)",
            ],
            2,
        );
        let helper = glue_fn(
            include_str!("../../kernel/rmapi_node.rs"),
            "fn ga10x_forget_heap_zeroed(",
        );
        assert_glue_order(
            helper,
            ["node_ptr.is_null()", "memory.forget_heap_zeroed(gpu_id)"],
            1,
        );
    }

    /// A Nested suspend skips `nv_rs_gpu_pm_suspend_cleanup`, so it forgets the heap zero
    /// itself. Otherwise an open that boots the GPU while it is still marked suspended (after
    /// a failed resume) keeps its zero through the next hibernate.
    #[test]
    fn pm_nested_suspend_forgets_heap_zero() {
        let pci = include_str!("../../../../kernel-open/nvidia/pci_driver.c");
        let suspend = pci
            .split_once("nv_rs_pm_do_suspend(")
            .unwrap()
            .1
            .split_once("nv_rs_pm_do_resume(")
            .unwrap()
            .0;
        assert_glue_order(
            suspend,
            [
                "if (decision == 0) {",
                "nv_rs_gpu_pm_forget_heap_zero(gpu_id);",
            ],
            1,
        );
        let skipped = glue_fn(
            include_str!("../../kernel/gsp_bringup.rs"),
            "fn nv_rs_gpu_pm_mark_suspend_teardown_skipped(",
        );
        assert_glue_order(
            skipped,
            [
                "NodeLockGuard::acquire()",
                "rmapi_node::ga10x_forget_heap_zeroed(gpu_id)",
            ],
            1,
        );
        let helper = glue_fn(
            include_str!("../../kernel/gsp_bringup.rs"),
            "fn nv_rs_gpu_pm_forget_heap_zero(",
        );
        assert_glue_order(
            helper,
            [
                "NodeLockGuard::acquire()",
                "rmapi_node::ga10x_forget_heap_zeroed(gpu_id)",
            ],
            1,
        );
    }

    /// A runtime suspend also forgets the heap zero, so each runtime resume would zero the
    /// whole client heap again (~95 GiB on GB202). That is free only while runtime PM never
    /// fires: the PCI core forbids it at enumeration and probe keeps the usage count
    /// `local_pci_probe` took, since every `pm_runtime_put_noidle` balances a get in
    /// `nv_rs_pci_power_get`. Enabling RTD3 must first make the runtime path keep the zero
    /// when VRAM stays powered (D3hot), or measure the re-zero per resume.
    ///
    /// Every `.c`, `.h` and `.rs` under `kernel-open/` and `src/nvidia/kernel/` is scanned.
    /// The only allowed calls are the balanced pairs in `ALLOWED`. The GV11B platform
    /// driver's `pm_runtime_put_sync` (its test stub and the unbind put of probe's
    /// `pm_runtime_resume_and_get`) is a platform device, not the PCI runtime suspend.
    #[test]
    fn runtime_pm_stays_off_while_runtime_suspend_forgets_heap_zero() {
        const CALLS: [&str; 10] = [
            "pm_runtime_allow(",
            "pm_runtime_put(",
            "pm_runtime_put_sync(",
            "pm_runtime_put_autosuspend(",
            "pm_runtime_put_sync_autosuspend(",
            "pm_runtime_use_autosuspend(",
            "pm_runtime_set_autosuspend_delay(",
            "pm_runtime_idle(",
            "pm_runtime_mark_last_busy(",
            "pm_runtime_put_noidle(",
        ];
        const ALLOWED: [(&str, &str, usize); 3] = [
            (
                "kernel-open/nvidia/pci_adapter.c",
                "pm_runtime_put_noidle(",
                2,
            ),
            (
                "kernel-open/nvidia/platform_driver.c",
                "pm_runtime_put_sync(",
                2,
            ),
            (
                // Function-1 sibling HDA audio controller (PCI_CLASS_MULTIMEDIA_HD_AUDIO),
                // never the GPU PCI function, balancing pm_runtime_resume_and_get around ELD writes.
                "kernel-open/nvidia-modeset/nvidia_rs_modeset.c",
                "pm_runtime_put_autosuspend(",
                1,
            ),
        ];
        fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path, out);
                } else if matches!(
                    path.extension().and_then(|e| e.to_str()),
                    Some("c" | "h" | "rs")
                ) {
                    out.push(path);
                }
            }
        }
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut files = Vec::new();
        walk(&root.join("kernel-open"), &mut files);
        walk(&root.join("src/nvidia/kernel"), &mut files);
        assert!(files.len() >= 120, "scanned only {} files", files.len());
        let mut seen = 0;
        for path in &files {
            let rel = path
                .strip_prefix(&root)
                .unwrap()
                .to_str()
                .unwrap()
                .replace('\\', "/");
            let bytes = std::fs::read(path).unwrap();
            let text = std::string::String::from_utf8_lossy(&bytes);
            for call in CALLS {
                let n = text.matches(call).count();
                let allowed = ALLOWED
                    .iter()
                    .find(|(f, c, _)| *f == rel && *c == call)
                    .map_or(0, |a| a.2);
                assert_eq!(n, allowed, "{rel} calls {call} {n} times");
                if allowed != 0 {
                    seen += 1;
                }
            }
        }
        assert_eq!(seen, ALLOWED.len());
        let adapter = include_str!("../../../../kernel-open/nvidia/pci_adapter.c");
        let platform = include_str!("../../../../kernel-open/nvidia/platform_driver.c");
        assert!(platform.contains("pm_runtime_resume_and_get(dev)"));
        assert!(platform.contains("if (g->pm_active) {\n        pm_runtime_put_sync(dev);"));
        let power = glue_fn(adapter, "int nv_rs_pci_power_get(");
        assert!(power.contains("pm_runtime_put_noidle(dev);"));
        let put = glue_fn(adapter, "void nv_rs_pci_power_put(");
        assert!(put.contains("pm_runtime_put_noidle(&p->pdev->dev);"));
        let modeset = include_str!("../../../../kernel-open/nvidia-modeset/nvidia_rs_modeset.c");
        let eld = glue_fn(modeset, "static u32 kms_set_eld_audio_caps_gsp(");
        assert!(eld.contains("pm_runtime_resume_and_get(&hda_pdev->dev)"));
        assert!(eld.contains("pm_runtime_put_autosuspend(&hda_pdev->dev)"));
    }

    /// The poll itself drains. A drain only above `poll_sleep` does not count.
    #[test]
    fn wait_seq_drains_msgq_inside_the_poll() {
        let src = include_str!("../../kernel/ga10x_scrub.rs");
        let body = src.split_once("fn wait_seq(").unwrap().1;
        let after_poll = body.split_once("poll_sleep").unwrap().1;
        let poll_closure = after_poll.split_once("}) {").unwrap().0;
        assert!(poll_closure.contains("drain_gsp_msgq"));
    }

    /// A missing semaphore read is `None`, not seq 0. The next method's doc is not part of this one.
    #[test]
    fn video_scrub_sample_default_is_not_zero() {
        let src = include_str!("../rmapi/channel.rs");
        let body = src.split_once("fn video_scrub_sample").unwrap().1;
        let method = body.split_once("\n    ///").unwrap().0;
        assert!(method.contains("None"));
        assert!(!method.contains("video_scrub_done"));
        assert!(!method.contains("Some(0)"));
    }

    /// Modeset `Fallback` frames are zeroed before they can be mapped.
    #[test]
    fn modeset_fallback_frames_are_zeroed() {
        let src = include_str!("../../kernel/rmapi_node.rs");
        let alloc = src.split_once("fn modeset_vram_alloc(").unwrap().1;
        let alloc = alloc.split_once("fn modeset_vram_free(").unwrap().0;
        let fallback = alloc.split_once("ScrubGrant::Fallback(video)").unwrap().1;
        let fallback = fallback.split_once("Err(").unwrap().0;
        assert!(fallback.contains("zero_granted_video"));
        assert!(fallback.contains(".is_err()"));
        assert!(fallback.contains("free_scatter_id(video.scatter_id)"));
        assert!(fallback.contains("return -12; // -ENOMEM"));
        let zero_pos = alloc.find("zero_granted_video").unwrap();
        let insert_pos = alloc
            .find(".insert(nv_rs_core::rmapi::memory::Object")
            .unwrap();
        assert!(
            zero_pos < insert_pos,
            "zero_granted_video must run before publishing the modeset allocation"
        );
        let channel = include_str!("../rmapi/channel.rs");
        let zero = channel.split_once("pub fn zero_granted_video").unwrap().1;
        let zero = zero.split_once("\n}\n").unwrap().0;
        assert!(zero.contains("scrub_video_memory_for_kind"));
    }

    /// A modeset free must not scrub a scanout a dup or an export pin still holds.
    #[test]
    fn modeset_free_releases_only_unreferenced_video() {
        let src = include_str!("../../kernel/rmapi_node.rs");
        let free = src.split_once("fn modeset_vram_free(").unwrap().1;
        let free = free.split_once("\n}\n").unwrap().0;
        assert!(free.contains("channel::release_video_if_unreferenced("));
        assert!(!free.contains("release_video_final"));
    }

    #[test]
    fn disp_low_engine_idx_resolves_r580_and_gmcapi_r620() {
        assert_eq!(MC_ENGINE_IDX_DISP, 0x02);
        assert_eq!(MC_ENGINE_IDX_DISP_LOW_580, 0xb1);
        assert_eq!(MC_ENGINE_IDX_DISP_LOW_GMC, 0xb5);
        assert_eq!(mc_engine_idx_disp_low(false), 177);
        assert_eq!(mc_engine_idx_disp_low(true), 181);

        let build_table = |entries: &[(u16, u32, u32)]| {
            let mut buf = vec![0u8; 0x840];
            wr32(&mut buf, 0, entries.len() as u32).unwrap();
            for (i, &(idx, stall, nonstall)) in entries.iter().enumerate() {
                let r = 4 + 16 * i;
                wr16(&mut buf, r, idx).unwrap();
                wr32(&mut buf, r + 8, stall).unwrap();
                wr32(&mut buf, r + 12, nonstall).unwrap();
            }
            buf
        };

        // R580 Ada/Hopper+: prefers MC_ENGINE_IDX_DISP_LOW (0xb1) over MC_ENGINE_IDX_DISP (0x02),
        // and ignores 0xb5 (out of range on R580).
        let t_580 = build_table(&[
            (0x02, 0x40, u32::MAX),
            (0xb1, 0x9a, u32::MAX),
            (0xb5, 0x77, u32::MAX),
        ]);
        assert_eq!(resolve_disp_stall_vector(&t_580, false), 0x9a);

        // GMCAPI / R620 Ada (AD102): prefers MC_ENGINE_IDX_DISP_LOW (0xb5) and does NOT mistake
        // 0xb1 (MC_ENGINE_IDX_GSPLITE2 in 620.73.04 engine_idx.h:163) for DISP_LOW.
        let t_620 = build_table(&[
            (0x02, 0x40, u32::MAX),
            (0xb1, 0x88, u32::MAX),
            (0xb5, 0x9a, u32::MAX),
        ]);
        assert_eq!(resolve_disp_stall_vector(&t_620, true), 0x9a);

        // GMCAPI / R620 without DISP_LOW (e.g. Ampere with GSPLITE2 present at 0xb1): falls back
        // to MC_ENGINE_IDX_DISP (0x02) rather than picking GSPLITE2's vector.
        let t_620_ampere = build_table(&[(0x02, 0x40, u32::MAX), (0xb1, 0x88, u32::MAX)]);
        assert_eq!(resolve_disp_stall_vector(&t_620_ampere, true), 0x40);

        // R580 Turing/Ampere without DISP_LOW: falls back to 0x02; invalid vectors ignored.
        let t_580_ampere = build_table(&[(0x02, 0x40, u32::MAX), (0xb1, 32 * 64, u32::MAX)]);
        assert_eq!(resolve_disp_stall_vector(&t_580_ampere, false), 0x40);

        // Empty / truncated tables return u32::MAX cleanly.
        assert_eq!(resolve_disp_stall_vector(&[], false), u32::MAX);
        assert_eq!(resolve_disp_stall_vector(&[1, 0, 0, 0], true), u32::MAX);

        // 0x2080_0a5c parameter size: 0x840 (2,112 B) on R580 & 615.71.09,
        // 0x850 (2,128 B) on 620.85.02 & 621.73.03 (ctrl2080internal.h:1497).
        assert_eq!(intr_kernel_table_param_size(false), 0x840);
        struct ResetProfile;
        impl Drop for ResetProfile {
            fn drop(&mut self) {
                crate::profile::set_thread_override(None);
            }
        }
        let _reset = ResetProfile;
        for profile in crate::profile::PROFILES {
            crate::profile::set_thread_override(Some(Some(profile)));
            let expected = if profile.version.starts_with("615.") {
                0x840
            } else {
                0x850
            };
            let table_sz = intr_kernel_table_param_size(true);
            assert_eq!(table_sz, expected, "profile {}", profile.version);
            assert_eq!(
                crate::rmapi::server::control_info_in(
                    crate::rmapi::abi::Abi::Gmc,
                    CMD_INTERNAL_INTR_GET_KERNEL_TABLE,
                )
                .unwrap()
                .param_size as usize,
                table_sz,
                "profile {}",
                profile.version
            );
            // Prefix (`tableLen` + `table[128]`) resolves identically in both 0x840 and 0x850 buffers.
            let mut sized = vec![0u8; table_sz];
            wr32(&mut sized, 0, 2).unwrap();
            wr16(&mut sized, 4, 0x02).unwrap();
            wr32(&mut sized, 12, 0x40).unwrap();
            wr16(&mut sized, 20, 0xb5).unwrap();
            wr32(&mut sized, 28, 0x9a).unwrap();
            assert_eq!(resolve_disp_stall_vector(&sized, true), 0x9a);
        }
        drop(_reset);

        // Kernel IRQ setup must size 0x2080_0a5c and route SLOT_DISP through these helpers.
        let events_src = include_str!("../../kernel/ga10x_events.rs");
        assert!(events_src.contains("fw::intr_kernel_table_param_size("));
        assert!(events_src.contains("fw::resolve_disp_stall_vector("));
    }

    #[test]
    fn walk_4k_names_the_level_a_lookup_stops_at() {
        let va = 0x1_200a_0000u64;
        let pte_at = 0x4000 + ((va >> 12) & 0x1ff) * 8;
        let dirs = [0x8u64, 0x10, 0x18];
        // in this fake a directory entry is `child << 4 | 1`
        let child = |e: u64| if e & 1 != 0 { Some(e >> 4) } else { None };
        let full = [
            (0x1008, 0x2000 << 4 | 1),
            (0x2010, 0x3000 << 4 | 1),
            (0x3018, 0x4000 << 4 | 1),
            (0x3010, 0x77),
            (pte_at, 0xabcd),
        ];
        let rd = |m: &[(u64, u64)], a: u64| m.iter().find(|e| e.0 == a).map_or(0, |e| e.1);
        assert_eq!(
            walk_4k(&dirs, 0x1000, va, |a| rd(&full, a), child),
            (3, 0xabcd, 0)
        );
        // the small half of the last directory is empty: its big half (8 bytes before) comes back
        let no_small = [full[0], full[1], full[3]];
        assert_eq!(
            walk_4k(&dirs, 0x1000, va, |a| rd(&no_small, a), child),
            (2, 0, 0x77)
        );
        // nothing under the root
        assert_eq!(
            walk_4k(&dirs, 0x5000, va, |a| rd(&full, a), child),
            (0, 0, 0)
        );
    }

    /// Video memory as 8-byte words; tables come from 0x10_0000 up, `room` of them.
    struct FakeVram {
        words: std::collections::BTreeMap<u64, u64>,
        next: u64,
        room: u32,
    }

    impl V3Tables for FakeVram {
        fn rd64(&self, pa: u64) -> u64 {
            self.words.get(&pa).copied().unwrap_or(0)
        }
        fn wr64(&mut self, pa: u64, v: u64) {
            self.words.insert(pa, v);
        }
        fn alloc_table(&mut self) -> Option<u64> {
            self.room = self.room.checked_sub(1)?;
            self.next += 0x1000;
            Some(self.next)
        }
    }

    #[test]
    fn v3_set_4k_maps_the_whole_range_where_the_v3_walk_reads_it() {
        use crate::uvm::mmu_v3;
        let pde = |pa| mmu_v3::make_single_pde(Some((pa, true)), false);
        // a kernel space as `vas_server_pdes` builds it: PD4[0] -> PD3[0] -> PD2[0] -> PD1[8] -> GSP-RM's PD0
        let (root, pd3, pd2, pd1, gsp_pd0) =
            (0x1000u64, 0x2000u64, 0x3000u64, 0x4000u64, 0x5000u64);
        let mut f = FakeVram {
            words: Default::default(),
            next: 0x10_0000,
            room: 64,
        };
        for (a, v) in [(root, pd3), (pd3, pd2), (pd2, pd1), (pd1 + 8 * 8, gsp_pd0)] {
            f.wr64(a, pde(v));
        }
        // HW-CODEC5: hMem 0x80000012 at 0x120080000, 0x30000 bytes; the GPFIFO at 0x1200a0000
        let (va, n) = (0x1_2008_0000u64, 0x30u64);
        let pte = |i: u64| v3_range_pte(0x7000_0000 + (i << 12), true, 0, false, true);
        assert_eq!(
            pte(0),
            0x7000_0000 | 0x8d,
            "sysmem: coherent, uncached, access counters off"
        );
        assert_eq!(v3_range_pte(0x4000, false, 6, false, false), 0x4681);
        assert_eq!(v3_range_pte(0x4000, false, 6, true, true), 0x4000 | 0x6e9);
        // Cacheable sysmem (`volatile == false`) must clear bit 3 (PCF uncached).
        assert_eq!(v3_range_pte(0x4000, true, 0, false, false), 0x4085);
        assert_eq!(v3_range_pte(0x4000, true, 0, false, true), 0x408d);
        v3_set_4k(&mut f, root, va, n, true, |i, _| pte(i)).unwrap();
        let walk = |f: &FakeVram, va: u64| {
            walk_4k(&v3_dirs(va), root, va, |a| f.rd64(a), mmu_v3::pde_child)
        };
        for i in [0, 0x20, n - 1] {
            assert_eq!(walk(&f, va + (i << 12)), (5, pte(i), 0), "page {i:#x}");
        }
        assert_eq!(walk(&f, va + (n << 12)).1, 0, "past the end");
        assert_eq!(walk(&f, va - 0x1000).1, 0, "before the start");
        assert_eq!(f.rd64(pd1 + 8 * 8), pde(gsp_pd0), "GSP-RM's PD0 stays");
        assert_eq!(f.rd64(pd1 + 9 * 8) & mmu_v3::PDE_ADDRESS, 0x10_1000);

        // across a 2 MiB boundary inside one PD0, then across a 512 MiB one
        let mid = 0x1_201f_e000u64;
        let far = 0x1_3fff_e000u64;
        for at in [mid, far] {
            v3_set_4k(&mut f, root, at, 4, true, |i, _| pte(i)).unwrap();
            for i in 0..4 {
                assert_eq!(walk(&f, at + (i << 12)), (5, pte(i), 0), "{at:#x} page {i}");
            }
        }
        let every_field = 1 << 56 | 3 << 47 | 5 << 38 | 7 << 29 | 9 << 21 | 0x1f_f000;
        assert_eq!(v3_dirs(every_field), [8, 3 * 8, 5 * 8, 7 * 8, 9 * 16 + 8]);

        // unmap: entries cleared, nothing made where nothing is mapped
        v3_set_4k(&mut f, root, va, n, false, |_, _| 0).unwrap();
        assert_eq!(walk(&f, va + 0x2_0000), (5, 0, 0));
        let used = f.next;
        v3_set_4k(&mut f, root, 0x2_0000_0000, 4, false, |_, _| 0).unwrap();
        assert_eq!(f.next, used);

        // sparse fill keeps mapped pages
        v3_set_4k(&mut f, root, far, 2, false, |_, _| 0).unwrap();
        v3_set_4k(&mut f, root, far, 1, true, |_, _| 0x1234_5001).unwrap();
        v3_set_4k(
            &mut f,
            root,
            far,
            2,
            true,
            |_, old| if old == 0 { 8 } else { old },
        )
        .unwrap();
        assert_eq!(walk(&f, far).1, 0x1234_5001);
        assert_eq!(walk(&f, far + 0x1000).1, 8);

        // a leaf PTE above the page table is kept, and so are the pages set before it
        let leaf_va = 0x1_4000_0000u64;
        f.wr64(pd1 + 10 * 8, 0x8000_0001);
        assert_eq!(
            v3_set_4k(&mut f, root, leaf_va - 0x2000, 4, true, |i, _| pte(i)),
            Err(2)
        );
        assert_eq!(f.rd64(pd1 + 10 * 8), 0x8000_0001);
        assert_eq!(walk(&f, leaf_va - 0x1000).1, pte(1));

        // out of tables: the pages set so far
        f.room = 0;
        assert_eq!(
            v3_set_4k(&mut f, root, 0x1_6000_0000, 1, true, |i, _| pte(i)),
            Err(0)
        );
    }

    #[test]
    fn v3_sparsify_uses_directory_entries_and_splits_on_map_and_unsparsify() {
        use crate::uvm::mmu_v3;
        let root = 0x1000u64;
        let mut f = FakeVram {
            words: Default::default(),
            next: 0x10_0000,
            room: 16,
        };
        let sparse_pde = mmu_v3::make_sparse_single_pde(false);
        let sparse_pte = mmu_v3::make_sparse_pte();
        assert_eq!(sparse_pde, 0x18);
        assert!(mmu_v3::is_sparse_single_pde(sparse_pde));
        assert!(!mmu_v3::is_sparse_single_pde(0));

        // 1 GiB aligned sparse reservation (2 * 512 MiB PD1 entries) allocates only PD3+PD2+PD1 = 3 tables.
        let base = 0x20_0000_0000u64; // 128 GiB, 512 MiB aligned
        let one_gib_pages = 1u64 << 18;
        v3_sparsify(&mut f, root, base, one_gib_pages).unwrap();
        assert_eq!(
            (f.next - 0x10_0000) / 0x1000,
            3,
            "1 GiB sparse reservation must only allocate PD3+PD2+PD1"
        );
        let pd1 = mmu_v3::pde_child(
            f.rd64(mmu_v3::pde_child(f.rd64(mmu_v3::pde_child(f.rd64(root)).unwrap())).unwrap()),
        )
        .unwrap();
        assert_eq!(f.rd64(pd1 + v3_dirs(base)[3]), sparse_pde);
        assert_eq!(f.rd64(pd1 + v3_dirs(base + 0x2000_0000)[3]), sparse_pde);

        // Mapping 2 pages inside the first 512 MiB splits PD1 -> PD0 -> PT while keeping siblings sparse.
        let target = base + 0x40_3000;
        let mapped = v3_range_pte(0x8000_0000, false, 6, false, false);
        v3_set_4k(&mut f, root, target, 2, true, |i, _| mapped + (i << 12)).unwrap();
        let walk = |f: &FakeVram, va: u64| {
            walk_4k(&v3_dirs(va), root, va, |a| f.rd64(a), mmu_v3::pde_child)
        };
        assert_eq!(walk(&f, target), (5, mapped, 0));
        assert_eq!(walk(&f, target + 0x1000), (5, mapped + 0x1000, 0));
        assert_eq!(walk(&f, target - 0x1000), (5, sparse_pte, 0));
        assert_eq!(walk(&f, target + 0x2000), (5, sparse_pte, 0));
        // Second 512 MiB slot is still a single sparse PD1 entry.
        assert_eq!(f.rd64(pd1 + v3_dirs(base + 0x2000_0000)[3]), sparse_pde);

        // Partial unsparsify of 1 page in the second 512 MiB splits PD1 -> PD0 -> PT, zeroing only that page.
        let partial = base + 0x2000_0000 + 0x5000;
        v3_unsparsify(&mut f, root, partial, 1).unwrap();
        assert_eq!(walk(&f, partial), (5, 0, 0));
        assert_eq!(walk(&f, partial + 0x1000), (5, sparse_pte, 0));
        assert_eq!(walk(&f, partial - 0x1000), (5, sparse_pte, 0));

        // Full unsparsify clears the entire 1 GiB back to invalid without failing.
        v3_unsparsify(&mut f, root, base, one_gib_pages).unwrap();
        assert_eq!(walk(&f, target), (5, 0, 0));
        assert_eq!(walk(&f, target - 0x1000), (5, 0, 0));
        assert_eq!(walk(&f, partial + 0x1000), (5, 0, 0));
    }

    #[test]
    fn nva06f_error_notifier_and_context_id_match_openrm() {
        // Export table sizes & CPU-side (non-ROUTE_TO_PHYSICAL) flags in both 580 and GMC ABIs
        // (`RMCTRL_FLAGS_ROUTE_TO_PHYSICAL = 0x40` in stock 580/620 `control.h`).
        const ROUTE_TO_PHYSICAL: u32 = 0x40;
        for abi in [crate::rmapi::abi::Abi::R580, crate::rmapi::abi::Abi::Gmc] {
            let get_cid =
                crate::rmapi::server::control_info_in(abi, CMD_CHANNEL_GET_CONTEXT_ID).unwrap();
            assert_eq!(get_cid.param_size, 4);
            assert_eq!(get_cid.flags & ROUTE_TO_PHYSICAL, 0);

            let set_err =
                crate::rmapi::server::control_info_in(abi, CMD_CHANNEL_SET_ERROR_NOTIFIER).unwrap();
            assert_eq!(set_err.param_size, 1);
            assert_eq!(set_err.flags & ROUTE_TO_PHYSICAL, 0);
        }

        // `notifyFillNvNotification` places TimeHi in nanoseconds[0] (+0) and TimeLo in
        // nanoseconds[1] (+4), then info32 (+8), info16 (+12), status (+14).
        let rec = error_notifier_record(0x0123_4567_89ab_cdef, 0x0009);
        assert_eq!(rd32(&rec, 0).unwrap(), 0x0123_4567);
        assert_eq!(rd32(&rec, 4).unwrap(), 0x89ab_cdef);
        assert_eq!(rd32(&rec, 8).unwrap(), ROBUST_CHANNEL_GR_EXCEPTION);
        assert_eq!(rd16(&rec, 12).unwrap(), 0x0009);
        assert_eq!(rd16(&rec, 14).unwrap(), ERROR_NOTIFIER_STATUS);

        // Confirm `gsp_route` handles both controls host-side and `ga10x_objects` provides
        // `set_error_notifier` with write-status propagation and host-retired channel gating.
        let route = include_str!("../../kernel/gsp_route.rs");
        assert!(route.contains("fw::CMD_CHANNEL_GET_CONTEXT_ID"));
        assert!(route.contains("fw::CMD_CHANNEL_SET_ERROR_NOTIFIER"));
        assert!(route.contains("objs::retire_channels_host("));
        let objs = include_str!("../../kernel/ga10x_objects.rs");
        assert!(objs.contains("pub(crate) fn set_error_notifier("));
        assert!(objs.contains("pub(crate) fn retire_channels_host("));
        assert!(objs.contains("fn write_notifier_slot("));
    }

    #[test]
    fn write_vram_notification_ordered_preserves_info16_before_status_at_every_alignment() {
        assert_eq!(notifier_prefix_tail(0), (12, 4));
        assert_eq!(notifier_prefix_tail(51), (14, 2));

        let rec = error_notifier_record(0x1122_3344_5566_7788, 0x0009);
        for off in [0u64, 1, 2, 3, 4, 51] {
            let vram = std::cell::RefCell::new([0xaau8; 96]);
            let mut writes: std::vec::Vec<(u64, u32, [u8; 2], [u8; 2])> = std::vec::Vec::new();
            let ops = std::cell::RefCell::new(std::vec::Vec::<(bool, u64)>::new());
            let base = 16 + off;
            write_vram_notification_ordered::<i32>(
                |addr| {
                    assert_eq!(addr & 3, 0, "rd32 must be 4-byte aligned");
                    ops.borrow_mut().push((false, addr));
                    let i = addr as usize;
                    let b = vram.borrow();
                    Ok(u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]))
                },
                |addr, word| {
                    assert_eq!(addr & 3, 0, "wr32 must be 4-byte aligned");
                    ops.borrow_mut().push((true, addr));
                    let i = addr as usize;
                    let mut v = vram.borrow_mut();
                    v[i..i + 4].copy_from_slice(&word.to_le_bytes());
                    let b = base as usize;
                    let info16 = [v[b + 12], v[b + 13]];
                    let status = [v[b + 14], v[b + 15]];
                    writes.push((addr, word, info16, status));
                    Ok(())
                },
                base,
                &rec,
            )
            .unwrap();

            let vram = vram.into_inner();
            let b = base as usize;
            // Exact record written and every neighboring sentinel byte untouched.
            assert_eq!(&vram[b..b + NV_NOTIFICATION_BYTES], &rec);
            assert!(vram[..b].iter().all(|&x| x == 0xaa));
            assert!(vram[b + NV_NOTIFICATION_BYTES..].iter().all(|&x| x == 0xaa));

            // Before `status` moves off the sentinel `[0xaa, 0xaa]`, `info16` must already equal `rec[12..14]`.
            let first_status_change = writes
                .iter()
                .position(|(_, _, _, status)| *status != [0xaa, 0xaa])
                .expect("status must be written");
            assert_eq!(writes[first_status_change].2, [rec[12], rec[13]]);

            // The final operation must be a same-device readback of the final written word to drain posted PCI writes.
            let ops = ops.into_inner();
            let last_written_word = writes.last().unwrap().0;
            assert_eq!(ops.last(), Some(&(false, last_written_word)));
        }

        // Write and readback failures must propagate immediately without continuing writes.
        let mut wr_calls = 0usize;
        let err = write_vram_notification_ordered::<i32>(
            |_| Ok(0),
            |_, _| {
                wr_calls += 1;
                if wr_calls == 2 {
                    Err(-19)
                } else {
                    Ok(())
                }
            },
            16,
            &rec,
        );
        assert_eq!(err, Err(-19));
        assert_eq!(wr_calls, 2);

        let mut rd_calls = 0usize;
        let err = write_vram_notification_ordered::<i32>(
            |_| {
                rd_calls += 1;
                Err(-19)
            },
            |_, _| Ok(()),
            16,
            &rec,
        );
        assert_eq!(err, Err(-19));
        assert_eq!(
            rd_calls, 1,
            "readback failure after aligned writes must propagate"
        );
    }
}
