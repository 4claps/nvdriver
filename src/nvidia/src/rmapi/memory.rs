//! Memory objects of the RM API: `NV01_MEMORY_LOCAL_USER` (0x40, video memory),
//! `NV01_MEMORY_SYSTEM` (0x3e), `NV50_MEMORY_VIRTUAL` (0x50a0) and
//! `NV01_MEMORY_SYSTEM_OS_DESCRIPTOR` (0x71), with the CPU-mapping escapes.
//!
//! CPU-side state only. Every rule was observed by executing the original (580.178.04) on a
//! GV100 object that carries the original's own framebuffer heap and physical memory
//! allocator (`tools/check_rmapi_memory_binary.py`, record
//! `target/rmapi/original-rmapi-memory.txt`, replayed without a mask by
//! `rmapi::memory_tests`); the structure follows the matching public source
//! (`video_mem.c`, `system_mem.c`, `virtual_mem.c`, `standard_mem.c`, `mem_mgr_gm107.c`,
//! `phys_mem_allocator`, `eheap_old.c`, `osapi.c`), distilled in
//! `analysis/closed-driver-580/rmapi-memory-constructor-spec.md`.
//!
//! | original | here |
//! |---|---|
//! | `stdmemValidateParams` | [`validate`] |
//! | `memmgrDeterminePageSize` (`_nv043861rm`) for a client request | [`page_size`] |
//! | `memmgrAllocDetermineAlignment_GM107` (`_nv043790rm`) | [`alignment`] |
//! | `vidmemConstruct` `_nv060578rm` -> `pmaAllocatePages` `_nv051433rm` | [`video`], [`first_fit`] |
//! | `sysmemConstruct` `_nv058782rm` | [`system`] |
//! | `virtmemConstruct` `_nv060585rm` -> `gvaspaceAlloc` -> `eheapAlloc` | [`virtual_memory`], [`heap_fit`] |
//! | `RmAllocOsDescriptor` (escape 0x27, class 0x71) | [`os_descriptor`] |
//! | `memMap`, `rm_create_mmap_context` `_nv054155rm` | [`map_rules`], [`Mapping`] |
//!
//! Where the original reaches the operating system or the GPU, this module stops at
//! [`OsMemory`]. What is not established is answered NOT_SUPPORTED and listed in the
//! implementation notes (section 10): explicitly non-contiguous video memory and the
//! non-contiguous fallback, CPU mappings of video memory (BAR1), requests with compression
//! or depth attributes.
use super::mem_mapper::ObjectIdentities;
use crate::gpu::gv100_ce_scrub::scrub_seq_reached;
use crate::rmapi::slab::{DefaultAlloc, DynVec, HandleIndex, RmAlloc, Slab};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

pub const CLASS_VIDEO: u32 = 0x40;
pub const CLASS_LOCAL_PRIVILEGED: u32 = 0x3f;
pub const CLASS_SYSTEM: u32 = 0x3e;
pub const CLASS_VIRTUAL: u32 = 0x50a0;
pub const CLASS_OS_DESCRIPTOR: u32 = 0x71;
/// 0xc361 `VOLTA_USERMODE_A` (`_nv059710rm`): a 64 KiB write-only BAR0 doorbell region.
///
/// The base is a property of the GPU, not of the class: `0x81_0000` when the GPU is not
/// GSP-RM, `0xbb_0000` (`NV_VIRTUAL_FUNCTION` + 0x30000) when it is (Turing-Blackwell).
/// `0xc361`, `0xc461`, `0xc561` and `0xc661` all take the same base on a given part, so
/// the class id does not select the window; `gpu.rs`'s `memory::CLASS_USERMODE` arm
/// registers it and is the authority over this comment.
///
/// The in-window address, access width and value semantics are not documented here.
pub const CLASS_USERMODE: u32 = 0xc361;
/// 0xc461 `TURING_USERMODE_A` / 0xc661 `HOPPER_USERMODE_A`: BAR0+0xbb0000 (64 KiB).
pub const CLASS_TURING_USERMODE: u32 = 0xc461;
pub const CLASS_HOPPER_USERMODE: u32 = 0xc661;
/// 0x90e6 `GF100_SUBDEVICE_MASTER`: BAR0+0 (4 KiB read-only PMC page; `_nv029257rm`).
pub const CLASS_SUBDEVICE_MASTER: u32 = 0x90e6;
/// 0xde `RM_USER_SHARED_DATA`: shared-data sysmem page (`gpushareddataConstruct_IMPL`).
pub const CLASS_USER_SHARED_DATA: u32 = 0xde;
/// `NV_MEMORY_ALLOCATION_PARAMS`.
pub const PARAMS: usize = 128;
/// `NV_OS_DESC_MEMORY_ALLOCATION_PARAMS`.
pub const OS_DESCRIPTOR_PARAMS: usize = 40;
/// 0xd01 `NV0000_CTRL_CMD_CLIENT_GET_ADDR_SPACE_TYPE` (12 bytes: handle, flags, type).
pub const CMD_ADDR_SPACE_TYPE: u32 = 0xd01;
/// 0x90e60101 `NV90E6_CTRL_CMD_MASTER_GET_ERROR_INTR_OFFSET_MASK` (16 bytes; `_nv029304rm`).
pub const CMD_MASTER_ERROR_INTR: u32 = 0x90e6_0101;
pub const CMD_P2P_REGISTER_VIDMEM: u32 = 0x503c_0104;
pub const CMD_P2P_UNREGISTER_VIDMEM: u32 = 0x503c_0105;
/// 0x410110 `NV0041_CTRL_CMD_GET_SURFACE_INFO` (16 bytes + nested list; `_nv043653rm`).
pub const CMD_MEM_SURFACE_INFO: u32 = 0x0041_0110;
/// 0x410118 `NV0041_CTRL_CMD_GET_MEM_PAGE_SIZE` (8 bytes; `_nv043651rm`).
pub const CMD_MEM_PAGE_SIZE: u32 = 0x0041_0118;
pub const ADDR_SPACE_SYSMEM: u32 = 1;
pub const ADDR_SPACE_FBMEM: u32 = 2;
pub const ADDR_SPACE_REGMEM: u32 = 3;

pub const FLAG_GROWS_DOWN: u32 = 0x4;
pub const FLAG_HOST_PAGE: u32 = 0x8;
pub const FLAG_FIXED: u32 = 0x10;
pub const FLAG_ALIGNMENT_HINT: u32 = 0x80;
pub const FLAG_ALIGNMENT_FORCE: u32 = 0x100;
pub const FLAG_LAZY: u32 = 0x400;
pub const FLAG_REVERSE: u32 = 0x800;
pub const FLAG_MAP_NOT_REQUIRED: u32 = 0x8000;
pub const FLAG_USE_BEGIN_END: u32 = 0x2_0000;
pub const FLAG_TURBO_CIPHER: u32 = 0x4_0000;
pub const FLAG_VIRTUAL: u32 = 0x8_0000;
pub const FLAG_EXTERNALLY_MANAGED: u32 = 0x40_0000;
pub const FLAG_PROTECTED: u32 = 0x100_0000;
pub const FLAG_MAXIMIZE: u32 = 0x200_0000;
pub const FLAG_SPARSE: u32 = 0x400_0000;
pub const FLAG_KERNEL_PRIVILEGED: u32 = 0x800_0000;
pub const FLAG_PREFER_SYSMEM_PTES: u32 = 0x2000_0000;
pub const FLAG_WPR1: u32 = 0x4000_0000;
pub const FLAG_WPR2: u32 = 0x8000_0000;
/// Flags only a virtual allocation may carry (`NVOS32_ALLOC_FLAGS_VIRTUAL_ONLY` without the
/// two bits the prologue has already dealt with).
const VIRTUAL_ONLY: u32 =
    FLAG_LAZY | FLAG_EXTERNALLY_MANAGED | FLAG_SPARSE | FLAG_PREFER_SYSMEM_PTES;

pub const PAGE_4K: u64 = 0x1000;
pub const PAGE_64K: u64 = 0x1_0000;
pub const PAGE_2M: u64 = 0x20_0000;
const GIB4: u64 = 1 << 32;
/// Frame size of the physical memory allocator.
pub const FRAME: u64 = PAGE_64K;

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}
fn quad(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}
fn put(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
fn put_quad(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

/// The fields of `NV_MEMORY_ALLOCATION_PARAMS` the constructors read or write. The other
/// fields (width, height, pitch, ctagOffset, tag, numaNode) stay as sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    pub owner: u32,
    pub kind: u32,
    pub flags: u32,
    pub attr: u32,
    pub attr2: u32,
    pub format: u32,
    pub compression: u32,
    pub zcull: u32,
    pub range_lo: u64,
    pub range_hi: u64,
    pub size: u64,
    pub alignment: u64,
    pub offset: u64,
    pub limit: u64,
    pub address: u64,
    pub space: u32,
    pub internal: u32,
}

impl Params {
    pub fn read(block: &[u8]) -> Self {
        Self {
            owner: word(block, 0),
            kind: word(block, 4),
            flags: word(block, 8),
            attr: word(block, 24),
            attr2: word(block, 28),
            format: word(block, 32),
            compression: word(block, 36),
            zcull: word(block, 40),
            range_lo: quad(block, 48),
            range_hi: quad(block, 56),
            size: quad(block, 64),
            alignment: quad(block, 72),
            offset: quad(block, 80),
            limit: quad(block, 88),
            address: quad(block, 96),
            space: word(block, 108),
            internal: word(block, 112),
        }
    }
    pub fn write(&self, block: &mut [u8]) {
        put(block, 8, self.flags);
        put(block, 24, self.attr);
        put(block, 28, self.attr2);
        put(block, 32, self.format);
        put(block, 36, self.compression);
        put(block, 40, self.zcull);
        put_quad(block, 48, self.range_lo);
        put_quad(block, 56, self.range_hi);
        put_quad(block, 64, self.size);
        put_quad(block, 72, self.alignment);
        put_quad(block, 80, self.offset);
        put_quad(block, 88, self.limit);
        put_quad(block, 96, self.address);
    }
    fn page_attr(&self) -> u32 {
        self.attr >> 23 & 3
    }
    fn location(&self) -> u32 {
        self.attr >> 25 & 3
    }
    fn physicality(&self) -> u32 {
        self.attr >> 27 & 3
    }
    pub fn coherency(&self) -> u32 {
        self.attr >> 29
    }
    fn set_physicality(&mut self, value: u32) {
        self.attr = self.attr & !(3 << 27) | value << 27;
    }
    fn set_location(&mut self, value: u32) {
        self.attr = self.attr & !(3 << 25) | value << 25;
    }
}

/// `stdmemValidateParams` for a caller below kernel privilege. The edits it makes before a
/// failing check stay in the block the caller gets back.
pub fn validate(params: &mut Params) -> Result<(), NvStatus> {
    if params.internal != 0 || params.size == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    params.flags = (params.flags | FLAG_MAP_NOT_REQUIRED) & !FLAG_MAXIMIZE;
    params.address = 0;
    if params.owner == 0
        || params.owner == u32::MAX
        || (0xdeaf_0000..=0xdeaf_0003).contains(&params.owner)
    {
        return Err(status::INVALID_OWNER);
    }
    // Page offlining off (attr2 bit 19) is for kernel callers.
    if params.attr2 & 0x8_0000 != 0 {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    // VIDEO, CURSOR and PRIMARY surfaces are isochronous.
    if matches!(params.kind, 3 | 5 | 8) {
        params.attr2 |= 0x4_0000;
    }
    if params.flags & FLAG_USE_BEGIN_END == 0 && (params.range_lo != 0 || params.range_hi != 0) {
        return Err(status::INVALID_ARGUMENT);
    }
    if params.flags & FLAG_TURBO_CIPHER != 0 && params.location() == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    // Sub-heap allocations (attr2 bit 27).
    if params.attr2 & 0x800_0000 != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    if params.flags & FLAG_SPARSE != 0 && params.flags & FLAG_VIRTUAL != 0 {
        params.flags &= !FLAG_LAZY;
    }
    Ok(())
}

/// Where the memory of a request lives, as `memmgrAllocResources` classifies it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Space {
    Framebuffer,
    System,
    Virtual,
}

/// `memmgrDeterminePageSize` for an RM API client on a GV100 (2 MiB pages supported, big
/// page 64 KiB), with its write-back into the attributes. 0 means no usable page size.
pub fn page_size(space: Space, size: u64, format: u32, attr: &mut u32, attr2: &mut u32) -> u64 {
    let _ = format;
    let page = match *attr >> 23 & 3 {
        1 => PAGE_4K,
        2 => PAGE_64K,
        3 => match *attr2 >> 20 & 3 {
            0 | 1 => PAGE_2M,
            _ => return 0,
        },
        _ => match space {
            Space::System => PAGE_4K,
            _ if size >= PAGE_2M => PAGE_2M,
            _ => PAGE_64K,
        },
    };
    let field = match page {
        PAGE_4K => 1,
        PAGE_64K => 2,
        _ => 3,
    };
    *attr = *attr & !(3 << 23) | field << 23;
    if page == PAGE_2M {
        *attr2 = *attr2 & !(3 << 20) | 1 << 20;
    }
    page
}

/// `memmgrAllocDetermineAlignment_GM107`: rounds `size` up to the page of the attributes
/// and returns the alignment of the request (`requested` is 0x1000 unless the request has
/// one of the two alignment flags). Compression is not modelled (COMPR is NONE here).
pub fn alignment(size: &mut u64, requested: u64, flags: u32, attr: u32) -> Result<u64, NvStatus> {
    let page = match attr >> 23 & 3 {
        1 => PAGE_4K,
        2 => PAGE_64K,
        3 => PAGE_2M,
        _ => return Err(status::INVALID_ARGUMENT),
    };
    // A request with compression (COMPR, attr 13:12) is aligned to the compression page
    // (64 KiB) at least.
    let page = if attr >> 12 & 3 != 0 {
        page.max(PAGE_64K)
    } else {
        page
    };
    let rounded = |size: u64| size.wrapping_add(page - 1) & !(page - 1);
    let usable = requested != 0
        && ((requested > page - 1 && requested.is_multiple_of(page))
            || (requested <= page && page % requested == 0));
    if usable {
        *size = rounded(*size);
        return Ok(requested.max(page));
    }
    if requested != 0 && flags & FLAG_ALIGNMENT_FORCE != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    *size = rounded(*size);
    Ok(page)
}

fn requested_alignment(params: &Params) -> u64 {
    if params.flags & (FLAG_ALIGNMENT_HINT | FLAG_ALIGNMENT_FORCE) != 0 {
        params.alignment
    } else {
        PAGE_4K
    }
}

/// Exact `580.196.07` `_nv043847rm` -> `_nv043846rm` (`memmgrChooseKindZ_GM200`/`GM107`,
/// shared by Maxwell, Pascal, and Volta): selects the uncompressed depth/stencil PTE kind
/// from `NVOS32_ATTR_{DEPTH,AA_SAMPLES,Z_TYPE,ZS_PACKING}`, returning `None` when invalid.
fn choose_legacy_z_kind(attr: u32) -> Option<u32> {
    const AA_ZF32_X24S8: [u32; 4] = [0xa8, 0xa7, 0xa9, 0xaa]; // .rodata+0x4c4fd10
    const AA_Z24S8_PACK6: [u32; 4] = [0x8c, 0x8b, 0x8d, 0x8e]; // .rodata+0x4c4fd20
    const AA_S8Z24_PACK4: [u32; 4] = [0x27, 0x26, 0x28, 0x29]; // .rodata+0x4c4fd30

    let depth = attr & 0x7;
    let zspacking = (attr >> 19) & 0x7;
    if zspacking == 0 && depth == 1 {
        return Some(0x2a); // NV_MMU_PTE_KIND_S8
    }
    let aa = (attr >> 4) & 0xf;
    let aa_idx = aa.checked_sub(7).filter(|&i| i <= 3).map(|i| i as usize);
    let zformat = (attr >> 18) & 1;
    let kind = if zformat == 0 {
        match zspacking {
            0 | 3 => 0x46, // NV_MMU_PTE_KIND_Z24S8
            1 => 0x11,     // NV_MMU_PTE_KIND_S8Z24
            4 => aa_idx.map_or(0x11, |i| AA_S8Z24_PACK4[i]),
            6 => aa_idx.map_or(0, |i| AA_Z24S8_PACK6[i]),
            7 => 0x01, // NV_MMU_PTE_KIND_Z16
            _ => 0,
        }
    } else {
        match zspacking {
            2 => 0x7b, // NV_MMU_PTE_KIND_ZF32
            5 => aa_idx.map_or(0xc3, |i| AA_ZF32_X24S8[i]),
            _ => 0,
        }
    };
    (kind != 0).then_some(kind)
}

/// The attribute work of `memmgrAllocResources` and `memmgrAllocHal_GM107` for a request
/// without compression: type range, LOCATION and page-size write-back, alignment, the
/// GPU-cacheable default and the ZBC preference. Returns (page size, alignment).
fn resources_for_arch(
    params: &mut Params,
    space: Space,
    turing_plus: bool,
    backing_is_system: bool,
) -> Result<(u64, u64), NvStatus> {
    // On pre-Turing (GV100), a depth surface (type 1) needs a valid depth bit-width
    // (`NVOS32_ATTR_DEPTH` in 1..=6, rejecting UNKNOWN=0 and invalid encoding 7; Z24S8 is 4).
    // On Turing+ (`memmgrChooseKindZ_TU102`), depth (1) and stencil (16) select a Turing Z/S PTE
    // kind from `NVOS32_ATTR_{DEPTH,Z_TYPE,ZS_PACKING}`.
    if params.kind > 17 || (!turing_plus && params.kind == 1 && !matches!(params.attr & 0x7, 1..=6))
    {
        return Err(status::INVALID_ARGUMENT);
    }
    match space {
        Space::Virtual => params.set_location(3),
        // PCI and ANY become PCI, or VIDMEM for what is allocated as framebuffer memory;
        // the third value (2) stays as sent.
        Space::System if matches!(params.location(), 1 | 3) => params.set_location(1),
        Space::Framebuffer if matches!(params.location(), 1 | 3) => params.set_location(0),
        _ => {}
    }
    let page = page_size(
        space,
        params.size,
        params.format,
        &mut params.attr,
        &mut params.attr2,
    );
    if page == 0 {
        return Err(status::INVALID_STATE);
    }
    let mut size = params.size;
    let align = alignment(
        &mut size,
        requested_alignment(params),
        params.flags,
        params.attr,
    )?;
    // A size that wraps when it is rounded up to the page.
    if size == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    params.size = size;
    // memmgrAllocHal_GM107. ZCULL (attr 11:10) REQUIRED and SHARED are refused.
    if params.attr >> 10 & 1 != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    if params.attr2 >> 2 & 3 == 0 {
        let cacheable = if space == Space::System { 2 } else { 1 };
        params.attr2 |= cacheable << 2;
    }
    // System memory (including FLAG_PROTECTED sysmem normalized via Space::Framebuffer)
    // cannot be compressed: REQUIRED (1) is refused.
    let compr_req = (params.attr >> 12) & 3;
    if (space == Space::System || backing_is_system) && compr_req == 1 {
        return Err(status::NOT_SUPPORTED);
    }
    // Turing+ (`memmgrAllocHal_GM107` + `memmgrChooseKind_TU102` + `kmemsysAllocComprResources_KERNEL`):
    // 1:1 physical-address CBC compression is backed by GSP-RM for non-4 KiB FB/Virtual surfaces.
    let effective_compr =
        if turing_plus && !backing_is_system && space != Space::System && compr_req != 0 {
            if page == PAGE_4K {
                if compr_req == 1 {
                    return Err(status::NOT_SUPPORTED);
                }
                0
            } else {
                compr_req
            }
        } else {
            0
        };
    // Pre-Turing (`580.196.07` `_nv043849rm` -> `_nv043847rm` -> `_nv043846rm`):
    // BLOCK_LINEAR (`(attr >> 16) & 3 == 2`) DEPTH (1) / STENCIL (16) selects a Fermi–Volta
    // Z/S PTE kind (`S8` 0x2a, `Z16` 0x01, `S8Z24` 0x11, `Z24S8` 0x46, `ZF32` 0x7b,
    // `ZF32_X24S8` 0xc3, plus AA-specific kinds); other BLOCK_LINEAR surfaces use
    // `GENERIC_16BX2` (0xfe) and pitch surfaces use `PITCH` (0).
    // Turing+ (`memmgrChooseKind_TU102` / `memmgrChooseKindZ_TU102` / `memmgrChooseKindCompressZ_TU102`)
    // selects uncompressed or compressible Z/S kinds for DEPTH (1) / STENCIL (16) and
    // GENERIC_MEMORY (0x06) / GENERIC_MEMORY_COMPRESSIBLE (0x08) / DISABLE_PLC (0x09) otherwise.
    params.format = if turing_plus && matches!(params.kind, 1 | 16) {
        let depth = params.attr & 7;
        if params.kind == 1 && depth == 0 {
            return Err(status::INVALID_ARGUMENT);
        }
        let zformat = (params.attr >> 18) & 1;
        let zspacking = (params.attr >> 19) & 7;
        if effective_compr != 0 {
            if zspacking == 0 && depth == 1 {
                0x0a // NV_MMU_PTE_KIND_S8_COMPRESSIBLE_DISABLE_PLC
            } else if zformat == 0 {
                match zspacking {
                    7 => 0x0b,     // NV_MMU_PTE_KIND_Z16_COMPRESSIBLE_DISABLE_PLC
                    1 | 4 => 0x0c, // NV_MMU_PTE_KIND_S8Z24_COMPRESSIBLE_DISABLE_PLC
                    0 | 3 => 0x0e, // NV_MMU_PTE_KIND_Z24S8_COMPRESSIBLE_DISABLE_PLC
                    _ => return Err(status::INVALID_ARGUMENT),
                }
            } else {
                match zspacking {
                    2 => 0x09, // NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC (Z32F)
                    5 => 0x0d, // NV_MMU_PTE_KIND_ZF32_X24S8_COMPRESSIBLE_DISABLE_PLC
                    _ => return Err(status::INVALID_ARGUMENT),
                }
            }
        } else if zspacking == 0 && depth == 1 {
            0x02 // NV_MMU_PTE_KIND_S8
        } else if zformat == 0 {
            match zspacking {
                7 => 0x01,     // NV_MMU_PTE_KIND_Z16
                1 | 4 => 0x03, // NV_MMU_PTE_KIND_S8Z24
                0 | 3 => 0x05, // NV_MMU_PTE_KIND_Z24S8
                _ => return Err(status::INVALID_ARGUMENT),
            }
        } else {
            match zspacking {
                2 => 0x06, // NV_MMU_PTE_KIND_GENERIC_MEMORY (Z32F)
                5 => 0x04, // NV_MMU_PTE_KIND_ZF32_X24S8
                _ => return Err(status::INVALID_ARGUMENT),
            }
        }
    } else if !turing_plus && matches!(params.kind, 1 | 16) && ((params.attr >> 16) & 3) == 2 {
        choose_legacy_z_kind(params.attr).ok_or(status::INVALID_ARGUMENT)?
    } else if turing_plus && space != Space::System && !backing_is_system {
        match effective_compr {
            0 => 0x06, // NV_MMU_PTE_KIND_GENERIC_MEMORY
            3 => 0x09, // NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC
            _ => 0x08, // NV_MMU_PTE_KIND_GENERIC_MEMORY_COMPRESSIBLE
        }
    } else if params.attr & 0x2_0000 != 0 {
        0xfe
    } else {
        0
    };
    if effective_compr != 0 && space == Space::Framebuffer {
        // kmemsysAllocComprResources_KERNEL: granted compression returns COMPR_REQUIRED (1).
        params.attr = (params.attr & !(3 << 12)) | (1 << 12);
    } else if effective_compr == 1 && space == Space::Virtual {
        // Virtual allocations reserve VA space without physical backing or CBC comptags;
        // actual compression at map time is conditional on the mapped backing
        // (`virtual_mem.c:1264-1299`), so report COMPR_ANY (2) instead of COMPR_REQUIRED (1).
        params.attr = (params.attr & !(3 << 12)) | (2 << 12);
    } else if effective_compr == 0 {
        params.attr &= !(3 << 12);
    }
    // ZBC (`memmgrAllocHal_GM107`): compressible framebuffer surfaces prefer ZBC (2),
    // all other surfaces prefer no ZBC (1), unless ZBC_SKIP_ZBCREFCOUNT (attr2 bit 17) is set.
    if params.attr2 & 0x2_0000 == 0 {
        let zbc = if space == Space::Framebuffer && is_turing_compressible_kind(params.format as u8)
        {
            2 // NVOS32_ATTR2_ZBC_PREFER_ZBC
        } else {
            1 // NVOS32_ATTR2_ZBC_PREFER_NO_ZBC
        };
        params.attr2 = (params.attr2 & !3) | zbc;
    }
    params.zcull = 0;
    let align = if params.flags & FLAG_HOST_PAGE != 0 && space == Space::Framebuffer {
        align.max(PAGE_4K)
    } else {
        align
    };
    params.alignment = align;
    Ok((page, align))
}

/// One allocated range of an address heap, inclusive.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extent {
    pub base: u64,
    pub last: u64,
}

pub(crate) fn heapsort_by_key<T, K: Ord>(items: &mut [T], key: impl Fn(&T) -> K) {
    let n = items.len();
    let sift_down = |a: &mut [T], mut root: usize, end: usize| loop {
        let left = root * 2 + 1;
        if left >= end {
            break;
        }
        let mut largest = root;
        if key(&a[left]) > key(&a[largest]) {
            largest = left;
        }
        let right = left + 1;
        if right < end && key(&a[right]) > key(&a[largest]) {
            largest = right;
        }
        if largest == root {
            break;
        }
        a.swap(root, largest);
        root = largest;
    };
    let mut start = n / 2;
    while start > 0 {
        start -= 1;
        sift_down(items, start, n);
    }
    let mut end = n;
    while end > 1 {
        end -= 1;
        items.swap(0, end);
        sift_down(items, 0, end);
    }
}

/// A parked span always occupies. A live one occupies until `hide` reaches its seq.
fn span_occupies(span: &ScrubSpan, hide: Option<u32>) -> bool {
    span.parked || span.pinned || !span_hidden(hide, span.seq)
}

fn span_hidden(hide: Option<u32>, seq: u32) -> bool {
    match hide {
        Some(done) => scrub_seq_reached(done, seq),
        None => false,
    }
}

fn sort_extents_by_base(extents: &mut [Extent]) {
    heapsort_by_key(extents, |extent| extent.base);
}

/// In-place O(N) merge of adjacent, overlapping, or duplicate sorted `Extent`s.
/// Guarantees the returned prefix is strictly disjoint and monotonically ordered by both
/// `base` and `last`, which is required by descending (`FLAG_REVERSE`) walks in `free_blocks_sorted`.
fn merge_sorted_extents(extents: &mut [Extent]) -> usize {
    if extents.is_empty() {
        return 0;
    }
    let mut write = 0usize;
    for read in 1..extents.len() {
        let next = extents[read];
        if next.base <= extents[write].last.saturating_add(1) {
            if next.last > extents[write].last {
                extents[write].last = next.last;
            }
        } else {
            write += 1;
            extents[write] = next;
        }
    }
    write + 1
}

/// Maximum overlapping/duped video extents tracked individually before falling back to
/// exact cache rebuild on removal (typical Wayland desktop holds ~3–12 swapchain aliases).
const MAX_VIDEO_ALIASES: usize = 256;

/// Number of per-`(client, space)` virtual address-space extent caches (avoids thrashing
/// between concurrent clients such as a game and the Wayland compositor).
const VIRT_CACHE_SLOTS: usize = 4;

fn push_video_alias<A: RmAlloc>(
    aliases: &mut DynVec<Extent, A>,
    len: &mut usize,
    overflow: &mut bool,
    ext: Extent,
) {
    if *overflow {
        return;
    }
    if *len >= MAX_VIDEO_ALIASES {
        *overflow = true;
        return;
    }
    if *len == aliases.len() && !aliases.try_push(ext) {
        *overflow = true;
        return;
    }
    aliases.as_mut_slice()[*len] = ext;
    *len += 1;
}

#[inline(always)]
fn dma_base_key(base: u64) -> u32 {
    (base as u32) ^ ((base >> 32) as u32)
}

struct VirtCacheSlot<A: RmAlloc = DefaultAlloc> {
    client: u32,
    space: u32,
    valid: bool,
    aliased: bool,
    len: usize,
    tick: u64,
    extents: DynVec<Extent, A>,
}

impl<A: RmAlloc> VirtCacheSlot<A> {
    const fn new() -> Self {
        Self {
            client: 0,
            space: 0,
            valid: false,
            aliased: false,
            len: 0,
            tick: 0,
            extents: DynVec::new(),
        }
    }
}

/// Inserts `ext` into the sorted, maximally-merged `cache[..*len]`.
/// Sets `*aliased = true` if `ext` overlaps any existing occupied extent.
/// Sets `*valid = false` on allocation failure so the next query rebuilds cleanly.
fn video_cache_insert_extent<A: RmAlloc>(
    cache: &mut DynVec<Extent, A>,
    len: &mut usize,
    valid: &mut bool,
    aliased: &mut bool,
    ext: Extent,
) {
    if !*valid {
        return;
    }
    let cur_len = *len;
    let pos = cache.as_slice()[..cur_len]
        .partition_point(|e| e.last.checked_add(1).is_some_and(|next| next < ext.base));
    let mut new_base = ext.base;
    let mut new_last = ext.last;
    let mut end = pos;
    {
        let slice = cache.as_slice();
        while end < cur_len && slice[end].base <= new_last.saturating_add(1) {
            if slice[end].base <= ext.last && slice[end].last >= ext.base {
                *aliased = true;
            }
            if slice[end].base < new_base {
                new_base = slice[end].base;
            }
            if slice[end].last > new_last {
                new_last = slice[end].last;
            }
            end += 1;
        }
    }
    let merged = Extent {
        base: new_base,
        last: new_last,
    };
    if end == pos {
        if cur_len == cache.len() && !cache.try_push(merged) {
            *valid = false;
            return;
        }
        let s = cache.as_mut_slice();
        let mut i = cur_len;
        while i > pos {
            s[i] = core::hint::black_box(s[i - 1]);
            i -= 1;
        }
        s[pos] = merged;
        *len = cur_len + 1;
    } else if end == pos + 1 {
        cache.as_mut_slice()[pos] = merged;
    } else {
        let s = cache.as_mut_slice();
        s[pos] = merged;
        let shift = end - (pos + 1);
        let new_len = cur_len - shift;
        let mut i = pos + 1;
        while i < new_len {
            s[i] = core::hint::black_box(s[i + shift]);
            i += 1;
        }
        *len = new_len;
    }
}

/// Removes non-aliased `ext` from the sorted, maximally-merged `cache[..*len]`.
/// Invalidates `*valid = false` if aliased, not contained, or allocation fails during split.
fn video_cache_remove_extent<A: RmAlloc>(
    cache: &mut DynVec<Extent, A>,
    len: &mut usize,
    valid: &mut bool,
    aliased: bool,
    ext: Extent,
) {
    if !*valid {
        return;
    }
    if aliased {
        *valid = false;
        return;
    }
    let cur_len = *len;
    let pos = cache.as_slice()[..cur_len].partition_point(|e| e.last < ext.base);
    if pos >= cur_len {
        *valid = false;
        return;
    }
    let cur = cache.as_slice()[pos];
    if cur.base > ext.base || cur.last < ext.last {
        *valid = false;
        return;
    }
    if cur.base == ext.base && cur.last == ext.last {
        let s = cache.as_mut_slice();
        let new_len = cur_len - 1;
        let mut i = pos;
        while i < new_len {
            s[i] = core::hint::black_box(s[i + 1]);
            i += 1;
        }
        *len = new_len;
    } else if cur.base == ext.base {
        cache.as_mut_slice()[pos].base = ext.last + 1;
    } else if cur.last == ext.last {
        cache.as_mut_slice()[pos].last = ext.base - 1;
    } else {
        let left = Extent {
            base: cur.base,
            last: ext.base - 1,
        };
        let right = Extent {
            base: ext.last + 1,
            last: cur.last,
        };
        if cur_len == cache.len() && !cache.try_push(right) {
            *valid = false;
            return;
        }
        let s = cache.as_mut_slice();
        let mut i = cur_len;
        while i > pos + 1 {
            s[i] = core::hint::black_box(s[i - 1]);
            i -= 1;
        }
        s[pos] = left;
        s[pos + 1] = right;
        *len = cur_len + 1;
    }
}

/// Counts whole `page`-aligned bytes inside the inclusive interval `[low, high]` without overflow.
fn whole_aligned_bytes(low: u64, high: u64, page: u64) -> u64 {
    if page == 0 {
        return 0;
    }
    let Some(start) = low.div_ceil(page).checked_mul(page) else {
        return 0;
    };
    if high < start {
        return 0;
    }
    let span = high - start;
    let pages = span / page + u64::from(span % page == page - 1);
    pages.saturating_mul(page)
}

/// One physical segment of a non-contiguous video allocation (`scatter_id != 0`), linked
/// in logical allocation order inside [`Table::scatter_segments`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScatterSegment {
    pub logical_offset: u64,
    pub extent: Extent,
    /// 1-based slot index of the next segment in logical order, or `0` for the last segment.
    pub next: u32,
}

fn free_scatter_chain<A: RmAlloc>(scatters: &mut Slab<ScatterSegment, 0, A>, mut scatter_id: u32) {
    let mut guard = scatters.len();
    while scatter_id != 0 && guard > 0 {
        guard -= 1;
        let idx = (scatter_id - 1) as usize;
        scatter_id = scatters
            .as_mut_slice()
            .get_mut(idx)
            .and_then(Option::take)
            .map_or(0, |seg| seg.next);
    }
}

fn collect_backing_extent_or_scatter<A: RmAlloc>(
    backing: Backing,
    extents: &mut DynVec<Extent, A>,
    scatter_ids: &mut DynVec<u32, A>,
) -> Result<(), NvStatus> {
    if let Backing::Video {
        offset,
        bytes,
        scatter_id,
        ..
    } = backing
    {
        if bytes == 0 {
            return Ok(());
        }
        if scatter_id == 0 {
            let ext = Extent {
                base: offset,
                last: offset.saturating_add(bytes - 1),
            };
            if !extents.try_push(ext) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        } else if !scatter_ids.try_push(scatter_id) {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
    }
    Ok(())
}

fn push_scatter_chain_extents<A: RmAlloc>(
    scatters: &Slab<ScatterSegment, 0, A>,
    scatter_id: u32,
    out: &mut DynVec<Extent, A>,
) -> Result<(), NvStatus> {
    let mut id = scatter_id;
    let mut guard = scatters.len();
    while id != 0 && guard > 0 {
        guard -= 1;
        let Some(seg) = scatters
            .as_slice()
            .get((id - 1) as usize)
            .and_then(|s| s.as_ref())
        else {
            break;
        };
        if !out.try_push(seg.extent) {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        id = seg.next;
    }
    Ok(())
}

/// Forward-only cursor over a `0x40` video allocation's physical backing (contiguous or scatter
/// chain) for ordered sub-range visits in O(S + Q) total time across `Q` monotonic queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoRangeCursor {
    offset: u64,
    bytes: u64,
    /// `0` when contiguous (`scatter_id == 0`) or after advancing past the final scatter segment.
    seg_id: u32,
    /// Remaining scatter-chain hops allowed (bounds malformed cyclic chains).
    guard: usize,
    contiguous: bool,
}

impl VideoRangeCursor {
    fn from_object(object: &Object, scatter_len: usize) -> Result<Self, NvStatus> {
        let Backing::Video {
            offset,
            bytes,
            scatter_id,
            ..
        } = object.backing
        else {
            return Err(status::INVALID_ARGUMENT);
        };
        Ok(Self {
            offset,
            bytes,
            seg_id: scatter_id,
            guard: scatter_len,
            contiguous: scatter_id == 0,
        })
    }

    fn visit_in_slab<A: RmAlloc>(
        &mut self,
        scatters: &Slab<ScatterSegment, 0, A>,
        start_off: u64,
        length: u64,
        mut visit: impl FnMut(u64, u64, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        if length == 0 {
            return Ok(());
        }
        let req_end = start_off.checked_add(length).ok_or(status::INVALID_BASE)?;
        if req_end > self.bytes {
            return Err(status::INVALID_BASE);
        }
        if self.contiguous {
            let phys = self
                .offset
                .checked_add(start_off)
                .ok_or(status::INVALID_BASE)?;
            return visit(0, phys, length);
        }
        let mut cur_off = start_off;
        while self.seg_id != 0 && cur_off < req_end && self.guard > 0 {
            let Some(seg) = scatters
                .as_slice()
                .get((self.seg_id - 1) as usize)
                .and_then(|s| s.as_ref())
            else {
                return Err(status::INVALID_STATE);
            };
            let seg_len = seg
                .extent
                .last
                .checked_sub(seg.extent.base)
                .and_then(|d| d.checked_add(1))
                .ok_or(status::INVALID_STATE)?;
            let seg_end = seg
                .logical_offset
                .checked_add(seg_len)
                .ok_or(status::INVALID_STATE)?;
            if cur_off < seg.logical_offset {
                // Scatter chains are strictly ordered by `logical_offset`; once the cursor has
                // passed `cur_off` (or a gap exists), no later segment can cover it.
                return Err(status::INVALID_BASE);
            }
            if cur_off < seg_end {
                let within = cur_off - seg.logical_offset;
                let phys = seg
                    .extent
                    .base
                    .checked_add(within)
                    .ok_or(status::INVALID_STATE)?;
                let chunk = (seg_end - cur_off).min(req_end - cur_off);
                visit(cur_off - start_off, phys, chunk)?;
                cur_off += chunk;
                if cur_off < seg_end {
                    // The current segment still covers subsequent offsets; keep `seg_id` here so
                    // the next monotonic query continues without advancing past it.
                    break;
                }
            }
            self.guard -= 1;
            self.seg_id = seg.next;
        }
        if cur_off != req_end {
            return Err(status::INVALID_BASE);
        }
        Ok(())
    }
}

fn visit_video_range_in_slab<A: RmAlloc>(
    scatters: &Slab<ScatterSegment, 0, A>,
    object: &Object,
    start_off: u64,
    length: u64,
    visit: impl FnMut(u64, u64, u64) -> Result<(), NvStatus>,
) -> Result<(), NvStatus> {
    if length == 0 {
        return Ok(());
    }
    let mut cursor = VideoRangeCursor::from_object(object, scatters.len())?;
    cursor.visit_in_slab(scatters, start_off, length, visit)
}

/// Computes whole `frame_page`-aligned bytes available in `[low, high]`, plus the lowest
/// `frame_page`-aligned start address, without overflowing near `u64::MAX`.
fn aligned_free_span(low: u64, high: u64, frame_page: u64) -> Option<(u64, u64)> {
    let start = low.div_ceil(frame_page).checked_mul(frame_page)?;
    if high < start {
        return None;
    }
    let span_minus_one = high - start;
    let whole_pages =
        (span_minus_one / frame_page) + u64::from(span_minus_one % frame_page == frame_page - 1);
    if whole_pages == 0 {
        return None;
    }
    let avail = whole_pages.checked_mul(frame_page)?;
    Some((start, avail))
}

/// O(N) free-block walk over a pre-sorted (by `base`, non-overlapping) slice of `Extent`s.
fn free_blocks_sorted<R>(
    first: u64,
    last: u64,
    sorted: &[Extent],
    descending: bool,
    mut visit: impl FnMut(u64, u64) -> Option<R>,
) -> Option<R> {
    if !descending {
        let mut cursor = first;
        for &extent in sorted {
            if extent.last < cursor || extent.base > last {
                continue;
            }
            if extent.base > cursor {
                if let Some(result) = visit(cursor, extent.base - 1) {
                    return Some(result);
                }
            }
            if extent.last >= last {
                return None;
            }
            cursor = extent.last + 1;
        }
        return if cursor <= last {
            visit(cursor, last)
        } else {
            None
        };
    }
    let has_overlap = sorted.windows(2).any(|w| w[1].base <= w[0].last);
    if has_overlap {
        let mut cursor = last;
        loop {
            let mut max_last: Option<u64> = None;
            for &extent in sorted {
                if extent.base <= cursor && extent.last >= first {
                    let clamped = extent.last.min(cursor);
                    max_last = Some(match max_last {
                        Some(cur) => cur.max(clamped),
                        None => clamped,
                    });
                }
            }
            let Some(occ_end) = max_last else {
                return visit(first, cursor);
            };
            if occ_end < cursor {
                if let Some(result) = visit(occ_end + 1, cursor) {
                    return Some(result);
                }
            }
            // Collapse across all extents covering `occ_end` (and any chained overlaps).
            let mut block_base = occ_end;
            loop {
                let mut next_base = block_base;
                for &extent in sorted {
                    if extent.base <= block_base && extent.last >= block_base {
                        next_base = next_base.min(extent.base);
                    }
                }
                if next_base == block_base {
                    break;
                }
                block_base = next_base;
            }
            if block_base <= first {
                return None;
            }
            cursor = block_base - 1;
        }
    }
    let mut cursor = last;
    for &extent in sorted.iter().rev() {
        if extent.base > cursor || extent.last < first {
            continue;
        }
        if extent.last < cursor {
            if let Some(result) = visit(extent.last + 1, cursor) {
                return Some(result);
            }
        }
        if extent.base <= first {
            return None;
        }
        cursor = extent.base - 1;
    }
    if cursor >= first {
        visit(first, cursor)
    } else {
        None
    }
}

/// The free blocks of `[first, last]` once `used` is taken out, in ascending order, handed
/// to `visit` until it returns `Some`. `used` need not be sorted; it must not overlap.
fn free_blocks<R>(
    first: u64,
    last: u64,
    used: &dyn Fn(usize) -> Option<Extent>,
    descending: bool,
    mut visit: impl FnMut(u64, u64) -> Option<R>,
) -> Option<R> {
    // Ascending: walk from `first`, each time finding the lowest extent at or above the
    // cursor. Descending: the mirror image from `last`.
    if !descending {
        let mut cursor = first;
        loop {
            let mut next: Option<Extent> = None;
            let mut index = 0;
            while let Some(extent) = used(index) {
                index += 1;
                if extent.last >= cursor
                    && extent.base <= last
                    && next.is_none_or(|best| extent.base < best.base)
                {
                    next = Some(extent);
                }
            }
            match next {
                None => {
                    return if cursor <= last {
                        visit(cursor, last)
                    } else {
                        None
                    };
                }
                Some(extent) => {
                    if extent.base > cursor {
                        if let Some(result) = visit(cursor, extent.base - 1) {
                            return Some(result);
                        }
                    }
                    if extent.last >= last {
                        return None;
                    }
                    cursor = extent.last + 1;
                }
            }
        }
    }
    let mut cursor = last;
    loop {
        let mut next: Option<Extent> = None;
        let mut index = 0;
        while let Some(extent) = used(index) {
            index += 1;
            if extent.base <= cursor
                && extent.last >= first
                && next.is_none_or(|best| extent.last > best.last)
            {
                next = Some(extent);
            }
        }
        match next {
            None => {
                return if cursor >= first {
                    visit(first, cursor)
                } else {
                    None
                };
            }
            Some(extent) => {
                if extent.last < cursor {
                    if let Some(result) = visit(extent.last + 1, cursor) {
                        return Some(result);
                    }
                }
                if extent.base <= first {
                    return None;
                }
                cursor = extent.base - 1;
            }
        }
    }
}

/// `pmaRegmapScanContiguous`: the lowest address in `[first, last]`, a multiple of `align`,
/// at which `size` bytes are free.
pub fn first_fit(
    first: u64,
    last: u64,
    size: u64,
    align: u64,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Option<u64> {
    if size == 0 || align == 0 {
        return None;
    }
    free_blocks(first, last, used, false, |low, high| {
        let start = low.checked_add(align - 1)? / align * align;
        let end = start.checked_add(size - 1)?;
        (end <= high).then_some(start)
    })
}

/// The scan with `PMA_ALLOCATE_REVERSE_ALLOC` (request flag FORCE_REVERSE_ALLOC): the
/// highest such address.
pub fn last_fit(
    first: u64,
    last: u64,
    size: u64,
    align: u64,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Option<u64> {
    if size == 0 || align == 0 {
        return None;
    }
    free_blocks(first, last, used, true, |low, high| {
        let start = (high - low).checked_sub(size - 1)?.checked_add(low)? / align * align;
        (start >= low).then_some(start)
    })
}

/// Bytes of whole `page`-aligned pages that are free in `[first, last]`.
fn free_pages(first: u64, last: u64, page: u64, used: &dyn Fn(usize) -> Option<Extent>) -> u64 {
    if page == 0 {
        return 0;
    }
    let mut total = 0u64;
    free_blocks(first, last, used, false, |low, high| -> Option<()> {
        total = total.saturating_add(whole_aligned_bytes(low, high, page));
        None
    });
    total
}

/// `eheapAlloc` as `gvaspaceAlloc` calls it: inside `[range_lo, range_hi]`, the lowest
/// fitting address of the ascending free blocks, or with `down` the highest fitting
/// address of the descending ones.
pub fn heap_fit(
    heap: Extent,
    range: Extent,
    size: u64,
    align: u64,
    down: bool,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Option<u64> {
    if size == 0 || align == 0 {
        return None;
    }
    free_blocks(heap.base, heap.last, used, down, |low, high| {
        if high < range.base || low > range.last {
            return None;
        }
        let (block_lo, block_hi) = (low.max(range.base), high.min(range.last));
        let start = if down {
            block_hi.checked_sub(size - 1)? / align * align
        } else {
            block_lo.checked_add(align - 1)? / align * align
        };
        let end = start.checked_add(size - 1)?;
        (start >= low && end <= high && start >= range.base && end <= range.last).then_some(start)
    })
}

/// The region of the framebuffer the physical memory allocator manages: the original's
/// first framebuffer region below the internal heap (`memmgrPmaRegisterRegions`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoRegion {
    pub base: u64,
    pub last: u64,
}

/// What a video memory request was granted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Video {
    pub offset: u64,
    pub size: u64,
    pub page: u64,
    pub pte_kind: u8,
    /// `0` when physically contiguous at `offset..offset + size`; otherwise 1-based head
    /// slot index into [`Table::scatter_segments`].
    pub scatter_id: u32,
}

/// One PMA run whose attribute bit 3 (SCRUBBING, `0x08`) is set. Spec 5.2 line 651.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScrubSpan {
    gpu: u32,
    base: u64,
    last: u64,
    seq: u32,
    /// Not a copy-engine push. [`Table::collect_scrubbed`] must not retire it:
    /// the semaphore that would match `seq` belongs to a channel that is already dead.
    parked: bool,
    /// Freed while a dynamic BAR1 translation still reached it (#1272). Dirty, and not
    /// zeroed by anything while the pin lasts. It occupies until
    /// [`Table::next_pinned_span`] hands it back to the free path once the pin is gone.
    pinned: bool,
}

#[derive(Clone, Copy)]
enum SpanSelect {
    All,
    Parked,
    /// `None`: the channel was not sampled, so no span has been reached.
    Unreached(Option<u32>),
}

fn span_needs_zero(span: &ScrubSpan, gpu: u32, which: SpanSelect) -> bool {
    // A pinned span is never zeroed here: a BAR1 translation may still reach it.
    if span.gpu != gpu || span.pinned {
        return false;
    }
    match which {
        SpanSelect::All => true,
        SpanSelect::Parked => span.parked,
        SpanSelect::Unreached(done) => {
            span.parked || done.is_none_or(|d| !scrub_seq_reached(d, span.seq))
        }
    }
}

/// A video grant. `Clean` is a run whose frames are already scrubbed: the caller must not
/// write VRAM. `Fallback` is the synchronous alloc-time zero (scrubber not valid, spec 5.3
/// step 3 line 760).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScrubGrant {
    Clean(Video),
    Fallback(Video),
}

/// `vidmemConstruct` for a client on a GV100 with the allocator initialized. `used` lists
/// the ranges the allocator has handed out. On success the block holds the reply.
pub fn video(
    block: &mut [u8],
    region: &VideoRegion,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Result<Video, NvStatus> {
    let mut params = Params::read(block);
    let result = video_request::<DefaultAlloc>(&mut params, region, None, Some(used), None, false);
    if result.is_ok() {
        params.write(block);
    }
    result
}

/// Fast O(N) variant of [`video`] when the caller already has a sorted slice of used extents.
pub fn video_sorted(
    block: &mut [u8],
    region: &VideoRegion,
    sorted_used: &[Extent],
) -> Result<Video, NvStatus> {
    video_sorted_for_arch(block, region, sorted_used, false)
}

/// Architecture-aware [`video_sorted`] (`turing_plus = true` selects `NV_MMU_PTE_KIND_GENERIC_MEMORY`
/// `0x06` instead of Volta's `0x00`/`0xfe`).
pub fn video_sorted_for_arch(
    block: &mut [u8],
    region: &VideoRegion,
    sorted_used: &[Extent],
    turing_plus: bool,
) -> Result<Video, NvStatus> {
    let mut params = Params::read(block);
    let result = video_request::<DefaultAlloc>(
        &mut params,
        region,
        Some(sorted_used),
        None,
        None,
        turing_plus,
    );
    if result.is_ok() {
        params.write(block);
    }
    result
}

fn video_request<A: RmAlloc>(
    params: &mut Params,
    region: &VideoRegion,
    sorted_used: Option<&[Extent]>,
    used: Option<&dyn Fn(usize) -> Option<Extent>>,
    mut scatters: Option<&mut Slab<ScatterSegment, 0, A>>,
    turing_plus: bool,
) -> Result<Video, NvStatus> {
    validate(params)?;
    if params.location() != 0 || params.flags & FLAG_VIRTUAL != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    // Protected memory needs the confidential-computing feature (attr2 26:25).
    if params.attr2 >> 25 & 3 == 1 {
        return Err(status::INVALID_ARGUMENT);
    }
    let fixed = params.flags & FLAG_FIXED != 0;
    // Outside the allocator: the scan-out carve-out, the two protected regions and a fixed
    // address the allocator does not manage. With scrub-on-free enabled the original
    // refuses those.
    let managed = !fixed
        || (params.offset >= region.base
            && params
                .offset
                .checked_add(params.size - 1)
                .is_some_and(|end| end <= region.last));
    if params.attr2 & 0x400 != 0 || params.flags & (FLAG_WPR1 | FLAG_WPR2) != 0 || !managed {
        return Err(status::INVALID_STATE);
    }
    // _vidmemPmaAllocate: DEFAULT(0), CONTIGUOUS(2), ALLOW_NONCONTIGUOUS(3) try contiguous
    // first; NONCONTIGUOUS(1) goes directly to discontiguous allocation.
    let req_physicality = params.physicality();
    let (mut attr, mut attr2) = (params.attr, params.attr2);
    let page = page_size(
        Space::Framebuffer,
        params.size,
        params.format,
        &mut attr,
        &mut attr2,
    );
    if page == 0 {
        return Err(status::INVALID_STATE);
    }
    let frame_page = page.max(FRAME);
    let mut size = params.size;
    let size_align = alignment(&mut size, requested_alignment(params), params.flags, attr)?;
    let (mut first, mut last) = (region.base, region.last);
    let mut bytes = size;
    if fixed {
        let step = size_align.max(frame_page);
        let begin = params.offset / step * step;
        let end = begin
            .checked_add(size)
            .and_then(|end| end.checked_add(step - 1))
            .ok_or(status::NO_MEMORY)?
            / step
            * step
            - 1;
        (first, last, bytes) = (begin, end, end - begin + 1);
    }
    if params.flags & FLAG_USE_BEGIN_END != 0 {
        let begin = params
            .range_lo
            .checked_add(frame_page - 1)
            .ok_or(status::INVALID_ARGUMENT)?
            / frame_page
            * frame_page;
        let end = (params.range_hi / frame_page * frame_page).saturating_sub(1);
        // The allocator wants both ends of a range on page boundaries.
        if begin > end || !(end + 1).is_multiple_of(frame_page) {
            return Err(status::INVALID_ARGUMENT);
        }
        (first, last) = (begin, end);
    }
    // PROTECTED asks for the allocator's protected region, which a GV100 does not have.
    if params.flags & FLAG_PROTECTED != 0 {
        return Err(status::NO_MEMORY);
    }
    let align = size_align.max(frame_page);
    // pmaAllocatePages takes powers of two only.
    if !align.is_power_of_two() {
        return Err(status::INVALID_ARGUMENT);
    }
    let pages = bytes.div_ceil(frame_page);
    // A size that wraps when it is rounded up to the page asks for nothing the allocator
    // can give.
    if pages == 0 || pages > u64::from(u32::MAX) {
        return Err(status::NO_MEMORY);
    }
    let bytes = pages * frame_page;
    let (first, last) = (first.max(region.base), last.min(region.last));
    let reverse = params.flags & FLAG_REVERSE != 0;
    let want_contig = req_physicality != 1;
    let placed = if !want_contig || first > last {
        None
    } else if let Some(sorted) = sorted_used {
        free_blocks_sorted(first, last, sorted, reverse, |low, high| {
            if reverse {
                let start = (high - low).checked_sub(bytes - 1)?.checked_add(low)? / align * align;
                (start >= low).then_some(start)
            } else {
                let start = low.checked_add(align - 1)? / align * align;
                let end = start.checked_add(bytes - 1)?;
                (end <= high).then_some(start)
            }
        })
    } else if let Some(used_fn) = used {
        if reverse {
            last_fit(first, last, bytes, align, used_fn)
        } else {
            first_fit(first, last, bytes, align, used_fn)
        }
    } else {
        None
    };

    let (offset, scatter_id, granted_physicality) = if let Some(offset) = placed {
        (offset, 0u32, 2u32)
    } else {
        // Contiguous failed or caller explicitly requested NONCONTIGUOUS(1).
        if want_contig && req_physicality != 3 {
            return Err(status::NO_MEMORY);
        }
        // pmaAllocatePages (5.1 step 5): discontiguous allocation rejects alignment > pageSize.
        if align > frame_page {
            return Err(status::INVALID_ARGUMENT);
        }
        // Prefer a single contiguous span for NONCONTIGUOUS(1) when one fits (matching
        // PMA's contiguous fast-path and allowing 1:1 BAR1 `RM_MAP_MEMORY` without dynamic
        // scatter remapping). Fall back to multi-segment scatter only if fragmented.
        let single_span = if !want_contig && first <= last {
            if let Some(sorted) = sorted_used {
                free_blocks_sorted(first, last, sorted, reverse, |low, high| {
                    let (start_min, span) = aligned_free_span(low, high, frame_page)?;
                    if span < bytes {
                        return None;
                    }
                    Some(if reverse {
                        start_min + (span - bytes)
                    } else {
                        start_min
                    })
                })
            } else if let Some(used_fn) = used {
                if reverse {
                    last_fit(first, last, bytes, frame_page, used_fn)
                } else {
                    first_fit(first, last, bytes, frame_page, used_fn)
                }
            } else {
                None
            }
        } else {
            None
        };
        if let Some(offset) = single_span {
            (offset, 0u32, 1u32)
        } else {
            let avail = if first > last {
                0
            } else if let Some(sorted) = sorted_used {
                let mut total = 0u64;
                free_blocks_sorted(first, last, sorted, false, |low, high| -> Option<()> {
                    if let Some((_, span)) = aligned_free_span(low, high, frame_page) {
                        total = total.saturating_add(span);
                    }
                    None
                });
                total
            } else if let Some(used_fn) = used {
                free_pages(first, last, frame_page, used_fn)
            } else {
                0
            };
            if avail < bytes {
                return Err(status::NO_MEMORY);
            }
            let (Some(sorted), Some(scatters_ref)) = (sorted_used, scatters.as_deref_mut()) else {
                return Err(status::NOT_SUPPORTED);
            };
            let mut remaining = bytes;
            let mut logical_off = 0u64;
            let mut first_base = 0u64;
            let mut head_id = 0u32;
            let mut tail_idx: Option<usize> = None;
            let mut next_slot_hint = 0usize;
            let mut alloc_err: Option<NvStatus> = None;
            free_blocks_sorted(first, last, sorted, reverse, |low, high| -> Option<()> {
                let (start_min, span) = aligned_free_span(low, high, frame_page)?;
                let take = span.min(remaining);
                let seg_base = if reverse {
                    start_min + (span - take)
                } else {
                    start_min
                };
                let seg_ext = Extent {
                    base: seg_base,
                    last: seg_base + (take - 1),
                };
                if logical_off == 0 {
                    first_base = seg_base;
                    if take == remaining {
                        // Single contiguous segment satisfies NONCONTIGUOUS(1): no scatter chain needed.
                        remaining = 0;
                        return Some(());
                    }
                }
                let Some(slot_idx) = scatters_ref.alloc_slot_from(next_slot_hint) else {
                    alloc_err = Some(status::INSUFFICIENT_RESOURCES);
                    return Some(());
                };
                next_slot_hint = slot_idx + 1;
                let Some(slot_id) = u32::try_from(slot_idx + 1).ok() else {
                    alloc_err = Some(status::INSUFFICIENT_RESOURCES);
                    return Some(());
                };
                scatters_ref[slot_idx] = Some(ScatterSegment {
                    logical_offset: logical_off,
                    extent: seg_ext,
                    next: 0,
                });
                if let Some(prev) = tail_idx {
                    if let Some(prev_seg) = scatters_ref[prev].as_mut() {
                        prev_seg.next = slot_id;
                    }
                } else {
                    head_id = slot_id;
                }
                tail_idx = Some(slot_idx);
                logical_off += take;
                remaining -= take;
                (remaining == 0).then_some(())
            });
            if let Some(err) = alloc_err {
                free_scatter_chain(scatters_ref, head_id);
                return Err(err);
            }
            if remaining != 0 {
                free_scatter_chain(scatters_ref, head_id);
                return Err(status::NO_MEMORY);
            }
            (first_base, head_id, 1u32)
        }
    };

    params.set_physicality(granted_physicality);
    // memmgrAllocResources and vidmemAllocResources; release scatter segments on any failure.
    let finalize = (|| -> Result<u64, NvStatus> {
        let (page, _) = resources_for_arch(params, Space::Framebuffer, turing_plus, false)?;
        if params.flags & VIRTUAL_ONLY != 0 || params.attr2 & 0x40 != 0 || params.space != 0 {
            return Err(status::INVALID_ARGUMENT);
        }
        // Localized memory (attr2 30:29) does not exist on a GV100.
        if params.attr2 >> 29 & 3 != 0 {
            return Err(status::INVALID_ARGUMENT);
        }
        if fixed {
            // The part of a fixed offset below the alignment comes off the size. This is
            // NvU64 arithmetic in the original: when that part exceeds the page-rounded size
            // (an alignment hint larger than the page) it wraps rather than trapping.
            params.size = params.size.wrapping_sub(params.offset % params.alignment);
        }
        // SMMU_ON_GPU ENABLE (attr2 9:8) is refused at the very end.
        if params.attr2 >> 8 & 3 == 2 {
            return Err(status::NOT_SUPPORTED);
        }
        Ok(page)
    })();
    let page = match finalize {
        Ok(page) => page,
        Err(err) => {
            if scatter_id != 0 {
                if let Some(scatters_ref) = scatters {
                    free_scatter_chain(scatters_ref, scatter_id);
                }
            }
            return Err(err);
        }
    };
    params.offset = offset;
    params.limit = params.size.wrapping_sub(1);
    Ok(Video {
        offset,
        size: bytes,
        page,
        pte_kind: params.format as u8,
        scatter_id,
    })
}

/// What a system memory request asks of the operating system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct System {
    pub size: u64,
    /// Granule the pages are allocated in: 4 KiB, or 64 KiB or 2 MiB when the request
    /// names a big or huge page size.
    pub page: u64,
    pub contiguous: bool,
    /// `NV_MEMORY_*` cache type of the pages: 0 cached, 1 uncached, 2 write-combined.
    pub cache: u32,
    /// The GPU may cache the pages (attr2 GPU_CACHEABLE YES): releasing them flushes.
    pub gpu_cacheable: bool,
    /// A notifier (type 13): the object gets a kernel mapping when it is made.
    pub kernel_mapping: bool,
    /// NUMA node the pages must come from (attr2 bit 7 with the request's node), else -1.
    pub node: i32,
    /// What the original answers after it has allocated the pages, which it then gives
    /// back: a display surface without a display engine, or SMMU mapping on the GPU.
    pub refused: Option<NvStatus>,
    /// Independent `SMMU_ON_GPU=ENABLE` refusal (`NOT_SUPPORTED`), preserved even when
    /// a display-enabled GPU clears the NISO display refusal (`INVALID_STATE`).
    pub smmu_refused: bool,
}

/// The attribute words a memory-class constructor derives from the request flags
/// (`_nv015907rm` calls `_nv000741rm` with the `NV_MEMORY_ALLOCATION_PARAMS` of the
/// request): LOCATION from the class (`NV01_MEMORY_SYSTEM` is system, everything else is
/// framebuffer), physicality from LOCATION_HINT (flags 4:7; 0 means contiguous; REA
/// of `_nv000741rm` in the stock 580.196.07 object reads `shr 4; and 0xf`), and
/// coherency from CACHE_TYPE (flags 12:15). `attr` (+0x18) and `attr2` (+0x1c) are
/// replaced, and the request flags (+0x08) are rewritten as the constructor does.
///
/// User clients reach this through `NV_ESC_RM_ALLOC_MEMORY`, whose handler already builds
/// the attribute words; a memory class allocated through `NV_ESC_RM_ALLOC` carries the
/// block untouched, so the constructor rule has to run before the class sees it.
pub fn derive_attrs(block: &mut [u8], class: u32, flags: u32) -> Result<(), NvStatus> {
    let location = if class == CLASS_SYSTEM { 1u32 << 25 } else { 0 };
    let physicality = if (flags >> 4) & 0xf == 0 {
        2u32 << 27
    } else {
        1u32 << 27
    };
    let coherency = match (flags >> 12) & 0xf {
        0 => 0u32,
        1 => 1u32 << 29,
        2 => 2u32 << 29,
        3 => 3u32 << 29,
        4 => 4u32 << 29,
        5 => 5u32 << 29,
        _ => return Err(status::INVALID_FLAGS),
    };
    put(block, 24, location | physicality | coherency);
    let mut attr2 = if (flags & 0x4_0000) == 0 { 8u32 } else { 4u32 };
    if (flags & 0x10_0000) != 0 {
        attr2 |= 0x1_0000;
    }
    if (flags & 0x20_0000) != 0 {
        attr2 |= 0x40_0000;
    }
    if (flags & 0x40_0000) != 0 {
        attr2 |= 0x80_0000;
    }
    if (flags & 0x800_0000) != 0 {
        attr2 |= 0x8000_0000;
    }
    match (flags >> 25) & 3 {
        1 => attr2 |= 0x200_0000,
        2 => attr2 |= 0x400_0000,
        _ => {}
    }
    put(block, 28, attr2);
    put(
        block,
        8,
        if (flags & 0x8_0000) != 0 {
            0x200_0000
        } else {
            0
        },
    );
    Ok(())
}

/// `sysmemConstruct` up to the page allocation. On success the block holds the reply.
pub fn system(block: &mut [u8]) -> Result<System, NvStatus> {
    system_for_arch(block, false)
}

pub fn system_for_arch(block: &mut [u8], turing_plus: bool) -> Result<System, NvStatus> {
    let mut params = Params::read(block);
    validate(&mut params)?;
    if params.location() == 0 || params.flags & FLAG_VIRTUAL != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    let contiguous = params.physicality() == 2;
    // A PROTECTED request is classified as framebuffer memory for its attributes (page
    // size, cacheability, LOCATION), although its pages still come from the system.
    let space = if params.flags & FLAG_PROTECTED != 0 {
        Space::Framebuffer
    } else {
        Space::System
    };
    let (page, _) = resources_for_arch(&mut params, space, turing_plus, true)?;
    if params.flags & (VIRTUAL_ONLY | FLAG_FIXED) != 0
        || params.attr2 & 0x40 != 0
        || params.space != 0
    {
        return Err(status::INVALID_ARGUMENT);
    }
    params.set_physicality(if contiguous { 2 } else { 1 });
    params.offset = 0;
    params.limit = params.size - 1;
    // memSetSysmemCacheAttrib: NV_MEMORY_CACHED is 0, UNCACHED 1, WRITECOMBINED 2.
    let cache = match params.coherency() {
        0 => 1,
        2 => 2,
        _ => 0,
    };
    let request = System {
        size: params.size,
        page,
        contiguous,
        cache,
        gpu_cacheable: params.attr2 >> 2 & 3 == 1,
        kernel_mapping: params.kind == 13,
        node: if params.attr2 & 0x80 != 0 {
            word(block, 120) as i32
        } else {
            -1
        },
        refused: if params.attr2 & 0x1_0000 != 0 {
            Some(status::INVALID_STATE)
        } else if params.attr2 >> 8 & 3 == 2 {
            Some(status::NOT_SUPPORTED)
        } else {
            None
        },
        smmu_refused: params.attr2 >> 8 & 3 == 2,
    };
    params.write(block);
    Ok(request)
}

/// An address space a virtual memory request allocates in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heap {
    pub start: u64,
    pub limit: u64,
    pub externally_owned: bool,
}

/// `virtmemConstruct` for a caller below kernel privilege in the address space `heap`,
/// whose reservations `used` lists. On success the block holds the reply and the range is
/// returned; on failure the block holds what the original had already rewritten.
pub fn virtual_memory(
    block: &mut [u8],
    heap: &Heap,
    used: &dyn Fn(usize) -> Option<Extent>,
) -> Result<Option<Extent>, NvStatus> {
    let mut params = Params::read(block);
    let result = virtual_request(&mut params, heap, None, Some(used), None, false);
    if result.is_ok() {
        params.write(block);
    }
    result
}

/// Fast O(N) variant of [`virtual_memory`] when the caller already has a sorted slice of used extents.
pub fn virtual_memory_sorted(
    block: &mut [u8],
    heap: &Heap,
    sorted_used: &[Extent],
) -> Result<Option<Extent>, NvStatus> {
    virtual_memory_sorted_for_arch(block, heap, sorted_used, None, false)
}

/// Architecture- and SplitVAS-aware [`virtual_memory_sorted`].
pub fn virtual_memory_sorted_for_arch(
    block: &mut [u8],
    heap: &Heap,
    sorted_used: &[Extent],
    server_reserved: Option<Extent>,
    turing_plus: bool,
) -> Result<Option<Extent>, NvStatus> {
    let mut params = Params::read(block);
    let result = virtual_request(
        &mut params,
        heap,
        Some(sorted_used),
        None,
        server_reserved,
        turing_plus,
    );
    if result.is_ok() {
        params.write(block);
    }
    result
}

/// The checks of `virtmemConstruct` in front of the address-space lookup.
pub fn virtual_prologue(block: &[u8]) -> Result<(), NvStatus> {
    let mut params = Params::read(block);
    validate(&mut params)?;
    if params.flags & FLAG_VIRTUAL == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    Ok(())
}

/// Whether a (validated) request has page-table memory reserved for its range when it is
/// allocated: it is neither lazy nor externally managed. The original reserves it after
/// the range has been taken from the address heap (`gvaspaceAlloc`), and when the
/// reservation fails it answers INSUFFICIENT_RESOURCES and leaves the range allocated.
pub fn virtual_reserves(block: &[u8]) -> bool {
    let mut params = Params::read(block);
    let _ = validate(&mut params);
    params.flags & (FLAG_LAZY | FLAG_EXTERNALLY_MANAGED) == 0
}

fn virtual_request(
    params: &mut Params,
    heap: &Heap,
    sorted_used: Option<&[Extent]>,
    used: Option<&dyn Fn(usize) -> Option<Extent>>,
    server_reserved: Option<Extent>,
    turing_plus: bool,
) -> Result<Option<Extent>, NvStatus> {
    validate(params)?;
    if params.flags & FLAG_VIRTUAL == 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    let default_page = params.page_attr() == 0;
    let request_page = params.page_attr();
    let (page, align) = resources_for_arch(params, Space::Virtual, turing_plus, false)?;
    if params.flags & FLAG_KERNEL_PRIVILEGED != 0 {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    let fixed = params.flags & FLAG_FIXED != 0;
    let mut offset = params.offset;
    let mut size = params.size;
    if fixed {
        // The part of the offset below the alignment comes off the size.
        let pad = offset % align;
        offset -= pad;
        size = size.wrapping_sub(pad);
        if let Some(srv) = server_reserved {
            if size != 0 && offset <= srv.last && offset.saturating_add(size - 1) >= srv.base {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
    }
    // gvaspaceApplyDefaultAlignment: the largest page the range may be mapped with.
    let largest = match request_page {
        1 => PAGE_4K,
        2 => PAGE_64K,
        3 => PAGE_2M,
        _ if page == PAGE_2M => PAGE_2M,
        _ => PAGE_64K,
    };
    let size = size.wrapping_add(largest - 1) & !(largest - 1);
    let align = if params.flags & FLAG_ALIGNMENT_FORCE == 0 {
        align.max(largest).max(PAGE_64K)
    } else {
        align
    };
    // vaspaceFillAllocParams.
    if fixed {
        params.range_lo = offset;
        params.range_hi = offset.wrapping_add(size).wrapping_sub(1);
    } else if params.flags & FLAG_USE_BEGIN_END == 0 {
        params.range_lo = heap.start;
        params.range_hi = heap.limit;
    }
    if params.attr2 & 0x40 != 0 {
        params.range_hi = params.range_hi.min(GIB4 - 1);
    } else if !fixed
        && params.flags & FLAG_USE_BEGIN_END == 0
        && (params.range_hi - params.range_lo)
            .wrapping_add(1)
            .wrapping_sub(size)
            > GIB4
    {
        params.range_lo = params.range_lo.max(GIB4);
    }
    // A range smaller than the request: `vaspaceFillAllocParams` fails, and the original
    // drops that failure. The object is made without a range; the reply shows the
    // attributes and the alignment, and offset 0.
    if params
        .range_hi
        .wrapping_sub(params.range_lo)
        .wrapping_add(1)
        < size
    {
        params.alignment = align;
        if default_page {
            params.attr &= !(3 << 23);
        }
        params.set_physicality(2);
        params.offset = 0;
        params.limit = params.size - 1;
        return Ok(None);
    }
    let range = Extent {
        base: params.range_lo.max(heap.start),
        last: params.range_hi.min(heap.limit),
    };
    let placed = if heap.externally_owned
        || params.range_hi < params.range_lo
        || range.last < range.base
        || size > range.last - range.base + 1
    {
        None
    } else if let Some(sorted) = sorted_used {
        let down = params.flags & FLAG_GROWS_DOWN != 0;
        if size == 0 || align == 0 {
            None
        } else {
            let fit_interval = |low: u64, high: u64| -> Option<u64> {
                if high < range.base || low > range.last {
                    return None;
                }
                let (block_lo, block_hi) = (low.max(range.base), high.min(range.last));
                let start = if down {
                    block_hi.checked_sub(size - 1)? / align * align
                } else {
                    block_lo.checked_add(align - 1)? / align * align
                };
                let end = start.checked_add(size - 1)?;
                (start >= low && end <= high && start >= range.base && end <= range.last)
                    .then_some(start)
            };
            free_blocks_sorted(heap.start, heap.limit, sorted, down, |low, high| {
                let Some(srv) = server_reserved else {
                    return fit_interval(low, high);
                };
                if high < srv.base || low > srv.last {
                    return fit_interval(low, high);
                }
                if down {
                    if srv.last < high {
                        if let Some(addr) = fit_interval(srv.last + 1, high) {
                            return Some(addr);
                        }
                    }
                    if low < srv.base {
                        return fit_interval(low, srv.base - 1);
                    }
                    None
                } else {
                    if low < srv.base {
                        if let Some(addr) = fit_interval(low, srv.base - 1) {
                            return Some(addr);
                        }
                    }
                    if srv.last < high {
                        return fit_interval(srv.last + 1, high);
                    }
                    None
                }
            })
        }
    } else if let Some(used_fn) = used {
        heap_fit(
            Extent {
                base: heap.start,
                last: heap.limit,
            },
            range,
            size,
            align,
            params.flags & FLAG_GROWS_DOWN != 0,
            used_fn,
        )
    } else {
        None
    };
    let Some(address) = placed else {
        return Err(status::INSUFFICIENT_RESOURCES);
    };
    params.alignment = align;
    if default_page {
        params.attr &= !(3 << 23);
    }
    params.set_physicality(2);
    params.offset = address;
    params.size = size;
    params.limit = size - 1;
    Ok(Some(Extent {
        base: address,
        last: address + (size - 1),
    }))
}

/// What `NV_ESC_RM_ALLOC_MEMORY` with class 0x71 asks: the user range to pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OsDescriptor {
    pub address: u64,
    pub pages: u64,
    /// `os_lock_user_pages` flag: the pages are pinned for writing.
    pub writable: bool,
    pub gpu_cacheable: bool,
    /// MEMORY_PROTECTION UNPROTECTED (flags 26:25 = 2).
    pub unprotected: bool,
    /// The NVOS02 flags pass the checks that follow the pinning for user pages (cached and
    /// non-contiguous); otherwise the request ends INVALID_FLAGS after it.
    pub pages_accepted: bool,
    /// A zero limit: INVALID_PARAM_STRUCT after the pinning.
    pub empty: bool,
}

/// `RmAllocOsDescriptor` and `RmCreateOsDescriptor`: the checks in front of the page
/// pinning, from the NVOS02 flags, the user address and the limit.
pub fn os_descriptor(flags: u32, address: u64, limit: u64) -> Result<OsDescriptor, NvStatus> {
    let (physicality, location, coherency) =
        (flags >> 4 & 0xf, flags >> 8 & 0xf, flags >> 12 & 0xf);
    if location != 0 || flags >> 30 != 1 {
        return Err(status::INVALID_FLAGS);
    }
    if !matches!(coherency, 0 | 1 | 5) {
        return Err(status::INVALID_FLAGS);
    }
    if address & (PAGE_4K - 1) != 0 {
        return Err(status::NOT_SUPPORTED);
    }
    if limit == u64::MAX {
        return Err(status::INVALID_LIMIT);
    }
    Ok(OsDescriptor {
        address,
        pages: 1 + limit / PAGE_4K,
        writable: flags & 0x20_0000 == 0,
        gpu_cacheable: flags & 0x4_0000 != 0,
        unprotected: flags >> 25 & 3 == 2,
        pages_accepted: coherency != 0 && physicality != 0,
        empty: limit == 0,
    })
}

/// A page allocation, a pinned user range or a kernel mapping the operating system made.
pub type OsToken = u64;

/// The ioctl's pin result for one OS descriptor allocation.
#[repr(C)]
pub struct OsDescPin {
    pub address: u64,
    pub pages: u64,
    pub token: u64,
    pub status: u32,
    pub writable: bool,
    pub taken: bool,
}

const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(size_of::<OsDescPin>() == 32);
    assert!(offset_of!(OsDescPin, address) == 0);
    assert!(offset_of!(OsDescPin, pages) == 8);
    assert!(offset_of!(OsDescPin, token) == 16);
    assert!(offset_of!(OsDescPin, status) == 24);
    assert!(offset_of!(OsDescPin, writable) == 28);
    assert!(offset_of!(OsDescPin, taken) == 29);
};

/// Decodes the user range from the copied ioctl packet before the node mutex is acquired.
pub fn os_desc_prepin(escape: u32, top: &[u8]) -> Option<OsDescriptor> {
    if escape != super::escape::RM_ALLOC_MEMORY
        || top.len() < 40
        || word(top, 12) != CLASS_OS_DESCRIPTOR
    {
        return None;
    }
    os_descriptor(word(top, 16), quad(top, 24), quad(top, 32)).ok()
}

impl OsDescPin {
    /// Transfers a successful pre-pin to the allocation once, for the range the ioctl pinned.
    pub fn take(&mut self, address: u64, pages: u64, writable: bool) -> Result<OsToken, NvStatus> {
        if self.taken || self.address != address || self.pages != pages || self.writable != writable
        {
            return Err(status::INVALID_STATE);
        }
        if self.status != 0 {
            return Err(NvStatus(self.status));
        }
        self.taken = true;
        Ok(self.token)
    }
}

/// `nv_usermap_access_params_t` and the other arguments of
/// `nv_add_mapping_context_to_file` for a system memory mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappingContext {
    /// The descriptor of the file the mapping will be made through.
    pub descriptor: i32,
    /// `NV_PROTECT_*` (3 read and write).
    pub protection: u32,
    pub pages: OsToken,
    /// First page of the allocation the mapping covers.
    pub page_index: u64,
    /// The address `NV_ESC_RM_MAP_MEMORY` returned.
    pub address: u64,
    pub size: u64,
    /// The request's offset, rounded down to a page.
    pub offset: u64,
    /// The pages covered: base address and length.
    pub area_base: u64,
    pub area_size: u64,
    /// `NVOS33_FLAGS_CACHING_TYPE` of the request after the dispatcher (6 default).
    pub caching: u32,
}

/// Capability minors for [`OsMemory::acquire_cap`], matching `NV_RM_CAP_SYS_SMC_*`
/// (`os/capability.h:34-35`, `os.c:4908-4909, 5030-5039`) and `/dev/nvidia-caps` minors.
pub const CAP_MINOR_MIG_CONFIG: u32 = 1;
pub const CAP_MINOR_MIG_MONITOR: u32 = 2;

/// The operating-system side of memory objects: the functions of the open kernel interface
/// layer the original calls on these paths, plus the two hardware operations of this slice.
pub trait OsMemory {
    /// Current P4 CE shim configuration, via the retained device-node BAR0 reader.
    fn gp104_ce_config(&mut self, _gpu: u32) -> Option<u32> {
        None
    }

    /// `nv_alloc_pages` of `count` 4 KiB pages in granules of `page` bytes (zeroed,
    /// encrypted as the host is; `node` is a NUMA node or -1).
    fn alloc_pages(
        &mut self,
        gpu: u32,
        count: u64,
        page: u64,
        contiguous: bool,
        cache: u32,
        node: i32,
    ) -> Result<OsToken, NvStatus>;
    /// `nv_free_pages`.
    fn free_pages(&mut self, gpu: u32, pages: OsToken, count: u64, contiguous: bool, cache: u32);
    /// The GPU's RM User Shared Data buffer of `count` pages (`gpuCreateRusdMemory_IMPL`): zeroed, contiguous and
    /// seen by GSP-RM and by userspace mappings without a sync. Released with [`Self::free_pages`]. A provider
    /// without such memory hands out ordinary contiguous pages (the default).
    fn alloc_shared_data(&mut self, gpu: u32, count: u64) -> Result<OsToken, NvStatus> {
        self.alloc_pages(gpu, count, 0x1000, true, 0, -1)
    }
    /// Retains one RM-object reference on a driver-owned shared `OsToken` (e.g. RUSD buffer).
    fn retain_shared_pages(&mut self, _pages: OsToken) -> NvStatus {
        status::NOT_SUPPORTED
    }
    /// Drops one RM-object reference on a driver-owned shared `OsToken` without marking the
    /// underlying driver allocation as freed.
    fn release_shared_pages(&mut self, _pages: OsToken) {}
    /// Leaves `pages` allocated for good: a device may still write them, so no later path, module unload
    /// included, may hand them back.
    fn abandon_pages(&mut self, _gpu: u32, _pages: OsToken) {}
    /// `nv_alloc_kernel_mapping` of `size` bytes from the start of the allocation.
    fn kernel_map(&mut self, gpu: u32, pages: OsToken, size: u64) -> Result<(), NvStatus>;
    /// The address of the kernel mapping [`Self::kernel_map`] made. A provider that does
    /// not track one answers NOT_SUPPORTED (the default).
    fn kernel_address(&mut self, _pages: OsToken) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// `nv_free_kernel_mapping`.
    fn kernel_unmap(&mut self, gpu: u32, pages: OsToken);
    /// `nv_alloc_user_mapping`: the address `NV_ESC_RM_MAP_MEMORY` returns (in the open
    /// layer the physical address of the page plus the offset).
    fn user_map(
        &mut self,
        pages: OsToken,
        page_index: u64,
        page_offset: u32,
        size: u64,
        protection: u32,
    ) -> Result<u64, NvStatus>;
    /// `nv_free_user_mapping`.
    fn user_unmap(&mut self, pages: OsToken, address: u64);
    /// `os_match_mmap_offset`: the page of the allocation at this address.
    fn match_offset(&mut self, pages: OsToken, address: u64) -> Option<u64>;
    /// `nv_add_mapping_context_to_file` on the control node's state.
    fn add_context(&mut self, context: &MappingContext) -> NvStatus;
    /// `os_lock_user_pages`.
    fn lock_user_pages(
        &mut self,
        address: u64,
        count: u64,
        writable: bool,
    ) -> Result<OsToken, NvStatus>;
    /// `os_unlock_user_pages`.
    fn unlock_user_pages(&mut self, lock: OsToken, count: u64, writable: bool);
    /// `os_lookup_user_io_memory`, asked when the pinning answers INVALID_ADDRESS.
    fn lookup_user_io(&mut self, address: u64, count: u64) -> NvStatus;
    /// `nv_register_user_pages` for a pinned range; `unprotected` asks for memory that
    /// is not encrypted (NVOS02 MEMORY_PROTECTION UNPROTECTED).
    fn register_user_pages(
        &mut self,
        gpu: u32,
        lock: OsToken,
        count: u64,
        unprotected: bool,
    ) -> Result<OsToken, NvStatus>;
    /// `nv_unregister_user_pages`.
    fn unregister_user_pages(&mut self, gpu: u32, pages: OsToken, count: u64);
    /// Page-table memory for the range `[base, base + size)` of an address space, for a
    /// reservation that is neither lazy nor externally managed (`mmuWalkReserveEntries`,
    /// from the memory manager's page-level pools, which are framebuffer memory).
    fn reserve_page_tables(&mut self, gpu: u32, base: u64, size: u64) -> NvStatus;
    /// Hardware: the three cache operations the original issues when GPU-cacheable system
    /// memory is released (BAR0 0x70000, 0x70010 and 0x70004 each written 1 and polled).
    fn flush_gpu_cache(&mut self, gpu: u32);
    /// Resolves a POSIX file descriptor in the calling process to the `owner` token of the
    /// `/dev/nvidiactl` file it refers to, or `None` if invalid or not a control node file.
    fn ctl_fd_owner(&self, _fd: i32) -> Option<u64> {
        None
    }
    /// The global (init-namespace) process id `pid` as the calling task's PID namespace
    /// sees it (`os_find_ns_pid`: `pid_vnr`), or 0 when that namespace cannot see it.
    fn caller_ns_pid(&self, pid: u32) -> u32 {
        pid
    }
    /// Validates and retains a `/dev/nvidia-caps` file descriptor for `minor`
    /// (`osRmCapAcquire` / `nv_cap_validate_and_dup_fd`, `os.c:4992-5073`, `nv-caps.c:506-559`).
    /// Returns `Err(status::NOT_SUPPORTED)` when `nvidia-caps` is not registered so callers can
    /// fall back to the admin-only check (`mig_config_session.c:71-78`).
    fn acquire_cap(&mut self, _minor: u32, _fd: i32) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Releases a capability token previously returned by [`Self::acquire_cap`]
    /// (`osRmCapRelease`, `os.c:4894-4905`). Token `0` is a no-op.
    fn release_cap(&mut self, _token: u64) {}
    /// Hardware: a CPU mapping of video memory through BAR1 (`kbusMapFbAperture`); the
    /// address `NV_ESC_RM_MAP_MEMORY` returns.
    fn map_video(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        descriptor: i32,
    ) -> Result<u64, NvStatus>;
    /// Dynamic-BAR1-aware variant of [`Self::map_video`] returning `(address, bar1_cookie, owner)`
    /// (`bar1_cookie == 0` on static-identity GPUs). `owner` is the token of the device file that
    /// holds the mmap record, from the same lookup that made it: a user BAR1 map leaves a record
    /// on that file which outlives `NV_ESC_RM_UNMAP_MEMORY` and the free of the object, so the
    /// caller pins the memory for that file. 0: no per-file record (a dynamic BAR1 map).
    fn map_video_with_cookie(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        _read_only: bool,
        descriptor: i32,
    ) -> Result<(u64, u64, u64), NvStatus> {
        self.map_video(gpu, offset, length, descriptor)
            .map(|addr| (addr, 0, 0))
    }
    /// Hardware: a CPU mapping of discontiguous (`scatter_id != 0`) video memory segments
    /// through BAR1 into a single contiguous user VMA.
    fn map_video_scatter(
        &mut self,
        _gpu: u32,
        _extents: &[Extent],
        _descriptor: i32,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Dynamic-BAR1-aware variant of [`Self::map_video_scatter`] returning
    /// `(address, bar1_cookie, owner)`, the `owner` as [`Self::map_video_with_cookie`].
    fn map_video_scatter_with_cookie(
        &mut self,
        gpu: u32,
        extents: &[Extent],
        _read_only: bool,
        descriptor: i32,
    ) -> Result<(u64, u64, u64), NvStatus> {
        self.map_video_scatter(gpu, extents, descriptor)
            .map(|addr| (addr, 0, 0))
    }
    /// Hardware: the end of such a mapping.
    fn map_pascal_userd(
        &mut self,
        _gpu: u32,
        _address: u64,
        _length: u64,
        _descriptor: i32,
        _owner: u64,
        _block: u32,
    ) -> Result<(u64, u64), NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unmap_pascal_userd(&mut self, _cookie: u64) {}
    fn unmap_video(&mut self, gpu: u32, address: u64);
    /// Dynamic-BAR1-aware variant of [`Self::unmap_video`] receiving the immutable `bar1_cookie`
    /// so `NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO` (`0x5e`) rewriting `address` never loses teardown state.
    fn unmap_video_cookie(&mut self, gpu: u32, address: u64, _bar1_cookie: u64) {
        self.unmap_video(gpu, address);
    }
    /// Hardware: a *kernel* CPU mapping of video memory through BAR1, for a kernel client
    /// with no device-node file (`nvidia-modeset`). The address is a kernel virtual
    /// address, unlike [`Self::map_video`], which returns the BAR1 physical address for a
    /// user `mmap`. A provider without one answers NOT_SUPPORTED (the default).
    fn kernel_map_video(&mut self, _gpu: u32, _offset: u64, _length: u64) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Dynamic-BAR1-aware variant of [`Self::kernel_map_video`] returning `(va, bar1_cookie)`.
    fn kernel_map_video_with_cookie(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        _read_only: bool,
    ) -> Result<(u64, u64), NvStatus> {
        self.kernel_map_video(gpu, offset, length)
            .map(|addr| (addr, 0))
    }
    /// Live `(avail_bytes, max_contiguous_avail_bytes)` of a dynamic BAR1 aperture for
    /// `0x2080_1301` / `0x2080_1303` (`BAR1_AVAIL_SIZE` / `BAR1_MAX_CONTIGUOUS_AVAIL_SIZE`),
    /// or `None` when BAR1 uses a static 1:1 identity map.
    fn bar1_aperture_stats(&self, _gpu: u32) -> Option<(u64, u64)> {
        None
    }
    /// Hardware: the end of a kernel BAR1 mapping made by [`Self::kernel_map_video`].
    fn kernel_unmap_video(&mut self, _gpu: u32, _address: u64) {}
    /// Hardware: a CPU mapping of a BAR0 register window (`0xc361` usermode doorbell or
    /// `0x90e6` PMC page); returns the physical address (`BAR0 + offset`) and attaches an
    /// IO mapping context to `descriptor` (the device-node file).
    fn map_register(
        &mut self,
        _gpu: u32,
        _offset: u64,
        _length: u64,
        _write_only: bool,
        _descriptor: i32,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Hardware: a CPU mapping of the doorbell page in BAR1 (Hopper and later), byte `offset` into it. There its write
    /// stays behind the client's earlier writes to BAR1 (USERD, pushbuffer), which a write to BAR0 can overtake inside
    /// the GPU. An error: there is none, use the BAR0 one.
    fn map_doorbell(
        &mut self,
        _gpu: u32,
        _offset: u64,
        _length: u64,
        _descriptor: i32,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Hardware: the end of a BAR0 register-window mapping.
    fn unmap_register(&mut self, _gpu: u32, _address: u64) {}
    /// Returns `true` when [`Self::kernel_write`] already performs bounded timed retries on
    /// `BUSY_RETRY` (as in production `KernelOs`), so callers make a single attempt instead of
    /// multiplying retry loops while holding the RMAPI node mutex.
    fn kernel_write_retries_busy(&self) -> bool {
        false
    }
    /// Stores `bytes` at byte `offset` of a page allocation through its kernel mapping
    /// (`memdescGetKernelMapping`, else `memmgrMemBeginTransfer`/`EndTransfer`): how the
    /// channel code writes a notification record into a client's notifier (0xc36f0108,
    /// `kchannelUpdateNotifierMem_IMPL`). A provider without that access answers
    /// NOT_SUPPORTED, which is the default.
    fn kernel_write(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
        _bytes: &[u8],
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }
    /// Reads `bytes.len()` bytes from byte `offset` of a page allocation through its kernel
    /// mapping (`memdescGetKernelMapping`), or answers `NOT_SUPPORTED` if unavailable.
    fn kernel_read(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
        _bytes: &mut [u8],
    ) -> NvStatus {
        status::NOT_SUPPORTED
    }
    /// Checks whether `[offset, offset + len)` of `pages` supports atomic compare-and-exchange
    /// (`kernel_cmpxchg_u64` / `kernel_cmpxchg_u32`) without bounce-buffer or non-coherent DMA
    /// synchronization hazards. Providers implementing CAS must override this alongside
    /// `kernel_cmpxchg_*`; the default returns `Err(status::NOT_SUPPORTED)`.
    fn check_atomic_backing(
        &self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
        _len: u64,
    ) -> Result<(), NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Validates atomic CAS support on `[offset, offset + len)` of `pages` and pins the
    /// allocation against later bounced / non-coherent DMA mappings until a matching
    /// [`Self::unpin_atomic_backing`] call.
    ///
    /// Defaults to `Err(status::NOT_SUPPORTED)` so providers overriding
    /// [`Self::check_atomic_backing`] do not silently report a successful pin without blocking
    /// later incompatible DMA mappings. Providers with immutable backing may explicitly implement
    /// pinning by delegating to `check_atomic_backing`; providers with mutable DMA admission
    /// state (such as `KernelOs`) must implement matching `pin_atomic_backing` and
    /// `unpin_atomic_backing` methods.
    fn pin_atomic_backing(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
        _len: u64,
    ) -> Result<(), NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Releases one atomic-CAS pin acquired via [`Self::pin_atomic_backing`].
    fn unpin_atomic_backing(&mut self, _gpu: u32, _pages: OsToken) {}
    /// Atomically compares the 8-byte little-endian word at `offset` against `expected` and,
    /// if equal, replaces it with `desired`, returning the observed prior value.
    /// Providers must implement atomic compare-and-exchange explicitly; the default returns
    /// `NOT_SUPPORTED` instead of emulating CAS with a non-atomic read and write.
    fn kernel_cmpxchg_u64(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
        _expected: u64,
        _desired: u64,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Atomically compares the 4-byte little-endian word at `offset` against `expected` and,
    /// if equal, replaces it with `desired`, returning the observed prior value.
    /// Providers must implement atomic compare-and-exchange explicitly; the default returns
    /// `NOT_SUPPORTED` instead of emulating CAS with a non-atomic read and write.
    fn kernel_cmpxchg_u32(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
        _expected: u32,
        _desired: u32,
    ) -> Result<u32, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Reads a kernel-space `NVOS10_EVENT_KERNEL_CALLBACK_EX` (`{ func, arg }`) pair
    /// for class `0x7e` (`NV01_EVENT_KERNEL_CALLBACK_EX`) when invoked by a kernel caller.
    fn read_kernel_callback_ex(&self, _addr: u64) -> Option<(u64, u64)> {
        None
    }
    /// Notifies the OS/kernel layer that a kernel callback event registration (`0x78`/`0x7e`)
    /// is being destroyed so queued callbacks for `(client, handle)` can be neutralized/drained.
    fn cancel_kernel_event(&mut self, _gpu: u32, _client: u32, _handle: u32) {}
    /// Kernel-mode `NvRmMapMemory` (`NVOS33`, `caller.is_kernel()`) for system memory:
    /// maps the allocation into kernel virtual address space and returns `va + offset`.
    fn kernel_map_va(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
        _length: u64,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Kernel-mode `NvRmMapMemory` (`NVOS33`, `flags & 0x4000` `MEM_SPACE_USER`): return raw BAR1 CPU physical address.
    fn kernel_video_phys(
        &mut self,
        _gpu: u32,
        _offset: u64,
        _length: u64,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Dynamic-BAR1-aware variant of [`Self::kernel_video_phys`] returning `(phys, bar1_cookie)`.
    fn kernel_video_phys_with_cookie(
        &mut self,
        gpu: u32,
        offset: u64,
        length: u64,
        _read_only: bool,
    ) -> Result<(u64, u64), NvStatus> {
        self.kernel_video_phys(gpu, offset, length)
            .map(|addr| (addr, 0))
    }
    /// Reads an 8-byte little-endian value from a system-memory allocation at `offset`.
    fn kernel_read_u64(&self, _pages: OsToken, _offset: u64) -> Option<u64> {
        None
    }
    /// Reads an 8-byte little-endian value from an 8-byte aligned `offset` of `pages` using a
    /// single aligned volatile 64-bit load, preserving exact [`NvStatus`] error reporting (such as
    /// `NO_MEMORY` on lazy `vmap` failure, `BUSY_RETRY`, `INVALID_ARGUMENT`, `OBJECT_NOT_FOUND`).
    /// Providers must implement this method explicitly; the default returns `Err(status::NOT_SUPPORTED)`.
    fn kernel_read_u64_status(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Reads a 4-byte little-endian value from a 4-byte aligned `offset` of `pages` using a
    /// single aligned volatile 32-bit load, preserving exact [`NvStatus`] error reporting.
    /// Providers must implement this method explicitly; the default returns `Err(status::NOT_SUPPORTED)`.
    fn kernel_read_u32_status(
        &mut self,
        _gpu: u32,
        _pages: OsToken,
        _offset: u64,
    ) -> Result<u32, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Kernel-mode `NvRmMapMemory` (`NVOS33`) for BAR0 registers: `ioremap` and return kernel VA.
    fn kernel_map_register(
        &mut self,
        _gpu: u32,
        _offset: u64,
        _length: u64,
    ) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Kernel-mode `NvRmUnmapMemory` (`NVOS34`) for IO mappings (`ioremap`/`ioremap_wc`).
    fn kernel_unmap_io(&mut self, _address: u64) {}
    /// Resolves (and lazily DMA-maps for `gpu`) the 4 KiB-aligned GPU-visible address of
    /// `page_index` inside a system-memory allocation (`nv_rs_rmapi_os_page_dma`).
    fn page_dma(&mut self, _gpu: u32, _pages: OsToken, _page_index: u64) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    /// Signals an OS/RM notification handle associated with a deferred semaphore waiter.
    fn signal_event(&mut self, _notif_handle: u64) {}
    /// Posts a dataless OS event to the `nv_rs_rmapi_file*` token from `OsEvent::file`.
    fn post_os_event_file(&mut self, _file: u64) {}
}

/// The client-0 handles of [`Table::pin_object`] (`0xa000_0000 | n`).
pub const PIN_HANDLES: u32 = 0xa000_0000;

/// No operating-system side: page allocation and pinning are unavailable.
pub struct NoOs;
impl OsMemory for NoOs {
    fn alloc_pages(
        &mut self,
        _: u32,
        _: u64,
        _: u64,
        _: bool,
        _: u32,
        _: i32,
    ) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {}
    fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
    fn user_map(&mut self, _: OsToken, _: u64, _: u32, _: u64, _: u32) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn user_unmap(&mut self, _: OsToken, _: u64) {}
    fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
        None
    }
    fn add_context(&mut self, _: &MappingContext) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {}
    fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn register_user_pages(
        &mut self,
        _: u32,
        _: OsToken,
        _: u64,
        _: bool,
    ) -> Result<OsToken, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
    fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
        status::NOT_SUPPORTED
    }
    fn flush_gpu_cache(&mut self, _: u32) {}
    fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
        Err(status::NOT_SUPPORTED)
    }
    fn unmap_video(&mut self, _: u32, _: u64) {}
}

/// What a memory object holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backing {
    /// Frames of the physical memory allocator.
    Video {
        offset: u64,
        bytes: u64,
        page: u64,
        pte_kind: u8,
        /// `0` when physically contiguous at `offset..offset + bytes`; otherwise 1-based
        /// head slot index into [`Table::scatter_segments`].
        scatter_id: u32,
    },
    /// A BAR0 register window (`0xc361` VOLTA_USERMODE_A or `0x90e6` GF100_SUBDEVICE_MASTER).
    Register {
        offset: u64,
        bytes: u64,
        write_only: bool,
        /// The client asked for the doorbell in BAR1 (`NV_HOPPER_USERMODE_A_PARAMS.bBar1Mapping`).
        bar1: bool,
        /// `NV01_MEMORY_LOCAL_PRIVILEGED` (`0x3f`): non-admin clients may only map
        /// the 64 KiB register-compatibility window.
        compat_window: bool,
    },
    /// Pages of the operating system.
    System {
        pages: OsToken,
        contiguous: bool,
        cache: u32,
        gpu_cacheable: bool,
        kernel_mapped: bool,
        shared: bool,
        /// PTE kind the allocation chose (`memdescSetPteKind`); 0 or `0xfe` without a depth or
        /// stencil kind.
        pte_kind: u8,
    },
    /// A range of an address space (the 0x90f1 object `space`); no range when the
    /// original made the object without one. `pte_kind` records the virtual surface's
    /// PTE kind (`memmgrChooseKind_TU102` / `NVOS32_ATTR_FORMAT`) for `NVOS46_FLAGS` bit 3.
    /// `sparse` records `NVOS32_ALLOC_FLAGS_SPARSE` (`0x0400_0000`) so unmapped PDEs/PTEs
    /// in the range use MMU v2 `VOL=1, VALID=0` (`0x8`) instead of faulting.
    Virtual {
        space: u32,
        range: Option<Extent>,
        pte_kind: u8,
        page_size: u64,
        sparse: bool,
    },
    /// A sparse virtual range whose hardware retirement could not be confirmed while `dma_maps`
    /// could not allocate a retry record; quarantined by GPU + hardware-root identity
    /// `(space_pdb, space_id)` so no client sharing that root can reuse the VA range.
    QuarantinedVirtual {
        space_pdb: u64,
        space_id: u64,
        range: Extent,
    },
    /// Pinned user pages.
    UserPages {
        lock: OsToken,
        pages: OsToken,
        writable: bool,
    },
}

/// Returns `true` if a quarantined range keyed by `(obj_gpu, obj_pdb, obj_sid)` applies to a
/// target allocation on `(gpu, space_pdb, space_id)`.
///
/// On a shared native default root (`space_pdb == 0`), all clients on the same GPU share one
/// hardware page directory regardless of their per-Device software `space_id`. For distinct
/// explicit/SplitVAS roots (`space_pdb != 0`), matching requires the same root (and matching
/// nonzero `space_id` when both are known so recycled root addresses stay isolated).
pub fn hw_space_matches(
    obj_gpu: u32,
    obj_pdb: u64,
    obj_sid: u64,
    gpu: u32,
    space_pdb: u64,
    space_id: u64,
) -> bool {
    if obj_gpu != gpu {
        return false;
    }
    if obj_sid != 0 && space_id != 0 && obj_sid == space_id {
        return true;
    }
    if obj_pdb != space_pdb {
        return false;
    }
    if space_pdb != 0 && space_id != 0 && obj_sid != 0 {
        obj_sid == space_id
    } else {
        true
    }
}

/// Cached hardware VA-space root identity for a `Backing::Virtual`,
/// `Backing::QuarantinedVirtual`, or `reserves_va` [`DmaMapping`] entry.
/// Eliminates `O(|entries|)` `resolve_hw_root_in` scans from virtual allocation
/// (`0x4a`/`0x2b`), `MAP_MEMORY_DMA` (`0x57`), and sparse free (`0x29`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VirtRootStamp {
    pub gpu: u32,
    pub space_id: u64,
    pub space_pdb: u64,
    pub explicit_new: bool,
    pub stamped: bool,
    pub valid: bool,
}

impl VirtRootStamp {
    pub const UNSTAMPED: Self = Self {
        gpu: 0,
        space_id: 0,
        space_pdb: 0,
        explicit_new: false,
        stamped: false,
        valid: false,
    };

    pub const INVALID: Self = Self {
        gpu: 0,
        space_id: 0,
        space_pdb: 0,
        explicit_new: false,
        stamped: true,
        valid: false,
    };

    pub const fn resolved(gpu: u32, explicit_new: bool, space_pdb: u64, space_id: u64) -> Self {
        Self {
            gpu,
            space_id,
            space_pdb,
            explicit_new,
            stamped: true,
            valid: true,
        }
    }

    #[inline(always)]
    pub const fn in_sid_index(self) -> bool {
        self.stamped && self.valid && self.space_id != 0
    }

    #[inline(always)]
    pub const fn in_pdb_index(self) -> bool {
        self.stamped && self.valid && (self.space_pdb != 0 || !self.explicit_new)
    }

    #[inline(always)]
    pub const fn is_nosid_pdb(self) -> bool {
        self.stamped && self.valid && self.space_id == 0 && self.space_pdb != 0
    }

    #[inline(always)]
    pub const fn is_zero_sid(self) -> bool {
        self.stamped && self.valid && self.space_id == 0
    }
}

/// Returns `true` when two resolved VA-space roots share the same hardware page-table
/// root on the same GPU (matching `gpu::hw_root_matches`).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn virt_root_matches(
    a_gpu: u32,
    a_explicit_new: bool,
    a_pdb: u64,
    a_sid: u64,
    b_gpu: u32,
    b_explicit_new: bool,
    b_pdb: u64,
    b_sid: u64,
) -> bool {
    if a_gpu != b_gpu {
        return false;
    }
    if a_sid != 0 && b_sid != 0 && a_sid == b_sid {
        return true;
    }
    if (a_explicit_new && a_pdb == 0) || (b_explicit_new && b_pdb == 0) {
        return false;
    }
    hw_space_matches(a_gpu, a_pdb, a_sid, b_gpu, b_pdb, b_sid)
}

#[inline(always)]
pub(crate) fn space_sid_key(gpu: u32, space_id: u64) -> (u32, u32) {
    (
        gpu.wrapping_mul(0x9e37_79b1) ^ ((space_id >> 32) as u32),
        space_id as u32,
    )
}

#[inline(always)]
pub(crate) fn space_pdb_key(gpu: u32, space_pdb: u64) -> (u32, u32) {
    (
        gpu.wrapping_mul(0x85eb_ca77) ^ ((space_pdb >> 32) as u32),
        space_pdb as u32,
    )
}

#[inline(always)]
fn sparse_ext_key(gpu: u32, ext: Extent) -> (u32, u32) {
    let k0 = gpu.wrapping_mul(0x9e37_79b1)
        ^ ((ext.base >> 32) as u32)
        ^ ((ext.last >> 32) as u32).rotate_left(13);
    let k1 = (ext.base as u32) ^ (ext.last as u32).rotate_left(7);
    (k0, k1)
}

pub const ATTR2_PROTECTION_DEVICE_READ_ONLY: u32 = 1 << 23;

/// One memory object (the resource server holds its handle).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Object {
    pub client: u32,
    pub handle: u32,
    pub gpu: u32,
    /// Bytes of the object (`Memory::Length`).
    pub size: u64,
    pub backing: Backing,
    /// The ThirdPartyP2P object the video memory is registered with (0x503c0104).
    pub p2p: u32,
    /// True when allocated with `NVOS32_ATTR2_PROTECTION_DEVICE_READ_ONLY`.
    pub device_read_only: bool,
    /// True when created via `NV_ESC_RM_DUP_OBJECT`; freeing does not release backing storage.
    pub duped: bool,
}

/// Whether a GPU map of `backing` with `flags` gets read-only PTEs. `flags` are NVOS46 flags
/// (`NV_ESC_RM_MAP_MEMORY_DMA`, and the `0x00fe` MAP op `dmaFlags`, ctrl00fe.h:47); ACCESS is
/// bits 1:0 (0 READ_WRITE, 1 READ_ONLY, 2 WRITE_ONLY). Pinned user pages without write access
/// (NVOS02 USER_READ_ONLY) are DEVICE_READ_ONLY (stock `os_desc_mem.c:75-86`): any ACCESS but
/// READ_ONLY is INVALID_ARGUMENT (`mapping.c:177`).
pub fn dma_map_read_only(backing: &Backing, flags: u32) -> Result<bool, NvStatus> {
    let read_only = flags & 3 == 1;
    if !read_only
        && matches!(
            backing,
            Backing::UserPages {
                writable: false,
                ..
            }
        )
    {
        return Err(status::INVALID_ARGUMENT);
    }
    Ok(read_only)
}

/// How a video memory object counts in `NV2080_CTRL_GPU_PID_INFO_VIDEO_MEMORY_USAGE_DATA`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VideoShare {
    /// The only object on its memory: `memPrivate`.
    Private,
    /// Shared, and this object allocated it (`isMemDescOwner`): `memSharedOwned`.
    Owned,
    /// Shared, and this object is a duplicate: `memSharedDuped`.
    Duped,
}

/// One CPU mapping `NV_ESC_RM_MAP_MEMORY` made (the resource server's `RsCpuMapping`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    pub client: u32,
    pub memory: u32,
    /// GPU owning this mapping (needed to release dynamic BAR1 cookies on channel USERD unmap/free
    /// where no `memory::Object` exists in `Table`).
    pub gpu: u32,
    /// The address the request returned; `NV_ESC_RM_UNMAP_MEMORY` names the mapping by it.
    pub address: u64,
    pub video: bool,
    /// True when created by a kernel caller (e.g. `kernel_map_register` / `kernel_map_va`).
    pub kernel: bool,
    /// True for kernel `NVOS33_FLAGS_MEM_SPACE_USER` (`0x4000`) mappings that returned a raw
    /// BAR1 physical address without calling `ioremap_wc`.
    pub phys_only: bool,
    /// True when the mapping is a kernel `ioremap` of a video/register aperture with no
    /// object-table entry to look up at unmap (channel USERD through `kernel_map_video`).
    pub kernel_io: bool,
    /// GPU file's unique USERD VMA key; zero for other mappings.
    pub userd_cookie: u64,
    /// Immutable dynamic BAR1 VA reservation cookie (`0` for static-identity or non-video mappings).
    /// Stored separately from `address` so `NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO` (`0x5e`) never
    /// corrupts BAR1 teardown.
    pub bar1_cookie: u64,
}

impl Mapping {
    /// True when this video/BAR1 mapping owns a kernel `ioremap` virtual address that must be
    /// released with [`OsMemory::kernel_unmap_io`].
    pub const fn has_kernel_io(&self) -> bool {
        (self.kernel && !self.phys_only) || self.kernel_io
    }
}

/// Releases one video/BAR1 CPU mapping in strict hardware teardown order: unmap any kernel
/// `ioremap_wc` virtual mapping BEFORE releasing dynamic BAR1 PTEs and VA space.
pub fn release_video_mapping(os: &mut dyn OsMemory, gpu: u32, mapping: &Mapping) {
    if mapping.userd_cookie != 0 {
        os.unmap_pascal_userd(mapping.userd_cookie);
        return;
    }
    let target_gpu = if gpu != 0 { gpu } else { mapping.gpu };
    if mapping.has_kernel_io() {
        os.kernel_unmap_io(mapping.address);
    }
    if mapping.bar1_cookie != 0 || !mapping.kernel {
        os.unmap_video_cookie(target_gpu, mapping.address, mapping.bar1_cookie);
    }
}

/// One dynamic GPU VA mapping created by `NV_ESC_RM_MAP_MEMORY_DMA` (`0x57`) on an
/// un-ranged virtual memory handle (e.g. `0x70` `NV01_MEMORY_VIRTUAL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaMapping {
    pub client: u32,
    pub space: u32,
    pub dma: u32,
    pub memory: u32,
    pub base: u64,
    pub last: u64,
    /// Actual installed DMA byte span (may be smaller than `last - base + 1` when clamped
    /// to a ranged virtual object or padded for VA reservation alignment).
    pub mapped_size: u64,
    /// True when this dynamic DMA mapping owns/reserves VA space directly (e.g. un-ranged `0x70`
    /// `NV01_MEMORY_VIRTUAL`); false for sub-mappings inside an already-ranged `Backing::Virtual`.
    pub reserves_va: bool,
    /// The GPU whose one RM default page directory holds the PTEs (a GPU without GSP-RM maps every client
    /// there); `None` when each client has its own directory or no PTEs were written.
    pub shared_gpu: Option<(u32, u64)>,
    /// Resolved owning GPU id for O(1) VA-space matching.
    pub gpu: u32,
    /// Resolved monotonic VA-space identity (`SpaceEntry::space_id` or `Entry::default_space_id`).
    pub space_id: u64,
    /// Resolved page-directory physical root address (`0` if native default root or unbound).
    pub space_pdb: u64,
    /// True when backed by an explicit `Constructed::New` SplitVAS (`0x90f1`).
    pub explicit_new: bool,
    /// True when `(gpu, space_id, space_pdb, explicit_new)` has been stamped.
    pub root_stamped: bool,
    /// True when root resolution succeeded.
    pub root_valid: bool,
}

impl DmaMapping {
    #[inline(always)]
    pub const fn root_stamp(&self) -> VirtRootStamp {
        VirtRootStamp {
            gpu: self.gpu,
            space_id: self.space_id,
            space_pdb: self.space_pdb,
            explicit_new: self.explicit_new,
            stamped: self.root_stamped,
            valid: self.root_valid,
        }
    }
}

pub const OBJECTS: usize = 2560;
pub const MAPPINGS: usize = 3072;

/// The memory objects and CPU mappings of a node.
pub struct Table<A: RmAlloc = DefaultAlloc> {
    pub objects: Slab<Object, 0, A>,
    /// O(1) chained hash index over `objects` keyed by `(client, handle)`.
    obj_index: HandleIndex<A>,
    /// O(1) chained hash index over `objects` keyed by `backing_index_key(gpu, backing)`.
    backing_index: HandleIndex<A>,
    /// Count of live `objects` whose `backing_index_key` is `Some`.
    backing_objects_live: usize,
    object_ids: ObjectIdentities<A>,
    /// Per-`objects`-slot count of live `dma_mappings` referencing that object (as `dma` or
    /// `memory`), allowing `remove()` to skip scanning `dma_mappings` when zero.
    dma_refs: DynVec<u32, A>,
    dma_refs_disabled: bool,
    /// Per-`objects`-slot cached VA-space root stamp for `Backing::Virtual` and
    /// `Backing::QuarantinedVirtual` objects.
    virt_stamps: DynVec<VirtRootStamp, A>,
    virt_stamps_disabled: bool,
    /// O(1) chained hash index over stamped ranged virtual & quarantined objects with `space_id != 0`.
    virt_by_sid: HandleIndex<A>,
    virt_sid_live: usize,
    /// O(1) chained hash index over stamped ranged virtual & quarantined objects with `space_pdb != 0 || !explicit_new`.
    virt_by_pdb: HandleIndex<A>,
    virt_pdb_live: usize,
    /// Slot indices of ranged `Backing::Virtual` objects inserted without a stamp (drained lazily).
    virt_unstamped: DynVec<u32, A>,
    virt_unstamped_overflow: bool,
    /// Count of stamped virtual/quarantined objects with `space_id == 0 && space_pdb != 0`.
    virt_nosid_pdb_live: usize,
    /// Count of stamped virtual/quarantined objects with `space_id == 0`.
    virt_zero_sid_live: usize,
    /// O(1) chained hash index over live (`handle != 0`) `FLAG_SPARSE` ranged virtual objects.
    sparse_virt_index: HandleIndex<A>,
    sparse_virt_live: usize,
    /// O(1) chained hash index over stamped `reserves_va` `dma_mappings` with `space_id != 0`.
    dma_va_by_sid: HandleIndex<A>,
    dma_va_sid_live: usize,
    /// O(1) chained hash index over stamped `reserves_va` `dma_mappings` with `space_pdb != 0 || !explicit_new`.
    dma_va_by_pdb: HandleIndex<A>,
    dma_va_pdb_live: usize,
    /// Slot indices of `reserves_va` `dma_mappings` inserted without a stamp (drained lazily).
    dma_va_unstamped: DynVec<u32, A>,
    dma_va_unstamped_overflow: bool,
    /// Count of stamped `reserves_va` `dma_mappings` with `space_id == 0 && space_pdb != 0`.
    dma_va_nosid_pdb_live: usize,
    /// Count of stamped `reserves_va` `dma_mappings` with `space_id == 0`.
    dma_va_zero_sid_live: usize,
    /// Reusable off-stack slot scratch for PDB late-bind refresh without stack temporaries.
    refresh_slot_scratch: DynVec<u32, A>,
    pub mappings: Slab<Mapping, 0, A>,
    /// O(1) chained hash index over `mappings` keyed by `(client, memory)`.
    mapping_index: HandleIndex<A>,
    /// Count of live CPU mappings in `mappings`.
    mappings_live: usize,
    pub dma_mappings: Slab<DmaMapping, 0, A>,
    /// O(1) chained hash index over `dma_mappings` keyed by `(client, dma_base_key(base))`.
    dma_index: HandleIndex<A>,
    pub last_unmap_dma_size: u64,
    /// Backings currently pinned by in-flight FD export slots (prevents premature release
    /// when the exporting handle is freed before the peer imports the FD).
    export_pins: Slab<(u32, Backing), 0, A>,
    /// `(file owner, gpu, backing)` of user BAR1 video maps. The OS keeps the mmap record
    /// of such a map on the device file until that file is released, so the frames stay
    /// out of the allocator until then.
    cpu_map_pins: Slab<(u64, u32, Backing), 0, A>,
    /// O(1) chained hash index over `export_pins` keyed by `backing_index_key(gpu, backing)`.
    export_pin_index: HandleIndex<A>,
    /// Count of live `export_pins` whose `backing_index_key` is `Some`.
    export_pins_live: usize,
    /// Physical segment chains for non-contiguous video allocations (`scatter_id != 0`).
    scatter_segments: Slab<ScatterSegment, 0, A>,
    scratch: DynVec<Extent, A>,
    scatter_id_scratch: DynVec<u32, A>,
    /// Per-GPU retired 4 KiB physical VRAM page byte addresses (from InfoROM `PBL`, #1683).
    retired_pages: DynVec<(u32, u64), A>,
    /// Cached sorted, disjoint, maximally-merged occupied video extents for `video_cache_gpu`.
    /// When `video_cache_valid` is true, `video_cache[..video_cache_len]` matches the exact
    /// output of `collect_video_extents + sort_extents_by_base + merge_sorted_extents`.
    video_cache_gpu: u32,
    video_cache_valid: bool,
    video_cache_len: usize,
    video_cache: DynVec<Extent, A>,
    /// Duplicate/overlapping video extents (e.g. Wayland DMA-BUF swapchain dupes/pins) kept
    /// separately so freeing unrelated allocations or dupes never triggers a full cache rebuild.
    video_aliases: DynVec<Extent, A>,
    video_aliases_len: usize,
    video_aliases_overflow: bool,
    /// 4-slot LRU cache of sorted, disjoint, maximally-merged occupied virtual extents per
    /// `(client, space)` covering `Backing::Virtual` + `reserves_va` `dma_mappings`.
    virt_caches: [VirtCacheSlot<A>; VIRT_CACHE_SLOTS],
    virt_cache_tick: u64,
    /// GPUs whose frees scrub on the CE. Stays set after the spans drain, so a clean grant
    /// does not fall back to an alloc-time zero.
    scrub_gpus: DynVec<u32, A>,
    /// A disarm closed this gpu. A later boot must not arm it: frames freed while the
    /// CE was down are not in the span list.
    scrub_closed: DynVec<u32, A>,
    /// A waited teardown dropped this gpu's channel without closing it. Frees until
    /// the next boot are parked here, not granted Clean. Not set for a gpu that was
    /// never armed (pre-GSP keeps the async scrub path).
    scrub_dropped: DynVec<u32, A>,
    /// This load queued a zero of every free frame of the gpu's client heap. Until then
    /// an armed gpu grants Fallback: a new table has no record of what an earlier load,
    /// another driver, or a never-armed gpu left in VRAM. Removing or suspending the gpu
    /// clears its entry ([`Self::forget_heap_zeroed`]).
    scrub_heap_zeroed: DynVec<u32, A>,
    /// `scrub_closed` could not record another gpu. Every later arm fails closed.
    scrub_close_overflow: bool,
    /// GPUs whose scrub channel may still be writing. Every video alloc fails closed until
    /// the id is cleared. Cap 32, same as `scrub_gpus`.
    scrub_hold: DynVec<u32, A>,
    /// The hold list could not record another gpu. Every video alloc fails closed.
    scrub_hold_overflow: bool,
    /// Frames with SCRUBBING set. A frame is allocatable only when this and the occupied
    /// set are both clear (spec 5.2 lines 697-698).
    scrub_spans: Slab<ScrubSpan, 0, A>,
    /// Occupied extents plus still-scrubbing frames, for one placement decision.
    scrub_block: DynVec<Extent, A>,
    scrub_block_len: usize,
    /// Probe: spans whose fence this value has reached are left out of `scrub_block`.
    scrub_hide: Option<u32>,
    /// VRAM ranges a live or quarantined dynamic BAR1 translation still reaches on
    /// `bar1_pins_gpu` (#1272), loaded by [`Self::load_bar1_pins`]. They are occupied for
    /// every placement on that gpu, Clean or Fallback, until the next load replaces them.
    bar1_pins: DynVec<Extent, A>,
    bar1_pins_gpu: u32,
    /// nvidia_rs: the last handle [`Table::pin_object`] gave (low 28 bits).
    next_pin: u32,
    #[cfg(test)]
    pub pin_export_calls: usize,
}

impl<A: RmAlloc> Default for Table<A> {
    fn default() -> Self {
        Self::new()
    }
}

/// Canonical identity check for whether two memory objects share the same underlying
/// OS pages, pinned user range, or GPU VRAM extent.
/// Bytes of a compute object's MMIO mapping (`RM_PAGE_SIZE` in `kgrobjSetComputeMmio`).
pub const COMPUTE_MMIO_BYTES: u64 = 0x1000;
/// `NV_MMU_PTE_KIND_SMSKED_MESSAGE` in the Volta numbering the mapping path translates
/// (`0xca`, `0x0f` from Turing on, see [`resolve_mapping_pte_kind`]).
pub const KIND_SMSKED_MESSAGE_VOLTA: u8 = 0xca;

/// True for a video backing of zero bytes: it names no frames, so there is nothing to pin,
/// scrub or release (a compute object's MMIO page).
pub const fn backing_is_empty(backing: Backing) -> bool {
    matches!(backing, Backing::Video { bytes: 0, .. })
}

pub fn backing_shares_resource(gpu_a: u32, a: Backing, gpu_b: u32, b: Backing) -> bool {
    match (a, b) {
        (Backing::System { pages: pa, .. }, Backing::System { pages: pb, .. }) => {
            pa != 0 && pa == pb
        }
        (Backing::UserPages { lock: la, .. }, Backing::UserPages { lock: lb, .. }) => {
            la != 0 && la == lb
        }
        (
            Backing::Video {
                offset: oa,
                bytes: ba,
                scatter_id: sa,
                ..
            },
            Backing::Video {
                offset: ob,
                bytes: bb,
                scatter_id: sb,
                ..
            },
        ) => gpu_a == gpu_b && ba != 0 && oa == ob && ba == bb && sa == sb,
        _ => false,
    }
}

/// Pure hash key matching the exact fields compared by [`backing_shares_resource`].
/// Returns `None` iff `backing_shares_resource` is guaranteed to return `false` against any backing.
#[inline(always)]
fn backing_index_key(gpu: u32, backing: Backing) -> Option<(u32, u32)> {
    match backing {
        Backing::System { pages, .. } if pages != 0 => {
            Some((1u32 ^ ((pages >> 32) as u32), pages as u32))
        }
        Backing::UserPages { lock, .. } if lock != 0 => {
            Some((2u32 ^ ((lock >> 32) as u32), lock as u32))
        }
        Backing::Video {
            offset,
            bytes,
            scatter_id,
            ..
        } if bytes != 0 => {
            let k0 = gpu.wrapping_mul(0x9e37_79b1)
                ^ ((offset >> 32) as u32)
                ^ scatter_id.rotate_left(13);
            let k1 = (offset as u32) ^ (bytes as u32).rotate_left(7) ^ ((bytes >> 32) as u32);
            Some((k0, k1))
        }
        _ => None,
    }
}

impl<A: RmAlloc> Table<A> {
    pub const fn new() -> Self {
        Self {
            objects: Slab::new(),
            obj_index: HandleIndex::new(),
            backing_index: HandleIndex::new(),
            backing_objects_live: 0,
            object_ids: ObjectIdentities::new(),
            dma_refs: DynVec::new(),
            dma_refs_disabled: false,
            virt_stamps: DynVec::new(),
            virt_stamps_disabled: false,
            virt_by_sid: HandleIndex::new(),
            virt_sid_live: 0,
            virt_by_pdb: HandleIndex::new(),
            virt_pdb_live: 0,
            virt_unstamped: DynVec::new(),
            virt_unstamped_overflow: false,
            virt_nosid_pdb_live: 0,
            virt_zero_sid_live: 0,
            sparse_virt_index: HandleIndex::new(),
            sparse_virt_live: 0,
            dma_va_by_sid: HandleIndex::new(),
            dma_va_sid_live: 0,
            dma_va_by_pdb: HandleIndex::new(),
            dma_va_pdb_live: 0,
            dma_va_unstamped: DynVec::new(),
            dma_va_unstamped_overflow: false,
            dma_va_nosid_pdb_live: 0,
            dma_va_zero_sid_live: 0,
            refresh_slot_scratch: DynVec::new(),
            mappings: Slab::new(),
            mapping_index: HandleIndex::new(),
            mappings_live: 0,
            dma_mappings: Slab::new(),
            dma_index: HandleIndex::new(),
            last_unmap_dma_size: 0,
            export_pins: Slab::new(),
            cpu_map_pins: Slab::new(),
            export_pin_index: HandleIndex::new(),
            export_pins_live: 0,
            scatter_segments: Slab::new(),
            scratch: DynVec::new(),
            scatter_id_scratch: DynVec::new(),
            retired_pages: DynVec::new(),
            video_cache_gpu: 0,
            video_cache_valid: false,
            video_cache_len: 0,
            video_cache: DynVec::new(),
            video_aliases: DynVec::new(),
            video_aliases_len: 0,
            video_aliases_overflow: false,
            virt_caches: [
                VirtCacheSlot::new(),
                VirtCacheSlot::new(),
                VirtCacheSlot::new(),
                VirtCacheSlot::new(),
            ],
            virt_cache_tick: 0,
            scrub_gpus: DynVec::new(),
            scrub_closed: DynVec::new(),
            scrub_dropped: DynVec::new(),
            scrub_heap_zeroed: DynVec::new(),
            scrub_close_overflow: false,
            scrub_hold: DynVec::new(),
            scrub_hold_overflow: false,
            scrub_spans: Slab::new(),
            scrub_block: DynVec::new(),
            scrub_block_len: 0,
            scrub_hide: None,
            bar1_pins: DynVec::new(),
            bar1_pins_gpu: 0,
            next_pin: 0,
            #[cfg(test)]
            pin_export_calls: 0,
        }
    }

    /// Releases the scatter segment chain owned by `scatter_id` (no-op if `0`).
    pub fn free_scatter_id(&mut self, scatter_id: u32) {
        if scatter_id != 0 {
            free_scatter_chain(&mut self.scatter_segments, scatter_id);
        }
    }

    /// Releases the scatter segment chain of a video backing when its last reference drops.
    pub fn release_video_scatter(&mut self, backing: Backing) {
        if let Backing::Video { scatter_id, .. } = backing {
            self.free_scatter_id(scatter_id);
        }
    }

    /// Number of currently live scatter segment slots (for leak checks in tests).
    #[cfg(test)]
    pub fn scatter_segment_count(&self) -> usize {
        self.scatter_segments.iter().flatten().count()
    }

    /// Resolves `byte_off` within a `Backing::Video` object to `(phys_addr, seg_avail)`,
    /// where `seg_avail` is the remaining contiguous bytes from `phys_addr` in that segment.
    pub fn video_phys_at(&self, object: &Object, byte_off: u64) -> Option<(u64, u64)> {
        let Backing::Video {
            offset,
            bytes,
            scatter_id,
            ..
        } = object.backing
        else {
            return None;
        };
        let rem = bytes.checked_sub(byte_off)?;
        if rem == 0 {
            return None;
        }
        if scatter_id == 0 {
            return Some((offset.checked_add(byte_off)?, rem));
        }
        let mut id = scatter_id;
        let mut guard = self.scatter_segments.len();
        while id != 0 && guard > 0 {
            guard -= 1;
            let seg = self
                .scatter_segments
                .as_slice()
                .get((id - 1) as usize)
                .and_then(|s| s.as_ref())?;
            let seg_len = seg
                .extent
                .last
                .checked_sub(seg.extent.base)?
                .checked_add(1)?;
            if byte_off >= seg.logical_offset {
                let within = byte_off - seg.logical_offset;
                if within < seg_len {
                    let phys = seg.extent.base.checked_add(within)?;
                    let avail = (seg_len - within).min(rem);
                    return Some((phys, avail));
                }
            }
            id = seg.next;
        }
        None
    }

    /// Visits every physical sub-range of `object` overlapping `[start_off, start_off + length)`
    /// in a single O(S) pass over the scatter chain, passing `(delta_from_start, phys_addr, chunk_len)`.
    pub fn visit_video_range(
        &self,
        object: &Object,
        start_off: u64,
        length: u64,
        visit: impl FnMut(u64, u64, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        visit_video_range_in_slab(&self.scatter_segments, object, start_off, length, visit)
    }

    /// Initializes a forward-only cursor over `object`'s physical backing for monotonic sub-range
    /// queries via [`Self::visit_video_range_cursor`].
    pub fn video_range_cursor(&self, object: &Object) -> Result<VideoRangeCursor, NvStatus> {
        VideoRangeCursor::from_object(object, self.scatter_segments.len())
    }

    /// Advances `cursor` across `[start_off, start_off + length)` in logical order, visiting each
    /// overlapping physical sub-range without restarting at the scatter-chain head.
    pub fn visit_video_range_cursor(
        &self,
        cursor: &mut VideoRangeCursor,
        start_off: u64,
        length: u64,
        visit: impl FnMut(u64, u64, u64) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        cursor.visit_in_slab(&self.scatter_segments, start_off, length, visit)
    }

    /// Collects every physical sub-range of `object` overlapping `[start_off, start_off + length)`
    /// into `self.scratch` as inclusive physical `Extent`s and returns the slice.
    pub fn collect_video_range_extents(
        &mut self,
        object: &Object,
        start_off: u64,
        length: u64,
    ) -> Result<&[Extent], NvStatus> {
        self.scratch.clear();
        let scratch = &mut self.scratch;
        visit_video_range_in_slab(
            &self.scatter_segments,
            object,
            start_off,
            length,
            |_delta, phys, chunk| {
                let last = phys
                    .checked_add(chunk.checked_sub(1).ok_or(status::INVALID_ARGUMENT)?)
                    .ok_or(status::INVALID_BASE)?;
                if !scratch.try_push(Extent { base: phys, last }) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
                Ok(())
            },
        )?;
        Ok(self.scratch.as_slice())
    }

    /// Visits every physical extent of a video allocation in logical order.
    pub fn visit_video_extents(
        &self,
        offset: u64,
        bytes: u64,
        scatter_id: u32,
        mut visit: impl FnMut(Extent) -> Result<(), NvStatus>,
    ) -> Result<(), NvStatus> {
        if bytes == 0 {
            return Ok(());
        }
        if scatter_id == 0 {
            return visit(Extent {
                base: offset,
                last: offset.saturating_add(bytes - 1),
            });
        }
        let mut id = scatter_id;
        let mut guard = self.scatter_segments.len();
        while id != 0 && guard > 0 {
            guard -= 1;
            let Some(seg) = self
                .scatter_segments
                .as_slice()
                .get((id - 1) as usize)
                .and_then(|s| s.as_ref())
            else {
                return Err(status::INVALID_STATE);
            };
            visit(seg.extent)?;
            id = seg.next;
        }
        Ok(())
    }

    /// Pins a backing referenced by an FD export slot so freeing the source handle does not
    /// release OS pages / VRAM / user-page locks before a peer imports it.
    pub fn pin_export(&mut self, gpu: u32, backing: Backing) -> bool {
        #[cfg(test)]
        {
            self.pin_export_calls += 1;
        }
        let Some(idx) = self.export_pins.alloc_slot() else {
            return false;
        };
        self.export_pins[idx] = Some((gpu, backing));
        if let Some((k0, k1)) = backing_index_key(gpu, backing) {
            self.export_pin_index.insert(k0, k1, idx);
            self.export_pins_live += 1;
        }
        self.video_cache_on_add(gpu, backing);
        true
    }

    /// A free slot for a CPU map pin, taken before the OS makes the map: the OS record
    /// then never exists without its pin. `None`: no room.
    pub fn reserve_cpu_map_pin(&mut self) -> Option<usize> {
        self.cpu_map_pins.alloc_slot()
    }

    /// Fills the slot [`Self::reserve_cpu_map_pin`] gave: `backing` on `gpu` stays out of
    /// the allocator until [`Self::release_cpu_map_pins`] for the device file `owner`.
    pub fn commit_cpu_map_pin(&mut self, slot: usize, owner: u64, gpu: u32, backing: Backing) {
        if let Some(entry) = self.cpu_map_pins.get_mut(slot) {
            *entry = Some((owner, gpu, backing));
            self.video_cache_on_add(gpu, backing);
        }
    }

    /// The device file `owner` was released, with its mmap record and its last VMA: its
    /// CPU map pins end. A scatter chain no object or pin holds any more is released.
    pub fn release_cpu_map_pins(&mut self, owner: u64) {
        for i in 0..self.cpu_map_pins.len() {
            if !self.cpu_map_pins[i].is_some_and(|(o, _, _)| o == owner) {
                continue;
            }
            let Some((_, gpu, backing)) = self.cpu_map_pins.clear_slot(i) else {
                continue;
            };
            self.video_cache_on_remove(gpu, backing);
            if matches!(backing, Backing::Video { scatter_id, .. } if scatter_id != 0)
                && !self.has_backing_ref(gpu, backing)
            {
                self.release_video_scatter(backing);
            }
        }
    }

    /// nvidia_rs: a kernel reference to the memory object `(client, handle)` (a UVM external
    /// mapping, `nvUvmInterfaceDupMemory`), as the original's duped handle holds the memory: a
    /// copy of the object under client 0 and a handle in `PIN_HANDLES`, so freeing the user
    /// handle by any route leaves the pages, frames or user-page locks until
    /// [`Table::unpin_object`]. Only system, user-page and video memory.
    pub fn pin_object(&mut self, client: u32, handle: u32) -> Result<u32, NvStatus> {
        let mut object = self.find(client, handle).ok_or(status::OBJECT_NOT_FOUND)?;
        if !matches!(
            object.backing,
            Backing::System { .. } | Backing::UserPages { .. } | Backing::Video { .. }
        ) {
            return Err(status::INVALID_ARGUMENT);
        }
        // Wraps after 2^28 pins: skip a handle a live pin still has.
        let mut pin;
        loop {
            self.next_pin = self.next_pin.wrapping_add(1) & 0x0fff_ffff;
            pin = PIN_HANDLES | self.next_pin;
            if self.next_pin != 0 && self.find(0, pin).is_none() {
                break;
            }
        }
        object.client = 0;
        object.handle = pin;
        object.duped = true;
        self.insert(object)?;
        Ok(pin)
    }

    /// A reused user handle must still refer to the GPU and backing held by the pin.
    pub fn check_pin_backing(&self, client: u32, handle: u32, pin: u32) -> Result<(), NvStatus> {
        let user = self.find(client, handle).ok_or(status::OBJECT_NOT_FOUND)?;
        let pinned = self.find(0, pin).ok_or(status::OBJECT_NOT_FOUND)?;
        if user.gpu == pinned.gpu
            && backing_shares_resource(user.gpu, user.backing, pinned.gpu, pinned.backing)
        {
            Ok(())
        } else {
            Err(status::OBJECT_NOT_FOUND)
        }
    }

    /// nvidia_rs: drops a pin [`Table::pin_object`] gave and releases the memory when no
    /// object or pin holds it any more (as the free of its last handle would have).
    pub fn unpin_object(&mut self, pin: u32, os: &mut dyn OsMemory) {
        if pin & 0xf000_0000 != PIN_HANDLES {
            return;
        }
        if let Some(object) = self.remove(0, pin) {
            if !self.has_backing_ref(object.gpu, object.backing) {
                self.release_video_scatter(object.backing);
                release(&object, os);
            }
        }
    }

    /// Reserves capacity for at least `extra` additional export pins before mutating PTEs.
    pub fn reserve_export_pins(&mut self, extra: usize) -> bool {
        self.export_pins.reserve_extra(extra)
    }

    /// Releases one export-slot pin for `(gpu, backing)`.
    pub fn unpin_export(&mut self, gpu: u32, backing: Backing) {
        let Some((k0, k1)) = backing_index_key(gpu, backing) else {
            return;
        };
        if self.export_pins_live == 0 {
            return;
        }
        let found_idx = if self.export_pin_index.is_active() {
            self.export_pin_index.find(k0, k1, |idx| {
                self.export_pins[idx]
                    .is_some_and(|(g, b)| backing_shares_resource(g, b, gpu, backing))
            })
        } else {
            self.export_pins
                .iter()
                .position(|s| s.is_some_and(|(g, b)| backing_shares_resource(g, b, gpu, backing)))
        };
        if let Some(idx) = found_idx {
            if let Some((pin_gpu, pin_backing)) = self.export_pins.clear_slot(idx) {
                self.export_pin_index.remove(k0, k1, idx);
                self.export_pins_live = self.export_pins_live.saturating_sub(1);
                self.video_cache_on_remove(pin_gpu, pin_backing);
            }
        }
    }

    #[cfg(test)]
    pub fn export_pin_count(&self) -> usize {
        self.export_pins.iter().flatten().count()
    }

    fn video_cache_add_extent(&mut self, ext: Extent) {
        if !self.video_cache_valid {
            return;
        }
        let cur_len = self.video_cache_len;
        let pos = self.video_cache.as_slice()[..cur_len]
            .partition_point(|e| e.last.checked_add(1).is_some_and(|next| next < ext.base));
        if pos < cur_len {
            let cur = self.video_cache.as_slice()[pos];
            if cur.base <= ext.base && cur.last >= ext.last {
                push_video_alias(
                    &mut self.video_aliases,
                    &mut self.video_aliases_len,
                    &mut self.video_aliases_overflow,
                    ext,
                );
                return;
            }
        }
        let mut overlapped = false;
        video_cache_insert_extent(
            &mut self.video_cache,
            &mut self.video_cache_len,
            &mut self.video_cache_valid,
            &mut overlapped,
            ext,
        );
        if overlapped {
            self.video_aliases_overflow = true;
        }
    }

    fn video_cache_remove_one(&mut self, ext: Extent) {
        if !self.video_cache_valid {
            return;
        }
        let alen = self.video_aliases_len;
        for i in 0..alen {
            let a = self.video_aliases.as_slice()[i];
            if a.base == ext.base && a.last == ext.last {
                self.video_aliases.as_mut_slice()[i] = self.video_aliases.as_slice()[alen - 1];
                self.video_aliases_len = alen - 1;
                return;
            }
        }
        if self.video_aliases_overflow {
            self.video_cache_valid = false;
            return;
        }
        for i in 0..alen {
            let a = self.video_aliases.as_slice()[i];
            if a.base <= ext.last && a.last >= ext.base {
                self.video_cache_valid = false;
                return;
            }
        }
        video_cache_remove_extent(
            &mut self.video_cache,
            &mut self.video_cache_len,
            &mut self.video_cache_valid,
            false,
            ext,
        );
    }

    fn video_cache_on_add(&mut self, gpu: u32, backing: Backing) {
        if !self.video_cache_valid || self.video_cache_gpu != gpu {
            return;
        }
        let Backing::Video {
            offset,
            bytes,
            scatter_id,
            ..
        } = backing
        else {
            return;
        };
        if bytes == 0 {
            return;
        }
        if scatter_id == 0 {
            self.video_cache_add_extent(Extent {
                base: offset,
                last: offset.saturating_add(bytes - 1),
            });
            return;
        }
        let mut id = scatter_id;
        let mut guard = self.scatter_segments.len();
        while id != 0 && guard > 0 && self.video_cache_valid {
            guard -= 1;
            let Some(seg) = self
                .scatter_segments
                .as_slice()
                .get((id - 1) as usize)
                .and_then(|s| s.as_ref())
            else {
                self.video_cache_valid = false;
                return;
            };
            let ext = seg.extent;
            id = seg.next;
            self.video_cache_add_extent(ext);
        }
    }

    fn video_cache_on_remove(&mut self, gpu: u32, backing: Backing) {
        if !self.video_cache_valid || self.video_cache_gpu != gpu {
            return;
        }
        let Backing::Video {
            offset,
            bytes,
            scatter_id,
            ..
        } = backing
        else {
            return;
        };
        if bytes == 0 {
            return;
        }
        if scatter_id == 0 {
            self.video_cache_remove_one(Extent {
                base: offset,
                last: offset.saturating_add(bytes - 1),
            });
            return;
        }
        if self.video_aliases_overflow {
            self.video_cache_valid = false;
            return;
        }
        let mut id = scatter_id;
        let mut guard = self.scatter_segments.len();
        while id != 0 && guard > 0 && self.video_cache_valid {
            guard -= 1;
            let Some(seg) = self
                .scatter_segments
                .as_slice()
                .get((id - 1) as usize)
                .and_then(|s| s.as_ref())
            else {
                self.video_cache_valid = false;
                return;
            };
            let ext = seg.extent;
            id = seg.next;
            self.video_cache_remove_one(ext);
        }
    }

    /// Registers InfoROM `PBL` retired 4 KiB physical VRAM page frame numbers for `gpu`
    /// (`phys_byte_addr = u64::from(pfn) << 12`), excluding `[phys, phys + 0xfff]` from
    /// all future contiguous and scatter video allocations on `gpu` (#1683).
    ///
    /// Reserves storage before mutating the ledger so an OOM error leaves both the
    /// existing retired-page list and `video_cache` coherent.
    pub fn set_retired_pfns(&mut self, gpu: u32, pfns: &[u32]) -> Result<(), NvStatus> {
        let mut kept = 0usize;
        for &(rgpu, _) in self.retired_pages.as_slice() {
            if rgpu != gpu {
                kept += 1;
            }
        }
        let mut add_count = 0usize;
        for (idx, &raw_pfn) in pfns.iter().enumerate() {
            let pfn = raw_pfn & 0x0fff_ffff;
            if pfn == 0 {
                continue;
            }
            let mut dup = false;
            for &prev in &pfns[..idx] {
                if (prev & 0x0fff_ffff) == pfn {
                    dup = true;
                    break;
                }
            }
            if !dup {
                add_count += 1;
            }
        }
        if !self
            .retired_pages
            .reserve_total(kept.saturating_add(add_count))
        {
            return Err(status::NO_MEMORY);
        }
        if self.video_cache_gpu == gpu {
            self.video_cache_valid = false;
        }
        let mut write = 0usize;
        let len = self.retired_pages.len();
        for read in 0..len {
            let entry = self.retired_pages.as_slice()[read];
            if entry.0 != gpu {
                self.retired_pages.as_mut_slice()[write] = entry;
                write += 1;
            }
        }
        while self.retired_pages.len() > write {
            let _ = self.retired_pages.pop();
        }
        for (idx, &raw_pfn) in pfns.iter().enumerate() {
            let pfn = raw_pfn & 0x0fff_ffff;
            if pfn == 0 {
                continue;
            }
            let mut dup = false;
            for &prev in &pfns[..idx] {
                if (prev & 0x0fff_ffff) == pfn {
                    dup = true;
                    break;
                }
            }
            if !dup {
                let base = u64::from(pfn) << 12;
                let _ = self.retired_pages.try_push((gpu, base));
            }
        }
        Ok(())
    }

    /// Collects all occupied video extents on `gpu` into `self.scratch`, walking each distinct
    /// `scatter_id` chain at most once across both `self.objects` and `self.export_pins`.
    /// Returns `Ok(true)` if any `scatter_id` was referenced more than once (aliased scatter).
    fn collect_video_extents(&mut self, gpu: u32) -> Result<bool, NvStatus> {
        self.scratch.clear();
        self.scatter_id_scratch.clear();
        for &(rgpu, base) in self.retired_pages.as_slice() {
            if rgpu == gpu {
                let ext = Extent {
                    base,
                    last: base.saturating_add(0xfff),
                };
                if !self.scratch.try_push(ext) {
                    return Err(status::NO_MEMORY);
                }
            }
        }
        for object in self.objects.iter().flatten() {
            if object.gpu == gpu {
                collect_backing_extent_or_scatter(
                    object.backing,
                    &mut self.scratch,
                    &mut self.scatter_id_scratch,
                )?;
            }
        }
        for &(pin_gpu, pin_backing) in self.export_pins.iter().flatten() {
            if pin_gpu == gpu {
                collect_backing_extent_or_scatter(
                    pin_backing,
                    &mut self.scratch,
                    &mut self.scatter_id_scratch,
                )?;
            }
        }
        for &(_, pin_gpu, pin_backing) in self.cpu_map_pins.iter().flatten() {
            if pin_gpu == gpu {
                collect_backing_extent_or_scatter(
                    pin_backing,
                    &mut self.scratch,
                    &mut self.scatter_id_scratch,
                )?;
            }
        }
        heapsort_by_key(self.scatter_id_scratch.as_mut_slice(), |&id| id);
        let mut prev_id = 0u32;
        let mut shared_scatter = false;
        for &id in self.scatter_id_scratch.as_slice() {
            if id != prev_id {
                prev_id = id;
                push_scatter_chain_extents(&self.scatter_segments, id, &mut self.scratch)?;
            } else {
                shared_scatter = true;
            }
        }
        Ok(shared_scatter)
    }

    /// Ensures `self.video_cache[..self.video_cache_len]` holds the exact sorted, disjoint,
    /// maximally-merged occupied video extents for `gpu`.
    fn ensure_video_cache(&mut self, gpu: u32) -> Result<(), NvStatus> {
        if self.video_cache_valid && self.video_cache_gpu == gpu {
            return Ok(());
        }
        let shared_scatter = self.collect_video_extents(gpu)?;
        sort_extents_by_base(self.scratch.as_mut_slice());
        self.video_aliases_len = 0;
        self.video_aliases_overflow = shared_scatter;
        let mut max_last = 0u64;
        for (i, &ext) in self.scratch.as_slice().iter().enumerate() {
            if i > 0 && ext.base <= max_last {
                if ext.last <= max_last {
                    push_video_alias(
                        &mut self.video_aliases,
                        &mut self.video_aliases_len,
                        &mut self.video_aliases_overflow,
                        ext,
                    );
                } else {
                    self.video_aliases_overflow = true;
                }
            }
            if i == 0 || ext.last > max_last {
                max_last = ext.last;
            }
        }
        let merged_len = merge_sorted_extents(self.scratch.as_mut_slice());
        while self.video_cache.len() < merged_len {
            if !self.video_cache.try_push(Extent { base: 0, last: 0 }) {
                self.video_cache_valid = false;
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        let src = self.scratch.as_slice();
        let dst = self.video_cache.as_mut_slice();
        for i in 0..merged_len {
            dst[i] = core::hint::black_box(src[i]);
        }
        self.video_cache_len = merged_len;
        self.video_cache_gpu = gpu;
        self.video_cache_valid = true;
        Ok(())
    }
    #[inline(never)]
    fn collect_occupied_with_engine(
        &mut self,
        engine: &dyn super::channel::Engine,
        gpu: u32,
    ) -> Result<usize, NvStatus> {
        self.ensure_video_cache(gpu)?;
        self.scratch.clear();
        for i in 0..self.video_cache_len {
            let ext = self.video_cache.as_slice()[i];
            if !self.scratch.try_push(ext) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        // A pinned span (a free under a pin, held until a grant releases it) occupies
        // after the pin itself has retired (R2 LOW-3).
        for span in self.scrub_spans.iter().flatten() {
            if span.gpu == gpu && span.pinned {
                if !self.scratch.try_push(Extent {
                    base: span.base,
                    last: span.last,
                }) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
        }
        let scratch = &mut self.scratch;
        if !engine.visit_bar1_pinned_vram(gpu, &mut |base, bytes| {
            if bytes == 0 {
                return true;
            }
            scratch.try_push(Extent {
                base,
                last: base.saturating_add(bytes - 1),
            })
        }) {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        Ok(merge_sorted_extents(self.scratch.as_mut_slice()))
    }

    /// Allocates a video-memory extent (or scatter chain for non-contiguous requests) using
    /// the cached sorted merged occupied extents for `gpu`.
    #[cfg(test)]
    pub fn video_alloc(
        &mut self,
        gpu: u32,
        block: &mut [u8],
        region: &VideoRegion,
    ) -> Result<Video, NvStatus> {
        self.video_alloc_for_arch(gpu, block, region, false)
    }
    /// Allocates a video-memory extent or scatter chain using the architecture's PTE kinds.
    pub fn video_alloc_for_arch(
        &mut self,
        gpu: u32,
        block: &mut [u8],
        region: &VideoRegion,
        turing_plus: bool,
    ) -> Result<Video, NvStatus> {
        if self.video_held(gpu) {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        self.ensure_video_cache(gpu)?;
        let merged = self.rebuild_scrub_occupied(gpu)?;
        let mut params = Params::read(block);
        let result = if merged {
            video_request(
                &mut params,
                region,
                Some(&self.scrub_block.as_slice()[..self.scrub_block_len]),
                None,
                Some(&mut self.scatter_segments),
                turing_plus,
            )
        } else {
            video_request(
                &mut params,
                region,
                Some(&self.video_cache.as_slice()[..self.video_cache_len]),
                None,
                Some(&mut self.scatter_segments),
                turing_plus,
            )
        };
        if result.is_ok() {
            params.write(block);
        }
        result
    }
    /// Architecture-aware [`Self::video_alloc`] that first retries any deferred dynamic BAR1
    /// hardware unmaps on `engine` and prevents reallocating any VRAM range still referenced
    /// by a live or unretired-quarantined dynamic BAR1 hardware translation (#1272). The
    /// pins stay loaded, so every placement [`Self::video_alloc_for_arch`] makes for `gpu`
    /// until the next load, Clean or Fallback, keeps clear of them.
    #[inline(never)]
    pub fn video_alloc_for_arch_with_engine(
        &mut self,
        engine: &mut dyn super::channel::Engine,
        gpu: u32,
        block: &mut [u8],
        region: &VideoRegion,
        turing_plus: bool,
    ) -> Result<Video, NvStatus> {
        engine.retry_bar1_pending_unmaps(gpu);
        self.load_bar1_pins(engine, gpu)?;
        self.video_alloc_for_arch(gpu, block, region, turing_plus)
    }

    /// Replaces the loaded BAR1 pins with `gpu`'s current ones. Fails closed when the
    /// visit stops early or the list cannot grow: a missing pin would let a placement
    /// reuse VRAM a stale translation still reaches.
    #[inline(never)]
    pub fn load_bar1_pins(
        &mut self,
        engine: &dyn super::channel::Engine,
        gpu: u32,
    ) -> Result<(), NvStatus> {
        self.bar1_pins.clear();
        self.bar1_pins_gpu = gpu;
        if !engine.has_bar1_pinned_vram(gpu) {
            return Ok(());
        }
        let pins = &mut self.bar1_pins;
        if !engine.visit_bar1_pinned_vram(gpu, &mut |base, bytes| {
            if bytes == 0 {
                return true;
            }
            pins.try_push(Extent {
                base,
                last: base.saturating_add(bytes - 1),
            })
        }) {
            self.bar1_pins.clear();
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        Ok(())
    }

    fn bar1_pin_count(&self, gpu: u32) -> usize {
        if self.bar1_pins_gpu == gpu {
            self.bar1_pins.len()
        } else {
            0
        }
    }

    /// Arms scrub-on-free for `gpu`. A later free of its video memory is SCRUBBING until the
    /// fence completes. False when the id list cannot grow, or when `gpu` was already
    /// disarmed once: a second arm would grant dirty free frames as Clean.
    pub fn arm_scrub(&mut self, gpu: u32) -> bool {
        if self.scrub_close_overflow || self.scrub_closed(gpu) {
            return false;
        }
        if self.scrub_armed(gpu) {
            return true;
        }
        // Parked frames from a drop are not zeroed yet. Arming would grant them Clean.
        if self.has_parked(gpu) {
            return false;
        }
        if self.scrub_gpus.len() >= 32 {
            return false;
        }
        self.scrub_gpus.try_push(gpu)
    }

    pub fn scrub_closed(&self, gpu: u32) -> bool {
        self.scrub_close_overflow || self.scrub_closed.iter().any(|id| *id == gpu)
    }

    pub fn scrub_armed(&self, gpu: u32) -> bool {
        self.scrub_gpus.iter().any(|id| *id == gpu)
    }

    /// This load dropped `gpu`'s scrub channel. The next boot must zero parked frees
    /// before it arms. A gpu that was never armed is not dropped.
    pub fn scrub_dropped(&self, gpu: u32) -> bool {
        self.scrub_dropped.iter().any(|id| *id == gpu)
    }

    pub fn clear_scrub_dropped(&mut self, gpu: u32) {
        Self::without_gpu(&mut self.scrub_dropped, gpu);
    }

    /// This load queued the zero of `gpu`'s free client heap ([`super::channel::zero_client_heap`])
    /// and `gpu` has not been removed or suspended since.
    pub fn heap_zeroed(&self, gpu: u32) -> bool {
        self.scrub_heap_zeroed.iter().any(|id| *id == gpu)
    }

    /// False when the list cannot grow. The caller must not grant Clean then.
    pub(crate) fn note_heap_zeroed(&mut self, gpu: u32) -> bool {
        if self.heap_zeroed(gpu) {
            return true;
        }
        self.scrub_heap_zeroed.len() < 32 && self.scrub_heap_zeroed.try_push(gpu)
    }

    /// `gpu` left the node or was suspended. A card bound again at its BDF has the same id,
    /// and another driver, a passthrough guest, or another OS booted during hibernate may
    /// have written its VRAM meanwhile, so its next arm must queue the heap zero again.
    pub fn forget_heap_zeroed(&mut self, gpu: u32) {
        Self::without_gpu(&mut self.scrub_heap_zeroed, gpu);
    }

    /// The first run of `heap` at or above `from` that no `gpu` video object occupies.
    /// SCRUBBING spans count as free. `None`: no free frame is left.
    pub fn free_video_gap(
        &mut self,
        gpu: u32,
        heap: VideoRegion,
        from: u64,
    ) -> Result<Option<Extent>, NvStatus> {
        self.ensure_video_cache(gpu)?;
        let mut cur = from.max(heap.base);
        for ext in &self.video_cache.as_slice()[..self.video_cache_len] {
            if cur > heap.last {
                return Ok(None);
            }
            if ext.last < cur {
                continue;
            }
            if ext.base > cur {
                let last = (ext.base - 1).min(heap.last);
                return Ok(Some(Extent { base: cur, last }));
            }
            let Some(next) = ext.last.checked_add(1) else {
                return Ok(None);
            };
            cur = next;
        }
        if cur > heap.last {
            return Ok(None);
        }
        Ok(Some(Extent {
            base: cur,
            last: heap.last,
        }))
    }

    fn note_scrub_dropped(&mut self, gpu: u32) {
        if self.scrub_dropped(gpu) || self.scrub_closed(gpu) {
            return;
        }
        if self.scrub_dropped.len() >= 32 || !self.scrub_dropped.try_push(gpu) {
            // The mark did not fit. Close, so the free is not a silent no-op.
            self.note_scrub_closed(gpu);
        }
    }

    /// Drops `gpu` from the armed set and clears its SCRUBBING spans. Does not close
    /// it: the next boot may arm again. Stock does this after `scrubberDestruct`
    /// waits out pending work, then constructs the scrubber on the next load.
    pub fn drop_scrub_channel(&mut self, gpu: u32) {
        let mut i = 0;
        while i < self.scrub_spans.len() {
            // A pinned span is not a push on this channel. It stays dirty and occupied.
            let drop = self.scrub_spans[i].is_some_and(|span| span.gpu == gpu && !span.pinned);
            if drop {
                self.scrub_spans.clear_slot(i);
            }
            i += 1;
        }
        Self::without_gpu(&mut self.scrub_gpus, gpu);
        self.note_scrub_dropped(gpu);
    }

    /// Drops `gpu` from the armed set and clears its SCRUBBING spans. The next alloc
    /// takes the synchronous zero path. The gpu stays closed even when it was not
    /// armed: a later boot must not grant frames freed in that window as Clean.
    pub fn disarm_scrub(&mut self, gpu: u32) {
        self.drop_scrub_channel(gpu);
        self.note_scrub_closed(gpu);
    }

    /// Permanently closes CE scrubbing for `gpu` (adding it to `scrub_closed` and
    /// forgetting `heap_zeroed`) without discarding live `scrub_spans` that an
    /// unretired channel may still be writing. Recovery will zero recorded spans
    /// and leave `gpu` on the synchronous `Fallback` path rather than re-arming.
    pub fn close_scrub_permanently(&mut self, gpu: u32) {
        self.note_scrub_closed(gpu);
        self.forget_heap_zeroed(gpu);
    }

    fn note_scrub_closed(&mut self, gpu: u32) {
        if self.scrub_close_overflow || self.scrub_closed(gpu) {
            return;
        }
        if self.scrub_closed.len() >= 32 || !self.scrub_closed.try_push(gpu) {
            self.scrub_close_overflow = true;
        }
    }

    /// Drops `gpu` from `ids`, keeping the other ids. The keep array stays in this frame so
    /// `disarm_scrub` does not carry 128 bytes on its own stack.
    #[inline(never)]
    fn without_gpu(ids: &mut DynVec<u32, A>, gpu: u32) {
        let mut keep = [0u32; 32];
        let mut n = 0usize;
        for id in ids.iter() {
            if *id != gpu && n < keep.len() {
                keep[n] = *id;
                n += 1;
            }
        }
        ids.clear();
        let mut k = 0;
        while k < n {
            let _ = ids.try_push(keep[k]);
            k += 1;
        }
    }

    /// Fail-closed: no video alloc on `gpu` until [`Self::clear_video_hold`]. False when the
    /// list cannot grow. That failure sticks for every gpu (`video_held`), because the
    /// caller has no slot left to remember this one.
    pub fn hold_video(&mut self, gpu: u32) -> bool {
        if self.scrub_hold_overflow {
            return false;
        }
        if self.scrub_hold.iter().any(|id| *id == gpu) {
            return true;
        }
        if self.scrub_hold.len() >= 32 || !self.scrub_hold.try_push(gpu) {
            self.scrub_hold_overflow = true;
            return false;
        }
        true
    }

    pub fn video_held(&self, gpu: u32) -> bool {
        self.scrub_hold_overflow || self.scrub_hold.iter().any(|id| *id == gpu)
    }

    pub fn clear_video_hold(&mut self, gpu: u32) {
        Self::without_gpu(&mut self.scrub_hold, gpu);
    }

    /// Sync-zero pending spans of `gpu`, at most `budget` bytes, then drop what `zero`
    /// accepted. A span cut by the budget keeps its tail. False: a span is still there.
    /// The caller must not treat those frames as clean.
    pub fn sync_zero_pending(
        &mut self,
        gpu: u32,
        budget: u64,
        zero: &mut dyn FnMut(u64, u64) -> bool,
    ) -> bool {
        self.zero_spans(gpu, SpanSelect::All, budget, zero)
    }

    /// Sync-zero spans parked while the copy channel was not the one sampling.
    /// A live scrub push is left alone. False: a parked span is still there.
    pub fn sync_zero_parked(&mut self, gpu: u32, zero: &mut dyn FnMut(u64, u64) -> bool) -> bool {
        self.zero_spans(gpu, SpanSelect::Parked, u64::MAX, zero)
    }

    /// Sync-zero every span `done` has not reached, and every parked span.
    /// `done == None`: the channel was not sampled, so nothing has been reached.
    pub fn sync_zero_unreached(
        &mut self,
        gpu: u32,
        done: Option<u32>,
        zero: &mut dyn FnMut(u64, u64) -> bool,
    ) -> bool {
        self.zero_spans(gpu, SpanSelect::Unreached(done), u64::MAX, zero)
    }

    fn zero_spans(
        &mut self,
        gpu: u32,
        which: SpanSelect,
        mut budget: u64,
        zero: &mut dyn FnMut(u64, u64) -> bool,
    ) -> bool {
        let mut i = 0;
        while i < self.scrub_spans.len() {
            let copied = self.scrub_spans[i].filter(|span| span_needs_zero(span, gpu, which));
            if let Some(span) = copied {
                let len = span.last.saturating_sub(span.base).saturating_add(1);
                let n = len.min(budget);
                if n == 0 || !zero(span.base, n) {
                    return false;
                }
                if n < len {
                    if let Some(left) = self.scrub_spans[i].as_mut() {
                        left.base = span.base + n;
                    }
                    return false;
                }
                self.scrub_spans.clear_slot(i);
                budget -= n;
            }
            i += 1;
        }
        true
    }

    /// Marks `[base, base+len)` SCRUBBING at fence `seq` (spec 5.3 lines 756-766).
    /// False when `gpu` is not armed, `len` is 0, or the span cannot be recorded.
    /// Adjacent spans with the same gpu and seq are coalesced.
    /// Nothing is dropped to make room: a full table returns false.
    pub fn mark_scrubbing(&mut self, gpu: u32, base: u64, len: u64, seq: u32) -> bool {
        self.mark_span(gpu, base, len, seq, false, false)
    }

    /// Records a free the live semaphore must not retire. Recovery zeros it.
    /// Seq 0 is already reached by any completed `done`, so the span stays only
    /// because [`Self::collect_scrubbed`] skips `parked`.
    pub fn mark_parked(&mut self, gpu: u32, base: u64, len: u64) -> bool {
        self.mark_span(gpu, base, len, 0, true, false)
    }

    /// Records a free a dynamic BAR1 translation still reaches (#1272). Recorded in every
    /// scrub state: the frames are dirty whatever the channel does, and nothing may zero
    /// or grant them until [`Self::next_pinned_span`] releases them.
    pub fn mark_pinned(&mut self, gpu: u32, base: u64, len: u64) -> bool {
        self.mark_span(gpu, base, len, 0, false, true)
    }

    fn mark_span(
        &mut self,
        gpu: u32,
        base: u64,
        len: u64,
        seq: u32,
        parked: bool,
        pinned: bool,
    ) -> bool {
        if len == 0 {
            return false;
        }
        // A dropped gpu is not armed. Parked frees still have to be recorded so the
        // next boot can zero them. A live seq still requires the armed bit.
        let dropped_park = parked && self.scrub_dropped(gpu) && !self.scrub_closed(gpu);
        if !pinned && !self.scrub_armed(gpu) && !dropped_park {
            return false;
        }
        let Some(last) = base.checked_add(len - 1) else {
            return false;
        };
        let mut i = 0;
        while i < self.scrub_spans.len() {
            if let Some(span) = self.scrub_spans[i].as_mut() {
                let same = span.gpu == gpu
                    && span.parked == parked
                    && span.pinned == pinned
                    && (parked || pinned || span.seq == seq);
                if same {
                    let touches =
                        base <= span.last.saturating_add(1) && span.base <= last.saturating_add(1);
                    if touches {
                        if base < span.base {
                            span.base = base;
                        }
                        if last > span.last {
                            span.last = last;
                        }
                        return true;
                    }
                }
            }
            i += 1;
        }
        self.scrub_spans
            .insert(ScrubSpan {
                gpu,
                base,
                last,
                seq,
                parked,
                pinned,
            })
            .is_some()
    }

    /// The first pinned span of `gpu` at slot `from` or later, as `(slot, extent)`.
    pub fn next_pinned_span(&self, gpu: u32, from: usize) -> Option<(usize, Extent)> {
        let mut i = from;
        while i < self.scrub_spans.len() {
            if let Some(span) = self.scrub_spans[i].filter(|s| s.gpu == gpu && s.pinned) {
                return Some((
                    i,
                    Extent {
                        base: span.base,
                        last: span.last,
                    },
                ));
            }
            i += 1;
        }
        None
    }

    /// Forgets the span at `slot`. The caller zeros or frees its frames.
    pub fn clear_scrub_span(&mut self, slot: usize) {
        self.scrub_spans.clear_slot(slot);
    }

    pub fn has_pinned(&self, gpu: u32) -> bool {
        self.scrub_spans
            .iter()
            .flatten()
            .any(|span| span.gpu == gpu && span.pinned)
    }

    /// The first run of `gap` that no pinned span of `gpu` covers. `None`: a pin covers
    /// all of it. A heap zero must not write a pinned frame.
    pub fn clip_pinned(&self, gpu: u32, gap: Extent) -> Option<Extent> {
        // Phase 1: move `base` past every pinned span that covers it, against the ORIGINAL
        // `gap.last`, until no span covers it. The spans are in slot order, not address
        // order, so one pass is not enough: a span later in the table can cover the new
        // `base`. Phase 2: cut `last` at the first pinned span that starts inside the run.
        // Cutting in phase 1 made the result depend on slot order (R2 HIGH-1).
        let mut base = gap.base;
        loop {
            let mut moved = false;
            for span in self.scrub_spans.iter().flatten() {
                if span.gpu == gpu && span.pinned && span.base <= base && span.last >= base {
                    base = span.last.checked_add(1)?;
                    moved = true;
                }
            }
            if !moved {
                break;
            }
        }
        if base > gap.last {
            return None;
        }
        let mut last = gap.last;
        for span in self.scrub_spans.iter().flatten() {
            if span.gpu == gpu && span.pinned && span.base > base && span.base <= last {
                last = span.base - 1;
            }
        }
        Some(Extent { base, last })
    }

    /// Allocates video memory under scrub-on-free.
    ///
    /// `fence(None)` reads the completed seq (`_pmaCheckScrubbedPages`, spec 5.1 step 11
    /// line 674). `fence(Some(seq))` waits for that seq. `None` back from the fence means
    /// the scrubber is no longer valid (spec 5.1 step 17 line 691): `INSUFFICIENT_RESOURCES`.
    ///
    /// A clean run is returned without the caller touching VRAM. `NO_MEMORY`, or
    /// `INVALID_ARGUMENT` from an align the discontiguous path rejects while a scrub
    /// span still fragments the heap, waits for the earliest seq that would free a
    /// fit, once (step 16 lines 689-690). The second miss is `NO_MEMORY`.
    #[inline(never)]
    pub fn alloc_video_scrubbed(
        &mut self,
        gpu: u32,
        block: &mut [u8],
        region: &VideoRegion,
        turing_plus: bool,
        fence: &mut dyn FnMut(Option<u32>) -> Option<u32>,
    ) -> Result<ScrubGrant, NvStatus> {
        self.scrub_hide = None;
        if self.video_held(gpu) {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        // Before the heap zero is queued, a free frame may hold another load's data.
        if !self.scrub_armed(gpu) || !self.heap_zeroed(gpu) {
            let video = self.video_alloc_for_arch(gpu, block, region, turing_plus)?;
            return Ok(ScrubGrant::Fallback(video));
        }
        let Some(done) = fence(None) else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        self.collect_scrubbed(gpu, done);
        let first_err = match self.video_alloc_for_arch(gpu, block, region, turing_plus) {
            Ok(video) => return Ok(ScrubGrant::Clean(video)),
            Err(st) if self.no_fit_yet(gpu, st) => st,
            Err(st) => return Err(st),
        };
        let Some(seq) = self.earliest_unblock(gpu, block, region, turing_plus)? else {
            return Err(first_err);
        };
        let Some(done) = fence(Some(seq)) else {
            return Err(status::INSUFFICIENT_RESOURCES);
        };
        self.collect_scrubbed(gpu, done);
        match self.video_alloc_for_arch(gpu, block, region, turing_plus) {
            Ok(video) => Ok(ScrubGrant::Clean(video)),
            Err(st) => Err(st),
        }
    }

    /// Copies the physical pieces of a video backing into `scratch` so a caller can submit
    /// a scrub per piece without borrowing the slab and the scratch at once.
    pub fn stage_video_extents(
        &mut self,
        offset: u64,
        bytes: u64,
        scatter_id: u32,
    ) -> Result<usize, NvStatus> {
        self.scratch.clear();
        if bytes == 0 {
            return Ok(0);
        }
        if scatter_id == 0 {
            let last = offset.saturating_add(bytes - 1);
            if self.scratch.try_push(Extent { base: offset, last }) {
                return Ok(1);
            }
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        let mut id = scatter_id;
        let mut guard = self.scatter_segments.len();
        while id != 0 && guard > 0 {
            guard -= 1;
            let idx = (id - 1) as usize;
            let Some(seg) = self
                .scatter_segments
                .as_slice()
                .get(idx)
                .and_then(|slot| slot.as_ref())
            else {
                return Err(status::INVALID_STATE);
            };
            let ext = seg.extent;
            let next = seg.next;
            if !self.scratch.try_push(ext) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
            id = next;
        }
        Ok(self.scratch.len())
    }

    pub fn staged_video_extent(&self, index: usize) -> Extent {
        self.scratch
            .as_slice()
            .get(index)
            .copied()
            .unwrap_or(Extent { base: 0, last: 0 })
    }

    /// The place failed for lack of room, not for the request. `INVALID_ARGUMENT` is a
    /// span fragmenting the heap only while one is visible; with none it is a real
    /// align error.
    fn no_fit_yet(&self, gpu: u32, st: NvStatus) -> bool {
        st == status::NO_MEMORY || (st == status::INVALID_ARGUMENT && self.visible_span(gpu))
    }

    /// Drops spans whose seq `done` has reached. A free calls this before it adds
    /// another span, so a finished scrub does not sit in the table until the next alloc.
    pub fn collect_scrubbed(&mut self, gpu: u32, done: u32) {
        let mut i = 0;
        while i < self.scrub_spans.len() {
            let drop = self.scrub_spans[i].is_some_and(|span| {
                span.gpu == gpu && !span.parked && !span.pinned && scrub_seq_reached(done, span.seq)
            });
            if drop {
                self.scrub_spans.clear_slot(i);
            }
            i += 1;
        }
    }

    pub fn scrub_pending(&self, gpu: u32) -> usize {
        self.scrub_spans
            .iter()
            .flatten()
            .filter(|span| span.gpu == gpu)
            .count()
    }

    pub fn has_parked(&self, gpu: u32) -> bool {
        self.scrub_spans
            .iter()
            .flatten()
            .any(|span| span.gpu == gpu && span.parked)
    }

    /// A SCRUBBING span the current hide has not reached. That span can be why a
    /// contiguous place failed.
    fn visible_span(&self, gpu: u32) -> bool {
        self.scrub_spans
            .iter()
            .flatten()
            .any(|span| span.gpu == gpu && span_occupies(span, self.scrub_hide))
    }

    /// Earliest pending seq such that treating every span that seq has reached as free
    /// lets this request fit. `None`: no pending scrub would free a fit.
    fn earliest_unblock(
        &mut self,
        gpu: u32,
        block: &[u8],
        region: &VideoRegion,
        turing_plus: bool,
    ) -> Result<Option<u32>, NvStatus> {
        let mut after: Option<u32> = None;
        let mut spins = self.scrub_spans.len().saturating_add(1);
        while spins > 0 {
            spins -= 1;
            let Some(seq) = self.next_pending_seq(gpu, after) else {
                return Ok(None);
            };
            self.scrub_hide = Some(seq);
            let fits = self.probe_fits(gpu, block, region, turing_plus);
            self.scrub_hide = None;
            if fits? {
                return Ok(Some(seq));
            }
            after = Some(seq);
        }
        Ok(None)
    }

    fn next_pending_seq(&self, gpu: u32, after: Option<u32>) -> Option<u32> {
        let mut best: Option<u32> = None;
        for span in self.scrub_spans.iter().flatten() {
            if span.gpu != gpu || span.parked || span.pinned {
                continue;
            }
            if after.is_some_and(|done| scrub_seq_reached(done, span.seq)) {
                continue;
            }
            best = Some(match best {
                Some(prev) if span.seq != prev && scrub_seq_reached(prev, span.seq) => span.seq,
                Some(prev) => prev,
                None => span.seq,
            });
        }
        best
    }

    /// True when a copy of `block` places. A successful probe's scatter chain is freed;
    /// the caller's block is not written.
    fn probe_fits(
        &mut self,
        gpu: u32,
        block: &[u8],
        region: &VideoRegion,
        turing_plus: bool,
    ) -> Result<bool, NvStatus> {
        let mut scratch = [0u8; PARAMS];
        let n = block.len().min(PARAMS);
        // le::idx::copy stores through black_box. A plain loop of 128 bytes became memcpy.
        crate::le::idx::copy(&mut scratch[..n], &block[..n]);
        match self.video_alloc_for_arch(gpu, &mut scratch, region, turing_plus) {
            Ok(video) => {
                self.free_scatter_id(video.scatter_id);
                Ok(true)
            }
            // Still blocked by a span this seq has not reached. Try the next seq.
            Err(st) if self.no_fit_yet(gpu, st) => Ok(false),
            Err(st) => Err(st),
        }
    }

    /// Builds `scrub_block` as the occupied cache plus visible SCRUBBING spans.
    /// False: nothing scrubbing is visible, so the caller uses `video_cache` unchanged.
    #[inline(never)]
    fn rebuild_scrub_occupied(&mut self, gpu: u32) -> Result<bool, NvStatus> {
        let hide = self.scrub_hide;
        let mut visible = self.bar1_pin_count(gpu) != 0;
        for span in self.scrub_spans.iter().flatten() {
            if visible {
                break;
            }
            if span.gpu == gpu && span_occupies(span, hide) {
                visible = true;
            }
        }
        if !visible {
            return Ok(false);
        }
        self.scrub_block.clear();
        let occupied = self.video_cache_len;
        let mut i = 0;
        while i < occupied {
            // Per-element copy so LLVM does not emit memcpy (same as the video-cache fill).
            let ext = core::hint::black_box(self.video_cache.as_slice()[i]);
            if !self.scrub_block.try_push(ext) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
            i += 1;
        }
        let slots = self.scrub_spans.len();
        i = 0;
        while i < slots {
            let copied = self.scrub_spans[i];
            if let Some(span) = copied {
                if span.gpu == gpu && span_occupies(&span, hide) {
                    let ext = Extent {
                        base: span.base,
                        last: span.last,
                    };
                    if !self.scrub_block.try_push(ext) {
                        return Err(status::INSUFFICIENT_RESOURCES);
                    }
                }
            }
            i += 1;
        }
        // VRAM a dynamic BAR1 translation still reaches (#1272) is occupied as well.
        // Per-element copy, as above, so LLVM does not emit memcpy.
        let pins = self.bar1_pin_count(gpu);
        i = 0;
        while i < pins {
            let ext = core::hint::black_box(self.bar1_pins.as_slice()[i]);
            if !self.scrub_block.try_push(ext) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
            i += 1;
        }
        sort_extents_by_base(self.scrub_block.as_mut_slice());
        self.scrub_block_len = merge_sorted_extents(self.scrub_block.as_mut_slice());
        Ok(true)
    }
    /// Allocates a virtual-memory extent in O(N log N) using `self.scratch`.
    pub fn virtual_alloc(
        &mut self,
        client: u32,
        space: u32,
        block: &mut [u8],
        heap: &Heap,
    ) -> Result<Option<Extent>, NvStatus> {
        self.virtual_alloc_reserved(client, space, block, heap, None)
    }
    fn virt_cache_on_add(&mut self, client: u32, space: u32, ext: Extent) {
        for slot in &mut self.virt_caches {
            if slot.valid && slot.client == client && slot.space == space {
                video_cache_insert_extent(
                    &mut slot.extents,
                    &mut slot.len,
                    &mut slot.valid,
                    &mut slot.aliased,
                    ext,
                );
                return;
            }
        }
    }

    fn virt_cache_on_remove(&mut self, client: u32, space: u32, ext: Extent) {
        for slot in &mut self.virt_caches {
            if slot.valid && slot.client == client && slot.space == space {
                video_cache_remove_extent(
                    &mut slot.extents,
                    &mut slot.len,
                    &mut slot.valid,
                    slot.aliased,
                    ext,
                );
                return;
            }
        }
    }

    /// Ensures one of `self.virt_caches` holds the exact sorted, disjoint, maximally-merged
    /// occupied virtual extents for `(client, space)` and returns its slot index.
    fn ensure_virt_cache(&mut self, client: u32, space: u32) -> Result<usize, NvStatus> {
        self.virt_cache_tick = self.virt_cache_tick.wrapping_add(1);
        let tick = self.virt_cache_tick;
        for (i, slot) in self.virt_caches.iter_mut().enumerate() {
            if slot.valid && slot.client == client && slot.space == space {
                slot.tick = tick;
                return Ok(i);
            }
        }
        let mut victim = 0usize;
        let mut best_tick = u64::MAX;
        for (i, slot) in self.virt_caches.iter().enumerate() {
            if !slot.valid {
                victim = i;
                break;
            }
            if slot.tick < best_tick {
                best_tick = slot.tick;
                victim = i;
            }
        }
        self.scratch.clear();
        for object in self.objects.iter().flatten() {
            if let Backing::Virtual {
                space: owner,
                range: Some(ext),
                ..
            } = object.backing
            {
                if object.client == client && owner == space && !self.scratch.try_push(ext) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
        }
        for mapping in self.dma_mappings.iter().flatten() {
            if mapping.reserves_va && mapping.client == client && mapping.space == space {
                let ext = Extent {
                    base: mapping.base,
                    last: mapping.last,
                };
                if !self.scratch.try_push(ext) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        let mut aliased = false;
        let mut max_last = 0u64;
        for (i, &ext) in self.scratch.as_slice().iter().enumerate() {
            if i > 0 && ext.base <= max_last {
                aliased = true;
            }
            if i == 0 || ext.last > max_last {
                max_last = ext.last;
            }
        }
        let merged_len = merge_sorted_extents(self.scratch.as_mut_slice());
        let slot = &mut self.virt_caches[victim];
        while slot.extents.len() < merged_len {
            if !slot.extents.try_push(Extent { base: 0, last: 0 }) {
                slot.valid = false;
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        let src = self.scratch.as_slice();
        let dst = slot.extents.as_mut_slice();
        for i in 0..merged_len {
            dst[i] = core::hint::black_box(src[i]);
        }
        slot.len = merged_len;
        slot.client = client;
        slot.space = space;
        slot.valid = true;
        slot.aliased = aliased;
        slot.tick = tick;
        Ok(victim)
    }

    fn bump_dma_ref(&mut self, client: u32, handle: u32, delta: i32) {
        if self.dma_refs_disabled || handle == 0 {
            return;
        }
        let Some(slot) = self.obj_slot(client, handle) else {
            return;
        };
        while self.dma_refs.len() <= slot {
            if !self.dma_refs.try_push(0) {
                self.dma_refs_disabled = true;
                return;
            }
        }
        if delta > 0 {
            self.dma_refs[slot] = self.dma_refs[slot].saturating_add(1);
        } else {
            self.dma_refs[slot] = self.dma_refs[slot].saturating_sub(1);
        }
    }

    fn link_virt_stamp_indices(&mut self, slot: usize, st: VirtRootStamp) {
        if st.in_sid_index() {
            let (k0, k1) = space_sid_key(st.gpu, st.space_id);
            self.virt_by_sid.insert(k0, k1, slot);
            self.virt_sid_live += 1;
        }
        if st.in_pdb_index() {
            let (k0, k1) = space_pdb_key(st.gpu, st.space_pdb);
            self.virt_by_pdb.insert(k0, k1, slot);
            self.virt_pdb_live += 1;
        }
        if st.is_nosid_pdb() {
            self.virt_nosid_pdb_live += 1;
        }
        if st.is_zero_sid() {
            self.virt_zero_sid_live += 1;
        }
    }

    fn unlink_virt_stamp_indices(&mut self, slot: usize, st: VirtRootStamp) {
        if st.in_sid_index() {
            let (k0, k1) = space_sid_key(st.gpu, st.space_id);
            self.virt_by_sid.remove(k0, k1, slot);
            self.virt_sid_live = self.virt_sid_live.saturating_sub(1);
        }
        if st.in_pdb_index() {
            let (k0, k1) = space_pdb_key(st.gpu, st.space_pdb);
            self.virt_by_pdb.remove(k0, k1, slot);
            self.virt_pdb_live = self.virt_pdb_live.saturating_sub(1);
        }
        if st.is_nosid_pdb() {
            self.virt_nosid_pdb_live = self.virt_nosid_pdb_live.saturating_sub(1);
        }
        if st.is_zero_sid() {
            self.virt_zero_sid_live = self.virt_zero_sid_live.saturating_sub(1);
        }
    }

    fn link_dma_va_stamp_indices(&mut self, slot: usize, st: VirtRootStamp) {
        if st.in_sid_index() {
            let (k0, k1) = space_sid_key(st.gpu, st.space_id);
            self.dma_va_by_sid.insert(k0, k1, slot);
            self.dma_va_sid_live += 1;
        }
        if st.in_pdb_index() {
            let (k0, k1) = space_pdb_key(st.gpu, st.space_pdb);
            self.dma_va_by_pdb.insert(k0, k1, slot);
            self.dma_va_pdb_live += 1;
        }
        if st.is_nosid_pdb() {
            self.dma_va_nosid_pdb_live += 1;
        }
        if st.is_zero_sid() {
            self.dma_va_zero_sid_live += 1;
        }
    }

    fn unlink_dma_va_stamp_indices(&mut self, slot: usize, st: VirtRootStamp) {
        if st.in_sid_index() {
            let (k0, k1) = space_sid_key(st.gpu, st.space_id);
            self.dma_va_by_sid.remove(k0, k1, slot);
            self.dma_va_sid_live = self.dma_va_sid_live.saturating_sub(1);
        }
        if st.in_pdb_index() {
            let (k0, k1) = space_pdb_key(st.gpu, st.space_pdb);
            self.dma_va_by_pdb.remove(k0, k1, slot);
            self.dma_va_pdb_live = self.dma_va_pdb_live.saturating_sub(1);
        }
        if st.is_nosid_pdb() {
            self.dma_va_nosid_pdb_live = self.dma_va_nosid_pdb_live.saturating_sub(1);
        }
        if st.is_zero_sid() {
            self.dma_va_zero_sid_live = self.dma_va_zero_sid_live.saturating_sub(1);
        }
    }

    fn set_virt_object_stamp(&mut self, slot: usize, new_stamp: VirtRootStamp) {
        if self.virt_stamps_disabled {
            return;
        }
        while self.virt_stamps.len() <= slot {
            if !self.virt_stamps.try_push(VirtRootStamp::UNSTAMPED) {
                self.virt_stamps_disabled = true;
                return;
            }
        }
        let old = self.virt_stamps[slot];
        if old == new_stamp {
            return;
        }
        if old.stamped {
            self.unlink_virt_stamp_indices(slot, old);
        }
        self.virt_stamps[slot] = new_stamp;
        if new_stamp.stamped {
            self.link_virt_stamp_indices(slot, new_stamp);
        }
    }

    fn set_dma_mapping_stamp(&mut self, slot: usize, new_stamp: VirtRootStamp) {
        let Some(mut m) = self.dma_mappings[slot] else {
            return;
        };
        if !m.reserves_va {
            return;
        }
        let old = m.root_stamp();
        if old == new_stamp {
            return;
        }
        if old.stamped {
            self.unlink_dma_va_stamp_indices(slot, old);
        }
        m.gpu = new_stamp.gpu;
        m.space_id = new_stamp.space_id;
        m.space_pdb = new_stamp.space_pdb;
        m.explicit_new = new_stamp.explicit_new;
        m.root_stamped = new_stamp.stamped;
        m.root_valid = new_stamp.valid;
        self.dma_mappings[slot] = Some(m);
        if new_stamp.stamped {
            self.link_dma_va_stamp_indices(slot, new_stamp);
        }
    }

    #[inline(always)]
    pub fn virt_object_stamp(&self, slot: usize) -> VirtRootStamp {
        if !self.virt_stamps_disabled && slot < self.virt_stamps.len() {
            self.virt_stamps[slot]
        } else {
            VirtRootStamp::UNSTAMPED
        }
    }

    #[inline(always)]
    pub fn has_unstamped_virtuals(&self) -> bool {
        !self.virt_unstamped.is_empty()
            || self.virt_unstamped_overflow
            || !self.dma_va_unstamped.is_empty()
            || self.dma_va_unstamped_overflow
    }

    #[inline(always)]
    pub fn has_zero_sid_virtuals(&self) -> bool {
        self.virt_zero_sid_live > 0 || self.dma_va_zero_sid_live > 0
    }

    #[inline(always)]
    pub fn can_use_virt_root_index(&self) -> bool {
        !self.virt_stamps_disabled
            && !self.virt_unstamped_overflow
            && !self.dma_va_unstamped_overflow
            && self.virt_unstamped.is_empty()
            && self.dma_va_unstamped.is_empty()
            && (self.virt_sid_live == 0 || self.virt_by_sid.is_active())
            && (self.virt_pdb_live == 0 || self.virt_by_pdb.is_active())
            && (self.dma_va_sid_live == 0 || self.dma_va_by_sid.is_active())
            && (self.dma_va_pdb_live == 0 || self.dma_va_by_pdb.is_active())
    }

    /// Resolves and indexes any ranged `Backing::Virtual` or `reserves_va` `DmaMapping`
    /// entries that were inserted without an explicit [`VirtRootStamp`].
    #[inline(never)]
    pub fn drain_unstamped_virtual_roots(
        &mut self,
        mut resolve: impl FnMut(u32, u32, u32, u32) -> Option<(u32, bool, u64, u64)>,
    ) {
        if !self.has_unstamped_virtuals() {
            return;
        }
        if !self.virt_stamps_disabled {
            if self.virt_unstamped_overflow {
                self.virt_unstamped.clear();
                self.virt_unstamped_overflow = false;
                for slot in 0..self.objects.len() {
                    if self.virt_stamps_disabled {
                        break;
                    }
                    let Some(obj) = self.objects[slot] else {
                        continue;
                    };
                    if let Backing::Virtual {
                        space,
                        range: Some(_),
                        ..
                    } = obj.backing
                    {
                        if !self.virt_object_stamp(slot).stamped {
                            let st = resolve(obj.client, obj.handle, obj.gpu, space)
                                .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                                    VirtRootStamp::resolved(g, exp, pdb, sid)
                                });
                            self.set_virt_object_stamp(slot, st);
                        }
                    }
                }
            } else {
                let len = self.virt_unstamped.len();
                for i in 0..len {
                    if self.virt_stamps_disabled {
                        break;
                    }
                    let slot = self.virt_unstamped[i] as usize;
                    if slot >= self.objects.len() {
                        continue;
                    }
                    let Some(obj) = self.objects[slot] else {
                        continue;
                    };
                    if let Backing::Virtual {
                        space,
                        range: Some(_),
                        ..
                    } = obj.backing
                    {
                        if !self.virt_object_stamp(slot).stamped {
                            let st = resolve(obj.client, obj.handle, obj.gpu, space)
                                .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                                    VirtRootStamp::resolved(g, exp, pdb, sid)
                                });
                            self.set_virt_object_stamp(slot, st);
                        }
                    }
                }
                self.virt_unstamped.clear();
            }
        } else {
            self.virt_unstamped.clear();
        }
        if self.dma_va_unstamped_overflow {
            self.dma_va_unstamped.clear();
            self.dma_va_unstamped_overflow = false;
            for slot in 0..self.dma_mappings.len() {
                let Some(m) = self.dma_mappings[slot] else {
                    continue;
                };
                if m.reserves_va && !m.root_stamped {
                    let dma_gpu = self.find(m.client, m.dma).map_or(0, |o| o.gpu);
                    let st = resolve(m.client, m.dma, dma_gpu, m.space)
                        .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                            VirtRootStamp::resolved(g, exp, pdb, sid)
                        });
                    self.set_dma_mapping_stamp(slot, st);
                }
            }
        } else {
            let len = self.dma_va_unstamped.len();
            for i in 0..len {
                let slot = self.dma_va_unstamped[i] as usize;
                if slot >= self.dma_mappings.len() {
                    continue;
                }
                let Some(m) = self.dma_mappings[slot] else {
                    continue;
                };
                if m.reserves_va && !m.root_stamped {
                    let dma_gpu = self.find(m.client, m.dma).map_or(0, |o| o.gpu);
                    let st = resolve(m.client, m.dma, dma_gpu, m.space)
                        .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                            VirtRootStamp::resolved(g, exp, pdb, sid)
                        });
                    self.set_dma_mapping_stamp(slot, st);
                }
            }
            self.dma_va_unstamped.clear();
        }
    }

    /// Re-resolves and re-indexes stamped virtual objects & `reserves_va` DMA mappings
    /// currently indexed under `(gpu, space_id)` after a page-directory bind/unbind.
    #[inline(never)]
    pub fn refresh_virtual_roots_for_space(
        &mut self,
        gpu: u32,
        space_id: u64,
        mut resolve: impl FnMut(u32, u32, u32, u32) -> Option<(u32, bool, u64, u64)>,
    ) {
        if space_id == 0 {
            return;
        }
        if !self.virt_stamps_disabled && self.virt_sid_live > 0 {
            let (k0, k1) = space_sid_key(gpu, space_id);
            let mut overflow = false;
            self.refresh_slot_scratch.clear();
            if self.virt_by_sid.is_active() {
                let Self {
                    objects,
                    virt_stamps,
                    virt_by_sid,
                    refresh_slot_scratch,
                    ..
                } = self;
                let _ = virt_by_sid.find(k0, k1, |slot| {
                    if slot < virt_stamps.len() {
                        let st = virt_stamps[slot];
                        if st.stamped
                            && st.valid
                            && st.gpu == gpu
                            && st.space_id == space_id
                            && objects[slot].is_some_and(|o| {
                                matches!(o.backing, Backing::Virtual { range: Some(_), .. })
                            })
                            && !refresh_slot_scratch.try_push(slot as u32)
                        {
                            overflow = true;
                            return true;
                        }
                    }
                    false
                });
            } else {
                overflow = true;
            }
            if overflow {
                for slot in 0..self.objects.len() {
                    if let Some(obj) = self.objects[slot] {
                        if let Backing::Virtual {
                            space,
                            range: Some(_),
                            ..
                        } = obj.backing
                        {
                            let old = self.virt_object_stamp(slot);
                            if old.stamped
                                && old.valid
                                && old.gpu == gpu
                                && old.space_id == space_id
                            {
                                let st = resolve(obj.client, obj.handle, obj.gpu, space)
                                    .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                                        VirtRootStamp::resolved(g, exp, pdb, sid)
                                    });
                                self.set_virt_object_stamp(slot, st);
                            }
                        }
                    }
                }
            } else {
                let len = self.refresh_slot_scratch.len();
                for i in 0..len {
                    let slot = self.refresh_slot_scratch[i] as usize;
                    if let Some(obj) = self.objects[slot] {
                        if let Backing::Virtual {
                            space,
                            range: Some(_),
                            ..
                        } = obj.backing
                        {
                            let st = resolve(obj.client, obj.handle, obj.gpu, space)
                                .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                                    VirtRootStamp::resolved(g, exp, pdb, sid)
                                });
                            self.set_virt_object_stamp(slot, st);
                        }
                    }
                }
            }
            self.refresh_slot_scratch.clear();
        }
        if self.dma_va_sid_live > 0 {
            let (k0, k1) = space_sid_key(gpu, space_id);
            let mut overflow = false;
            self.refresh_slot_scratch.clear();
            if self.dma_va_by_sid.is_active() {
                let Self {
                    dma_mappings,
                    dma_va_by_sid,
                    refresh_slot_scratch,
                    ..
                } = self;
                let _ = dma_va_by_sid.find(k0, k1, |slot| {
                    if let Some(m) = dma_mappings[slot] {
                        if m.reserves_va
                            && m.root_stamped
                            && m.root_valid
                            && m.gpu == gpu
                            && m.space_id == space_id
                            && !refresh_slot_scratch.try_push(slot as u32)
                        {
                            overflow = true;
                            return true;
                        }
                    }
                    false
                });
            } else {
                overflow = true;
            }
            if overflow {
                for slot in 0..self.dma_mappings.len() {
                    if let Some(m) = self.dma_mappings[slot] {
                        if m.reserves_va
                            && m.root_stamped
                            && m.root_valid
                            && m.gpu == gpu
                            && m.space_id == space_id
                        {
                            let dma_gpu = self.find(m.client, m.dma).map_or(0, |o| o.gpu);
                            let st = resolve(m.client, m.dma, dma_gpu, m.space)
                                .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                                    VirtRootStamp::resolved(g, exp, pdb, sid)
                                });
                            self.set_dma_mapping_stamp(slot, st);
                        }
                    }
                }
            } else {
                let len = self.refresh_slot_scratch.len();
                for i in 0..len {
                    let slot = self.refresh_slot_scratch[i] as usize;
                    if let Some(m) = self.dma_mappings[slot] {
                        if m.reserves_va {
                            let dma_gpu = self.find(m.client, m.dma).map_or(0, |o| o.gpu);
                            let st = resolve(m.client, m.dma, dma_gpu, m.space)
                                .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                                    VirtRootStamp::resolved(g, exp, pdb, sid)
                                });
                            self.set_dma_mapping_stamp(slot, st);
                        }
                    }
                }
            }
            self.refresh_slot_scratch.clear();
        }
    }

    /// Re-resolves stamped virtual objects & `reserves_va` DMA mappings matching `space_id`
    /// across any GPU (used only when the `SpaceEntry`'s owning GPU id is unknown / `0`).
    #[inline(never)]
    pub fn refresh_virtual_roots_for_space_any_gpu(
        &mut self,
        space_id: u64,
        mut resolve: impl FnMut(u32, u32, u32, u32) -> Option<(u32, bool, u64, u64)>,
    ) {
        if space_id == 0 {
            return;
        }
        if !self.virt_stamps_disabled && self.virt_sid_live > 0 {
            for slot in 0..self.objects.len() {
                if let Some(obj) = self.objects[slot] {
                    if let Backing::Virtual {
                        space,
                        range: Some(_),
                        ..
                    } = obj.backing
                    {
                        let old = self.virt_object_stamp(slot);
                        if old.stamped && old.valid && old.space_id == space_id {
                            let st = resolve(obj.client, obj.handle, obj.gpu, space)
                                .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                                    VirtRootStamp::resolved(g, exp, pdb, sid)
                                });
                            self.set_virt_object_stamp(slot, st);
                        }
                    }
                }
            }
        }
        if self.dma_va_sid_live > 0 {
            for slot in 0..self.dma_mappings.len() {
                if let Some(m) = self.dma_mappings[slot] {
                    if m.reserves_va && m.root_stamped && m.root_valid && m.space_id == space_id {
                        let dma_gpu = self.find(m.client, m.dma).map_or(0, |o| o.gpu);
                        let st = resolve(m.client, m.dma, dma_gpu, m.space)
                            .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                                VirtRootStamp::resolved(g, exp, pdb, sid)
                            });
                        self.set_dma_mapping_stamp(slot, st);
                    }
                }
            }
        }
    }

    /// Re-resolves stamped virtual objects & `reserves_va` DMA mappings belonging to `client`
    /// (used for synthetic `default_space_id == 0` Device PDB updates or late Device creation).
    #[inline(never)]
    pub fn refresh_virtual_roots_for_client(
        &mut self,
        client: u32,
        mut resolve: impl FnMut(u32, u32, u32, u32) -> Option<(u32, bool, u64, u64)>,
    ) {
        if client == 0 {
            return;
        }
        if !self.virt_stamps_disabled {
            for slot in 0..self.objects.len() {
                if let Some(obj) = self.objects[slot] {
                    if obj.client == client {
                        if let Backing::Virtual {
                            space,
                            range: Some(_),
                            ..
                        } = obj.backing
                        {
                            if self.virt_object_stamp(slot).stamped {
                                let st = resolve(obj.client, obj.handle, obj.gpu, space)
                                    .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                                        VirtRootStamp::resolved(g, exp, pdb, sid)
                                    });
                                self.set_virt_object_stamp(slot, st);
                            }
                        }
                    }
                }
            }
        }
        for slot in 0..self.dma_mappings.len() {
            if let Some(m) = self.dma_mappings[slot] {
                if m.client == client && m.reserves_va && m.root_stamped {
                    let dma_gpu = self.find(m.client, m.dma).map_or(0, |o| o.gpu);
                    let st = resolve(m.client, m.dma, dma_gpu, m.space)
                        .map_or(VirtRootStamp::INVALID, |(g, exp, pdb, sid)| {
                            VirtRootStamp::resolved(g, exp, pdb, sid)
                        });
                    self.set_dma_mapping_stamp(slot, st);
                }
            }
        }
    }

    /// Appends all occupied virtual extents (`Backing::Virtual { range: Some(_) }`,
    /// `Backing::QuarantinedVirtual` when `include_quarantined`, and `reserves_va` `DmaMapping`)
    /// matching `(gpu, explicit_new, space_pdb, space_id)` into `self.scratch` using O(1)
    /// per-space bucket indexes. Returns `false` if `self.scratch` ran out of capacity.
    #[inline(never)]
    fn collect_matching_virtual_extents_indexed(
        &mut self,
        gpu: u32,
        explicit_new: bool,
        space_pdb: u64,
        space_id: u64,
        include_quarantined: bool,
    ) -> bool {
        let Self {
            objects,
            virt_stamps,
            virt_by_sid,
            virt_sid_live,
            virt_by_pdb,
            virt_pdb_live,
            virt_nosid_pdb_live,
            dma_mappings,
            dma_va_by_sid,
            dma_va_sid_live,
            dma_va_by_pdb,
            dma_va_pdb_live,
            dma_va_nosid_pdb_live,
            scratch,
            ..
        } = self;

        let push_obj = |slot: usize, scratch: &mut DynVec<Extent, A>| -> bool {
            let Some(obj) = objects[slot] else {
                return true;
            };
            let ext = match obj.backing {
                Backing::Virtual {
                    range: Some(ext), ..
                } => ext,
                Backing::QuarantinedVirtual { range: ext, .. } if include_quarantined => ext,
                _ => return true,
            };
            scratch.try_push(ext)
        };

        if explicit_new && space_pdb == 0 {
            if space_id != 0 {
                let (k0, k1) = space_sid_key(gpu, space_id);
                if *virt_sid_live > 0
                    && virt_by_sid
                        .find(k0, k1, |slot| {
                            if slot < virt_stamps.len() {
                                let st = virt_stamps[slot];
                                if st.stamped
                                    && st.valid
                                    && st.gpu == gpu
                                    && st.space_id == space_id
                                {
                                    return !push_obj(slot, scratch);
                                }
                            }
                            false
                        })
                        .is_some()
                {
                    return false;
                }
                if *dma_va_sid_live > 0
                    && dma_va_by_sid
                        .find(k0, k1, |slot| {
                            if let Some(m) = dma_mappings[slot] {
                                if m.reserves_va
                                    && m.root_stamped
                                    && m.root_valid
                                    && m.gpu == gpu
                                    && m.space_id == space_id
                                {
                                    return !scratch.try_push(Extent {
                                        base: m.base,
                                        last: m.last,
                                    });
                                }
                            }
                            false
                        })
                        .is_some()
                {
                    return false;
                }
            }
            return true;
        }

        if space_pdb != 0 && space_id != 0 {
            let (sk0, sk1) = space_sid_key(gpu, space_id);
            if *virt_sid_live > 0
                && virt_by_sid
                    .find(sk0, sk1, |slot| {
                        if slot < virt_stamps.len() {
                            let st = virt_stamps[slot];
                            if st.stamped && st.valid && st.gpu == gpu && st.space_id == space_id {
                                return !push_obj(slot, scratch);
                            }
                        }
                        false
                    })
                    .is_some()
            {
                return false;
            }
            if *virt_nosid_pdb_live > 0 && *virt_pdb_live > 0 {
                let (pk0, pk1) = space_pdb_key(gpu, space_pdb);
                if virt_by_pdb
                    .find(pk0, pk1, |slot| {
                        if slot < virt_stamps.len() {
                            let st = virt_stamps[slot];
                            if st.stamped
                                && st.valid
                                && st.gpu == gpu
                                && st.space_id == 0
                                && st.space_pdb == space_pdb
                            {
                                return !push_obj(slot, scratch);
                            }
                        }
                        false
                    })
                    .is_some()
                {
                    return false;
                }
            }
            if *dma_va_sid_live > 0
                && dma_va_by_sid
                    .find(sk0, sk1, |slot| {
                        if let Some(m) = dma_mappings[slot] {
                            if m.reserves_va
                                && m.root_stamped
                                && m.root_valid
                                && m.gpu == gpu
                                && m.space_id == space_id
                            {
                                return !scratch.try_push(Extent {
                                    base: m.base,
                                    last: m.last,
                                });
                            }
                        }
                        false
                    })
                    .is_some()
            {
                return false;
            }
            if *dma_va_nosid_pdb_live > 0 && *dma_va_pdb_live > 0 {
                let (pk0, pk1) = space_pdb_key(gpu, space_pdb);
                if dma_va_by_pdb
                    .find(pk0, pk1, |slot| {
                        if let Some(m) = dma_mappings[slot] {
                            if m.reserves_va
                                && m.root_stamped
                                && m.root_valid
                                && m.gpu == gpu
                                && m.space_id == 0
                                && m.space_pdb == space_pdb
                            {
                                return !scratch.try_push(Extent {
                                    base: m.base,
                                    last: m.last,
                                });
                            }
                        }
                        false
                    })
                    .is_some()
                {
                    return false;
                }
            }
            return true;
        }

        if space_pdb != 0 {
            let (pk0, pk1) = space_pdb_key(gpu, space_pdb);
            if *virt_pdb_live > 0
                && virt_by_pdb
                    .find(pk0, pk1, |slot| {
                        if slot < virt_stamps.len() {
                            let st = virt_stamps[slot];
                            if st.stamped && st.valid && st.gpu == gpu && st.space_pdb == space_pdb
                            {
                                return !push_obj(slot, scratch);
                            }
                        }
                        false
                    })
                    .is_some()
            {
                return false;
            }
            if *dma_va_pdb_live > 0
                && dma_va_by_pdb
                    .find(pk0, pk1, |slot| {
                        if let Some(m) = dma_mappings[slot] {
                            if m.reserves_va
                                && m.root_stamped
                                && m.root_valid
                                && m.gpu == gpu
                                && m.space_pdb == space_pdb
                            {
                                return !scratch.try_push(Extent {
                                    base: m.base,
                                    last: m.last,
                                });
                            }
                        }
                        false
                    })
                    .is_some()
            {
                return false;
            }
            return true;
        }

        // Case 4: `space_pdb == 0 && !explicit_new` (native default root or unbound device default).
        let (pk0, pk1) = space_pdb_key(gpu, 0);
        if *virt_pdb_live > 0
            && virt_by_pdb
                .find(pk0, pk1, |slot| {
                    if slot < virt_stamps.len() {
                        let st = virt_stamps[slot];
                        if st.stamped
                            && st.valid
                            && st.gpu == gpu
                            && !st.explicit_new
                            && st.space_pdb == 0
                        {
                            return !push_obj(slot, scratch);
                        }
                    }
                    false
                })
                .is_some()
        {
            return false;
        }
        if space_id != 0 && *virt_sid_live > 0 {
            let (sk0, sk1) = space_sid_key(gpu, space_id);
            if virt_by_sid
                .find(sk0, sk1, |slot| {
                    if slot < virt_stamps.len() {
                        let st = virt_stamps[slot];
                        if st.stamped
                            && st.valid
                            && st.gpu == gpu
                            && st.space_id == space_id
                            && (st.explicit_new || st.space_pdb != 0)
                        {
                            return !push_obj(slot, scratch);
                        }
                    }
                    false
                })
                .is_some()
            {
                return false;
            }
        }
        if *dma_va_pdb_live > 0
            && dma_va_by_pdb
                .find(pk0, pk1, |slot| {
                    if let Some(m) = dma_mappings[slot] {
                        if m.reserves_va
                            && m.root_stamped
                            && m.root_valid
                            && m.gpu == gpu
                            && !m.explicit_new
                            && m.space_pdb == 0
                        {
                            return !scratch.try_push(Extent {
                                base: m.base,
                                last: m.last,
                            });
                        }
                    }
                    false
                })
                .is_some()
        {
            return false;
        }
        if space_id != 0 && *dma_va_sid_live > 0 {
            let (sk0, sk1) = space_sid_key(gpu, space_id);
            if dma_va_by_sid
                .find(sk0, sk1, |slot| {
                    if let Some(m) = dma_mappings[slot] {
                        if m.reserves_va
                            && m.root_stamped
                            && m.root_valid
                            && m.gpu == gpu
                            && m.space_id == space_id
                            && (m.explicit_new || m.space_pdb != 0)
                        {
                            return !scratch.try_push(Extent {
                                base: m.base,
                                last: m.last,
                            });
                        }
                    }
                    false
                })
                .is_some()
            {
                return false;
            }
        }
        true
    }

    fn insert_dma_mapping(&mut self, m: DmaMapping) -> Option<usize> {
        let slot = self.dma_mappings.insert(m)?;
        self.dma_index.insert(m.client, dma_base_key(m.base), slot);
        self.bump_dma_ref(m.client, m.dma, 1);
        if m.memory != m.dma {
            self.bump_dma_ref(m.client, m.memory, 1);
        }
        if m.reserves_va {
            if m.root_stamped {
                self.link_dma_va_stamp_indices(slot, m.root_stamp());
            } else if !self.dma_va_unstamped.try_push(slot as u32) {
                self.dma_va_unstamped_overflow = true;
            }
            self.virt_cache_on_add(
                m.client,
                m.space,
                Extent {
                    base: m.base,
                    last: m.last,
                },
            );
        }
        Some(slot)
    }

    fn remove_dma_mapping_at(&mut self, slot: usize) -> Option<DmaMapping> {
        let m = self.dma_mappings.clear_slot(slot)?;
        self.dma_index.remove(m.client, dma_base_key(m.base), slot);
        self.bump_dma_ref(m.client, m.dma, -1);
        if m.memory != m.dma {
            self.bump_dma_ref(m.client, m.memory, -1);
        }
        if m.reserves_va {
            if m.root_stamped {
                self.unlink_dma_va_stamp_indices(slot, m.root_stamp());
            }
            self.virt_cache_on_remove(
                m.client,
                m.space,
                Extent {
                    base: m.base,
                    last: m.last,
                },
            );
        }
        Some(m)
    }

    /// Allocates a virtual-memory extent using the cached merged extents for `(client, space)`
    /// while excluding an optional reserved range (such as GSP-RM's split-VAS server-managed
    /// `[0x1_0000_0000, 0x1_2000_0000)`).
    pub fn virtual_alloc_reserved(
        &mut self,
        client: u32,
        space: u32,
        block: &mut [u8],
        heap: &Heap,
        reserved: Option<Extent>,
    ) -> Result<Option<Extent>, NvStatus> {
        let ci = self.ensure_virt_cache(client, space)?;
        let clen = self.virt_caches[ci].len;
        let Some(res) = reserved else {
            return virtual_memory_sorted(
                block,
                heap,
                &self.virt_caches[ci].extents.as_slice()[..clen],
            );
        };
        self.scratch.clear();
        for i in 0..clen {
            let ext = core::hint::black_box(self.virt_caches[ci].extents.as_slice()[i]);
            if !self.scratch.try_push(ext) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        let mut slen = clen;
        let mut svalid = true;
        let mut saliased = false;
        video_cache_insert_extent(
            &mut self.scratch,
            &mut slen,
            &mut svalid,
            &mut saliased,
            res,
        );
        if !svalid {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        virtual_memory_sorted(block, heap, &self.scratch.as_slice()[..slen])
    }
    /// Architecture- and SplitVAS-aware [`Self::virtual_alloc_reserved`].
    pub fn virtual_alloc_reserved_for_arch(
        &mut self,
        client: u32,
        space: u32,
        block: &mut [u8],
        heap: &Heap,
        reserved: Option<Extent>,
        turing_plus: bool,
    ) -> Result<Option<Extent>, NvStatus> {
        self.virtual_alloc_reserved_matching(
            block,
            heap,
            reserved,
            None,
            turing_plus,
            |obj_client, _, owner| obj_client == client && owner == space,
        )
    }

    /// Variant of [`Self::virtual_alloc_reserved_for_arch`] that matches existing
    /// virtual allocations using `same_space(obj_client, gpu_id, space_handle)` so
    /// duplicated VA-space handles across clients and equivalent default-space handles
    /// share a single reservation ledger.
    pub fn clear_scratch(&mut self) {
        self.scratch.clear();
    }

    pub fn push_scratch(&mut self, ext: Extent) -> bool {
        self.scratch.try_push(ext)
    }

    pub fn virtual_alloc_reserved_matching(
        &mut self,
        block: &mut [u8],
        heap: &Heap,
        reserved: Option<Extent>,
        extra_reserved: Option<Extent>,
        turing_plus: bool,
        same_space: impl Fn(u32, u32, u32) -> bool,
    ) -> Result<Option<Extent>, NvStatus> {
        self.virtual_alloc_reserved_matching_with_pending(
            block,
            heap,
            reserved,
            extra_reserved,
            turing_plus,
            None,
            |client, _handle, gpu, space| same_space(client, gpu, space),
            |_| true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn virtual_alloc_reserved_matching_with_pending(
        &mut self,
        block: &mut [u8],
        heap: &Heap,
        reserved: Option<Extent>,
        extra_reserved: Option<Extent>,
        turing_plus: bool,
        hw_space: Option<(u32, u64, u64)>,
        same_space: impl Fn(u32, u32, u32, u32) -> bool,
        mut push_pending: impl FnMut(&mut dyn FnMut(Extent) -> bool) -> bool,
    ) -> Result<Option<Extent>, NvStatus> {
        self.scratch.clear();
        if let Some(res) = reserved {
            if !self.scratch.try_push(res) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        if let Some(extra) = extra_reserved {
            if !self.scratch.try_push(extra) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        let scratch = &mut self.scratch;
        if !push_pending(&mut |ext| scratch.try_push(ext)) {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        for object in self.objects.iter().flatten() {
            let ext = match object.backing {
                Backing::Virtual {
                    space: owner,
                    range: Some(ext),
                    ..
                } if same_space(object.client, object.handle, object.gpu, owner) => Some(ext),
                Backing::QuarantinedVirtual {
                    space_pdb,
                    space_id,
                    range: ext,
                } if hw_space.is_some_and(|(gpu, t_pdb, t_sid)| {
                    hw_space_matches(object.gpu, space_pdb, space_id, gpu, t_pdb, t_sid)
                }) =>
                {
                    Some(ext)
                }
                _ => None,
            };
            if let Some(ext) = ext {
                if !self.scratch.try_push(ext) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
        }
        for mapping in self.dma_mappings.iter().flatten() {
            let dma_gpu = self.find(mapping.client, mapping.dma).map_or(0, |o| o.gpu);
            if mapping.reserves_va
                && same_space(mapping.client, mapping.dma, dma_gpu, mapping.space)
            {
                let ext = Extent {
                    base: mapping.base,
                    last: mapping.last,
                };
                if !self.scratch.try_push(ext) {
                    return Err(status::INSUFFICIENT_RESOURCES);
                }
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        let merged_len = merge_sorted_extents(self.scratch.as_mut_slice());
        virtual_memory_sorted_for_arch(
            block,
            heap,
            &self.scratch.as_slice()[..merged_len],
            reserved,
            turing_plus,
        )
    }

    /// Indexed O(|own space|) fast path for [`Self::virtual_alloc_reserved_matching_with_pending`]:
    /// caller must have called [`Self::drain_unstamped_virtual_roots`] and verified
    /// [`Self::can_use_virt_root_index`].
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn virtual_alloc_reserved_indexed(
        &mut self,
        block: &mut [u8],
        heap: &Heap,
        reserved: Option<Extent>,
        extra_reserved: Option<Extent>,
        turing_plus: bool,
        gpu: u32,
        explicit_new: bool,
        space_pdb: u64,
        space_id: u64,
        mut push_pending: impl FnMut(&mut dyn FnMut(Extent) -> bool) -> bool,
    ) -> Result<Option<Extent>, NvStatus> {
        self.scratch.clear();
        if let Some(res) = reserved {
            if !self.scratch.try_push(res) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        if let Some(extra) = extra_reserved {
            if !self.scratch.try_push(extra) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        {
            let scratch = &mut self.scratch;
            if !push_pending(&mut |ext| scratch.try_push(ext)) {
                return Err(status::INSUFFICIENT_RESOURCES);
            }
        }
        let include_quarantined = !(explicit_new && space_pdb == 0);
        if !self.collect_matching_virtual_extents_indexed(
            gpu,
            explicit_new,
            space_pdb,
            space_id,
            include_quarantined,
        ) {
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        let merged_len = merge_sorted_extents(self.scratch.as_mut_slice());
        virtual_memory_sorted_for_arch(
            block,
            heap,
            &self.scratch.as_slice()[..merged_len],
            reserved,
            turing_plus,
        )
    }
    /// Allocates a guaranteed non-overlapping GPU VA range for `NV_ESC_RM_MAP_MEMORY_DMA`
    /// (`0x57`) on an un-ranged virtual memory handle (e.g. `0x70` `NV01_MEMORY_VIRTUAL`),
    /// above GSP-RM's `[0x1_0000_0000, 0x1_2000_0000)` reserved range, checking reservations
    /// across all handles sharing the same `space_id` via `same_space`.
    /// Returns `(base, slot)` on success.
    #[allow(clippy::too_many_arguments)]
    pub fn alloc_dma_va_in_space(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        size: u64,
        mapped_size: u64,
        shared_gpu: Option<(u32, u64)>,
        mut same_space: impl FnMut(u32, u32) -> bool,
    ) -> Option<(u64, usize)> {
        self.alloc_dma_va_in_space_with_extra(
            client,
            space,
            dma,
            memory,
            size,
            mapped_size,
            shared_gpu,
            None,
            |c, _h, _g, s| same_space(c, s),
            |_| true,
        )
    }

    /// Like [`Self::alloc_dma_va_in_space`], additionally excluding extra occupied extents pushed
    /// by `push_extra` (such as live cross-client mappings sharing the same `(gpu, space_pdb)`
    /// root and pending-cleanup DMA ranges whose hardware unmaps have not yet completed) as well
    /// as quarantined orphan virtual ranges matching `hw_space`.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn alloc_dma_va_in_space_with_extra(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        size: u64,
        mapped_size: u64,
        shared_gpu: Option<(u32, u64)>,
        hw_space: Option<(u32, u64, u64)>,
        mut same_space: impl FnMut(u32, u32, u32, u32) -> bool,
        mut push_extra: impl FnMut(&mut dyn FnMut(Extent) -> bool) -> bool,
    ) -> Option<(u64, usize)> {
        const DYN_VA_BASE: u64 = 0x1_2000_0000;
        const DYN_VA_LIMIT: u64 = 0x0000_7fff_ffff_ffff;
        let align: u64 = if size >= 0x20_0000 {
            0x20_0000
        } else {
            0x1_0000
        };
        let span = size.max(0x1000).checked_add(align - 1)? & !(align - 1);
        self.scratch.clear();
        // In the shared default directory, skip what any client holds there.
        let on_shared = |gpu: u32| shared_gpu == Some((gpu, 0));
        for object in self.objects.iter().flatten() {
            let ext = match object.backing {
                Backing::Virtual {
                    space: owner,
                    range: Some(ext),
                    ..
                } if on_shared(object.gpu)
                    || same_space(object.client, object.handle, object.gpu, owner) =>
                {
                    Some(ext)
                }
                Backing::QuarantinedVirtual {
                    space_pdb,
                    space_id,
                    range: ext,
                } if hw_space.is_some_and(|(gpu, t_pdb, t_sid)| {
                    hw_space_matches(object.gpu, space_pdb, space_id, gpu, t_pdb, t_sid)
                }) =>
                {
                    Some(ext)
                }
                _ => None,
            };
            if let Some(ext) = ext {
                if !self.scratch.try_push(ext) {
                    return None;
                }
            }
        }
        for mapping in self.dma_mappings.iter().flatten() {
            let shared = shared_gpu.is_some() && mapping.shared_gpu == shared_gpu;
            let dma_gpu = self.find(mapping.client, mapping.dma).map_or(0, |o| o.gpu);
            if shared
                || (mapping.reserves_va
                    && same_space(mapping.client, mapping.dma, dma_gpu, mapping.space))
            {
                let ext = Extent {
                    base: mapping.base,
                    last: mapping.last,
                };
                if !self.scratch.try_push(ext) {
                    return None;
                }
            }
        }
        {
            let scratch = &mut self.scratch;
            if !push_extra(&mut |ext| scratch.try_push(ext)) {
                return None;
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        let merged_len = merge_sorted_extents(self.scratch.as_mut_slice());
        let base = free_blocks_sorted(
            DYN_VA_BASE,
            DYN_VA_LIMIT,
            &self.scratch.as_slice()[..merged_len],
            false,
            |gap_lo, gap_hi| {
                let cand = gap_lo.checked_add(align - 1)? & !(align - 1);
                let end = cand.checked_add(span - 1)?;
                if end <= gap_hi {
                    Some(cand)
                } else {
                    None
                }
            },
        )?;
        let last = base + span - 1;
        let slot = self.insert_dma_mapping(DmaMapping {
            client,
            space,
            dma,
            memory,
            base,
            last,
            mapped_size,
            reserves_va: true,
            shared_gpu,
            gpu: 0,
            space_id: 0,
            space_pdb: 0,
            explicit_new: false,
            root_stamped: false,
            root_valid: false,
        })?;
        Some((base, slot))
    }

    /// Indexed O(|own space|) fast path for [`Self::alloc_dma_va_in_space_with_extra`]:
    /// caller must have called [`Self::drain_unstamped_virtual_roots`] and verified
    /// [`Self::can_use_virt_root_index`]. Stamps the newly inserted [`DmaMapping`] directly.
    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    pub fn alloc_dma_va_indexed(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        size: u64,
        mapped_size: u64,
        gpu: u32,
        explicit_new: bool,
        space_pdb: u64,
        space_id: u64,
        mut push_extra: impl FnMut(&mut dyn FnMut(Extent) -> bool) -> bool,
    ) -> Option<(u64, usize)> {
        const DYN_VA_BASE: u64 = 0x1_2000_0000;
        const DYN_VA_LIMIT: u64 = 0x0000_7fff_ffff_ffff;
        let align: u64 = if size >= 0x20_0000 {
            0x20_0000
        } else {
            0x1_0000
        };
        let span = size.max(0x1000).checked_add(align - 1)? & !(align - 1);
        self.scratch.clear();
        let include_quarantined = !(explicit_new && space_pdb == 0);
        if !self.collect_matching_virtual_extents_indexed(
            gpu,
            explicit_new,
            space_pdb,
            space_id,
            include_quarantined,
        ) {
            return None;
        }
        {
            let scratch = &mut self.scratch;
            if !push_extra(&mut |ext| scratch.try_push(ext)) {
                return None;
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        let merged_len = merge_sorted_extents(self.scratch.as_mut_slice());
        let base = free_blocks_sorted(
            DYN_VA_BASE,
            DYN_VA_LIMIT,
            &self.scratch.as_slice()[..merged_len],
            false,
            |gap_lo, gap_hi| {
                let cand = gap_lo.checked_add(align - 1)? & !(align - 1);
                let end = cand.checked_add(span - 1)?;
                if end <= gap_hi {
                    Some(cand)
                } else {
                    None
                }
            },
        )?;
        let last = base + span - 1;
        let slot = self.insert_dma_mapping(DmaMapping {
            client,
            space,
            dma,
            memory,
            base,
            last,
            mapped_size,
            reserves_va: true,
            shared_gpu: None,
            gpu,
            space_id,
            space_pdb,
            explicit_new,
            root_stamped: true,
            root_valid: true,
        })?;
        Some((base, slot))
    }
    /// Allocates a guaranteed non-overlapping GPU VA range for `(client, space)` alone.
    pub fn alloc_dma_va(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        size: u64,
    ) -> Option<u64> {
        self.alloc_dma_va_in_space(
            client,
            space,
            dma,
            memory,
            size,
            size.max(0x1000),
            None,
            |c, s| c == client && s == space,
        )
        .map(|(base, _)| base)
    }
    /// Transactionally records an explicit `in_va != 0` DMA mapping so `take_dma_va` knows
    /// its exact span, returning `(new_slot, previous_mapping)` so the caller can roll back
    /// cleanly if hardware mapping fails.
    #[allow(clippy::too_many_arguments)]
    pub fn record_dma_va_transactional(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        base: u64,
        size: u64,
        mapped_size: u64,
        reserves_va: bool,
        shared_gpu: Option<(u32, u64)>,
    ) -> Option<(usize, Option<DmaMapping>)> {
        let span = size.max(0x1000);
        let last = base.checked_add(span - 1)?;
        if self.shared_dma_va_taken(client, shared_gpu, base, last) {
            return None;
        }
        let key = dma_base_key(base);
        let mut prev = None;
        loop {
            let existing = if self.dma_index.is_active() {
                self.dma_index.find(client, key, |s| {
                    self.dma_mappings[s]
                        .is_some_and(|m| m.client == client && m.space == space && m.base == base)
                })
            } else {
                self.dma_mappings.iter().position(|slot| {
                    slot.is_some_and(|m| m.client == client && m.space == space && m.base == base)
                })
            };
            match existing {
                Some(slot) => {
                    let removed = self.remove_dma_mapping_at(slot);
                    if prev.is_none() {
                        prev = removed;
                    }
                }
                None => break,
            }
        }
        let new_mapping = DmaMapping {
            client,
            space,
            dma,
            memory,
            base,
            last,
            mapped_size,
            reserves_va,
            shared_gpu,
            gpu: 0,
            space_id: 0,
            space_pdb: 0,
            explicit_new: false,
            root_stamped: false,
            root_valid: false,
        };
        match self.insert_dma_mapping(new_mapping) {
            Some(slot) => Some((slot, prev)),
            None => {
                if let Some(old) = prev {
                    let _ = self.insert_dma_mapping(old);
                }
                None
            }
        }
    }
    /// True when another client maps part of `[base, last]` in the same GPU-wide default directory.
    // ponytail: O(n) scan of all DMA mappings (dma_index is keyed by client); index by GPU if maps grow large.
    #[inline(never)]
    fn shared_dma_va_taken(
        &self,
        client: u32,
        shared_gpu: Option<(u32, u64)>,
        base: u64,
        last: u64,
    ) -> bool {
        shared_gpu.is_some()
            && self.dma_mappings.iter().flatten().any(|m| {
                m.shared_gpu == shared_gpu && m.client != client && m.base <= last && base <= m.last
            })
    }
    /// Rolls back a DMA mapping installed at `slot`, restoring `prev` if it replaced one.
    pub fn rollback_dma_va(&mut self, slot: usize, prev: Option<DmaMapping>) {
        let _ = self.remove_dma_mapping_at(slot);
        if let Some(old) = prev {
            let _ = self.insert_dma_mapping(old);
        }
    }
    /// Records an explicit `in_va != 0` DMA mapping so `take_dma_va` knows its exact span.
    /// Pass `reserves_va = true` only for un-ranged virtual handles (`0x70`); ranged `0x50a0`
    /// handles already reserve their VA range via `Backing::Virtual`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_dma_va(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        base: u64,
        size: u64,
        reserves_va: bool,
    ) -> bool {
        self.record_dma_va_transactional(
            client,
            space,
            dma,
            memory,
            base,
            size,
            size.max(0x1000),
            reserves_va,
            None,
        )
        .is_some()
    }
    /// Removes or partially shrinks a DMA mapping on `NV_ESC_RM_UNMAP_MEMORY_DMA` (`0x58`),
    /// requiring `(client, space, dma, memory, base)` to match and recording the exact
    /// unmapped span in `last_unmap_dma_size` for `post_unmap_memory_dma`.
    /// `req_size == 0` unmaps the whole mapping; an interior partial unmap is rejected with
    /// `status::NOT_SUPPORTED` before modifying the mapping record.
    pub fn take_dma_va(
        &mut self,
        client: u32,
        space: u32,
        dma: u32,
        memory: u32,
        va: u64,
        req_size: u64,
    ) -> Result<Option<u64>, NvStatus> {
        self.last_unmap_dma_size = 0;
        let key = dma_base_key(va);
        let slot = if self.dma_index.is_active() {
            self.dma_index.find(client, key, |s| {
                self.dma_mappings[s].is_some_and(|m| {
                    m.client == client
                        && m.space == space
                        && m.dma == dma
                        && m.memory == memory
                        && m.base == va
                })
            })
        } else {
            self.dma_mappings.iter().position(|slot| {
                slot.is_some_and(|m| {
                    m.client == client
                        && m.space == space
                        && m.dma == dma
                        && m.memory == memory
                        && m.base == va
                })
            })
        };
        let Some(slot) = slot else {
            let interior = self.dma_mappings.iter().flatten().any(|m| {
                m.client == client
                    && m.space == space
                    && m.dma == dma
                    && m.memory == memory
                    && m.base < va
                    && va <= m.last
            });
            if interior {
                return Err(status::NOT_SUPPORTED);
            }
            return Ok(None);
        };
        let Some(current) = self.dma_mappings[slot] else {
            return Ok(None);
        };
        let mapped_size = current.mapped_size;
        let aligned_req = if req_size == 0 {
            0
        } else {
            req_size.div_ceil(0x1000).saturating_mul(0x1000)
        };
        if aligned_req == 0 || aligned_req >= mapped_size {
            let Some(removed) = self.remove_dma_mapping_at(slot) else {
                return Ok(None);
            };
            self.last_unmap_dma_size = removed.mapped_size;
            return Ok(Some(removed.mapped_size));
        }
        // Prefix partial unmap: keep the remaining `[new_base ..= last]` VA range reserved
        // and publish only the requested unmap span.
        let Some(new_base) = current.base.checked_add(aligned_req) else {
            return Err(status::INVALID_ARGUMENT);
        };
        if new_base > current.last {
            return Err(status::INVALID_ARGUMENT);
        }
        let Some(removed) = self.remove_dma_mapping_at(slot) else {
            return Ok(None);
        };
        let mut remaining = removed;
        remaining.base = new_base;
        remaining.mapped_size = mapped_size - aligned_req;
        if self.insert_dma_mapping(remaining).is_none() {
            let _ = self.insert_dma_mapping(removed);
            return Err(status::INSUFFICIENT_RESOURCES);
        }
        self.last_unmap_dma_size = aligned_req;
        Ok(Some(aligned_req))
    }
    fn obj_slot(&self, client: u32, handle: u32) -> Option<usize> {
        if self.obj_index.is_active() {
            return self.obj_index.find(client, handle, |slot| {
                self.objects[slot]
                    .is_some_and(|object| object.client == client && object.handle == handle)
            });
        }
        self.objects.iter().position(|slot| {
            slot.is_some_and(|object| object.client == client && object.handle == handle)
        })
    }
    pub fn find(&self, client: u32, handle: u32) -> Option<Object> {
        let slot = self.obj_slot(client, handle)?;
        self.objects[slot]
    }
    pub fn client_has_gpu(&self, client: u32, gpu_id: u32) -> bool {
        if client == 0 || gpu_id == 0 {
            return false;
        }
        self.objects
            .iter()
            .flatten()
            .any(|object| object.client == client && object.gpu == gpu_id)
    }
    pub fn find_mut(&mut self, client: u32, handle: u32) -> Option<&mut Object> {
        let slot = self.obj_slot(client, handle)?;
        self.objects[slot].as_mut()
    }
    pub(super) fn object_id(&self, client: u32, handle: u32) -> Option<u64> {
        self.obj_slot(client, handle)
            .map(|slot| self.object_ids.get(slot))
    }

    pub fn insert(&mut self, object: Object) -> Result<(), NvStatus> {
        self.insert_inner(object, None)
    }

    /// Inserts `object` with a pre-resolved [`VirtRootStamp`] for ranged `Backing::Virtual`
    /// objects so they enter the per-space bucket indexes immediately without lazy resolution.
    pub fn insert_stamped(&mut self, object: Object, stamp: VirtRootStamp) -> Result<(), NvStatus> {
        self.insert_inner(object, Some(stamp))
    }

    fn insert_inner(
        &mut self,
        object: Object,
        stamp: Option<VirtRootStamp>,
    ) -> Result<(), NvStatus> {
        let slot = self
            .objects
            .alloc_slot()
            .ok_or(status::INSUFFICIENT_RESOURCES)?;
        self.object_ids.assign(slot)?;
        self.objects[slot] = Some(object);
        self.obj_index.insert(object.client, object.handle, slot);
        if let Some((k0, k1)) = backing_index_key(object.gpu, object.backing) {
            self.backing_index.insert(k0, k1, slot);
            self.backing_objects_live += 1;
        }
        if !self.dma_refs_disabled {
            while self.dma_refs.len() <= slot {
                if !self.dma_refs.try_push(0) {
                    self.dma_refs_disabled = true;
                    break;
                }
            }
            if !self.dma_refs_disabled {
                self.dma_refs[slot] = 0;
            }
        }
        self.video_cache_on_add(object.gpu, object.backing);
        match object.backing {
            Backing::Virtual {
                space,
                range: Some(ext),
                sparse,
                ..
            } => {
                self.virt_cache_on_add(object.client, space, ext);
                if sparse && object.handle != 0 {
                    let (k0, k1) = sparse_ext_key(object.gpu, ext);
                    self.sparse_virt_index.insert(k0, k1, slot);
                    self.sparse_virt_live += 1;
                }
                if let Some(st) = stamp {
                    self.set_virt_object_stamp(slot, st);
                } else {
                    if !self.virt_stamps_disabled && slot < self.virt_stamps.len() {
                        self.virt_stamps[slot] = VirtRootStamp::UNSTAMPED;
                    }
                    if !self.virt_unstamped.try_push(slot as u32) {
                        self.virt_unstamped_overflow = true;
                    }
                }
            }
            Backing::QuarantinedVirtual {
                space_pdb,
                space_id,
                ..
            } => {
                self.set_virt_object_stamp(
                    slot,
                    VirtRootStamp::resolved(object.gpu, false, space_pdb, space_id),
                );
            }
            _ => {
                if !self.virt_stamps_disabled && slot < self.virt_stamps.len() {
                    self.virt_stamps[slot] = VirtRootStamp::UNSTAMPED;
                }
            }
        }
        Ok(())
    }

    fn unlink_virt_object_slot(&mut self, slot: usize, removed: &Object) {
        if let Backing::Virtual {
            range: Some(ext),
            sparse: true,
            ..
        } = removed.backing
        {
            if removed.handle != 0 {
                let (k0, k1) = sparse_ext_key(removed.gpu, ext);
                self.sparse_virt_index.remove(k0, k1, slot);
                self.sparse_virt_live = self.sparse_virt_live.saturating_sub(1);
            }
        }
        if !self.virt_stamps_disabled && slot < self.virt_stamps.len() {
            let st = self.virt_stamps[slot];
            if st.stamped {
                self.unlink_virt_stamp_indices(slot, st);
            }
            self.virt_stamps[slot] = VirtRootStamp::UNSTAMPED;
        }
    }
    pub fn has_room(&self) -> bool {
        self.objects.has_room()
    }
    pub fn remove(&mut self, client: u32, handle: u32) -> Option<Object> {
        let obj_slot = self.obj_slot(client, handle);
        let need_dma_scan = self.dma_refs_disabled
            || obj_slot.is_none_or(|s| s >= self.dma_refs.len() || self.dma_refs[s] > 0);
        if need_dma_scan {
            for i in 0..self.dma_mappings.len() {
                if self.dma_mappings[i]
                    .is_some_and(|m| m.client == client && (m.dma == handle || m.memory == handle))
                {
                    let _ = self.remove_dma_mapping_at(i);
                }
            }
        }
        let slot = obj_slot?;
        let removed = self.objects.clear_slot(slot)?;
        self.obj_index.remove(client, handle, slot);
        if let Some((k0, k1)) = backing_index_key(removed.gpu, removed.backing) {
            self.backing_index.remove(k0, k1, slot);
            self.backing_objects_live = self.backing_objects_live.saturating_sub(1);
        }
        if !self.dma_refs_disabled && slot < self.dma_refs.len() {
            self.dma_refs[slot] = 0;
        }
        self.video_cache_on_remove(removed.gpu, removed.backing);
        self.unlink_virt_object_slot(slot, &removed);
        if let Backing::Virtual {
            space,
            range: Some(ext),
            ..
        } = removed.backing
        {
            self.virt_cache_on_remove(removed.client, space, ext);
        }
        Some(removed)
    }
    /// Retires all memory objects owned by `client` on `gpu` (used on GPU removal for
    /// internal clients such as `MODESET_VRAM_CLIENT` that are not children of a `0x0080`
    /// device handle, so surviving GEM objects cannot leak VRAM extents across reprobe).
    pub fn remove_client_gpu(&mut self, os: &mut dyn OsMemory, client: u32, gpu: u32) {
        let len = self.objects.len();
        for slot in 0..len {
            let Some(obj) = self.objects[slot] else {
                continue;
            };
            if obj.client != client || obj.gpu != gpu {
                continue;
            }
            let handle = obj.handle;
            self.drop_mappings(client, handle, |mapping| {
                release_video_mapping(os, gpu, mapping);
            });
            let _ = self.remove(client, handle);
        }
    }
    /// Returns `true` if any remaining live memory handle or FD export slot still references
    /// the same OS system-page token, pinned user range or GPU VRAM region, preventing UAF
    /// when an original handle is freed before its `NV_ESC_RM_DUP_OBJECT` / FD-imported alias.
    pub fn has_backing_ref(&self, gpu: u32, backing: Backing) -> bool {
        let Some((k0, k1)) = backing_index_key(gpu, backing) else {
            return false;
        };
        if self.backing_objects_live > 0 {
            let hit = if self.backing_index.is_active() {
                self.backing_index
                    .find(k0, k1, |slot| {
                        self.objects[slot].is_some_and(|obj| {
                            backing_shares_resource(obj.gpu, obj.backing, gpu, backing)
                        })
                    })
                    .is_some()
            } else {
                self.objects
                    .iter()
                    .flatten()
                    .any(|obj| backing_shares_resource(obj.gpu, obj.backing, gpu, backing))
            };
            if hit {
                return true;
            }
        }
        if self.export_pins_live > 0 {
            let hit = if self.export_pin_index.is_active() {
                self.export_pin_index
                    .find(k0, k1, |slot| {
                        self.export_pins[slot]
                            .is_some_and(|(g, b)| backing_shares_resource(g, b, gpu, backing))
                    })
                    .is_some()
            } else {
                self.export_pins
                    .iter()
                    .flatten()
                    .any(|&(g, b)| backing_shares_resource(g, b, gpu, backing))
            };
            if hit {
                return true;
            }
        }
        self.cpu_map_pins
            .iter()
            .flatten()
            .any(|&(_, g, b)| backing_shares_resource(g, b, gpu, backing))
    }
    /// Returns `Some((other.client, other.handle))` for another live (non-orphan) memory handle
    /// besides `(client, handle)` holding a `FLAG_SPARSE` `Backing::Virtual` reservation on `gpu`
    /// with exact range `ext` whose `(other.client, other.handle, other_space, other.duped)`
    /// satisfies `same_space`.
    pub fn has_other_sparse_virtual(
        &self,
        client: u32,
        handle: u32,
        gpu: u32,
        ext: Extent,
        mut same_space: impl FnMut(u32, u32, u32, bool) -> bool,
    ) -> Option<(u32, u32)> {
        self.has_other_sparse_virtual_stamped(client, handle, gpu, ext, |c, h, s, d, _stamp| {
            same_space(c, h, s, d)
        })
    }

    /// O(1) indexed variant of [`Self::has_other_sparse_virtual`] using `sparse_virt_index`
    /// and passing each candidate's cached [`VirtRootStamp`] to `same_space`.
    pub fn has_other_sparse_virtual_stamped(
        &self,
        client: u32,
        handle: u32,
        gpu: u32,
        ext: Extent,
        mut same_space: impl FnMut(u32, u32, u32, bool, VirtRootStamp) -> bool,
    ) -> Option<(u32, u32)> {
        if self.sparse_virt_live == 0 {
            return None;
        }
        if self.sparse_virt_index.is_active() {
            let (k0, k1) = sparse_ext_key(gpu, ext);
            let mut found = None;
            let _ = self.sparse_virt_index.find(k0, k1, |slot| {
                let Some(obj) = self.objects[slot] else {
                    return false;
                };
                if obj.handle != 0
                    && (obj.client != client || obj.handle != handle)
                    && obj.gpu == gpu
                    && matches!(
                        obj.backing,
                        Backing::Virtual {
                            space,
                            range: Some(other_ext),
                            sparse: true,
                            ..
                        } if other_ext == ext
                            && same_space(
                                obj.client,
                                obj.handle,
                                space,
                                obj.duped,
                                self.virt_object_stamp(slot),
                            )
                    )
                {
                    found = Some((obj.client, obj.handle));
                    return true;
                }
                false
            });
            return found;
        }
        for (slot, entry) in self.objects.iter().enumerate() {
            let Some(obj) = entry else {
                continue;
            };
            if obj.handle != 0
                && (obj.client != client || obj.handle != handle)
                && obj.gpu == gpu
                && matches!(
                    obj.backing,
                    Backing::Virtual {
                        space,
                        range: Some(other_ext),
                        sparse: true,
                        ..
                    } if other_ext == ext
                        && same_space(
                            obj.client,
                            obj.handle,
                            space,
                            obj.duped,
                            self.virt_object_stamp(slot),
                        )
                )
            {
                return Some((obj.client, obj.handle));
            }
        }
        None
    }
    /// Forgets the ranges of the address space `space` that no object holds (a space
    /// that is being destroyed).
    pub fn drop_orphans(&mut self, client: u32, space: u32) {
        let mut dropped = false;
        for i in 0..self.objects.len() {
            if let Some(object) = self.objects[i] {
                if object.client == client
                    && object.handle == 0
                    && matches!(object.backing, Backing::Virtual { space: owner, .. } if owner == space)
                {
                    if let Some(removed) = self.objects.clear_slot(i) {
                        self.obj_index.remove(removed.client, removed.handle, i);
                        self.unlink_virt_object_slot(i, &removed);
                        if let Some((k0, k1)) = backing_index_key(removed.gpu, removed.backing) {
                            self.backing_index.remove(k0, k1, i);
                            self.backing_objects_live = self.backing_objects_live.saturating_sub(1);
                        }
                        dropped = true;
                    }
                }
            }
        }
        if dropped {
            for slot in &mut self.virt_caches {
                if slot.valid && slot.client == client && slot.space == space {
                    slot.valid = false;
                }
            }
        }
    }
    /// Forgets the video memory range at `offset` that no object holds any more (the
    /// frames a channel kept for its USERD after their object was freed).
    pub fn drop_video_orphan(&mut self, gpu: u32, offset: u64) {
        let mut released = None;
        for i in 0..self.objects.len() {
            if let Some(object) = self.objects[i] {
                if object.gpu == gpu && object.handle == 0 {
                    if let Backing::Video {
                        offset: base,
                        scatter_id,
                        ..
                    } = object.backing
                    {
                        if base == offset {
                            if let Some(removed) = self.objects.clear_slot(i) {
                                self.obj_index.remove(removed.client, removed.handle, i);
                                if let Some((k0, k1)) =
                                    backing_index_key(removed.gpu, removed.backing)
                                {
                                    self.backing_index.remove(k0, k1, i);
                                    self.backing_objects_live =
                                        self.backing_objects_live.saturating_sub(1);
                                }
                                self.video_cache_on_remove(removed.gpu, removed.backing);
                                if scatter_id != 0 {
                                    released = Some(removed.backing);
                                }
                            }
                        }
                    }
                }
            }
        }
        // A dma-buf export may still pin the chain; its unpin releases it then.
        if let Some(backing) = released {
            if !self.has_backing_ref(gpu, backing) {
                self.release_video_scatter(backing);
            }
        }
    }
    /// Returns whether an orphaned (`handle == 0`) system-memory allocation for `pages` is
    /// still retained in the table.
    pub fn has_system_orphan(&self, pages: OsToken) -> bool {
        pages != 0
            && self.objects.iter().flatten().any(|object| {
                object.handle == 0
                    && matches!(object.backing, Backing::System { pages: p, .. } if p == pages)
            })
    }
    /// Removes and returns the orphaned (`handle == 0`) system-memory allocation for `pages`
    /// so the caller can release its OS pages once the last channel exits.
    pub fn take_system_orphan(&mut self, pages: OsToken) -> Option<Object> {
        if pages == 0 {
            return None;
        }
        let slot = self.objects.iter().position(|slot| {
            slot.is_some_and(|object| {
                object.handle == 0
                    && matches!(object.backing, Backing::System { pages: p, .. } if p == pages)
            })
        })?;
        let obj = self.objects.clear_slot(slot)?;
        self.obj_index.remove(obj.client, obj.handle, slot);
        if let Some((k0, k1)) = backing_index_key(obj.gpu, obj.backing) {
            self.backing_index.remove(k0, k1, slot);
            self.backing_objects_live = self.backing_objects_live.saturating_sub(1);
        }
        Some(obj)
    }
    fn sum_extents_bytes(extents: &[Extent]) -> u64 {
        let mut total = 0u64;
        for &ext in extents {
            total = total.saturating_add(ext.last.saturating_sub(ext.base).saturating_add(1));
        }
        total
    }

    fn heap_stats_for_extents(extents: &[Extent], region: Extent) -> (u64, u64, u64) {
        let mut cursor = region.base;
        let mut used = 0u64;
        let mut largest_free = 0u64;
        let mut largest_free_base = region.base;
        let mut exhausted = false;
        for &ext in extents {
            if ext.last < cursor {
                continue;
            }
            if ext.base > region.last {
                break;
            }
            if ext.base > cursor {
                let gap = ext.base - cursor;
                if gap > largest_free {
                    largest_free = gap;
                    largest_free_base = cursor;
                }
                cursor = ext.base;
            }
            let end = ext.last.min(region.last);
            used = used.saturating_add(end.saturating_sub(cursor).saturating_add(1));
            if end == region.last {
                exhausted = true;
                break;
            }
            cursor = end + 1;
        }
        if !exhausted && cursor <= region.last {
            let gap = region.last.saturating_sub(cursor).saturating_add(1);
            if gap > largest_free {
                largest_free = gap;
                largest_free_base = cursor;
            }
        }
        (used, largest_free, largest_free_base)
    }

    /// Total distinct bytes of video memory currently allocated on `gpu` using the cached
    /// sorted merged occupied extents (duped or IPC-aliased handles are counted once).
    pub fn video_allocated_bytes(&mut self, gpu: u32) -> Result<u64, NvStatus> {
        self.ensure_video_cache(gpu)?;
        Ok(Self::sum_extents_bytes(
            &self.video_cache.as_slice()[..self.video_cache_len],
        ))
    }
    /// Like [`Self::video_allocated_bytes`], retrying pending dynamic BAR1 unmaps and counting
    /// any VRAM range still pinned by a live or quarantined dynamic BAR1 hardware translation.
    #[inline(never)]
    pub fn video_allocated_bytes_with_engine(
        &mut self,
        engine: &mut dyn super::channel::Engine,
        gpu: u32,
    ) -> Result<u64, NvStatus> {
        engine.retry_bar1_pending_unmaps(gpu);
        if !engine.has_bar1_pinned_vram(gpu) && !self.has_pinned(gpu) {
            return self.video_allocated_bytes(gpu);
        }
        let merged_len = self.collect_occupied_with_engine(engine, gpu)?;
        Ok(Self::sum_extents_bytes(
            &self.scratch.as_slice()[..merged_len],
        ))
    }
    /// Returns `(allocated_bytes, largest_free_bytes)` within `region` on `gpu` using the
    /// cached sorted merged occupied extents (duped or IPC-aliased handles, scatter segments,
    /// and export pins are counted once).
    pub fn video_heap_stats(&mut self, gpu: u32, region: Extent) -> Result<(u64, u64), NvStatus> {
        self.video_heap_stats_with_base(gpu, region)
            .map(|(used, largest_free, _)| (used, largest_free))
    }
    /// Returns `(allocated_bytes, largest_free_bytes, largest_free_base)` within `region`
    /// on `gpu` using the cached sorted merged occupied extents. When the heap is empty,
    /// `largest_free_base == region.base`.
    pub fn video_heap_stats_with_base(
        &mut self,
        gpu: u32,
        region: Extent,
    ) -> Result<(u64, u64, u64), NvStatus> {
        if region.base > region.last {
            return Ok((0, 0, region.base));
        }
        self.ensure_video_cache(gpu)?;
        Ok(Self::heap_stats_for_extents(
            &self.video_cache.as_slice()[..self.video_cache_len],
            region,
        ))
    }
    /// Like [`Self::video_heap_stats_with_base`], retrying pending dynamic BAR1 unmaps and
    /// accounting for any VRAM range still pinned by a live or quarantined dynamic BAR1
    /// hardware translation.
    #[inline(never)]
    pub fn video_heap_stats_with_base_and_engine(
        &mut self,
        engine: &mut dyn super::channel::Engine,
        gpu: u32,
        region: Extent,
    ) -> Result<(u64, u64, u64), NvStatus> {
        if region.base > region.last {
            return Ok((0, 0, region.base));
        }
        engine.retry_bar1_pending_unmaps(gpu);
        if !engine.has_bar1_pinned_vram(gpu) && !self.has_pinned(gpu) {
            return self.video_heap_stats_with_base(gpu, region);
        }
        let merged_len = self.collect_occupied_with_engine(engine, gpu)?;
        Ok(Self::heap_stats_for_extents(
            &self.scratch.as_slice()[..merged_len],
            region,
        ))
    }
    /// Calls `each(client, bytes, share)` for every video memory object on `gpu`: what
    /// `_gpuCollectMemInfo` adds up for `NV2080_CTRL_CMD_GPU_GET_PID_INFO`. `bytes` is the
    /// object's length (`Memory::Length`). An object is shared when another object holds the
    /// same memory (`pMemDesc->DupCount != 1`); found in O(N log N) using `self.scratch`.
    pub fn video_usage(
        &mut self,
        gpu: u32,
        mut each: impl FnMut(u32, u64, VideoShare),
    ) -> Result<(), NvStatus> {
        self.scratch.clear();
        for object in self.objects.iter().flatten() {
            if let Backing::Video { offset, bytes, .. } = object.backing {
                if object.gpu == gpu && bytes != 0 {
                    let ext = Extent {
                        base: offset,
                        last: offset.saturating_add(bytes - 1),
                    };
                    if !self.scratch.try_push(ext) {
                        return Err(status::INSUFFICIENT_RESOURCES);
                    }
                }
            }
        }
        sort_extents_by_base(self.scratch.as_mut_slice());
        let sorted = self.scratch.as_slice();
        for object in self.objects.iter().flatten() {
            let Backing::Video { offset, bytes, .. } = object.backing else {
                continue;
            };
            if object.gpu != gpu || bytes == 0 {
                continue;
            }
            let last = offset.saturating_add(bytes - 1);
            let first = sorted.partition_point(|e| e.base < offset);
            let holders = sorted[first..]
                .iter()
                .take_while(|e| e.base == offset)
                .filter(|e| e.last == last)
                .take(2)
                .count();
            let share = if holders <= 1 {
                VideoShare::Private
            } else if object.duped {
                VideoShare::Duped
            } else {
                VideoShare::Owned
            };
            each(object.client, object.size, share);
        }
        Ok(())
    }
    /// The `index`-th physical range the allocator of `gpu` has handed out (expanding
    /// non-contiguous scatter allocations into their constituent physical extents).
    pub fn video_extent(&self, gpu: u32, mut index: usize) -> Option<Extent> {
        for object in self.objects.iter().flatten() {
            if object.gpu != gpu {
                continue;
            }
            let Backing::Video {
                offset,
                bytes,
                scatter_id,
                ..
            } = object.backing
            else {
                continue;
            };
            if bytes == 0 {
                continue;
            }
            if scatter_id == 0 {
                if index == 0 {
                    return Some(Extent {
                        base: offset,
                        last: offset + (bytes - 1),
                    });
                }
                index -= 1;
            } else {
                let mut id = scatter_id;
                let mut guard = self.scatter_segments.len();
                while id != 0 && guard > 0 {
                    guard -= 1;
                    let seg = self
                        .scatter_segments
                        .as_slice()
                        .get((id - 1) as usize)
                        .and_then(|s| s.as_ref())?;
                    if index == 0 {
                        return Some(seg.extent);
                    }
                    index -= 1;
                    id = seg.next;
                }
            }
        }
        None
    }
    /// The `index`-th reservation in the address space `space` of `client`.
    pub fn virtual_extent(&self, client: u32, space: u32, index: usize) -> Option<Extent> {
        self.objects
            .iter()
            .flatten()
            .filter_map(|object| match object.backing {
                Backing::Virtual {
                    space: owner,
                    range,
                    ..
                } if object.client == client && owner == space => range,
                _ => None,
            })
            .nth(index)
    }
    /// A virtual memory object that lives in the address space `space`: the one with the
    /// highest handle (the original destroys them in that order when the space goes;
    /// observed with generated handles).
    pub fn in_space(&self, client: u32, space: u32) -> Option<u32> {
        self.objects
            .iter()
            .flatten()
            .filter(|object| {
                object.client == client
                    && object.handle != 0
                    && matches!(object.backing, Backing::Virtual { space: owner, .. } if owner == space)
            })
            .map(|object| object.handle)
            .max()
    }
    pub fn add_mapping(&mut self, mapping: Mapping) -> Result<(), NvStatus> {
        let slot = self
            .mappings
            .insert(mapping)
            .ok_or(status::INSUFFICIENT_RESOURCES)?;
        self.mapping_index
            .insert(mapping.client, mapping.memory, slot);
        self.mappings_live += 1;
        Ok(())
    }
    pub fn mapping_room(&self) -> bool {
        self.mappings.has_room()
    }
    /// Removes the first mapping of the object at this address.
    pub fn take_mapping(&mut self, client: u32, memory: u32, address: u64) -> Option<Mapping> {
        if self.mappings_live == 0 {
            return None;
        }
        let slot = if self.mapping_index.is_active() {
            let first = self.mapping_index.find(client, memory, |s| {
                self.mappings[s].is_some_and(|m| {
                    m.client == client && m.memory == memory && m.address == address
                })
            })?;
            let has_other = self
                .mapping_index
                .find(client, memory, |s| {
                    s != first
                        && self.mappings[s].is_some_and(|m| {
                            m.client == client && m.memory == memory && m.address == address
                        })
                })
                .is_some();
            if has_other {
                self.mappings.iter().position(|slot| {
                    slot.is_some_and(|m| {
                        m.client == client && m.memory == memory && m.address == address
                    })
                })?
            } else {
                first
            }
        } else {
            self.mappings.iter().position(|slot| {
                slot.is_some_and(|m| {
                    m.client == client && m.memory == memory && m.address == address
                })
            })?
        };
        let removed = self.mappings.clear_slot(slot)?;
        self.mapping_index.remove(client, memory, slot);
        self.mappings_live = self.mappings_live.saturating_sub(1);
        Some(removed)
    }
    pub fn mapping_mut(&mut self, client: u32, memory: u32, address: u64) -> Option<&mut Mapping> {
        if self.mappings_live == 0 {
            return None;
        }
        if self.mapping_index.is_active() {
            let first = self.mapping_index.find(client, memory, |s| {
                self.mappings[s].is_some_and(|m| {
                    m.client == client && m.memory == memory && m.address == address
                })
            })?;
            let has_other = self
                .mapping_index
                .find(client, memory, |s| {
                    s != first
                        && self.mappings[s].is_some_and(|m| {
                            m.client == client && m.memory == memory && m.address == address
                        })
                })
                .is_some();
            if !has_other {
                return self.mappings[first].as_mut();
            }
        }
        self.mappings.iter_mut().flatten().find(|mapping| {
            mapping.client == client && mapping.memory == memory && mapping.address == address
        })
    }
    /// Removes the mappings of an object that is going away, handing each to `ended`.
    pub fn drop_mappings(&mut self, client: u32, memory: u32, mut ended: impl FnMut(&Mapping)) {
        if self.mappings_live == 0 {
            return;
        }
        if self.mapping_index.is_active() {
            let Some(first) = self.mapping_index.find(client, memory, |s| {
                self.mappings[s].is_some_and(|m| m.client == client && m.memory == memory)
            }) else {
                return;
            };
            let has_other = self
                .mapping_index
                .find(client, memory, |s| {
                    s != first
                        && self.mappings[s]
                            .is_some_and(|m| m.client == client && m.memory == memory)
                })
                .is_some();
            if !has_other {
                if let Some(mapping) = self.mappings.clear_slot(first) {
                    ended(&mapping);
                    self.mapping_index.remove(client, memory, first);
                    self.mappings_live = self.mappings_live.saturating_sub(1);
                }
                return;
            }
        }
        for i in 0..self.mappings.len() {
            if let Some(mapping) = self.mappings[i] {
                if mapping.client == client && mapping.memory == memory {
                    ended(&mapping);
                    if self.mappings.clear_slot(i).is_some() {
                        self.mapping_index.remove(client, memory, i);
                        self.mappings_live = self.mappings_live.saturating_sub(1);
                    }
                }
            }
        }
    }

    /// Releases all dynamic BAR1 mappings recorded for `gpu` before runtime BAR1 hardware is
    /// torn down (`deactivate_runtime`): unmaps any live kernel `ioremap_wc` virtual mapping,
    /// releases each mapping's dynamic BAR1 cookie via [`release_video_mapping`], and removes the
    /// stale dynamic BAR1 mapping records so later unmap/free neither double-`iounmap`s nor
    /// leaves orphaned dynamic BAR1 spans blocking teardown.
    pub fn release_bar1_mappings_for_gpu(&mut self, os: &mut dyn OsMemory, gpu: u32) {
        if self.mappings_live == 0 {
            return;
        }
        for i in 0..self.mappings.len() {
            if let Some(mapping) = self.mappings[i] {
                if mapping.gpu == gpu && mapping.bar1_cookie != 0 {
                    release_video_mapping(os, gpu, &mapping);
                    if self.mappings.clear_slot(i).is_some() {
                        self.mapping_index.remove(mapping.client, mapping.memory, i);
                        self.mappings_live = self.mappings_live.saturating_sub(1);
                    }
                }
            }
        }
    }
}

/// Releases what an object holds, in the order the original calls the operating system.
pub fn release(object: &Object, os: &mut dyn OsMemory) {
    match object.backing {
        Backing::Video { .. }
        | Backing::Virtual { .. }
        | Backing::QuarantinedVirtual { .. }
        | Backing::Register { .. } => {}
        Backing::System {
            pages,
            contiguous,
            cache,
            gpu_cacheable,
            kernel_mapped,
            shared,
            ..
        } => {
            if kernel_mapped {
                os.kernel_unmap(object.gpu, pages);
            }
            if gpu_cacheable {
                os.flush_gpu_cache(object.gpu);
            }
            if shared {
                os.release_shared_pages(pages);
            } else {
                os.free_pages(object.gpu, pages, object.size / PAGE_4K, contiguous, cache);
            }
        }
        Backing::UserPages {
            lock,
            pages,
            writable,
        } => {
            os.unregister_user_pages(object.gpu, pages, object.size / PAGE_4K);
            os.unlock_user_pages(lock, object.size / PAGE_4K, writable);
        }
    }
}

/// What `NV_ESC_RM_MAP_MEMORY` checks of its flags (NVOS33) for a caller below kernel
/// privilege, and the flags it returns before the mapping kind is added. The dispatcher
/// has already forced the caching type to the default (6). Rules were observed one flag
/// bit at a time; combinations of refused bits are not established.
pub fn map_flags(flags: u32) -> Result<u32, NvStatus> {
    let flags = flags & 0xfc7f_ffff | 0x300_0000;
    // PERSISTENT (4), the kernel memory space (14) and OS_DESCRIPTOR (22) are not for
    // user callers; access 3 does not exist.
    if flags & 3 == 3 || flags & (0x10 | 0x4000 | 0x40_0000) != 0 {
        return Err(status::INVALID_FLAGS);
    }
    // SKIP_SIZE_CHECK (8).
    if flags & 0x100 != 0 {
        return Err(status::INSUFFICIENT_PERMISSIONS);
    }
    Ok(flags)
}

/// Flag check for kernel-privileged `NV_ESC_RM_MAP_MEMORY` callers (`nvidia-modeset.ko` /
/// `nvidia-drm.ko`): allows `MEM_SPACE_USER` (`0x4000`, physical BAR1 address for
/// `NVKMS_KAPI_MAPPING_TYPE_USER`) and `SKIP_SIZE_CHECK` (`0x100`).
pub fn map_flags_kernel(flags: u32) -> Result<u32, NvStatus> {
    let flags = flags & 0xfc7f_ffff | 0x300_0000;
    if flags & 3 == 3 || flags & (0x10 | 0x40_0000) != 0 {
        return Err(status::INVALID_FLAGS);
    }
    Ok(flags)
}

/// The flags of a request the dispatcher has normalized, as a failing request returns them.
pub fn map_flags_sent(flags: u32) -> u32 {
    flags & 0xfc7f_ffff | 0x300_0000
}

/// Offset and length of a mapping against the object: an offset at or past the end is
/// INVALID_BASE, an empty range or one past the end INVALID_LIMIT.
pub fn map_range(size: u64, offset: u64, length: u64) -> Result<(), NvStatus> {
    if offset >= size {
        return Err(status::INVALID_BASE);
    }
    if length == 0 || length > size - offset {
        return Err(status::INVALID_LIMIT);
    }
    Ok(())
}

/// The video range a BAR1 CPU map of `[phys, phys + length)` reaches: the OS maps whole
/// pages. `None`: the range wraps.
pub fn cpu_map_window(phys: u64, length: u64) -> Option<Backing> {
    let base = phys & !(PAGE_4K - 1);
    let end = phys.checked_add(length)?.checked_add(PAGE_4K - 1)? & !(PAGE_4K - 1);
    Some(Backing::Video {
        offset: base,
        bytes: end - base,
        page: PAGE_4K,
        pte_kind: 0,
        scatter_id: 0,
    })
}

/// Bytes a CPU map of a client-USERD channel can cover from the slot at `slot`, so that
/// the page-rounded BAR1 window stays inside the USERD memory object `[base, base + size)`:
/// at most 0x1000, never past the last whole page of the object. 0: no map.
pub fn userd_map_bytes(slot: u64, base: u64, size: u64) -> u64 {
    let Some(end) = base.checked_add(size) else {
        return 0;
    };
    let page_end = end & !(PAGE_4K - 1);
    if slot < base || slot & !(PAGE_4K - 1) < base || slot >= page_end {
        return 0;
    }
    (page_end - slot).min(PAGE_4K)
}

/// `NV_PROTECT_*` of the user mapping from the access field of the flags.
pub fn map_protection(flags: u32) -> u32 {
    match flags & 3 {
        1 => 1,
        2 => 2,
        _ => 3,
    }
}

/// Returns the effective page size selected for a virtual memory allocation request
/// (`gvaspaceApplyDefaultAlignment`), preserving explicit 4K/64K/2M requests and
/// default-page selections whose reply clears `NVOS32_ATTR_PAGE_SIZE`.
pub fn virtual_selected_page_size(block: &[u8], turing_plus: bool) -> u64 {
    if block.len() < PARAMS {
        return PAGE_64K;
    }
    let mut params = Params::read(block);
    let request_page = params.page_attr();
    match request_page {
        1 => PAGE_4K,
        2 => PAGE_64K,
        3 => PAGE_2M,
        _ => match resources_for_arch(&mut params, Space::Virtual, turing_plus, false) {
            Ok((PAGE_2M, _)) => PAGE_2M,
            _ => PAGE_64K,
        },
    }
}

/// Returns whether `kind` is a Turing+ compressible PTE kind (`0x08..=0x0e`).
/// GB20x (Blackwell 2) PTE kind for a Turing-style `kind`. That MMU supports only PITCH,
/// GENERIC_MEMORY and the compressible GENERIC_MEMORY kinds (`memmgrChooseKindZ_GB202`,
/// `memmgrGetUncompressedKind_GB202`, `memmgrGetCompressedKind_GB202`); a Z/S kind in a PTE faults
/// with `NV_PFAULT_FAULT_TYPE_UNSUPPORTED_KIND`. Uncompressed Z/S kinds (1..=5) become
/// GENERIC_MEMORY (6); the compressible Z/S kinds, all `_DISABLE_PLC` (0xa..=0xe), become
/// GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC (9). PITCH, the GMK kinds and SMSKED_MESSAGE stay.
pub const fn gmk_only_kind(kind: u8) -> u8 {
    match kind {
        0x01..=0x05 => 0x06,
        0x0a..=0x0e => 0x09,
        _ => kind,
    }
}

pub const fn is_turing_compressible_kind(kind: u8) -> bool {
    matches!(kind, 0x08..=0x0e)
}

/// Whether a GSP-routed system memory mapping takes `kind`: the uncompressed kinds
/// `virtmemMapTo_IMPL` maps there, PITCH, depth, stencil and GENERIC_MEMORY (0..=6).
pub const fn sysmem_map_kind_ok(kind: u8) -> bool {
    kind <= 0x06
}

/// Returns the Turing+ uncompressed equivalent for a compressible PTE kind
/// (`memmgrGetUncompressedKind_TU102`).
pub const fn turing_uncompressed_kind(kind: u8) -> u8 {
    match kind {
        0x08 | 0x09 => 0x06,
        0x0a => 0x02,
        0x0b => 0x01,
        0x0c => 0x03,
        0x0d => 0x04,
        0x0e => 0x05,
        other => other,
    }
}

/// Resolves the effective PTE kind for `NVOS46` (`MAP_MEMORY_DMA` / `NV00FE` `MAP`)
/// matching `virtmemMapTo_IMPL` (`virtual_mem.c:1218-1302`), normalizing legacy Volta
/// kinds (`0xfe` -> `0x06`, `0xca` -> `0x0f`) on Turing+ to match `ga10x_kind` and
/// downgrading compressible kinds when the physical backing is uncompressed or sysmem.
pub fn resolve_mapping_pte_kind(
    turing_plus: bool,
    dma_flags: u32,
    kind_override: u32,
    is_sysmem: bool,
    backing_kind: u8,
    virt_kind: u8,
) -> Result<u8, NvStatus> {
    let page_kind_override = (dma_flags & 0x8_0000) != 0;
    let page_kind_virtual = (dma_flags & 0x08) != 0;
    if page_kind_override && page_kind_virtual {
        return Err(status::INVALID_ARGUMENT);
    }
    let raw_kind = if page_kind_override {
        if turing_plus {
            match kind_override {
                0x00..=0x06 | 0x08..=0x0f => kind_override as u8,
                // Translate legacy Volta explicit overrides identically to `ga10x_kind`.
                0xfe => 0x06,
                0xca => 0x0f,
                _ => return Err(status::INVALID_ARGUMENT),
            }
        } else {
            u8::try_from(kind_override).map_err(|_| status::INVALID_ARGUMENT)?
        }
    } else if page_kind_virtual {
        if turing_plus {
            match virt_kind {
                0 | 0xfe => 0x06,
                0xca => 0x0f,
                k => k,
            }
        } else {
            virt_kind
        }
    } else if turing_plus {
        match backing_kind {
            0 | 0xfe => 0x06,
            0xca => 0x0f,
            k => k,
        }
    } else if is_sysmem {
        0x00
    } else {
        backing_kind
    };
    let pte_kind = if turing_plus {
        // `virtual_mem.c:1264-1299`: downgrade compressible kinds to uncompressed when the
        // target is sysmem (no sysmem compression) or when the physical backing itself was
        // allocated uncompressed (`!memmgrIsKindCompressible(backing_kind)`). Otherwise keep
        // the compressible PTE kind so Turing+ 1:1 CBC compression stays active.
        if is_turing_compressible_kind(raw_kind)
            && (is_sysmem || !is_turing_compressible_kind(backing_kind))
        {
            turing_uncompressed_kind(raw_kind)
        } else {
            raw_kind
        }
    } else {
        raw_kind
    };
    Ok(pte_kind)
}

/// True when an `NVOS46` mapping of an empty backing (a compute object's MMIO page, see
/// [`backing_is_empty`]) keeps the backing's own SMSKED_MESSAGE kind. Such a backing names
/// no frames, so a PTE of any other kind, set through an explicit (`0x80000`) or virtual
/// (`0x08`) kind override, would map physical VRAM page 0, which the caller does not own.
pub fn empty_backing_kind_ok(
    turing_plus: bool,
    dma_flags: u32,
    kind_override: u32,
    backing_kind: u8,
    virt_kind: u8,
) -> bool {
    let requested = resolve_mapping_pte_kind(
        turing_plus,
        dma_flags,
        kind_override,
        false,
        backing_kind,
        virt_kind,
    );
    let own = resolve_mapping_pte_kind(turing_plus, 0, 0, false, backing_kind, 0);
    requested.is_ok() && requested == own
}

/// Resolves `(pte_kind, read_only, volatile)` for `NVOS46` (`MAP_MEMORY_DMA` / `NV00FE` `MAP`)
/// matching `virtmemMapTo_IMPL` (`virtual_mem.c:1218-1302`) and `dmaUpdateVASpace`
/// (`virt_mem_allocator_gm107.c:1323-1342`).
pub fn resolve_mapping_pte_attrs(
    turing_plus: bool,
    dma_flags: u32,
    kind_override: u32,
    is_sysmem: bool,
    default_gpu_cacheable: bool,
    backing_kind: u8,
    virt_kind: u8,
) -> Result<(u8, bool, bool), NvStatus> {
    let pte_kind = resolve_mapping_pte_kind(
        turing_plus,
        dma_flags,
        kind_override,
        is_sysmem,
        backing_kind,
        virt_kind,
    )?;
    let read_only = match dma_flags & 0x3 {
        // `dmaUpdateVASpace_GF100`: `NVOS46_FLAGS_ACCESS_WRITE_ONLY` (2) sets the
        // read-disable bit only when the MMU format defines it; MMU v2 has no
        // read-disable bit, so write-only succeeds without setting `read_only`.
        0 | 2 => false, // NVOS46_FLAGS_ACCESS_READ_WRITE / WRITE_ONLY
        1 => true,      // NVOS46_FLAGS_ACCESS_READ_ONLY
        _ => return Err(status::INVALID_ARGUMENT),
    };
    let volatile = match (dma_flags >> 17) & 3 {
        0 => !default_gpu_cacheable,
        1 => false,
        2 => true,
        _ => return Err(status::INVALID_ARGUMENT),
    };
    Ok((pte_kind, read_only, volatile))
}

/// The mapping kind field (16:15) of a system memory mapping: REFLECTED alone is refused;
/// the result is DIRECT.
pub fn map_direct(flags: u32) -> Result<u32, NvStatus> {
    if flags >> 15 & 3 == 2 {
        return Err(status::NOT_SUPPORTED);
    }
    Ok(flags & !(3 << 15) | 1 << 15)
}

/// Tests whether the object belongs to the GPU. Video memory is local to its GPU.
/// Stock maps system memory, including pinned user pages, through the target GPU's IOMMU.
pub fn usable_on_gpu(obj: &Object, gpu: u32) -> bool {
    obj.gpu == gpu
}

/// The share of a global `NV_MEMORY_MAPPER` table (`total` entries: mapper slots or queued
/// operation nodes) that one owner (the kernel glue keys it on the uid) may hold. Stock gives each
/// mapper its own queue (`memmapperConstruct_IMPL`, mem_mgr/mem_mapper.c), so one tenant cannot
/// starve another.
/// ponytail: 1024 nodes and 32 mappers per uid, not measured against a real Vulkan client; set 2
/// if a real client trips it.
pub const MEM_MAPPER_OWNER_SHARE: usize = 4;

/// Whether an owner that already holds `owner_used` of `total` entries may take one more.
/// The kernel's own owner (`kernel`) is not limited.
pub fn mem_mapper_owner_may_take(owner_used: usize, total: usize, kernel: bool) -> bool {
    kernel || owner_used < total / MEM_MAPPER_OWNER_SHARE
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;

    #[test]
    fn sysmem_mapping_takes_the_kind_a_depth_or_stencil_surface_resolves_to() {
        // PAGE_KIND_VIRTUAL (0x8) over system memory: Z/S kinds, plain or compressible, map plain
        for virt_kind in (0x01..=0x05u8).chain(0x0a..=0x0e) {
            let kind = resolve_mapping_pte_kind(true, 0x8, 0, true, 0, virt_kind).unwrap();
            assert!(matches!(kind, 0x01..=0x05), "virt_kind {virt_kind:#x}");
            assert!(sysmem_map_kind_ok(kind), "virt_kind {virt_kind:#x}");
        }
        assert!(sysmem_map_kind_ok(0) && sysmem_map_kind_ok(0x06));
        for kind in 0x07..=0x0fu8 {
            assert!(!sysmem_map_kind_ok(kind), "kind {kind:#x}");
        }
    }

    #[test]
    fn gb20x_maps_depth_stencil_kinds_to_generic_memory() {
        // dev_mmu.h (gb202): Z16 1, S8 2, S8Z24 3, ZF32_X24S8 4, Z24S8 5 -> GENERIC_MEMORY 6
        for k in 0x01..=0x05u8 {
            assert_eq!(gmk_only_kind(k), 0x06, "kind {k:#x}");
        }
        // *_COMPRESSIBLE_DISABLE_PLC 0xa..=0xe -> GENERIC_MEMORY_COMPRESSIBLE_DISABLE_PLC 9
        for k in 0x0a..=0x0eu8 {
            assert_eq!(gmk_only_kind(k), 0x09, "kind {k:#x}");
        }
        // PITCH, GMK, GMK_COMPRESSIBLE(_DISABLE_PLC), INVALID and SMSKED_MESSAGE stay
        for k in [0x00u8, 0x06, 0x07, 0x08, 0x09, 0x0f] {
            assert_eq!(gmk_only_kind(k), k, "kind {k:#x}");
        }
        // what resources_for_arch hands a Turing+ depth surface (S8Z24) must not reach a GB20x PTE
        assert_eq!(gmk_only_kind(0x03), 0x06);
    }

    fn none(_: usize) -> Option<Extent> {
        None
    }

    #[test]
    fn empty_backing_keeps_its_smsked_kind() {
        for turing_plus in [false, true] {
            // Default mapping (flags 0, as stock libnvidia-glcore 580.178.04 issues it).
            assert!(empty_backing_kind_ok(
                turing_plus,
                0,
                0,
                KIND_SMSKED_MESSAGE_VOLTA,
                0
            ));
            // Explicit override to an ordinary kind maps VRAM page 0: refused.
            assert!(!empty_backing_kind_ok(
                turing_plus,
                0x8_0000,
                0,
                KIND_SMSKED_MESSAGE_VOLTA,
                0
            ));
            assert!(!empty_backing_kind_ok(
                turing_plus,
                0x8_0000,
                0x06,
                KIND_SMSKED_MESSAGE_VOLTA,
                0
            ));
            // Explicit override naming SMSKED_MESSAGE itself stays allowed.
            assert!(empty_backing_kind_ok(
                turing_plus,
                0x8_0000,
                0xca,
                KIND_SMSKED_MESSAGE_VOLTA,
                0
            ));
            // Virtual kind override to an ordinary kind: refused.
            assert!(!empty_backing_kind_ok(
                turing_plus,
                0x08,
                0,
                KIND_SMSKED_MESSAGE_VOLTA,
                0x06
            ));
            assert!(!empty_backing_kind_ok(
                turing_plus,
                0x08,
                0,
                KIND_SMSKED_MESSAGE_VOLTA,
                0
            ));
            // Both overrides at once are invalid anyway.
            assert!(!empty_backing_kind_ok(
                turing_plus,
                0x8_0008,
                0xca,
                KIND_SMSKED_MESSAGE_VOLTA,
                0xca
            ));
        }
    }

    #[test]
    fn user_pages_backing_refs_share_the_lock_token() {
        let shared = Backing::UserPages {
            lock: 0x1234,
            pages: 0x5678,
            writable: true,
        };
        let object = |handle| Object {
            client: 1,
            handle,
            gpu: 2,
            size: PAGE_4K,
            backing: shared,
            p2p: 0,
            device_read_only: false,
            duped: false,
        };
        let mut table: Table = Table::new();
        table.insert(object(10)).unwrap();
        table.insert(object(11)).unwrap();

        let removed = table.remove(1, 10).unwrap();
        assert!(table.has_backing_ref(removed.gpu, removed.backing));
        assert!(!table.has_backing_ref(
            removed.gpu,
            Backing::UserPages {
                lock: 0x9abc,
                pages: 0x5678,
                writable: true,
            }
        ));
        assert!(!table.has_backing_ref(
            removed.gpu,
            Backing::System {
                pages: 0x1234,
                contiguous: false,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: false,
                shared: false,
                pte_kind: 0,
            }
        ));
    }

    #[test]
    fn video_allocated_bytes_counts_aliased_ranges_once() {
        let backing_a = Backing::Video {
            offset: 0x1000_0000,
            bytes: 0x0400_0000,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };
        let backing_b = Backing::Video {
            offset: 0x2000_0000,
            bytes: 0x0100_0000,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };
        let mut table: Table = Table::new();
        table
            .insert(Object {
                client: 1,
                handle: 10,
                gpu: 7,
                size: 0x0400_0000,
                backing: backing_a,
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        // Duped/IPC alias pointing at the same physical range on the same GPU.
        table
            .insert(Object {
                client: 2,
                handle: 20,
                gpu: 7,
                size: 0x0400_0000,
                backing: backing_a,
                p2p: 0,
                device_read_only: false,
                duped: true,
            })
            .unwrap();
        // Distinct range on the same GPU, plus a range on another GPU.
        table
            .insert(Object {
                client: 1,
                handle: 11,
                gpu: 7,
                size: 0x0100_0000,
                backing: backing_b,
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 3,
                handle: 30,
                gpu: 8,
                size: 0x0400_0000,
                backing: backing_a,
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();

        assert_eq!(table.video_allocated_bytes(7), Ok(0x0500_0000));
        assert_eq!(table.video_allocated_bytes(8), Ok(0x0400_0000));

        // Out-of-order range below existing bases and an overlapping sub-range alias.
        table
            .insert(Object {
                client: 1,
                handle: 12,
                gpu: 7,
                size: 0x0080_0000,
                backing: Backing::Video {
                    offset: 0x0800_0000,
                    bytes: 0x0080_0000,
                    page: PAGE_4K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 2,
                handle: 21,
                gpu: 7,
                size: 0x0100_0000,
                backing: Backing::Video {
                    offset: 0x1100_0000,
                    bytes: 0x0100_0000,
                    page: PAGE_4K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: true,
            })
            .unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x0580_0000));

        // Freeing the original while the alias remains still counts backing_a once.
        table.remove(1, 10).unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x0580_0000));

        // Freeing the alias drops backing_a; sub-range alias (0x0100_0000) + backing_b + 0x0080_0000 remain.
        table.remove(2, 20).unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x0280_0000));

        table.remove(2, 21).unwrap();
        table.remove(1, 12).unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x0100_0000));

        table.remove(1, 11).unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0));
    }

    #[test]
    fn video_heap_stats_reports_largest_contiguous_gap() {
        // 768 MiB heap: [0x1000_0000, 0x3fff_ffff]
        let region = Extent {
            base: 0x1000_0000,
            last: 0x3fff_ffff,
        };
        let mut table: Table = Table::new();
        assert_eq!(table.video_heap_stats(7, region), Ok((0, 0x3000_0000)));

        // Allocate the middle 256 MiB (+ an alias) -> 512 MiB free total, but largest gap is 256 MiB.
        let mid = Backing::Video {
            offset: 0x2000_0000,
            bytes: 0x1000_0000,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 7,
                size: 0x1000_0000,
                backing: mid,
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 2,
                handle: 2,
                gpu: 7,
                size: 0x1000_0000,
                backing: mid,
                p2p: 0,
                device_read_only: false,
                duped: true,
            })
            .unwrap();
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x1000_0000, 0x1000_0000))
        );

        // Allocate 64 MiB at the start -> gaps are 192 MiB and 256 MiB; largest stays 256 MiB.
        table
            .insert(Object {
                client: 1,
                handle: 3,
                gpu: 7,
                size: 0x0400_0000,
                backing: Backing::Video {
                    offset: 0x1000_0000,
                    bytes: 0x0400_0000,
                    page: PAGE_4K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x1400_0000, 0x1000_0000))
        );

        // Fill the trailing 256 MiB -> only the 192 MiB gap remains.
        table
            .insert(Object {
                client: 1,
                handle: 4,
                gpu: 7,
                size: 0x1000_0000,
                backing: Backing::Video {
                    offset: 0x3000_0000,
                    bytes: 0x1000_0000,
                    page: PAGE_4K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x2400_0000, 0x0c00_0000))
        );
    }

    #[test]
    fn workload_video_request() {
        // The first video memory request of the captured CUDA run.
        let mut block = [0u8; PARAMS];
        put(&mut block, 0, 0xc1d0_0001);
        put(&mut block, 8, 0x1_c101);
        put(&mut block, 24, 0x1800_0000);
        put_quad(&mut block, 64, 0x28_0000);
        put_quad(&mut block, 72, 0x20_0000);
        let region = VideoRegion {
            base: 0,
            last: 0x7_eef5_ffff,
        };
        let held = |index: usize| {
            (index == 0).then_some(Extent {
                base: 0,
                last: 0x3f_ffff,
            })
        };
        let granted = video(&mut block, &region, &held).unwrap();
        assert_eq!(
            (granted.offset, granted.size, granted.page),
            (0x40_0000, 0x40_0000, PAGE_2M)
        );
        let reply = Params::read(&block);
        assert_eq!((reply.attr, reply.attr2), (0x1180_0000, 0x10_0005));
        assert_eq!(
            (reply.size, reply.alignment, reply.offset, reply.limit),
            (0x40_0000, 0x20_0000, 0x40_0000, 0x3f_ffff)
        );
    }

    #[test]
    fn fixed_video_offset_below_alignment_larger_than_size_does_not_trap() {
        // A fixed 4 KiB request with a 2 MiB alignment hint at an offset 128 KiB into a
        // 2 MiB block: the part of the offset below the alignment (128 KiB) is larger than
        // the page-rounded size (64 KiB). The original's NvU64 arithmetic wraps; it must
        // not be an overflow trap (a kernel oops in the module build).
        let mut block = [0u8; PARAMS];
        put(&mut block, 0, 0xc1d0_0001);
        put(&mut block, 8, FLAG_FIXED | FLAG_ALIGNMENT_HINT);
        put_quad(&mut block, 64, 0x1000);
        put_quad(&mut block, 72, 0x20_0000);
        put_quad(&mut block, 80, 0x42_0000);
        let region = VideoRegion {
            base: 0,
            last: 0x7_eef5_ffff,
        };
        let granted = video(&mut block, &region, &none).unwrap();
        assert_eq!(granted.offset, 0x40_0000);
        let reply = Params::read(&block);
        assert_eq!(reply.alignment, 0x20_0000);
        assert_eq!(reply.size, 0x1_0000u64.wrapping_sub(0x2_0000));
        assert_eq!(reply.limit, reply.size.wrapping_sub(1));
    }

    #[test]
    fn first_fit_skips_holes_that_are_too_small() {
        let used = [
            Extent {
                base: 0x20_0000,
                last: 0x20_ffff,
            },
            Extent {
                base: 0,
                last: 0xffff,
            },
        ];
        let list = |index: usize| used.get(index).copied();
        assert_eq!(
            first_fit(0, 0xff_ffff, 0x1_0000, 0x1_0000, &list),
            Some(0x1_0000)
        );
        assert_eq!(
            first_fit(0, 0xff_ffff, 0x20_0000, 0x20_0000, &list),
            Some(0x40_0000)
        );
        assert_eq!(first_fit(0, 0xff_ffff, 0x100_0000, 0x1_0000, &list), None);
        assert_eq!(
            first_fit(0, 0xff_ffff, 0x100_0000, 0x1_0000, &none),
            Some(0)
        );
    }

    #[test]
    fn heap_grows_down_from_the_top() {
        let heap = Extent {
            base: 0x500_0000,
            last: (1 << 49) - 1,
        };
        let range = Extent {
            base: GIB4,
            last: (1 << 49) - 1,
        };
        assert_eq!(
            heap_fit(heap, range, 0x100_0000, 0x20_0000, true, &none),
            Some(0x1_ffff_ff00_0000)
        );
        assert_eq!(
            heap_fit(heap, range, 0x100_0000, 0x20_0000, false, &none),
            Some(GIB4)
        );
    }

    #[test]
    fn os_descriptor_flags() {
        assert!(os_descriptor(0x4000_1010, 0x7f00_0020_0000, 0x1f_ffff).is_ok());
        assert_eq!(
            os_descriptor(0x1010, 0x7f00_0020_0000, 0x1f_ffff),
            Err(status::INVALID_FLAGS)
        );
        assert_eq!(
            os_descriptor(0x4000_1010, 0x7f00_0020_0001, 0x1f_ffff),
            Err(status::NOT_SUPPORTED)
        );
        assert_eq!(
            os_descriptor(0x4000_1010, 0x7f00_0020_0000, u64::MAX),
            Err(status::INVALID_LIMIT)
        );
    }

    #[test]
    fn video_allocated_bytes_and_heap_stats_dedup_aliases_and_find_largest_gap() {
        let region = Extent {
            base: 0x1000_0000,
            last: 0x3fff_ffff,
        };
        let mut table: Table = Table::new();
        assert_eq!(table.video_heap_stats(7, region), Ok((0, 0x3000_0000)));

        let mid = Backing::Video {
            offset: 0x2000_0000,
            bytes: 0x1000_0000,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 7,
                size: 0x1000_0000,
                backing: mid,
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 2,
                handle: 2,
                gpu: 7,
                size: 0x1000_0000,
                backing: mid,
                p2p: 0,
                device_read_only: false,
                duped: true,
            })
            .unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x1000_0000));
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x1000_0000, 0x1000_0000))
        );
        table
            .insert(Object {
                client: 1,
                handle: 3,
                gpu: 7,
                size: 0x0400_0000,
                backing: Backing::Video {
                    offset: 0x1000_0000,
                    bytes: 0x0400_0000,
                    page: PAGE_4K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x1400_0000));
        assert_eq!(
            table.video_heap_stats(7, region),
            Ok((0x1400_0000, 0x1000_0000))
        );
    }

    fn make_video_block(size: u64, physicality: u32, flags: u32, align: u64) -> [u8; PARAMS] {
        let mut block = [0u8; PARAMS];
        put(&mut block, 0, 0xc1d0_0001);
        put(&mut block, 8, flags);
        put(&mut block, 24, physicality << 27);
        put_quad(&mut block, 64, size);
        put_quad(&mut block, 72, align);
        block
    }

    #[test]
    fn allow_noncontiguous_fallback_spans_holes_and_cleans_up() {
        // 16 MiB VRAM region split by a 4 MiB blocker at [4 MiB, 8 MiB):
        // Hole 0: [0, 4 MiB) (4 MiB), Hole 1: [8 MiB, 16 MiB) (8 MiB).
        let region = VideoRegion {
            base: 0,
            last: 0x00ff_ffff,
        };
        let mut table: Table = Table::new();
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 7,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0040_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_2M,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();

        // Contiguous-only 10 MiB fails with NO_MEMORY.
        let mut contig_blk = make_video_block(0x00a0_0000, 2, 0, 0);
        assert_eq!(
            table.video_alloc(7, &mut contig_blk, &region),
            Err(status::NO_MEMORY)
        );
        assert_eq!(table.scatter_segment_count(), 0);

        // ALLOW_NONCONTIGUOUS with alignment > frame_page (4 MiB > 2 MiB) fails with INVALID_ARGUMENT.
        let mut bad_align = make_video_block(0x00a0_0000, 3, FLAG_ALIGNMENT_FORCE, 0x0040_0000);
        assert_eq!(
            table.video_alloc(7, &mut bad_align, &region),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(table.scatter_segment_count(), 0);

        // ALLOW_NONCONTIGUOUS 10 MiB succeeds across Hole 0 (4 MiB) + Hole 1 (6 MiB).
        let mut scatter_blk = make_video_block(0x00a0_0000, 3, 0, 0);
        let granted = table.video_alloc(7, &mut scatter_blk, &region).unwrap();
        assert_eq!(granted.offset, 0);
        assert_eq!(granted.size, 0x00a0_0000);
        assert_eq!(granted.page, PAGE_2M);
        assert_ne!(granted.scatter_id, 0);
        assert_eq!(table.scatter_segment_count(), 2);

        let reply = Params::read(&scatter_blk);
        assert_eq!(reply.physicality(), 1); // NONCONTIGUOUS
        assert_eq!(reply.offset, 0);
        assert_eq!(reply.limit, 0x00a0_0000 - 1);

        let scatter_obj = Object {
            client: 1,
            handle: 2,
            gpu: 7,
            size: granted.size,
            backing: Backing::Video {
                offset: granted.offset,
                bytes: granted.size,
                page: granted.page,
                pte_kind: granted.pte_kind,
                scatter_id: granted.scatter_id,
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        };
        table.insert(scatter_obj).unwrap();

        // Physical lookup across both segments:
        assert_eq!(table.video_phys_at(&scatter_obj, 0), Some((0, 0x0040_0000)));
        assert_eq!(
            table.video_phys_at(&scatter_obj, 0x0020_0000),
            Some((0x0020_0000, 0x0020_0000))
        );
        assert_eq!(
            table.video_phys_at(&scatter_obj, 0x0040_0000),
            Some((0x0080_0000, 0x0060_0000))
        );
        assert_eq!(
            table.video_phys_at(&scatter_obj, 0x0080_0000),
            Some((0x00c0_0000, 0x0020_0000))
        );
        assert_eq!(table.video_phys_at(&scatter_obj, 0x00a0_0000), None);

        // Single-pass visit_video_range across both segments (partial sub-range straddling boundary):
        let mut visited = [(0u64, 0u64, 0u64); 4];
        let mut count = 0usize;
        table
            .visit_video_range(&scatter_obj, 0x0020_0000, 0x0060_0000, |d, p, l| {
                visited[count] = (d, p, l);
                count += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(count, 2);
        assert_eq!(
            &visited[..count],
            &[
                (0, 0x0020_0000, 0x0020_0000),
                (0x0020_0000, 0x0080_0000, 0x0040_0000),
            ]
        );
        // collect_video_range_extents produces the exact physical Extent slice for scatter BAR1 mmap.
        let collected = table
            .collect_video_range_extents(&scatter_obj, 0x0020_0000, 0x0060_0000)
            .unwrap();
        assert_eq!(
            collected,
            &[
                Extent {
                    base: 0x0020_0000,
                    last: 0x003f_ffff,
                },
                Extent {
                    base: 0x0080_0000,
                    last: 0x00bf_ffff,
                },
            ]
        );

        // Heap stats & allocated bytes reflect all 14 MiB used, 2 MiB remaining at [14 MiB, 16 MiB).
        assert_eq!(table.video_allocated_bytes(7), Ok(0x00e0_0000));
        assert_eq!(
            table.video_heap_stats(
                7,
                Extent {
                    base: region.base,
                    last: region.last
                }
            ),
            Ok((0x00e0_0000, 0x0020_0000))
        );

        // Next 2 MiB allocation lands at 0x00e0_0000 without overlapping any scatter segment.
        let mut tail_blk = make_video_block(0x0020_0000, 3, 0, 0);
        let tail = table.video_alloc(7, &mut tail_blk, &region).unwrap();
        assert_eq!(tail.offset, 0x00e0_0000);
        assert_eq!(tail.scatter_id, 0);
        assert_eq!(Params::read(&tail_blk).physicality(), 2); // CONTIGUOUS

        // Duped alias keeps scatter alive until both original and alias are removed.
        let mut dup_obj = scatter_obj;
        dup_obj.client = 2;
        dup_obj.handle = 99;
        dup_obj.duped = true;
        table.insert(dup_obj).unwrap();
        assert_eq!(table.video_allocated_bytes(7), Ok(0x00e0_0000));

        let removed_orig = table.remove(1, 2).unwrap();
        assert!(table.has_backing_ref(removed_orig.gpu, removed_orig.backing));
        assert_eq!(table.scatter_segment_count(), 2);

        let removed_dup = table.remove(2, 99).unwrap();
        assert!(!table.has_backing_ref(removed_dup.gpu, removed_dup.backing));
        table.release_video_scatter(removed_dup.backing);
        assert_eq!(table.scatter_segment_count(), 0);
        assert_eq!(table.video_allocated_bytes(7), Ok(0x0040_0000));
    }

    #[test]
    fn explicit_noncontiguous_and_reverse_and_post_alloc_failure_cleanup() {
        let region = VideoRegion {
            base: 0,
            last: 0x00bf_ffff, // 12 MiB
        };
        let mut table: Table = Table::new();
        // Blocker in the middle [4 MiB, 8 MiB).
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 3,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0040_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_2M,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();

        // Explicit NONCONTIGUOUS(1) that fits in a single hole: succeeds with scatter_id=0 and physicality=1.
        let mut single_nc = make_video_block(0x0020_0000, 1, 0, 0);
        let g1 = table.video_alloc(3, &mut single_nc, &region).unwrap();
        assert_eq!(g1.offset, 0);
        assert_eq!(g1.scatter_id, 0);
        assert_eq!(Params::read(&single_nc).physicality(), 1);
        assert_eq!(table.scatter_segment_count(), 0);

        // Reverse non-contiguous 6 MiB takes [8 MiB, 12 MiB) first, then [2 MiB, 4 MiB).
        let mut rev_blk = make_video_block(0x0060_0000, 3, FLAG_REVERSE, 0);
        let g2 = table.video_alloc(3, &mut rev_blk, &region).unwrap();
        assert_eq!(g2.offset, 0x0080_0000);
        assert_ne!(g2.scatter_id, 0);
        assert_eq!(table.scatter_segment_count(), 2);
        let rev_obj = Object {
            client: 1,
            handle: 2,
            gpu: 3,
            size: g2.size,
            backing: Backing::Video {
                offset: g2.offset,
                bytes: g2.size,
                page: g2.page,
                pte_kind: g2.pte_kind,
                scatter_id: g2.scatter_id,
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        };
        assert_eq!(
            table.video_phys_at(&rev_obj, 0),
            Some((0x0080_0000, 0x0040_0000))
        );
        assert_eq!(
            table.video_phys_at(&rev_obj, 0x0040_0000),
            Some((0x0020_0000, 0x0020_0000))
        );
        table.free_scatter_id(g2.scatter_id);
        assert_eq!(table.scatter_segment_count(), 0);

        // Post-placement failure (e.g. VIRTUAL_ONLY flag LAZY) must release scatter slots.
        let mut fail_blk = make_video_block(0x0060_0000, 3, FLAG_LAZY, 0);
        assert_eq!(
            table.video_alloc(3, &mut fail_blk, &region),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(table.scatter_segment_count(), 0);

        // Fixed NONCONTIGUOUS request with DEFAULT (64 KiB) pages: 64 KiB - 8 KiB does not underflow.
        let mut fixed_default = make_video_block(0x1000, 1, FLAG_FIXED | FLAG_ALIGNMENT_HINT, 0);
        put_quad(&mut fixed_default, 72, 0x1_0000);
        put_quad(&mut fixed_default, 80, 0x2000);
        let g_default = table
            .video_alloc(3, &mut fixed_default, &region)
            .expect("fixed default-page alignment adjustment must succeed");
        assert_eq!(g_default.scatter_id, 0);
        assert_eq!(table.scatter_segment_count(), 0);
        let reply_default = Params::read(&fixed_default);
        assert_eq!(reply_default.size, 0x1_0000u64 - 0x2000);
        assert_eq!(reply_default.limit, reply_default.size - 1);

        // Explicit 4 KiB page fixed NONCONTIGUOUS request where (offset % alignment) > size
        // (0x2000 > 0x1000): must wrap in NvU64 arithmetic (matching the original driver)
        // without trapping or leaking scatter slots.
        let mut fixed_underflow = make_video_block(0x1000, 1, FLAG_FIXED | FLAG_ALIGNMENT_HINT, 0);
        put(&mut fixed_underflow, 24, (1 << 27) | (1 << 23)); // NONCONTIGUOUS | PAGE_SIZE=4K
        put_quad(&mut fixed_underflow, 72, 0x1_0000);
        put_quad(&mut fixed_underflow, 80, 0x2000);
        let g_fixed = table
            .video_alloc(3, &mut fixed_underflow, &region)
            .expect("fixed 4K wrapping alignment adjustment must not trap");
        assert_eq!(g_fixed.page, PAGE_4K);
        assert_eq!(g_fixed.scatter_id, 0);
        assert_eq!(table.scatter_segment_count(), 0);
        let reply = Params::read(&fixed_underflow);
        assert_eq!(reply.size, 0x1000u64.wrapping_sub(0x2000));
        assert_eq!(reply.limit, reply.size.wrapping_sub(1));
    }

    #[test]
    fn scatter_chains_are_deduplicated_across_aliases_and_export_pins() {
        let region = VideoRegion {
            base: 0,
            last: 0x00ff_ffff, // 16 MiB
        };
        let mut table: Table = Table::new();
        // Blocker at [4 MiB, 8 MiB) splits VRAM into [0, 4 MiB) and [8 MiB, 16 MiB).
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 5,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0040_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_2M,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();

        // Allocate a 10 MiB scattered object across both holes (2 segments).
        let mut blk = make_video_block(0x00a0_0000, 3, 0, 0);
        let granted = table.video_alloc(5, &mut blk, &region).unwrap();
        assert_ne!(granted.scatter_id, 0);
        let backing = Backing::Video {
            offset: granted.offset,
            bytes: granted.size,
            page: granted.page,
            pte_kind: granted.pte_kind,
            scatter_id: granted.scatter_id,
        };
        let obj = Object {
            client: 1,
            handle: 2,
            gpu: 5,
            size: granted.size,
            backing,
            p2p: 0,
            device_read_only: false,
            duped: false,
        };
        table.insert(obj).unwrap();
        // Add a duped handle and two export pins referencing the exact same scatter_id.
        table
            .insert(Object {
                client: 2,
                handle: 3,
                device_read_only: false,
                duped: true,
                ..obj
            })
            .unwrap();
        assert!(table.pin_export(5, backing));
        assert!(table.pin_export(5, backing));

        // Each distinct scatter chain must only be walked once (1 contiguous blocker + 2 scatter segments = 3).
        table.collect_video_extents(5).unwrap();
        assert_eq!(table.scratch.as_slice().len(), 3);
        assert_eq!(table.video_allocated_bytes(5), Ok(0x00e0_0000));
        assert_eq!(
            table.video_heap_stats(
                5,
                Extent {
                    base: region.base,
                    last: region.last
                }
            ),
            Ok((0x00e0_0000, 0x0020_0000))
        );

        // Drop both live objects so the scatter chain is held ONLY by export pins.
        assert!(table.remove(1, 2).is_some());
        assert!(table.remove(2, 3).is_some());
        assert!(table.has_backing_ref(5, backing));
        table.collect_video_extents(5).unwrap();
        assert_eq!(table.scratch.as_slice().len(), 3);
        assert_eq!(table.video_allocated_bytes(5), Ok(0x00e0_0000));

        // Next 2 MiB allocation must still avoid the export-pinned scatter extents and land at 14 MiB.
        let mut tail_blk = make_video_block(0x0020_0000, 3, 0, 0);
        let tail = table.video_alloc(5, &mut tail_blk, &region).unwrap();
        assert_eq!(tail.offset, 0x00e0_0000);

        // Unpin both export pins and release the scatter chain.
        table.unpin_export(5, backing);
        assert!(table.has_backing_ref(5, backing));
        table.unpin_export(5, backing);
        assert!(!table.has_backing_ref(5, backing));
        table.release_video_scatter(backing);
        assert_eq!(table.scatter_segment_count(), 0);
        assert_eq!(table.video_allocated_bytes(5), Ok(0x0040_0000));
    }

    /// A CPU map pin keeps a freed scatter object's frames and chain until the device file
    /// that holds the mmap record is released.
    #[test]
    fn cpu_map_pin_holds_a_freed_scatter_chain_until_its_file_is_released() {
        let region = VideoRegion {
            base: 0,
            last: 0x00ff_ffff,
        };
        let mut table: Table = Table::new();
        let blocker = Backing::Video {
            offset: 0x0040_0000,
            bytes: 0x0040_0000,
            page: PAGE_2M,
            pte_kind: 0,
            scatter_id: 0,
        };
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 5,
                size: 0x0040_0000,
                backing: blocker,
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        let mut blk = make_video_block(0x00a0_0000, 3, 0, 0);
        let granted = table.video_alloc(5, &mut blk, &region).unwrap();
        assert_ne!(granted.scatter_id, 0);
        let backing = Backing::Video {
            offset: granted.offset,
            bytes: granted.size,
            page: granted.page,
            pte_kind: granted.pte_kind,
            scatter_id: granted.scatter_id,
        };
        table
            .insert(Object {
                client: 1,
                handle: 2,
                gpu: 5,
                size: granted.size,
                backing,
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        let slot = table.reserve_cpu_map_pin().unwrap();
        table.commit_cpu_map_pin(slot, 0x55, 5, backing);
        // The free of the object (gpu.rs destruct): the pin is a backing reference, so the
        // chain is not released and its frames stay out of the allocator.
        assert!(table.remove(1, 2).is_some());
        assert!(table.has_backing_ref(5, backing));
        assert_eq!(table.video_allocated_bytes(5), Ok(0x00e0_0000));
        // The same after a rebuild of the extent cache.
        assert_eq!(table.video_allocated_bytes(6), Ok(0));
        assert_eq!(table.video_allocated_bytes(5), Ok(0x00e0_0000));
        let mut next = make_video_block(0x0020_0000, 3, 0, 0);
        assert_eq!(
            table.video_alloc(5, &mut next, &region).unwrap().offset,
            0x00e0_0000
        );
        // Another file's release changes nothing.
        table.release_cpu_map_pins(0x66);
        assert!(table.has_backing_ref(5, backing));
        assert_eq!(table.video_allocated_bytes(5), Ok(0x00e0_0000));
        // The release of the file: the chain and its frames are free.
        table.release_cpu_map_pins(0x55);
        assert!(!table.has_backing_ref(5, backing));
        assert_eq!(table.scatter_segment_count(), 0);
        assert_eq!(table.video_allocated_bytes(5), Ok(0x0040_0000));
    }

    #[test]
    fn video_orphan_drop_keeps_an_export_pinned_scatter_chain() {
        let region = VideoRegion {
            base: 0,
            last: 0x00ff_ffff,
        };
        let mut table: Table = Table::new();
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 5,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0040_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_2M,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        let mut blk = make_video_block(0x00a0_0000, 3, 0, 0);
        let granted = table.video_alloc(5, &mut blk, &region).unwrap();
        assert_ne!(granted.scatter_id, 0);
        let backing = Backing::Video {
            offset: granted.offset,
            bytes: granted.size,
            page: granted.page,
            pte_kind: granted.pte_kind,
            scatter_id: granted.scatter_id,
        };
        table
            .insert(Object {
                client: 1,
                handle: 0,
                gpu: 5,
                size: granted.size,
                backing,
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        assert!(table.pin_export(5, backing));

        table.drop_video_orphan(5, granted.offset);
        assert!(table.has_backing_ref(5, backing));
        assert_eq!(table.scatter_segment_count(), 2);
        assert_eq!(table.video_allocated_bytes(5), Ok(0x00e0_0000));

        table.unpin_export(5, backing);
        assert!(!table.has_backing_ref(5, backing));
        table.release_video_scatter(backing);
        assert_eq!(table.scatter_segment_count(), 0);
        assert_eq!(table.video_allocated_bytes(5), Ok(0x0040_0000));
    }

    #[test]
    fn virtual_alloc_reserved_skips_gsp_split_vas_range() {
        let mut table: Table = Table::new();
        let heap = Heap {
            start: 0x0500_0000,
            limit: (1u64 << 49) - 1,
            externally_owned: false,
        };
        let reserved = Extent {
            base: 0x1_0000_0000,
            last: 0x1_1fff_ffff,
        };
        let mut block = [0u8; PARAMS];
        // Request 1 MiB inside [0x1_0000_0000, 0x1_4000_0000]: must be placed
        // past GSP-RM's split-VAS window [0x1_0000_0000, 0x1_1fff_ffff].
        put(&mut block, 0, 1); // owner
        put(&mut block, 8, FLAG_VIRTUAL | FLAG_USE_BEGIN_END);
        put_quad(&mut block, 48, 0x1_0000_0000); // range_lo
        put_quad(&mut block, 56, 0x1_4000_0000); // range_hi
        put_quad(&mut block, 64, 0x0010_0000); // size = 1 MiB
        put_quad(&mut block, 72, 0x0001_0000); // align = 64 KiB
        let ext = table
            .virtual_alloc_reserved(1, 0, &mut block, &heap, Some(reserved))
            .unwrap()
            .expect("allocation should succeed past reserved window");
        assert!(
            ext.base > reserved.last,
            "got base {:#x}, expected > {:#x}",
            ext.base,
            reserved.last
        );
    }

    #[test]
    fn reverse_video_alloc_merges_overlapping_extents_and_guards_zero_inputs() {
        assert_eq!(first_fit(0, 0xffff, 0, 0x1000, &none), None);
        assert_eq!(first_fit(0, 0xffff, 0x1000, 0, &none), None);
        assert_eq!(last_fit(0, 0xffff, 0, 0x1000, &none), None);
        assert_eq!(last_fit(0, 0xffff, 0x1000, 0, &none), None);
        assert_eq!(whole_aligned_bytes(u64::MAX - 0x10, u64::MAX, PAGE_64K), 0);

        let mut table: Table = Table::new();
        // Two overlapping extents where the second has a larger `base` but smaller `last`:
        // without merging, a FLAG_REVERSE scan would hand out space inside the first extent.
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 7,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0010_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_64K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        table
            .insert(Object {
                client: 2,
                handle: 2,
                gpu: 7,
                size: 0x0010_0000,
                backing: Backing::Video {
                    offset: 0x0020_0000,
                    bytes: 0x0010_0000,
                    page: PAGE_64K,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: true,
            })
            .unwrap();

        let mut block = [0u8; PARAMS];
        put(&mut block, 0, 0xc1d0_0001);
        put(&mut block, 8, FLAG_REVERSE);
        put(&mut block, 24, 0x1100_0000); // VIDMEM + 64K + contiguous
        put_quad(&mut block, 64, 0x0010_0000);
        let region = VideoRegion {
            base: 0,
            last: 0x004f_ffff,
        };
        let granted = table.video_alloc(7, &mut block, &region).unwrap();
        // Must land at 0, below the merged extent [0x10_0000, 0x4f_ffff]; without merging,
        // the descending walk would hand out 0x0040_0000 inside the first extent.
        assert_eq!(granted.offset, 0);
    }

    #[test]
    fn video_usage_tells_private_owned_and_duplicated_objects_apart() {
        let video = |offset: u64, bytes: u64| Backing::Video {
            offset,
            bytes,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };
        let object = |client: u32, handle: u32, gpu: u32, backing: Backing, duped: bool| Object {
            client,
            handle,
            gpu,
            size: match backing {
                Backing::Video { bytes, .. } => bytes,
                _ => 0x1000,
            },
            backing,
            p2p: 0,
            device_read_only: false,
            duped,
        };
        let mut table: Table = Table::new();
        let shared = video(0x2000_0000, 0x0100_0000);
        for o in [
            // client 1: one object of its own, and the owner of a shared one
            object(1, 1, 7, video(0x1000_0000, 0x0400_0000), false),
            object(1, 2, 7, shared, false),
            // client 2: a duplicate of it, and an object that starts at the same offset but is shorter
            object(2, 3, 7, shared, true),
            object(2, 4, 7, video(0x2000_0000, 0x0010_0000), false),
            // another GPU, and memory that is not video memory: not reported
            object(3, 5, 8, video(0x1000_0000, 0x0400_0000), false),
            object(
                1,
                6,
                7,
                Backing::Virtual {
                    space: 9,
                    range: None,
                    pte_kind: 0,
                    page_size: PAGE_4K,
                    sparse: false,
                },
                false,
            ),
        ] {
            table.insert(o).unwrap();
        }
        let mut seen = std::vec::Vec::new();
        table
            .video_usage(7, |client, bytes, share| seen.push((client, bytes, share)))
            .unwrap();
        seen.sort_by_key(|&(client, bytes, _)| (client, bytes));
        assert_eq!(
            seen,
            [
                (1, 0x0100_0000, VideoShare::Owned),
                (1, 0x0400_0000, VideoShare::Private),
                (2, 0x0010_0000, VideoShare::Private),
                (2, 0x0100_0000, VideoShare::Duped),
            ]
        );
        // the owner frees its handle: the duplicate is then the only holder
        table.remove(1, 2).unwrap();
        let mut seen = std::vec::Vec::new();
        table
            .video_usage(7, |client, bytes, share| seen.push((client, bytes, share)))
            .unwrap();
        assert!(seen.contains(&(2, 0x0100_0000, VideoShare::Private)));
    }

    #[test]
    fn nonfixed_virtual_memory_excludes_server_reserved_and_rejects_oversized_kind_override() {
        let heap = Heap {
            start: 0x1_0000_0000,
            limit: 0x1_3fff_ffff,
            externally_owned: false,
        };
        let srv = Extent {
            base: 0x1_0000_0000,
            last: 0x1_1fff_ffff,
        };
        let mut block = [0u8; PARAMS];
        put(&mut block, 0, 0xc1d0_0001);
        put(&mut block, 8, FLAG_VIRTUAL);
        put(&mut block, 24, 2 << 23);
        put_quad(&mut block, 64, 0x0010_0000);
        // Even with an empty `sorted_used`, nonfixed placement must skip `server_reserved`.
        let ext = virtual_memory_sorted_for_arch(&mut block, &heap, &[], Some(srv), true)
            .unwrap()
            .unwrap();
        assert!(ext.base > srv.last);

        // Fixed placement overlapping `server_reserved` must fail with INSUFFICIENT_RESOURCES.
        let mut fixed_block = [0u8; PARAMS];
        put(&mut fixed_block, 0, 0xc1d0_0001);
        put(&mut fixed_block, 8, FLAG_VIRTUAL | FLAG_FIXED);
        put(&mut fixed_block, 24, 2 << 23);
        put_quad(&mut fixed_block, 80, srv.base);
        put_quad(&mut fixed_block, 64, 0x0010_0000);
        assert_eq!(virtual_selected_page_size(&fixed_block, true), PAGE_64K);
        assert_eq!(
            virtual_memory_sorted_for_arch(&mut fixed_block, &heap, &[], Some(srv), true),
            Err(status::INSUFFICIENT_RESOURCES)
        );

        // Reverse contiguous search over nested overlapping extents ([4, 12) + [6, 8) MiB
        // in 16 MiB) must not allocate inside [10, 16) MiB.
        let region16 = VideoRegion {
            base: 0,
            last: 0x00ff_ffff,
        };
        let nested = [
            Extent {
                base: 0x0040_0000,
                last: 0x00bf_ffff,
            },
            Extent {
                base: 0x0060_0000,
                last: 0x007f_ffff,
            },
        ];
        let mut rev_req = make_video_block(0x0060_0000, 1, FLAG_REVERSE, 0);
        assert_eq!(
            video_sorted(&mut rev_req, &region16, &nested),
            Err(status::NOT_SUPPORTED)
        );

        // Non-Turing path must reject `kind_override > 0xff` instead of truncating.
        assert_eq!(
            resolve_mapping_pte_attrs(false, 0x8_0000, 0x106, false, true, 0, 0),
            Err(status::INVALID_ARGUMENT)
        );

        // Turing+ compression: compressible VRAM backing preserves compressible PTE kinds,
        // while uncompressed VRAM or sysmem backings downgrade to uncompressed kinds.
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0, 0, false, true, 0x08, 0),
            Ok((0x08, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0, 0, false, true, 0x0c, 0),
            Ok((0x0c, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x08, 0, false, true, 0x06, 0x08),
            Ok((0x06, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x8_0000, 0x0c, false, true, 0x06, 0),
            Ok((0x03, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x8_0000, 0x08, true, false, 0x08, 0),
            Ok((0x06, false, true))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x08, 0, false, true, 0x08, 0x0c),
            Ok((0x0c, false, false))
        );
        // Write-only (`flags & 3 == 2`) succeeds without setting read_only, matching 580.178.04
        // `dmaUpdateVASpace_GF100`, while invalid access (3) is rejected.
        assert_eq!(
            resolve_mapping_pte_attrs(true, 2, 0, false, true, 0x06, 0),
            Ok((0x06, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 3, 0, false, true, 0x06, 0),
            Err(status::INVALID_ARGUMENT)
        );
        // Legacy Volta explicit kind overrides (`0xfe` -> `0x06`, `0xca` -> `0x0f`) translate
        // consistently with `ga10x_kind`, while unknown Turing+ overrides remain rejected.
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x8_0000, 0xfe, false, true, 0x06, 0),
            Ok((0x06, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x8_0000, 0xca, false, true, 0x06, 0),
            Ok((0x0f, false, false))
        );
        assert_eq!(
            resolve_mapping_pte_attrs(true, 0x8_0000, 0xff, false, true, 0x06, 0),
            Err(status::INVALID_ARGUMENT)
        );

        // Turing+ Virtual allocation with COMPR_REQUIRED (1) downgrades the returned attr
        // field to COMPR_ANY (2) because compression is conditional on the mapped backing,
        // while keeping the compressible virtual PTE kind (0x08).
        let mut virt_req = make_video_block(PAGE_64K, 1, FLAG_VIRTUAL, 0);
        let mut virt_params = Params::read(&virt_req);
        virt_params.attr = (2 << 23) | (1 << 12); // PAGE_64K + COMPR_REQUIRED (1)
        let _ = resources_for_arch(&mut virt_params, Space::Virtual, true, false).unwrap();
        assert_eq!((virt_params.attr >> 12) & 3, 2);
        assert_eq!(virt_params.format, 0x08);
        virt_params.write(&mut virt_req);
    }

    #[test]
    fn explicit_noncontiguous_prefers_single_contiguous_span_before_scattering() {
        let region = VideoRegion {
            base: 0,
            last: 0x03ff_ffff, // 64 MiB
        };
        let mut table: Table = Table::new();
        // Blocker at [4 MiB, 8 MiB) leaves a small 4 MiB hole at [0, 4 MiB) and a
        // large 56 MiB contiguous free region at [8 MiB, 64 MiB).
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 3,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0040_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_2M,
                    pte_kind: 0x06,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        // A 20 MiB explicit NONCONTIGUOUS(1) request must prefer the contiguous 56 MiB span
        // at 8 MiB (scatter_id = 0) instead of splitting across [0, 4 MiB) + [8 MiB, 24 MiB).
        let mut req = make_video_block(0x0140_0000, 1, 0, 0);
        let granted = table.video_alloc(3, &mut req, &region).unwrap();
        assert_eq!(granted.offset, 0x0080_0000);
        assert_eq!(granted.scatter_id, 0);
        assert_eq!(Params::read(&req).physicality(), 1);
        assert_eq!(table.scatter_segment_count(), 0);
    }

    #[test]
    fn video_cache_matches_exact_rebuild_across_mutations() {
        let mut table: Table = Table::new();
        let make_vid = |client: u32, handle: u32, gpu: u32, offset: u64, bytes: u64| Object {
            client,
            handle,
            gpu,
            size: bytes,
            device_read_only: false,
            duped: false,
            p2p: 0,
            backing: Backing::Video {
                offset,
                bytes,
                page: PAGE_64K,
                pte_kind: 0,
                scatter_id: 0,
            },
        };
        let check = |table: &mut Table, gpu: u32| {
            table.ensure_video_cache(gpu).unwrap();
            let cached = table.video_cache.as_slice()[..table.video_cache_len].to_vec();
            let _ = table.collect_video_extents(gpu).unwrap();
            sort_extents_by_base(table.scratch.as_mut_slice());
            let merged_len = merge_sorted_extents(table.scratch.as_mut_slice());
            let expected = table.scratch.as_slice()[..merged_len].to_vec();
            assert_eq!(cached, expected);
            let region = Extent {
                base: 0,
                last: 0x0fff_ffff,
            };
            let stats = table.video_heap_stats(gpu, region).unwrap();
            let used: u64 = expected.iter().map(|e| e.last - e.base + 1).sum();
            assert_eq!(stats.0, used);
            assert_eq!(table.video_allocated_bytes(gpu).unwrap(), used);
        };

        // Prime cache on gpu 0, then insert adjacent & gapped ranges.
        check(&mut table, 0);
        table
            .insert(make_vid(1, 1, 0, 0x10_0000, 0x1_0000))
            .unwrap();
        table
            .insert(make_vid(1, 2, 0, 0x11_0000, 0x1_0000))
            .unwrap();
        table
            .insert(make_vid(1, 3, 0, 0x12_0000, 0x1_0000))
            .unwrap();
        // Should coalesce into 1 merged extent.
        assert_eq!(table.video_cache_len, 1);
        check(&mut table, 0);

        // Middle removal splits into 2 extents.
        table.remove(1, 2).unwrap();
        assert_eq!(table.video_cache_len, 2);
        check(&mut table, 0);

        // Re-inserting bridges both back into 1 extent.
        table
            .insert(make_vid(1, 2, 0, 0x11_0000, 0x1_0000))
            .unwrap();
        assert_eq!(table.video_cache_len, 1);
        check(&mut table, 0);

        // Head shrink, tail shrink, and full delete.
        table.remove(1, 1).unwrap();
        check(&mut table, 0);
        table.remove(1, 3).unwrap();
        check(&mut table, 0);
        table.remove(1, 2).unwrap();
        assert_eq!(table.video_cache_len, 0);
        check(&mut table, 0);

        // Duped / aliased handles + export pin + unpin + remove: stays valid without rebuild!
        let b = Backing::Video {
            offset: 0x20_0000,
            bytes: 0x2_0000,
            page: PAGE_64K,
            pte_kind: 0,
            scatter_id: 0,
        };
        table
            .insert(make_vid(1, 10, 0, 0x20_0000, 0x2_0000))
            .unwrap();
        table
            .insert(make_vid(2, 11, 0, 0x20_0000, 0x2_0000))
            .unwrap();
        assert_eq!(table.video_aliases_len, 1);
        assert!(table.pin_export(0, b));
        assert_eq!(table.video_aliases_len, 2);
        // Unrelated allocation + free while aliases exist must NOT invalidate video_cache.
        table
            .insert(make_vid(1, 12, 0, 0x40_0000, 0x1_0000))
            .unwrap();
        table.remove(1, 12).unwrap();
        assert!(table.video_cache_valid);
        check(&mut table, 0);
        // Freeing original before dup/pin pops alias without rebuilding.
        table.remove(1, 10).unwrap();
        assert!(table.video_cache_valid);
        assert_eq!(table.video_aliases_len, 1);
        check(&mut table, 0);
        table.unpin_export(0, b);
        assert!(table.video_cache_valid);
        assert_eq!(table.video_aliases_len, 0);
        check(&mut table, 0);
        table.remove(2, 11).unwrap();
        assert!(table.video_cache_valid);
        assert_eq!(table.video_cache_len, 0);
        check(&mut table, 0);

        // Multi-GPU switching rebuilds cleanly.
        table
            .insert(make_vid(1, 20, 1, 0x30_0000, 0x4_0000))
            .unwrap();
        check(&mut table, 1);
        check(&mut table, 0);
    }

    #[test]
    fn virt_cache_matches_exact_rebuild_across_virtual_and_dma_ops() {
        let mut table: Table = Table::new();
        let make_virt = |client: u32, handle: u32, space: u32, base: u64, size: u64| Object {
            client,
            handle,
            gpu: 0,
            size,
            device_read_only: false,
            duped: false,
            p2p: 0,
            backing: Backing::Virtual {
                space,
                range: Some(Extent {
                    base,
                    last: base + size - 1,
                }),
                pte_kind: 0,
                page_size: PAGE_4K,
                sparse: false,
            },
        };
        let check = |table: &mut Table, client: u32, space: u32| {
            let ci = table.ensure_virt_cache(client, space).unwrap();
            let cached =
                table.virt_caches[ci].extents.as_slice()[..table.virt_caches[ci].len].to_vec();
            table.scratch.clear();
            for obj in table.objects.iter().flatten() {
                if let Backing::Virtual {
                    space: owner,
                    range: Some(ext),
                    ..
                } = obj.backing
                {
                    if obj.client == client && owner == space {
                        assert!(table.scratch.try_push(ext));
                    }
                }
            }
            for m in table.dma_mappings.iter().flatten() {
                if m.reserves_va && m.client == client && m.space == space {
                    assert!(table.scratch.try_push(Extent {
                        base: m.base,
                        last: m.last,
                    }));
                }
            }
            sort_extents_by_base(table.scratch.as_mut_slice());
            let merged_len = merge_sorted_extents(table.scratch.as_mut_slice());
            let expected = table.scratch.as_slice()[..merged_len].to_vec();
            assert_eq!(cached, expected);
        };

        check(&mut table, 1, 0x10);
        table
            .insert(make_virt(1, 1, 0x10, 0x1_2000_0000, 0x1_0000))
            .unwrap();
        table
            .insert(make_virt(1, 2, 0x10, 0x1_2001_0000, 0x1_0000))
            .unwrap();
        let ci = table.ensure_virt_cache(1, 0x10).unwrap();
        assert_eq!(table.virt_caches[ci].len, 1);
        // Non-reserving ranged 0x50a0 mapping must NOT alias or invalidate virt_cache.
        table.record_dma_va(1, 0x10, 1, 0x90, 0x1_2000_0000, 0x1_0000, false);
        assert!(!table.virt_caches[ci].aliased);
        check(&mut table, 1, 0x10);

        let va = table.alloc_dma_va(1, 0x10, 0x70, 0x99, 0x1_0000).unwrap();
        assert_eq!(va, 0x1_2002_0000);
        assert_eq!(table.virt_caches[ci].len, 1);
        check(&mut table, 1, 0x10);

        table.record_dma_va(1, 0x10, 0x70, 0x9a, 0x2_0000_0000, 0x2_0000, true);
        check(&mut table, 1, 0x10);

        assert_eq!(
            table.take_dma_va(1, 0x10, 0x70, 0x99, va, 0),
            Ok(Some(0x1_0000))
        );
        check(&mut table, 1, 0x10);

        table.remove(1, 1).unwrap();
        assert!(table.virt_caches[ci].valid);
        check(&mut table, 1, 0x10);

        // Concurrent second client uses its own slot without evicting client 1.
        table
            .insert(make_virt(2, 1, 0x20, 0x1_4000_0000, 0x2_0000))
            .unwrap();
        let ci2 = table.ensure_virt_cache(2, 0x20).unwrap();
        assert_ne!(ci, ci2);
        assert!(table.virt_caches[ci].valid);
        check(&mut table, 2, 0x20);

        // Orphan drop invalidates cleanly.
        table
            .insert(make_virt(1, 0, 0x10, 0x3_0000_0000, 0x1_0000))
            .unwrap();
        check(&mut table, 1, 0x10);
        table.drop_orphans(1, 0x10);
        check(&mut table, 1, 0x10);
    }

    fn scrub_block(size: u64) -> [u8; PARAMS] {
        make_video_block(size, 2, 0, PAGE_64K)
    }

    /// PMA SCRUBBING (spec 5.2, lines 697-698): a freed frame is not allocatable until the
    /// scrub that `pmaFreePages` submitted has finished.
    #[test]
    fn free_marks_scrubbing_so_first_fit_skips_it() {
        let mut table: Table = Table::new();
        let region = VideoRegion {
            base: 0,
            last: 0x1_ffff,
        };
        assert!(table.arm_scrub(7));
        assert!(table.note_heap_zeroed(7));
        assert!(table.mark_scrubbing(7, 0, PAGE_64K, 1));
        let mut block = scrub_block(PAGE_64K);
        let mut waited = false;
        let grant = table
            .alloc_video_scrubbed(7, &mut block, &region, false, &mut |wait| {
                if wait.is_some() {
                    waited = true;
                }
                Some(0)
            })
            .unwrap();
        match grant {
            ScrubGrant::Clean(video) => assert_eq!(video.offset, PAGE_64K),
            other => panic!("expected the clean frame above the scrub, got {other:?}"),
        }
        assert!(!waited);
    }

    /// `_pmaCheckScrubbedPages` (spec 5.1 step 11, line 674) clears SCRUBBING once the
    /// fence has completed, and the frame is allocatable again.
    #[test]
    fn finished_scrub_is_allocatable() {
        let mut table: Table = Table::new();
        let region = VideoRegion {
            base: 0,
            last: 0x1_ffff,
        };
        assert!(table.arm_scrub(7));
        assert!(table.note_heap_zeroed(7));
        assert!(table.mark_scrubbing(7, 0, PAGE_64K, 3));
        let mut block = scrub_block(PAGE_64K);
        let grant = table
            .alloc_video_scrubbed(7, &mut block, &region, false, &mut |wait| {
                assert!(wait.is_none());
                Some(3)
            })
            .unwrap();
        match grant {
            ScrubGrant::Clean(video) => assert_eq!(video.offset, 0),
            other => panic!("expected the finished frame, got {other:?}"),
        }
    }

    /// Spec 5.1 step 16 (lines 689-690): NO_MEMORY while a scrub is pending waits once,
    /// then the retry succeeds.
    #[test]
    fn no_memory_with_pending_scrub_waits_then_succeeds() {
        let mut table: Table = Table::new();
        let region = VideoRegion {
            base: 0,
            last: 0xffff,
        };
        assert!(table.arm_scrub(7));
        assert!(table.note_heap_zeroed(7));
        assert!(table.mark_scrubbing(7, 0, PAGE_64K, 4));
        let mut block = scrub_block(PAGE_64K);
        let mut done = 0u32;
        let mut waits = 0u32;
        let grant = table
            .alloc_video_scrubbed(7, &mut block, &region, false, &mut |wait| match wait {
                None => Some(done),
                Some(seq) => {
                    waits += 1;
                    assert_eq!(seq, 4);
                    done = seq;
                    Some(seq)
                }
            })
            .unwrap();
        assert_eq!(waits, 1);
        match grant {
            ScrubGrant::Clean(video) => assert_eq!(video.offset, 0),
            other => panic!("expected the scrubbed frame after the wait, got {other:?}"),
        }
    }

    /// CE scrubber absent: frees do not become SCRUBBING, and alloc stays on the synchronous
    /// zero path (spec 5.3 step 3, line 760, `bScrubValid == false` -> STATE_FREE).
    #[test]
    fn fallback_path_unchanged_when_scrubber_off() {
        let mut table: Table = Table::new();
        let region = VideoRegion {
            base: 0,
            last: 0x1_ffff,
        };
        assert!(!table.mark_scrubbing(7, 0, PAGE_64K, 1));
        let mut block = scrub_block(PAGE_64K);
        let mut calls = 0u32;
        let grant = table
            .alloc_video_scrubbed(7, &mut block, &region, false, &mut |_| {
                calls += 1;
                Some(0)
            })
            .unwrap();
        assert_eq!(calls, 0);
        match grant {
            ScrubGrant::Fallback(video) => assert_eq!(video.offset, 0),
            other => panic!("expected the synchronous fallback, got {other:?}"),
        }
    }

    /// A fence that cannot be read is not completion. The span stays, so the frame is not granted.
    #[test]
    fn unread_fence_does_not_grant_clean() {
        let mut table: Table = Table::new();
        let region = VideoRegion {
            base: 0,
            last: PAGE_64K * 2 - 1,
        };
        assert!(table.arm_scrub(7));
        assert!(table.note_heap_zeroed(7));
        assert!(table.mark_scrubbing(7, 0, PAGE_64K, 1));
        let mut block = scrub_block(PAGE_64K);
        let st = table
            .alloc_video_scrubbed(7, &mut block, &region, false, &mut |_| None)
            .unwrap_err();
        assert_eq!(st, status::INSUFFICIENT_RESOURCES);
        let video = table
            .video_alloc_for_arch(7, &mut block, &region, false)
            .unwrap();
        assert_eq!(video.offset, PAGE_64K);
    }

    /// After the scrubber is retired, an 8 GiB run that was SCRUBBING is allocatable again
    /// on the synchronous path. The scrubbed allocator must not call it Clean.
    #[test]
    fn disarm_releases_eight_gib_to_the_sync_path() {
        let size = 8 << 30;
        let mut table: Table = Table::new();
        let region = VideoRegion {
            base: 0,
            last: size - 1,
        };
        assert!(table.arm_scrub(7));
        assert!(table.note_heap_zeroed(7));
        assert!(table.mark_scrubbing(7, 0, size, 1));
        table.disarm_scrub(7);
        let mut block = scrub_block(size);
        let video = table
            .video_alloc_for_arch(7, &mut block, &region, false)
            .unwrap();
        assert_eq!(video.offset, 0);
        assert_eq!(video.size, size);
        assert!(!table.arm_scrub(7));
        assert!(table.scrub_closed(7));
        let grant = table
            .alloc_video_scrubbed(7, &mut block, &region, false, &mut |_| Some(99))
            .unwrap();
        match grant {
            ScrubGrant::Fallback(video) => assert_eq!(video.offset, 0),
            other => panic!("expected the synchronous fallback, got {other:?}"),
        }
    }

    /// A disarm of a gpu that never armed still stays closed. A later arm would
    /// grant frames freed while the scrubber was down as Clean.
    #[test]
    fn disarm_of_an_unarmed_gpu_stays_closed() {
        let mut table: Table = Table::new();
        table.disarm_scrub(7);
        assert!(table.scrub_closed(7));
        assert!(!table.arm_scrub(7));
    }

    /// The hold list's 32nd failure sticks for every gpu. Clearing one id does not
    /// open the rest: there is no slot left to remember who is held.
    #[test]
    fn hold_overflow_blocks_every_gpu() {
        let mut table: Table = Table::new();
        let mut gpu = 0u32;
        while gpu < 32 {
            assert!(table.hold_video(gpu));
            gpu += 1;
        }
        assert!(!table.hold_video(32));
        assert!(table.video_held(99));
        table.clear_video_hold(0);
        assert!(table.video_held(99));
        let region = VideoRegion {
            base: 0,
            last: 0x1_ffff,
        };
        let mut block = scrub_block(PAGE_64K);
        let st = table
            .alloc_video_scrubbed(7, &mut block, &region, false, &mut |_| Some(0))
            .unwrap_err();
        assert_eq!(st, status::INSUFFICIENT_RESOURCES);
    }

    /// Two scrub spans fragment a 16 MiB heap so a 10 MiB ALLOW_NONCONTIGUOUS alloc
    /// with a 4 MiB align cannot place. That is a wait, not `INVALID_ARGUMENT`.
    /// Hiding only seq 1 still leaves seq 2 in the way. Hiding seq 2 frees both.
    #[test]
    fn allow_noncontiguous_align_waits_out_scrub_spans() {
        let region = VideoRegion {
            base: 0,
            last: 0x00ff_ffff,
        };
        let mut table: Table = Table::new();
        assert!(table.arm_scrub(7));
        assert!(table.note_heap_zeroed(7));
        assert!(table.mark_scrubbing(7, 0, 0x0040_0000, 1));
        assert!(table.mark_scrubbing(7, 0x0040_0000, 0x0040_0000, 2));
        let mut block = make_video_block(0x00a0_0000, 3, FLAG_ALIGNMENT_FORCE, 0x0040_0000);
        let mut waited = None;
        let grant = table
            .alloc_video_scrubbed(7, &mut block, &region, false, &mut |wait| match wait {
                None => Some(0),
                Some(seq) => {
                    waited = Some(seq);
                    Some(seq)
                }
            })
            .unwrap();
        assert_eq!(waited, Some(2));
        match grant {
            ScrubGrant::Clean(video) => assert_eq!(video.offset, 0),
            other => panic!("expected a clean run after seq 2, got {other:?}"),
        }
    }

    /// The same align over a live object, with no scrub span, stays `INVALID_ARGUMENT`.
    #[test]
    fn allow_noncontiguous_over_align_stays_invalid_without_a_span() {
        let region = VideoRegion {
            base: 0,
            last: 0x00ff_ffff,
        };
        let mut table: Table = Table::new();
        table
            .insert(Object {
                client: 1,
                handle: 1,
                gpu: 7,
                size: 0x0040_0000,
                backing: Backing::Video {
                    offset: 0x0040_0000,
                    bytes: 0x0040_0000,
                    page: PAGE_2M,
                    pte_kind: 0,
                    scatter_id: 0,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        assert!(table.arm_scrub(7));
        assert!(table.note_heap_zeroed(7));
        let mut block = make_video_block(0x00a0_0000, 3, FLAG_ALIGNMENT_FORCE, 0x0040_0000);
        let st = table
            .alloc_video_scrubbed(7, &mut block, &region, false, &mut |_| Some(0))
            .unwrap_err();
        assert_eq!(st, status::INVALID_ARGUMENT);
    }

    /// A channel that did not stop blocks every video alloc, including one with no span.
    #[test]
    fn held_video_fails_closed() {
        let mut table: Table = Table::new();
        let region = VideoRegion {
            base: 0,
            last: 0x1_ffff,
        };
        assert!(table.hold_video(7));
        let mut block = scrub_block(PAGE_64K);
        let st = table
            .video_alloc_for_arch(7, &mut block, &region, false)
            .unwrap_err();
        assert_eq!(st, status::INSUFFICIENT_RESOURCES);
        assert!(table.arm_scrub(7));
        let st = table
            .alloc_video_scrubbed(7, &mut block, &region, false, &mut |_| Some(9))
            .unwrap_err();
        assert_eq!(st, status::INSUFFICIENT_RESOURCES);
        table.clear_video_hold(7);
        let video = table
            .video_alloc_for_arch(7, &mut block, &region, false)
            .unwrap();
        assert_eq!(video.offset, 0);
    }

    /// A GPU sink refuses memory of another GPU, for each backing; the own GPU passes.
    #[test]
    fn gpu_sink_refuses_memory_of_another_gpu() {
        let on = |gpu, backing| Object {
            client: 1,
            handle: 0x10,
            gpu,
            size: PAGE_4K,
            backing,
            p2p: 0,
            device_read_only: false,
            duped: false,
        };
        let video = Backing::Video {
            offset: 0x10_0000,
            bytes: PAGE_4K,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };
        let virt = Backing::Virtual {
            space: 0,
            range: None,
            pte_kind: 0,
            page_size: 0,
            sparse: false,
        };
        for backing in [video, virt] {
            assert!(usable_on_gpu(&on(1, backing), 1), "own GPU {backing:?}");
            assert!(
                !usable_on_gpu(&on(2, backing), 1),
                "GPU B on GPU A {backing:?}"
            );
            assert!(
                !usable_on_gpu(&on(1, backing), 2),
                "GPU A on GPU B {backing:?}"
            );
        }
        let mut duped = on(2, video);
        duped.duped = true;
        duped.client = 7;
        assert!(
            usable_on_gpu(&duped, 2),
            "a dup keeps the GPU of its memory"
        );
        assert!(!usable_on_gpu(&duped, 1));
    }

    /// One owner may hold at most 1/MEM_MAPPER_OWNER_SHARE of a mapper table; the kernel
    /// owner is not limited.
    #[test]
    fn mem_mapper_owner_quota() {
        for total in [128usize, 4096] {
            let cap = total / MEM_MAPPER_OWNER_SHARE;
            assert!(mem_mapper_owner_may_take(0, total, false));
            assert!(mem_mapper_owner_may_take(cap - 1, total, false));
            assert!(
                !mem_mapper_owner_may_take(cap, total, false),
                "total {total}"
            );
            assert!(!mem_mapper_owner_may_take(total, total, false));
            assert!(mem_mapper_owner_may_take(cap, total, true));
        }
    }

    /// An OS side that counts page frees and user-page unlocks.
    struct CountFree(u32);
    impl OsMemory for CountFree {
        fn alloc_pages(
            &mut self,
            _: u32,
            _: u64,
            _: u64,
            _: bool,
            _: u32,
            _: i32,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn free_pages(&mut self, _: u32, _: OsToken, _: u64, _: bool, _: u32) {
            self.0 += 1;
        }
        fn kernel_map(&mut self, _: u32, _: OsToken, _: u64) -> Result<(), NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn kernel_unmap(&mut self, _: u32, _: OsToken) {}
        fn user_map(
            &mut self,
            _: OsToken,
            _: u64,
            _: u32,
            _: u64,
            _: u32,
        ) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn user_unmap(&mut self, _: OsToken, _: u64) {}
        fn match_offset(&mut self, _: OsToken, _: u64) -> Option<u64> {
            None
        }
        fn add_context(&mut self, _: &MappingContext) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn lock_user_pages(&mut self, _: u64, _: u64, _: bool) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unlock_user_pages(&mut self, _: OsToken, _: u64, _: bool) {
            self.0 += 1;
        }
        fn lookup_user_io(&mut self, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn register_user_pages(
            &mut self,
            _: u32,
            _: OsToken,
            _: u64,
            _: bool,
        ) -> Result<OsToken, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unregister_user_pages(&mut self, _: u32, _: OsToken, _: u64) {}
        fn reserve_page_tables(&mut self, _: u32, _: u64, _: u64) -> NvStatus {
            status::NOT_SUPPORTED
        }
        fn flush_gpu_cache(&mut self, _: u32) {}
        fn map_video(&mut self, _: u32, _: u64, _: u64, _: i32) -> Result<u64, NvStatus> {
            Err(status::NOT_SUPPORTED)
        }
        fn unmap_video(&mut self, _: u32, _: u64) {}
    }

    #[test]
    fn a_pinned_object_outlives_its_freed_handle() {
        let mut table: Table = Table::new();
        let system = Object {
            client: 1,
            handle: 2,
            gpu: 5,
            size: 2 * PAGE_4K,
            backing: Backing::System {
                pages: 0x77,
                contiguous: false,
                cache: 0,
                gpu_cacheable: false,
                kernel_mapped: false,
                shared: false,
                pte_kind: 0,
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        };
        table.insert(system).unwrap();
        let mut os = CountFree(0);
        let first = table.pin_object(1, 2).unwrap();
        let second = table.pin_object(1, 2).unwrap();
        assert_ne!(first, second);
        assert_eq!(first & 0xf000_0000, PIN_HANDLES);
        // The user frees its handle: the pins keep the pages.
        let freed = table.remove(1, 2).unwrap();
        assert!(table.has_backing_ref(freed.gpu, freed.backing));
        table.unpin_object(first, &mut os);
        assert!(table.has_backing_ref(freed.gpu, freed.backing));
        assert_eq!(os.0, 0);
        table.unpin_object(second, &mut os);
        assert!(!table.has_backing_ref(freed.gpu, freed.backing));
        assert_eq!(os.0, 1);
        // A pin is dropped once; a handle outside the pin range is not a pin.
        table.unpin_object(second, &mut os);
        assert_eq!(os.0, 1);
        table.insert(system).unwrap();
        table.unpin_object(2, &mut os);
        assert!(table.find(1, 2).is_some());
        // A missing object or a kind that holds no pages gives no pin.
        assert_eq!(table.pin_object(1, 9), Err(status::OBJECT_NOT_FOUND));
        let mut register = system;
        register.handle = 3;
        register.backing = Backing::Register {
            offset: 0,
            bytes: PAGE_4K,
            write_only: false,
            bar1: false,
            compat_window: false,
        };
        table.insert(register).unwrap();
        assert_eq!(table.pin_object(1, 3), Err(status::INVALID_ARGUMENT));
    }

    fn user_pages_object(client: u32, handle: u32) -> Object {
        Object {
            client,
            handle,
            gpu: 5,
            size: PAGE_4K,
            backing: Backing::UserPages {
                lock: 1,
                pages: 2,
                writable: true,
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        }
    }

    #[test]
    fn wrapped_pin_handles_skip_a_live_pin() {
        let mut table: Table = Table::new();
        table.insert(user_pages_object(1, 2)).unwrap();
        let live = table.pin_object(1, 2).unwrap();
        table.next_pin = 0x0fff_ffff;
        let after_wrap = table.pin_object(1, 2).unwrap();
        assert_ne!(after_wrap, live);
    }

    #[test]
    fn unpin_preserves_a_client_zero_object_outside_the_pin_range() {
        let mut table: Table = Table::new();
        let object = user_pages_object(0, 2);
        table.insert(object).unwrap();
        let mut os = CountFree(0);
        table.unpin_object(object.handle, &mut os);
        assert_eq!(table.find(0, object.handle), Some(object));
        assert_eq!(os.0, 0);
    }

    #[test]
    fn pinned_backing_check_refuses_a_reused_user_handle() {
        let object = |gpu, lock| Object {
            client: 1,
            handle: 2,
            gpu,
            size: PAGE_4K,
            backing: Backing::UserPages {
                lock,
                pages: 0x5678,
                writable: true,
            },
            p2p: 0,
            device_read_only: false,
            duped: false,
        };
        let mut table: Table = Table::new();
        table.insert(object(5, 0x1234)).unwrap();
        let pin = table.pin_object(1, 2).unwrap();
        assert_eq!(table.check_pin_backing(1, 2, pin), Ok(()));

        // Reuse the same client and handle with a different user-page lock.
        table.remove(1, 2).unwrap();
        table.insert(object(5, 0xabcd)).unwrap();
        assert_eq!(
            table.check_pin_backing(1, 2, pin),
            Err(status::OBJECT_NOT_FOUND)
        );

        // Even an identical lock token must belong to the pin's GPU.
        table.remove(1, 2).unwrap();
        table.insert(object(6, 0x1234)).unwrap();
        assert_eq!(
            table.check_pin_backing(1, 2, pin),
            Err(status::OBJECT_NOT_FOUND)
        );
    }

    #[test]
    fn a_pinned_video_object_keeps_its_frames() {
        let region = VideoRegion {
            base: 0,
            last: 0x00ff_ffff,
        };
        let mut table: Table = Table::new();
        let mut blk = make_video_block(0x0020_0000, 3, 0, 0);
        let granted = table.video_alloc(5, &mut blk, &region).unwrap();
        table
            .insert(Object {
                client: 1,
                handle: 2,
                gpu: 5,
                size: granted.size,
                backing: Backing::Video {
                    offset: granted.offset,
                    bytes: granted.size,
                    page: granted.page,
                    pte_kind: granted.pte_kind,
                    scatter_id: granted.scatter_id,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        let pin = table.pin_object(1, 2).unwrap();
        let _ = table.remove(1, 2).unwrap();
        assert_eq!(table.video_allocated_bytes(5), Ok(granted.size));
        table.unpin_object(pin, &mut NoOs);
        assert_eq!(table.video_allocated_bytes(5), Ok(0));
    }

    #[test]
    fn legacy_z_kind_matches_580_nv043847_nv043846() {
        // S8 (zspacking=0, depth=1 -> 0x2a)
        assert_eq!(choose_legacy_z_kind(0x0002_0001), Some(0x2a));
        // Z24S8 (zspacking=0 or 3 -> 0x46)
        assert_eq!(choose_legacy_z_kind(0x0002_0004), Some(0x46));
        assert_eq!(choose_legacy_z_kind(0x001a_0004), Some(0x46));
        // S8Z24 (zspacking=1 or EGL/GLES depth attr=0x0022_2004 zspacking=4 -> 0x11)
        assert_eq!(choose_legacy_z_kind(0x000a_0004), Some(0x11));
        assert_eq!(choose_legacy_z_kind(0x0022_2004), Some(0x11));
        assert_eq!(choose_legacy_z_kind(0x0022_0074), Some(0x27));
        // Z16 (zspacking=7 -> 0x01)
        assert_eq!(choose_legacy_z_kind(0x003a_0002), Some(0x01));
        // Float ZF32 (0x7b) and ZF32_X24S8 (0xc3 + AA=8 -> 0xa7)
        assert_eq!(choose_legacy_z_kind(0x0016_0004), Some(0x7b));
        assert_eq!(choose_legacy_z_kind(0x002e_0004), Some(0xc3));
        assert_eq!(choose_legacy_z_kind(0x002e_0084), Some(0xa7));
        // Invalid zspacking -> None
        assert_eq!(choose_legacy_z_kind(0x0012_0004), None);

        // End-to-end resources_for_arch on pre-Turing: BLOCK_LINEAR DEPTH resolves to S8Z24 (0x11),
        // PITCH DEPTH stays PITCH (0), BLOCK_LINEAR color stays GENERIC_16BX2 (0xfe), and invalid
        // zspacking returns INVALID_ARGUMENT.
        let mut depth_bl = Params::read(&[0u8; 0x90]);
        depth_bl.size = 0x0040_0000;
        depth_bl.kind = 1;
        depth_bl.attr = 0x0022_2004;
        assert!(resources_for_arch(&mut depth_bl, Space::Framebuffer, false, false).is_ok());
        assert_eq!(depth_bl.format, 0x11);

        let mut depth_pitch = Params::read(&[0u8; 0x90]);
        depth_pitch.size = 0x0040_0000;
        depth_pitch.kind = 1;
        depth_pitch.attr = 0x0020_2004;
        assert!(resources_for_arch(&mut depth_pitch, Space::Framebuffer, false, false).is_ok());
        assert_eq!(depth_pitch.format, 0);

        let mut color_bl = Params::read(&[0u8; 0x90]);
        color_bl.size = 0x0040_0000;
        color_bl.kind = 0;
        color_bl.attr = 0x0002_0004;
        assert!(resources_for_arch(&mut color_bl, Space::Framebuffer, false, false).is_ok());
        assert_eq!(color_bl.format, 0xfe);

        let mut depth_bad = Params::read(&[0u8; 0x90]);
        depth_bad.size = 0x0040_0000;
        depth_bad.kind = 1;
        depth_bad.attr = 0x0012_0004;
        assert_eq!(
            resources_for_arch(&mut depth_bad, Space::Framebuffer, false, false),
            Err(status::INVALID_ARGUMENT)
        );
    }

    #[test]
    fn o1_backing_and_mapping_indices_preserve_exact_refcount_and_order() {
        let mut table = Table::<DefaultAlloc>::new();

        let vid_a = Backing::Video {
            offset: 0x2000_0000,
            bytes: 0x20_0000,
            page: PAGE_64K,
            pte_kind: 0x06,
            scatter_id: 0,
        };
        let sys_a = Backing::System {
            pages: 0xdead_beef,
            contiguous: false,
            cache: 0,
            gpu_cacheable: false,
            kernel_mapped: false,
            shared: false,
            pte_kind: 0,
        };
        let usr_a = Backing::UserPages {
            lock: 0xcafe_0001,
            pages: 16,
            writable: true,
        };
        let empty_vid = Backing::Video {
            offset: 0,
            bytes: 0,
            page: PAGE_4K,
            pte_kind: 0,
            scatter_id: 0,
        };

        // Empty / Virtual backings never report a ref.
        assert!(!table.has_backing_ref(1, empty_vid));
        assert!(!table.has_backing_ref(1, vid_a));
        assert!(!table.has_backing_ref(1, sys_a));
        assert!(!table.has_backing_ref(1, usr_a));

        // Duped Video object + two export pins on the same backing.
        let mk = |client, handle, backing, duped| Object {
            client,
            handle,
            gpu: 1,
            size: 0x20_0000,
            backing,
            p2p: 0,
            device_read_only: false,
            duped,
        };
        table.insert(mk(10, 1, vid_a, false)).unwrap();
        table.insert(mk(20, 2, vid_a, true)).unwrap();
        table.insert(mk(10, 3, sys_a, false)).unwrap();
        table.insert(mk(10, 4, usr_a, false)).unwrap();
        assert!(table.pin_export(1, vid_a));
        assert!(table.pin_export(1, vid_a));
        assert_eq!(table.export_pins_live, 2);

        // Removing original still leaves dup + export pins.
        assert!(table.remove(10, 1).is_some());
        assert!(table.has_backing_ref(1, vid_a));
        // Removing dup still leaves both export pins.
        assert!(table.remove(20, 2).is_some());
        assert!(table.has_backing_ref(1, vid_a));
        // Unpinning first leaves second pin.
        table.unpin_export(1, vid_a);
        assert_eq!(table.export_pins_live, 1);
        assert!(table.has_backing_ref(1, vid_a));
        // Unpinning second drops last reference.
        table.unpin_export(1, vid_a);
        assert_eq!(table.export_pins_live, 0);
        assert!(!table.has_backing_ref(1, vid_a));

        // System & UserPages refs drop cleanly on remove and orphan teardown.
        assert!(table.has_backing_ref(1, sys_a));
        assert!(table.remove(10, 3).is_some());
        assert!(!table.has_backing_ref(1, sys_a));
        table.insert(mk(0, 0, sys_a, false)).unwrap();
        assert!(table.has_backing_ref(1, sys_a));
        assert!(table.take_system_orphan(0xdead_beef).is_some());
        assert!(!table.has_backing_ref(1, sys_a));

        assert!(table.has_backing_ref(1, usr_a));
        assert!(table.remove(10, 4).is_some());
        assert!(!table.has_backing_ref(1, usr_a));

        // Video orphan teardown updates backing_index cleanly.
        table.insert(mk(0, 0, vid_a, false)).unwrap();
        assert!(table.has_backing_ref(1, vid_a));
        table.drop_video_orphan(1, 0x2000_0000);
        assert!(!table.has_backing_ref(1, vid_a));

        // Mapping index: O(1) empty skip, single-mapping drop, and FIFO order for multi-mapping.
        let mut seen = std::vec::Vec::new();
        table.drop_mappings(10, 99, |m| seen.push(m.address));
        assert!(seen.is_empty());

        let mk_map = |client, memory, address, bar1_cookie| Mapping {
            client,
            memory,
            gpu: 1,
            address,
            video: bar1_cookie != 0,
            kernel: false,
            phys_only: false,
            kernel_io: false,
            userd_cookie: 0,
            bar1_cookie,
        };
        table.add_mapping(mk_map(10, 50, 0x1000, 0)).unwrap();
        table.add_mapping(mk_map(10, 51, 0x2000, 0)).unwrap();
        table.add_mapping(mk_map(10, 51, 0x3000, 0)).unwrap();
        table.add_mapping(mk_map(10, 51, 0x4000, 0)).unwrap();
        table.add_mapping(mk_map(10, 52, 0x5000, 0xba11)).unwrap();
        assert_eq!(table.mappings_live, 5);

        // release_bar1_mappings_for_gpu updates mapping_index and mappings_live cleanly.
        let mut os = NoOs;
        table.release_bar1_mappings_for_gpu(&mut os, 1);
        assert_eq!(table.mappings_live, 4);
        assert!(table.take_mapping(10, 52, 0x5000).is_none());

        // Single-mapping fast path.
        table.drop_mappings(10, 50, |m| seen.push(m.address));
        assert_eq!(seen, [0x1000]);
        assert_eq!(table.mappings_live, 3);

        // take_mapping removes exact address and updates count.
        let taken = table.take_mapping(10, 51, 0x3000).unwrap();
        assert_eq!(taken.address, 0x3000);
        assert_eq!(table.mappings_live, 2);

        // Remaining multi-mappings drop in exact FIFO insertion order.
        seen.clear();
        table.drop_mappings(10, 51, |m| seen.push(m.address));
        assert_eq!(seen, [0x2000, 0x4000]);
        assert_eq!(table.mappings_live, 0);
    }

    #[test]
    fn video_range_cursor_advances_once_per_segment_across_ordered_windows() {
        // Region [0, 20 MiB) with 2 MiB blockers at [4,6), [8,10), [12,14):
        //   Hole 0: [0, 4 MiB)   -> 4 MiB (covers two 2 MiB windows)
        //   Hole 1: [6, 8 MiB)   -> 2 MiB
        //   Hole 2: [10, 12 MiB) -> 2 MiB
        //   Hole 3: [14, 16 MiB) -> 2 MiB
        // Total non-contiguous allocation = 10 MiB across 4 scatter segments.
        let region = VideoRegion {
            base: 0,
            last: 0x013f_ffff,
        };
        let mut table: Table = Table::new();
        for (i, blocker_base) in [0x0040_0000u64, 0x0080_0000, 0x00c0_0000]
            .into_iter()
            .enumerate()
        {
            table
                .insert(Object {
                    client: 1,
                    handle: 100 + i as u32,
                    gpu: 7,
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
        let mut blk = make_video_block(5 * PAGE_2M, 3, 0, 0);
        let granted = table.video_alloc(7, &mut blk, &region).unwrap();
        assert_ne!(granted.scatter_id, 0);
        assert_eq!(table.scatter_segment_count(), 4);
        let scatter_obj = Object {
            client: 1,
            handle: 200,
            gpu: 7,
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
        };
        table.insert(scatter_obj).unwrap();

        // Ordered queries across windows 0, 1 (same 4 MiB segment), 2, skipping 3, then 4:
        let mut cursor = table.video_range_cursor(&scatter_obj).unwrap();
        let initial_guard = cursor.guard;
        let queried = [
            (0u64, 0x0000_0000u64, 0usize), // stays on seg 0 (still has [2M, 4M))
            (PAGE_2M, 0x0020_0000, 1),      // finishes seg 0 -> advances to seg 1
            (2 * PAGE_2M, 0x0060_0000, 2),  // finishes seg 1 -> advances to seg 2
            (4 * PAGE_2M, 0x00e0_0000, 4),  // skips seg 2, finishes seg 3 -> exhausted
        ];
        for (win_off, expected_phys, expected_hops) in queried {
            let mut got = std::vec::Vec::new();
            table
                .visit_video_range_cursor(&mut cursor, win_off, PAGE_2M, |d, p, l| {
                    got.push((d, p, l));
                    Ok(())
                })
                .unwrap();
            assert_eq!(got, std::vec![(0, expected_phys, PAGE_2M)]);
            assert_eq!(initial_guard - cursor.guard, expected_hops);
        }
        // Backward query after advancing fails cleanly.
        assert_eq!(
            table.visit_video_range_cursor(&mut cursor, 0, PAGE_2M, |_, _, _| Ok(())),
            Err(status::INVALID_BASE)
        );

        // Straddling windows (offset shifted by 1 MiB) still match `visit_video_range` exactly
        // while visiting each scatter segment once.
        let mut straddle = table.video_range_cursor(&scatter_obj).unwrap();
        let straddle_guard = straddle.guard;
        for win_off in [0x0010_0000u64, 0x0030_0000, 0x0050_0000, 0x0070_0000] {
            let mut cur_out = std::vec::Vec::new();
            let mut ref_out = std::vec::Vec::new();
            table
                .visit_video_range_cursor(&mut straddle, win_off, PAGE_2M, |d, p, l| {
                    cur_out.push((d, p, l));
                    Ok(())
                })
                .unwrap();
            table
                .visit_video_range(&scatter_obj, win_off, PAGE_2M, |d, p, l| {
                    ref_out.push((d, p, l));
                    Ok(())
                })
                .unwrap();
            assert_eq!(cur_out, ref_out);
        }
        // Ended at 0x0090_0000 (midway through seg 3), so only segs 0, 1, 2 were hopped past.
        assert_eq!(straddle_guard - straddle.guard, 3);

        // Contiguous video backing (`scatter_id == 0`) works across repeated cursor queries.
        let contig_obj = table.find(1, 100).unwrap();
        let mut contig_cursor = table.video_range_cursor(&contig_obj).unwrap();
        let mut contig_got = std::vec::Vec::new();
        table
            .visit_video_range_cursor(&mut contig_cursor, 0, PAGE_4K, |d, p, l| {
                contig_got.push((d, p, l));
                Ok(())
            })
            .unwrap();
        table
            .visit_video_range_cursor(&mut contig_cursor, PAGE_4K, PAGE_4K, |d, p, l| {
                contig_got.push((d, p, l));
                Ok(())
            })
            .unwrap();
        assert_eq!(
            contig_got,
            std::vec![(0, 0x0040_0000, PAGE_4K), (0, 0x0040_1000, PAGE_4K)]
        );
    }

    #[test]
    fn virt_root_indexed_alloc_dma_and_sparse_ref_semantics() {
        let mut table: Table = Table::new();
        let heap = Heap {
            start: 0x20_0000,
            limit: 0x0000_00ff_ffff_ffff,
            externally_owned: false,
        };
        let mut req = [0u8; PARAMS];
        put(&mut req, 0, 1);
        put(&mut req, 8, FLAG_VIRTUAL);
        put_quad(&mut req, 64, 0x20_0000);
        put_quad(&mut req, 72, 0x20_0000);

        // Client 1 (space_id=10, pdb=0x1_0000_0000) gets base 0x20_0000.
        let mut b1 = req;
        let r1 = table
            .virtual_alloc_reserved_indexed(
                &mut b1,
                &heap,
                None,
                None,
                true,
                1,
                false,
                0x1_0000_0000,
                10,
                |_| true,
            )
            .unwrap()
            .expect("r1 range");
        table
            .insert_stamped(
                Object {
                    client: 1,
                    handle: 0x100,
                    gpu: 1,
                    size: 0x20_0000,
                    backing: Backing::Virtual {
                        space: 0,
                        range: Some(r1),
                        pte_kind: 0,
                        page_size: PAGE_64K,
                        sparse: true,
                    },
                    p2p: 0,
                    device_read_only: false,
                    duped: false,
                },
                VirtRootStamp::resolved(1, false, 0x1_0000_0000, 10),
            )
            .unwrap();

        // Client 2 (isolated space_id=20, pdb=0x2_0000_0000) receives the SAME starting VA
        // without colliding with Client 1.
        let mut b2 = req;
        let r2 = table
            .virtual_alloc_reserved_indexed(
                &mut b2,
                &heap,
                None,
                None,
                true,
                1,
                false,
                0x2_0000_0000,
                20,
                |_| true,
            )
            .unwrap()
            .expect("r2 range");
        assert_eq!(
            r2, r1,
            "isolated client space must not collide with client 1"
        );

        // Same space_id=10 second allocation avoids r1.
        let mut b1b = req;
        let r1b = table
            .virtual_alloc_reserved_indexed(
                &mut b1b,
                &heap,
                None,
                None,
                true,
                1,
                false,
                0x1_0000_0000,
                10,
                |_| true,
            )
            .unwrap()
            .expect("r1b range");
        assert!(r1b.base > r1.last);

        // QuarantinedVirtual in (gpu=1, pdb=0x1_0000_0000, sid=0) blocks same PDB via nosid_pdb path.
        table
            .insert(Object {
                client: 0,
                handle: 0,
                gpu: 1,
                size: 0x20_0000,
                backing: Backing::QuarantinedVirtual {
                    space_pdb: 0x1_0000_0000,
                    space_id: 0,
                    range: r1b,
                },
                p2p: 0,
                device_read_only: false,
                duped: false,
            })
            .unwrap();
        let mut b1c = req;
        let r1c = table
            .virtual_alloc_reserved_indexed(
                &mut b1c,
                &heap,
                None,
                None,
                true,
                1,
                false,
                0x1_0000_0000,
                10,
                |_| true,
            )
            .unwrap()
            .expect("r1c range");
        assert!(
            r1c.base > r1b.last,
            "quarantined range on same PDB must be avoided"
        );

        // Unbound explicit_new space_id=30 (pdb=0) ignores native pdb=0 and quarantined ranges.
        let mut b3 = req;
        let r3 = table
            .virtual_alloc_reserved_indexed(
                &mut b3,
                &heap,
                None,
                None,
                true,
                1,
                true,
                0,
                30,
                |_| true,
            )
            .unwrap()
            .expect("r3 range");
        assert_eq!(r3, r1);

        // Indexed dynamic DMA VA allocation stamps the DmaMapping and avoids prior allocations.
        let (va1, slot1) = table
            .alloc_dma_va_indexed(
                1,
                0,
                0x70,
                0x80,
                0x20_0000,
                0x20_0000,
                1,
                false,
                0x1_0000_0000,
                10,
                |_| true,
            )
            .expect("dma va 1");
        let dm1 = table.dma_mappings[slot1].expect("dma slot 1");
        assert!(dm1.root_stamped && dm1.root_valid);
        assert_eq!(
            (dm1.gpu, dm1.space_id, dm1.space_pdb),
            (1, 10, 0x1_0000_0000)
        );
        let (va2, _slot2) = table
            .alloc_dma_va_indexed(
                1,
                0,
                0x70,
                0x81,
                0x20_0000,
                0x20_0000,
                1,
                false,
                0x1_0000_0000,
                10,
                |_| true,
            )
            .expect("dma va 2");
        assert!(va2 >= va1 + 0x20_0000);
        // Client 2 gets the exact same base va1 in its isolated space.
        let (va_c2, _) = table
            .alloc_dma_va_indexed(
                2,
                0,
                0x70,
                0x82,
                0x20_0000,
                0x20_0000,
                1,
                false,
                0x2_0000_0000,
                20,
                |_| true,
            )
            .expect("dma va c2");
        assert_eq!(va_c2, va1);

        // Sparse index O(1) lookup distinguishes same-extent handles across isolated spaces.
        table
            .insert_stamped(
                Object {
                    client: 2,
                    handle: 0x200,
                    gpu: 1,
                    size: 0x20_0000,
                    backing: Backing::Virtual {
                        space: 0,
                        range: Some(r1),
                        pte_kind: 0,
                        page_size: PAGE_64K,
                        sparse: true,
                    },
                    p2p: 0,
                    device_read_only: false,
                    duped: false,
                },
                VirtRootStamp::resolved(1, false, 0x2_0000_0000, 20),
            )
            .unwrap();
        assert_eq!(
            table.has_other_sparse_virtual_stamped(1, 0x100, 1, r1, |_, _, _, _, st| {
                virt_root_matches(
                    st.gpu,
                    st.explicit_new,
                    st.space_pdb,
                    st.space_id,
                    1,
                    false,
                    0x1_0000_0000,
                    10,
                )
            }),
            None
        );
        table
            .insert_stamped(
                Object {
                    client: 3,
                    handle: 0x300,
                    gpu: 1,
                    size: 0x20_0000,
                    backing: Backing::Virtual {
                        space: 0,
                        range: Some(r1),
                        pte_kind: 0,
                        page_size: PAGE_64K,
                        sparse: true,
                    },
                    p2p: 0,
                    device_read_only: false,
                    duped: true,
                },
                VirtRootStamp::resolved(1, false, 0x1_0000_0000, 10),
            )
            .unwrap();
        assert_eq!(
            table.has_other_sparse_virtual_stamped(1, 0x100, 1, r1, |_, _, _, _, st| {
                virt_root_matches(
                    st.gpu,
                    st.explicit_new,
                    st.space_pdb,
                    st.space_id,
                    1,
                    false,
                    0x1_0000_0000,
                    10,
                )
            }),
            Some((3, 0x300))
        );
        assert!(table.remove(3, 0x300).is_some());
        assert_eq!(
            table.has_other_sparse_virtual_stamped(1, 0x100, 1, r1, |_, _, _, _, st| {
                virt_root_matches(
                    st.gpu,
                    st.explicit_new,
                    st.space_pdb,
                    st.space_id,
                    1,
                    false,
                    0x1_0000_0000,
                    10,
                )
            }),
            None
        );
    }

    #[test]
    fn retired_pfns_are_excluded_from_video_extents() {
        let mut table: Table = Table::new();
        // Retire physical 4 KiB page at 0x0010_0000 (pfn = 0x100) on GPU 7.
        table.set_retired_pfns(7, &[0x100, 0x100, 0]).unwrap();
        table.ensure_video_cache(7).unwrap();
        let cached = &table.video_cache.as_slice()[..table.video_cache_len];
        assert_eq!(cached.len(), 1);
        assert_eq!(
            cached[0],
            Extent {
                base: 0x0010_0000,
                last: 0x0010_0fff,
            }
        );
        // Unrelated GPU 8 sees no retired pages from GPU 7.
        table.ensure_video_cache(8).unwrap();
        assert_eq!(table.video_cache_len, 0);
    }
}
