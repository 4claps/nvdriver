//! GSP-RM WPR2 metadata (`GspFwWprMeta`) and LIBOS memory region boot arguments
//! (`LibosMemoryRegionInitArgument`) for Turing (TU10x), Ampere (GA10x), Ada (AD10x),
//! Hopper (GH100), and Blackwell (GB10x/GB20x).
//!
//! Layout and top-down WPR2 address math are verified directly against
//! `nv-kernel.o_binary` (580.178.04):
//! - `_nv041392rm` = `kgspPopulateWprMeta_TU102` (`arch/turing/kernel_gsp_tu102.c`),
//!   Turing / Ampere / Ada
//! - `_nv041391rm` = `kgspPopulateWprMeta_GH100` (`arch/hopper/kernel_gsp_gh100.c`),
//!   Hopper / Blackwell

use nv_rs_abi::NvStatus;

pub const GSP_FW_WPR_META_MAGIC: u64 = 0xdc3a_ae21_371a_60b3;
pub const GSP_FW_WPR_META_REVISION: u64 = 1;
pub const GSP_FW_WPR_META_VERIFIED: u64 = 0xa0a0_a0a0_a0a0_a0a0;

pub const GSP_FW_WPR_META_FLAG_BOOST_CLOCKS: u8 = 1 << 0;
pub const GSP_FW_WPR_META_FLAG_SRIOV_ENABLED: u8 = 1 << 2;
/// 620.70.06 `GSP_FW_FLAGS_MULTI_GPU_NVLE_ENABLED` (`gsp_fw_wpr_meta.h:219`).
pub const GSP_FW_WPR_META_FLAG_MULTI_GPU_NVLE: u8 = 1 << 3;

/// Default VGA workspace reservation (1 MiB) when display is absent or unmapped (`_nv041392rm`).
pub const DEFAULT_VGA_WORKSPACE_SIZE: u64 = 0x10_0000;
/// Hopper/Blackwell VGA workspace reservation (128 KiB, `_nv041391rm` `puVar1[0x18] = 0x20000`).
pub const GH100_VGA_WORKSPACE_SIZE: u64 = 0x2_0000;
/// Fixed 1 MiB WPR2 metadata / alignment guard below `gsp_fw_heap_offset` (`_nv041392rm`).
pub const WPR2_META_GUARD_SIZE: u64 = 0x10_0000;

/// 256-byte `GspFwWprMeta` handoff structure shared between CPU-RM, Booter/FSP, and GSP-RM.
///
/// Field offsets match `puVar1[0..32]` in `_nv041392rm` and `_nv041391rm`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspFwWprMeta {
    pub magic: u64,                         // +0x00
    pub revision: u64,                      // +0x08
    pub sysmem_addr_of_radix3_elf: u64,     // +0x10
    pub size_of_radix3_elf: u64,            // +0x18
    pub sysmem_addr_of_bootloader: u64,     // +0x20
    pub size_of_bootloader: u64,            // +0x28
    pub bootloader_code_offset: u64,        // +0x30
    pub bootloader_data_offset: u64,        // +0x38
    pub bootloader_manifest_offset: u64,    // +0x40
    pub sysmem_addr_of_signature: u64,      // +0x48
    pub size_of_signature: u64,             // +0x50
    pub gsp_fw_rsvd_start: u64,             // +0x58
    pub non_wpr_heap_offset: u64,           // +0x60
    pub non_wpr_heap_size: u64,             // +0x68
    pub gsp_fw_wpr_start: u64,              // +0x70
    pub gsp_fw_heap_offset: u64,            // +0x78
    pub gsp_fw_heap_size: u64,              // +0x80
    pub gsp_fw_offset: u64,                 // +0x88
    pub boot_bin_offset: u64,               // +0x90
    pub frts_offset: u64,                   // +0x98
    pub frts_size: u64,                     // +0xa0
    pub gsp_fw_wpr_end: u64,                // +0xa8
    pub fb_size: u64,                       // +0xb0
    pub vga_workspace_offset: u64,          // +0xb8
    pub vga_workspace_size: u64,            // +0xc0
    pub boot_count: u64,                    // +0xc8
    pub partition_rpc_padding: [u32; 4],    // +0xd0
    pub sysmem_addr_of_crash_report: u64,   // +0xe0
    pub size_of_crash_report: u32,          // +0xe8
    pub ls_ucode_version: u32,              // +0xec
    pub gsp_fw_heap_vf_partition_count: u8, // +0xf0
    pub flags: u8,                          // +0xf1
    pub paging_config: u16,                 // +0xf2 pagingConfig
    pub pmu_reserved_size: u32,             // +0xf4
    pub verified: u64,                      // +0xf8
}

const _: () = assert!(core::mem::size_of::<GspFwWprMeta>() == 256);

impl GspFwWprMeta {
    pub const fn zeroed() -> Self {
        Self {
            magic: 0,
            revision: 0,
            sysmem_addr_of_radix3_elf: 0,
            size_of_radix3_elf: 0,
            sysmem_addr_of_bootloader: 0,
            size_of_bootloader: 0,
            bootloader_code_offset: 0,
            bootloader_data_offset: 0,
            bootloader_manifest_offset: 0,
            sysmem_addr_of_signature: 0,
            size_of_signature: 0,
            gsp_fw_rsvd_start: 0,
            non_wpr_heap_offset: 0,
            non_wpr_heap_size: 0,
            gsp_fw_wpr_start: 0,
            gsp_fw_heap_offset: 0,
            gsp_fw_heap_size: 0,
            gsp_fw_offset: 0,
            boot_bin_offset: 0,
            frts_offset: 0,
            frts_size: 0,
            gsp_fw_wpr_end: 0,
            fb_size: 0,
            vga_workspace_offset: 0,
            vga_workspace_size: 0,
            boot_count: 0,
            partition_rpc_padding: [0; 4],
            sysmem_addr_of_crash_report: 0,
            size_of_crash_report: 0,
            ls_ucode_version: 0,
            gsp_fw_heap_vf_partition_count: 0,
            flags: 0,
            paging_config: 0,
            pmu_reserved_size: 0,
            verified: 0,
        }
    }

    pub const fn is_verified(&self) -> bool {
        self.magic == GSP_FW_WPR_META_MAGIC
            && self.revision == GSP_FW_WPR_META_REVISION
            && self.verified == GSP_FW_WPR_META_VERIFIED
    }

    /// Serializes this 256-byte `GspFwWprMeta` in little-endian wire layout into `out`.
    pub fn write_le_bytes(&self, out: &mut [u8]) -> Option<usize> {
        if out.len() < 256 {
            return None;
        }
        let put64 = |buf: &mut [u8], off: usize, v: u64| {
            buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
        };
        let put32 = |buf: &mut [u8], off: usize, v: u32| {
            buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        };
        put64(out, 0x00, self.magic);
        put64(out, 0x08, self.revision);
        put64(out, 0x10, self.sysmem_addr_of_radix3_elf);
        put64(out, 0x18, self.size_of_radix3_elf);
        put64(out, 0x20, self.sysmem_addr_of_bootloader);
        put64(out, 0x28, self.size_of_bootloader);
        put64(out, 0x30, self.bootloader_code_offset);
        put64(out, 0x38, self.bootloader_data_offset);
        put64(out, 0x40, self.bootloader_manifest_offset);
        put64(out, 0x48, self.sysmem_addr_of_signature);
        put64(out, 0x50, self.size_of_signature);
        put64(out, 0x58, self.gsp_fw_rsvd_start);
        put64(out, 0x60, self.non_wpr_heap_offset);
        put64(out, 0x68, self.non_wpr_heap_size);
        put64(out, 0x70, self.gsp_fw_wpr_start);
        put64(out, 0x78, self.gsp_fw_heap_offset);
        put64(out, 0x80, self.gsp_fw_heap_size);
        put64(out, 0x88, self.gsp_fw_offset);
        put64(out, 0x90, self.boot_bin_offset);
        put64(out, 0x98, self.frts_offset);
        put64(out, 0xa0, self.frts_size);
        put64(out, 0xa8, self.gsp_fw_wpr_end);
        put64(out, 0xb0, self.fb_size);
        put64(out, 0xb8, self.vga_workspace_offset);
        put64(out, 0xc0, self.vga_workspace_size);
        put64(out, 0xc8, self.boot_count);
        put32(out, 0xd0, self.partition_rpc_padding[0]);
        put32(out, 0xd4, self.partition_rpc_padding[1]);
        put32(out, 0xd8, self.partition_rpc_padding[2]);
        put32(out, 0xdc, self.partition_rpc_padding[3]);
        put64(out, 0xe0, self.sysmem_addr_of_crash_report);
        put32(out, 0xe8, self.size_of_crash_report);
        put32(out, 0xec, self.ls_ucode_version);
        out[0xf0] = self.gsp_fw_heap_vf_partition_count;
        out[0xf1] = self.flags;
        out[0xf2..0xf4].copy_from_slice(&self.paging_config.to_le_bytes());
        put32(out, 0xf4, self.pmu_reserved_size);
        put64(out, 0xf8, self.verified);
        Some(256)
    }
}

/// Inputs for computing Turing/Ampere/Ada WPR2 metadata (`_nv041392rm`).
#[derive(Clone, Copy, Debug)]
pub struct Tu102WprInputs {
    pub fb_size: u64,
    /// Optional VBIOS-reported VGA workspace base (if `None`, defaults to `fb_size - 1 MiB`).
    pub vga_workspace_offset: Option<u64>,
    /// Optional FB region cap below VGA workspace (from `MemoryManager + 0x328`).
    pub fb_cap_offset: Option<u64>,
    /// Reserved size above `gsp_fw_wpr_end` (`_nv041361rm`).
    pub top_reserved_size: u64,
    pub frts_size: u64,
    pub sysmem_addr_of_radix3_elf: u64,
    pub size_of_radix3_elf: u64,
    pub sysmem_addr_of_bootloader: u64,
    pub size_of_bootloader: u64,
    pub bootloader_code_offset: u64,
    pub bootloader_data_offset: u64,
    pub bootloader_manifest_offset: u64,
    pub sysmem_addr_of_signature: u64,
    pub size_of_signature: u64,
    pub non_wpr_heap_size: u64,
    pub gsp_fw_heap_size: u64,
    pub sysmem_addr_of_crash_report: u64,
    pub size_of_crash_report: u32,
    pub vf_partition_count: u8,
    pub boost_clocks: bool,
}

/// Exact Turing/Ampere/Ada top-down WPR2 layout calculation matching `_nv041392rm`.
pub fn init_wpr_meta_tu102(inp: &Tu102WprInputs) -> Option<GspFwWprMeta> {
    let mut m = GspFwWprMeta::zeroed();
    m.fb_size = inp.fb_size;

    let (vga_off, vga_sz) = match inp.vga_workspace_offset {
        Some(off) if off > inp.fb_size => return None,
        Some(off) if off >= inp.fb_size.saturating_sub(DEFAULT_VGA_WORKSPACE_SIZE) => {
            (off, inp.fb_size.checked_sub(off)?)
        }
        Some(_) => (
            inp.fb_size.checked_sub(GH100_VGA_WORKSPACE_SIZE)?,
            GH100_VGA_WORKSPACE_SIZE,
        ),
        None => (
            inp.fb_size.checked_sub(DEFAULT_VGA_WORKSPACE_SIZE)?,
            DEFAULT_VGA_WORKSPACE_SIZE,
        ),
    };
    m.vga_workspace_offset = vga_off;
    m.vga_workspace_size = vga_sz;

    let mut top = vga_off;
    if let Some(cap) = inp.fb_cap_offset {
        if cap < top {
            top = cap;
        }
    }

    // `_nv041392rm` exact downward alignment sequence:
    //   gspFwWprEnd    = (top - top_reserved_size) & !0x1_ffff       (128 KiB)
    //   frtsOffset     = gspFwWprEnd - frtsSize
    //   bootBinOffset  = (frtsOffset - sizeOfBootloader) & !0xfff    (4 KiB)
    //   gspFwOffset    = (bootBinOffset - sizeOfRadix3Elf) & !0xffff (64 KiB)
    //   nonWprHeapSize = (nonWprHeapSize + 0xf_ffff) & !0xf_ffff     (1 MiB up)
    //   gspFwHeapOffset= (gspFwOffset - gspFwHeapSize) & !0xf_ffff   (1 MiB)
    //   gspFwHeapSize  = (gspFwOffset - gspFwHeapOffset) & !0xf_ffff (1 MiB)
    //   gspFwWprStart  = gspFwHeapOffset - 0x10_0000
    //   nonWprHeapOff  = gspFwWprStart - nonWprHeapSize
    //   gspFwRsvdStart = nonWprHeapOff
    m.gsp_fw_wpr_end = top.checked_sub(inp.top_reserved_size)? & !0x1_ffff;
    m.frts_size = inp.frts_size;
    m.frts_offset = m.gsp_fw_wpr_end.checked_sub(inp.frts_size)?;

    m.size_of_bootloader = inp.size_of_bootloader;
    m.boot_bin_offset = m.frts_offset.checked_sub(inp.size_of_bootloader)? & !0xfff;

    m.size_of_radix3_elf = inp.size_of_radix3_elf;
    m.gsp_fw_offset = m.boot_bin_offset.checked_sub(inp.size_of_radix3_elf)? & !0xffff;

    let non_wpr_sz = inp.non_wpr_heap_size.checked_add(0xf_ffff)? & !0xf_ffff;
    m.non_wpr_heap_size = non_wpr_sz;

    m.gsp_fw_heap_offset = m.gsp_fw_offset.checked_sub(inp.gsp_fw_heap_size)? & !0xf_ffff;
    m.gsp_fw_heap_size = m.gsp_fw_offset.checked_sub(m.gsp_fw_heap_offset)? & !0xf_ffff;

    m.gsp_fw_wpr_start = m.gsp_fw_heap_offset.checked_sub(WPR2_META_GUARD_SIZE)?;
    m.non_wpr_heap_offset = m.gsp_fw_wpr_start.checked_sub(non_wpr_sz)?;
    m.gsp_fw_rsvd_start = m.non_wpr_heap_offset;

    m.sysmem_addr_of_radix3_elf = inp.sysmem_addr_of_radix3_elf;
    m.sysmem_addr_of_bootloader = inp.sysmem_addr_of_bootloader;
    m.bootloader_code_offset = inp.bootloader_code_offset;
    m.bootloader_data_offset = inp.bootloader_data_offset;
    m.bootloader_manifest_offset = inp.bootloader_manifest_offset;
    m.sysmem_addr_of_signature = inp.sysmem_addr_of_signature;
    m.size_of_signature = inp.size_of_signature;
    m.sysmem_addr_of_crash_report = inp.sysmem_addr_of_crash_report;
    m.size_of_crash_report = inp.size_of_crash_report;
    m.gsp_fw_heap_vf_partition_count = inp.vf_partition_count;
    if inp.boost_clocks {
        m.flags |= GSP_FW_WPR_META_FLAG_BOOST_CLOCKS;
    }

    m.revision = GSP_FW_WPR_META_REVISION;
    m.magic = GSP_FW_WPR_META_MAGIC;
    Some(m)
}

/// Inputs for Hopper/Blackwell FSP-booted WPR2 metadata (`_nv041391rm`).
#[derive(Clone, Copy, Debug)]
pub struct Gh100WprInputs {
    pub pmu_reserved_size: u32,
    pub sysmem_addr_of_radix3_elf: u64,
    pub size_of_radix3_elf: u64,
    pub sysmem_addr_of_bootloader: u64,
    pub size_of_bootloader: u64,
    pub bootloader_code_offset: u64,
    pub bootloader_data_offset: u64,
    pub bootloader_manifest_offset: u64,
    pub sysmem_addr_of_signature: u64,
    pub size_of_signature: u64,
    pub non_wpr_heap_size: u64,
    pub gsp_fw_heap_size: u64,
    pub frts_size: u64,
    pub vf_partition_count: u8,
    pub sysmem_addr_of_crash_report: u64,
    pub size_of_crash_report: u32,
    pub sriov_enabled: bool,
}

/// Exact Hopper/Blackwell WPR2 metadata initializer matching `_nv041391rm`.
pub fn init_wpr_meta_gh100(inp: &Gh100WprInputs) -> GspFwWprMeta {
    let mut m = GspFwWprMeta::zeroed();
    m.vga_workspace_size = GH100_VGA_WORKSPACE_SIZE;
    m.pmu_reserved_size = inp.pmu_reserved_size;
    m.size_of_bootloader = inp.size_of_bootloader;
    m.sysmem_addr_of_bootloader = inp.sysmem_addr_of_bootloader;
    m.size_of_radix3_elf = inp.size_of_radix3_elf;
    m.sysmem_addr_of_radix3_elf = inp.sysmem_addr_of_radix3_elf;
    m.bootloader_code_offset = inp.bootloader_code_offset;
    m.bootloader_data_offset = inp.bootloader_data_offset;
    m.bootloader_manifest_offset = inp.bootloader_manifest_offset;
    m.sysmem_addr_of_signature = inp.sysmem_addr_of_signature;
    m.size_of_signature = inp.size_of_signature;
    m.non_wpr_heap_size = inp.non_wpr_heap_size;
    m.gsp_fw_heap_size = inp.gsp_fw_heap_size;
    m.frts_size = inp.frts_size;
    m.gsp_fw_heap_vf_partition_count = inp.vf_partition_count;
    m.sysmem_addr_of_crash_report = inp.sysmem_addr_of_crash_report;
    m.size_of_crash_report = inp.size_of_crash_report;
    m.revision = GSP_FW_WPR_META_REVISION;
    m.magic = GSP_FW_WPR_META_MAGIC;
    if inp.sriov_enabled {
        m.flags |= GSP_FW_WPR_META_FLAG_SRIOV_ENABLED;
    }
    m
}

/// Exact Blackwell SoC (`GB10B` / `GB20B`) WPR2 metadata initializer matching `_nv041390rm`.
///
/// Calls `init_wpr_meta_gh100` (`_nv041391rm`) and then zeroes `vga_workspace_size` (`+0xc0`),
/// `pmu_reserved_size` (`+0xf4`), and `non_wpr_heap_size` (`+0x68`).
pub fn init_wpr_meta_gb10b(inp: &Gh100WprInputs) -> GspFwWprMeta {
    let mut m = init_wpr_meta_gh100(inp);
    m.vga_workspace_size = 0;
    m.pmu_reserved_size = 0;
    m.non_wpr_heap_size = 0;
    m
}

/// Exact GSP-RM WPR heap size calculation matching `_nv041332rm` (`kgspCalculateWprHeapSize`).
///
/// When `override_mb != 0`, clamps `override_mb` into `[min_mb, min(max_mb, cap_mb)]` and returns
/// bytes (`<< 20`). Otherwise computes:
/// `fb_scale = (((fb_size + 0x3fff_ffff) >> 30) * 0x18000 + 0xf_ffff) & !0xf_ffff`,
/// adds `0x600_0000 + extra_bytes + vgpu_extra_bytes`, and clamps to `[min_mb << 20, cap_mb << 20]`.
pub const fn calculate_wpr_heap_size(
    fb_size: u64,
    override_mb: u32,
    min_mb: u32,
    max_mb: u32,
    cap_mb: u32,
    extra_bytes: u32,
    vgpu_extra_bytes: u32,
) -> u64 {
    if override_mb != 0 {
        let upper = if (max_mb as u64) < (cap_mb as u64) {
            max_mb
        } else {
            cap_mb
        };
        let clamped = if override_mb > upper {
            upper
        } else if override_mb < min_mb {
            min_mb
        } else {
            override_mb
        };
        return (clamped as u64) << 20;
    }
    let gb_ceil = (fb_size.wrapping_add(0x3fff_ffff) >> 30) as u32;
    let fb_scale = (gb_ceil.wrapping_mul(0x1_8000).wrapping_add(0xf_ffff)) & 0xfff0_0000;
    let raw = (fb_scale
        .wrapping_add(0x0600_0000)
        .wrapping_add(extra_bytes)
        .wrapping_add(vgpu_extra_bytes)) as u64;
    let min_bytes = (min_mb as u64) << 20;
    let mut size = if raw <= min_bytes { min_bytes } else { raw };
    let cap_bytes = (cap_mb as u64) * 0x10_0000;
    if cap_bytes <= size {
        size = cap_bytes;
    }
    size
}

/// Per-generation GSP-RM WPR2 / FWSEC / Scrubber / HS-Falcon parameters matching
/// stock 580.178.04 `_nv005920rm` (`__nvoc_init_funcTable_KernelGsp` `[A]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspFamilyWprParams {
    pub heap_min_mb: u32,
    pub heap_max_mb: u32,
    pub heap_extra_bytes: u32,
    pub frts_size: u64,
    pub non_wpr_heap_size: u64,
    pub pmu_reserved_size: u64,
    pub wpr2_size_cap: Option<u64>,
    pub needs_ad102_scrubber: bool,
    pub uses_legacy_hs_falcon: bool,
    pub has_tu102_debug_fuse: bool,
}

/// `kpmuReservedMemorySizeGet` on GB202..GB207 (`PDB_PROP_KPMU_SELF_INIT`): 9 MiB + 16 MiB + 4 KiB, 128 KiB-aligned.
pub const GB20X_PMU_RESERVED: u64 = 0x192_0000;

/// Returns the exact stock 580.178.04 `_nv005920rm` WPR2 & boot parameters for `profile`.
pub const fn wpr_params_for_profile(
    profile: &super::chip_arch::ChipProfile,
    vgpu_host: bool,
) -> GspFamilyWprParams {
    use super::chip_arch::ArchFamily;
    let is_ga100 = matches!(profile.family, ArchFamily::Ampere) && profile.boot42_impl == 0x0;
    let is_gb_tegra = matches!(
        profile.family,
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin
    ) && profile.boot42_impl == 0xb;

    match profile.family {
        ArchFamily::Turing => GspFamilyWprParams {
            heap_min_mb: 64,
            heap_max_mb: 256,
            heap_extra_bytes: 0,
            frts_size: 0x10_0000,
            non_wpr_heap_size: 0x10_0000,
            pmu_reserved_size: 0,
            wpr2_size_cap: Some(0x1000_0000),
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: true,
            has_tu102_debug_fuse: true,
        },
        ArchFamily::Ampere if is_ga100 => GspFamilyWprParams {
            heap_min_mb: 64,
            heap_max_mb: 256,
            heap_extra_bytes: 0,
            // `_nv041327rm` (slot +0x878): GA100 has no VBIOS FRTS region.
            frts_size: 0,
            non_wpr_heap_size: 0x10_0000,
            pmu_reserved_size: 0,
            // `_nv041355rm` (slot +0x880): GA100 WPR2 is uncapped.
            wpr2_size_cap: None,
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: true,
            has_tu102_debug_fuse: false,
        },
        ArchFamily::Ampere => GspFamilyWprParams {
            heap_min_mb: if vgpu_host { 581 } else { 88 },
            heap_max_mb: if vgpu_host { 1093 } else { 280 },
            heap_extra_bytes: if vgpu_host { 0x240_0000 } else { 0x160_0000 },
            frts_size: 0x10_0000,
            non_wpr_heap_size: 0x10_0000,
            pmu_reserved_size: 0,
            wpr2_size_cap: Some(0x1000_0000),
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: false,
            has_tu102_debug_fuse: false,
        },
        ArchFamily::Ada => GspFamilyWprParams {
            heap_min_mb: if vgpu_host { 581 } else { 88 },
            heap_max_mb: if vgpu_host { 1093 } else { 280 },
            heap_extra_bytes: if vgpu_host { 0x240_0000 } else { 0x160_0000 },
            frts_size: 0x10_0000,
            non_wpr_heap_size: 0x10_0000,
            pmu_reserved_size: 0,
            wpr2_size_cap: Some(0x1000_0000),
            // `_nv041258rm` (`kgspExecuteScrubberIfNeeded_AD102`, slot +0x8b0).
            needs_ad102_scrubber: true,
            uses_legacy_hs_falcon: false,
            has_tu102_debug_fuse: false,
        },
        ArchFamily::Hopper | ArchFamily::Blackwell1 => GspFamilyWprParams {
            heap_min_mb: if vgpu_host { 581 } else { 88 },
            heap_max_mb: if vgpu_host { 1093 } else { 280 },
            heap_extra_bytes: if vgpu_host { 0x240_0000 } else { 0x160_0000 },
            frts_size: 0,
            non_wpr_heap_size: if is_gb_tegra { 0 } else { 0x20_0000 },
            pmu_reserved_size: if is_gb_tegra { 0 } else { 0x40_0000 },
            wpr2_size_cap: None,
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: false,
            has_tu102_debug_fuse: false,
        },
        // GB202..GB207 (open-gpu-kernel-modules 580.178.04): the bare-metal heap is the 22 MiB LibOS3 carveout plus
        // the 14 MiB Hopper+ base (`fwHeapParamBaseSize`), `kgspGetFrtsSize_TU102` gives 1 MiB, and
        // `kpmuReservedMemorySizeGet` reserves the self-init PMU's FRTS-side buffers.
        ArchFamily::Blackwell2 if !is_gb_tegra => GspFamilyWprParams {
            heap_min_mb: if vgpu_host { 581 } else { 88 },
            heap_max_mb: if vgpu_host { 1093 } else { 280 },
            heap_extra_bytes: 0x240_0000,
            frts_size: 0x10_0000,
            non_wpr_heap_size: 0x23_0000,
            pmu_reserved_size: GB20X_PMU_RESERVED,
            wpr2_size_cap: None,
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: false,
            has_tu102_debug_fuse: false,
        },
        ArchFamily::Blackwell2 | ArchFamily::Rubin => GspFamilyWprParams {
            heap_min_mb: if vgpu_host { 581 } else { 88 },
            heap_max_mb: if vgpu_host { 1093 } else { 280 },
            heap_extra_bytes: if vgpu_host { 0x240_0000 } else { 0x160_0000 },
            frts_size: 0,
            non_wpr_heap_size: if is_gb_tegra { 0 } else { 0x23_0000 },
            pmu_reserved_size: if is_gb_tegra { 0 } else { 0x40_0000 },
            wpr2_size_cap: None,
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: false,
            has_tu102_debug_fuse: false,
        },
        ArchFamily::Kepler
        | ArchFamily::Maxwell1
        | ArchFamily::Maxwell2
        | ArchFamily::Pascal
        | ArchFamily::Volta => GspFamilyWprParams {
            heap_min_mb: 64,
            heap_max_mb: 256,
            heap_extra_bytes: 0,
            frts_size: 0,
            non_wpr_heap_size: 0,
            pmu_reserved_size: 0,
            wpr2_size_cap: None,
            needs_ad102_scrubber: false,
            uses_legacy_hs_falcon: false,
            has_tu102_debug_fuse: false,
        },
    }
}

/// Architectural RM class IDs for GSP-RM GPUs (`GPFIFO`, `Compute`, `CopyEngine`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspArchClasses {
    pub gpfifo: u32,
    pub compute: u32,
    pub copy_engine: u32,
}

pub const fn gsp_classes_for_profile(
    profile: &super::chip_arch::ChipProfile,
) -> Option<GspArchClasses> {
    use super::chip_arch::ArchFamily;
    let is_ga100 = matches!(profile.family, ArchFamily::Ampere) && profile.boot42_impl == 0x0;
    match profile.family {
        ArchFamily::Turing => Some(GspArchClasses {
            gpfifo: 0xc46f,
            compute: 0xc5c0,
            copy_engine: 0xc5b5,
        }),
        ArchFamily::Ampere if is_ga100 => Some(GspArchClasses {
            gpfifo: 0xc56f,
            compute: 0xc6c0,
            copy_engine: 0xc6b5,
        }),
        ArchFamily::Ampere => Some(GspArchClasses {
            gpfifo: 0xc56f,
            compute: 0xc7c0,
            copy_engine: 0xc7b5,
        }),
        ArchFamily::Ada => Some(GspArchClasses {
            gpfifo: 0xc56f,
            compute: 0xc9c0,
            copy_engine: 0xc7b5,
        }),
        ArchFamily::Hopper => Some(GspArchClasses {
            gpfifo: 0xc86f,
            compute: 0xcbc0,
            copy_engine: 0xc8b5,
        }),
        ArchFamily::Blackwell1 => Some(GspArchClasses {
            gpfifo: 0xc96f,
            compute: 0xcdc0,
            copy_engine: 0xc9b5,
        }),
        ArchFamily::Blackwell2 => Some(GspArchClasses {
            // Discrete Blackwell GB202..GB207 (`_nv030498rm`, matching `chip_arch::arch_classes`).
            gpfifo: 0xca6f,
            compute: 0xcec0,
            copy_engine: 0xcab5,
        }),
        ArchFamily::Rubin => Some(GspArchClasses {
            gpfifo: 0xcb6f,
            compute: 0xcfc0,
            copy_engine: 0xcbb5,
        }),
        _ => None,
    }
}

/// Exact GSP-RM WPR2 carveout size calculation matching `_nv041361rm` (`kgspGetWprEndMargin`).
///
/// Returns `(carveout_bytes, carveout_flag_set)` where `carveout_flag_set` corresponds to bit 1
/// (`0x02`) of `GspFwWprMeta.flags` (`+0xf1`).
pub const fn calculate_wpr_carveout_size(
    cfg_word: u32,
    multiplier: u32,
    wpr_component_sum: u64,
) -> (u64, bool) {
    let override_mb = (cfg_word & 0x7fff_ffff) as u64;
    let forced = (cfg_word as i32) < 0;
    if override_mb != 0 {
        if !forced && multiplier == 0 {
            return (0, false);
        }
        return (override_mb << 20, true);
    }
    if multiplier == 0 && !forced {
        return (0, false);
    }
    let total = if multiplier != 0 {
        wpr_component_sum.wrapping_mul(multiplier as u64)
    } else {
        wpr_component_sum
    };
    (total, true)
}

/// 3-level Radix3 page-table geometry matching `_nv041234rm` (`kgspCreateRadix3` `[A]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspRadix3Layout {
    pub num_pages: u64,
    pub lvl0_pages: u64,
    pub lvl1_pages: u64,
    pub lvl2_pages: u64,
    pub pt_bytes: u64,
}

impl GspRadix3Layout {
    /// Computes the exact 3-level Radix3 page-table counts and byte size from `_nv041234rm`.
    /// Returns `None` if `size_bytes == 0` or `lvl0_pages != 1` (`NV_ERR_INVALID_LIMIT = 0x5b`).
    pub const fn compute(size_bytes: u64) -> Option<Self> {
        if size_bytes == 0 {
            return None;
        }
        let num_pages = match size_bytes.checked_add(0xfff) {
            Some(n) => n >> 12,
            None => return None,
        };
        let last = num_pages - 1;
        let lvl0_pages = (last >> 27) + 1;
        if lvl0_pages != 1 {
            return None;
        }
        let lvl1_pages = (last >> 18) + 1;
        let lvl2_pages = (last >> 9) + 1;
        let pt_bytes = (lvl0_pages + lvl1_pages + lvl2_pages) * 0x1000;
        Some(Self {
            num_pages,
            lvl0_pages,
            lvl1_pages,
            lvl2_pages,
            pt_bytes,
        })
    }

    /// Offset of the level-1 page directory inside the radix3 buffer (`radix3[1].offset`).
    pub const fn lvl1_offset(&self) -> u64 {
        self.lvl0_pages * 0x1000
    }

    /// Offset of the level-2 page directory (`radix3[2].offset`).
    pub const fn lvl2_offset(&self) -> u64 {
        (self.lvl0_pages + self.lvl1_pages) * 0x1000
    }

    /// Offset of the first data page (`radix3[3].offset`), equal to `pt_bytes`.
    pub const fn data_offset(&self) -> u64 {
        self.pt_bytes
    }

    /// Total sysmem this layout needs: page tables plus the firmware data pages.
    pub const fn total_bytes(&self) -> u64 {
        self.pt_bytes + self.num_pages * 0x1000
    }

    /// Fills the three page-table levels with the device addresses of the pages they map,
    /// matching `kgspCreateRadix3_IMPL` (`nv-kernel.o` 580.178.04).
    ///
    /// Level 0 maps the level-1 directory pages, level 1 maps the level-2 directory pages,
    /// and level 2 maps the data pages that follow the page tables. `base_dma` is the device
    /// address of `buf[0]`; the pages are assumed physically contiguous, so each entry is
    /// `base_dma + page_offset`. Returns `None` when `buf` is not exactly [`Self::total_bytes`]
    /// long or `base_dma` is not page aligned.
    pub fn build(&self, buf: &mut [u8], base_dma: u64) -> Option<()> {
        if (buf.len() as u64) != self.total_bytes() {
            return None;
        }
        let data = PageRun::new(
            base_dma.checked_add(self.data_offset())?,
            self.num_pages.checked_mul(0x1000)?,
        );
        let pt_bytes = self.pt_bytes as usize;
        self.build_page_tables(&mut buf[..pt_bytes], base_dma, &[data])
    }

    /// Fills only the page-table region (`pt_bytes`, everything before [`Self::data_offset`])
    /// from explicitly supplied address of the data pages.
    ///
    /// 580.178.04 backs radix3 with one `NV_MEMORY_NONCONTIGUOUS` descriptor and fills every
    /// entry with `memdescGetPhysAddrs`, so a level-2 entry is the real address of that data
    /// page. [`PageRun`] is that descriptor's page addresses coalesced into the runs the
    /// allocator returned, which is why the firmware image never has to be contiguous.
    pub fn build_page_tables(
        &self,
        out: &mut [u8],
        pte_base_dma: u64,
        data_runs: &[PageRun],
    ) -> Option<()> {
        if (out.len() as u64) != self.pt_bytes || (pte_base_dma & 0xfff) != 0 {
            return None;
        }
        if page_run_bytes(data_runs) < self.num_pages.checked_mul(0x1000)? {
            return None;
        }
        for level in 0..3usize {
            let pages = self.level_pages(level);
            let table = self.level_offset(level);
            for page in 0..pages {
                let at = (table + page * 0x1000) as usize;
                self.pte_page_paged(
                    level,
                    page,
                    pte_base_dma,
                    data_runs,
                    &mut out[at..at + 0x1000],
                )?;
            }
        }
        Some(())
    }

    /// Byte offset of page-table `level` (0, 1 or 2) inside the radix3 buffer.
    pub const fn level_offset(&self, level: usize) -> u64 {
        match level {
            0 => 0,
            1 => self.lvl1_offset(),
            _ => self.lvl2_offset(),
        }
    }

    /// Number of entries in page-table `level`.
    pub const fn level_pages(&self, level: usize) -> u64 {
        match level {
            0 => self.lvl0_pages,
            1 => self.lvl1_pages,
            _ => self.lvl2_pages,
        }
    }

    /// Fills one 4 KiB page-table page with the device addresses it maps.
    ///
    /// Level 0 maps the level-1 directory pages, level 1 maps the level-2 directory pages,
    /// and level 2 maps the data pages. Entries beyond the mapped count stay zero.
    pub fn pte_page(&self, level: usize, page: u64, base_dma: u64, out: &mut [u8]) -> Option<()> {
        let data = PageRun::new(
            base_dma.checked_add(self.data_offset())?,
            self.num_pages.checked_mul(0x1000)?,
        );
        self.pte_page_paged(level, page, base_dma, &[data], out)
    }

    /// Fills one page-table page from per-page device addresses.
    ///
    /// The page tables themselves stay one contiguous allocation, so levels 0 and 1 map them
    /// arithmetically from `pte_base_dma`. Level 2 maps the firmware data pages and takes each
    /// entry from `data_runs`, exactly as `kgspCreateRadix3_IMPL` gets them from
    /// `memdescGetPhysAddrs` over a `NV_MEMORY_NONCONTIGUOUS` descriptor.
    pub fn pte_page_paged(
        &self,
        level: usize,
        page: u64,
        pte_base_dma: u64,
        data_runs: &[PageRun],
        out: &mut [u8],
    ) -> Option<()> {
        if level > 2 || out.len() != 0x1000 || (pte_base_dma & 0xfff) != 0 {
            return None;
        }
        let total = self.level_pages(level);
        if page >= total {
            return None;
        }
        // Zero with 64-bit stores: a `fill` would emit a `memset` call, which the
        // kernel-module codegen gate rejects.
        // `black_box` stops the compiler folding this loop into a `memset` call, which the
        // kernel-module codegen gate rejects.
        let (words, _) = out.as_chunks_mut::<8>();
        for word in words {
            *word = core::hint::black_box(0u64).to_le_bytes();
        }

        // Each entry in this page points at the next level down; level 2 points at data.
        let (first, count, next_offset) = if level == 2 {
            let first = page * 512;
            let count = self.num_pages.saturating_sub(first).min(512);
            (first, count, self.data_offset())
        } else {
            let first = page * 512;
            let count = self.level_pages(level + 1).saturating_sub(first).min(512);
            (first, count, self.level_offset(level + 1))
        };
        for i in 0..count {
            let addr = if level == 2 {
                page_run_address(data_runs, first + i)?
            } else {
                pte_base_dma
                    .checked_add(next_offset)?
                    .checked_add((first + i) * 0x1000)?
            };
            let at = (i as usize) * 8;
            out[at..at + 8].copy_from_slice(&addr.to_le_bytes());
        }
        Some(())
    }
}

/// One physically contiguous run of 4 KiB pages backing part of a linear buffer.
///
/// 580.178.04 hands GSP one `NV_MEMORY_NONCONTIGUOUS` radix3 descriptor and fills every entry
/// with the page's own address from `memdescGetPhysAddrs`, so nothing about the layout
/// requires the buffer to be physically contiguous. A run list is that descriptor's page
/// addresses collapsed into the contiguous pieces the allocator actually returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageRun {
    /// Device address of this run's first byte; 4 KiB aligned.
    pub dma: u64,
    /// Length in bytes; a multiple of 4 KiB.
    pub bytes: u64,
}

impl PageRun {
    pub const fn new(dma: u64, bytes: u64) -> Self {
        Self { dma, bytes }
    }
}

/// Total bytes covered by `runs`.
pub fn page_run_bytes(runs: &[PageRun]) -> u64 {
    runs.iter()
        .fold(0u64, |total, run| total.saturating_add(run.bytes))
}

/// Device address of linear 4 KiB page `page` within `runs`.
///
/// Returns `None` when the runs do not reach that page, so a short page list fails closed
/// instead of writing a PTE that points outside the allocation.
pub fn page_run_address(runs: &[PageRun], page: u64) -> Option<u64> {
    let byte = page.checked_mul(0x1000)?;
    let mut base = 0u64;
    for run in runs {
        if (run.dma & 0xfff) != 0 || (run.bytes & 0xfff) != 0 {
            return None;
        }
        let end = base.checked_add(run.bytes)?;
        if byte < end {
            return run.dma.checked_add(byte - base);
        }
        base = end;
    }
    None
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibosMemoryRegionKind {
    None = 0,
    Contiguous = 1,
    Radix3 = 2,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LibosMemoryRegionLoc {
    None = 0,
    Sysmem = 1,
    Fb = 2,
}

/// 32-byte `LibosMemoryRegionInitArgument` passed to GSP LIBOS at boot.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibosMemoryRegionInitArgument {
    pub id8: u64,
    pub pa: u64,
    pub size: u64,
    pub kind: u8,
    pub loc: u8,
    pub reserved: [u8; 6],
}

const _: () = assert!(core::mem::size_of::<LibosMemoryRegionInitArgument>() == 32);

/// Encodes a NUL-terminated ASCII tag (up to 8 bytes) into `LibosMemoryRegionInitArgument::id8`
/// matching `_nv016049rm` / `_nv016050rm` (shifts in non-NUL bytes big-endian and stops at NUL).
pub const fn encode_libos_id8(tag: &[u8]) -> u64 {
    let mut id8 = 0u64;
    let mut i = 0usize;
    let limit = if tag.len() < 8 { tag.len() } else { 8 };
    while i < limit {
        let b = tag[i];
        if b == 0 {
            break;
        }
        id8 = (id8 << 8) | (b as u64);
        i += 1;
    }
    id8
}

impl LibosMemoryRegionInitArgument {
    pub const fn new(
        tag: [u8; 8],
        pa: u64,
        size: u64,
        kind: LibosMemoryRegionKind,
        loc: LibosMemoryRegionLoc,
    ) -> Self {
        Self {
            id8: encode_libos_id8(&tag),
            pa,
            size,
            kind: kind as u8,
            loc: loc as u8,
            reserved: [0; 6],
        }
    }
}

/// SEC2 Falcon register base (`NV_PSEC_BASE`) for Turing (`TU10x`/`TU11x`),
/// Ampere (`GA100`/`GA10x`), and Ada (`AD10x`) HS Booter Load/Unload.
pub const NV_PSEC_BASE: u32 = 0x0084_0000;
pub const NV_PSEC_FALCON_MAILBOX0: u32 = NV_PSEC_BASE + 0x0040;
pub const NV_PSEC_FALCON_MAILBOX1: u32 = NV_PSEC_BASE + 0x0044;
pub const NV_PSEC_FALCON_CPUCTL: u32 = NV_PSEC_BASE + 0x0100;
pub const NV_PSEC_FALCON_BOOTVEC: u32 = NV_PSEC_BASE + 0x0104;
pub const NV_PSEC_FALCON_DMACTL: u32 = NV_PSEC_BASE + 0x010c;
pub const NV_PSEC_FALCON_DMATRFBASE: u32 = NV_PSEC_BASE + 0x0110;
pub const NV_PSEC_FALCON_DMATRFMOFFS: u32 = NV_PSEC_BASE + 0x0114;
pub const NV_PSEC_FALCON_DMATRFCMD: u32 = NV_PSEC_BASE + 0x0118;
pub const NV_PSEC_FALCON_DMATRFFBOFFS: u32 = NV_PSEC_BASE + 0x011c;
pub const NV_PSEC_FALCON_DMATRFBASE1: u32 = NV_PSEC_BASE + 0x0128;
pub const NV_PSEC_FBIF_TRANSCFG0: u32 = NV_PSEC_BASE + 0x0600;
pub const NV_PSEC_FBIF_CTL: u32 = NV_PSEC_BASE + 0x0624;

/// SEC2 HS Booter Load descriptor (matches `ga10x_gsp.rs` + 580.178.04 `kgspExecuteBooterLoad`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sec2BooterLoadDesc {
    /// Sysmem DMA address of the patched HS booter image (256-byte aligned).
    pub image_dma: u64,
    /// Byte length of the non-secure/secure IMEM code segment (256-byte aligned).
    pub imem_size: u32,
    /// Offset in `image_dma` of the IMEM code segment.
    pub imem_offset: u32,
    /// Byte offset inside IMEM where secure code starts (`sec_imem_offset`).
    pub sec_imem_offset: u32,
    /// Byte length of the DMEM data segment (256-byte aligned).
    pub dmem_size: u32,
    /// Offset in `image_dma` of the DMEM data segment.
    pub dmem_offset: u32,
    /// Sysmem DMA address of the `GspFwWprMeta` structure passed in `MAILBOX0/1`.
    pub wpr_meta_dma: u64,
    /// Maximum poll iterations for DMA transfers and Falcon halt.
    pub max_poll_iters: u32,
}

/// Executes SEC2 HS Booter Load on Turing (`TU10x`/`TU11x`), Ampere (`GA10x`), and
/// Ada (`AD10x`) GPUs so SEC2 builds WPR2 and hands off to the GSP RISC-V bootloader.
/// Returns `Ok(mailbox0)` on halt with `MAILBOX0 == 0`, or `Err(NvStatus)` on failure.
pub fn execute_sec2_booter_load<R: crate::gpu::registers::RegisterIo>(
    regs: &mut R,
    desc: &Sec2BooterLoadDesc,
) -> Result<u32, NvStatus> {
    const ERR_GENERIC: NvStatus = NvStatus(0xffff);
    const ERR_TIMEOUT: NvStatus = NvStatus(0x65);
    if (desc.image_dma & 0xff) != 0 || desc.imem_size == 0 || desc.dmem_size == 0 {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    let limit = desc.max_poll_iters.max(1);
    // 1. Configure SEC2 FBIF aperture 0 for coherent sysmem physical DMA.
    regs.write32(NV_PSEC_FBIF_CTL, 0x80)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FBIF_TRANSCFG0, 0x0000_0006)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FALCON_DMACTL, 0)
        .map_err(|_| ERR_GENERIC)?;

    // 2. Program DMATRFBASE / DMATRFBASE1 (shifted right by 8 bits).
    let base_shifted = desc.image_dma >> 8;
    regs.write32(NV_PSEC_FALCON_DMATRFBASE, base_shifted as u32)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FALCON_DMATRFBASE1, (base_shifted >> 32) as u32)
        .map_err(|_| ERR_GENERIC)?;

    // 3. DMA-load IMEM in 256-byte chunks (marking secure pages >= sec_imem_offset).
    let mut off = 0u32;
    while off < desc.imem_size {
        regs.write32(NV_PSEC_FALCON_DMATRFMOFFS, off)
            .map_err(|_| ERR_GENERIC)?;
        regs.write32(NV_PSEC_FALCON_DMATRFFBOFFS, desc.imem_offset + off)
            .map_err(|_| ERR_GENERIC)?;
        let mut cmd = (0x6 << 8) | (1 << 4); // 256B + IMEM
        if off >= desc.sec_imem_offset {
            cmd |= 1 << 2; // SECURE
        }
        regs.write32(NV_PSEC_FALCON_DMATRFCMD, cmd)
            .map_err(|_| ERR_GENERIC)?;
        let mut ok = false;
        for _ in 0..limit {
            if (regs
                .read32(NV_PSEC_FALCON_DMATRFCMD)
                .map_err(|_| ERR_GENERIC)?
                & 0x2)
                != 0
            {
                ok = true;
                break;
            }
        }
        if !ok {
            return Err(ERR_TIMEOUT);
        }
        off += 256;
    }

    // 4. DMA-load DMEM in 256-byte chunks.
    let mut doff = 0u32;
    while doff < desc.dmem_size {
        regs.write32(NV_PSEC_FALCON_DMATRFMOFFS, doff)
            .map_err(|_| ERR_GENERIC)?;
        regs.write32(NV_PSEC_FALCON_DMATRFFBOFFS, desc.dmem_offset + doff)
            .map_err(|_| ERR_GENERIC)?;
        regs.write32(NV_PSEC_FALCON_DMATRFCMD, 0x6 << 8)
            .map_err(|_| ERR_GENERIC)?;
        let mut ok = false;
        for _ in 0..limit {
            if (regs
                .read32(NV_PSEC_FALCON_DMATRFCMD)
                .map_err(|_| ERR_GENERIC)?
                & 0x2)
                != 0
            {
                ok = true;
                break;
            }
        }
        if !ok {
            return Err(ERR_TIMEOUT);
        }
        doff += 256;
    }

    // 5. Pass WPR2 metadata DMA address in MAILBOX0/1, set BOOTVEC = 0, and start SEC2.
    regs.write32(NV_PSEC_FALCON_MAILBOX0, desc.wpr_meta_dma as u32)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FALCON_MAILBOX1, (desc.wpr_meta_dma >> 32) as u32)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FALCON_BOOTVEC, 0)
        .map_err(|_| ERR_GENERIC)?;
    regs.write32(NV_PSEC_FALCON_CPUCTL, 0x2)
        .map_err(|_| ERR_GENERIC)?;

    // 6. Poll CPUCTL.HALTED (bit 4) and verify MAILBOX0 == 0.
    for _ in 0..limit {
        let cpuctl = regs
            .read32(NV_PSEC_FALCON_CPUCTL)
            .map_err(|_| ERR_GENERIC)?;
        if (cpuctl & 0x10) != 0 {
            let mbox0 = regs
                .read32(NV_PSEC_FALCON_MAILBOX0)
                .map_err(|_| ERR_GENERIC)?;
            return if mbox0 == 0 { Ok(0) } else { Err(ERR_GENERIC) };
        }
    }
    Err(ERR_TIMEOUT)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec;

    #[test]
    fn tu102_wpr_layout_matches_nv041392rm_alignments() {
        let fb = 16u64 * 1024 * 1024 * 1024; // 16 GiB
        let inp = Tu102WprInputs {
            fb_size: fb,
            vga_workspace_offset: None,
            fb_cap_offset: None,
            top_reserved_size: 0,
            frts_size: 0x10_0000,
            sysmem_addr_of_radix3_elf: 0x1_0000_0000,
            size_of_radix3_elf: 0x260_1234,
            sysmem_addr_of_bootloader: 0x2_0000_0000,
            size_of_bootloader: 0x1_8800,
            bootloader_code_offset: 0x100,
            bootloader_data_offset: 0x8000,
            bootloader_manifest_offset: 0x1_8000,
            sysmem_addr_of_signature: 0x3_0000_0000,
            size_of_signature: 0x1000,
            non_wpr_heap_size: 0x10_0001, // rounds up to 0x20_0000
            gsp_fw_heap_size: 0x800_0000, // 128 MiB
            sysmem_addr_of_crash_report: 0x4_0000_0000,
            size_of_crash_report: 0x4000,
            vf_partition_count: 0,
            boost_clocks: true,
        };
        let m = init_wpr_meta_tu102(&inp).expect("layout");
        assert_eq!(m.magic, GSP_FW_WPR_META_MAGIC);
        assert_eq!(m.revision, 1);
        assert_eq!(m.vga_workspace_offset, fb - 0x10_0000);
        assert_eq!(m.vga_workspace_size, 0x10_0000);
        assert_eq!(m.gsp_fw_wpr_end & 0x1_ffff, 0);
        assert_eq!(m.boot_bin_offset & 0xfff, 0);
        assert_eq!(m.gsp_fw_offset & 0xffff, 0);
        assert_eq!(m.gsp_fw_heap_offset & 0xf_ffff, 0);
        assert_eq!(m.non_wpr_heap_size, 0x20_0000);
        assert_eq!(m.gsp_fw_wpr_start, m.gsp_fw_heap_offset - 0x10_0000);
        assert_eq!(m.gsp_fw_rsvd_start, m.gsp_fw_wpr_start - 0x20_0000);
        assert_eq!(m.flags, GSP_FW_WPR_META_FLAG_BOOST_CLOCKS);
        assert!(!m.is_verified());

        // VGA workspace offset past fb_size must be rejected instead of placing WPR2 outside VRAM.
        let mut oob = inp;
        oob.vga_workspace_offset = Some(fb + 0x1000);
        assert!(init_wpr_meta_tu102(&oob).is_none());

        // Unaligned PageRun dma or bytes must be rejected by page_run_address.
        assert_eq!(page_run_address(&[PageRun::new(0x1004, 0x1000)], 0), None);
        assert_eq!(page_run_address(&[PageRun::new(0x1000, 0x1004)], 0), None);
        assert_eq!(
            page_run_address(&[PageRun::new(0x1000, 0x2000)], 1),
            Some(0x2000)
        );
    }

    #[test]
    fn gh100_wpr_meta_matches_nv041391rm() {
        let m = init_wpr_meta_gh100(&Gh100WprInputs {
            pmu_reserved_size: 0x40_0000,
            sysmem_addr_of_radix3_elf: 0x1_2345_0000,
            size_of_radix3_elf: 0x300_0000,
            sysmem_addr_of_bootloader: 0x1_5000_0000,
            size_of_bootloader: 0x2_0000,
            bootloader_code_offset: 0,
            bootloader_data_offset: 0x1_0000,
            bootloader_manifest_offset: 0x1_f000,
            sysmem_addr_of_signature: 0x1_6000_0000,
            size_of_signature: 0x1000,
            non_wpr_heap_size: 0x10_0000,
            gsp_fw_heap_size: 0x800_0000,
            frts_size: 0x10_0000,
            vf_partition_count: 8,
            sysmem_addr_of_crash_report: 0x1_7000_0000,
            size_of_crash_report: 0x8000,
            sriov_enabled: true,
        });
        assert_eq!(m.magic, GSP_FW_WPR_META_MAGIC);
        assert_eq!(m.revision, 1);
        assert_eq!(m.vga_workspace_size, 0x2_0000);
        assert_eq!(m.pmu_reserved_size, 0x40_0000);
        assert_eq!(m.gsp_fw_heap_vf_partition_count, 8);
        assert_eq!(m.flags, GSP_FW_WPR_META_FLAG_SRIOV_ENABLED);
    }

    #[test]
    fn gb10b_wpr_meta_and_radix3_layout_match_580() {
        let inp = Gh100WprInputs {
            pmu_reserved_size: 0x40_0000,
            sysmem_addr_of_radix3_elf: 0x1_2345_0000,
            size_of_radix3_elf: 0x300_0000,
            sysmem_addr_of_bootloader: 0x1_5000_0000,
            size_of_bootloader: 0x2_0000,
            bootloader_code_offset: 0,
            bootloader_data_offset: 0x1_0000,
            bootloader_manifest_offset: 0x1_f000,
            sysmem_addr_of_signature: 0x1_6000_0000,
            size_of_signature: 0x1000,
            non_wpr_heap_size: 0x10_0000,
            gsp_fw_heap_size: 0x800_0000,
            frts_size: 0x10_0000,
            vf_partition_count: 8,
            sysmem_addr_of_crash_report: 0x1_7000_0000,
            size_of_crash_report: 0x8000,
            sriov_enabled: true,
        };
        let m = init_wpr_meta_gb10b(&inp);
        assert_eq!(m.magic, GSP_FW_WPR_META_MAGIC);
        assert_eq!(m.vga_workspace_size, 0);
        assert_eq!(m.pmu_reserved_size, 0);
        assert_eq!(m.non_wpr_heap_size, 0);
        assert_eq!(m.gsp_fw_heap_size, 0x800_0000);

        // 48 MiB ELF -> 12288 pages -> lvl0=1, lvl1=1, lvl2=24 -> 26 * 4 KiB
        let r3 = GspRadix3Layout::compute(0x300_0000).unwrap();
        assert_eq!(r3.num_pages, 12288);
        assert_eq!(r3.lvl0_pages, 1);
        assert_eq!(r3.lvl1_pages, 1);
        assert_eq!(r3.lvl2_pages, 24);
        assert_eq!(r3.pt_bytes, 26 * 0x1000);
        assert!(GspRadix3Layout::compute(0).is_none());
    }

    #[test]
    fn radix3_build_links_levels_and_spans_lvl2_pages() {
        // 600 data pages -> lvl0=1, lvl1=1, lvl2=2, three PDE pages then the data.
        let r3 = GspRadix3Layout::compute(600 * 0x1000).unwrap();
        assert_eq!((r3.lvl0_pages, r3.lvl1_pages, r3.lvl2_pages), (1, 1, 2));
        assert_eq!(r3.pt_bytes, 4 * 0x1000);
        assert_eq!(r3.total_bytes(), 4 * 0x1000 + 600 * 0x1000);

        let base = 0x0000_0002_0000_0000u64;
        let mut buf = vec![0xffu8; r3.total_bytes() as usize];
        r3.build(&mut buf, base).unwrap();

        let entry = |buf: &[u8], index: usize| {
            u64::from_le_bytes(buf[index * 8..index * 8 + 8].try_into().unwrap())
        };
        assert_eq!(entry(&buf, 0), base + 0x1000);
        assert_eq!(entry(&buf[0x1000..], 0), base + 0x2000);
        assert_eq!(entry(&buf[0x1000..], 1), base + 0x3000);
        // First lvl2 page maps data pages 0..512, the second maps the last 88.
        assert_eq!(entry(&buf[0x2000..], 0), base + 0x4000);
        assert_eq!(entry(&buf[0x2000..], 511), base + 0x4000 + 511 * 0x1000);
        assert_eq!(entry(&buf[0x3000..], 0), base + 0x4000 + 512 * 0x1000);
        assert_eq!(entry(&buf[0x3000..], 87), base + 0x4000 + 599 * 0x1000);
        assert_eq!(entry(&buf[0x3000..], 88), 0);
    }

    #[test]
    fn radix3_build_rejects_misaligned_or_wrong_sized_buffers() {
        let r3 = GspRadix3Layout::compute(0x4000).unwrap();
        let mut ok = vec![0u8; r3.total_bytes() as usize];
        assert!(r3.build(&mut ok, 0x1_0000).is_some());
        assert!(r3.build(&mut ok, 0x1_0800).is_none());
        let mut short = vec![0u8; r3.total_bytes() as usize - 1];
        assert!(r3.build(&mut short, 0x1_0000).is_none());
    }

    #[test]
    fn radix3_level2_entries_use_scattered_data_page_addresses() {
        // 600 data pages in three runs, deliberately out of address order and not aligned to
        // the 512-entry level-2 page span, so run boundaries fall mid-table.
        let r3 = GspRadix3Layout::compute(600 * 0x1000).unwrap();
        assert_eq!((r3.lvl1_pages, r3.lvl2_pages), (1, 2));
        let mut pt = vec![0xffu8; r3.pt_bytes as usize];
        let runs = [
            PageRun::new(0x10_0000_0000, 200 * 0x1000),
            PageRun::new(0x40_0000_0000, 300 * 0x1000),
            PageRun::new(0x20_0000_0000, 100 * 0x1000),
        ];
        r3.build_page_tables(&mut pt, 0x2_0000_0000, &runs).unwrap();

        let entry = |buf: &[u8], index: usize| {
            u64::from_le_bytes(buf[index * 8..index * 8 + 8].try_into().unwrap())
        };
        // The directories map their own contiguous pages arithmetically.
        assert_eq!(entry(&pt, 0), 0x2_0000_1000);
        assert_eq!(entry(&pt[0x1000..], 0), 0x2_0000_2000);
        assert_eq!(entry(&pt[0x1000..], 1), 0x2_0000_3000);

        // Level 2 follows the page list across every run boundary.
        let lvl2 = &pt[0x2000..];
        assert_eq!(entry(lvl2, 0), 0x10_0000_0000);
        assert_eq!(entry(lvl2, 199), 0x10_0000_0000 + 199 * 0x1000);
        assert_eq!(entry(lvl2, 200), 0x40_0000_0000);
        assert_eq!(entry(lvl2, 499), 0x40_0000_0000 + 299 * 0x1000);
        // The third run starts mid-table, at data page 500.
        assert_eq!(entry(lvl2, 500), 0x20_0000_0000);
        assert_eq!(entry(lvl2, 511), 0x20_0000_0000 + 11 * 0x1000);
        let lvl2b = &pt[0x3000..];
        assert_eq!(entry(lvl2b, 0), 0x20_0000_0000 + 12 * 0x1000);
        assert_eq!(entry(lvl2b, 87), 0x20_0000_0000 + 99 * 0x1000);
        assert_eq!(entry(lvl2b, 88), 0);

        // A page list that cannot reach the last data page fails closed instead of
        // emitting a PTE that points outside the allocation.
        let short = [PageRun::new(0x10_0000_0000, 599 * 0x1000)];
        assert!(r3
            .build_page_tables(&mut pt, 0x2_0000_0000, &short)
            .is_none());
        assert!(page_run_address(&short, 599).is_none());
        assert_eq!(page_run_address(&runs, 500), Some(0x20_0000_0000));
        assert_eq!(page_run_bytes(&runs), 600 * 0x1000);
    }

    #[test]
    fn libos_init_arg_encodes_tag_and_fields() {
        let arg = LibosMemoryRegionInitArgument::new(
            *b"LOGINIT\0",
            0x8000_0000,
            0x1_0000,
            LibosMemoryRegionKind::Radix3,
            LibosMemoryRegionLoc::Sysmem,
        );
        // `_nv016049rm` / `_nv016050rm` stops at NUL: 7 bytes shifted, NOT 8.
        assert_eq!(arg.id8, 0x004c_4f47_494e_4954);
        assert_eq!(encode_libos_id8(b"LOGRM\0\0\0"), 0x0000_004c_4f47_524d);
        assert_eq!(arg.kind, 2);
        assert_eq!(arg.loc, 1);
    }

    #[test]
    fn gsp_firmware_chip_family_matches_580_header() {
        assert_eq!(GspFirmwareChipFamily::Tu10x as u32, 1);
        assert_eq!(
            GspFirmwareChipFamily::Ga100.gsp_firmware_name(),
            "gsp_tu10x"
        );
        assert_eq!(
            GspFirmwareChipFamily::Ga10x.gsp_firmware_name(),
            "gsp_ga10x"
        );
        assert_eq!(GspFirmwareChipFamily::Gh100.as_str(), "gh100");
        assert_eq!(GspFirmwareChipFamily::Gb20y as u32, 12);
        assert_eq!(
            GspFirmwareChipFamily::Gb20y.gsp_firmware_name(),
            "gsp_ga10x"
        );
        assert_eq!(GspFirmwareChipFamily::Null.gsp_firmware_name(), "");
    }

    #[test]
    fn gsp_wpr_heap_and_carveout_match_nv041332_and_nv041361() {
        // 16 GiB FB -> 16 * 0x18000 = 0x180000 -> aligned 0x200000 + 0x6000000 = 0x6200000
        assert_eq!(
            calculate_wpr_heap_size(16 << 30, 0, 64, 512, u32::MAX, 0, 0),
            0x0620_0000
        );
        // 80 GiB FB (H100) -> 80 * 0x18000 = 0x780000 -> aligned 0x800000 + 0x6000000 = 0x6800000
        assert_eq!(
            calculate_wpr_heap_size(80 << 30, 0, 64, 512, u32::MAX, 0, 0),
            0x0680_0000
        );
        // Override clamped to [min_mb, max_mb]
        assert_eq!(
            calculate_wpr_heap_size(80 << 30, 32, 64, 512, u32::MAX, 0, 0),
            64 << 20
        );
        assert_eq!(
            calculate_wpr_heap_size(80 << 30, 1024, 64, 512, u32::MAX, 0, 0),
            512 << 20
        );
        // Carveout disabled vs forced vs explicit override
        assert_eq!(calculate_wpr_carveout_size(0, 0, 0x0b00_0000), (0, false));
        assert_eq!(
            calculate_wpr_carveout_size(0x8000_0000, 0, 0x0b00_0000),
            (0x0b00_0000, true)
        );
        assert_eq!(
            calculate_wpr_carveout_size(0, 2, 0x0b00_0000),
            (0x1600_0000, true)
        );
        assert_eq!(
            calculate_wpr_carveout_size(0x8000_0040, 0, 0),
            (0x0400_0000, true)
        );
    }

    #[test]
    fn riscv_bootstrap_sequences_match_tu102_and_gh100_blackwell() {
        extern crate std;
        use std::collections::BTreeMap;
        use std::vec::Vec;
        struct MockIo {
            regs: BTreeMap<u32, u32>,
            writes: Vec<(u32, u32)>,
        }
        impl crate::gpu::registers::RegisterIo for MockIo {
            fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
                Ok(self.regs.get(&offset).copied().unwrap_or(0))
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
                self.regs.insert(offset, value);
                self.writes.push((offset, value));
                Ok(())
            }
        }

        // GH100/GB100/GB202 BCR sequence (`_nv041222rm`)
        let mut io = MockIo {
            regs: BTreeMap::new(),
            writes: Vec::new(),
        };
        let args = GspRiscvBootstrapArgs {
            class: GspBootstrapClass::Gh100Blackwell,
            wpr_meta_dma: 0x0000_0001_2345_6000,
            libos_args_dma: 0,
            bootloader_dma: 0x0000_0002_0000_0000,
            bootloader_code_offset: 0x1000,
            bootloader_data_offset: 0x2000,
            bootloader_manifest_offset: 0x3000,
            os_version: 0x580,
            cc_scratch_val: 0xdead_beef,
        };
        bootstrap_riscv_os_early(&mut io, &args).unwrap();
        assert_eq!(io.regs[&riscv_reg::NV_PGSP_FALCON_MAILBOX0], 0x2345_6000);
        assert_eq!(io.regs[&riscv_reg::NV_PGSP_FALCON_MAILBOX1], 0x0000_0001);
        assert_eq!(io.regs[&riscv_reg::NV_PGSP_FALCON_SCRATCH], 0xdead_beef);
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCDATA_LO],
            0x0200_0020
        );
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCCODE_LO],
            0x0200_0010
        );
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_PKCPARAM_LO],
            0x0200_0030
        );
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_BCR_DMACFG],
            riscv_reg::BCR_DMACFG_VALUE
        );
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_BCR_CTRL],
            riscv_reg::BCR_CTRL_RISCV_BRFETCH
        );
        assert_eq!(
            io.regs[&riscv_reg::NV_PRISCV_RISCV_CPUCTL],
            riscv_reg::RISCV_CPUCTL_STARTCPU
        );

        // Poll in progress -> false, then MAILBOX0=0 + HWCFG2[13]=0 -> true (`_nv013979rm`)
        assert_eq!(
            poll_gh100_bcr_boot_done(&mut io, args.wpr_meta_dma),
            Ok(false)
        );
        io.regs.insert(riscv_reg::NV_PGSP_FALCON_MAILBOX0, 0);
        io.regs.insert(riscv_reg::NV_PGSP_FALCON_HWCFG2, 0);
        assert_eq!(
            poll_gh100_bcr_boot_done(&mut io, args.wpr_meta_dma),
            Ok(true)
        );
    }

    #[test]
    fn reset_gsp_falcon_matches_kflcn_reset_tu102() {
        extern crate std;
        use std::collections::BTreeMap;
        struct MockIo {
            regs: BTreeMap<u32, u32>,
            writes: std::vec::Vec<(u32, u32)>,
        }
        impl crate::gpu::registers::RegisterIo for MockIo {
            fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
                Ok(self.regs.get(&offset).copied().unwrap_or(0))
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
                self.regs.insert(offset, value);
                self.writes.push((offset, value));
                Ok(())
            }
        }

        // A scrubber that never finishes must fail: the caller frees device-visible buffers
        // only when this returns Ok.
        let mut stuck = MockIo {
            regs: BTreeMap::new(),
            writes: std::vec::Vec::new(),
        };
        stuck.regs.insert(riscv_reg::NV_PGSP_FALCON_ENGINE, 0x2);
        stuck.regs.insert(
            riscv_reg::NV_PGSP_FALCON_DMACTL,
            riscv_reg::FALCON_DMACTL_IMEM_SCRUBBING,
        );
        assert_eq!(reset_gsp_falcon(&mut stuck), Err(nv_rs_abi::NvStatus(0x65)));

        // RESET_READY then scrubbers done: exactly two `ENGINE.RESET` writes, assert then
        // release, with the other bits preserved.
        let mut io = MockIo {
            regs: BTreeMap::new(),
            writes: std::vec::Vec::new(),
        };
        io.regs.insert(
            riscv_reg::NV_PGSP_FALCON_HWCFG2,
            riscv_reg::FALCON_HWCFG2_RESET_READY,
        );
        io.regs.insert(riscv_reg::NV_PGSP_FALCON_ENGINE, 0x2);
        assert_eq!(reset_gsp_falcon(&mut io), Ok(()));
        assert_eq!(
            io.writes,
            std::vec::Vec::from([
                (riscv_reg::NV_PGSP_FALCON_ENGINE, 0x3),
                (riscv_reg::NV_PGSP_FALCON_ENGINE, 0x2),
            ])
        );
    }

    #[test]
    fn multi_gen_wpr_params_classes_scrubber_and_gh100_reset_match_580_rea() {
        use crate::gpu::chip_arch::{ArchFamily, BootId};
        let tu102 = BootId::from_pmc_boot(0x1620_00a1, 0x1620_0000)
            .profile()
            .unwrap();
        let ga100 = BootId::from_pmc_boot(0x1700_00a1, 0x1700_0000)
            .profile()
            .unwrap();
        let ga102 = BootId::from_pmc_boot(0x1720_00a1, 0x1720_0000)
            .profile()
            .unwrap();
        let ad102 = BootId::from_pmc_boot(0x1920_00a1, 0x1920_0000)
            .profile()
            .unwrap();
        let gh100 = BootId::from_pmc_boot(0x1800_00a1, 0x1800_0000)
            .profile()
            .unwrap();
        let gb100 = BootId::from_pmc_boot(0x1a00_00a1, 0x1a00_0000)
            .profile()
            .unwrap();
        let gb202 = BootId::from_pmc_boot(0x1b20_00a1, 0x1b20_0000)
            .profile()
            .unwrap();

        let p_tu = wpr_params_for_profile(&tu102, false);
        assert_eq!(
            (p_tu.heap_min_mb, p_tu.heap_max_mb, p_tu.heap_extra_bytes),
            (64, 256, 0)
        );
        assert!(p_tu.uses_legacy_hs_falcon && p_tu.has_tu102_debug_fuse);

        let p_ga100 = wpr_params_for_profile(&ga100, false);
        assert_eq!(p_ga100.frts_size, 0);
        assert_eq!(p_ga100.wpr2_size_cap, None);
        assert!(p_ga100.uses_legacy_hs_falcon);

        let p_ga102 = wpr_params_for_profile(&ga102, false);
        assert_eq!(
            (
                p_ga102.heap_min_mb,
                p_ga102.heap_max_mb,
                p_ga102.heap_extra_bytes
            ),
            (88, 280, 0x160_0000)
        );
        assert_eq!(p_ga102.frts_size, 0x10_0000);
        assert_eq!(p_ga102.wpr2_size_cap, Some(0x1000_0000));

        let p_ad = wpr_params_for_profile(&ad102, false);
        assert!(p_ad.needs_ad102_scrubber);

        assert_eq!(
            wpr_params_for_profile(&gh100, false).non_wpr_heap_size,
            0x20_0000
        );
        assert_eq!(
            wpr_params_for_profile(&gb100, false).non_wpr_heap_size,
            0x20_0000
        );
        assert_eq!(
            wpr_params_for_profile(&gb202, false).non_wpr_heap_size,
            0x23_0000
        );
        let p_gb202 = wpr_params_for_profile(&gb202, false);
        assert_eq!(p_gb202.frts_size, 0x10_0000);
        assert_eq!(p_gb202.pmu_reserved_size, 0x192_0000);
        // RTX 5070 (12 GiB): 22 + 14 + align(12 * 96 KiB, 1 MiB) + 96 MiB
        assert_eq!(
            calculate_wpr_heap_size(
                12 << 30,
                0,
                p_gb202.heap_min_mb,
                p_gb202.heap_max_mb,
                p_gb202.heap_max_mb,
                p_gb202.heap_extra_bytes,
                0
            ),
            134 << 20
        );

        assert_eq!(gsp_classes_for_profile(&tu102).unwrap().compute, 0xc5c0);
        assert_eq!(gsp_classes_for_profile(&ga100).unwrap().compute, 0xc6c0);
        assert_eq!(gsp_classes_for_profile(&ga102).unwrap().compute, 0xc7c0);
        assert_eq!(gsp_classes_for_profile(&ad102).unwrap().compute, 0xc9c0);
        assert_eq!(gsp_classes_for_profile(&gh100).unwrap().compute, 0xcbc0);
        assert_eq!(gsp_classes_for_profile(&gb202).unwrap().compute, 0xcec0);
        assert_eq!(gsp_classes_for_profile(&gb202).unwrap().gpfifo, 0xca6f);
        assert_eq!(gsp_classes_for_profile(&gb202).unwrap().copy_engine, 0xcab5);

        for fam in [
            ArchFamily::Turing,
            ArchFamily::Ampere,
            ArchFamily::Ada,
            ArchFamily::Hopper,
            ArchFamily::Blackwell1,
            ArchFamily::Blackwell2,
        ] {
            assert!(reset_gsp_falcon_applies_to(fam));
        }

        struct GhMock {
            engine: u32,
            scrub: u32,
            fuse: u32,
            mbox0: u32,
        }
        impl crate::gpu::registers::RegisterIo for GhMock {
            fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
                Ok(match offset {
                    riscv_reg::NV_PGSP_FALCON_HWCFG2 => riscv_reg::FALCON_HWCFG2_RESET_READY,
                    riscv_reg::NV_PGSP_FALCON_ENGINE => self.engine,
                    riscv_reg::NV_PGSP_FALCON_DMACTL => 0,
                    0x0011_80fc => self.scrub,
                    0x0002_174c => self.fuse,
                    riscv_reg::NV_PGSP_FALCON_MAILBOX0 => self.mbox0,
                    _ => 0,
                })
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), nv_rs_abi::NvStatus> {
                if offset == riscv_reg::NV_PGSP_FALCON_ENGINE {
                    // Assert (bit 0 = 1) -> RESET_STATUS[10:8] = 0; deassert (0) -> 2.
                    self.engine = if (value & 1) != 0 {
                        value & !(7 << 8)
                    } else {
                        (value & !(7 << 8)) | (2 << 8)
                    };
                } else if offset == riscv_reg::NV_PGSP_FALCON_MAILBOX0 {
                    self.mbox0 = value;
                }
                Ok(())
            }
        }
        let mut gh = GhMock {
            engine: 2 << 8,
            scrub: 0x5fff_ffff,
            fuse: 0,
            mbox0: GSP_CC_HANDSHAKE_READY,
        };
        assert_eq!(
            reset_gsp_falcon_for_family(&mut gh, ArchFamily::Hopper),
            Ok(())
        );
        assert_eq!(ad102_scrubber_needed(&mut gh), Ok(true));
        gh.scrub = 0x6000_0000;
        assert_eq!(ad102_scrubber_needed(&mut gh), Ok(false));
        assert_eq!(tu102_is_debug_mode(&mut gh), Ok(true));
        gh.fuse = 1;
        assert_eq!(tu102_is_debug_mode(&mut gh), Ok(false));
        assert_eq!(complete_cc_boot_handshake(&mut gh, 4), Ok(()));
        assert_eq!(gh.mbox0, GSP_CC_HANDSHAKE_ACK);
    }

    #[test]
    fn libos_log_ring_decode_and_format_match_nv042398_and_nv042399() {
        // 8-qword ring (put + 7 data slots = 64 bytes).
        let mut buf = [0u8; 64];
        let wr_q = |b: &mut [u8], idx: usize, v: u64| {
            b[idx * 8..idx * 8 + 8].copy_from_slice(&v.to_le_bytes());
        };
        // Record 0: 1 arg (0x1234), meta_offset=0x100, task=3, entry_qwords=3, ts=1000
        wr_q(&mut buf, 1, 0x1234);
        wr_q(&mut buf, 2, (3u64 << 56) | (3u64 << 48) | 0x100);
        wr_q(&mut buf, 3, 1000);
        // Record 1: 0 args, meta_offset=0x200, task=5, entry_qwords=2, ts=2000
        wr_q(&mut buf, 4, (5u64 << 56) | (2u64 << 48) | 0x200);
        wr_q(&mut buf, 5, 2000);
        wr_q(&mut buf, 0, 5); // put = 5 qwords

        let mut cursor = LibosLogCursor::new();
        let mut recs = [LibosLogRecord {
            timestamp: 0,
            meta_offset: 0,
            task_id: 0,
            arg_count: 0,
            args: [0; LIBOS_LOG_MAX_ARGS],
        }; 4];
        let n = cursor.drain(&buf, &mut recs);
        assert_eq!(n, 2);
        assert_eq!(recs[0].timestamp, 1000);
        assert_eq!(recs[0].task_id, 3);
        assert_eq!(recs[0].meta_offset, 0x100);
        assert_eq!(recs[0].arg_count, 1);
        assert_eq!(recs[0].args[0], 0x1234);
        assert_eq!(recs[1].timestamp, 2000);
        assert_eq!(recs[1].task_id, 5);
        assert_eq!(cursor.last_put, 5);

        let mut line = [0u8; 64];
        let len = format_libos_record(
            b"rc=%d addr=%p hex=0x%X",
            &[(-5i64) as u64, 0x1000, 0xab],
            &mut line,
        );
        assert_eq!(&line[..len], b"rc=-5 addr=0x1000 hex=0xAB");
    }
}

/// Exact 580.178.04 `nv_firmware_chip_family_t` enum from `common/inc/nv-firmware.h`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspFirmwareChipFamily {
    Null = 0,
    Tu10x = 1,
    Tu11x = 2,
    Ga100 = 3,
    Ga10x = 4,
    Ad10x = 5,
    Gh100 = 6,
    Gb10x = 8,
    Gb20x = 9,
    Gb10y = 11,
    Gb20y = 12,
}

/// Hardware boot mechanism used by a GSP-RM chip family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspBootMode {
    /// VBIOS PROM FWSEC-FRTS + SEC2 Booter Load + RISC-V bootloader (Turing, Ampere, Ada).
    FwsecBooter,
    /// Direct RISC-V FMC BootROM handshake (Hopper, Blackwell).
    Fmc,
}

impl GspFirmwareChipFamily {
    /// Returns the hardware boot mechanism for this GSP-RM family, or `None` for `Null`.
    pub const fn boot_mode(self) -> Option<GspBootMode> {
        match self {
            Self::Null => None,
            Self::Tu10x | Self::Tu11x | Self::Ga100 | Self::Ga10x | Self::Ad10x => {
                Some(GspBootMode::FwsecBooter)
            }
            Self::Gh100 | Self::Gb10x | Self::Gb20x | Self::Gb10y | Self::Gb20y => {
                Some(GspBootMode::Fmc)
            }
        }
    }

    /// Resolves the 580.178.04 `nv_firmware_chip_family_t` from a decoded [`super::chip_arch::BootId`].
    pub const fn from_boot_id(boot: &super::chip_arch::BootId) -> Self {
        use super::chip_arch::ArchFamily;
        let Some(family) = boot.arch_family() else {
            return Self::Null;
        };
        match (family, boot.implementation) {
            (ArchFamily::Turing, 7 | 8) => Self::Tu11x,
            (ArchFamily::Turing, _) => Self::Tu10x,
            (ArchFamily::Ampere, 0) => Self::Ga100,
            (ArchFamily::Ampere, _) => Self::Ga10x,
            (ArchFamily::Ada, _) => Self::Ad10x,
            (ArchFamily::Hopper, _) => Self::Gh100,
            (ArchFamily::Blackwell1, 0xb) => Self::Gb10y,
            (ArchFamily::Blackwell1, _) => Self::Gb10x,
            (ArchFamily::Blackwell2, 0xb) => Self::Gb20y,
            (ArchFamily::Blackwell2 | ArchFamily::Rubin, _) => Self::Gb20x,
            _ => Self::Null,
        }
    }

    /// Matches `nv_firmware_chip_family_to_string()` in 580.178.04 `nv-firmware.h`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Null => "",
            Self::Tu10x => "tu10x",
            Self::Tu11x => "tu11x",
            Self::Ga100 => "ga100",
            Self::Ga10x => "ga10x",
            Self::Ad10x => "ad10x",
            Self::Gh100 => "gh100",
            Self::Gb10x => "gb10x",
            Self::Gb20x => "gb20x",
            Self::Gb10y => "gb10y",
            Self::Gb20y => "gb20y",
        }
    }

    /// Matches `nv_firmware_for_chip_family(NV_FIRMWARE_TYPE_GSP, ...)` in 580.178.04 `nv-firmware.h`.
    pub const fn gsp_firmware_name(self) -> &'static str {
        use super::gsp_image::FirmwareContainer;
        match FirmwareContainer::for_family(self) {
            None => "",
            Some(FirmwareContainer::Tu10x) => "gsp_tu10x",
            Some(FirmwareContainer::Ga10x) => "gsp_ga10x",
        }
    }
}

/// BAR0 registers used by the GSP-RM bootstrap (`kgspBootstrap_HAL`, dispatching to
/// `kgspBootstrap_TU102` / `kgspBootstrap_GH100`) across Turing (`TU10x`), Ampere
/// (`GA100`/`GA10x`), Ada (`AD10x`), Hopper (`GH100`), and Blackwell (`GB10x`/`GB20x`),
/// verified in `_nv041407rm`, `_nv041420rm`, `_nv041253rm`, `_nv041223rm`, `_nv041222rm`,
/// and `_nv013979rm` `[A]`.
pub mod riscv_reg {
    pub const NV_PGSP_FALCON_MAILBOX0: u32 = 0x0011_0040;
    pub const NV_PGSP_FALCON_MAILBOX1: u32 = 0x0011_0044;
    pub const NV_PGSP_FALCON_OS: u32 = 0x0011_0080;
    pub const NV_PGSP_FALCON_HWCFG2: u32 = 0x0011_00f4;
    pub const NV_PGSP_FALCON_ENGINE: u32 = 0x0011_03c0;
    pub const NV_PGSP_FALCON_SCRATCH: u32 = 0x0011_0804;

    /// GSP RISC-V Boot-from-ROM (BCR) & CPUCTL registers (`0x111000` base, `_nv041222rm` `[A]`).
    pub const NV_PRISCV_RISCV_CPUCTL: u32 = 0x0011_1388;
    pub const NV_PRISCV_RISCV_BCR_CTRL: u32 = 0x0011_1668;
    pub const NV_PRISCV_RISCV_BCR_DMACFG: u32 = 0x0011_166c;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_PKCPARAM_LO: u32 = 0x0011_1670;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_PKCPARAM_HI: u32 = 0x0011_1674;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_FMCDATA_LO: u32 = 0x0011_1678;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_FMCDATA_HI: u32 = 0x0011_167c;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_FMCCODE_LO: u32 = 0x0011_1680;
    pub const NV_PRISCV_RISCV_BCR_DMAADDR_FMCCODE_HI: u32 = 0x0011_1684;

    /// `NV_PRISCV_RISCV_BCR_DMACFG` value written by `_nv041222rm` (LOCK=1, TARGET=COH_SYS/FB).
    pub const BCR_DMACFG_VALUE: u32 = 0x8000_0001;
    /// `NV_PRISCV_RISCV_BCR_CTRL` value (VALID=1, CORE_SELECT=RISCV, BRFETCH=1).
    pub const BCR_CTRL_RISCV_BRFETCH: u32 = 0x0000_0111;
    /// `NV_PRISCV_RISCV_CPUCTL` start bit (`STARTCPU=1`).
    pub const RISCV_CPUCTL_STARTCPU: u32 = 0x0000_0001;
    pub const NV_PGSP_FALCON_DMACTL: u32 = 0x0011_010c;

    /// `NV_PGSP_FALCON_HWCFG2` bit 13: `RISCV_BR_PRIV_LOCKDOWN`, which `_nv013979rm` tests
    /// to decide the BCR boot finished. Published `dev_falcon_v4.h` puts `MEM_SCRUBBING` at
    /// 12:12, so this bit is *not* a scrub status; the reset path polls `DMACTL` for that.
    pub const FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN: u32 = 1 << 13;
    /// `NV_PGSP_FALCON_HWCFG2` bit 31: `RESET_READY`, the pre-reset handshake.
    pub const FALCON_HWCFG2_RESET_READY: u32 = 1 << 31;
    /// `NV_PGSP_FALCON_DMACTL` bit 1: DMEM scrubbing still running while set.
    pub const FALCON_DMACTL_DMEM_SCRUBBING: u32 = 1 << 1;
    /// `NV_PGSP_FALCON_DMACTL` bit 2: IMEM scrubbing still running while set.
    pub const FALCON_DMACTL_IMEM_SCRUBBING: u32 = 1 << 2;

    /// WPR2 & FRTS verification registers (`_nv041253rm` `[A]`).
    pub const NV_PBUS_VBIOS_SCRATCH_FRTS_ERR: u32 = 0x0000_1438;
    pub const NV_PBUS_VBIOS_SCRATCH_FRTS_STATUS: u32 = 0x0000_1454;
    pub const NV_PFB_PRI_MMU_WPR2_ADDR_LO: u32 = 0x001f_a824;
    pub const NV_PFB_PRI_MMU_WPR2_ADDR_HI: u32 = 0x001f_a828;
    pub const NV_PSEC_FALCON_OS_STATUS: u32 = 0x0011_80fc;
    pub const NV_PSEC_FALCON_WPR2_READY: u32 = 0x0011_8128;
    pub const NV_PSEC_FALCON_FRTS_STATUS: u32 = 0x0011_8234;
}

/// Architecture-specific GSP-RM RISC-V bootstrap path (`_nv041397rm`/`_nv041223rm` vs `_nv041396rm`/`_nv041222rm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GspBootstrapClass {
    /// Turing (`TU10x`/`TU11x`) and Ampere `GA100` (SEC2 Booter Load + FRTS + Falcon MAILBOX0/1).
    Tu10xGa100,
    /// Ampere `GA10x` and Ada `AD10x` (SEC2 HS Booter Load + FRTS/WPR2 + Falcon MAILBOX0/1).
    Ga10xAd10x,
    /// Hopper (`GH100`) and Blackwell (`GB10x`/`GB20x`) (FSP/BCR RISC-V Boot-from-ROM).
    Gh100Blackwell,
}

impl GspBootstrapClass {
    pub const fn from_fw_family(family: GspFirmwareChipFamily) -> Option<Self> {
        match family {
            GspFirmwareChipFamily::Tu10x
            | GspFirmwareChipFamily::Tu11x
            | GspFirmwareChipFamily::Ga100 => Some(Self::Tu10xGa100),
            GspFirmwareChipFamily::Ga10x | GspFirmwareChipFamily::Ad10x => Some(Self::Ga10xAd10x),
            GspFirmwareChipFamily::Gh100
            | GspFirmwareChipFamily::Gb10x
            | GspFirmwareChipFamily::Gb20x
            | GspFirmwareChipFamily::Gb10y
            | GspFirmwareChipFamily::Gb20y => Some(Self::Gh100Blackwell),
            GspFirmwareChipFamily::Null => None,
        }
    }
}

/// Inputs for `bootstrap_riscv_os_early` matching `_nv041223rm` (TU10x/GA10x/AD10x)
/// and `_nv041222rm` (GH100/GB10x/GB20x).
#[derive(Clone, Copy, Debug)]
pub struct GspRiscvBootstrapArgs {
    pub class: GspBootstrapClass,
    pub wpr_meta_dma: u64,
    pub libos_args_dma: u64,
    pub bootloader_dma: u64,
    pub bootloader_code_offset: u32,
    pub bootloader_data_offset: u32,
    pub bootloader_manifest_offset: u32,
    pub os_version: u32,
    pub cc_scratch_val: u32,
}

/// Upper bound on the pre-reset handshake poll: `PRE_RESET_TIMEOUT_US` in
/// `kernel_falcon_ga102.c`. Each iteration is one MMIO read of `HWCFG2`.
const GSP_PRE_RESET_POLL_ITERS: u32 = 150;
/// `FLCN_RESET_PROPAGATION_DELAY_COUNT` (`falcon_common.h`): read cycles the reset signal
/// needs to propagate after each `ENGINE.RESET` write.
const GSP_RESET_PROPAGATION_DELAY_READS: u32 = 10;
/// Upper bound on the post-reset scrubber poll, matching the boot/RPC poll budget used by
/// this driver.
const GSP_RESET_SCRUB_POLL_ITERS: u32 = 100_000;
/// `NV_ERR_TIMEOUT`.
const NV_ERR_TIMEOUT: nv_rs_abi::NvStatus = nv_rs_abi::NvStatus(0x65);

/// Whether [`reset_gsp_falcon_for_family`] implements the reference reset sequence for `family`.
pub const fn reset_gsp_falcon_applies_to(family: super::chip_arch::ArchFamily) -> bool {
    matches!(
        family,
        super::chip_arch::ArchFamily::Turing
            | super::chip_arch::ArchFamily::Ampere
            | super::chip_arch::ArchFamily::Ada
            | super::chip_arch::ArchFamily::Hopper
            | super::chip_arch::ArchFamily::Blackwell1
            | super::chip_arch::ArchFamily::Blackwell2
            | super::chip_arch::ArchFamily::Rubin
    )
}

/// Family-dispatched GSP Falcon/RISC-V reset:
/// - Turing/Ampere/Ada: `_nv041420rm` (`kgspResetHw_TU102`)
/// - Hopper/Blackwell/Rubin: `_nv041419rm` / `_nv041418rm` (`kgspResetHw_GH100` / `GB100`),
///   polling `NV_PGSP_FALCON_ENGINE[10:8]` (`0x1103c0`) for ASSERTED (`0`) then DEASSERTED (`2`).
pub fn reset_gsp_falcon_for_family(
    io: &mut impl super::registers::RegisterIo,
    family: super::chip_arch::ArchFamily,
) -> Result<(), nv_rs_abi::NvStatus> {
    use super::chip_arch::ArchFamily;
    match family {
        ArchFamily::Turing | ArchFamily::Ampere | ArchFamily::Ada => reset_gsp_falcon(io),
        ArchFamily::Hopper
        | ArchFamily::Blackwell1
        | ArchFamily::Blackwell2
        | ArchFamily::Rubin => reset_gsp_falcon_gh100(io),
        _ => Err(nv_rs_abi::NvStatus::NOT_SUPPORTED),
    }
}

/// `kgspResetHw_GH100` / `kgspResetHw_GB100` (`_nv041419rm` / `_nv041418rm` `[A]`):
/// asserts `NV_PGSP_FALCON_ENGINE[0]`, polls `RESET_STATUS[10:8] == 0` (ASSERTED),
/// deasserts bit 0, polls `RESET_STATUS[10:8] == 2` (DEASSERTED), then drains DMACTL scrubbers.
pub fn reset_gsp_falcon_gh100(
    io: &mut impl super::registers::RegisterIo,
) -> Result<(), nv_rs_abi::NvStatus> {
    for _ in 0..GSP_PRE_RESET_POLL_ITERS {
        let hwcfg2 = io.read32(riscv_reg::NV_PGSP_FALCON_HWCFG2)?;
        if hwcfg2 == u32::MAX || (hwcfg2 & riscv_reg::FALCON_HWCFG2_RESET_READY) != 0 {
            break;
        }
    }
    let v = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
    io.write32(riscv_reg::NV_PGSP_FALCON_ENGINE, v | 1)?;
    let mut asserted = false;
    for _ in 0..GSP_RESET_SCRUB_POLL_ITERS {
        let cur = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
        if cur == u32::MAX {
            return Err(NV_ERR_TIMEOUT);
        }
        if ((cur >> 8) & 7) == 0 {
            asserted = true;
            break;
        }
    }
    if !asserted {
        return Err(NV_ERR_TIMEOUT);
    }
    let v2 = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
    io.write32(riscv_reg::NV_PGSP_FALCON_ENGINE, v2 & !1)?;
    let mut deasserted = false;
    for _ in 0..GSP_RESET_SCRUB_POLL_ITERS {
        let cur = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
        if cur == u32::MAX {
            return Err(NV_ERR_TIMEOUT);
        }
        if ((cur >> 8) & 7) == 2 {
            deasserted = true;
            break;
        }
    }
    if !deasserted {
        return Err(NV_ERR_TIMEOUT);
    }
    for _ in 0..GSP_RESET_SCRUB_POLL_ITERS {
        let dmactl = io.read32(riscv_reg::NV_PGSP_FALCON_DMACTL)?;
        if dmactl == u32::MAX {
            break;
        }
        let scrubbing =
            riscv_reg::FALCON_DMACTL_DMEM_SCRUBBING | riscv_reg::FALCON_DMACTL_IMEM_SCRUBBING;
        if dmactl & scrubbing == 0 {
            return Ok(());
        }
    }
    Err(NV_ERR_TIMEOUT)
}

/// `_nv041258rm` (`kgspExecuteScrubberIfNeeded_AD102`): returns `true` when Ada memory
/// scrubbing is required (`NV_PFB_PRI_MMU_WPR_SCRUB_STATE` `0x1180fc < 0x6000_0000`).
pub fn ad102_scrubber_needed(
    io: &mut impl super::registers::RegisterIo,
) -> Result<bool, nv_rs_abi::NvStatus> {
    const NV_AD102_SCRUB_STATE_REG: u32 = 0x0011_80fc;
    const NV_AD102_SCRUB_DONE_MIN: u32 = 0x6000_0000;
    Ok(io.read32(NV_AD102_SCRUB_STATE_REG)? < NV_AD102_SCRUB_DONE_MIN)
}

/// `_nv041374rm` (`kgspIsDebugModeEnabled_TU102`): reads fuse `0x2174c` bit 0 (`~reg & 1`).
pub fn tu102_is_debug_mode(
    io: &mut impl super::registers::RegisterIo,
) -> Result<bool, nv_rs_abi::NvStatus> {
    const NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS: u32 = 0x0002_174c;
    Ok((io.read32(NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS)? & 1) == 0)
}

/// Hopper/Blackwell Confidential Compute SPDM boot mailbox handshake (`_nv041222rm` `[A]`):
/// waits for `MAILBOX0 == 0x59d3_b007` and acknowledges with `0x59d3_5ded`.
pub const GSP_CC_HANDSHAKE_READY: u32 = 0x59d3_b007;
pub const GSP_CC_HANDSHAKE_ACK: u32 = 0x59d3_5ded;

pub fn complete_cc_boot_handshake(
    io: &mut impl super::registers::RegisterIo,
    max_polls: u32,
) -> Result<(), nv_rs_abi::NvStatus> {
    for _ in 0..max_polls.max(1) {
        let m0 = io.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX0)?;
        if m0 == GSP_CC_HANDSHAKE_READY {
            io.write32(riscv_reg::NV_PGSP_FALCON_MAILBOX0, GSP_CC_HANDSHAKE_ACK)?;
            return Ok(());
        }
        if m0 == u32::MAX {
            break;
        }
    }
    Err(NV_ERR_TIMEOUT)
}

/// Resets and quiesces the GSP Falcon/RISC-V engine exactly as `kflcnReset_TU102` does —
/// the primitive `kgspTeardown_TU102` reaches through `kflcnReset_HAL`, and the reason the
/// reference can hand these buffers back to the allocator afterwards:
///
/// 1. `kflcnPreResetWait_GA102`: poll `HWCFG2[31]` (`RESET_READY`) for up to
///    `PRE_RESET_TIMEOUT_US` (150 us) before asserting reset. The reference keeps going
///    even when the bit never sets (bug 3419321), so a timeout here is not an error.
/// 2. `kgspResetHw_TU102`: `ENGINE[0] = 1`, `FLCN_RESET_PROPAGATION_DELAY_COUNT` (10) read
///    cycles, `ENGINE[0] = 0`, 10 more read cycles.
/// 3. `kflcnWaitForResetToFinish_TU102`: poll `DMACTL[2:1]` until the IMEM and DMEM scrubbers
///    both report done, returning `NV_ERR_TIMEOUT` otherwise. This is what proves the core
///    is no longer issuing memory traffic, so a caller may free device-visible buffers only
///    after this returns `Ok`.
///
/// `kflcnReset_TU102` finishes by writing `NV_PFALCON_FALCON_RM` (`0x110084`) with `chipId0`.
/// That register is consumed by the FWSEC-SB and Booter Unload ucodes that follow teardown,
/// which this driver does not execute, so it is deliberately not written here.
pub fn reset_gsp_falcon(
    io: &mut impl super::registers::RegisterIo,
) -> Result<(), nv_rs_abi::NvStatus> {
    for _ in 0..GSP_PRE_RESET_POLL_ITERS {
        if io.read32(riscv_reg::NV_PGSP_FALCON_HWCFG2)? & riscv_reg::FALCON_HWCFG2_RESET_READY != 0
        {
            break;
        }
    }

    let v = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
    io.write32(riscv_reg::NV_PGSP_FALCON_ENGINE, v | 1)?;
    for _ in 0..GSP_RESET_PROPAGATION_DELAY_READS {
        let _ = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
    }
    let v2 = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
    io.write32(riscv_reg::NV_PGSP_FALCON_ENGINE, v2 & !1)?;
    for _ in 0..GSP_RESET_PROPAGATION_DELAY_READS {
        let _ = io.read32(riscv_reg::NV_PGSP_FALCON_ENGINE)?;
    }

    for _ in 0..GSP_RESET_SCRUB_POLL_ITERS {
        let dmactl = io.read32(riscv_reg::NV_PGSP_FALCON_DMACTL)?;
        // A card that has fallen off the bus reads all ones; stop instead of spinning the
        // full poll budget on a register that cannot change.
        if dmactl == u32::MAX {
            break;
        }
        let scrubbing =
            riscv_reg::FALCON_DMACTL_DMEM_SCRUBBING | riscv_reg::FALCON_DMACTL_IMEM_SCRUBBING;
        if dmactl & scrubbing == 0 {
            return Ok(());
        }
    }
    Err(NV_ERR_TIMEOUT)
}

/// Programs `NV_PGSP_FALCON_MAILBOX0/1` (`0x110040`/`0x110044`) with the 64-bit DMA address
/// of `LibosMemoryRegionInitArgument[]`, matching `_nv041407rm` (`[A]`).
pub fn program_libos_boot_args_addr(
    io: &mut impl super::registers::RegisterIo,
    libos_args_dma: u64,
) -> Result<(), nv_rs_abi::NvStatus> {
    io.write32(riscv_reg::NV_PGSP_FALCON_MAILBOX0, libos_args_dma as u32)?;
    io.write32(
        riscv_reg::NV_PGSP_FALCON_MAILBOX1,
        (libos_args_dma >> 32) as u32,
    )?;
    Ok(())
}

/// Verifies FRTS / WPR2 completion registers matching `_nv041253rm` (`kgspExecuteFwsec` `[A]`).
pub fn verify_frts_wpr2(
    io: &mut impl super::registers::RegisterIo,
    expected_frts_offset: u64,
    is_frts_cmd: bool,
) -> Result<(), nv_rs_abi::NvStatus> {
    if is_frts_cmd {
        let scratch = io.read32(riscv_reg::NV_PBUS_VBIOS_SCRATCH_FRTS_ERR)?;
        if (scratch >> 16) != 0 {
            return Err(nv_rs_abi::NvStatus(0xffff));
        }
        let wpr2_hi = io.read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_HI)?;
        if (wpr2_hi >> 4) == 0 {
            return Err(nv_rs_abi::NvStatus(0xffff));
        }
        let wpr2_lo = io.read32(riscv_reg::NV_PFB_PRI_MMU_WPR2_ADDR_LO)?;
        if (wpr2_lo >> 4) != (expected_frts_offset >> 12) as u32 {
            return Err(nv_rs_abi::NvStatus(0xffff));
        }
        Ok(())
    } else {
        let ready = io.read32(riscv_reg::NV_PSEC_FALCON_WPR2_READY)?;
        if (ready & 1) == 0 {
            return Err(nv_rs_abi::NvStatus(0xffff));
        }
        let st = io.read32(riscv_reg::NV_PSEC_FALCON_FRTS_STATUS)? as u8;
        if st != 0xff {
            return Err(nv_rs_abi::NvStatus(0xffff));
        }
        let vbios_st = io.read32(riscv_reg::NV_PBUS_VBIOS_SCRATCH_FRTS_STATUS)? as u16;
        if vbios_st != 0 {
            return Err(nv_rs_abi::NvStatus(0xffff));
        }
        Ok(())
    }
}

/// Checks Hopper/Blackwell RISC-V BCR boot completion matching `_nv013979rm` `[A]`.
///
/// Returns `Ok(true)` when `MAILBOX0 == 0` and `HWCFG2[13] == 0` (boot succeeded),
/// `Ok(false)` when `MAILBOX0/1` still hold `wpr_meta_dma` (in progress),
/// or `Err(NvStatus(0x55))` when `MAILBOX0` holds a non-zero error code.
pub fn poll_gh100_bcr_boot_done(
    io: &mut impl super::registers::RegisterIo,
    wpr_meta_dma: u64,
) -> Result<bool, nv_rs_abi::NvStatus> {
    let mb0 = io.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX0)?;
    if mb0 == 0 {
        let hwcfg2 = io.read32(riscv_reg::NV_PGSP_FALCON_HWCFG2)?;
        return Ok((hwcfg2 & riscv_reg::FALCON_HWCFG2_RISCV_BR_PRIV_LOCKDOWN) == 0);
    }
    if mb0 == (wpr_meta_dma as u32) {
        let mb1 = io.read32(riscv_reg::NV_PGSP_FALCON_MAILBOX1)?;
        if mb1 == ((wpr_meta_dma >> 32) as u32) {
            return Ok(false);
        }
    }
    let _ = io.read32(riscv_reg::NV_PGSP_FALCON_HWCFG2)?;
    Err(nv_rs_abi::NvStatus(0x55))
}

/// Executes the architecture-exact RISC-V early bootstrap register sequence:
/// - `Tu10xGa100` / `Ga10xAd10x`: programs `NV_PGSP_FALCON_MAILBOX0/1` (`_nv041407rm`) and
///   `NV_PGSP_FALCON_OS` (`_nv041223rm`).
/// - `Gh100Blackwell`: programs `NV_PGSP_FALCON_MAILBOX0/1`, `NV_PGSP_FALCON_SCRATCH` (`0x110804`),
///   all 6 `NV_PRISCV_RISCV_BCR_DMAADDR_*` registers (`>> 8` / `>> 40`), `BCR_DMACFG` (`0x80000001`),
///   `BCR_CTRL` (`0x111`), and `RISCV_CPUCTL` (`1`), matching `_nv041222rm` `[A]`.
pub fn bootstrap_riscv_os_early(
    io: &mut impl super::registers::RegisterIo,
    args: &GspRiscvBootstrapArgs,
) -> Result<(), nv_rs_abi::NvStatus> {
    match args.class {
        GspBootstrapClass::Tu10xGa100 | GspBootstrapClass::Ga10xAd10x => {
            program_libos_boot_args_addr(io, args.libos_args_dma)?;
            io.write32(riscv_reg::NV_PGSP_FALCON_OS, args.os_version)?;
            Ok(())
        }
        GspBootstrapClass::Gh100Blackwell => {
            io.write32(riscv_reg::NV_PGSP_FALCON_MAILBOX0, args.wpr_meta_dma as u32)?;
            io.write32(
                riscv_reg::NV_PGSP_FALCON_MAILBOX1,
                (args.wpr_meta_dma >> 32) as u32,
            )?;
            io.write32(riscv_reg::NV_PGSP_FALCON_SCRATCH, args.cc_scratch_val)?;

            let fmc_data = args
                .bootloader_dma
                .wrapping_add(u64::from(args.bootloader_data_offset));
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCDATA_LO,
                (fmc_data >> 8) as u32,
            )?;
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCDATA_HI,
                (fmc_data >> 40) as u32,
            )?;

            let fmc_code = args
                .bootloader_dma
                .wrapping_add(u64::from(args.bootloader_code_offset));
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCCODE_LO,
                (fmc_code >> 8) as u32,
            )?;
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_FMCCODE_HI,
                (fmc_code >> 40) as u32,
            )?;

            let pkc_param = args
                .bootloader_dma
                .wrapping_add(u64::from(args.bootloader_manifest_offset));
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_PKCPARAM_LO,
                (pkc_param >> 8) as u32,
            )?;
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMAADDR_PKCPARAM_HI,
                (pkc_param >> 40) as u32,
            )?;

            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_DMACFG,
                riscv_reg::BCR_DMACFG_VALUE,
            )?;
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_BCR_CTRL,
                riscv_reg::BCR_CTRL_RISCV_BRFETCH,
            )?;
            io.write32(
                riscv_reg::NV_PRISCV_RISCV_CPUCTL,
                riscv_reg::RISCV_CPUCTL_STARTCPU,
            )?;
            Ok(())
        }
    }
}

/// Maximum argument count in one `LIBOS_LOG` record (`0x14` = 20 args, `_nv042398rm`/`_nv042399rm` `[A]`).
pub const LIBOS_LOG_MAX_ARGS: usize = 20;

/// One decoded `LIBOS_LOG` ring record matching `_nv042398rm` / `_nv042399rm` `[A]`.
///
/// Ring buffer layout:
/// - `+0x00`: `put: u64` (monotonic qword write counter)
/// - `+0x08..`: circular `data: [u64; capacity]` where `capacity = (buf_bytes >> 3) - 1`
/// - Each record ends at `(cursor - 1) % capacity` with `timestamp: u64`, preceded by
///   `meta_word: u64` (`[63:56] = task_id`, `[55:48] = entry_qwords` in `2..=22`,
///   `[47:0] = meta_offset`), preceded by `arg_count = entry_qwords - 2` `u64` arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibosLogRecord {
    pub timestamp: u64,
    pub meta_offset: u64,
    pub task_id: u8,
    pub arg_count: u8,
    pub args: [u64; LIBOS_LOG_MAX_ARGS],
}

/// Zero-allocation reader over a `LIBOS_LOG` DMA ring buffer (`LOGINIT` / `LOGINTR` / `LOGRM` / `LOGKRNL`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LibosLogCursor {
    pub last_put: u64,
    pub lost_qwords: u64,
}

impl LibosLogCursor {
    pub const fn new() -> Self {
        Self {
            last_put: 0,
            lost_qwords: 0,
        }
    }

    fn rd_qword(buf: &[u8], qidx: usize) -> u64 {
        crate::le::idx::u64(buf, qidx * 8)
    }

    /// Reads the monotonic `put` qword pointer at `+0x00` of a `LIBOS_LOG` buffer.
    pub fn read_put(buf: &[u8]) -> Option<u64> {
        if buf.len() < 16 {
            return None;
        }
        Some(Self::rd_qword(buf, 0))
    }

    /// Drains new records between `self.last_put` and `put` (walking backwards from `put` exactly
    /// like `_nv042398rm`, then reversing into chronological order into `out`), updating `self.last_put`.
    pub fn drain(&mut self, buf: &[u8], out: &mut [LibosLogRecord]) -> usize {
        if buf.len() < 24 || out.is_empty() {
            return 0;
        }
        let capacity = ((buf.len() >> 3) - 1) as u64;
        let put = Self::rd_qword(buf, 0);
        if put <= self.last_put {
            return 0;
        }
        let mut floor = self.last_put;
        if floor + capacity < put {
            let new_floor = put - capacity;
            self.lost_qwords = self.lost_qwords.saturating_add(new_floor - floor);
            floor = new_floor;
        }
        let mut cursor = put;
        let mut count = 0usize;
        while cursor >= floor + 2 && count < out.len() {
            let ts = Self::rd_qword(buf, 1 + ((cursor - 1) % capacity) as usize);
            let meta = Self::rd_qword(buf, 1 + ((cursor - 2) % capacity) as usize);
            let entry_qwords = (meta >> 48) & 0xff;
            if !(2..=22).contains(&entry_qwords) || cursor < floor + entry_qwords {
                break;
            }
            let arg_count = (entry_qwords - 2) as usize;
            let base = cursor - entry_qwords;
            let mut args = [0u64; LIBOS_LOG_MAX_ARGS];
            for (i, slot) in args.iter_mut().take(arg_count).enumerate() {
                *slot = Self::rd_qword(buf, 1 + ((base + i as u64) % capacity) as usize);
            }
            out[count] = LibosLogRecord {
                timestamp: ts,
                meta_offset: meta & 0x0000_ffff_ffff_ffff,
                task_id: (meta >> 56) as u8,
                arg_count: arg_count as u8,
                args,
            };
            count += 1;
            cursor = base;
        }
        // Reverse into chronological order (oldest first).
        let mut lo = 0usize;
        let mut hi = count;
        while lo + 1 < hi {
            hi -= 1;
            out.swap(lo, hi);
            lo += 1;
        }
        self.last_put = put;
        count
    }
}

impl Default for LibosLogCursor {
    fn default() -> Self {
        Self::new()
    }
}

/// Formats a `LIBOS_LOG` `printf`-style format string (`%d`, `%i`, `%u`, `%x`, `%X`, `%p`, `%%`,
/// with optional `l`/`ll` length modifiers) with `args` into `out` (`no_std`, zero-alloc,
/// matching `_nv042399rm`). Returns the number of bytes written.
pub fn format_libos_record(fmt: &[u8], args: &[u64], out: &mut [u8]) -> usize {
    let mut w = 0usize;
    let mut i = 0usize;
    let mut arg_idx = 0usize;
    let push_byte = |buf: &mut [u8], pos: &mut usize, b: u8| {
        if *pos < buf.len() {
            buf[*pos] = b;
            *pos += 1;
        }
    };
    while i < fmt.len() && fmt[i] != 0 {
        if fmt[i] != b'%' {
            push_byte(out, &mut w, fmt[i]);
            i += 1;
            continue;
        }
        i += 1;
        if i >= fmt.len() || fmt[i] == 0 {
            break;
        }
        if fmt[i] == b'%' {
            push_byte(out, &mut w, b'%');
            i += 1;
            continue;
        }
        // Skip flags, width, precision, and length modifiers (0-9, ., #, -, +, l, z).
        while i < fmt.len()
            && matches!(
                fmt[i],
                b'0'..=b'9' | b'.' | b'#' | b'-' | b'+' | b' ' | b'l' | b'z' | b'h'
            )
        {
            i += 1;
        }
        if i >= fmt.len() || fmt[i] == 0 {
            break;
        }
        let spec = fmt[i];
        i += 1;
        let val = if arg_idx < args.len() {
            let v = args[arg_idx];
            arg_idx += 1;
            v
        } else {
            0
        };
        let mut tmp = [0u8; 24];
        let mut n = 0usize;
        match spec {
            b'd' | b'i' => {
                let s = val as i64;
                let mut u = if s < 0 {
                    push_byte(out, &mut w, b'-');
                    s.wrapping_neg() as u64
                } else {
                    s as u64
                };
                if u == 0 {
                    tmp[0] = b'0';
                    n = 1;
                } else {
                    while u != 0 {
                        tmp[n] = b'0' + (u % 10) as u8;
                        u /= 10;
                        n += 1;
                    }
                }
                while n > 0 {
                    n -= 1;
                    push_byte(out, &mut w, tmp[n]);
                }
            }
            b'u' => {
                let mut u = val;
                if u == 0 {
                    tmp[0] = b'0';
                    n = 1;
                } else {
                    while u != 0 {
                        tmp[n] = b'0' + (u % 10) as u8;
                        u /= 10;
                        n += 1;
                    }
                }
                while n > 0 {
                    n -= 1;
                    push_byte(out, &mut w, tmp[n]);
                }
            }
            b'x' | b'X' | b'p' => {
                if spec == b'p' {
                    push_byte(out, &mut w, b'0');
                    push_byte(out, &mut w, b'x');
                }
                let upper = spec == b'X';
                let mut u = val;
                if u == 0 {
                    tmp[0] = b'0';
                    n = 1;
                } else {
                    while u != 0 {
                        let d = (u & 0xf) as u8;
                        tmp[n] = if d < 10 {
                            b'0' + d
                        } else if upper {
                            b'A' + (d - 10)
                        } else {
                            b'a' + (d - 10)
                        };
                        u >>= 4;
                        n += 1;
                    }
                }
                while n > 0 {
                    n -= 1;
                    push_byte(out, &mut w, tmp[n]);
                }
            }
            b'c' => push_byte(out, &mut w, val as u8),
            _ => {
                push_byte(out, &mut w, b'%');
                push_byte(out, &mut w, spec);
            }
        }
    }
    w
}

/// GSP Suspend/Resume (`SR`) metadata (`GspFwSRMeta`, REA `_nv041438rm` `param_3 == 1` and
/// `_nv041223rm`). Preserves WPR2 state across S3/RTD3 suspend/resume so Booter Reload
/// restores the existing WPR2 image instead of cold-booting GSP-RM.
pub const GSP_FW_SR_META_MAGIC: u64 = 0x8a3b_b9e6_c6c3_9d93;
pub const GSP_FW_SR_META_REVISION: u64 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspSrMeta {
    pub magic: u64,
    pub revision: u64,
    pub sysmem_addr_of_suspend_resume_data: u64,
    pub size_of_suspend_resume_data: u64,
    pub hmac: [u32; 8],
    pub flags: u32,
    pub is_suspend_resume: bool,
}

impl GspSrMeta {
    /// Builds a `GspFwSRMeta` record for S3/RTD3 suspend/resume (`_nv041438rm`).
    pub const fn new(sr_data_dma: u64, sr_data_bytes: u64) -> Self {
        Self {
            magic: GSP_FW_SR_META_MAGIC,
            revision: GSP_FW_SR_META_REVISION,
            sysmem_addr_of_suspend_resume_data: sr_data_dma,
            size_of_suspend_resume_data: sr_data_bytes,
            hmac: [0; 8],
            flags: 0,
            is_suspend_resume: true,
        }
    }

    /// Serializes the leading 32-byte `GspFwSRMeta` header in little-endian wire order.
    pub fn write_header_le(&self, out: &mut [u8]) -> Option<usize> {
        if out.len() < 32 {
            return None;
        }
        out[0..8].copy_from_slice(&self.magic.to_le_bytes());
        out[8..16].copy_from_slice(&self.revision.to_le_bytes());
        out[16..24].copy_from_slice(&self.sysmem_addr_of_suspend_resume_data.to_le_bytes());
        out[24..32].copy_from_slice(&self.size_of_suspend_resume_data.to_le_bytes());
        Some(32)
    }
}

#[cfg(test)]
mod ada_class_tests {
    use super::*;
    use crate::gpu::chip_arch::{profile_for, ArchFamily};

    #[test]
    fn ada_gsp_classes_match_chip_arch_ampere_dma_copy_b() {
        let ad102 = profile_for(0x19, 0x2).expect("AD102 profile");
        assert_eq!(ad102.family, ArchFamily::Ada);
        let cls = gsp_classes_for_profile(&ad102).expect("Ada GSP classes");
        assert_eq!(cls.gpfifo, 0xc56f);
        assert_eq!(cls.compute, 0xc9c0);
        assert_eq!(cls.copy_engine, 0xc7b5);
    }
    /// Every GSP architecture decodes to a non-Null family with a boot mode and
    /// a firmware path for the base release; pre-GSP architectures stay Null.
    #[test]
    fn gsp_family_from_boot_id_covers_every_gsp_architecture() {
        use crate::gpu::chip_arch::BootId;
        use crate::gpu::gsp_image::{firmware_filename_for_release, GspFwRelease};
        let boot = |arch: u32, implementation: u32| {
            BootId::decode(0, ((arch << 4) | implementation) << 20)
        };
        // PMC_BOOT_42 architecture numbers and the implementations that select
        // each family in GspFirmwareChipFamily::from_boot_id.
        let cases: &[(u32, &[u32])] = &[
            (0x16, &[0, 7, 8]), // Turing: Tu10x, Tu11x
            (0x17, &[0, 1]),    // Ampere: Ga100, Ga10x
            (0x19, &[0]),       // Ada: Ad10x
            (0x18, &[0]),       // Hopper: Gh100
            (0x1a, &[0, 0xb]),  // Blackwell1: Gb10x, Gb10y
            (0x1b, &[0, 0xb]),  // Blackwell2: Gb20x, Gb20y
            (0x1c, &[0]),       // Rubin: Gb20x
        ];
        for &(arch, implementations) in cases {
            for &implementation in implementations {
                let family = GspFirmwareChipFamily::from_boot_id(&boot(arch, implementation));
                assert!(
                    !matches!(family, GspFirmwareChipFamily::Null),
                    "arch {arch:#x} implementation {implementation:#x}"
                );
                assert!(family.boot_mode().is_some(), "{family:?}");
                let path = firmware_filename_for_release(family, GspFwRelease::V580_178_04)
                    .unwrap_or_else(|| panic!("{family:?} has no base firmware path"));
                assert!(
                    path.contains(family.gsp_firmware_name()),
                    "{path} {family:?}"
                );
            }
        }
        for arch in [0x11u32, 0x12, 0x13, 0x14, 0x15] {
            assert!(
                matches!(
                    GspFirmwareChipFamily::from_boot_id(&boot(arch, 0)),
                    GspFirmwareChipFamily::Null
                ),
                "pre-GSP arch {arch:#x}"
            );
        }
    }
}
