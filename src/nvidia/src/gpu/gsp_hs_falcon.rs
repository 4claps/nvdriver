//! GA102/GA106/Ampere+ GSP-RM HS Falcon execution, `NVRSGB01` boot firmware pack parser,
//! RSA-3K signature patching, VBIOS FWSEC-FRTS/SB extraction/patching, and generic bootloader
//! / HS binary execution for R620 `EXEC_GENERIC_BOOTLOADER` & `EXEC_HS_BINARY`.
//!
//! Register sequences, struct layouts, and signature selection formulas are verified
//! directly against NVIDIA 620.73.04 `open-gpu-kernel-modules`:
//! - `kgspExecuteHsFalcon_GA102` & `s_dmaTransfer_GA102` (`kernel_gsp_falcon_ga102.c`)
//! - `kgspLoadAndExecuteHsBinary_GA102` (`kernel_gsp_falcon_ga102.c`)
//! - `kgspLoadAndExecuteGenericBootloader_TU102` / `kgspExecuteCoreResume_TU102` (`kernel_gsp_falcon_tu102.c`)
//! - `kgspIsDebugModeEnabled_GA100`, `kgspReadUcodeFuseVersion_GA100` (`kernel_gsp_ga100.c`)
//! - `kvbiosRomImgFindPciHeader_TU102` & FWSEC patching (`kern_vbios_tu102.c`)
//! - `ksec2GetGenericBlUcode_TU102` (`kernel_sec2_tu102.c`)

use crate::gpu::registers::RegisterIo;
use crate::le::idx;
use nv_rs_abi::NvStatus;

/// Magic bytes for the clean-room `NVRSGB01` GSP boot firmware pack (`tools/extract_gsp_boot_firmware.py`).
pub const BOOT_PACK_MAGIC: [u8; 8] = *b"NVRSGB01";
pub const BOOT_PACK_HEADER_BYTES: usize = 0x38;
pub const BOOT_PACK_ENTRY_BYTES: usize = 16;

/// Section kind IDs inside an `NVRSGB01` pack.
pub mod pack_kind {
    pub const BOOT_DESC_PROD: u32 = 1;
    pub const BOOT_IMG_PROD: u32 = 2;
    pub const BOOT_DESC_DBG: u32 = 3;
    pub const BOOT_IMG_DBG: u32 = 4;

    pub const LOAD_HDR_PROD: u32 = 10;
    pub const LOAD_IMG_PROD: u32 = 11;
    pub const LOAD_SIG_PROD: u32 = 12;
    pub const LOAD_HDR_DBG: u32 = 13;
    pub const LOAD_IMG_DBG: u32 = 14;
    pub const LOAD_SIG_DBG: u32 = 15;
    pub const LOAD_PATCH_LOC: u32 = 16;
    pub const LOAD_PATCH_META: u32 = 17;
    pub const LOAD_PATCH_SIG: u32 = 18;
    pub const LOAD_NUM_SIGS: u32 = 19;

    pub const UNLOAD_HDR_PROD: u32 = 20;
    pub const UNLOAD_IMG_PROD: u32 = 21;
    pub const UNLOAD_SIG_PROD: u32 = 22;
    pub const UNLOAD_HDR_DBG: u32 = 23;
    pub const UNLOAD_IMG_DBG: u32 = 24;
    pub const UNLOAD_SIG_DBG: u32 = 25;
    pub const UNLOAD_PATCH_LOC: u32 = 26;
    pub const UNLOAD_PATCH_META: u32 = 27;
    pub const UNLOAD_PATCH_SIG: u32 = 28;
    pub const UNLOAD_NUM_SIGS: u32 = 29;

    pub const SEC2_BL_DESC: u32 = 30;
    pub const SEC2_BL_IMG: u32 = 31;
}

/// Chip IDs encoded in `NVRSGB01` header `+0x0c`.
pub mod pack_chip {
    pub const TU102: u32 = 1;
    pub const TU116: u32 = 2;
    pub const GA100: u32 = 3;
    pub const GA102: u32 = 4;
    pub const AD102: u32 = 5;
}

/// BAR0 fuse registers (`kgspIsDebugModeEnabled_GA100`, `kgspReadUcodeFuseVersion_GA100`,
/// `ksec2ReadUcodeFuseVersion_GA100` in 620.73.04 `dev_fuse.h`).
pub const NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS: u32 = 0x0082_074c;
pub const NV_FUSE_OPT_FPF_GSP_UCODE_BASE: u32 = 0x0082_41bc; // UCODE1 = 0x8241c0
pub const NV_FUSE_OPT_FPF_SEC2_UCODE_BASE: u32 = 0x0082_413c; // UCODE1 = 0x824140
/// `NV_PGC6_BSI_SECURE_SCRATCH_14` bit 26 (`_kgspIsReloadCompleted`).
pub const NV_PGC6_BSI_SECURE_SCRATCH_14: u32 = 0x0011_80f8;
pub const NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE: u32 = 1 << 26;

/// Falcon engine register window configuration (`ksec2ConfigureFalcon_TU102` / `kgspConfigureFalcon_GA102`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FalconRegs {
    pub reg_base: u32,
    pub reg_base2: u32,
    pub fbif_base: u32,
}

impl FalconRegs {
    /// GA102/GA106 SEC2 Falcon (`0x840000`, `0x841000`, `0x840600`).
    pub const GA102_SEC2: Self = Self {
        reg_base: 0x0084_0000,
        reg_base2: 0x0084_1000,
        fbif_base: 0x0084_0600,
    };

    /// GA102/GA106 GSP Falcon/RISC-V (`0x110000`, `0x111000`, `0x110600`).
    pub const GA102_GSP: Self = Self {
        reg_base: 0x0011_0000,
        reg_base2: 0x0011_1000,
        fbif_base: 0x0011_0600,
    };
}

/// Falcon register offsets relative to `reg_base` / `reg_base2` / `fbif_base`.
pub mod flcn_off {
    pub const MAILBOX0: u32 = 0x040;
    pub const MAILBOX1: u32 = 0x044;
    pub const FALCON_OS: u32 = 0x080;
    pub const FALCON_RM: u32 = 0x084;
    pub const HWCFG2: u32 = 0x0f4;
    pub const CPUCTL: u32 = 0x100;
    pub const BOOTVEC: u32 = 0x104;
    pub const HWCFG: u32 = 0x108;
    pub const DMACTL: u32 = 0x10c;
    pub const DMATRFBASE: u32 = 0x110;
    pub const DMATRFMOFFS: u32 = 0x114;
    pub const DMATRFCMD: u32 = 0x118;
    pub const DMATRFFBOFFS: u32 = 0x11c;
    pub const DMATRFBASE1: u32 = 0x128;
    pub const CPUCTL_ALIAS: u32 = 0x130;
    pub const IMEMC_0: u32 = 0x180;
    pub const IMEMD_0: u32 = 0x184;
    pub const IMEMT_0: u32 = 0x188;
    pub const DMEMC_0: u32 = 0x1c0;
    pub const DMEMD_0: u32 = 0x1c4;
    pub const ENGINE: u32 = 0x3c0;

    // `reg_base2` (`NV_FALCON2_*_BASE` at `+0x1000`) offsets:
    pub const BROM_MOD_SEL: u32 = 0x180;
    pub const BROM_CURR_UCODE_ID: u32 = 0x198;
    pub const BROM_ENGIDMASK: u32 = 0x19c;
    pub const BROM_PARAADDR0: u32 = 0x210;
    pub const RISCV_CPUCTL: u32 = 0x388;
    pub const RISCV_BCR_CTRL: u32 = 0x668;

    // `fbif_base` offsets:
    pub const FBIF_TRANSCFG0: u32 = 0x000;
    pub const FBIF_CTL: u32 = 0x024;

    // Bits:
    pub const CPUCTL_STARTCPU: u32 = 1 << 1;
    pub const CPUCTL_HALTED: u32 = 1 << 4;
    pub const CPUCTL_ALIAS_EN: u32 = 1 << 6;
    pub const HWCFG2_RISCV: u32 = 1 << 10;
    pub const HWCFG2_MEM_SCRUBBING: u32 = 1 << 12;
    pub const HWCFG2_RESET_READY: u32 = 1 << 31;
    pub const DMATRFCMD_FULL: u32 = 1 << 0;
    pub const DMATRFCMD_IDLE: u32 = 1 << 1;
    pub const DMATRFCMD_IMEM_SEC_256B: u32 = 0x0000_0614;
    pub const DMATRFCMD_DMEM_256B: u32 = 0x0000_0600;
    pub const DMATRFCMD_DMEM_SET_DMTAG_256B: u32 = 0x0001_0600;
    pub const MOD_SEL_RSA3K: u32 = 1;
    pub const RISCV_CPUCTL_ACTIVE_STAT: u32 = 1 << 7;
    pub const RISCV_BCR_CTRL_VALID: u32 = 1 << 0;
    pub const RISCV_BCR_CTRL_CORE_SELECT_RISCV: u32 = 1 << 4;
    pub const RISCV_BCR_CTRL_BRFETCH: u32 = 1 << 8;
    pub const FLCN_ERR_BINARY_NOT_STARTED: u32 = 0x5555_5555;
}

/// Zero-allocation parser for an `NVRSGB01` GSP boot firmware pack.
#[derive(Clone, Copy, Debug)]
pub struct GspBootPack<'a> {
    bytes: &'a [u8],
    pub chip_id: u32,
    count: usize,
}

impl<'a> GspBootPack<'a> {
    pub const fn count(&self) -> usize {
        self.count
    }

    pub fn parse(bytes: &'a [u8]) -> Result<Self, NvStatus> {
        if bytes.len() < BOOT_PACK_HEADER_BYTES {
            return Err(NvStatus(0x25));
        }
        let mut i = 0;
        while i < 8 {
            if core::hint::black_box(bytes[i]) != BOOT_PACK_MAGIC[i] {
                return Err(NvStatus(0x25));
            }
            i += 1;
        }
        let version = idx::u32(bytes, 0x08);
        let chip_id = idx::u32(bytes, 0x0c);
        let count = idx::u32(bytes, 0x10) as usize;
        if version != 1 || count == 0 || count > 64 {
            return Err(NvStatus(0x25));
        }
        let table_end = BOOT_PACK_HEADER_BYTES
            .checked_add(count * BOOT_PACK_ENTRY_BYTES)
            .ok_or(NvStatus(0x25))?;
        if table_end > bytes.len() {
            return Err(NvStatus(0x25));
        }
        for idx in 0..count {
            let e = BOOT_PACK_HEADER_BYTES + idx * BOOT_PACK_ENTRY_BYTES;
            let off = idx::u32(bytes, e + 4) as usize;
            let sz = idx::u32(bytes, e + 8) as usize;
            let end = off.checked_add(sz).ok_or(NvStatus(0x25))?;
            if end > bytes.len() {
                return Err(NvStatus(0x25));
            }
        }
        Ok(Self {
            bytes,
            chip_id,
            count,
        })
    }

    pub fn section(&self, kind: u32) -> Option<&'a [u8]> {
        for idx in 0..self.count {
            let e = BOOT_PACK_HEADER_BYTES + idx * BOOT_PACK_ENTRY_BYTES;
            if idx::u32(self.bytes, e) == kind {
                let off = idx::u32(self.bytes, e + 4) as usize;
                let sz = idx::u32(self.bytes, e + 8) as usize;
                return Some(&self.bytes[off..off + sz]);
            }
        }
        None
    }
}

/// Decoded fields from 84-byte `RM_RISCV_UCODE_DESC` (`kgspPopulateWprMeta_TU102`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiscvBootDesc {
    pub version: u32,
    pub app_version: u32,
    pub manifest_offset: u32,
    pub data_offset: u32,
    pub code_offset: u32,
    pub total_size: u32,
}

impl RiscvBootDesc {
    pub fn parse(bytes: &[u8]) -> Result<Self, NvStatus> {
        if bytes.len() < 0x50 {
            return Err(NvStatus(0x25));
        }
        Ok(Self {
            version: idx::u32(bytes, 0x00),
            app_version: idx::u32(bytes, 0x1c),
            manifest_offset: idx::u32(bytes, 0x20),
            data_offset: idx::u32(bytes, 0x28),
            code_offset: idx::u32(bytes, 0x30),
            total_size: idx::u32(bytes, 0x4c),
        })
    }
}

/// 36-byte (`9 * u32`) Booter HS ucode layout header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BooterHeader {
    pub os_code_offset: u32,
    pub os_code_size: u32,
    pub os_data_offset: u32,
    pub os_data_size: u32,
    pub num_apps: u32,
    pub app_code_offset: u32,
    pub app_code_size: u32,
    pub app_data_offset: u32,
    pub app_data_size: u32,
}

impl BooterHeader {
    pub fn parse(bytes: &[u8]) -> Result<Self, NvStatus> {
        if bytes.len() < 36 {
            return Err(NvStatus(0x25));
        }
        let h = Self {
            os_code_offset: idx::u32(bytes, 0x00),
            os_code_size: idx::u32(bytes, 0x04),
            os_data_offset: idx::u32(bytes, 0x08),
            os_data_size: idx::u32(bytes, 0x0c),
            num_apps: idx::u32(bytes, 0x10),
            app_code_offset: idx::u32(bytes, 0x14),
            app_code_size: idx::u32(bytes, 0x18),
            app_data_offset: idx::u32(bytes, 0x1c),
            app_data_size: idx::u32(bytes, 0x20),
        };
        if h.num_apps != 1 {
            return Err(NvStatus(0x25));
        }
        Ok(h)
    }
}

/// 12-byte (`3 * u32`) Booter patch metadata (`fuse_ver`, `engine_id`, `ucode_id`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BooterPatchMeta {
    pub fuse_ver: u32,
    pub engine_id: u32,
    pub ucode_id: u32,
}

impl BooterPatchMeta {
    pub fn parse(bytes: &[u8]) -> Result<Self, NvStatus> {
        if bytes.len() < 12 {
            return Err(NvStatus(0x25));
        }
        Ok(Self {
            fuse_ver: idx::u32(bytes, 0x00),
            engine_id: idx::u32(bytes, 0x04),
            ucode_id: idx::u32(bytes, 0x08),
        })
    }
}

/// 24-byte `RM_FLCN_BL_DESC` (`rmflcnbl.h`) for the generic Falcon bootloader (`Sec2GenericBl`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GenericBlDesc {
    pub bl_start_tag: u32,
    pub bl_dmem_desc_load_off: u32,
    pub bl_code_offset: u32,
    pub bl_code_size: u32,
    pub bl_data_offset: u32,
    pub bl_data_size: u32,
}

impl GenericBlDesc {
    pub fn parse(bytes: &[u8]) -> Result<Self, NvStatus> {
        if bytes.len() < 24 {
            return Err(NvStatus(0x25));
        }
        Ok(Self {
            bl_start_tag: idx::u32(bytes, 0x00),
            bl_dmem_desc_load_off: idx::u32(bytes, 0x04),
            bl_code_offset: idx::u32(bytes, 0x08),
            bl_code_size: idx::u32(bytes, 0x0c),
            bl_data_offset: idx::u32(bytes, 0x10),
            bl_data_size: idx::u32(bytes, 0x14),
        })
    }
}

/// Returns `true` when GA100/GA102/GA106 debug-fused silicon is detected (`kgspIsDebugModeEnabled_GA100`).
pub fn is_debug_mode_ga100(io: &mut impl RegisterIo) -> Result<bool, NvStatus> {
    let v = io.read32(NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS)?;
    Ok((v & 1) == 0)
}

/// Decodes FPF fuse register bitmask into fuse version (`0` if 0, else MSB index + 1).
fn decode_fpf_fuse_version(reg: u32) -> u32 {
    if reg == 0 {
        0
    } else {
        32 - reg.leading_zeros()
    }
}

/// Reads GSP HS ucode fuse version for `ucode_id` in `1..=16` (`kgspReadUcodeFuseVersion_GA100`:
/// `0x8241c0 + 4 * (ucode_id - 1)` = `0x8241bc + 4 * ucode_id`). Used for FWSEC running on GSP.
pub fn read_gsp_ucode_fuse_version_ga100(
    io: &mut impl RegisterIo,
    ucode_id: u32,
) -> Result<u32, NvStatus> {
    if !(1..=16).contains(&ucode_id) {
        return Ok(0);
    }
    Ok(decode_fpf_fuse_version(
        io.read32(NV_FUSE_OPT_FPF_GSP_UCODE_BASE + ucode_id * 4)?,
    ))
}

/// Reads SEC2 HS ucode fuse version for `ucode_id` in `1..=16` (`ksec2ReadUcodeFuseVersion_GA100`:
/// `0x824140 + 4 * (ucode_id - 1)` = `0x82413c + 4 * ucode_id`). Used for BooterLoad/Unload on SEC2.
pub fn read_sec2_ucode_fuse_version_ga100(
    io: &mut impl RegisterIo,
    ucode_id: u32,
) -> Result<u32, NvStatus> {
    if !(1..=16).contains(&ucode_id) {
        return Ok(0);
    }
    Ok(decode_fpf_fuse_version(
        io.read32(NV_FUSE_OPT_FPF_SEC2_UCODE_BASE + ucode_id * 4)?,
    ))
}

/// Backwards-compatible alias for `read_gsp_ucode_fuse_version_ga100`.
pub fn read_ucode_fuse_version_ga100(
    io: &mut impl RegisterIo,
    ucode_id: u32,
) -> Result<u32, NvStatus> {
    read_gsp_ucode_fuse_version_ga100(io, ucode_id)
}

/// Patches the matching RSA-3K signature into a mutable copy of a Booter HS image,
/// matching `s_patchBooterUcodeSignature` (`num_sigs > 1 -> idx = (num_sigs - 1) - fuse_ver`).
pub fn patch_booter_signature(
    image: &mut [u8],
    sigs: &[u8],
    num_sigs: u32,
    patch_loc: u32,
    fuse_ver: u32,
) -> Result<usize, NvStatus> {
    if num_sigs == 0 || sigs.is_empty() || !(sigs.len() as u32).is_multiple_of(num_sigs) {
        return Err(NvStatus(0x25));
    }
    let sig_size = sigs.len() / (num_sigs as usize);
    let loc = patch_loc as usize;
    if loc >= image.len() || image.len() - loc < sig_size {
        return Err(NvStatus(0x25));
    }
    let sig_idx = if num_sigs == 1 {
        0usize
    } else {
        let max_idx = num_sigs - 1;
        if fuse_ver > max_idx {
            return Err(NvStatus(0x5b)); // NV_ERR_INVALID_LIMIT
        }
        (max_idx - fuse_ver) as usize
    };
    let src_off = sig_idx * sig_size;
    idx::copy(
        &mut image[loc..loc + sig_size],
        &sigs[src_off..src_off + sig_size],
    );
    Ok(sig_size)
}

/// Parameters for executing a GA102/GA106 RSA-3K HS Falcon ucode (`kgspExecuteHsFalcon_GA102`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HsFalconExecParams {
    pub image_dma: u64,
    pub imem_off: u32,
    pub imem_size: u32,
    pub imem_pa: u32,
    pub imem_va: u32,
    pub dmem_off: u32,
    pub dmem_size: u32,
    pub dmem_pa: u32,
    pub dmem_va: u32,
    pub pkc_data_offset: u32,
    pub engine_id_mask: u32,
    pub ucode_id: u8,
    pub mailbox0_in: u32,
    pub mailbox1_in: u32,
    pub max_poll_iters: u32,
}

impl HsFalconExecParams {
    /// Builds GA102/GA106 SEC2 HS execution parameters from a `BooterHeader` + `BooterPatchMeta` + `patch_loc`.
    pub const fn from_booter(
        image_dma: u64,
        hdr: &BooterHeader,
        meta: &BooterPatchMeta,
        patch_loc: u32,
        mailbox0_in: u32,
        mailbox1_in: u32,
    ) -> Self {
        Self {
            image_dma,
            imem_off: hdr.app_code_offset,
            imem_size: hdr.app_code_size,
            imem_pa: 0,
            imem_va: hdr.app_code_offset,
            dmem_off: hdr.os_data_offset,
            dmem_size: hdr.os_data_size,
            dmem_pa: 0,
            dmem_va: u32::MAX, // DMATRFCMD = 0x600 (no SET_DMTAG)
            pkc_data_offset: patch_loc.saturating_sub(hdr.os_data_offset),
            engine_id_mask: meta.engine_id,
            ucode_id: meta.ucode_id as u8,
            mailbox0_in,
            mailbox1_in,
            max_poll_iters: 200_000,
        }
    }
}

/// Decoded 80-byte `GspLoadExecHsBinaryParams` from R620 `GMCAPI_CMD_EXEC_HS_BINARY` (`0x0001_0003`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspLoadExecHsBinaryParams {
    pub imem_phys_addr: u64,
    pub dmem_phys_addr: u64,
    pub ucode_imem_va: u32,
    pub ucode_imem_pa: u32,
    pub ucode_imem_size: u32,
    pub ucode_dmem_va: u32,
    pub ucode_dmem_pa: u32,
    pub ucode_dmem_size: u32,
    pub hs_sig_dmem_addr: u32,
    pub engine_id_mask: u32,
    pub ucode_id: u32,
}

impl GspLoadExecHsBinaryParams {
    pub fn parse(bytes: &[u8]) -> Result<Self, NvStatus> {
        if bytes.len() < 80 {
            return Err(NvStatus(0x25));
        }
        Ok(Self {
            imem_phys_addr: idx::u64(bytes, 0),
            dmem_phys_addr: idx::u64(bytes, 8),
            ucode_imem_va: idx::u32(bytes, 32),
            ucode_imem_pa: idx::u32(bytes, 36),
            ucode_imem_size: idx::u32(bytes, 40),
            ucode_dmem_va: idx::u32(bytes, 44),
            ucode_dmem_pa: idx::u32(bytes, 48),
            ucode_dmem_size: idx::u32(bytes, 52),
            hs_sig_dmem_addr: idx::u32(bytes, 56),
            engine_id_mask: idx::u32(bytes, 60),
            ucode_id: idx::u32(bytes, 64),
        })
    }
}

/// Decoded 112-byte `GspLoadExecGenericBootloaderParams` from R620 `GMCAPI_CMD_EXEC_GENERIC_BOOTLOADER` (`0x0001_0002`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GspLoadExecGenericBootloaderParams {
    pub dmem_desc: [u8; 84],
    pub ctx_dma: u32,
    pub dmem_desc_size: u32,
    pub addr_space: u32,
    pub cpu_cache_attrib: u32,
}

impl GspLoadExecGenericBootloaderParams {
    pub fn parse(bytes: &[u8]) -> Result<Self, NvStatus> {
        if bytes.len() < 96 {
            return Err(NvStatus(0x25));
        }
        let dmem_desc_size = idx::u32(bytes, 84);
        if dmem_desc_size != 84 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let ctx_dma = idx::u32(bytes, 32);
        if ctx_dma >= 8 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut dmem_desc = [0u8; 84];
        idx::copy(&mut dmem_desc, &bytes[..84]);
        Ok(Self {
            dmem_desc,
            ctx_dma,
            dmem_desc_size,
            addr_space: idx::u32(bytes, 88),
            cpu_cache_attrib: idx::u32(bytes, 92),
        })
    }
}

/// Result of `execute_hs_falcon_ga102` (post-halt `MAILBOX0` and `MAILBOX1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HsFalconOutcome {
    pub mailbox0: u32,
    pub mailbox1: u32,
}

/// Exact `kflcnPreResetWait_GA102` + `kgspResetHw_TU102`/`ksec2ResetHw_TU102` +
/// `kflcnWaitForResetToFinish_GA102` (engine reset + 10 readbacks + scrubbing wait).
#[inline(never)]
fn reset_falcon_hw_common_ga102(
    io: &mut impl RegisterIo,
    regs: FalconRegs,
    max_polls: u32,
    delay_us: &mut impl FnMut(u32),
) -> Result<(), NvStatus> {
    for _ in 0..150u32 {
        let hwcfg2 = io.read32(regs.reg_base + flcn_off::HWCFG2)?;
        if (hwcfg2 & flcn_off::HWCFG2_RESET_READY) != 0 {
            break;
        }
        delay_us(1);
    }

    let eng_reg = regs.reg_base + flcn_off::ENGINE;
    let eng = io.read32(eng_reg)?;
    io.write32(eng_reg, eng | 1)?;
    let mut last_eng = eng;
    for _ in 0..10u32 {
        match io.read32(eng_reg) {
            Ok(v) => last_eng = v,
            Err(err) => {
                let _ = io.write32(eng_reg, last_eng & !1);
                return Err(err);
            }
        }
    }
    let eng2 = match io.read32(eng_reg) {
        Ok(v) => v,
        Err(err) => {
            let _ = io.write32(eng_reg, last_eng & !1);
            return Err(err);
        }
    };
    io.write32(eng_reg, eng2 & !1)?;
    for _ in 0..10u32 {
        let _ = io.read32(eng_reg)?;
    }

    let polls = max_polls.max(1);
    for _ in 0..polls {
        let hwcfg2 = io.read32(regs.reg_base + flcn_off::HWCFG2)?;
        if (hwcfg2 & flcn_off::HWCFG2_MEM_SCRUBBING) == 0 {
            return Ok(());
        }
        delay_us(1);
    }
    Err(NvStatus(0x65))
}

/// Resets a GA102/GA106 Falcon engine into **Falcon core mode**, matching `kflcnReset_TU102`
/// and `kflcnSwitchToFalcon_GA102`.
#[inline(never)]
pub fn reset_falcon_ga102(
    io: &mut impl RegisterIo,
    regs: FalconRegs,
    max_polls: u32,
    mut delay_us: impl FnMut(u32),
) -> Result<(), NvStatus> {
    reset_falcon_hw_common_ga102(io, regs, max_polls, &mut delay_us)?;
    let hwcfg2 = io.read32(regs.reg_base + flcn_off::HWCFG2)?;
    if (hwcfg2 & flcn_off::HWCFG2_RISCV) != 0 {
        let bcr_reg = regs.reg_base2 + flcn_off::RISCV_BCR_CTRL;
        let bcr = io.read32(bcr_reg)?;
        if (bcr & flcn_off::RISCV_BCR_CTRL_CORE_SELECT_RISCV) != 0 {
            io.write32(bcr_reg, 0)?;
            let polls = max_polls.max(1);
            let mut valid = false;
            for _ in 0..polls {
                if (io.read32(bcr_reg)? & flcn_off::RISCV_BCR_CTRL_VALID) != 0 {
                    valid = true;
                    break;
                }
                delay_us(1);
            }
            if !valid {
                return Err(NvStatus(0x65));
            }
        }
    }
    // `kflcnReset_TU102` writes `NV_PFALCON_FALCON_RM = chipId0` (`NV_PMC_BOOT_0`).
    let chip_id0 = io.read32(0)?;
    io.write32(regs.reg_base + flcn_off::FALCON_RM, chip_id0)?;
    Ok(())
}

/// Resets a GA102/GA106 Falcon engine into **RISC-V BootROM mode**, matching `kflcnResetIntoRiscv_GA102`
/// and `kflcnRiscvProgramBcr_GA102` (`0x111` -> `reg_base2 + 0x668`).
#[inline(never)]
pub fn reset_into_riscv_ga102(
    io: &mut impl RegisterIo,
    regs: FalconRegs,
    max_polls: u32,
    mut delay_us: impl FnMut(u32),
) -> Result<(), NvStatus> {
    reset_falcon_hw_common_ga102(io, regs, max_polls, &mut delay_us)?;
    let bcr_val = flcn_off::RISCV_BCR_CTRL_VALID
        | flcn_off::RISCV_BCR_CTRL_CORE_SELECT_RISCV
        | flcn_off::RISCV_BCR_CTRL_BRFETCH;
    io.write32(regs.reg_base2 + flcn_off::RISCV_BCR_CTRL, bcr_val)
}

/// Returns `true` when the GA102/GA106 RISC-V core is active (`kflcnIsRiscvActive_GA102`).
pub fn is_riscv_active_ga102(io: &mut impl RegisterIo, regs: FalconRegs) -> Result<bool, NvStatus> {
    let ctl = io.read32(regs.reg_base2 + flcn_off::RISCV_CPUCTL)?;
    Ok((ctl & flcn_off::RISCV_CPUCTL_ACTIVE_STAT) != 0)
}

#[inline(never)]
fn wait_dmatrf(
    io: &mut impl RegisterIo,
    regs: FalconRegs,
    wait_idle: bool,
    max_polls: u32,
    delay_us: &mut impl FnMut(u32),
) -> Result<(), NvStatus> {
    let polls = max_polls.max(1);
    for _ in 0..polls {
        let v = io.read32(regs.reg_base + flcn_off::DMATRFCMD)?;
        if wait_idle {
            if (v & flcn_off::DMATRFCMD_IDLE) != 0 {
                return Ok(());
            }
        } else if (v & flcn_off::DMATRFCMD_FULL) == 0 {
            return Ok(());
        }
        delay_us(1);
    }
    Err(NvStatus(0x65))
}

/// Exact `s_dmaTransfer_GA102` (`kernel_gsp_falcon_ga102.c`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn dma_transfer_ga102(
    io: &mut impl RegisterIo,
    regs: FalconRegs,
    mem_offset: u32,
    fb_offset: u32,
    size: u32,
    phys_base: u64,
    cmd: u32,
    max_polls: u32,
    delay_us: &mut impl FnMut(u32),
) -> Result<(), NvStatus> {
    if size.checked_add(0xff).is_none() {
        return Err(NvStatus::INVALID_ARGUMENT);
    }
    wait_dmatrf(io, regs, false, max_polls, delay_us)?;
    io.write32(
        regs.reg_base + flcn_off::DMATRFBASE,
        (phys_base >> 8) as u32,
    )?;
    io.write32(
        regs.reg_base + flcn_off::DMATRFBASE1,
        ((phys_base >> 40) & 0x1ff) as u32,
    )?;
    let mut pos = 0u32;
    while pos < size {
        wait_dmatrf(io, regs, false, max_polls, delay_us)?;
        io.write32(
            regs.reg_base + flcn_off::DMATRFMOFFS,
            (mem_offset.wrapping_add(pos)) & 0x00ff_ffff,
        )?;
        io.write32(
            regs.reg_base + flcn_off::DMATRFFBOFFS,
            fb_offset.wrapping_add(pos),
        )?;
        io.write32(regs.reg_base + flcn_off::DMATRFCMD, cmd)?;
        pos = match pos.checked_add(0x100) {
            Some(p) => p,
            None => return Err(NvStatus::INVALID_ARGUMENT),
        };
    }
    wait_dmatrf(io, regs, true, max_polls, delay_us)
}

/// Starts a Falcon CPU matching `kflcnStartCpu_TU102` (`CPUCTL_ALIAS` when `ALIAS_EN` set).
pub fn start_falcon_cpu_tu102(io: &mut impl RegisterIo, regs: FalconRegs) -> Result<(), NvStatus> {
    let cpuctl = io.read32(regs.reg_base + flcn_off::CPUCTL)?;
    let reg = if (cpuctl & flcn_off::CPUCTL_ALIAS_EN) != 0 {
        regs.reg_base + flcn_off::CPUCTL_ALIAS
    } else {
        regs.reg_base + flcn_off::CPUCTL
    };
    io.write32(reg, flcn_off::CPUCTL_STARTCPU)
}

/// Polls `CPUCTL` bit 4 (`HALTED`) until set (`kflcnWaitForHalt`).
#[inline(never)]
pub fn wait_falcon_halt(
    io: &mut impl RegisterIo,
    regs: FalconRegs,
    max_polls: u32,
    mut delay_us: impl FnMut(u32),
) -> Result<(), NvStatus> {
    let polls = max_polls.max(1);
    for _ in 0..polls {
        let cpuctl = io.read32(regs.reg_base + flcn_off::CPUCTL)?;
        if (cpuctl & flcn_off::CPUCTL_HALTED) != 0 {
            return Ok(());
        }
        delay_us(10);
    }
    Err(NvStatus(0x65))
}

/// Exact `LIBOS_INTERRUPT_PROCESSOR_SUSPENDED` value written to `NV_PGSP_FALCON_MAILBOX0`
/// by GSP-RM when it suspends for CPU-driven HS binary or generic bootloader execution.
pub const LIBOS_INTERRUPT_PROCESSOR_SUSPENDED: u32 = 0x8000_0000;

/// Execution error returned by Falcon and GSP core-resume helpers.
///
/// Explicitly distinguishes confirmed quiescence (`Quiesced`, safe to release/reuse DMA backing),
/// pre-MMIO validation refusal (`InvalidInput`, this invocation submitted no work and does NOT
/// assert that any prior device activity has stopped), and an unconfirmed quiesce or failed
/// teardown (`Unquiesced`, callers MUST keep DMA backing pinned until engine quiescence is
/// confirmed and treat any temporary FBIF mapping as live when `transcfg_restored` is `false`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HsFalconExecError {
    /// Execution failed with `status`, and the engine (plus any temporary FBIF/mailbox state)
    /// was confirmed quiesced and cleaned up; callers may safely release DMA backing.
    Quiesced(NvStatus),
    /// Input validation failed with `status` before any MMIO access or engine quiesce check.
    /// This invocation submitted no work, but it does NOT establish that prior device work
    /// stopped; callers recovering from an earlier unquiesced failure must not treat this
    /// variant as confirmed engine quiescence.
    InvalidInput(NvStatus),
    /// Execution failed with `exec_err`, and post-failure quiesce or cleanup failed with
    /// `cleanup_err`. Callers MUST keep DMA backing pinned until quiescence is confirmed.
    Unquiesced {
        exec_err: NvStatus,
        cleanup_err: NvStatus,
        engine_quiesced: bool,
        transcfg_restored: bool,
    },
}

impl HsFalconExecError {
    /// Primary `NvStatus` code (`exec_err` when quiesced/invalid-input, or `cleanup_err` when unquiesced).
    #[inline]
    pub const fn status(self) -> NvStatus {
        match self {
            Self::Quiesced(st) | Self::InvalidInput(st) => st,
            Self::Unquiesced { cleanup_err, .. } => cleanup_err,
        }
    }

    /// Returns `true` only when the engine and all temporary state were confirmed quiesced/cleaned.
    #[inline]
    pub const fn is_quiesced(self) -> bool {
        matches!(self, Self::Quiesced(_))
    }

    /// Returns `true` when input validation failed before any hardware access.
    #[inline]
    pub const fn is_invalid_input(self) -> bool {
        matches!(self, Self::InvalidInput(_))
    }
}

/// Helper for early hardware/suspension/reset failures before quiescence is established.
#[inline]
const fn unquiesced_early(err: NvStatus) -> HsFalconExecError {
    HsFalconExecError::Unquiesced {
        exec_err: err,
        cleanup_err: err,
        engine_quiesced: false,
        transcfg_restored: true,
    }
}

#[derive(Clone, Copy)]
struct FbifRestore {
    fbif_ctl_reg: u32,
    saved_fbif_ctl: Option<u32>,
    transcfg_reg: u32,
    saved_transcfg: Option<u32>,
}

#[inline(never)]
fn restore_fbif_regs(io: &mut impl RegisterIo, fbif: FbifRestore) -> Result<(), NvStatus> {
    let mut restore_res = Ok(());
    if let Some(prev) = fbif.saved_transcfg {
        restore_res = restore_res.and_then(|()| io.write32(fbif.transcfg_reg, prev));
    }
    if let Some(prev) = fbif.saved_fbif_ctl {
        restore_res = restore_res.and_then(|()| io.write32(fbif.fbif_ctl_reg, prev));
    }
    restore_res
}

/// Restores saved FBIF registers (`FBIF_TRANSCFG` and `FBIF_CTL`) on a confirmed-quiesced
/// error path so `HsFalconExecError::Quiesced` always guarantees the prior FBIF configuration
/// has been restored.
#[inline(never)]
fn restore_fbif_on_error(
    io: &mut impl RegisterIo,
    fbif_ctl_reg: u32,
    saved_fbif_ctl: Option<u32>,
    transcfg_reg: u32,
    saved_transcfg: Option<u32>,
    orig_err: NvStatus,
) -> HsFalconExecError {
    match restore_fbif_regs(
        io,
        FbifRestore {
            fbif_ctl_reg,
            saved_fbif_ctl,
            transcfg_reg,
            saved_transcfg,
        },
    ) {
        Ok(()) => HsFalconExecError::Quiesced(orig_err),
        Err(cleanup_err) => HsFalconExecError::Unquiesced {
            exec_err: orig_err,
            cleanup_err,
            engine_quiesced: true,
            transcfg_restored: false,
        },
    }
}

/// Verifies SEC2 is already halted (`CPUCTL_HALTED != 0`) before resetting GSP or touching
/// boot-argument mailboxes so a retry cannot race with a still-running prior SEC2 reloader.
#[inline]
fn ensure_sec2_halted(io: &mut impl RegisterIo) -> Result<(), NvStatus> {
    let sec2 = FalconRegs::GA102_SEC2;
    let sec2_cpuctl = io.read32(sec2.reg_base + flcn_off::CPUCTL)?;
    if (sec2_cpuctl & flcn_off::CPUCTL_HALTED) == 0 {
        return Err(NvStatus(0x55));
    }
    Ok(())
}

/// Quiesces a Falcon engine (including any in-flight DMA transfers or running core)
/// after an execution error and restores its saved FBIF configuration before returning
/// `Quiesced(orig_err)`. Distinguishes confirmed quiescence+restore (`Quiesced`) from
/// a failed quiesce reset (`Unquiesced { engine_quiesced: false, .. }`) or failed FBIF
/// restore (`Unquiesced { engine_quiesced: true, transcfg_restored: false, .. }`).
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn quiesce_falcon_on_error(
    io: &mut impl RegisterIo,
    regs: FalconRegs,
    saved_fbif_ctl: Option<u32>,
    transcfg_reg: u32,
    saved_transcfg: Option<u32>,
    max_polls: u32,
    delay_us: &mut impl FnMut(u32),
    orig_err: NvStatus,
) -> HsFalconExecError {
    if let Err(cleanup_err) = reset_falcon_ga102(io, regs, max_polls, delay_us) {
        return HsFalconExecError::Unquiesced {
            exec_err: orig_err,
            cleanup_err,
            engine_quiesced: false,
            transcfg_restored: saved_fbif_ctl.is_none() && saved_transcfg.is_none(),
        };
    }
    restore_fbif_on_error(
        io,
        regs.fbif_base + flcn_off::FBIF_CTL,
        saved_fbif_ctl,
        transcfg_reg,
        saved_transcfg,
        orig_err,
    )
}

/// Polls `NV_PGSP_FALCON_MAILBOX0` for exact `LIBOS_INTERRUPT_PROCESSOR_SUSPENDED`
/// (`0x8000_0000`), matching `_kgspIsProcessorSuspended`.
#[inline(never)]
pub fn wait_gsp_processor_suspended(
    io: &mut impl RegisterIo,
    max_polls: u32,
    mut delay_us: impl FnMut(u32),
) -> Result<(), NvStatus> {
    let polls = max_polls.max(1);
    for _ in 0..polls {
        let mb0 = io.read32(FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0)?;
        if mb0 == LIBOS_INTERRUPT_PROCESSOR_SUSPENDED {
            return Ok(());
        }
        delay_us(10);
    }
    Err(NvStatus(0x65))
}

/// Executes an RSA-3K HS Falcon binary on GA102/GA106 SEC2 or GSP (`kgspExecuteHsFalcon_GA102`).
#[inline(never)]
pub fn execute_hs_falcon_ga102(
    io: &mut impl RegisterIo,
    regs: FalconRegs,
    params: &HsFalconExecParams,
    mut delay_us: impl FnMut(u32),
) -> Result<HsFalconOutcome, HsFalconExecError> {
    reset_falcon_ga102(io, regs, params.max_poll_iters, &mut delay_us).map_err(unquiesced_early)?;

    // Falcon is now confirmed reset and idle; any error after mutating FBIF restores it
    // before returning `Quiesced`.
    let fbif_ctl_reg = regs.fbif_base + flcn_off::FBIF_CTL;
    let transcfg_reg = regs.fbif_base + flcn_off::FBIF_TRANSCFG0;
    let fbif_ctl = io
        .read32(fbif_ctl_reg)
        .map_err(HsFalconExecError::Quiesced)?;
    if let Err(err) = io.write32(fbif_ctl_reg, fbif_ctl | (1 << 7)) {
        return Err(restore_fbif_on_error(
            io,
            fbif_ctl_reg,
            Some(fbif_ctl),
            transcfg_reg,
            None,
            err,
        ));
    }
    let transcfg = match io.read32(transcfg_reg) {
        Ok(v) => v,
        Err(err) => {
            return Err(restore_fbif_on_error(
                io,
                fbif_ctl_reg,
                Some(fbif_ctl),
                transcfg_reg,
                None,
                err,
            ));
        }
    };
    if let Err(err) = io.write32(
        transcfg_reg,
        (transcfg & !7) | 5, // TARGET_COHERENT_SYSMEM (1) | MEM_TYPE_PHYSICAL (4)
    ) {
        return Err(restore_fbif_on_error(
            io,
            fbif_ctl_reg,
            Some(fbif_ctl),
            transcfg_reg,
            Some(transcfg),
            err,
        ));
    }
    if let Err(err) = io.write32(regs.reg_base + flcn_off::DMACTL, 0) {
        return Err(restore_fbif_on_error(
            io,
            fbif_ctl_reg,
            Some(fbif_ctl),
            transcfg_reg,
            Some(transcfg),
            err,
        ));
    }

    let imem_base = params
        .image_dma
        .wrapping_add(u64::from(params.imem_off))
        .wrapping_sub(u64::from(params.imem_va));
    let (dmem_cmd, dmem_fb_off, dmem_base) = if params.dmem_va == u32::MAX {
        (
            flcn_off::DMATRFCMD_DMEM_256B,
            0u32,
            params.image_dma.wrapping_add(u64::from(params.dmem_off)),
        )
    } else {
        (
            flcn_off::DMATRFCMD_DMEM_SET_DMTAG_256B,
            params.dmem_va,
            params
                .image_dma
                .wrapping_add(u64::from(params.dmem_off))
                .wrapping_sub(u64::from(params.dmem_va)),
        )
    };

    let exec_res: Result<(), NvStatus> = (|| {
        dma_transfer_ga102(
            io,
            regs,
            params.imem_pa,
            params.imem_va,
            params.imem_size,
            imem_base,
            flcn_off::DMATRFCMD_IMEM_SEC_256B,
            params.max_poll_iters,
            &mut delay_us,
        )?;
        dma_transfer_ga102(
            io,
            regs,
            params.dmem_pa,
            dmem_fb_off,
            params.dmem_size,
            dmem_base,
            dmem_cmd,
            params.max_poll_iters,
            &mut delay_us,
        )?;

        io.write32(
            regs.reg_base2 + flcn_off::BROM_PARAADDR0,
            params.pkc_data_offset,
        )?;
        io.write32(
            regs.reg_base2 + flcn_off::BROM_ENGIDMASK,
            params.engine_id_mask,
        )?;
        io.write32(
            regs.reg_base2 + flcn_off::BROM_CURR_UCODE_ID,
            u32::from(params.ucode_id),
        )?;
        io.write32(
            regs.reg_base2 + flcn_off::BROM_MOD_SEL,
            flcn_off::MOD_SEL_RSA3K,
        )?;

        io.write32(regs.reg_base + flcn_off::BOOTVEC, params.imem_va)?;
        io.write32(regs.reg_base + flcn_off::MAILBOX0, params.mailbox0_in)?;
        io.write32(regs.reg_base + flcn_off::MAILBOX1, params.mailbox1_in)?;
        start_falcon_cpu_tu102(io, regs)?;
        wait_falcon_halt(io, regs, params.max_poll_iters, &mut delay_us)
    })();
    if let Err(err) = exec_res {
        // Quiesce the DMA engine and core, then restore FBIF before the caller can
        // release or reuse image backing or reuse the Falcon's DMA aperture.
        return Err(quiesce_falcon_on_error(
            io,
            regs,
            Some(fbif_ctl),
            transcfg_reg,
            Some(transcfg),
            params.max_poll_iters,
            &mut delay_us,
            err,
        ));
    }

    // Falcon is confirmed halted after `wait_falcon_halt`; restore FBIF on mailbox read error.
    let mailbox0 = match io.read32(regs.reg_base + flcn_off::MAILBOX0) {
        Ok(v) => v,
        Err(err) => {
            return Err(restore_fbif_on_error(
                io,
                fbif_ctl_reg,
                Some(fbif_ctl),
                transcfg_reg,
                Some(transcfg),
                err,
            ));
        }
    };
    let mailbox1 = match io.read32(regs.reg_base + flcn_off::MAILBOX1) {
        Ok(v) => v,
        Err(err) => {
            return Err(restore_fbif_on_error(
                io,
                fbif_ctl_reg,
                Some(fbif_ctl),
                transcfg_reg,
                Some(transcfg),
                err,
            ));
        }
    };
    Ok(HsFalconOutcome { mailbox0, mailbox1 })
}

/// Internal core-resume runner supporting optional FBIF restoration for callers that modified
/// GSP `FBIF_CTL` / `FBIF_TRANSCFG` before resuming.
#[inline(never)]
fn execute_core_resume_ga102_inner<I: RegisterIo>(
    io: &mut I,
    boot_app_version: u32,
    mut delay_us: impl FnMut(u32),
    fbif_cleanup: Option<FbifRestore>,
    program_boot_args: impl FnOnce(&mut I) -> Result<(), NvStatus>,
) -> Result<(), HsFalconExecError> {
    let gsp = FalconRegs::GA102_GSP;
    let sec2 = FalconRegs::GA102_SEC2;
    if let Err(err) = ensure_sec2_halted(io) {
        // SEC2 is not confirmed halted; do not alter GSP FBIF while SEC2 may still drive a handoff.
        return Err(HsFalconExecError::Unquiesced {
            exec_err: err,
            cleanup_err: err,
            engine_quiesced: false,
            transcfg_restored: fbif_cleanup.is_none(),
        });
    }
    if let Err(err) = reset_into_riscv_ga102(io, gsp, 200_000, &mut delay_us) {
        // GSP reset did not complete; do not alter FBIF while GSP state is unconfirmed.
        return Err(HsFalconExecError::Unquiesced {
            exec_err: err,
            cleanup_err: err,
            engine_quiesced: false,
            transcfg_restored: fbif_cleanup.is_none(),
        });
    }
    let resume_res: Result<(), NvStatus> = (|| {
        program_boot_args(io)?;
        start_falcon_cpu_tu102(io, sec2)?;
        let mut reloaded = false;
        for _ in 0..400_000u32 {
            let s14 = io.read32(NV_PGC6_BSI_SECURE_SCRATCH_14)?;
            if (s14 & NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE) != 0 {
                reloaded = true;
                break;
            }
            delay_us(10);
        }
        let sec2_mb0 = io.read32(sec2.reg_base + flcn_off::MAILBOX0)?;
        if !reloaded || sec2_mb0 != 0 {
            return Err(NvStatus(0x65));
        }
        io.write32(gsp.reg_base + flcn_off::FALCON_OS, boot_app_version)?;
        if !is_riscv_active_ga102(io, gsp)? {
            return Err(NvStatus(0x55));
        }
        Ok(())
    })();
    if let Err(err) = resume_res {
        // Confirm SEC2 is halted (or reset it to stop DMA/scrub IMEM/DMEM) so no active SEC2
        // reloader can continue accessing boot-argument backing.
        let sec2_quiesce = match io.read32(sec2.reg_base + flcn_off::CPUCTL) {
            Ok(cpuctl) if (cpuctl & flcn_off::CPUCTL_HALTED) != 0 => Ok(()),
            Ok(_) | Err(_) => reset_falcon_ga102(io, sec2, 200_000, &mut delay_us),
        };
        // Also verify GSP RISC-V is inactive (or reset it and re-verify) before ever clearing
        // mailboxes, restoring FBIF, or claiming `Quiesced`.
        let gsp_quiesce = match is_riscv_active_ga102(io, gsp) {
            Ok(false) => Ok(()),
            Ok(true) | Err(_) => {
                reset_falcon_ga102(io, gsp, 200_000, &mut delay_us).and_then(|()| {
                    match is_riscv_active_ga102(io, gsp) {
                        Ok(false) => Ok(()),
                        Ok(true) => Err(NvStatus(0x65)),
                        Err(e) => Err(e),
                    }
                })
            }
        };
        // Restore any caller-modified GSP FBIF registers ONLY when both SEC2 and GSP are confirmed
        // stopped, so a still-running SEC2 reloader cannot launch GSP against restored mappings.
        let fbif_res = match fbif_cleanup {
            Some(fbif) if sec2_quiesce.is_ok() && gsp_quiesce.is_ok() => {
                restore_fbif_regs(io, fbif)
            }
            Some(_) => Err(NvStatus(0x55)),
            None => Ok(()),
        };
        // Clear GSP MAILBOX0/MAILBOX1 only when both SEC2 and GSP are confirmed quiesced so a
        // boot-arg DMA address left by a failed resume can never be mistaken for a fresh
        // LIBOS_INTERRUPT_PROCESSOR_SUSPENDED ack.
        let clear_res = if sec2_quiesce.is_ok() && gsp_quiesce.is_ok() {
            io.write32(gsp.reg_base + flcn_off::MAILBOX0, 0)
                .and_then(|()| io.write32(gsp.reg_base + flcn_off::MAILBOX1, 0))
        } else {
            Ok(())
        };
        if let Err(cleanup_err) = sec2_quiesce.and(gsp_quiesce) {
            return Err(HsFalconExecError::Unquiesced {
                exec_err: err,
                cleanup_err,
                engine_quiesced: false,
                transcfg_restored: fbif_res.is_ok(),
            });
        }
        if let Err(cleanup_err) = clear_res {
            return Err(HsFalconExecError::Unquiesced {
                exec_err: err,
                cleanup_err,
                engine_quiesced: true,
                transcfg_restored: fbif_res.is_ok(),
            });
        }
        if let Err(cleanup_err) = fbif_res {
            return Err(HsFalconExecError::Unquiesced {
                exec_err: err,
                cleanup_err,
                engine_quiesced: true,
                transcfg_restored: false,
            });
        }
        return Err(HsFalconExecError::Quiesced(err));
    }
    Ok(())
}

/// Resumes GSP RISC-V core via SEC2 reloader using a caller-supplied boot-argument programming step.
///
/// # Precondition
/// SEC2 MUST already be halted (`CPUCTL_HALTED != 0`, e.g., after `booter_load` / `booter_reload`
/// completed) before calling this helper. If SEC2 is still running or its `CPUCTL` cannot be read,
/// this helper returns `Err(HsFalconExecError::Unquiesced { .. })` before resetting GSP or touching
/// GSP boot-argument mailboxes so a retry cannot overlap with a previous SEC2 reloader execution.
/// Note that if an earlier failure quiesced SEC2 via `reset_falcon_ga102`, SEC2's IMEM/DMEM is
/// scrubbed and `CPUCTL_HALTED` may be 0; callers must reload and halt the SEC2 booter before
/// retrying core resume.
#[inline(never)]
pub fn execute_core_resume_ga102_with<I: RegisterIo>(
    io: &mut I,
    boot_app_version: u32,
    delay_us: impl FnMut(u32),
    program_boot_args: impl FnOnce(&mut I) -> Result<(), NvStatus>,
) -> Result<(), HsFalconExecError> {
    execute_core_resume_ga102_inner(io, boot_app_version, delay_us, None, program_boot_args)
}

/// Resumes GSP RISC-V core via SEC2 reloader after `EXEC_HS_BINARY` / `EXEC_GENERIC_BOOTLOADER`
/// (`kgspExecuteCoreResume_TU102` in `kernel_gsp_falcon_tu102.c`).
#[inline(never)]
pub fn execute_core_resume_ga102(
    io: &mut impl RegisterIo,
    libos_args_dma: u64,
    boot_app_version: u32,
    delay_us: impl FnMut(u32),
) -> Result<(), HsFalconExecError> {
    let gsp = FalconRegs::GA102_GSP;
    execute_core_resume_ga102_with(io, boot_app_version, delay_us, |io| {
        io.write32(gsp.reg_base + flcn_off::MAILBOX0, libos_args_dma as u32)?;
        io.write32(
            gsp.reg_base + flcn_off::MAILBOX1,
            (libos_args_dma >> 32) as u32,
        )
    })
}

/// Handles R620 `GMCAPI_CMD_EXEC_HS_BINARY` (`0x0001_0003`) matching `kgspLoadAndExecuteHsBinary_GA102`:
/// check SEC2 halted -> wait GSP suspend -> reset GSP Falcon -> FBIF LOCAL_FB -> DMA IMEM/DMEM ->
/// BROM RSA3K -> start -> wait halt -> `execute_core_resume_ga102`.
#[inline(never)]
pub fn handle_exec_hs_binary_ga102(
    io: &mut impl RegisterIo,
    params: &GspLoadExecHsBinaryParams,
    libos_args_dma: u64,
    boot_app_version: u32,
    mut delay_us: impl FnMut(u32),
) -> Result<(), HsFalconExecError> {
    let gsp = FalconRegs::GA102_GSP;
    ensure_sec2_halted(io).map_err(unquiesced_early)?;
    wait_gsp_processor_suspended(io, 400_000, &mut delay_us).map_err(unquiesced_early)?;
    reset_falcon_ga102(io, gsp, 200_000, &mut delay_us).map_err(unquiesced_early)?;

    // GSP Falcon is now confirmed reset and idle; any error after mutating FBIF restores it
    // before returning `Quiesced`.
    let fbif_ctl_reg = gsp.fbif_base + flcn_off::FBIF_CTL;
    let transcfg_reg = gsp.fbif_base + flcn_off::FBIF_TRANSCFG0;
    let fbif_ctl = io
        .read32(fbif_ctl_reg)
        .map_err(HsFalconExecError::Quiesced)?;
    if let Err(err) = io.write32(fbif_ctl_reg, fbif_ctl | (1 << 7)) {
        return Err(restore_fbif_on_error(
            io,
            fbif_ctl_reg,
            Some(fbif_ctl),
            transcfg_reg,
            None,
            err,
        ));
    }
    let transcfg = match io.read32(transcfg_reg) {
        Ok(v) => v,
        Err(err) => {
            return Err(restore_fbif_on_error(
                io,
                fbif_ctl_reg,
                Some(fbif_ctl),
                transcfg_reg,
                None,
                err,
            ));
        }
    };
    // TARGET = LOCAL_FB (0), MEM_TYPE = PHYSICAL (1<<2), ENGINE_ID_FLAG = BAR2_FN0 (0 at bit 16)
    if let Err(err) = io.write32(transcfg_reg, (transcfg & !0x1_0007) | 4) {
        return Err(restore_fbif_on_error(
            io,
            fbif_ctl_reg,
            Some(fbif_ctl),
            transcfg_reg,
            Some(transcfg),
            err,
        ));
    }
    let dmactl = match io.read32(gsp.reg_base + flcn_off::DMACTL) {
        Ok(v) => v,
        Err(err) => {
            return Err(restore_fbif_on_error(
                io,
                fbif_ctl_reg,
                Some(fbif_ctl),
                transcfg_reg,
                Some(transcfg),
                err,
            ));
        }
    };
    if let Err(err) = io.write32(gsp.reg_base + flcn_off::DMACTL, dmactl & !1) {
        return Err(restore_fbif_on_error(
            io,
            fbif_ctl_reg,
            Some(fbif_ctl),
            transcfg_reg,
            Some(transcfg),
            err,
        ));
    }

    let (dmem_cmd, mem_off) = if params.ucode_dmem_va != u32::MAX {
        (
            flcn_off::DMATRFCMD_DMEM_SET_DMTAG_256B,
            params.ucode_dmem_va,
        )
    } else {
        (flcn_off::DMATRFCMD_DMEM_256B, 0u32)
    };
    let exec_res: Result<(), NvStatus> = (|| {
        dma_transfer_ga102(
            io,
            gsp,
            params.ucode_imem_pa,
            params.ucode_imem_va,
            params.ucode_imem_size,
            params.imem_phys_addr,
            flcn_off::DMATRFCMD_IMEM_SEC_256B,
            200_000,
            &mut delay_us,
        )?;
        dma_transfer_ga102(
            io,
            gsp,
            params.ucode_dmem_pa,
            mem_off,
            params.ucode_dmem_size,
            params.dmem_phys_addr,
            dmem_cmd,
            200_000,
            &mut delay_us,
        )?;

        io.write32(
            gsp.reg_base2 + flcn_off::BROM_PARAADDR0,
            params.hs_sig_dmem_addr,
        )?;
        io.write32(
            gsp.reg_base2 + flcn_off::BROM_ENGIDMASK,
            params.engine_id_mask,
        )?;
        io.write32(
            gsp.reg_base2 + flcn_off::BROM_CURR_UCODE_ID,
            params.ucode_id & 0xff,
        )?;
        io.write32(
            gsp.reg_base2 + flcn_off::BROM_MOD_SEL,
            flcn_off::MOD_SEL_RSA3K,
        )?;

        io.write32(
            gsp.reg_base + flcn_off::MAILBOX0,
            flcn_off::FLCN_ERR_BINARY_NOT_STARTED,
        )?;
        io.write32(gsp.reg_base + flcn_off::BOOTVEC, params.ucode_imem_va)?;
        start_falcon_cpu_tu102(io, gsp)?;
        wait_falcon_halt(io, gsp, 200_000, &mut delay_us)
    })();
    if let Err(err) = exec_res {
        // Quiesce the DMA engine and core, then restore FBIF before returning `Quiesced`.
        return Err(quiesce_falcon_on_error(
            io,
            gsp,
            Some(fbif_ctl),
            transcfg_reg,
            Some(transcfg),
            200_000,
            &mut delay_us,
            err,
        ));
    }

    execute_core_resume_ga102_inner(
        io,
        boot_app_version,
        delay_us,
        Some(FbifRestore {
            fbif_ctl_reg,
            saved_fbif_ctl: Some(fbif_ctl),
            transcfg_reg,
            saved_transcfg: Some(transcfg),
        }),
        |io| {
            io.write32(gsp.reg_base + flcn_off::MAILBOX0, libos_args_dma as u32)?;
            io.write32(
                gsp.reg_base + flcn_off::MAILBOX1,
                (libos_args_dma >> 32) as u32,
            )
        },
    )
}

/// Handles R620 `GMCAPI_CMD_EXEC_GENERIC_BOOTLOADER` (`0x0001_0002`), matching
/// `kgspLoadAndExecuteGenericBootloader_TU102` + `s_setupLoader`.
#[inline(never)]
pub fn handle_exec_generic_bootloader_ga102(
    io: &mut impl RegisterIo,
    params: &GspLoadExecGenericBootloaderParams,
    bl_desc: &GenericBlDesc,
    bl_img: &[u8],
    libos_args_dma: u64,
    boot_app_version: u32,
    mut delay_us: impl FnMut(u32),
) -> Result<(), HsFalconExecError> {
    let gsp = FalconRegs::GA102_GSP;
    if params.ctx_dma >= 8 {
        return Err(HsFalconExecError::InvalidInput(NvStatus::INVALID_ARGUMENT));
    }
    let target = match (params.addr_space, params.cpu_cache_attrib) {
        (2, _) => 0u32, // ADDR_FBMEM -> LOCAL_FB
        (1, 0) => 1u32, // ADDR_SYSMEM, CACHED -> COHERENT_SYSMEM
        (1, 1) => 2u32, // ADDR_SYSMEM, UNCACHED -> NONCOHERENT_SYSMEM
        _ => return Err(HsFalconExecError::InvalidInput(NvStatus::INVALID_ARGUMENT)),
    };
    let bl_size = bl_desc
        .bl_code_size
        .checked_add(0xff)
        .map(|v| v & !0xff)
        .ok_or(HsFalconExecError::InvalidInput(NvStatus::INVALID_ARGUMENT))?;
    if bl_img.len() < bl_size as usize {
        return Err(HsFalconExecError::InvalidInput(NvStatus::INVALID_ARGUMENT));
    }
    if bl_desc.bl_dmem_desc_load_off != 0 || bl_desc.bl_code_offset != 0 {
        return Err(HsFalconExecError::InvalidInput(NvStatus::INVALID_ARGUMENT));
    }

    ensure_sec2_halted(io).map_err(unquiesced_early)?;
    wait_gsp_processor_suspended(io, 400_000, &mut delay_us).map_err(unquiesced_early)?;
    reset_falcon_ga102(io, gsp, 200_000, &mut delay_us).map_err(unquiesced_early)?;

    // GSP Falcon is now confirmed reset and idle; any error after mutating FBIF restores it
    // before returning `Quiesced`.
    let fbif_ctl_reg = gsp.fbif_base + flcn_off::FBIF_CTL;
    let transcfg_reg = gsp.fbif_base + params.ctx_dma * 4;
    let fbif_ctl = io
        .read32(fbif_ctl_reg)
        .map_err(HsFalconExecError::Quiesced)?;
    if let Err(err) = io.write32(fbif_ctl_reg, fbif_ctl | (1 << 7)) {
        return Err(restore_fbif_on_error(
            io,
            fbif_ctl_reg,
            Some(fbif_ctl),
            transcfg_reg,
            None,
            err,
        ));
    }
    let dmactl = match io.read32(gsp.reg_base + flcn_off::DMACTL) {
        Ok(v) => v,
        Err(err) => {
            return Err(restore_fbif_on_error(
                io,
                fbif_ctl_reg,
                Some(fbif_ctl),
                transcfg_reg,
                None,
                err,
            ));
        }
    };
    if let Err(err) = io.write32(gsp.reg_base + flcn_off::DMACTL, dmactl & !1) {
        return Err(restore_fbif_on_error(
            io,
            fbif_ctl_reg,
            Some(fbif_ctl),
            transcfg_reg,
            None,
            err,
        ));
    }

    let saved_transcfg = match io.read32(transcfg_reg) {
        Ok(v) => v,
        Err(err) => {
            return Err(restore_fbif_on_error(
                io,
                fbif_ctl_reg,
                Some(fbif_ctl),
                transcfg_reg,
                None,
                err,
            ));
        }
    };
    if let Err(err) = io.write32(transcfg_reg, (saved_transcfg & !7) | target | 4) {
        return Err(restore_fbif_on_error(
            io,
            fbif_ctl_reg,
            Some(fbif_ctl),
            transcfg_reg,
            Some(saved_transcfg),
            err,
        ));
    }

    let mut cpu_started = false;
    let bl_res: Result<(), NvStatus> = (|| {
        // Copy 84-byte RM_FLCN_BL_DMEM_DESC to DMEM offset 0 via DMEMC/DMEMD(0)
        io.write32(gsp.reg_base + flcn_off::DMEMC_0, 1 << 24)?; // AINCW=1, addr=0
        for w in 0..21usize {
            io.write32(
                gsp.reg_base + flcn_off::DMEMD_0,
                idx::u32(&params.dmem_desc, w * 4),
            )?;
        }

        // Load generic bootloader image at top of IMEM
        let hwcfg = io.read32(gsp.reg_base + flcn_off::HWCFG)?;
        let imem_size_blk = hwcfg & 0x1ff;
        let bl_blks = bl_size >> 8;
        let imem_dst_blk = imem_size_blk
            .checked_sub(bl_blks)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        let virt_addr = bl_desc.bl_start_tag << 8;
        let imem_dst = imem_dst_blk << 8;
        io.write32(
            gsp.reg_base + flcn_off::IMEMC_0,
            (imem_dst & 0xffec) | (1 << 24),
        )?;
        let num_words = (bl_size as usize) >> 2;
        let mut tag = bl_desc.bl_start_tag;
        for word_idx in 0..num_words {
            if (word_idx & 0x3f) == 0 {
                io.write32(gsp.reg_base + flcn_off::IMEMT_0, tag & 0xffff)?;
                tag = tag.wrapping_add(1);
            }
            io.write32(
                gsp.reg_base + flcn_off::IMEMD_0,
                idx::u32(bl_img, word_idx * 4),
            )?;
        }
        io.write32(gsp.reg_base + flcn_off::BOOTVEC, virt_addr)?;
        io.write32(
            gsp.reg_base + flcn_off::MAILBOX0,
            flcn_off::FLCN_ERR_BINARY_NOT_STARTED,
        )?;
        cpu_started = true;
        start_falcon_cpu_tu102(io, gsp)?;
        wait_falcon_halt(io, gsp, 200_000, &mut delay_us)?;
        Ok(())
    })();

    if let Err(err) = bl_res {
        // Quiesce the Falcon before restoring `transcfg_reg` and `FBIF_CTL` so a timed-out
        // or partially started core cannot issue DMA against the restored mapping.
        if cpu_started {
            if let Err(cleanup_err) = reset_falcon_ga102(io, gsp, 200_000, &mut delay_us) {
                return Err(HsFalconExecError::Unquiesced {
                    exec_err: err,
                    cleanup_err,
                    engine_quiesced: false,
                    transcfg_restored: false,
                });
            }
        }
        return Err(restore_fbif_on_error(
            io,
            fbif_ctl_reg,
            Some(fbif_ctl),
            transcfg_reg,
            Some(saved_transcfg),
            err,
        ));
    }
    if let Err(cleanup_err) = io.write32(transcfg_reg, saved_transcfg) {
        return Err(HsFalconExecError::Unquiesced {
            exec_err: cleanup_err,
            cleanup_err,
            engine_quiesced: true,
            transcfg_restored: false,
        });
    }

    execute_core_resume_ga102_inner(
        io,
        boot_app_version,
        delay_us,
        Some(FbifRestore {
            fbif_ctl_reg,
            saved_fbif_ctl: Some(fbif_ctl),
            transcfg_reg,
            saved_transcfg: None,
        }),
        |io| {
            io.write32(gsp.reg_base + flcn_off::MAILBOX0, libos_args_dma as u32)?;
            io.write32(
                gsp.reg_base + flcn_off::MAILBOX1,
                (libos_args_dma >> 32) as u32,
            )
        },
    )
}

// ============================================================================
// VBIOS FWSEC-FRTS / FWSEC-SB extraction & DMEMMAPPER patching (GA102/GA106)
// ============================================================================

/// Parsed GA102/GA106 VBIOS FWSEC (`FALCON_UCODE_DESC_V3_44`) descriptor & payload offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FwsecVbiosDesc {
    pub desc_offset: usize,
    pub sig_count: u8,
    pub sig_versions: u16,
    pub ucode_id: u8,
    pub engine_id_mask: u16,
    pub pkc_data_offset: u32,
    pub interface_offset: u32,
    pub imem_phys_base: u32,
    pub imem_load_size: u32,
    pub imem_virt_base: u32,
    pub dmem_phys_base: u32,
    pub dmem_load_size: u32,
    pub image_offset: usize,
    pub image_size: usize,
    pub sigs_offset: usize,
    pub sig_entry_size: usize,
}

/// Decodes usable VRAM size in bytes from `NV_PFB_PRI_MMU_LOCAL_MEMORY_RANGE` (`0x100ce0`),
/// matching `kmemsysReadUsableFbSize_GP102`.
pub const fn decode_usable_fb_size_gp102(local_mem_range: u32) -> u64 {
    let lower_mag = ((local_mem_range >> 4) & 0x3f) as u64;
    let lower_scale = (local_mem_range & 0x0f) + 20;
    let mut bytes = lower_mag << lower_scale;
    if (local_mem_range & (1 << 30)) != 0 {
        bytes = (bytes & !0xf) - (bytes >> 4);
    }
    bytes
}

/// Scans a raw VBIOS ROM image (starting at `bios_start`, after any `NVGI` prefix) for
/// the GA102/GA106 FWSEC (`AppID = 0x85` or `0x05`, `V3_44`) ucode via PCI Expansion ROM
/// (`PCIR`/`NPDS`/`RGIS` + `NPDE`, `codeType = 0xe0`) + BIT `FALCON_DATA` (`0x70`) +
/// `FalconUcodeTable`.
#[inline(never)]
pub fn parse_fwsec_from_vbios(vbios: &[u8]) -> Result<FwsecVbiosDesc, NvStatus> {
    if vbios.len() < 0x100 {
        return Err(NvStatus(0x25));
    }
    let sig0 = idx::u16(vbios, 0);
    if sig0 != 0xaa55 && sig0 != 0x4e56 && sig0 != 0xbb77 {
        return Err(NvStatus(0x25));
    }

    let mut off = 0usize;
    let mut e0_off = 0usize;
    let mut first_x86_size = 0usize;
    let mut img0_end = vbios.len();
    for img_idx in 0..16 {
        if off + 0x1c > vbios.len() {
            break;
        }
        let pcir_rel = usize::from(idx::u16(vbios, off + 0x18));
        let pcir = off.saturating_add(pcir_rel);
        if pcir + 0x18 > vbios.len() {
            break;
        }
        let sig = idx::u32(vbios, pcir);
        if sig != 0x5249_4350 && sig != 0x5344_504e && sig != 0x5349_4752 {
            break;
        }
        let mut last_img = (vbios[pcir + 0x15] >> 7) & 1;
        let mut img_blocks = idx::u16(vbios, pcir + 0x10);
        let pcir_len = usize::from(idx::u16(vbios, pcir + 0x0a));

        let npde = (pcir + pcir_len + 0xf) & !0xf;
        if npde + 0x0a <= vbios.len() && idx::u32(vbios, npde) == 0x4544_504e {
            let npde_rev = idx::u16(vbios, npde + 4);
            if npde_rev == 0x0100 || npde_rev == 0x0101 {
                let npde_len = idx::u16(vbios, npde + 6);
                let npde_sub = idx::u16(vbios, npde + 8);
                if npde_len > 0x0a && npde + 0x0b <= vbios.len() {
                    last_img = (vbios[npde + 0x0a] >> 7) & 1;
                    img_blocks = npde_sub;
                } else {
                    if img_blocks > npde_sub {
                        last_img = 0;
                    }
                    img_blocks = npde_sub;
                }
            }
        }

        let code_type = vbios[pcir + 0x14];
        let img_len = usize::from(img_blocks) << 9;
        if img_idx == 0 {
            img0_end = (off + img_len).min(vbios.len());
        }
        if e0_off == 0 && code_type == 0xe0 {
            e0_off = off;
        } else if first_x86_size == 0 && code_type == 0x00 {
            first_x86_size = img_len;
        }
        if img_len == 0 || last_img != 0 {
            break;
        }
        off = off.saturating_add(img_len);
    }
    let expansion_rom_off = if e0_off != 0 && first_x86_size != 0 && e0_off >= first_x86_size {
        e0_off - first_x86_size
    } else {
        0
    };

    let mut bit_off = None;
    let scan_end = img0_end.saturating_sub(12);
    let mut p = 0usize;
    while p <= scan_end {
        if vbios[p] == 0xff
            && vbios[p + 1] == 0xb8
            && vbios[p + 2] == b'B'
            && vbios[p + 3] == b'I'
            && vbios[p + 4] == b'T'
            && vbios[p + 5] == 0
        {
            bit_off = Some(p);
            break;
        }
        p += 1;
    }
    let bit = bit_off.ok_or(NvStatus(0x25))?;
    let hdr_size = usize::from(vbios[bit + 8]);
    let tok_size = usize::from(vbios[bit + 9]);
    let tok_entries = usize::from(vbios[bit + 10]);
    if tok_size < 6 || bit + hdr_size + tok_entries * tok_size > vbios.len() {
        return Err(NvStatus(0x25));
    }

    let mut falcon_data_ptr: Option<usize> = None;
    for i in 0..tok_entries {
        let t = bit + hdr_size + i * tok_size;
        let id = vbios[t];
        let data_size = usize::from(idx::u16(vbios, t + 2));
        let data_ptr = usize::from(idx::u16(vbios, t + 4));
        if id == 0x70 && data_size >= 4 && data_ptr + 4 <= vbios.len() {
            falcon_data_ptr = Some(idx::u32(vbios, data_ptr) as usize);
            break;
        }
    }
    let ucode_table_rel = falcon_data_ptr.ok_or(NvStatus(0x25))?;
    let ucode_table = expansion_rom_off
        .checked_add(ucode_table_rel)
        .ok_or(NvStatus(0x25))?;
    if ucode_table + 6 > vbios.len() {
        return Err(NvStatus(0x25));
    }

    let tbl_hdr_sz = usize::from(vbios[ucode_table + 1]);
    let entry_sz = usize::from(vbios[ucode_table + 2]);
    let entry_cnt = usize::from(vbios[ucode_table + 3]);
    if entry_sz < 6 || ucode_table + tbl_hdr_sz + entry_cnt * entry_sz > vbios.len() {
        return Err(NvStatus(0x25));
    }

    let mut fwsec_desc_rel: Option<usize> = None;
    for i in 0..entry_cnt {
        let e = ucode_table + tbl_hdr_sz + i * entry_sz;
        let app_id = vbios[e];
        if app_id == 0x85 || app_id == 0x05 {
            let rel = idx::u32(vbios, e + 2) as usize;
            let Some(d) = expansion_rom_off.checked_add(rel) else {
                continue;
            };
            if d.checked_add(44).is_none_or(|end| end > vbios.len()) {
                continue;
            }
            let hdr = idx::u32(vbios, d);
            if (hdr & 1) == 0 || ((hdr >> 8) & 0xff) != 3 || (hdr >> 16) < 44 {
                continue;
            }
            fwsec_desc_rel = Some(rel);
            if app_id == 0x85 {
                break;
            }
        }
    }
    let desc_off = expansion_rom_off
        .checked_add(fwsec_desc_rel.ok_or(NvStatus(0x25))?)
        .ok_or(NvStatus(0x25))?;
    if desc_off + 44 > vbios.len() {
        return Err(NvStatus(0x25));
    }

    let v_desc = idx::u32(vbios, desc_off);
    let flags_ver = (v_desc & 0xff) as u8;
    let desc_ver = ((v_desc >> 8) & 0xff) as u8;
    let desc_sz = ((v_desc >> 16) & 0xffff) as usize;
    if (flags_ver & 1) == 0 || desc_ver != 3 || desc_sz < 44 {
        return Err(NvStatus(0x25));
    }
    let stored_size = idx::u32(vbios, desc_off + 0x04) as usize;
    let pkc_data_offset = idx::u32(vbios, desc_off + 0x08);
    let interface_offset = idx::u32(vbios, desc_off + 0x0c);
    let imem_phys_base = idx::u32(vbios, desc_off + 0x10);
    let imem_load_size = idx::u32(vbios, desc_off + 0x14);
    let imem_virt_base = idx::u32(vbios, desc_off + 0x18);
    let dmem_phys_base = idx::u32(vbios, desc_off + 0x1c);
    let dmem_load_size = idx::u32(vbios, desc_off + 0x20);
    let engine_id_mask = idx::u16(vbios, desc_off + 0x24);
    let ucode_id = vbios[desc_off + 0x26];
    let sig_count = vbios[desc_off + 0x27];
    let sig_versions = idx::u16(vbios, desc_off + 0x28);

    let sig_entry_size = 384usize;
    let sigs_offset = desc_off + 44;
    let sigs_total = desc_sz - 44;
    let image_offset = desc_off + desc_sz;
    let aligned_size = (stored_size + 0xff) & !0xff;
    if sigs_total < usize::from(sig_count) * sig_entry_size
        || (imem_load_size & 0xff) != 0
        || image_offset + aligned_size > vbios.len()
        || (imem_load_size as usize) + (dmem_load_size as usize) > aligned_size
    {
        return Err(NvStatus(0x25));
    }

    Ok(FwsecVbiosDesc {
        desc_offset: desc_off,
        sig_count,
        sig_versions,
        ucode_id,
        engine_id_mask,
        pkc_data_offset,
        interface_offset,
        imem_phys_base,
        imem_load_size,
        imem_virt_base,
        dmem_phys_base,
        dmem_load_size,
        image_offset,
        image_size: aligned_size,
        sigs_offset,
        sig_entry_size,
    })
}

/// Patches the RSA-3K signature AND `DMEMMAPPER` command into a mutable copy of the FWSEC
/// ucode image (`kern_vbios_tu102.c`):
/// - `frts = Some((frts_offset, frts_size))`: `init_cmd = 0x15` (`FWSEC-FRTS`, 48-byte payload)
/// - `frts = None`: `init_cmd = 0x19` (`FWSEC-SB`, 24-byte `read_vbios` payload)
#[inline(never)]
pub fn patch_fwsec_image(
    fwsec_img: &mut [u8],
    vbios: &[u8],
    desc: &FwsecVbiosDesc,
    fuse_ver: u32,
    frts: Option<(u64, u64)>,
) -> Result<(), NvStatus> {
    let imem_sz = desc.imem_load_size as usize;
    let dmem_sz = desc.dmem_load_size as usize;
    let img_end = imem_sz.checked_add(dmem_sz).ok_or(NvStatus(0x25))?;
    if fwsec_img.len() < img_end {
        return Err(NvStatus(0x25));
    }
    let dmem = &mut fwsec_img[imem_sz..img_end];

    if fuse_ver >= 16 {
        return Err(NvStatus(0x5b));
    }
    let bit = 1u16 << fuse_ver;
    if (desc.sig_versions & bit) == 0 {
        return Err(NvStatus(0x5b));
    }
    let sig_idx = (desc.sig_versions & (bit - 1)).count_ones() as usize;
    if sig_idx >= usize::from(desc.sig_count) {
        return Err(NvStatus(0x5b));
    }
    let sig_delta = sig_idx
        .checked_mul(desc.sig_entry_size)
        .ok_or(NvStatus(0x25))?;
    let src_sig_off = desc
        .sigs_offset
        .checked_add(sig_delta)
        .ok_or(NvStatus(0x25))?;
    let pkc_off = desc.pkc_data_offset as usize;
    let pkc_end = pkc_off
        .checked_add(desc.sig_entry_size)
        .ok_or(NvStatus(0x25))?;
    let src_end = src_sig_off
        .checked_add(desc.sig_entry_size)
        .ok_or(NvStatus(0x25))?;
    if pkc_end > dmem.len() || src_end > vbios.len() {
        return Err(NvStatus(0x25));
    }
    idx::copy(&mut dmem[pkc_off..pkc_end], &vbios[src_sig_off..src_end]);

    let if_off = desc.interface_offset as usize;
    if if_off.checked_add(4).is_none_or(|end| end > dmem.len()) {
        return Err(NvStatus(0x37));
    }
    let count = usize::from(dmem[if_off + 3]);
    let if_end = if_off
        .checked_add(4)
        .and_then(|v| v.checked_add(count.checked_mul(8)?))
        .ok_or(NvStatus(0x25))?;
    if count < 2 || if_end > dmem.len() {
        return Err(NvStatus(0x25));
    }
    let mut dmap_off: Option<usize> = None;
    for i in 0..count {
        let e = if_off + 4 + i * 8;
        if idx::u32(dmem, e) == 4 {
            dmap_off = Some(idx::u32(dmem, e + 4) as usize);
        }
    }
    let dmap = dmap_off.ok_or(NvStatus(0x37))?;
    if dmap.checked_add(0x40).is_none_or(|end| end > dmem.len()) {
        return Err(NvStatus(0x37));
    }

    let (init_cmd, payload_bytes) = if frts.is_some() {
        (0x15u32, 0x30usize)
    } else {
        (0x19u32, 0x18usize)
    };
    let init_cmd_off = dmap + 0x2c;
    let init_cmd_end = init_cmd_off + 4;
    let cmd_off = idx::u32(dmem, dmap + 0x08) as usize;
    let cmd_end = cmd_off.checked_add(payload_bytes).ok_or(NvStatus(0x37))?;
    let overlaps = |a_start: usize, a_end: usize, b_start: usize, b_end: usize| {
        a_start < b_end && b_start < a_end
    };
    if cmd_end > dmem.len()
        || overlaps(cmd_off, cmd_end, init_cmd_off, init_cmd_end)
        || overlaps(cmd_off, cmd_end, pkc_off, pkc_end)
    {
        return Err(NvStatus(0x37));
    }
    idx::put_u32(dmem, init_cmd_off, init_cmd);
    idx::put_u32(dmem, cmd_off, 1); // read_vbios.version = 1
    idx::put_u32(dmem, cmd_off + 0x04, 0x18); // read_vbios.size = 24
    idx::put_u32(dmem, cmd_off + 0x08, 0); // gfw_image_offset = 0
    idx::put_u32(dmem, cmd_off + 0x0c, 0); // gfw_image_size = 0
    idx::put_u32(dmem, cmd_off + 0x10, 0); // reserved
    idx::put_u32(dmem, cmd_off + 0x14, 2); // flags = 2
    if let Some((frts_offset, frts_size)) = frts {
        idx::put_u32(dmem, cmd_off + 0x18, 1); // frts_region.version = 1
        idx::put_u32(dmem, cmd_off + 0x1c, 0x14); // frts_region.size = 20
        idx::put_u32(dmem, cmd_off + 0x20, (frts_offset >> 12) as u32);
        idx::put_u32(dmem, cmd_off + 0x24, (frts_size >> 12) as u32);
        idx::put_u32(dmem, cmd_off + 0x28, 2); // media_type = FB (2)
        idx::put_u32(dmem, cmd_off + 0x2c, 0);
    }
    Ok(())
}

/// Patches the RSA-3K signature AND the `DMEMMAPPER` `FRTS` (`0x15`) 48-byte command.
#[inline(never)]
pub fn patch_fwsec_frts_image(
    fwsec_img: &mut [u8],
    vbios: &[u8],
    desc: &FwsecVbiosDesc,
    fuse_ver: u32,
    frts_offset: u64,
    frts_size: u64,
) -> Result<(), NvStatus> {
    patch_fwsec_image(
        fwsec_img,
        vbios,
        desc,
        fuse_ver,
        Some((frts_offset, frts_size)),
    )
}

/// Patches the RSA-3K signature AND the `DMEMMAPPER` `SB` (`0x19`) 24-byte command.
#[inline(never)]
pub fn patch_fwsec_sb_image(
    fwsec_img: &mut [u8],
    vbios: &[u8],
    desc: &FwsecVbiosDesc,
    fuse_ver: u32,
) -> Result<(), NvStatus> {
    patch_fwsec_image(fwsec_img, vbios, desc, fuse_ver, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::{collections::BTreeMap, vec, vec::Vec};

    #[derive(Clone)]
    struct MockFalconIo {
        regs: BTreeMap<u32, u32>,
        writes: Vec<(u32, u32)>,
        dmatrf_reads: u32,
    }

    impl MockFalconIo {
        fn new() -> Self {
            Self {
                regs: BTreeMap::new(),
                writes: Vec::new(),
                dmatrf_reads: 0,
            }
        }
    }

    impl RegisterIo for MockFalconIo {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::DMATRFCMD
                || offset == FalconRegs::GA102_GSP.reg_base + flcn_off::DMATRFCMD
            {
                self.dmatrf_reads += 1;
                return Ok(flcn_off::DMATRFCMD_IDLE);
            }
            if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL
                || offset == FalconRegs::GA102_GSP.reg_base + flcn_off::CPUCTL
            {
                let v = *self.regs.get(&offset).unwrap_or(&0);
                if (v & flcn_off::CPUCTL_STARTCPU) != 0 {
                    return Ok(v | flcn_off::CPUCTL_HALTED);
                }
                return Ok(v);
            }
            Ok(*self.regs.get(&offset).unwrap_or(&0))
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.regs.insert(offset, value);
            self.writes.push((offset, value));
            Ok(())
        }
    }

    #[test]
    fn boot_pack_parser_validates_nvrsgb01_and_sec2_bl() {
        let mut pack = vec![0u8; BOOT_PACK_HEADER_BYTES + 2 * BOOT_PACK_ENTRY_BYTES + 32];
        pack[0..8].copy_from_slice(&BOOT_PACK_MAGIC);
        idx::put_u32(&mut pack, 0x08, 1);
        idx::put_u32(&mut pack, 0x0c, pack_chip::GA102);
        idx::put_u32(&mut pack, 0x10, 2);
        let data0_off = BOOT_PACK_HEADER_BYTES + 2 * BOOT_PACK_ENTRY_BYTES;
        idx::put_u32(&mut pack, BOOT_PACK_HEADER_BYTES, pack_kind::SEC2_BL_DESC);
        idx::put_u32(&mut pack, BOOT_PACK_HEADER_BYTES + 4, data0_off as u32);
        idx::put_u32(&mut pack, BOOT_PACK_HEADER_BYTES + 8, 24);
        idx::put_u32(&mut pack, data0_off, 0xfd);
        idx::put_u32(&mut pack, data0_off + 8, 0);
        idx::put_u32(&mut pack, data0_off + 12, 0x200);
        idx::put_u32(&mut pack, data0_off + 16, 0x200);
        idx::put_u32(&mut pack, data0_off + 20, 0x100);

        idx::put_u32(
            &mut pack,
            BOOT_PACK_HEADER_BYTES + 16,
            pack_kind::LOAD_PATCH_LOC,
        );
        idx::put_u32(
            &mut pack,
            BOOT_PACK_HEADER_BYTES + 20,
            (data0_off + 24) as u32,
        );
        idx::put_u32(&mut pack, BOOT_PACK_HEADER_BYTES + 24, 4);
        idx::put_u32(&mut pack, data0_off + 24, 0x8c10);

        let parsed = GspBootPack::parse(&pack).unwrap();
        assert_eq!(parsed.chip_id, pack_chip::GA102);
        assert_eq!(parsed.count(), 2);
        let bl = GenericBlDesc::parse(parsed.section(pack_kind::SEC2_BL_DESC).unwrap()).unwrap();
        assert_eq!(bl.bl_start_tag, 0xfd);
        assert_eq!(bl.bl_code_size, 0x200);
        assert_eq!(
            idx::u32(parsed.section(pack_kind::LOAD_PATCH_LOC).unwrap(), 0),
            0x8c10
        );

        // Corrupt magic fails
        pack[0] = b'X';
        assert!(GspBootPack::parse(&pack).is_err());
    }

    #[test]
    fn booter_signature_patch_matches_fuse_formula() {
        let mut img = vec![0u8; 0x9000];
        let mut sigs = vec![0u8; 768];
        for b in &mut sigs[0..384] {
            *b = 0x11;
        }
        for b in &mut sigs[384..768] {
            *b = 0x22;
        }
        let n = patch_booter_signature(&mut img, &sigs, 2, 0x8c10, 1).unwrap();
        assert_eq!(n, 384);
        assert_eq!(img[0x8c10], 0x11);
        patch_booter_signature(&mut img, &sigs, 2, 0x8c10, 0).unwrap();
        assert_eq!(img[0x8c10], 0x22);
        assert_eq!(
            patch_booter_signature(&mut img, &sigs, 2, 0x8c10, 2),
            Err(NvStatus(0x5b))
        );
    }

    #[test]
    fn fuse_version_and_hs_falcon_exec_match_ga102_620() {
        let mut io = MockFalconIo::new();
        io.regs.insert(NV_FUSE_OPT_SECURE_GSP_DEBUG_DIS, 1);
        io.regs.insert(NV_FUSE_OPT_FPF_GSP_UCODE_BASE + 3 * 4, 0x3);
        io.regs.insert(NV_FUSE_OPT_FPF_SEC2_UCODE_BASE + 3 * 4, 0x1);
        assert!(!is_debug_mode_ga100(&mut io).unwrap());
        assert_eq!(read_gsp_ucode_fuse_version_ga100(&mut io, 3).unwrap(), 2);
        assert_eq!(read_sec2_ucode_fuse_version_ga100(&mut io, 3).unwrap(), 1);

        io.regs.insert(
            FalconRegs::GA102_GSP.reg_base + flcn_off::HWCFG2,
            flcn_off::HWCFG2_RESET_READY | flcn_off::HWCFG2_RISCV,
        );
        reset_into_riscv_ga102(&mut io, FalconRegs::GA102_GSP, 16, |_| {}).unwrap();
        assert_eq!(
            io.regs
                .get(&(FalconRegs::GA102_GSP.reg_base2 + flcn_off::RISCV_BCR_CTRL)),
            Some(&0x111)
        );

        let hdr = BooterHeader {
            os_code_offset: 0,
            os_code_size: 0x100,
            os_data_offset: 0x8c00,
            os_data_size: 0x6200,
            num_apps: 1,
            app_code_offset: 0x100,
            app_code_size: 0x8b00,
            app_data_offset: 0x100,
            app_data_size: 0,
        };
        let meta = BooterPatchMeta {
            fuse_ver: 1,
            engine_id: 1,
            ucode_id: 3,
        };
        let params = HsFalconExecParams::from_booter(
            0x0000_0001_2000_0000,
            &hdr,
            &meta,
            0x8c10,
            0xdead_0000,
            0x0000_0001,
        );
        assert_eq!(params.pkc_data_offset, 0x10);
        let out =
            execute_hs_falcon_ga102(&mut io, FalconRegs::GA102_SEC2, &params, |_| {}).unwrap();
        assert_eq!(out.mailbox0, 0xdead_0000);
        assert_eq!(out.mailbox1, 0x0000_0001);
        assert_eq!(io.regs[&(0x0084_1000 + flcn_off::BROM_PARAADDR0)], 0x10);
        assert_eq!(io.regs[&(0x0084_1000 + flcn_off::BROM_ENGIDMASK)], 1);
        assert_eq!(io.regs[&(0x0084_1000 + flcn_off::BROM_CURR_UCODE_ID)], 3);
        assert_eq!(io.regs[&(0x0084_1000 + flcn_off::BROM_MOD_SEL)], 1);
    }

    #[test]
    fn exec_hs_binary_and_generic_bootloader_gmcapi_dispatch_work() {
        let mut io = MockFalconIo::new();
        io.regs.insert(
            FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0,
            0x8000_0000,
        );
        io.regs.insert(
            NV_PGC6_BSI_SECURE_SCRATCH_14,
            NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE,
        );
        io.regs.insert(
            FalconRegs::GA102_GSP.reg_base2 + flcn_off::RISCV_CPUCTL,
            flcn_off::RISCV_CPUCTL_ACTIVE_STAT,
        );
        io.regs.insert(
            FalconRegs::GA102_GSP.reg_base + flcn_off::HWCFG,
            0x100, // 256 IMEM blocks
        );
        io.regs.insert(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL,
            flcn_off::CPUCTL_HALTED, // SEC2 halted after booter_load
        );
        let mut hs_buf = [0u8; 80];
        hs_buf[0..8].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        hs_buf[8..16].copy_from_slice(&0x1_0001_0000u64.to_le_bytes());
        idx::put_u32(&mut hs_buf, 32, 0x100);
        idx::put_u32(&mut hs_buf, 40, 0x200);
        idx::put_u32(&mut hs_buf, 44, u32::MAX);
        idx::put_u32(&mut hs_buf, 52, 0x200);
        idx::put_u32(&mut hs_buf, 56, 0x40);
        idx::put_u32(&mut hs_buf, 60, 1);
        idx::put_u32(&mut hs_buf, 64, 5);
        let hs = GspLoadExecHsBinaryParams::parse(&hs_buf).unwrap();
        handle_exec_hs_binary_ga102(&mut io, &hs, 0x2_0000_0000, 0x42, |_| {}).unwrap();
        assert_eq!(io.regs[&(0x0011_1000 + flcn_off::BROM_CURR_UCODE_ID)], 5);
        assert_eq!(io.regs[&(0x0011_0000 + flcn_off::FALCON_OS)], 0x42);

        // Re-arm GSP suspend signal in MAILBOX0 before next GMCAPI command.
        io.regs.insert(
            FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0,
            0x8000_0000,
        );
        let mut bl_buf = [0u8; 112];
        idx::put_u32(&mut bl_buf, 32, 4); // ctxDma = 4
        idx::put_u32(&mut bl_buf, 84, 84); // dmemDescSize
        idx::put_u32(&mut bl_buf, 88, 2); // ADDR_FBMEM
        idx::put_u32(&mut bl_buf, 92, 1); // UNCACHED
        let bl_params = GspLoadExecGenericBootloaderParams::parse(&bl_buf).unwrap();
        let bl_desc = GenericBlDesc {
            bl_start_tag: 0xfd,
            bl_dmem_desc_load_off: 0,
            bl_code_offset: 0,
            bl_code_size: 0x200,
            bl_data_offset: 0x200,
            bl_data_size: 0x100,
        };
        let bl_img = [0xa5u8; 768];
        handle_exec_generic_bootloader_ga102(
            &mut io,
            &bl_params,
            &bl_desc,
            &bl_img,
            0x2_0000_0000,
            0x43,
            |_| {},
        )
        .unwrap();
        assert_eq!(io.regs[&(0x0011_0000 + flcn_off::FALCON_OS)], 0x43);

        // Overflowing bl_code_size must be rejected before alignment/loading.
        let mut bad_desc = bl_desc;
        bad_desc.bl_code_size = u32::MAX;
        assert_eq!(
            handle_exec_generic_bootloader_ga102(
                &mut io,
                &bl_params,
                &bad_desc,
                &bl_img,
                0x2_0000_0000,
                0x43,
                |_| {},
            ),
            Err(HsFalconExecError::InvalidInput(NvStatus::INVALID_ARGUMENT))
        );

        // If wait_falcon_halt times out, Falcon must be reset and transcfg restored.
        let mut timeout_io = MockFalconIo::new();
        timeout_io.regs.insert(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL,
            flcn_off::CPUCTL_HALTED,
        );
        timeout_io.regs.insert(
            FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0,
            0x8000_0000,
        );
        timeout_io
            .regs
            .insert(FalconRegs::GA102_GSP.reg_base + flcn_off::HWCFG, 0x100);
        let transcfg_reg = FalconRegs::GA102_GSP.fbif_base + bl_params.ctx_dma * 4;
        timeout_io.regs.insert(transcfg_reg, 0x1234_0002);
        // Let STARTCPU succeed and force wait_falcon_halt to time out (CPUCTL_HALTED stays clear).
        struct HaltFailIo {
            inner: MockFalconIo,
            transcfg_reg: u32,
            fail_reset_after_start: bool,
            started: bool,
        }
        impl RegisterIo for HaltFailIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == FalconRegs::GA102_GSP.reg_base + flcn_off::CPUCTL {
                    return Ok(0);
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == FalconRegs::GA102_GSP.reg_base + flcn_off::CPUCTL
                    && value == flcn_off::CPUCTL_STARTCPU
                {
                    self.started = true;
                }
                if self.fail_reset_after_start
                    && self.started
                    && offset == FalconRegs::GA102_GSP.reg_base + flcn_off::ENGINE
                {
                    return Err(NvStatus(0x65));
                }
                self.inner.write32(offset, value)
            }
        }
        let mut hio = HaltFailIo {
            inner: timeout_io,
            transcfg_reg,
            fail_reset_after_start: false,
            started: false,
        };
        assert_eq!(
            handle_exec_generic_bootloader_ga102(
                &mut hio,
                &bl_params,
                &bl_desc,
                &bl_img,
                0x2_0000_0000,
                0x43,
                |_| {},
            ),
            Err(HsFalconExecError::Quiesced(NvStatus(0x65)))
        );
        assert!(hio.started);
        assert_eq!(hio.inner.regs[&hio.transcfg_reg], 0x1234_0002);
        let start_idx = hio
            .inner
            .writes
            .iter()
            .position(|&(r, v)| {
                r == FalconRegs::GA102_GSP.reg_base + flcn_off::CPUCTL
                    && v == flcn_off::CPUCTL_STARTCPU
            })
            .expect("STARTCPU write must occur");
        let reset_idx = hio
            .inner
            .writes
            .iter()
            .enumerate()
            .skip(start_idx + 1)
            .find(|&(_, &(r, v))| {
                r == FalconRegs::GA102_GSP.reg_base + flcn_off::ENGINE && (v & 1) != 0
            })
            .map(|(i, _)| i)
            .expect("Falcon reset must occur after halt timeout");
        let restore_idx = hio
            .inner
            .writes
            .iter()
            .enumerate()
            .skip(start_idx + 1)
            .find(|&(_, &(r, v))| r == transcfg_reg && v == 0x1234_0002)
            .map(|(i, _)| i)
            .expect("transcfg_reg must be restored after reset");
        assert!(start_idx < reset_idx && reset_idx < restore_idx);

        // If quiesce reset fails after STARTCPU + halt timeout, transcfg_reg must NOT be restored
        // and the error must explicitly report Unquiesced { engine_quiesced: false, transcfg_restored: false }.
        let mut reset_fail_io = MockFalconIo::new();
        reset_fail_io.regs.insert(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL,
            flcn_off::CPUCTL_HALTED,
        );
        reset_fail_io.regs.insert(
            FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0,
            0x8000_0000,
        );
        reset_fail_io
            .regs
            .insert(FalconRegs::GA102_GSP.reg_base + flcn_off::HWCFG, 0x100);
        reset_fail_io.regs.insert(transcfg_reg, 0x1234_0002);
        let mut rfio = HaltFailIo {
            inner: reset_fail_io,
            transcfg_reg,
            fail_reset_after_start: true,
            started: false,
        };
        assert_eq!(
            handle_exec_generic_bootloader_ga102(
                &mut rfio,
                &bl_params,
                &bl_desc,
                &bl_img,
                0x2_0000_0000,
                0x43,
                |_| {},
            ),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x65),
                cleanup_err: NvStatus(0x65),
                engine_quiesced: false,
                transcfg_restored: false,
            })
        );
        assert!(rfio.started);
        assert_ne!(rfio.inner.regs[&rfio.transcfg_reg], 0x1234_0002);
    }

    #[test]
    fn decode_usable_fb_size_gp102_matches_ga106_12gb() {
        // 12 GiB (GA106 RTX 3060): lower_mag=48 (0x30), lower_scale=8 -> 0x308 -> 12 GiB
        assert_eq!(decode_usable_fb_size_gp102(0x0000_0308), 12u64 << 30);
        assert_eq!(
            decode_usable_fb_size_gp102(0x4000_0308),
            (12u64 << 30) - ((12u64 << 30) >> 4)
        );
    }

    #[test]
    fn fwsec_vbios_parse_and_frts_patch_work() {
        let mut vbios = vec![0u8; 0x3000];
        vbios[0] = 0x55;
        vbios[1] = 0xaa;
        vbios[0x18..0x1a].copy_from_slice(&0x40u16.to_le_bytes());
        vbios[0x40..0x44].copy_from_slice(b"PCIR");
        vbios[0x4a..0x4c].copy_from_slice(&0x18u16.to_le_bytes());
        vbios[0x50..0x52].copy_from_slice(&2u16.to_le_bytes());
        vbios[0x54] = 0x00;
        vbios[0x55] = 0x00;
        vbios[0x100..0x106].copy_from_slice(b"\xff\xb8BIT\0");
        vbios[0x108] = 12;
        vbios[0x109] = 6;
        vbios[0x10a] = 1;
        vbios[0x10c] = 0x70;
        vbios[0x10e..0x110].copy_from_slice(&4u16.to_le_bytes());
        vbios[0x110..0x112].copy_from_slice(&0x200u16.to_le_bytes());
        idx::put_u32(&mut vbios, 0x200, 0x500);

        vbios[0x400] = 0x55;
        vbios[0x401] = 0xaa;
        vbios[0x418..0x41a].copy_from_slice(&0x40u16.to_le_bytes());
        vbios[0x440..0x444].copy_from_slice(b"PCIR");
        vbios[0x44a..0x44c].copy_from_slice(&0x18u16.to_le_bytes());
        vbios[0x450..0x452].copy_from_slice(&2u16.to_le_bytes());
        vbios[0x454] = 0x03;
        vbios[0x455] = 0x00;

        vbios[0x800] = 0x55;
        vbios[0x801] = 0xaa;
        vbios[0x818..0x81a].copy_from_slice(&0x40u16.to_le_bytes());
        vbios[0x840..0x844].copy_from_slice(b"PCIR");
        vbios[0x84a..0x84c].copy_from_slice(&0x18u16.to_le_bytes());
        vbios[0x850..0x852].copy_from_slice(&20u16.to_le_bytes());
        vbios[0x854] = 0xe0;
        vbios[0x855] = 0x80;
        vbios[0x900] = 1;
        vbios[0x901] = 6;
        vbios[0x902] = 6;
        vbios[0x903] = 1;
        vbios[0x906] = 0x85;
        idx::put_u32(&mut vbios, 0x908, 0x600);

        idx::put_u32(&mut vbios, 0xa00, 1 | (3 << 8) | ((44 + 384) << 16));
        idx::put_u32(&mut vbios, 0xa04, 0x600);
        idx::put_u32(&mut vbios, 0xa08, 0x40);
        idx::put_u32(&mut vbios, 0xa0c, 0x200);
        idx::put_u32(&mut vbios, 0xa10, 0);
        idx::put_u32(&mut vbios, 0xa14, 0x200);
        idx::put_u32(&mut vbios, 0xa18, 0);
        idx::put_u32(&mut vbios, 0xa1c, 0);
        idx::put_u32(&mut vbios, 0xa20, 0x400);
        vbios[0xa24..0xa26].copy_from_slice(&1u16.to_le_bytes());
        vbios[0xa26] = 2;
        vbios[0xa27] = 1;
        vbios[0xa28..0xa2a].copy_from_slice(&0x0002u16.to_le_bytes());

        let sig_off = 0xa00 + 44;
        for b in &mut vbios[sig_off..sig_off + 384] {
            *b = 0x5a;
        }
        let img_off = sig_off + 384;
        let dmem_off = img_off + 0x200;
        vbios[dmem_off + 0x203] = 2;
        idx::put_u32(&mut vbios, dmem_off + 0x204, 4);
        idx::put_u32(&mut vbios, dmem_off + 0x208, 0x240);
        idx::put_u32(&mut vbios, dmem_off + 0x248, 0x300);
        idx::put_u32(&mut vbios, dmem_off + 0x24c, 0x40);

        let desc = parse_fwsec_from_vbios(&vbios).unwrap();
        let mut img = vbios[desc.image_offset..desc.image_offset + desc.image_size].to_vec();
        patch_fwsec_frts_image(&mut img, &vbios, &desc, 1, 0x2_ffe0_0000, 0x10_0000).unwrap();
        let dmem = &img[0x200..0x600];
        assert_eq!(dmem[0x40], 0x5a);
        assert_eq!(idx::u32(dmem, 0x240 + 0x2c), 0x15);
        assert_eq!(idx::u32(dmem, 0x300 + 0x20), 0x002f_fe00);
        assert_eq!(idx::u32(dmem, 0x300 + 0x24), 0x100);
        assert_eq!(idx::u32(dmem, 0x300 + 0x28), 2);

        // Unaligned imem_load_size must be rejected before returning a descriptor.
        idx::put_u32(&mut vbios, 0xa14, 0x101);
        assert_eq!(parse_fwsec_from_vbios(&vbios), Err(NvStatus(0x25)));
    }

    #[test]
    fn dma_transfer_ga102_rejects_wrapping_size() {
        let mut io = MockFalconIo::new();
        assert_eq!(
            dma_transfer_ga102(
                &mut io,
                FalconRegs::GA102_GSP,
                0,
                0,
                0xffff_ff80,
                0x1_0000_0000,
                0,
                16,
                &mut |_| {},
            ),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert!(io.writes.is_empty());
    }

    #[test]
    fn reset_readback_error_deasserts_reset_bit() {
        struct FailReadbackIo {
            inner: MockFalconIo,
            eng_reads: u32,
        }
        impl RegisterIo for FailReadbackIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == FalconRegs::GA102_GSP.reg_base + flcn_off::ENGINE {
                    self.eng_reads += 1;
                    if self.eng_reads == 4 {
                        return Err(NvStatus(0x55));
                    }
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }
        let mut inner = MockFalconIo::new();
        inner.regs.insert(
            FalconRegs::GA102_GSP.reg_base + flcn_off::HWCFG2,
            flcn_off::HWCFG2_RESET_READY,
        );
        let mut io = FailReadbackIo {
            inner,
            eng_reads: 0,
        };
        assert_eq!(
            reset_falcon_ga102(&mut io, FalconRegs::GA102_GSP, 16, |_| {}),
            Err(NvStatus(0x55))
        );
        let eng_reg = FalconRegs::GA102_GSP.reg_base + flcn_off::ENGINE;
        assert_eq!(io.inner.writes.last(), Some(&(eng_reg, 0)));
    }

    #[test]
    fn hs_falcon_halt_timeout_quiesces_and_bl_validation_guards_hold() {
        struct NeverHaltIo {
            inner: MockFalconIo,
            fail_restore_reg: Option<u32>,
            started: bool,
        }
        impl RegisterIo for NeverHaltIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.started
                    && (offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL
                        || offset == FalconRegs::GA102_GSP.reg_base + flcn_off::CPUCTL)
                {
                    return Ok(0);
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if (offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL
                    || offset == FalconRegs::GA102_GSP.reg_base + flcn_off::CPUCTL)
                    && value == flcn_off::CPUCTL_STARTCPU
                {
                    self.started = true;
                }
                if self.started && self.fail_restore_reg == Some(offset) {
                    return Err(NvStatus(0x55));
                }
                self.inner.write32(offset, value)
            }
        }

        // 1. execute_hs_falcon_ga102 resets on halt timeout.
        let hdr = BooterHeader {
            os_code_offset: 0,
            os_code_size: 0x100,
            os_data_offset: 0x100,
            os_data_size: 0x100,
            num_apps: 0,
            app_code_offset: 0,
            app_code_size: 0,
            app_data_offset: 0,
            app_data_size: 0,
        };
        let meta = BooterPatchMeta {
            fuse_ver: 0,
            engine_id: 1,
            ucode_id: 1,
        };
        let mut params = HsFalconExecParams::from_booter(0x1_0000_0000, &hdr, &meta, 0x110, 0, 0);
        params.max_poll_iters = 4;
        let mut io = NeverHaltIo {
            inner: MockFalconIo::new(),
            fail_restore_reg: None,
            started: false,
        };
        assert_eq!(
            execute_hs_falcon_ga102(&mut io, FalconRegs::GA102_SEC2, &params, |_| {}),
            Err(HsFalconExecError::Quiesced(NvStatus(0x65)))
        );
        let start_idx = io
            .inner
            .writes
            .iter()
            .position(|&(r, v)| {
                r == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL
                    && v == flcn_off::CPUCTL_STARTCPU
            })
            .unwrap();
        assert!(io.inner.writes[start_idx + 1..].iter().any(|&(r, v)| {
            r == FalconRegs::GA102_SEC2.reg_base + flcn_off::ENGINE && (v & 1) != 0
        }));

        // 2. handle_exec_generic_bootloader_ga102 validates ctx_dma, offsets, IMEM fit, and restore error.
        let mut bl_buf = [0u8; 112];
        idx::put_u32(&mut bl_buf, 32, 4);
        idx::put_u32(&mut bl_buf, 84, 84);
        idx::put_u32(&mut bl_buf, 88, 2);
        idx::put_u32(&mut bl_buf, 92, 1);
        let mut bl_params = GspLoadExecGenericBootloaderParams::parse(&bl_buf).unwrap();
        let bl_desc = GenericBlDesc {
            bl_start_tag: 0xfd,
            bl_dmem_desc_load_off: 0,
            bl_code_offset: 0,
            bl_code_size: 0x200,
            bl_data_offset: 0x200,
            bl_data_size: 0x100,
        };
        let bl_img = [0u8; 768];
        let mut clean_io = MockFalconIo::new();
        bl_params.ctx_dma = 9;
        let bad_ctx_err = handle_exec_generic_bootloader_ga102(
            &mut clean_io,
            &bl_params,
            &bl_desc,
            &bl_img,
            0,
            1,
            |_| {},
        )
        .unwrap_err();
        assert_eq!(
            bad_ctx_err,
            HsFalconExecError::InvalidInput(NvStatus::INVALID_ARGUMENT)
        );
        assert!(bad_ctx_err.is_invalid_input());
        assert!(!bad_ctx_err.is_quiesced());
        assert!(clean_io.writes.is_empty());

        bl_params.ctx_dma = 4;
        let mut nonzero_desc = bl_desc;
        nonzero_desc.bl_code_offset = 0x10;
        let bad_off_err = handle_exec_generic_bootloader_ga102(
            &mut clean_io,
            &bl_params,
            &nonzero_desc,
            &bl_img,
            0,
            1,
            |_| {},
        )
        .unwrap_err();
        assert_eq!(
            bad_off_err,
            HsFalconExecError::InvalidInput(NvStatus::INVALID_ARGUMENT)
        );
        assert!(!bad_off_err.is_quiesced());
        assert!(clean_io.writes.is_empty());

        // IMEM too small (HWCFG reports 1 block, bootloader needs 2).
        clean_io.regs.insert(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL,
            flcn_off::CPUCTL_HALTED,
        );
        clean_io.regs.insert(
            FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0,
            0x8000_0000,
        );
        clean_io
            .regs
            .insert(FalconRegs::GA102_GSP.reg_base + flcn_off::HWCFG, 1);
        assert_eq!(
            handle_exec_generic_bootloader_ga102(
                &mut clean_io,
                &bl_params,
                &bl_desc,
                &bl_img,
                0,
                1,
                |_| {}
            ),
            Err(HsFalconExecError::Quiesced(NvStatus::INVALID_ARGUMENT))
        );

        // Failed transcfg restore after halt timeout + quiesce reset reports engine_quiesced=true,
        // transcfg_restored=false so callers know the temporary FBIF mapping remains live.
        let transcfg_reg = FalconRegs::GA102_GSP.fbif_base + bl_params.ctx_dma * 4;
        let mut restore_inner = MockFalconIo::new();
        restore_inner.regs.insert(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL,
            flcn_off::CPUCTL_HALTED,
        );
        restore_inner.regs.insert(
            FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0,
            0x8000_0000,
        );
        restore_inner
            .regs
            .insert(FalconRegs::GA102_GSP.reg_base + flcn_off::HWCFG, 0x100);
        restore_inner.regs.insert(transcfg_reg, 0x1234_0002);
        let mut restore_io = NeverHaltIo {
            inner: restore_inner,
            fail_restore_reg: Some(transcfg_reg),
            started: false,
        };
        assert_eq!(
            handle_exec_generic_bootloader_ga102(
                &mut restore_io,
                &bl_params,
                &bl_desc,
                &bl_img,
                0,
                1,
                |_| {}
            ),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x65),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: true,
                transcfg_restored: false,
            })
        );
    }

    #[test]
    fn fwsec_parse_skips_v2_and_patch_rejects_overflow_and_overlap() {
        let mut vbios = vec![0u8; 0x3000];
        vbios[0] = 0x55;
        vbios[1] = 0xaa;
        vbios[0x18..0x1a].copy_from_slice(&0x40u16.to_le_bytes());
        vbios[0x40..0x44].copy_from_slice(b"PCIR");
        vbios[0x4a..0x4c].copy_from_slice(&0x18u16.to_le_bytes());
        vbios[0x50..0x52].copy_from_slice(&2u16.to_le_bytes());
        vbios[0x100..0x106].copy_from_slice(b"\xff\xb8BIT\0");
        vbios[0x108] = 12;
        vbios[0x109] = 6;
        vbios[0x10a] = 1;
        vbios[0x10c] = 0x70;
        vbios[0x10e..0x110].copy_from_slice(&4u16.to_le_bytes());
        vbios[0x110..0x112].copy_from_slice(&0x200u16.to_le_bytes());
        idx::put_u32(&mut vbios, 0x200, 0x500);

        vbios[0x400] = 0x55;
        vbios[0x401] = 0xaa;
        vbios[0x418..0x41a].copy_from_slice(&0x40u16.to_le_bytes());
        vbios[0x440..0x444].copy_from_slice(b"PCIR");
        vbios[0x44a..0x44c].copy_from_slice(&0x18u16.to_le_bytes());
        vbios[0x450..0x452].copy_from_slice(&2u16.to_le_bytes());
        vbios[0x454] = 0x03;

        vbios[0x800] = 0x55;
        vbios[0x801] = 0xaa;
        vbios[0x818..0x81a].copy_from_slice(&0x40u16.to_le_bytes());
        vbios[0x840..0x844].copy_from_slice(b"PCIR");
        vbios[0x84a..0x84c].copy_from_slice(&0x18u16.to_le_bytes());
        vbios[0x850..0x852].copy_from_slice(&20u16.to_le_bytes());
        vbios[0x854] = 0xe0;
        vbios[0x855] = 0x80;
        // Two 0x85 entries: first is V2 (at 0x980), second is V3 (at 0xa00).
        vbios[0x900] = 1;
        vbios[0x901] = 6;
        vbios[0x902] = 6;
        vbios[0x903] = 2;
        vbios[0x906] = 0x85;
        idx::put_u32(&mut vbios, 0x908, 0x580);
        vbios[0x90c] = 0x85;
        idx::put_u32(&mut vbios, 0x90e, 0x600);
        idx::put_u32(&mut vbios, 0x980, 1 | (2 << 8) | (44 << 16));

        idx::put_u32(&mut vbios, 0xa00, 1 | (3 << 8) | ((44 + 384) << 16));
        idx::put_u32(&mut vbios, 0xa04, 0x600);
        idx::put_u32(&mut vbios, 0xa08, 0x40);
        idx::put_u32(&mut vbios, 0xa0c, 0x200);
        idx::put_u32(&mut vbios, 0xa14, 0x200);
        idx::put_u32(&mut vbios, 0xa20, 0x400);
        vbios[0xa24..0xa26].copy_from_slice(&1u16.to_le_bytes());
        vbios[0xa26] = 2;
        vbios[0xa27] = 1;
        vbios[0xa28..0xa2a].copy_from_slice(&0x0002u16.to_le_bytes());

        let img_off = 0xa00 + 44 + 384;
        let dmem_off = img_off + 0x200;
        vbios[dmem_off + 0x203] = 2;
        idx::put_u32(&mut vbios, dmem_off + 0x204, 4);
        idx::put_u32(&mut vbios, dmem_off + 0x208, 0x240);
        // Set cmd_off = 0x26c so payload overlaps init_cmd at dmap + 0x2c = 0x26c.
        idx::put_u32(&mut vbios, dmem_off + 0x248, 0x26c);

        let desc = parse_fwsec_from_vbios(&vbios).unwrap();
        assert_eq!(desc.desc_offset, 0xa00);

        let mut img = vbios[desc.image_offset..desc.image_offset + desc.image_size].to_vec();
        assert_eq!(
            patch_fwsec_frts_image(&mut img, &vbios, &desc, 1, 0x2_ffe0_0000, 0x10_0000),
            Err(NvStatus(0x37))
        );

        let mut bad_desc = desc;
        bad_desc.sigs_offset = usize::MAX;
        assert_eq!(
            patch_fwsec_frts_image(&mut img, &vbios, &bad_desc, 1, 0x2_ffe0_0000, 0x10_0000),
            Err(NvStatus(0x25))
        );
    }

    #[test]
    fn hs_dma_error_quiesces_surfaces_reset_failure_and_failed_resume_clears_mailbox() {
        // 1. DMA timeout after transfer submission quiesces Falcon via reset; if that reset fails,
        //    execute_hs_falcon_ga102 surfaces the reset failure instead of discarding it.
        struct DmaStallIo {
            inner: MockFalconIo,
            dma_submitted: bool,
            fail_quiesce_reset: bool,
        }
        impl RegisterIo for DmaStallIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.dma_submitted
                    && offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::DMATRFCMD
                {
                    // Never becomes IDLE after transfer submitted.
                    return Ok(0);
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::DMATRFCMD {
                    self.dma_submitted = true;
                }
                if self.fail_quiesce_reset
                    && self.dma_submitted
                    && offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::ENGINE
                {
                    return Err(NvStatus(0x55));
                }
                self.inner.write32(offset, value)
            }
        }
        let hdr = BooterHeader {
            os_code_offset: 0,
            os_code_size: 0x100,
            os_data_offset: 0x100,
            os_data_size: 0x100,
            num_apps: 0,
            app_code_offset: 0,
            app_code_size: 0,
            app_data_offset: 0,
            app_data_size: 0,
        };
        let meta = BooterPatchMeta {
            fuse_ver: 0,
            engine_id: 1,
            ucode_id: 1,
        };
        let mut params = HsFalconExecParams::from_booter(0x1_0000_0000, &hdr, &meta, 0x110, 0, 0);
        params.max_poll_iters = 4;

        let mut stall_ok_reset = DmaStallIo {
            inner: MockFalconIo::new(),
            dma_submitted: false,
            fail_quiesce_reset: false,
        };
        assert_eq!(
            execute_hs_falcon_ga102(&mut stall_ok_reset, FalconRegs::GA102_SEC2, &params, |_| {}),
            Err(HsFalconExecError::Quiesced(NvStatus(0x65)))
        );
        let dma_idx = stall_ok_reset
            .inner
            .writes
            .iter()
            .position(|&(r, _)| r == FalconRegs::GA102_SEC2.reg_base + flcn_off::DMATRFCMD)
            .unwrap();
        assert!(stall_ok_reset.inner.writes[dma_idx + 1..]
            .iter()
            .any(
                |&(r, v)| r == FalconRegs::GA102_SEC2.reg_base + flcn_off::ENGINE && (v & 1) != 0
            ));

        let mut stall_fail_reset = DmaStallIo {
            inner: MockFalconIo::new(),
            dma_submitted: false,
            fail_quiesce_reset: true,
        };
        let fail_err = execute_hs_falcon_ga102(
            &mut stall_fail_reset,
            FalconRegs::GA102_SEC2,
            &params,
            |_| {},
        )
        .unwrap_err();
        assert_eq!(
            fail_err,
            HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x65),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: false,
                transcfg_restored: false,
            }
        );
        assert!(!fail_err.is_quiesced());

        // Distinguish DMA read error (0x55) + successful reset (Quiesced(0x55)) from
        // halt/DMA timeout (0x65) + failed reset (Unquiesced { cleanup_err: 0x55 }).
        struct DmaReadErrIo {
            inner: MockFalconIo,
            dma_submitted: bool,
        }
        impl RegisterIo for DmaReadErrIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.dma_submitted
                    && offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::DMATRFCMD
                {
                    return Err(NvStatus(0x55));
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::DMATRFCMD {
                    self.dma_submitted = true;
                }
                self.inner.write32(offset, value)
            }
        }
        let mut read_err_io = DmaReadErrIo {
            inner: MockFalconIo::new(),
            dma_submitted: false,
        };
        let quiesced_err =
            execute_hs_falcon_ga102(&mut read_err_io, FalconRegs::GA102_SEC2, &params, |_| {})
                .unwrap_err();
        assert_eq!(quiesced_err, HsFalconExecError::Quiesced(NvStatus(0x55)));
        assert!(quiesced_err.is_quiesced());
        assert_ne!(quiesced_err, fail_err);

        // 2. Failed resume with bit-31 DMA address (0x1_8000_0000) quiesces running SEC2 AND
        //    clears GSP MAILBOX0/1 so boot-arg backing is safe and wait_gsp_processor_suspended
        //    cannot mistake stale boot-arg data for suspend.
        struct Sec2RunningResumeIo {
            inner: MockFalconIo,
            sec2_started: bool,
            fail_sec2_reset: bool,
        }
        impl RegisterIo for Sec2RunningResumeIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.sec2_started && offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL
                {
                    // SEC2 still running (CPUCTL_HALTED clear) after reload timeout.
                    return Ok(0);
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL
                    && value == flcn_off::CPUCTL_STARTCPU
                {
                    self.sec2_started = true;
                }
                if self.fail_sec2_reset
                    && self.sec2_started
                    && offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::ENGINE
                {
                    return Err(NvStatus(0x55));
                }
                self.inner.write32(offset, value)
            }
        }
        let mut halted_sec2 = MockFalconIo::new();
        halted_sec2.regs.insert(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL,
            flcn_off::CPUCTL_HALTED,
        );
        let mut resume_io = Sec2RunningResumeIo {
            inner: halted_sec2.clone(),
            sec2_started: false,
            fail_sec2_reset: false,
        };
        // SCRATCH_14 reload done stays 0 -> execute_core_resume_ga102 fails with timeout (0x65),
        // resets non-halted SEC2, and clears GSP MAILBOX0/1.
        assert_eq!(
            execute_core_resume_ga102(&mut resume_io, 0x0000_0001_8000_0000, 0x42, |_| {}),
            Err(HsFalconExecError::Quiesced(NvStatus(0x65)))
        );
        let sec2_start_idx = resume_io
            .inner
            .writes
            .iter()
            .position(|&(r, v)| {
                r == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL
                    && v == flcn_off::CPUCTL_STARTCPU
            })
            .unwrap();
        assert!(resume_io.inner.writes[sec2_start_idx + 1..]
            .iter()
            .any(
                |&(r, v)| r == FalconRegs::GA102_SEC2.reg_base + flcn_off::ENGINE && (v & 1) != 0
            ));
        assert_eq!(
            resume_io.inner.regs[&(FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0)],
            0
        );
        assert_eq!(
            resume_io.inner.regs[&(FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX1)],
            0
        );
        assert_eq!(
            wait_gsp_processor_suspended(&mut resume_io.inner, 4, |_| {}),
            Err(NvStatus(0x65))
        );

        // If SEC2 quiesce reset fails after failed resume, Unquiesced { engine_quiesced: false }
        // tells the caller not to reuse boot-argument backing yet.
        let mut resume_fail_sec2 = Sec2RunningResumeIo {
            inner: halted_sec2,
            sec2_started: false,
            fail_sec2_reset: true,
        };
        assert_eq!(
            execute_core_resume_ga102(&mut resume_fail_sec2, 0x0000_0001_8000_0000, 0x42, |_| {}),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x65),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: false,
                transcfg_restored: true,
            })
        );

        // 3. wait_gsp_processor_suspended requires exact 0x8000_0000, rejecting arbitrary bit-31 words.
        resume_io.inner.regs.insert(
            FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0,
            0x8000_1000,
        );
        assert_eq!(
            wait_gsp_processor_suspended(&mut resume_io.inner, 4, |_| {}),
            Err(NvStatus(0x65))
        );
    }

    #[test]
    fn early_reset_suspend_and_post_reload_gsp_failures_report_unquiesced() {
        // 1. Failing the first HWCFG2 read during initial reset in execute_hs_falcon_ga102 must
        //    NOT report Quiesced because the engine was never confirmed stopped.
        struct FailFirstHwcfg2Io;
        impl RegisterIo for FailFirstHwcfg2Io {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::HWCFG2 {
                    return Err(NvStatus(0x55));
                }
                Ok(0)
            }
            fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), NvStatus> {
                Ok(())
            }
        }
        let hdr = BooterHeader {
            os_code_offset: 0,
            os_code_size: 0x100,
            os_data_offset: 0x100,
            os_data_size: 0x100,
            num_apps: 0,
            app_code_offset: 0,
            app_code_size: 0,
            app_data_offset: 0,
            app_data_size: 0,
        };
        let meta = BooterPatchMeta {
            fuse_ver: 0,
            engine_id: 1,
            ucode_id: 1,
        };
        let mut params = HsFalconExecParams::from_booter(0x1_0000_0000, &hdr, &meta, 0x110, 0, 0);
        params.max_poll_iters = 4;
        let mut hwcfg2_io = FailFirstHwcfg2Io;
        assert_eq!(
            execute_hs_falcon_ga102(&mut hwcfg2_io, FalconRegs::GA102_SEC2, &params, |_| {}),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x55),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: false,
                transcfg_restored: true,
            })
        );

        // 2. Suspension timeout in handle_exec_hs_binary_ga102 and handle_exec_generic_bootloader_ga102
        //    leaves GSP running and must report Unquiesced { engine_quiesced: false }.
        let mut nosuspend_io = MockFalconIo::new();
        nosuspend_io.regs.insert(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL,
            flcn_off::CPUCTL_HALTED,
        );
        let mut hs_buf = [0u8; 80];
        hs_buf[0..8].copy_from_slice(&0x1_0000_0000u64.to_le_bytes());
        hs_buf[8..16].copy_from_slice(&0x1_0001_0000u64.to_le_bytes());
        idx::put_u32(&mut hs_buf, 32, 0x100);
        idx::put_u32(&mut hs_buf, 40, 0x200);
        idx::put_u32(&mut hs_buf, 44, u32::MAX);
        idx::put_u32(&mut hs_buf, 52, 0x200);
        let hs = GspLoadExecHsBinaryParams::parse(&hs_buf).unwrap();
        let hs_err =
            handle_exec_hs_binary_ga102(&mut nosuspend_io, &hs, 0x2_0000_0000, 0x42, |_| {})
                .unwrap_err();
        assert_eq!(
            hs_err,
            HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x65),
                cleanup_err: NvStatus(0x65),
                engine_quiesced: false,
                transcfg_restored: true,
            }
        );

        let mut bl_buf = [0u8; 112];
        idx::put_u32(&mut bl_buf, 32, 4);
        idx::put_u32(&mut bl_buf, 84, 84);
        idx::put_u32(&mut bl_buf, 88, 2);
        idx::put_u32(&mut bl_buf, 92, 1);
        let bl_params = GspLoadExecGenericBootloaderParams::parse(&bl_buf).unwrap();
        let bl_desc = GenericBlDesc {
            bl_start_tag: 0xfd,
            bl_dmem_desc_load_off: 0,
            bl_code_offset: 0,
            bl_code_size: 0x200,
            bl_data_offset: 0x200,
            bl_data_size: 0x100,
        };
        let bl_img = [0xa5u8; 768];
        let bl_err = handle_exec_generic_bootloader_ga102(
            &mut nosuspend_io,
            &bl_params,
            &bl_desc,
            &bl_img,
            0x2_0000_0000,
            0x43,
            |_| {},
        )
        .unwrap_err();
        assert_eq!(
            bl_err,
            HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x65),
                cleanup_err: NvStatus(0x65),
                engine_quiesced: false,
                transcfg_restored: true,
            }
        );

        // 3. In execute_core_resume_ga102_with, when reload-done is set and FALCON_OS write fails:
        //    (a) if GSP RISC-V remains active after cleanup reset, report Unquiesced { engine_quiesced: false };
        //    (b) if GSP reset clears RISCV_CPUCTL_ACTIVE_STAT, confirm Quiesced and clear mailboxes.
        struct PostReloadFailIo {
            inner: MockFalconIo,
            clear_active_on_gsp_reset: bool,
            sec2_started: bool,
        }
        impl RegisterIo for PostReloadFailIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL
                    && value == flcn_off::CPUCTL_STARTCPU
                {
                    self.sec2_started = true;
                }
                if offset == FalconRegs::GA102_GSP.reg_base + flcn_off::FALCON_OS {
                    return Err(NvStatus(0x55));
                }
                if self.clear_active_on_gsp_reset
                    && self.sec2_started
                    && offset == FalconRegs::GA102_GSP.reg_base + flcn_off::ENGINE
                    && (value & 1) != 0
                {
                    self.inner
                        .regs
                        .insert(FalconRegs::GA102_GSP.reg_base2 + flcn_off::RISCV_CPUCTL, 0);
                }
                self.inner.write32(offset, value)
            }
        }

        let mut active_inner = MockFalconIo::new();
        active_inner.regs.insert(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL,
            flcn_off::CPUCTL_HALTED,
        );
        active_inner.regs.insert(
            NV_PGC6_BSI_SECURE_SCRATCH_14,
            NV_PGC6_BSI_SECURE_SCRATCH_14_RELOAD_DONE,
        );
        active_inner.regs.insert(
            FalconRegs::GA102_GSP.reg_base2 + flcn_off::RISCV_CPUCTL,
            flcn_off::RISCV_CPUCTL_ACTIVE_STAT,
        );
        let mut still_active_io = PostReloadFailIo {
            inner: active_inner.clone(),
            clear_active_on_gsp_reset: false,
            sec2_started: false,
        };
        assert_eq!(
            execute_core_resume_ga102(&mut still_active_io, 0x1_8000_0000, 0x42, |_| {}),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x55),
                cleanup_err: NvStatus(0x65),
                engine_quiesced: false,
                transcfg_restored: true,
            })
        );

        let mut stopped_io = PostReloadFailIo {
            inner: active_inner,
            clear_active_on_gsp_reset: true,
            sec2_started: false,
        };
        assert_eq!(
            execute_core_resume_ga102(&mut stopped_io, 0x1_8000_0000, 0x42, |_| {}),
            Err(HsFalconExecError::Quiesced(NvStatus(0x55)))
        );
        assert_eq!(
            stopped_io.inner.regs[&(FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0)],
            0
        );
        assert_eq!(
            stopped_io.inner.regs[&(FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX1)],
            0
        );

        // 4. Retry of execute_core_resume_ga102_with while SEC2 is still running from a prior
        //    unquiesced resume MUST fail immediately with `Unquiesced` BEFORE resetting GSP or
        //    invoking `program_boot_args` / touching GSP boot-argument mailboxes.
        struct PriorSec2RunningIo {
            inner: MockFalconIo,
        }
        impl RegisterIo for PriorSec2RunningIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL {
                    return Ok(0); // SEC2 still running from prior failed resume
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }
        let mut prior_running_io = PriorSec2RunningIo {
            inner: MockFalconIo::new(),
        };
        let mut boot_args_called = false;
        assert_eq!(
            execute_core_resume_ga102_with(
                &mut prior_running_io,
                0x42,
                |_| {},
                |_| {
                    boot_args_called = true;
                    Ok(())
                }
            ),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x55),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: false,
                transcfg_restored: true,
            })
        );
        assert!(
            !boot_args_called,
            "program_boot_args must not run while SEC2 is not halted"
        );
        assert!(
            prior_running_io.inner.writes.is_empty(),
            "no GSP reset or mailbox writes may occur while SEC2 is still running"
        );

        // 5. Setup error after modifying FBIF_CTL / FBIF_TRANSCFG0 in `execute_hs_falcon_ga102`:
        //    (a) when DMACTL write fails and FBIF restore succeeds, both FBIF_TRANSCFG0 and
        //        FBIF_CTL are restored to their prior values before returning `Quiesced`;
        //    (b) when FBIF_TRANSCFG0 restore also fails, report `Unquiesced { engine_quiesced: true, transcfg_restored: false }`.
        struct FbifSetupFailIo {
            inner: MockFalconIo,
            fail_transcfg_restore: bool,
            transcfg_writes: u32,
        }
        impl RegisterIo for FbifSetupFailIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::DMACTL {
                    return Err(NvStatus(0x25));
                }
                if offset == FalconRegs::GA102_SEC2.fbif_base + flcn_off::FBIF_TRANSCFG0 {
                    self.transcfg_writes += 1;
                    if self.fail_transcfg_restore && self.transcfg_writes == 2 {
                        return Err(NvStatus(0x55));
                    }
                }
                self.inner.write32(offset, value)
            }
        }
        let sec2 = FalconRegs::GA102_SEC2;
        let hs_params = HsFalconExecParams {
            image_dma: 0x1000_0000,
            imem_off: 0,
            imem_size: 0x100,
            imem_pa: 0,
            imem_va: 0x100,
            dmem_off: 0x100,
            dmem_size: 0x100,
            dmem_pa: 0,
            dmem_va: u32::MAX,
            pkc_data_offset: 0,
            engine_id_mask: 1,
            ucode_id: 1,
            mailbox0_in: 0,
            mailbox1_in: 0,
            max_poll_iters: 10,
        };
        let mut fbif_ok_io = FbifSetupFailIo {
            inner: MockFalconIo::new(),
            fail_transcfg_restore: false,
            transcfg_writes: 0,
        };
        fbif_ok_io
            .inner
            .regs
            .insert(sec2.fbif_base + flcn_off::FBIF_CTL, 0x1234);
        fbif_ok_io
            .inner
            .regs
            .insert(sec2.fbif_base + flcn_off::FBIF_TRANSCFG0, 0x5670);
        assert_eq!(
            execute_hs_falcon_ga102(&mut fbif_ok_io, sec2, &hs_params, |_| {}),
            Err(HsFalconExecError::Quiesced(NvStatus(0x25)))
        );
        assert_eq!(
            fbif_ok_io.inner.regs[&(sec2.fbif_base + flcn_off::FBIF_TRANSCFG0)],
            0x5670
        );
        assert_eq!(
            fbif_ok_io.inner.regs[&(sec2.fbif_base + flcn_off::FBIF_CTL)],
            0x1234
        );

        let mut fbif_restore_fail_io = FbifSetupFailIo {
            inner: MockFalconIo::new(),
            fail_transcfg_restore: true,
            transcfg_writes: 0,
        };
        fbif_restore_fail_io
            .inner
            .regs
            .insert(sec2.fbif_base + flcn_off::FBIF_CTL, 0x1234);
        fbif_restore_fail_io
            .inner
            .regs
            .insert(sec2.fbif_base + flcn_off::FBIF_TRANSCFG0, 0x5670);
        assert_eq!(
            execute_hs_falcon_ga102(&mut fbif_restore_fail_io, sec2, &hs_params, |_| {}),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x25),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: true,
                transcfg_restored: false,
            })
        );

        // 6. Retry of BOTH handlers when MAILBOX0 holds stale 0x8000_0000 (e.g. low 32 bits of
        //    boot-arg DMA 0x1_8000_0000) while SEC2 is still running MUST return `Unquiesced`
        //    with ZERO writes to GSP.
        let mut stale_mb0_io = MockFalconIo::new();
        stale_mb0_io.regs.insert(
            FalconRegs::GA102_GSP.reg_base + flcn_off::MAILBOX0,
            LIBOS_INTERRUPT_PROCESSOR_SUSPENDED,
        );
        // SEC2 CPUCTL stays 0 (not halted).
        assert_eq!(
            handle_exec_hs_binary_ga102(&mut stale_mb0_io, &hs, 0x1_8000_0000, 0x42, |_| {}),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x55),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: false,
                transcfg_restored: true,
            })
        );
        assert!(stale_mb0_io.writes.is_empty());
        assert_eq!(
            handle_exec_generic_bootloader_ga102(
                &mut stale_mb0_io,
                &bl_params,
                &bl_desc,
                &bl_img,
                0x1_8000_0000,
                0x43,
                |_| {},
            ),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x55),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: false,
                transcfg_restored: true,
            })
        );
        assert!(stale_mb0_io.writes.is_empty());

        // 7. Failed FBIF_CTL write that still applied the register mutation must restore FBIF_CTL
        //    before returning `Quiesced`.
        struct AppliedFbifWriteFailIo {
            inner: MockFalconIo,
            failed_once: bool,
        }
        impl RegisterIo for AppliedFbifWriteFailIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)?;
                if !self.failed_once
                    && offset == FalconRegs::GA102_SEC2.fbif_base + flcn_off::FBIF_CTL
                {
                    self.failed_once = true;
                    return Err(NvStatus(0x25));
                }
                Ok(())
            }
        }
        let mut applied_fail_io = AppliedFbifWriteFailIo {
            inner: MockFalconIo::new(),
            failed_once: false,
        };
        applied_fail_io
            .inner
            .regs
            .insert(sec2.fbif_base + flcn_off::FBIF_CTL, 0x1234);
        assert_eq!(
            execute_hs_falcon_ga102(&mut applied_fail_io, sec2, &hs_params, |_| {}),
            Err(HsFalconExecError::Quiesced(NvStatus(0x25)))
        );
        assert_eq!(
            applied_fail_io.inner.regs[&(sec2.fbif_base + flcn_off::FBIF_CTL)],
            0x1234
        );

        // 8. Core-resume failure inside `handle_exec_hs_binary_ga102`:
        //    (a) when both SEC2 and GSP quiesce cleanly after resume timeout, both GSP
        //        FBIF_TRANSCFG0 and FBIF_CTL are restored before returning `Quiesced`;
        //    (b) when `reset_into_riscv_ga102` fails (GSP state unconfirmed), FBIF is left
        //        untouched and `Unquiesced { engine_quiesced: false, transcfg_restored: false }`
        //        is returned.
        let gsp = FalconRegs::GA102_GSP;
        let mut hs_resume_timeout_io = MockFalconIo::new();
        hs_resume_timeout_io.regs.insert(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL,
            flcn_off::CPUCTL_HALTED,
        );
        hs_resume_timeout_io.regs.insert(
            gsp.reg_base + flcn_off::MAILBOX0,
            LIBOS_INTERRUPT_PROCESSOR_SUSPENDED,
        );
        hs_resume_timeout_io
            .regs
            .insert(gsp.fbif_base + flcn_off::FBIF_CTL, 0x2220);
        hs_resume_timeout_io
            .regs
            .insert(gsp.fbif_base + flcn_off::FBIF_TRANSCFG0, 0x3330);
        // SCRATCH_14 stays 0 -> core resume times out (0x65), quiesces cleanly, restores FBIF.
        assert_eq!(
            handle_exec_hs_binary_ga102(
                &mut hs_resume_timeout_io,
                &hs,
                0x2_0000_0000,
                0x42,
                |_| {}
            ),
            Err(HsFalconExecError::Quiesced(NvStatus(0x65)))
        );
        assert_eq!(
            hs_resume_timeout_io.regs[&(gsp.fbif_base + flcn_off::FBIF_TRANSCFG0)],
            0x3330
        );
        assert_eq!(
            hs_resume_timeout_io.regs[&(gsp.fbif_base + flcn_off::FBIF_CTL)],
            0x2220
        );

        struct FailRiscvResetIo {
            inner: MockFalconIo,
        }
        impl RegisterIo for FailRiscvResetIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == FalconRegs::GA102_GSP.reg_base2 + flcn_off::RISCV_BCR_CTRL {
                    return Err(NvStatus(0x55));
                }
                self.inner.write32(offset, value)
            }
        }
        let mut hs_unquiesced_resume_io = FailRiscvResetIo {
            inner: MockFalconIo::new(),
        };
        hs_unquiesced_resume_io.inner.regs.insert(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL,
            flcn_off::CPUCTL_HALTED,
        );
        hs_unquiesced_resume_io.inner.regs.insert(
            gsp.reg_base + flcn_off::MAILBOX0,
            LIBOS_INTERRUPT_PROCESSOR_SUSPENDED,
        );
        hs_unquiesced_resume_io
            .inner
            .regs
            .insert(gsp.fbif_base + flcn_off::FBIF_CTL, 0x2220);
        hs_unquiesced_resume_io
            .inner
            .regs
            .insert(gsp.fbif_base + flcn_off::FBIF_TRANSCFG0, 0x3330);
        assert_eq!(
            handle_exec_hs_binary_ga102(
                &mut hs_unquiesced_resume_io,
                &hs,
                0x2_0000_0000,
                0x42,
                |_| {}
            ),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x55),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: false,
                transcfg_restored: false,
            })
        );
        // FBIF must NOT have been restored while GSP reset state is unconfirmed.
        assert_ne!(
            hs_unquiesced_resume_io.inner.regs[&(gsp.fbif_base + flcn_off::FBIF_TRANSCFG0)],
            0x3330
        );

        //    (c) when core resume times out and SEC2 reset fails while GSP still reads inactive,
        //        FBIF must NOT be restored and `transcfg_restored: false` must be reported.
        struct Sec2ResetFailOnResumeIo {
            inner: MockFalconIo,
            sec2_started: bool,
        }
        impl RegisterIo for Sec2ResetFailOnResumeIo {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self.sec2_started && offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL
                {
                    return Ok(0); // SEC2 still running
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL
                    && value == flcn_off::CPUCTL_STARTCPU
                {
                    self.sec2_started = true;
                }
                if self.sec2_started && offset == FalconRegs::GA102_SEC2.reg_base + flcn_off::ENGINE
                {
                    return Err(NvStatus(0x55));
                }
                self.inner.write32(offset, value)
            }
        }
        let mut hs_sec2_unquiesced_io = Sec2ResetFailOnResumeIo {
            inner: MockFalconIo::new(),
            sec2_started: false,
        };
        hs_sec2_unquiesced_io.inner.regs.insert(
            FalconRegs::GA102_SEC2.reg_base + flcn_off::CPUCTL,
            flcn_off::CPUCTL_HALTED,
        );
        hs_sec2_unquiesced_io.inner.regs.insert(
            gsp.reg_base + flcn_off::MAILBOX0,
            LIBOS_INTERRUPT_PROCESSOR_SUSPENDED,
        );
        hs_sec2_unquiesced_io
            .inner
            .regs
            .insert(gsp.fbif_base + flcn_off::FBIF_CTL, 0x2220);
        hs_sec2_unquiesced_io
            .inner
            .regs
            .insert(gsp.fbif_base + flcn_off::FBIF_TRANSCFG0, 0x3330);
        assert_eq!(
            handle_exec_hs_binary_ga102(
                &mut hs_sec2_unquiesced_io,
                &hs,
                0x2_0000_0000,
                0x42,
                |_| {}
            ),
            Err(HsFalconExecError::Unquiesced {
                exec_err: NvStatus(0x65),
                cleanup_err: NvStatus(0x55),
                engine_quiesced: false,
                transcfg_restored: false,
            })
        );
        assert_ne!(
            hs_sec2_unquiesced_io.inner.regs[&(gsp.fbif_base + flcn_off::FBIF_TRANSCFG0)],
            0x3330
        );
        assert_ne!(
            hs_sec2_unquiesced_io.inner.regs[&(gsp.fbif_base + flcn_off::FBIF_CTL)],
            0x2220
        );
    }
}
