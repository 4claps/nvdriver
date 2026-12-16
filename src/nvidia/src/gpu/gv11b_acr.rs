//! Tegra194 (Xavier / `GV11B`, `0x15b`) PMU-hosted HS ACR secure boot.
//!
//! Sources (no closed 580.178.04 code exists for this integrated chip):
//! nvgpu L4T R36.5 (`acr_sw_gv11b.c`, `acr_blob_construct.c`, `acr_bootstrap.c`,
//! `pmu_gv11b_fusa.c`, `falcon_gk20a_fusa.c`, `fuse_gp10b_fusa.c`) and nouveau
//! 6.18 (`nvfw/{fw,hs,acr,flcn}.h`, `acr/gm200.c`, `acr/gp102.c`, `falcon/gm200.c`)
//! as summarized in `nouveau-gv11b/analysis/01-acr-secboot-falcon.md`.
//!
//! The ACR runs once on the PMU falcon with no bootloader. It copies a sysmem
//! blob of `wpr_header_v1[] | lsb_header_v1 | [BL|inst|data] | bl_dmem_desc_v2`
//! into the firmware-carved WPR1 and boots FECS/GPCCS from it.
use super::gv11b_bringup::{GV11B_DMA_BITS, GV11B_WPR_ALIGN_BYTES};
use super::gv11b_fw::{self, read_u32_le, AcrHeader, FalconCtxswDesc};
use super::registers::RegisterIo;
use crate::le::idx::{copy, copy_within, put_u32, put_u64, zero};
use nv_rs_abi::NvStatus;

/// `fuse_opt_priv_sec_en_r`.
pub const FUSE_OPT_PRIV_SEC_EN: u32 = 0x02_1434;
/// `fuse_opt_sec_debug_en_r`.
pub const FUSE_OPT_SEC_DEBUG_EN: u32 = 0x02_1218;
/// `pwr_pmu_scpctl_stat_r`; bit 20 = debug mode (picks `acr_ucode_dbg.bin`).
pub const PWR_PMU_SCPCTL_STAT: u32 = 0x10_ac08;
const SCPCTL_STAT_DEBUG_MODE: u32 = 1 << 20;
/// `fb_mmu_wpr_info_r`; index in `[3:0]`.
pub const FB_MMU_WPR_INFO: u32 = 0x10_0cd4;
const WPR_INFO_WPR1_LO: u32 = 2;
const WPR_INFO_WPR1_HI: u32 = 3;
/// WPR1 hi register reads 128 KiB short of the real limit.
const WPR_HI_ADJUST: u64 = 0x2_0000;

const PMU_MAILBOX0: u32 = 0x10_a040;
const PMU_MAILBOX1: u32 = 0x10_a044;
const PMU_ITFEN: u32 = 0x10_a048;
const ITFEN_CTXEN: u32 = 1;
const PMU_CPUCTL: u32 = 0x10_a100;
const CPUCTL_STARTCPU: u32 = 1 << 1;
const CPUCTL_HALTED: u32 = 1 << 4;
const PMU_BOOTVEC: u32 = 0x10_a104;
const PMU_HWCFG: u32 = 0x10_a108;
const PMU_DMACTL: u32 = 0x10_a10c;
const DMACTL_SCRUBBING: u32 = 0x6;
const PMU_IMEMC: u32 = 0x10_a180;
const PMU_IMEMD: u32 = 0x10_a184;
const PMU_IMEMT: u32 = 0x10_a188;
const PMU_DMEMC: u32 = 0x10_a1c0;
const PMU_DMEMD: u32 = 0x10_a1c4;
const MEMC_AINCW: u32 = 1 << 24;
const IMEMC_SECURE: u32 = 1 << 28;
const PMU_ENGINE: u32 = 0x10_a3c0;
const ENGINE_RESET: u32 = 1;
const PMU_NEW_INSTBLK: u32 = 0x10_a480;
const NEW_INSTBLK_VALID: u32 = 1 << 30;
const PMU_ECC_STATUS: u32 = 0x10_a6b0;
/// `NV_PPWR_FALCON_ECC_STATUS_UNCORRECTED_ERR_{IMEM,DMEM}` (`hw_pwr_gv11b.h`).
const PMU_ECC_UNCORRECTED_MASK: u32 = 0x300;
const PMU_BAR0_ERROR_STATUS: u32 = 0x10_a7b0;
const PMU_FBIF_TRANSCFG: u32 = 0x10_ae00;
const FBIF_PHYSICAL: u32 = 1 << 2;
const FBIF_COHERENT_SYSMEM: u32 = 1;
const FBIF_NONCOHERENT_SYSMEM: u32 = 2;

/// Mailbox0 sentinel written before start; the ACR clears it to 0 on success.
pub const ACR_MAILBOX0_SENTINEL: u32 = 0xdead_beef;
const SCRUB_POLLS: u32 = 1000;
const HALT_POLLS: u32 = 10_000;
const POLL_STEP_US: u32 = 10;
const RESET_HOLD_US: u32 = 10;

/// `sizeof(struct flcn_acr_desc_v1)`.
pub const ACR_DESC_V1_BYTES: usize = 0x278;
const DESC_WPR_OFFSET: usize = 0x214;
const DESC_NO_REGIONS: usize = 0x21c;
const DESC_REGION_PROPS: usize = 0x220;
const DESC_BLOB_SIZE: usize = 0x258;
const DESC_BLOB_START: usize = 0x260;

/// `sizeof(struct wpr_header_v1)`.
pub const WPR_HEADER_V1_BYTES: usize = 24;
/// `WPR_HEADER_V1_FALCON_ID_INVALID`.
pub const WPR_HEADER_V1_TERMINATOR: u32 = 0xffff_ffff;
const WPR_STATUS_COPY: u32 = 1;
const FALCON_ID_PMU: u32 = 0;
/// `sizeof(struct lsb_header_v1)` = 192 B signature + 48 B tail.
pub const LSB_HEADER_V1_BYTES: usize = 240;
/// `sizeof(struct lsf_signature_v1)`.
pub const LSF_SIGNATURE_V1_BYTES: usize = 192;
/// Size of the L4T `fecs_sig.bin` / `gpccs_sig.bin` prefix of `lsf_signature_v1`.
pub const TEGRA_LS_SIG_BYTES: usize = 108;
const SIG_FALCON_ID: usize = 0x48;
const SIG_VERSION: usize = 0x50;
/// `sizeof(struct flcn_bl_dmem_desc_v2)` (packed).
pub const BL_DMEM_DESC_V2_BYTES: usize = 84;
const LSB_ALIGN: u32 = 256;
const UCODE_ALIGN: u32 = 4096;
const BLOCK: u32 = 256;
const FLAG_FORCE_PRIV_LOAD: u32 = 1 << 3;
const MAX_LS_FALCONS: usize = 2;

/// Reason `PMU_ENGINE` reset could not be confirmed after a post-start error or timeout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuiesceFailure {
    Io(NvStatus),
    ResetNotAsserted(u32),
}

/// Errors from `GV11B` ACR parsing, blob composition and PMU boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Fw(gv11b_fw::Error),
    Io(NvStatus),
    Truncated,
    InvalidBounds,
    InvalidWpr,
    DmaOutOfRange,
    BufferTooSmall,
    InvalidFalcons,
    ImemTooSmall,
    DmemTooSmall,
    ScrubTimeout,
    HaltTimeout,
    /// PMU timed out and `PMU_ENGINE` reset could not be confirmed; keep DMA buffers pinned.
    HaltTimeoutUnquiesced(QuiesceFailure),
    /// Post-start I/O failed (`STARTCPU` write or `CPUCTL` poll) and `PMU_ENGINE` reset could
    /// not be confirmed; keep DMA buffers pinned while preserving the original `cause`.
    PostStartIoUnquiesced {
        cause: NvStatus,
        reset: QuiesceFailure,
    },
    AcrFailed(AcrStatus),
}

impl From<NvStatus> for Error {
    fn from(status: NvStatus) -> Self {
        Self::Io(status)
    }
}

/// Fuse and SCP security state read before any falcon access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SecurityState {
    pub priv_sec_en: bool,
    pub sec_debug_en: bool,
    pub debug_mode: bool,
}

/// Which signed HS ACR image matches the SCP debug state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcrImage {
    /// `acr_ucode_prod.bin`.
    Prod,
    /// `acr_ucode_dbg.bin`.
    Dbg,
}

impl SecurityState {
    /// The ACR is only run when `priv_sec_en` is fused.
    pub const fn needs_acr(&self) -> bool {
        self.priv_sec_en
    }

    /// `gv11b_pmu_is_debug_mode_en` picks the dbg image, else prod.
    pub const fn image(&self) -> AcrImage {
        if self.debug_mode {
            AcrImage::Dbg
        } else {
            AcrImage::Prod
        }
    }
}

const GENERIC: NvStatus = NvStatus(0xffff);

/// Returns `true` if `val` is a PRI bus fault or unpowered all-ones readback.
pub const fn is_pri_error(v: u32) -> bool {
    v == u32::MAX || (v >> 20) == 0xbad
}

fn read_checked_status<R: RegisterIo>(io: &mut R, reg: u32) -> Result<u32, NvStatus> {
    let val = io.read32(reg)?;
    if is_pri_error(val) {
        return Err(GENERIC);
    }
    Ok(val)
}

fn read_checked<R: RegisterIo>(io: &mut R, reg: u32) -> Result<u32, Error> {
    read_checked_status(io, reg).map_err(Error::Io)
}

/// Reads `priv_sec_en`, `sec_debug_en` and the PMU SCP debug bit.
pub fn read_security_state<R: RegisterIo>(io: &mut R) -> Result<SecurityState, Error> {
    let priv_sec_en = read_checked(io, FUSE_OPT_PRIV_SEC_EN)? != 0;
    let sec_debug_en = read_checked(io, FUSE_OPT_SEC_DEBUG_EN)? != 0;
    let debug_mode = read_checked(io, PWR_PMU_SCPCTL_STAT)? & SCPCTL_STAT_DEBUG_MODE != 0;
    Ok(SecurityState {
        priv_sec_en,
        sec_debug_en,
        debug_mode,
    })
}

/// Firmware-programmed WPR1 region `[start, end)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Wpr1 {
    pub start: u64,
    pub end: u64,
}

/// Reads `FB_MMU_WPR_INFO` retry count until selected index echoes back.
const WPR_INFO_POLLS: u32 = 16;

impl Wpr1 {
    pub const fn size(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    fn validate(&self) -> Result<(), Error> {
        let align_mask = GV11B_WPR_ALIGN_BYTES - 1;
        if self.start == 0 || self.start >= self.end {
            return Err(Error::InvalidWpr);
        }
        check_dma(self.start, self.size())?;
        if (self.start & align_mask) != 0 || (self.end & align_mask) != 0 {
            return Err(Error::InvalidWpr);
        }
        Ok(())
    }
}

fn read_wpr_info<R: RegisterIo>(io: &mut R, index: u32) -> Result<u64, Error> {
    let want = index & 0xf;
    for _ in 0..WPR_INFO_POLLS {
        io.write32(FB_MMU_WPR_INFO, want)?;
        let val = io.read32(FB_MMU_WPR_INFO)?;
        if is_pri_error(val) {
            return Err(Error::Io(GENERIC));
        }
        if val & 0xf == want {
            return Ok(((val & !0xf) as u64) << 8);
        }
    }
    Err(Error::InvalidWpr)
}

/// Reads WPR1 from `0x100cd4` index 2/3 and checks it against the 40-bit DMA window.
pub fn read_wpr1_bounds<R: RegisterIo>(io: &mut R) -> Result<Wpr1, Error> {
    let start = read_wpr_info(io, WPR_INFO_WPR1_LO)?;
    let end = read_wpr_info(io, WPR_INFO_WPR1_HI)? + WPR_HI_ADJUST;
    let wpr = Wpr1 { start, end };
    wpr.validate()?;
    Ok(wpr)
}

/// Validated no-BL HS ACR image (`nvfw_hs_header` + `nvfw_hs_load_header`).
/// Payload offsets other than `bin` and `sig_*_off` are relative to
/// `bin.data_offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HsAcrImage {
    pub bin: AcrHeader,
    pub non_sec_code_off: u32,
    pub non_sec_code_size: u32,
    pub app_code_off: u32,
    pub app_code_size: u32,
    pub data_off: u32,
    pub data_size: u32,
    pub sig_dbg_off: u32,
    pub sig_prod_off: u32,
    pub sig_patch_loc: u32,
    pub sig_size: u32,
}

impl HsAcrImage {
    /// Returns the image payload (IMEM/DMEM source) from the firmware file.
    pub fn payload<'a>(&self, file: &'a [u8]) -> Option<&'a [u8]> {
        self.bin.data(file)
    }

    fn seg<'a>(&self, file: &'a [u8], off: u32, size: u32) -> Option<&'a [u8]> {
        self.payload(file)?
            .get(off as usize..off.checked_add(size)? as usize)
    }

    /// File offset of the selected (`Prod` or `Dbg`) HS signature.
    pub const fn sig_offset(&self, image: AcrImage) -> u32 {
        match image {
            AcrImage::Prod => self.sig_prod_off,
            AcrImage::Dbg => self.sig_dbg_off,
        }
    }

    /// Returns the selected (`Prod` or `Dbg`) HS signature slice from `file`.
    pub fn signature<'a>(&self, file: &'a [u8], image: AcrImage) -> Option<&'a [u8]> {
        let off = self.sig_offset(image) as usize;
        file.get(off..off.checked_add(self.sig_size as usize)?)
    }

    /// File offset of the `flcn_acr_desc_v1` at the start of the DMEM image.
    pub fn desc_file_offset(&self) -> usize {
        self.bin.data_offset as usize + self.data_off as usize
    }
}

fn word(bytes: &[u8], off: usize) -> Result<u32, Error> {
    read_u32_le(bytes, off).ok_or(Error::Truncated)
}

fn span(off: u32, size: u32, limit: u32) -> Result<(), Error> {
    match off.checked_add(size) {
        Some(end) if end <= limit => Ok(()),
        _ => Err(Error::InvalidBounds),
    }
}

fn is_words(size: u32) -> bool {
    size != 0 && size & 3 == 0
}

/// Parses `acr_ucode_{prod,dbg}.bin` and bounds-checks every segment, the
/// signature patch location and the `flcn_acr_desc_v1` slot.
pub fn parse_hs_acr_image(file: &[u8]) -> Result<HsAcrImage, Error> {
    let bin = gv11b_fw::parse_acr_header(file).map_err(Error::Fw)?;
    let file = &file[..bin.bin_size as usize];
    let hdr = bin.header(file).ok_or(Error::InvalidBounds)?;
    let sig_dbg_off = word(hdr, 0x00).map_err(|_| Error::InvalidBounds)?;
    let sig_size = word(hdr, 0x04).map_err(|_| Error::InvalidBounds)?;
    let sig_prod_off = word(hdr, 0x08).map_err(|_| Error::InvalidBounds)?;
    let sig_prod_size = word(hdr, 0x0c).map_err(|_| Error::InvalidBounds)?;
    let sig_patch_loc = word(
        file,
        word(hdr, 0x10).map_err(|_| Error::InvalidBounds)? as usize,
    )?;
    let sig_index = word(
        file,
        word(hdr, 0x14).map_err(|_| Error::InvalidBounds)? as usize,
    )?;
    let load_off = word(hdr, 0x18).map_err(|_| Error::InvalidBounds)?;
    let load = load_off as usize;
    let load_size = word(hdr, 0x1c).map_err(|_| Error::InvalidBounds)?;
    let file_len = bin.bin_size;
    if load_size < 0x24 {
        return Err(Error::InvalidBounds);
    }
    span(load_off, load_size, file_len)?;
    if word(file, load + 0x10)? != 1 {
        return Err(Error::InvalidBounds);
    }
    let sig_dbg_off = sig_dbg_off
        .checked_add(sig_index)
        .ok_or(Error::InvalidBounds)?;
    let sig_prod_off = sig_prod_off
        .checked_add(sig_index)
        .ok_or(Error::InvalidBounds)?;
    if sig_size != sig_prod_size {
        return Err(Error::InvalidBounds);
    }
    span(sig_dbg_off, sig_size, file_len)?;
    span(sig_prod_off, sig_size, file_len)?;
    let img = HsAcrImage {
        bin,
        non_sec_code_off: word(file, load)?,
        non_sec_code_size: word(file, load + 0x04)?,
        data_off: word(file, load + 0x08)?,
        data_size: word(file, load + 0x0c)?,
        app_code_off: word(file, load + 0x14)?,
        app_code_size: word(file, load + 0x18)?,
        sig_dbg_off,
        sig_prod_off,
        sig_patch_loc,
        sig_size,
    };
    check_load_layout(&img)?;
    Ok(img)
}

fn check_load_layout(img: &HsAcrImage) -> Result<(), Error> {
    let len = img.bin.data_size;
    span(img.non_sec_code_off, img.non_sec_code_size, len)?;
    span(img.app_code_off, img.app_code_size, len)?;
    span(img.data_off, img.data_size, len)?;
    let dmem_end = img.data_off + img.data_size;
    if img.sig_patch_loc < img.data_off {
        return Err(Error::InvalidBounds);
    }
    span(img.sig_patch_loc, img.sig_size, dmem_end)?;
    let sig_lo = img.sig_patch_loc - img.data_off;
    let sig_hi = sig_lo + img.sig_size;
    if sig_lo < (DESC_BLOB_START + 8) as u32 && (DESC_WPR_OFFSET as u32) < sig_hi {
        return Err(Error::InvalidBounds);
    }
    if (img.data_size as usize) < ACR_DESC_V1_BYTES
        || !is_words(img.non_sec_code_size)
        || !is_words(img.app_code_size)
        || !is_words(img.data_size)
        || !img.non_sec_code_off.is_multiple_of(BLOCK)
        || !img.app_code_off.is_multiple_of(BLOCK)
    {
        return Err(Error::InvalidBounds);
    }
    let non_sec_end = add(img.non_sec_code_off, align(img.non_sec_code_size, BLOCK)?)?;
    let app_end = add(img.app_code_off, align(img.app_code_size, BLOCK)?)?;
    if non_sec_end > img.app_code_off && app_end > img.non_sec_code_off {
        return Err(Error::InvalidBounds);
    }
    Ok(())
}

fn check_dma(base: u64, size: u64) -> Result<(), Error> {
    match base.checked_add(size) {
        Some(end) if end <= 1u64 << GV11B_DMA_BITS => Ok(()),
        _ => Err(Error::DmaOutOfRange),
    }
}

/// Copies the selected (`Prod` or `Dbg`) HS signature into `sig_patch_loc`.
pub fn patch_hs_signature(file: &mut [u8], img: &HsAcrImage, image: AcrImage) -> Result<(), Error> {
    let src = img.sig_offset(image) as usize;
    let len = img.sig_size as usize;
    let src_end = src.checked_add(len).ok_or(Error::InvalidBounds)?;
    let dst = (img.bin.data_offset as usize)
        .checked_add(img.sig_patch_loc as usize)
        .ok_or(Error::InvalidBounds)?;
    let dst_end = dst.checked_add(len).ok_or(Error::InvalidBounds)?;
    if src_end > file.len() || dst_end > file.len() {
        return Err(Error::Truncated);
    }
    copy_within(file, src, len, dst);
    Ok(())
}

/// Patches the non-WPR blob location into the image's `flcn_acr_desc_v1`
/// (`acr_sw_gv11b.c:58-105`): one region, `wpr_offset = 0`, zeroed
/// `region_props` (the ACR reads WPR1 from hardware).
///
/// `wpr_region_id` (`0x210`) and `mmu_memory_range` (`0x218`) are left as
/// shipped: nvgpu writes only `nonwpr_ucode_blob_{start,size}`,
/// `regions.no_regions` and `wpr_offset` on `GV11B`. The dGPU-style
/// `wpr_region_id = 1` / `no_regions = 2` of `gm200_acr_load_setup` does not
/// apply, and the L4T images ship a zeroed descriptor, so no value is forced.
pub fn patch_acr_desc_v1(
    file: &mut [u8],
    img: &HsAcrImage,
    blob_start: u64,
    blob_size: u32,
) -> Result<(), Error> {
    check_dma(blob_start, blob_size as u64)?;
    let off = img.desc_file_offset();
    let desc = file
        .get_mut(off..off + ACR_DESC_V1_BYTES)
        .ok_or(Error::Truncated)?;
    put_u32(desc, DESC_WPR_OFFSET, 0);
    put_u32(desc, DESC_NO_REGIONS, 1);
    zero(&mut desc[DESC_REGION_PROPS..DESC_BLOB_SIZE]);
    put_u32(desc, DESC_BLOB_SIZE, blob_size);
    put_u64(desc, DESC_BLOB_START, blob_start);
    Ok(())
}

/// LS falcons bootstrapped by the HS ACR on `GV11B` (no LS PMU).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsFalcon {
    Fecs = 2,
    Gpccs = 3,
}

/// One LS falcon's inputs: `fecs.bin`/`gpccs.bin` BL, netlist inst/data, 108-B sig.
#[derive(Clone, Copy, Debug)]
pub struct LsFalconFw<'a> {
    pub id: LsFalcon,
    pub desc: FalconCtxswDesc,
    pub bootloader: &'a [u8],
    pub inst: &'a [u8],
    pub data: &'a [u8],
    pub sig: &'a [u8],
}

/// Placement of one LS falcon inside the blob (`lsb_header_v1` tail values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LsbPlacement {
    pub lsb_offset: u32,
    pub ucode_off: u32,
    pub ucode_size: u32,
    pub data_size: u32,
    pub bl_code_size: u32,
    pub bl_imem_off: u32,
    pub bl_data_off: u32,
    pub bl_data_size: u32,
    pub app_code_off: u32,
    pub app_code_size: u32,
    pub app_data_off: u32,
    pub app_data_size: u32,
    pub flags: u32,
}

/// Result of `compose_wpr_blob`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WprBlob {
    pub size: u32,
    pub count: usize,
    pub lsb: [Option<LsbPlacement>; MAX_LS_FALCONS],
}

fn align(value: u32, to: u32) -> Result<u32, Error> {
    value
        .checked_add(to - 1)
        .map(|v| v & !(to - 1))
        .ok_or(Error::InvalidBounds)
}

fn len32(bytes: &[u8]) -> Result<u32, Error> {
    u32::try_from(bytes.len()).map_err(|_| Error::InvalidBounds)
}

/// `ls_falcon_ucode_desc.app_resident_{code,data}_size`: FECS keeps the raw
/// netlist sizes, GPCCS rounds them to 256 B (`nvgpu_acr_lsf_{fecs,gpccs}_ucode_details`).
/// These feed only `flcn_bl_dmem_desc_v2`; the `lsb_header_v1` tail always
/// carries the 256-B-aligned sizes (`lsf_gen_wpr_requirements`).
fn resident(id: LsFalcon, size: u32) -> Result<u32, Error> {
    match id {
        LsFalcon::Fecs => Ok(size),
        LsFalcon::Gpccs => align(size, BLOCK),
    }
}

fn add(a: u32, b: u32) -> Result<u32, Error> {
    a.checked_add(b).ok_or(Error::InvalidBounds)
}

fn place(fw: &LsFalconFw<'_>, at: u32) -> Result<(LsbPlacement, u32), Error> {
    let lsb_offset = align(at, LSB_ALIGN)?;
    let ucode_off = align(add(lsb_offset, LSB_HEADER_V1_BYTES as u32)?, UCODE_ALIGN)?;
    let bl_code_size = align(len32(fw.bootloader)?, BLOCK)?;
    let code = align(len32(fw.inst)?, BLOCK)?;
    let data = align(len32(fw.data)?, BLOCK)?;
    let ucode_size = add(bl_code_size, code)?;
    let image_size = add(ucode_size, data)?;
    let bl_data_off = align(add(ucode_off, image_size)?, BLOCK)?;
    let bl_data_size = align(BL_DMEM_DESC_V2_BYTES as u32, BLOCK)?;
    let p = LsbPlacement {
        lsb_offset,
        ucode_off,
        ucode_size,
        data_size: data,
        bl_code_size,
        bl_imem_off: fw.desc.imem_offset,
        bl_data_off,
        bl_data_size,
        // `lsf_gen_wpr_requirements` (non-PMU falcons): app_code_size =
        // ucode_size - bl_code_size, app_data_size = data_size.
        app_code_off: bl_code_size,
        app_code_size: code,
        app_data_off: ucode_size,
        app_data_size: data,
        flags: match fw.id {
            LsFalcon::Fecs => 0,
            LsFalcon::Gpccs => FLAG_FORCE_PRIV_LOAD,
        },
    };
    Ok((p, add(bl_data_off, bl_data_size)?))
}

/// Netlist FECS/GPCCS inst/data regions are variable-length (not word
/// multiples); nvgpu copies `code.size`/`data.size` bytes verbatim.
fn is_region_len(bytes: &[u8]) -> bool {
    !bytes.is_empty() && u32::try_from(bytes.len()).is_ok()
}

fn check_falcons(falcons: &[LsFalconFw<'_>]) -> Result<(), Error> {
    if falcons.is_empty() || falcons.len() > MAX_LS_FALCONS {
        return Err(Error::InvalidFalcons);
    }
    if falcons.len() == 2 && falcons[0].id == falcons[1].id {
        return Err(Error::InvalidFalcons);
    }
    for fw in falcons {
        if fw.sig.len() != TEGRA_LS_SIG_BYTES
            || fw.bootloader.len() != fw.desc.size as usize
            || !is_region_len(fw.inst)
            || !is_region_len(fw.data)
        {
            return Err(Error::InvalidFalcons);
        }
    }
    Ok(())
}

fn write_wpr_header(out: &mut [u8], slot: usize, fw: &LsFalconFw<'_>, p: &LsbPlacement) {
    let off = slot * WPR_HEADER_V1_BYTES;
    let version = read_u32_le(fw.sig, SIG_VERSION).unwrap_or(0);
    put_u32(out, off, fw.id as u32);
    put_u32(out, off + 4, p.lsb_offset);
    put_u32(out, off + 8, FALCON_ID_PMU);
    put_u32(out, off + 12, 0);
    put_u32(out, off + 16, version);
    put_u32(out, off + 20, WPR_STATUS_COPY);
}

fn write_lsb(out: &mut [u8], fw: &LsFalconFw<'_>, p: &LsbPlacement) {
    let lsb = p.lsb_offset as usize;
    copy(&mut out[lsb..lsb + TEGRA_LS_SIG_BYTES], fw.sig);
    put_u32(out, lsb + SIG_FALCON_ID, fw.id as u32);
    let tail = [
        p.ucode_off,
        p.ucode_size,
        p.data_size,
        p.bl_code_size,
        p.bl_imem_off,
        p.bl_data_off,
        p.bl_data_size,
        p.app_code_off,
        p.app_code_size,
        p.app_data_off,
        p.app_data_size,
        p.flags,
    ];
    for (i, value) in tail.into_iter().enumerate() {
        put_u32(out, lsb + LSF_SIGNATURE_V1_BYTES + i * 4, value);
    }
}

fn copy_at(out: &mut [u8], at: u32, src: &[u8]) {
    let at = at as usize;
    copy(&mut out[at..at + src.len()], src);
}

fn write_image(out: &mut [u8], fw: &LsFalconFw<'_>, p: &LsbPlacement) {
    copy_at(out, p.ucode_off, fw.bootloader);
    copy_at(out, p.ucode_off + p.app_code_off, fw.inst);
    copy_at(out, p.ucode_off + p.app_data_off, fw.data);
}

/// `lsfm_populate_flcn_bl_dmem_desc`: `code_dma_base = wpr_base + ucode_off +
/// app_start_offset`, `data_dma_base = code + app_resident_data_offset`,
/// `non_sec_code_size`/`data_size` = `app_resident_{code,data}_size`.
fn write_bl_desc(
    out: &mut [u8],
    fw: &LsFalconFw<'_>,
    p: &LsbPlacement,
    wpr: &Wpr1,
) -> Result<(), Error> {
    let code = wpr.start + p.ucode_off as u64 + p.app_code_off as u64;
    let data = code + (p.app_data_off - p.app_code_off) as u64;
    let off = p.bl_data_off as usize;
    put_u32(out, off + 0x20, 0);
    put_u64(out, off + 0x24, code);
    put_u32(out, off + 0x2c, 0);
    put_u32(out, off + 0x30, resident(fw.id, len32(fw.inst)?)?);
    put_u32(out, off + 0x3c, 0);
    put_u64(out, off + 0x40, data);
    put_u32(out, off + 0x48, resident(fw.id, len32(fw.data)?)?);
    Ok(())
}

/// Lays out the non-WPR LS blob into `out` and returns its size. nvgpu orders
/// the falcons `[GPCCS, FECS]`. BL DMA bases are WPR1-relative because the
/// HS ACR copies the blob verbatim to `wpr.start`.
pub fn compose_wpr_blob(
    out: &mut [u8],
    falcons: &[LsFalconFw<'_>],
    wpr: &Wpr1,
) -> Result<WprBlob, Error> {
    check_falcons(falcons)?;
    wpr.validate()?;
    let mut blob = WprBlob {
        size: 0,
        count: falcons.len(),
        lsb: [None; MAX_LS_FALCONS],
    };
    let mut at = (WPR_HEADER_V1_BYTES * (falcons.len() + 1)) as u32;
    for (slot, fw) in falcons.iter().enumerate() {
        let (p, next) = place(fw, at)?;
        blob.lsb[slot] = Some(p);
        at = next;
    }
    blob.size = at;
    if out.len() < at as usize {
        return Err(Error::BufferTooSmall);
    }
    if at as u64 > wpr.size() {
        return Err(Error::InvalidWpr);
    }
    zero(&mut out[..at as usize]);
    for (slot, fw) in falcons.iter().enumerate() {
        let Some(p) = blob.lsb[slot] else {
            return Err(Error::InvalidFalcons);
        };
        write_wpr_header(out, slot, fw, &p);
        write_lsb(out, fw, &p);
        write_image(out, fw, &p);
        write_bl_desc(out, fw, &p, wpr)?;
    }
    put_u32(
        out,
        falcons.len() * WPR_HEADER_V1_BYTES,
        WPR_HEADER_V1_TERMINATOR,
    );
    Ok(blob)
}

/// Checks the sysmem non-WPR blob the HS ACR copies into WPR1 before
/// `patch_acr_desc_v1`: non-empty, inside the 40-bit DMA window, no larger than
/// WPR1 and disjoint from it (WPR1 is firmware-locked against CPU/DMA writes,
/// so the blob must live in ordinary sysmem).
pub fn validate_nonwpr_blob(blob_start: u64, blob_size: u32, wpr: &Wpr1) -> Result<(), Error> {
    wpr.validate()?;
    if blob_start == 0 || blob_size == 0 {
        return Err(Error::InvalidBounds);
    }
    let size = blob_size as u64;
    check_dma(blob_start, size)?;
    if size > wpr.size() {
        return Err(Error::InvalidWpr);
    }
    if blob_start < wpr.end && wpr.start < blob_start + size {
        return Err(Error::InvalidWpr);
    }
    Ok(())
}

/// Sysmem aperture of the PMU instance block; `GV11B` has no VRAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SysAperture {
    /// `pwr_pmu_new_instblk_target_sys_coh` (DT `dma-coherent`).
    SystemCoherent = 2,
    /// `pwr_pmu_new_instblk_target_sys_ncoh`.
    SystemNoncoherent = 3,
}

impl SysAperture {
    const fn fbif_target(self) -> u32 {
        match self {
            Self::SystemCoherent => FBIF_COHERENT_SYSMEM,
            Self::SystemNoncoherent => FBIF_NONCOHERENT_SYSMEM,
        }
    }
}

/// PMU instance block used by `gv11b_pmu_flcn_setup_boot_config`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PmuInstBlock {
    pub phys: u64,
    pub aperture: SysAperture,
}

impl PmuInstBlock {
    fn validate(&self) -> Result<(), Error> {
        if self.phys & (UCODE_ALIGN as u64 - 1) != 0 {
            return Err(Error::InvalidBounds);
        }
        check_dma(self.phys, UCODE_ALIGN as u64)
    }
}

/// Post-halt ACR status registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcrStatus {
    pub mailbox0: u32,
    pub mailbox1: u32,
    pub bar0_error: u32,
    pub ecc_status: u32,
}

fn poll<R: RegisterIo, D: FnMut(u32)>(
    io: &mut R,
    delay: &mut D,
    reg: u32,
    mask: u32,
    want: u32,
    polls: u32,
) -> Result<bool, NvStatus> {
    for _ in 0..polls {
        let v = read_checked_status(io, reg)?;
        if v & mask == want {
            return Ok(true);
        }
        delay(POLL_STEP_US);
    }
    Ok(false)
}

fn modify<R: RegisterIo>(io: &mut R, reg: u32, clear: u32, set: u32) -> Result<(), Error> {
    let value = read_checked(io, reg)?;
    io.write32(reg, (value & !clear) | set)?;
    Ok(())
}

/// Asserts `PMU_ENGINE` reset and reads it back to flush posted writes and confirm quiescence.
fn assert_pmu_reset<R: RegisterIo>(io: &mut R) -> Result<(), QuiesceFailure> {
    let cur = io.read32(PMU_ENGINE).map_err(QuiesceFailure::Io)?;
    if is_pri_error(cur) {
        return Err(QuiesceFailure::ResetNotAsserted(cur));
    }
    io.write32(PMU_ENGINE, cur | ENGINE_RESET)
        .map_err(QuiesceFailure::Io)?;
    let val = io.read32(PMU_ENGINE).map_err(QuiesceFailure::Io)?;
    if is_pri_error(val) || val & ENGINE_RESET == 0 {
        return Err(QuiesceFailure::ResetNotAsserted(val));
    }
    Ok(())
}

/// `gv11b_pmu_engine_reset`: pulse `0x10a3c0` bit 0, then wait for IMEM/DMEM scrub.
fn reset_pmu<R: RegisterIo, D: FnMut(u32)>(io: &mut R, delay: &mut D) -> Result<(), Error> {
    modify(io, PMU_ENGINE, ENGINE_RESET, ENGINE_RESET)?;
    let asserted = read_checked(io, PMU_ENGINE)?;
    if asserted & ENGINE_RESET == 0 {
        return Err(Error::Io(GENERIC));
    }
    delay(RESET_HOLD_US);
    modify(io, PMU_ENGINE, ENGINE_RESET, 0)?;
    let deasserted = read_checked(io, PMU_ENGINE)?;
    if deasserted & ENGINE_RESET != 0 {
        return Err(Error::Io(GENERIC));
    }
    if !poll(io, delay, PMU_DMACTL, DMACTL_SCRUBBING, 0, SCRUB_POLLS)? {
        return Err(Error::ScrubTimeout);
    }
    Ok(())
}

/// `gv11b_pmu_flcn_setup_boot_config`: sysmem FBIF apertures and the instance block.
fn setup_boot_config_with_publish<R: RegisterIo, P: FnMut()>(
    io: &mut R,
    inst: &PmuInstBlock,
    mut on_publish: P,
) -> Result<(), Error> {
    inst.validate()?;
    let inst_cfg = FBIF_PHYSICAL | inst.aperture.fbif_target();
    let fbif = [
        inst_cfg,
        0,
        inst_cfg,
        FBIF_PHYSICAL | FBIF_COHERENT_SYSMEM,
        FBIF_PHYSICAL | FBIF_NONCOHERENT_SYSMEM,
    ];
    for (i, value) in fbif.into_iter().enumerate() {
        io.write32(PMU_FBIF_TRANSCFG + 4 * i as u32, value)?;
    }
    io.write32(PMU_MAILBOX1, 0)?;
    modify(io, PMU_ITFEN, 0, ITFEN_CTXEN)?;
    on_publish();
    let ptr = (inst.phys >> 12) as u32;
    io.write32(
        PMU_NEW_INSTBLK,
        ptr | NEW_INSTBLK_VALID | (inst.aperture as u32) << 28,
    )?;
    Ok(())
}

fn write_words<R: RegisterIo>(io: &mut R, reg: u32, bytes: &[u8]) -> Result<(), Error> {
    for chunk in bytes.as_chunks::<4>().0 {
        io.write32(reg, u32::from_le_bytes(*chunk))?;
    }
    Ok(())
}

/// PIO IMEM load: one tag per 256-B block, last block zero-padded.
fn load_imem<R: RegisterIo>(
    io: &mut R,
    dst: u32,
    tag: u32,
    secure: bool,
    bytes: &[u8],
) -> Result<(), Error> {
    let sec = if secure { IMEMC_SECURE } else { 0 };
    io.write32(PMU_IMEMC, MEMC_AINCW | sec | (dst & 0xffff))?;
    for (tag, block) in (tag..).zip(bytes.chunks(BLOCK as usize)) {
        io.write32(PMU_IMEMT, tag)?;
        write_words(io, PMU_IMEMD, block)?;
        for _ in 0..(BLOCK as usize - block.len()) / 4 {
            io.write32(PMU_IMEMD, 0)?;
        }
    }
    Ok(())
}

fn check_hwcfg<R: RegisterIo>(io: &mut R, img: &HsAcrImage) -> Result<(), Error> {
    let hwcfg = read_checked(io, PMU_HWCFG)?;
    // `PMU_IMEMC` destination address field is 16-bit (`[15:0]`, 64 KiB).
    let imem = ((hwcfg & 0x1ff) * BLOCK).min(0x1_0000);
    let dmem = ((hwcfg >> 9) & 0x1ff) * BLOCK;
    let non_sec_end = add(img.non_sec_code_off, align(img.non_sec_code_size, BLOCK)?)?;
    let sec_end = add(img.app_code_off, align(img.app_code_size, BLOCK)?)?;
    if non_sec_end > imem || sec_end > imem {
        return Err(Error::ImemTooSmall);
    }
    if img.data_size > dmem {
        return Err(Error::DmemTooSmall);
    }
    Ok(())
}

fn write_dmem_patched<R: RegisterIo>(
    io: &mut R,
    dmem: &[u8],
    patch_off: usize,
    sig: &[u8],
) -> Result<(), Error> {
    let patch_end = patch_off
        .checked_add(sig.len())
        .filter(|&end| end <= dmem.len())
        .ok_or(Error::InvalidBounds)?;
    for (idx, chunk) in dmem.as_chunks::<4>().0.iter().enumerate() {
        let base = idx * 4;
        let mut word = *chunk;
        for (byte_idx, byte) in word.iter_mut().enumerate() {
            let pos = base + byte_idx;
            if pos >= patch_off && pos < patch_end {
                *byte = sig[pos - patch_off];
            }
        }
        io.write32(PMU_DMEMD, u32::from_le_bytes(word))?;
    }
    Ok(())
}

fn load_hs_image<R: RegisterIo>(
    io: &mut R,
    file: &[u8],
    img: &HsAcrImage,
    image: AcrImage,
) -> Result<(), Error> {
    let nmem = img
        .seg(file, img.non_sec_code_off, img.non_sec_code_size)
        .ok_or(Error::Truncated)?;
    let imem = img
        .seg(file, img.app_code_off, img.app_code_size)
        .ok_or(Error::Truncated)?;
    let dmem = img
        .seg(file, img.data_off, img.data_size)
        .ok_or(Error::Truncated)?;
    let sig = img.signature(file, image).ok_or(Error::Truncated)?;
    let patch_off = img
        .sig_patch_loc
        .checked_sub(img.data_off)
        .ok_or(Error::InvalidBounds)? as usize;
    load_imem(
        io,
        img.non_sec_code_off,
        img.non_sec_code_off / BLOCK,
        false,
        nmem,
    )?;
    load_imem(io, img.app_code_off, img.app_code_off / BLOCK, true, imem)?;
    io.write32(PMU_DMEMC, MEMC_AINCW)?;
    write_dmem_patched(io, dmem, patch_off, sig)
}

/// Boots the patched HS ACR on the PMU falcon by PIO and waits for halt
/// (`nvgpu_falcon_hs_ucode_load_bootstrap` + `nvgpu_acr_wait_for_completion`).
/// `file` must already carry `patch_acr_desc_v1`; `image` selects the prod or
/// dbg HS signature patched into `sig_patch_loc` during DMEM upload.
///
/// Buffer-lifetime contract: `inst` and the WPR sysmem blob referenced by `file`
/// must remain pinned while the PMU executes. Before calling this function, the
/// caller must make the blob and any initialized instance-block contents visible
/// to the device (requiring a cache clean/publish on noncoherent mappings;
/// coherent DMA allocations satisfy this without an explicit clean).
///
/// On `Error::HaltTimeout` or `Error::Io` after `CPUCTL_STARTCPU`, `PMU_ENGINE`
/// reset has been asserted and confirmed by readback so buffers may be released.
/// On `Error::HaltTimeoutUnquiesced` or `Error::PostStartIoUnquiesced`, reset
/// confirmation failed and callers MUST keep buffers pinned until GPU/platform
/// reset completes. When `PMU_BAR0_ERROR_STATUS` is nonzero, the observed value is
/// written back to clear the latch before returning `Error::AcrFailed(status)`;
/// any write-back I/O error is ignored so the captured status is never masked.
pub fn run_pmu_hs_acr<R: RegisterIo, D: FnMut(u32)>(
    io: &mut R,
    delay: D,
    file: &[u8],
    img: &HsAcrImage,
    image: AcrImage,
    inst: &PmuInstBlock,
) -> Result<AcrStatus, Error> {
    run_pmu_hs_acr_with_publish(io, delay, file, img, image, inst, || {})
}

/// Same as `run_pmu_hs_acr`, invoking `on_publish` immediately before writing
/// `PMU_NEW_INSTBLK` (the first hardware write exposing `inst` or the LS blob).
pub fn run_pmu_hs_acr_with_publish<R: RegisterIo, D: FnMut(u32), P: FnMut()>(
    io: &mut R,
    mut delay: D,
    file: &[u8],
    img: &HsAcrImage,
    image: AcrImage,
    inst: &PmuInstBlock,
    on_publish: P,
) -> Result<AcrStatus, Error> {
    inst.validate()?;
    reset_pmu(io, &mut delay)?;
    check_hwcfg(io, img)?;
    setup_boot_config_with_publish(io, inst, on_publish)?;
    load_hs_image(io, file, img, image)?;
    io.write32(PMU_MAILBOX0, ACR_MAILBOX0_SENTINEL)?;
    io.write32(PMU_DMACTL, 0)?;
    io.write32(PMU_BOOTVEC, img.non_sec_code_off)?;
    if let Err(cause) = io.write32(PMU_CPUCTL, CPUCTL_STARTCPU) {
        return match assert_pmu_reset(io) {
            Ok(()) => Err(Error::Io(cause)),
            Err(reset) => Err(Error::PostStartIoUnquiesced { cause, reset }),
        };
    }
    match poll(
        io,
        &mut delay,
        PMU_CPUCTL,
        CPUCTL_HALTED,
        CPUCTL_HALTED,
        HALT_POLLS,
    ) {
        Ok(true) => {}
        Ok(false) => {
            return match assert_pmu_reset(io) {
                Ok(()) => Err(Error::HaltTimeout),
                Err(reset) => Err(Error::HaltTimeoutUnquiesced(reset)),
            };
        }
        Err(cause) => {
            return match assert_pmu_reset(io) {
                Ok(()) => Err(Error::Io(cause)),
                Err(reset) => Err(Error::PostStartIoUnquiesced { cause, reset }),
            };
        }
    }
    let read_post_halt = |io: &mut R, reg: u32| -> Result<u32, Error> {
        read_checked_status(io, reg).map_err(|cause| match assert_pmu_reset(io) {
            Ok(()) => Error::Io(cause),
            Err(reset) => Error::PostStartIoUnquiesced { cause, reset },
        })
    };
    let status = AcrStatus {
        mailbox0: read_post_halt(io, PMU_MAILBOX0)?,
        mailbox1: read_post_halt(io, PMU_MAILBOX1)?,
        bar0_error: read_post_halt(io, PMU_BAR0_ERROR_STATUS)?,
        ecc_status: read_post_halt(io, PMU_ECC_STATUS)?,
    };
    if status.bar0_error != 0 {
        let _ = io.write32(PMU_BAR0_ERROR_STATUS, status.bar0_error);
    }
    if status.mailbox0 != 0
        || status.bar0_error != 0
        || status.ecc_status & PMU_ECC_UNCORRECTED_MASK != 0
    {
        return Err(Error::AcrFailed(status));
    }
    Ok(status)
}

#[cfg(test)]
#[path = "gv11b_acr_tests.rs"]
mod tests;
