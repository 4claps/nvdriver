//! Maxwell/Pascal EVO (`v02_01` / `v02_05` / `v02_08`) display plane-flip pushbuffer
//! encoders and channel BAR0 helpers:
//! - `NV927C_BASE_CHANNEL_DMA` primary surface flip, disable, scanline & notifier decode
//! - `NV917E_OVERLAY_CHANNEL_DMA` overlay plane flip & disable
//! - `NV917B_OVERLAY_IMM_CHANNEL_PIO` immediate overlay point-out move & `FREE` slot query
//! - EVO DMA channel `PUT` commit & `GET` read across Core / Base / Overlay user areas
//!
//! Evidence sources:
//! - `[D]` Official `NVIDIA/open-gpu-doc` MIT class headers:
//!   `classes/display/cl927c.h`, `cl917e.h`, `cl917b.h`, `cl917a.h`, `cl987d.h`.
//! - `[D]` Official `NVIDIA/open-gpu-kernel-modules` MIT `nvkms-evo1.c`
//!   (`nvEvoGetHeadSetStoragePitchValue`: blocklinear in blocks, pitch in 256-byte units).
//! - `[O]` Stock `580.196.07` warm 1920x1080@60 modeset BAR0 mmiotrace on a real GP104
//!   (`10de:1b81`, EVO `v02_08`): Base channel `0x641000..=0x644000` (`PUT = 0x10/0x130/0x230`),
//!   Overlay channel `0x645000..=0x648000` (`PUT = 0x88`), storage `0x0000_1e00` (`30` blocks),
//!   format `0x0000_cf00` (`A8R8G8B8`).

use crate::gpu::bar0_poll::is_pri_fault_word;
use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::display::display_channels::{
    evo_user_area, evo_v0201_channel_num, evo_v0205_channel_num, DispChannelClass,
};
use crate::gpu::display::nvdisp_pushbuf::{
    pack_point_i16, pack_xy15, pack_xy16, PushBuf, PushBufError, DRM_FORMAT_ABGR16161616F,
    DRM_FORMAT_ABGR2101010, DRM_FORMAT_ABGR8888, DRM_FORMAT_ARGB8888, DRM_FORMAT_RGB565,
    DRM_FORMAT_XBGR2101010, DRM_FORMAT_XBGR8888, DRM_FORMAT_XRGB8888, RING_BYTES,
};
use crate::gpu::registers::RegisterIo;
use crate::gpu::stage::GPU_IS_LOST;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// Maximum block-height code supported by EVO `SURFACE_SET_STORAGE_BLOCK_HEIGHT` (`0..=5`:
/// `ONE_GOB` through `THIRTYTWO_GOBS`, `cl927c.h` / `cl917e.h` / `cl987d.h`).
pub const EVO_MAX_BLOCK_HEIGHT: u8 = 5;

/// Maximum 13-bit `SURFACE_SET_STORAGE_PITCH` field value (`bits [20:8]`).
pub const EVO_MAX_STORAGE_PITCH: u32 = 0x1fff;

/// `SURFACE_SET_STORAGE_MEMORY_LAYOUT_PITCH` (`bit 24`).
pub const EVO_STORAGE_LAYOUT_PITCH: u32 = 1 << 24;

/// Maximum 15-bit coordinate / dimension accepted by EVO overlay `POINT_IN` / `SIZE_IN` / `SIZE_OUT`.
pub const EVO_MAX_XY15: u16 = 0x7fff;

/// EVO DMA and PIO user-area register offsets (`cl987d.h`, `cl927c.h`, `cl917e.h`, `cl917b.h`, `cl917a.h`).
pub mod regs {
    /// DMA pushbuffer `PUT` pointer (`bits [11:2]`, 4 KiB ring).
    pub const EVO_DMA_PUT: u32 = 0x0000;
    /// DMA pushbuffer `GET` pointer (`bits [11:2]`, 4 KiB ring).
    pub const EVO_DMA_GET: u32 = 0x0004;
    /// Mask extracting `PUT_PTR` / `GET_PTR` (`bits [11:2]`).
    pub const EVO_DMA_PTR_MASK: u32 = 0x0ffc;
    /// PIO channel free FIFO slot counter (`NV917A_FREE` / `NV917B_FREE`, `bits [5:0]`).
    pub const EVO_PIO_FREE: u32 = 0x0008;
    pub const EVO_PIO_FREE_MASK: u32 = 0x003f;
    /// Base channel live raster scanline counter (`NV927C_GET_SCANLINE`, `bits [15:0]`).
    pub const NV927C_GET_SCANLINE: u32 = 0x0010;
    pub const NV927C_GET_SCANLINE_MASK: u32 = 0xffff;
}

/// `NV927C_BASE_CHANNEL_DMA` method byte offsets (`cl927c.h`).
pub mod base_methods {
    pub const UPDATE: u32 = 0x0080;
    pub const UPDATE_INTERLOCK_WITH_CORE: u32 = 1 << 0;
    pub const SET_PRESENT_CONTROL: u32 = 0x0084;
    pub const SET_SEMAPHORE_CONTROL: u32 = 0x0088;
    pub const SET_SEMAPHORE_ACQUIRE: u32 = 0x008c;
    pub const SET_SEMAPHORE_RELEASE: u32 = 0x0090;
    pub const SET_CONTEXT_DMA_SEMAPHORE: u32 = 0x0094;
    pub const SET_NOTIFIER_CONTROL: u32 = 0x00a0;
    pub const SET_CONTEXT_DMA_NOTIFIER: u32 = 0x00a4;
    pub const SET_CONTEXT_DMAS_ISO_0: u32 = 0x00c0;
    pub const SURFACE_SET_OFFSET_BASE: u32 = 0x0400;
    pub const SURFACE_SET_SIZE_BASE: u32 = 0x0408;
    pub const SURFACE_SET_STORAGE_BASE: u32 = 0x040c;
    pub const SURFACE_SET_PARAMS_BASE: u32 = 0x0410;
    pub const SURFACE_STRIDE: u32 = 0x0020;

    /// `NV927C_SURFACE_SET_PARAMS_GAMMA_SRGB` (`bit 2`).
    pub const SURFACE_PARAMS_GAMMA_SRGB: u32 = 1 << 2;
    /// `NV927C_SET_NOTIFIER_CONTROL_MODE_WRITE_AWAKEN` (`bit 30`).
    pub const NOTIFIER_CTRL_MODE_WRITE_AWAKEN: u32 = 1 << 30;
    /// `NV927C_SET_NOTIFIER_CONTROL_FORMAT_FOUR_WORD` (`bit 28`).
    pub const NOTIFIER_CTRL_FORMAT_FOUR_WORD: u32 = 1 << 28;
    /// `NV927C_SET_SEMAPHORE_CONTROL_FORMAT_FOUR_WORD` (`bit 28`).
    pub const SEMAPHORE_CTRL_FORMAT_FOUR_WORD: u32 = 1 << 28;
}

/// `NV917E_OVERLAY_CHANNEL_DMA` method byte offsets (`cl917e.h`).
pub mod overlay_methods {
    pub const UPDATE: u32 = 0x0080;
    pub const UPDATE_INTERLOCK_WITH_CORE: u32 = 1 << 0;
    pub const SET_PRESENT_CONTROL: u32 = 0x0084;
    pub const SET_CONTEXT_DMAS_ISO_0: u32 = 0x00c0;
    pub const SET_POINT_IN: u32 = 0x00e0;
    pub const SET_SIZE_IN: u32 = 0x00e4;
    pub const SET_SIZE_OUT: u32 = 0x00e8;
    pub const SET_COMPOSITION_CONTROL: u32 = 0x0100;
    pub const SURFACE_SET_OFFSET_0: u32 = 0x0400;
    pub const SURFACE_SET_SIZE: u32 = 0x0408;
    pub const SURFACE_SET_STORAGE: u32 = 0x040c;
    pub const SURFACE_SET_PARAMS: u32 = 0x0410;
}

/// `NV917B_OVERLAY_IMM_CHANNEL_PIO` register offsets (`cl917b.h`).
pub mod overlay_imm_regs {
    pub const UPDATE: u32 = 0x0080;
    pub const SET_POINTS_OUT_0: u32 = 0x0084;
    pub const AWAKEN_ONCE_FLIPPED_TO: u32 = 0x0090;
}

/// Errors returned by EVO plane encoders and packing helpers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvoPlaneError {
    /// Underlying pushbuffer slice did not have room for an atomic packet.
    PushBuf(PushBufError),
    /// Surface width, height, or crop/output window is zero or out of hardware bounds.
    InvalidGeometry,
    /// Storage pitch is zero, unaligned (< 256 B for linear), exceeds 13-bit max, or block height > 5.
    InvalidStorage,
    /// Surface byte offset is not 256-byte aligned or exceeds the 32-bit `offset >> 8` encoding.
    InvalidSurfaceOffset,
    /// Context DMA handle, surface slot index, present interval, or notifier/semaphore offset is invalid.
    InvalidArgument,
    /// Linux DRM fourcc is not supported on this EVO plane class.
    UnsupportedFormat,
}

impl From<PushBufError> for EvoPlaneError {
    fn from(err: PushBufError) -> Self {
        Self::PushBuf(err)
    }
}

/// `NV927C_SET_PRESENT_CONTROL_BEGIN_MODE` (`bits [9:8]`, `cl927c.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum EvoBaseBeginMode {
    /// Non-tearing flip synchronized to vblank (`0x0`).
    NonTearing = 0,
    /// Immediate asynchronous flip (`0x1`).
    Immediate = 1,
    /// Flip starting on a programmed scanline (`0x2`).
    OnLine = 2,
}

/// `NV917E_SET_COMPOSITION_CONTROL_MODE` (`bits [3:0]`, `cl917e.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum EvoOverlayComposition {
    SourceColorKey = 0,
    DestinationColorKey = 1,
    Opaque = 2,
}

/// `NV917E_SURFACE_SET_PARAMS_COLOR_SPACE` (`bits [1:0]`, `cl917e.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum EvoOverlayColorSpace {
    Rgb = 0,
    Yuv601 = 1,
    Yuv709 = 2,
}

/// Decoded hardware flip-completion status from `NV_DISP_BASE_NOTIFIER_1` or
/// `NV_DISP_NOTIFICATION_2` (`cl927c.h` / `cl917e.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvoNotifierStatus {
    NotBegun,
    Begun,
    Finished,
    Unknown(u16),
}

/// Decodes `NV_DISP_BASE_NOTIFIER_1__0_STATUS` (`bits [31:30]`, `cl927c.h`):
/// `0 = NOT_BEGUN`, `1 = BEGUN`, `2 = FINISHED`.
pub const fn decode_base_notifier_1(word0: u32) -> EvoNotifierStatus {
    match (word0 >> 30) & 0x3 {
        0 => EvoNotifierStatus::NotBegun,
        1 => EvoNotifierStatus::Begun,
        2 => EvoNotifierStatus::Finished,
        raw => EvoNotifierStatus::Unknown(raw as u16),
    }
}

/// Decodes `NV_DISP_NOTIFICATION_2__3_STATUS` (`bits [31:16]`, `cl927c.h` / `cl917e.h`):
/// `0x8000 = NOT_BEGUN`, `0xffff = BEGUN`, `0x0000 = FINISHED`.
pub const fn decode_notification_2(word3: u32) -> EvoNotifierStatus {
    match ((word3 >> 16) & 0xffff) as u16 {
        0x8000 => EvoNotifierStatus::NotBegun,
        0xffff => EvoNotifierStatus::Begun,
        0x0000 => EvoNotifierStatus::Finished,
        raw => EvoNotifierStatus::Unknown(raw),
    }
}

/// Resolves the BAR0 user-area base offset for a Maxwell/Pascal EVO channel (`v02_01`/`v02_05`/`v02_08`).
///
/// Rejects Volta+ with [`status::NOT_SUPPORTED`] and out-of-range instances (including non-zero
/// `instance` on [`DispChannelClass::Core`]) with [`status::INVALID_ARGUMENT`].
pub const fn evo_channel_user_base(
    family: ArchFamily,
    class: DispChannelClass,
    instance: u32,
) -> Result<u32, NvStatus> {
    if matches!(class, DispChannelClass::Core) && instance != 0 {
        return Err(status::INVALID_ARGUMENT);
    }
    let ch = match family {
        ArchFamily::Maxwell1 => evo_v0201_channel_num(class, instance),
        ArchFamily::Maxwell2 | ArchFamily::Pascal => evo_v0205_channel_num(class, instance),
        _ => return Err(status::NOT_SUPPORTED),
    };
    match ch {
        Ok(num) => Ok(evo_user_area(num).offset),
        Err(_) => Err(status::INVALID_ARGUMENT),
    }
}

/// Commits an EVO DMA channel pushbuffer `PUT` byte offset (`0..RING_BYTES`, 4-byte aligned)
/// for Core (`0x640000`), Base (`0x641000..=0x644000`), or Overlay (`0x645000..=0x648000`).
pub fn commit_evo_channel_put(
    io: &mut impl RegisterIo,
    family: ArchFamily,
    class: DispChannelClass,
    instance: u32,
    new_put: u32,
) -> Result<(), NvStatus> {
    if !class.is_dma() || (new_put & 3) != 0 || new_put >= RING_BYTES {
        return Err(status::INVALID_ARGUMENT);
    }
    let base = evo_channel_user_base(family, class, instance)?;
    io.write32(base + regs::EVO_DMA_PUT, new_put)
}

/// Reads an EVO DMA channel pushbuffer `GET` byte offset (`bits [11:2]`) from `user_area + 0x04`.
pub fn read_evo_channel_get(
    io: &mut impl RegisterIo,
    family: ArchFamily,
    class: DispChannelClass,
    instance: u32,
) -> Result<u32, NvStatus> {
    if !class.is_dma() {
        return Err(status::INVALID_ARGUMENT);
    }
    let base = evo_channel_user_base(family, class, instance)?;
    let raw = io.read32(base + regs::EVO_DMA_GET)?;
    if is_pri_fault_word(raw) {
        return Err(GPU_IS_LOST);
    }
    Ok(raw & regs::EVO_DMA_PTR_MASK)
}

/// Reads the live hardware raster scanline from `NV927C_GET_SCANLINE` (`user_area + 0x10`,
/// `bits [15:0]`) for EVO Base channel `head` (`0..4`).
pub fn read_evo_base_scanline(
    io: &mut impl RegisterIo,
    family: ArchFamily,
    head: u32,
) -> Result<u16, NvStatus> {
    let base = evo_channel_user_base(family, DispChannelClass::Base, head)?;
    let raw = io.read32(base + regs::NV927C_GET_SCANLINE)?;
    if is_pri_fault_word(raw) {
        return Err(GPU_IS_LOST);
    }
    Ok((raw & regs::NV927C_GET_SCANLINE_MASK) as u16)
}

/// Reads the free PIO FIFO slot count (`NV917A_FREE` / `NV917B_FREE`, `user_area + 0x08`,
/// `bits [5:0]`) for an EVO `CursorImm` or `OverlayImm` channel on `head` (`0..4`).
pub fn read_evo_pio_free_count(
    io: &mut impl RegisterIo,
    family: ArchFamily,
    class: DispChannelClass,
    head: u32,
) -> Result<u8, NvStatus> {
    if !matches!(
        class,
        DispChannelClass::CursorImm | DispChannelClass::OverlayImm
    ) {
        return Err(status::INVALID_ARGUMENT);
    }
    let base = evo_channel_user_base(family, class, head)?;
    let raw = io.read32(base + regs::EVO_PIO_FREE)?;
    if is_pri_fault_word(raw) {
        return Err(GPU_IS_LOST);
    }
    Ok((raw & regs::EVO_PIO_FREE_MASK) as u8)
}

/// Moves an EVO `NV917B_OVERLAY_IMM_CHANNEL_PIO` overlay plane on `head` (`0..4`) to `(x, y)`
/// via direct BAR0 PIO writes (`NV917B_SET_POINTS_OUT(0)` at `+0x84`, `NV917B_UPDATE` at `+0x80`).
pub fn move_evo_overlay_imm_pio(
    io: &mut impl RegisterIo,
    family: ArchFamily,
    head: u32,
    x: i16,
    y: i16,
    interlock_with_core: bool,
) -> Result<(), NvStatus> {
    let base = evo_channel_user_base(family, DispChannelClass::OverlayImm, head)?;
    io.write32(
        base + overlay_imm_regs::SET_POINTS_OUT_0,
        pack_point_i16(x, y),
    )?;
    io.write32(
        base + overlay_imm_regs::UPDATE,
        u32::from(interlock_with_core),
    )
}

/// Maps a Linux DRM fourcc to the `NV927C_SURFACE_SET_PARAMS_FORMAT` /
/// `NV987D_HEAD_SET_PARAMS_FORMAT` hardware code (`bits [15:8]`, `cl927c.h` / `cl987d.h`).
pub const fn drm_fourcc_to_evo_base_format(fourcc: u32) -> Option<u8> {
    match fourcc {
        DRM_FORMAT_ARGB8888 | DRM_FORMAT_XRGB8888 => Some(0xcf),
        DRM_FORMAT_ABGR8888 | DRM_FORMAT_XBGR8888 => Some(0xd5),
        DRM_FORMAT_ABGR2101010 | DRM_FORMAT_XBGR2101010 => Some(0xd1),
        DRM_FORMAT_ABGR16161616F => Some(0xca),
        DRM_FORMAT_RGB565 => Some(0xe8),
        _ => None,
    }
}

/// Maps a Linux DRM fourcc to the `NV917E_SURFACE_SET_PARAMS_FORMAT` hardware code
/// (`bits [15:8]`, `cl917e.h`).
pub const fn drm_fourcc_to_evo_overlay_format(fourcc: u32) -> Option<u8> {
    match fourcc {
        DRM_FORMAT_ARGB8888 | DRM_FORMAT_XRGB8888 => Some(0xcf),
        DRM_FORMAT_ABGR2101010 | DRM_FORMAT_XBGR2101010 => Some(0xd1),
        DRM_FORMAT_ABGR16161616F => Some(0xca),
        _ => None,
    }
}

/// Packs EVO `SURFACE_SET_STORAGE` / `HEAD_SET_STORAGE` matching `cl927c.h`, `cl917e.h`,
/// `cl987d.h`, `nvkms-evo1.c` (`nvEvoGetHeadSetStoragePitchValue`), and `[O]` GP104:
/// - `block_linear == true`: `pitch_bytes_or_blocks` is in blocks (`1..=0x1fff`) and
///   `log2_gobs_per_block_y <= 5` (`ONE_GOB..THIRTYTWO_GOBS`), `MEMORY_LAYOUT = 0`.
/// - `block_linear == false`: `pitch_bytes_or_blocks` is in bytes, non-zero, 256-byte aligned,
///   with `(pitch >> 8) <= 0x1fff`, `MEMORY_LAYOUT = PITCH` (`bit 24`).
pub const fn pack_evo_storage(
    block_linear: bool,
    log2_gobs_per_block_y: u8,
    pitch_bytes_or_blocks: u32,
) -> Result<u32, EvoPlaneError> {
    if pitch_bytes_or_blocks == 0 {
        return Err(EvoPlaneError::InvalidStorage);
    }
    if block_linear {
        if log2_gobs_per_block_y > EVO_MAX_BLOCK_HEIGHT
            || pitch_bytes_or_blocks > EVO_MAX_STORAGE_PITCH
        {
            return Err(EvoPlaneError::InvalidStorage);
        }
        Ok((pitch_bytes_or_blocks << 8) | (log2_gobs_per_block_y as u32))
    } else {
        if (pitch_bytes_or_blocks & 0xff) != 0 {
            return Err(EvoPlaneError::InvalidStorage);
        }
        let pitch_256 = pitch_bytes_or_blocks >> 8;
        if pitch_256 > EVO_MAX_STORAGE_PITCH {
            return Err(EvoPlaneError::InvalidStorage);
        }
        Ok(EVO_STORAGE_LAYOUT_PITCH | (pitch_256 << 8))
    }
}

const fn encode_surface_offset_256b(offset_bytes: u64) -> Result<u32, EvoPlaneError> {
    if (offset_bytes & 0xff) != 0 {
        return Err(EvoPlaneError::InvalidSurfaceOffset);
    }
    let shifted = offset_bytes >> 8;
    if shifted > u32::MAX as u64 {
        return Err(EvoPlaneError::InvalidSurfaceOffset);
    }
    Ok(shifted as u32)
}

/// Ensures `pb` has room for `packet_dwords` plus one trailing dword for `PushBuf::wrap_to_start`
/// (`JUMP(0)`) and that the post-packet `PUT` byte offset stays strictly below [`RING_BYTES`] so
/// [`commit_evo_channel_put`] will accept it.
const fn ensure_ring_room(pb: &PushBuf<'_>, packet_dwords: usize) -> Result<(), EvoPlaneError> {
    let needed = match packet_dwords.checked_add(1) {
        Some(n) => n,
        None => return Err(EvoPlaneError::PushBuf(PushBufError::Full)),
    };
    if pb.remaining_dwords() < needed {
        return Err(EvoPlaneError::PushBuf(PushBufError::Full));
    }
    let end_dwords = match pb.dword_offset().checked_add(packet_dwords) {
        Some(n) => n,
        None => return Err(EvoPlaneError::PushBuf(PushBufError::Full)),
    };
    if end_dwords >= (RING_BYTES as usize) / 4 {
        return Err(EvoPlaneError::PushBuf(PushBufError::Full));
    }
    Ok(())
}

/// Optional `NV927C` flip-synchronization semaphore configuration (`cl927c.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvoBaseSemaphore {
    pub ctx_dma_handle: u32,
    /// Byte offset inside the semaphore context DMA (`< 0x1000`, 4-byte aligned).
    pub offset_bytes: u32,
    pub acquire_value: u32,
    pub release_value: u32,
    pub four_word_format: bool,
}

/// Optional `NV927C` flip-completion notifier configuration (`cl927c.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvoBaseNotifier {
    pub ctx_dma_handle: u32,
    /// Byte offset inside the notifier context DMA (`< 0x1000`, 4-byte aligned).
    pub offset_bytes: u32,
    pub write_awaken: bool,
    pub four_word_format: bool,
}

/// Primary-plane surface flip descriptor for `NV927C_BASE_CHANNEL_DMA`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvoBaseFlip {
    /// Surface slot index `a` (`0` or `1`, `NV927C_SURFACE_SET_*(a)`).
    pub surface_index: u8,
    pub width: u16,
    pub height: u16,
    pub drm_fourcc: u32,
    pub block_linear: bool,
    pub log2_gobs_per_block_y: u8,
    /// Pitch in bytes (linear, 256 B aligned) or width in blocks (blocklinear).
    pub pitch_bytes_or_blocks: u32,
    pub srgb_gamma: bool,
    pub ctx_dma_iso: u32,
    /// Byte offset inside `ctx_dma_iso` (must be 256-byte aligned; encoded as `offset >> 8`).
    pub surface_offset_bytes: u64,
    pub begin_mode: EvoBaseBeginMode,
    /// Target scanline (`0..=0x7fff`) for [`EvoBaseBeginMode::OnLine`] (`bits [30:16]`);
    /// must be `0` for `NonTearing` / `Immediate`.
    pub begin_line: u16,
    /// `NV927C_SET_PRESENT_CONTROL_MIN_PRESENT_INTERVAL` (`0..=15`).
    pub min_present_interval: u8,
    pub semaphore: Option<EvoBaseSemaphore>,
    pub notifier: Option<EvoBaseNotifier>,
    pub interlock_with_core: bool,
}

/// Atomically encodes an `NV927C_BASE_CHANNEL_DMA` primary-plane flip packet into `pb`
/// and returns the new `PUT` byte offset.
///
/// Validates all parameters and verifies pushbuffer capacity up front so an error never
/// partially mutates `pb`.
pub fn encode_evo_base_flip(
    pb: &mut PushBuf<'_>,
    flip: &EvoBaseFlip,
) -> Result<u32, EvoPlaneError> {
    if flip.width == 0 || flip.height == 0 {
        return Err(EvoPlaneError::InvalidGeometry);
    }
    if flip.surface_index > 1 || flip.ctx_dma_iso == 0 || flip.min_present_interval > 0xf {
        return Err(EvoPlaneError::InvalidArgument);
    }
    match flip.begin_mode {
        EvoBaseBeginMode::OnLine => {
            if flip.begin_line > EVO_MAX_XY15 {
                return Err(EvoPlaneError::InvalidArgument);
            }
        }
        EvoBaseBeginMode::NonTearing | EvoBaseBeginMode::Immediate => {
            if flip.begin_line != 0 {
                return Err(EvoPlaneError::InvalidArgument);
            }
        }
    }
    let fmt =
        drm_fourcc_to_evo_base_format(flip.drm_fourcc).ok_or(EvoPlaneError::UnsupportedFormat)?;
    let storage = pack_evo_storage(
        flip.block_linear,
        flip.log2_gobs_per_block_y,
        flip.pitch_bytes_or_blocks,
    )?;
    let offset_256b = encode_surface_offset_256b(flip.surface_offset_bytes)?;

    let sem_ctrl = if let Some(sem) = flip.semaphore {
        let align_mask = if sem.four_word_format { 0xf } else { 0x3 };
        if sem.ctx_dma_handle == 0
            || (sem.offset_bytes & align_mask) != 0
            || sem.offset_bytes >= RING_BYTES
        {
            return Err(EvoPlaneError::InvalidArgument);
        }
        let fmt_bit = if sem.four_word_format {
            base_methods::SEMAPHORE_CTRL_FORMAT_FOUR_WORD
        } else {
            0
        };
        Some(sem.offset_bytes | fmt_bit)
    } else {
        None
    };

    let not_ctrl = if let Some(not) = flip.notifier {
        let align_mask = if not.four_word_format { 0xf } else { 0x3 };
        if not.ctx_dma_handle == 0
            || (not.offset_bytes & align_mask) != 0
            || not.offset_bytes >= RING_BYTES
        {
            return Err(EvoPlaneError::InvalidArgument);
        }
        let mode_bit = if not.write_awaken {
            base_methods::NOTIFIER_CTRL_MODE_WRITE_AWAKEN
        } else {
            0
        };
        let fmt_bit = if not.four_word_format {
            base_methods::NOTIFIER_CTRL_FORMAT_FOUR_WORD
        } else {
            0
        };
        Some(not.offset_bytes | mode_bit | fmt_bit)
    } else {
        None
    };

    // 7 base methods + 4 optional semaphore + 2 optional notifier = 13 max (26 dwords).
    let method_count =
        7 + if sem_ctrl.is_some() { 4 } else { 0 } + if not_ctrl.is_some() { 2 } else { 0 };
    ensure_ring_room(pb, method_count * 2)?;

    let present_ctrl = (u32::from(flip.begin_line) << 16)
        | ((flip.begin_mode as u32) << 8)
        | ((flip.min_present_interval as u32) << 4);
    let surf_delta = (flip.surface_index as u32) * base_methods::SURFACE_STRIDE;
    let params = ((fmt as u32) << 8)
        | if flip.srgb_gamma {
            base_methods::SURFACE_PARAMS_GAMMA_SRGB
        } else {
            0
        };

    pb.push_one(base_methods::SET_PRESENT_CONTROL, present_ctrl)?;
    if let (Some(sem), Some(ctrl)) = (flip.semaphore, sem_ctrl) {
        pb.push_one(base_methods::SET_CONTEXT_DMA_SEMAPHORE, sem.ctx_dma_handle)?;
        pb.push_one(base_methods::SET_SEMAPHORE_CONTROL, ctrl)?;
        pb.push_one(base_methods::SET_SEMAPHORE_ACQUIRE, sem.acquire_value)?;
        pb.push_one(base_methods::SET_SEMAPHORE_RELEASE, sem.release_value)?;
    }
    if let (Some(not), Some(ctrl)) = (flip.notifier, not_ctrl) {
        pb.push_one(base_methods::SET_CONTEXT_DMA_NOTIFIER, not.ctx_dma_handle)?;
        pb.push_one(base_methods::SET_NOTIFIER_CONTROL, ctrl)?;
    }
    pb.push_one(base_methods::SET_CONTEXT_DMAS_ISO_0, flip.ctx_dma_iso)?;
    pb.push_one(
        base_methods::SURFACE_SET_OFFSET_BASE + surf_delta,
        offset_256b,
    )?;
    pb.push_one(
        base_methods::SURFACE_SET_SIZE_BASE + surf_delta,
        pack_xy16(flip.width, flip.height),
    )?;
    pb.push_one(base_methods::SURFACE_SET_STORAGE_BASE + surf_delta, storage)?;
    pb.push_one(base_methods::SURFACE_SET_PARAMS_BASE + surf_delta, params)?;
    pb.push_one(
        base_methods::UPDATE,
        if flip.interlock_with_core {
            base_methods::UPDATE_INTERLOCK_WITH_CORE
        } else {
            0
        },
    )?;
    Ok(pb.byte_offset())
}

/// Atomically encodes an `NV927C_BASE_CHANNEL_DMA` plane-disable packet (`CTX_DMA_ISO(0) = 0`,
/// `UPDATE`) and returns the new `PUT` byte offset (`< RING_BYTES`), reserving one trailing
/// dword for `PushBuf::wrap_to_start`.
pub fn encode_evo_base_disable(
    pb: &mut PushBuf<'_>,
    interlock_with_core: bool,
) -> Result<u32, EvoPlaneError> {
    ensure_ring_room(pb, 4)?;
    pb.push_one(base_methods::SET_CONTEXT_DMAS_ISO_0, 0)?;
    pb.push_one(
        base_methods::UPDATE,
        if interlock_with_core {
            base_methods::UPDATE_INTERLOCK_WITH_CORE
        } else {
            0
        },
    )?;
    Ok(pb.byte_offset())
}

/// Overlay-plane flip descriptor for `NV917E_OVERLAY_CHANNEL_DMA` (`cl917e.h`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvoOverlayFlip {
    pub width: u16,
    pub height: u16,
    pub point_in_x: u16,
    pub point_in_y: u16,
    pub size_in_w: u16,
    pub size_in_h: u16,
    /// Horizontal output width (`NV917E_SET_SIZE_OUT_WIDTH`, `bits [14:0]`).
    pub size_out_w: u16,
    pub drm_fourcc: u32,
    pub color_space: EvoOverlayColorSpace,
    pub composition: EvoOverlayComposition,
    pub block_linear: bool,
    pub log2_gobs_per_block_y: u8,
    pub pitch_bytes_or_blocks: u32,
    pub ctx_dma_iso: u32,
    pub surface_offset_bytes: u64,
    /// `NV917E_SET_PRESENT_CONTROL_MIN_PRESENT_INTERVAL` (`0..=15`).
    pub min_present_interval: u8,
    pub interlock_with_core: bool,
}

/// Atomically encodes an `NV917E_OVERLAY_CHANNEL_DMA` overlay-plane flip packet into `pb`
/// and returns the new `PUT` byte offset (`< RING_BYTES`), reserving one trailing dword for
/// `PushBuf::wrap_to_start`.
pub fn encode_evo_overlay_flip(
    pb: &mut PushBuf<'_>,
    flip: &EvoOverlayFlip,
) -> Result<u32, EvoPlaneError> {
    if flip.width == 0
        || flip.height == 0
        || flip.size_in_w == 0
        || flip.size_in_h == 0
        || flip.size_out_w == 0
        || flip.point_in_x > EVO_MAX_XY15
        || flip.point_in_y > EVO_MAX_XY15
        || flip.size_in_w > EVO_MAX_XY15
        || flip.size_in_h > EVO_MAX_XY15
        || flip.size_out_w > EVO_MAX_XY15
        || u32::from(flip.point_in_x) + u32::from(flip.size_in_w) > u32::from(flip.width)
        || u32::from(flip.point_in_y) + u32::from(flip.size_in_h) > u32::from(flip.height)
    {
        return Err(EvoPlaneError::InvalidGeometry);
    }
    if flip.ctx_dma_iso == 0 || flip.min_present_interval > 0xf {
        return Err(EvoPlaneError::InvalidArgument);
    }
    let fmt = drm_fourcc_to_evo_overlay_format(flip.drm_fourcc)
        .ok_or(EvoPlaneError::UnsupportedFormat)?;
    let storage = pack_evo_storage(
        flip.block_linear,
        flip.log2_gobs_per_block_y,
        flip.pitch_bytes_or_blocks,
    )?;
    let offset_256b = encode_surface_offset_256b(flip.surface_offset_bytes)?;

    // 11 single-dword methods = 22 dwords.
    ensure_ring_room(pb, 22)?;

    let present_ctrl = (flip.min_present_interval as u32) << 4;
    let params = ((fmt as u32) << 8) | (flip.color_space as u32);

    pb.push_one(overlay_methods::SET_PRESENT_CONTROL, present_ctrl)?;
    pb.push_one(overlay_methods::SET_CONTEXT_DMAS_ISO_0, flip.ctx_dma_iso)?;
    pb.push_one(
        overlay_methods::SET_POINT_IN,
        pack_xy15(flip.point_in_x, flip.point_in_y),
    )?;
    pb.push_one(
        overlay_methods::SET_SIZE_IN,
        pack_xy15(flip.size_in_w, flip.size_in_h),
    )?;
    pb.push_one(overlay_methods::SET_SIZE_OUT, u32::from(flip.size_out_w))?;
    pb.push_one(
        overlay_methods::SET_COMPOSITION_CONTROL,
        flip.composition as u32,
    )?;
    pb.push_one(overlay_methods::SURFACE_SET_OFFSET_0, offset_256b)?;
    pb.push_one(
        overlay_methods::SURFACE_SET_SIZE,
        pack_xy16(flip.width, flip.height),
    )?;
    pb.push_one(overlay_methods::SURFACE_SET_STORAGE, storage)?;
    pb.push_one(overlay_methods::SURFACE_SET_PARAMS, params)?;
    pb.push_one(
        overlay_methods::UPDATE,
        if flip.interlock_with_core {
            overlay_methods::UPDATE_INTERLOCK_WITH_CORE
        } else {
            0
        },
    )?;
    Ok(pb.byte_offset())
}

/// Atomically encodes an `NV917E_OVERLAY_CHANNEL_DMA` plane-disable packet (`CTX_DMA_ISO(0) = 0`,
/// `UPDATE`) and returns the new `PUT` byte offset (`< RING_BYTES`), reserving one trailing
/// dword for `PushBuf::wrap_to_start`.
pub fn encode_evo_overlay_disable(
    pb: &mut PushBuf<'_>,
    interlock_with_core: bool,
) -> Result<u32, EvoPlaneError> {
    ensure_ring_room(pb, 4)?;
    pb.push_one(overlay_methods::SET_CONTEXT_DMAS_ISO_0, 0)?;
    pb.push_one(
        overlay_methods::UPDATE,
        if interlock_with_core {
            overlay_methods::UPDATE_INTERLOCK_WITH_CORE
        } else {
            0
        },
    )?;
    Ok(pb.byte_offset())
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::gpu::display::nvdisp_pushbuf::inc_method_hdr;
    use std::collections::BTreeMap;
    use std::vec;
    use std::vec::Vec;

    struct RecBar0 {
        regs: BTreeMap<u32, u32>,
        writes: Vec<(u32, u32)>,
    }

    impl RecBar0 {
        fn new() -> Self {
            Self {
                regs: BTreeMap::new(),
                writes: Vec::new(),
            }
        }
        fn set(&mut self, reg: u32, val: u32) {
            self.regs.insert(reg, val);
        }
    }

    impl RegisterIo for RecBar0 {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(self.regs.get(&offset).copied().unwrap_or(0))
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.writes.push((offset, value));
            self.regs.insert(offset, value);
            Ok(())
        }
    }

    #[test]
    fn evo_storage_packing_matches_gp104_and_nvkms_evo1_rules() {
        // [O] GP104 1920x1080 A8R8G8B8 blocklinear (30 blocks, ONE_GOB) -> 0x0000_1e00.
        assert_eq!(pack_evo_storage(true, 0, 0x1e), Ok(0x0000_1e00));
        assert_eq!(pack_evo_storage(true, 4, 0x1e), Ok(0x0000_1e04));
        assert_eq!(
            pack_evo_storage(true, 6, 0x1e),
            Err(EvoPlaneError::InvalidStorage)
        );
        assert_eq!(
            pack_evo_storage(true, 0, 0),
            Err(EvoPlaneError::InvalidStorage)
        );
        assert_eq!(
            pack_evo_storage(true, 0, 0x2000),
            Err(EvoPlaneError::InvalidStorage)
        );

        // Linear pitch: 7680 B (1920 * 4) is 256-byte aligned (30 * 256) -> bit 24 | (0x1e << 8).
        assert_eq!(pack_evo_storage(false, 0, 7680), Ok(0x0100_1e00));
        // Unaligned pitch (< 256 B) rejected per nvkms-evo1.c.
        assert_eq!(
            pack_evo_storage(false, 0, 7684),
            Err(EvoPlaneError::InvalidStorage)
        );
        assert_eq!(
            pack_evo_storage(false, 0, 0x2000 << 8),
            Err(EvoPlaneError::InvalidStorage)
        );
    }

    #[test]
    fn evo_base_channel_flip_and_disable_match_cl927c_and_fail_atomically() {
        let flip = EvoBaseFlip {
            surface_index: 0,
            width: 1920,
            height: 1080,
            drm_fourcc: DRM_FORMAT_ARGB8888,
            block_linear: true,
            log2_gobs_per_block_y: 0,
            pitch_bytes_or_blocks: 0x1e,
            srgb_gamma: false,
            ctx_dma_iso: 0xfeed_0001,
            surface_offset_bytes: 0x0400_0000, // >> 8 = 0x0004_0000
            begin_mode: EvoBaseBeginMode::NonTearing,
            begin_line: 0,
            min_present_interval: 1,
            semaphore: Some(EvoBaseSemaphore {
                ctx_dma_handle: 0xfeed_0002,
                offset_bytes: 0x20,
                acquire_value: 7,
                release_value: 8,
                four_word_format: true,
            }),
            notifier: Some(EvoBaseNotifier {
                ctx_dma_handle: 0xfeed_0003,
                offset_bytes: 0x40,
                write_awaken: true,
                four_word_format: true,
            }),
            interlock_with_core: false,
        };
        let mut storage = [0u32; 32];
        let mut pb = PushBuf::new(&mut storage);
        let put = encode_evo_base_flip(&mut pb, &flip).unwrap();
        assert_eq!(put, 26 * 4);
        let w = pb.written();
        assert_eq!(w[0..2], [inc_method_hdr(0x0084, 1), 0x0000_0010]);
        assert_eq!(w[2..4], [inc_method_hdr(0x0094, 1), 0xfeed_0002]);
        assert_eq!(w[4..6], [inc_method_hdr(0x0088, 1), 0x1000_0020]);
        assert_eq!(w[6..8], [inc_method_hdr(0x008c, 1), 7]);
        assert_eq!(w[8..10], [inc_method_hdr(0x0090, 1), 8]);
        assert_eq!(w[10..12], [inc_method_hdr(0x00a4, 1), 0xfeed_0003]);
        assert_eq!(w[12..14], [inc_method_hdr(0x00a0, 1), 0x5000_0040]);
        assert_eq!(w[14..16], [inc_method_hdr(0x00c0, 1), 0xfeed_0001]);
        assert_eq!(w[16..18], [inc_method_hdr(0x0400, 1), 0x0004_0000]);
        assert_eq!(w[18..20], [inc_method_hdr(0x0408, 1), 0x0438_0780]);
        assert_eq!(w[20..22], [inc_method_hdr(0x040c, 1), 0x0000_1e00]);
        assert_eq!(w[22..24], [inc_method_hdr(0x0410, 1), 0x0000_cf00]);
        assert_eq!(w[24..26], [inc_method_hdr(0x0080, 1), 0x0000_0000]);

        // Atomic failure when buffer cannot fit the 26-dword packet plus trailing JUMP(0).
        let mut tiny = [0xdead_beefu32; 26];
        let mut pb_tiny = PushBuf::new(&mut tiny);
        assert_eq!(
            encode_evo_base_flip(&mut pb_tiny, &flip),
            Err(EvoPlaneError::PushBuf(PushBufError::Full))
        );
        assert_eq!(pb_tiny.dword_offset(), 0);
        assert_eq!(tiny[0], 0xdead_beef);

        // 4 KiB ring boundary (1024 dwords): cursor 998 leaves no room for JUMP(0) (PUT would
        // be 4096 == RING_BYTES), whereas cursor 997 returns PUT = 4092 < RING_BYTES and wraps.
        let mut ring = [0x5555_5555u32; 1024];
        {
            let mut pb_edge = PushBuf::new_at(&mut ring, 998);
            assert_eq!(
                encode_evo_base_flip(&mut pb_edge, &flip),
                Err(EvoPlaneError::PushBuf(PushBufError::Full))
            );
            assert_eq!(pb_edge.dword_offset(), 998);
        }
        assert_eq!(ring[998], 0x5555_5555);
        let mut pb_wrap = PushBuf::new_at(&mut ring, 998);
        pb_wrap.wrap_to_start().unwrap();
        assert_eq!(pb_wrap.dword_offset(), 0);

        let mut pb_fit = PushBuf::new_at(&mut ring, 997);
        let put_edge = encode_evo_base_flip(&mut pb_fit, &flip).unwrap();
        assert_eq!(put_edge, 4092);
        let mut bar0_edge = RecBar0::new();
        commit_evo_channel_put(
            &mut bar0_edge,
            ArchFamily::Pascal,
            DispChannelClass::Base,
            0,
            put_edge,
        )
        .unwrap();
        pb_fit.wrap_to_start().unwrap();
        assert_eq!(pb_fit.dword_offset(), 0);

        // Surface index 1 uses +0x20 stride (0x0420/0x0428/0x042c/0x0430) & OnLine mode.
        let mut flip1 = flip;
        flip1.surface_index = 1;
        flip1.semaphore = None;
        flip1.notifier = None;
        flip1.begin_mode = EvoBaseBeginMode::OnLine;
        flip1.begin_line = 1080;
        flip1.interlock_with_core = true;
        let mut s1 = [0u32; 16];
        let mut pb1 = PushBuf::new(&mut s1);
        assert_eq!(encode_evo_base_flip(&mut pb1, &flip1), Ok(14 * 4));
        assert_eq!(
            pb1.written()[0..2],
            [inc_method_hdr(0x0084, 1), (1080u32 << 16) | 0x0000_0210]
        );
        assert_eq!(
            pb1.written()[4..6],
            [inc_method_hdr(0x0420, 1), 0x0004_0000]
        );
        assert_eq!(pb1.written()[12..14], [inc_method_hdr(0x0080, 1), 1]);

        // Validation guards.
        let mut bad_line = flip;
        bad_line.begin_line = 10;
        assert_eq!(
            encode_evo_base_flip(&mut PushBuf::new(&mut s1), &bad_line),
            Err(EvoPlaneError::InvalidArgument)
        );
        let mut bad_not_align = flip;
        bad_not_align.notifier.as_mut().unwrap().offset_bytes = 0x14;
        assert_eq!(
            encode_evo_base_flip(&mut PushBuf::new(&mut storage), &bad_not_align),
            Err(EvoPlaneError::InvalidArgument)
        );
        let mut bad_off = flip1;
        bad_off.surface_offset_bytes = 0x80;
        assert_eq!(
            encode_evo_base_flip(&mut PushBuf::new(&mut s1), &bad_off),
            Err(EvoPlaneError::InvalidSurfaceOffset)
        );
        let mut bad_fmt = flip1;
        bad_fmt.drm_fourcc = 0;
        assert_eq!(
            encode_evo_base_flip(&mut PushBuf::new(&mut s1), &bad_fmt),
            Err(EvoPlaneError::UnsupportedFormat)
        );

        // Disable packet reserves trailing JUMP(0) dword (4 fails, 5 succeeds).
        let mut dis_tiny = [0u32; 4];
        assert_eq!(
            encode_evo_base_disable(&mut PushBuf::new(&mut dis_tiny), true),
            Err(EvoPlaneError::PushBuf(PushBufError::Full))
        );
        let mut dis = [0u32; 5];
        let mut pb_dis = PushBuf::new(&mut dis);
        assert_eq!(encode_evo_base_disable(&mut pb_dis, true), Ok(16));
        assert_eq!(
            pb_dis.written(),
            &[inc_method_hdr(0x00c0, 1), 0, inc_method_hdr(0x0080, 1), 1]
        );

        // Notifier status decoders (cl927c.h).
        assert_eq!(
            decode_base_notifier_1(0x0000_0001),
            EvoNotifierStatus::NotBegun
        );
        assert_eq!(
            decode_base_notifier_1(0x4000_0001),
            EvoNotifierStatus::Begun
        );
        assert_eq!(
            decode_base_notifier_1(0x8000_0001),
            EvoNotifierStatus::Finished
        );
        assert_eq!(
            decode_base_notifier_1(0xc000_0001),
            EvoNotifierStatus::Unknown(3)
        );
        assert_eq!(
            decode_notification_2(0x8000_0000),
            EvoNotifierStatus::NotBegun
        );
        assert_eq!(decode_notification_2(0xffff_0000), EvoNotifierStatus::Begun);
        assert_eq!(
            decode_notification_2(0x0000_0005),
            EvoNotifierStatus::Finished
        );
        assert_eq!(
            decode_notification_2(0x1234_0000),
            EvoNotifierStatus::Unknown(0x1234)
        );
    }

    #[test]
    fn evo_overlay_channel_flip_disable_and_imm_pio_match_cl917e_and_cl917b() {
        let ovl = EvoOverlayFlip {
            width: 1280,
            height: 720,
            point_in_x: 16,
            point_in_y: 8,
            size_in_w: 640,
            size_in_h: 360,
            size_out_w: 1280,
            drm_fourcc: DRM_FORMAT_ARGB8888,
            color_space: EvoOverlayColorSpace::Rgb,
            composition: EvoOverlayComposition::Opaque,
            block_linear: false,
            log2_gobs_per_block_y: 0,
            pitch_bytes_or_blocks: 5120, // 1280 * 4 = 20 * 256
            ctx_dma_iso: 0xfeed_0010,
            surface_offset_bytes: 0x0800_0000,
            min_present_interval: 0,
            interlock_with_core: false,
        };
        let mut buf = [0u32; 24];
        let mut pb = PushBuf::new(&mut buf);
        assert_eq!(encode_evo_overlay_flip(&mut pb, &ovl), Ok(22 * 4));
        let w = pb.written();
        assert_eq!(w[0..2], [inc_method_hdr(0x0084, 1), 0]);
        assert_eq!(w[2..4], [inc_method_hdr(0x00c0, 1), 0xfeed_0010]);
        assert_eq!(w[4..6], [inc_method_hdr(0x00e0, 1), pack_xy15(16, 8)]);
        assert_eq!(w[6..8], [inc_method_hdr(0x00e4, 1), pack_xy15(640, 360)]);
        assert_eq!(w[8..10], [inc_method_hdr(0x00e8, 1), 1280]);
        assert_eq!(w[10..12], [inc_method_hdr(0x0100, 1), 2]);
        assert_eq!(w[12..14], [inc_method_hdr(0x0400, 1), 0x0008_0000]);
        assert_eq!(w[14..16], [inc_method_hdr(0x0408, 1), pack_xy16(1280, 720)]);
        assert_eq!(w[16..18], [inc_method_hdr(0x040c, 1), 0x0100_1400]);
        assert_eq!(w[18..20], [inc_method_hdr(0x0410, 1), 0x0000_cf00]);
        assert_eq!(w[20..22], [inc_method_hdr(0x0080, 1), 0]);

        // 4 KiB ring boundary for 22-dword Overlay packet: cursor 1002 fails atomically,
        // cursor 1001 succeeds with PUT = 4092 < RING_BYTES and leaves 1 dword for JUMP(0).
        let mut ring = [0xaaaa_aaaau32; 1024];
        let mut pb_edge = PushBuf::new_at(&mut ring, 1002);
        assert_eq!(
            encode_evo_overlay_flip(&mut pb_edge, &ovl),
            Err(EvoPlaneError::PushBuf(PushBufError::Full))
        );
        assert_eq!(ring[1002], 0xaaaa_aaaa);
        let mut pb_fit = PushBuf::new_at(&mut ring, 1001);
        assert_eq!(encode_evo_overlay_flip(&mut pb_fit, &ovl), Ok(4092));
        pb_fit.wrap_to_start().unwrap();
        assert_eq!(pb_fit.dword_offset(), 0);

        // Out-of-bounds crop rejected atomically.
        let mut bad_crop = ovl;
        bad_crop.point_in_x = 1000;
        assert_eq!(
            encode_evo_overlay_flip(&mut PushBuf::new(&mut buf), &bad_crop),
            Err(EvoPlaneError::InvalidGeometry)
        );
        // RGB565 is valid on Base (cl927c.h) but unsupported on Overlay (cl917e.h).
        let mut bad_fmt = ovl;
        bad_fmt.drm_fourcc = DRM_FORMAT_RGB565;
        assert_eq!(
            encode_evo_overlay_flip(&mut PushBuf::new(&mut buf), &bad_fmt),
            Err(EvoPlaneError::UnsupportedFormat)
        );

        let mut dis = [0u32; 5];
        assert_eq!(
            encode_evo_overlay_disable(&mut PushBuf::new(&mut dis), true),
            Ok(16)
        );

        // NV917B OverlayImm PIO move on Pascal Head 3 (0x650000) vs Maxwell1 Head 3 (0x64c000).
        let mut bar0 = RecBar0::new();
        bar0.set(0x65_0008, 0x0000_0020);
        assert_eq!(
            read_evo_pio_free_count(
                &mut bar0,
                ArchFamily::Pascal,
                DispChannelClass::OverlayImm,
                3
            ),
            Ok(0x20)
        );
        move_evo_overlay_imm_pio(&mut bar0, ArchFamily::Pascal, 3, 320, -16, true).unwrap();
        assert_eq!(
            bar0.writes,
            vec![(0x65_0084, pack_point_i16(320, -16)), (0x65_0080, 1),]
        );
        let mut bar0_m1 = RecBar0::new();
        move_evo_overlay_imm_pio(&mut bar0_m1, ArchFamily::Maxwell1, 3, 12, 34, false).unwrap();
        assert_eq!(
            bar0_m1.writes,
            vec![(0x64_c084, pack_point_i16(12, 34)), (0x64_c080, 0),]
        );
    }

    #[test]
    fn evo_channel_put_get_and_base_scanline_replay_gp104_user_areas() {
        let mut bar0 = RecBar0::new();
        // [O] GP104 Head 3 Base channel = 0x644000, Head 3 Overlay = 0x648000, Core = 0x640000.
        commit_evo_channel_put(
            &mut bar0,
            ArchFamily::Pascal,
            DispChannelClass::Base,
            3,
            0x130,
        )
        .unwrap();
        commit_evo_channel_put(
            &mut bar0,
            ArchFamily::Pascal,
            DispChannelClass::Overlay,
            3,
            0x88,
        )
        .unwrap();
        commit_evo_channel_put(
            &mut bar0,
            ArchFamily::Pascal,
            DispChannelClass::Core,
            0,
            0xa8,
        )
        .unwrap();
        assert_eq!(
            bar0.writes,
            vec![(0x64_4000, 0x130), (0x64_8000, 0x88), (0x64_0000, 0xa8),]
        );

        bar0.set(0x64_4004, 0x0000_0130);
        bar0.set(0x64_4010, 0x0000_0438);
        assert_eq!(
            read_evo_channel_get(&mut bar0, ArchFamily::Pascal, DispChannelClass::Base, 3),
            Ok(0x130)
        );
        assert_eq!(
            read_evo_base_scanline(&mut bar0, ArchFamily::Pascal, 3),
            Ok(1080)
        );

        // Guard rails: Core non-zero instance, PIO class, misaligned/out-of-ring PUT, Volta+, PRI fault.
        assert_eq!(
            commit_evo_channel_put(
                &mut bar0,
                ArchFamily::Pascal,
                DispChannelClass::Core,
                1,
                0x10
            ),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            commit_evo_channel_put(
                &mut bar0,
                ArchFamily::Pascal,
                DispChannelClass::CursorImm,
                0,
                0x10
            ),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            commit_evo_channel_put(
                &mut bar0,
                ArchFamily::Pascal,
                DispChannelClass::Base,
                0,
                0x1000
            ),
            Err(status::INVALID_ARGUMENT)
        );
        assert_eq!(
            commit_evo_channel_put(
                &mut bar0,
                ArchFamily::Volta,
                DispChannelClass::Base,
                0,
                0x10
            ),
            Err(status::NOT_SUPPORTED)
        );
        bar0.set(0x64_4004, 0xbadf_0130);
        assert_eq!(
            read_evo_channel_get(&mut bar0, ArchFamily::Pascal, DispChannelClass::Base, 3),
            Err(GPU_IS_LOST)
        );
    }
}
