//! Clean-room `#![no_std]` NVIDIA 580.178.04 NvDisplay v3/v4/v5 (`0xc37d`–`0xcc7d`,
//! `0xc37e`–`0xcc7e`, `0xc37b`–`0xcc7b`, `0xc37a`–`0xcc7a`) hardware display channel
//! pushbuffer & PIO method encoder.
//!
//! Every method offset, pushbuffer opcode, bitfield mask, head stride, storage
//! layout encoding, and pixel format code is derived directly via REA of
//! `nv-modeset-kernel.o_binary` (580.178.04):
//! - Pushbuffer framing: `nvEvoSetSubdeviceMask`, `nvEvoUpdateC3`, `nvEvoMakeRoom`
//! - Core channel (`0xc37d..0xcc7d`): `EvoORSetControlC3Helper`, `EvoORSetControlC6`,
//!   `EvoInitWindowMapping3`, `EvoInitWindowMappingC3`, `EvoSetRasterParams3`,
//!   `EvoSetRasterParams9`, `EvoSetViewportInOut3`, `EvoSetViewportPointInC3`,
//!   `EvoHeadSetDisplayIdC3`, `EvoHeadSetControlORC3`, `EvoSetOutputScalerC3`/`C9`,
//!   `EvoSetCoreNotifierSurfaceAddressAndControlC3`/`C9`, `EvoSetCursorImageC3`/`C9`,
//!   `nvEvoGetHeadSetControlCursorValueC3`
//! - Window channel (`0xc37e..0xcc7e`): `EvoFlipC3Common`, `EvoFlipC5Common`,
//!   `nvEvoFlipC6`, `EvoSetISOSurfaceAddressC3`/`C9`, `nvHwFormatFromKmsFormatC5`,
//!   `UpdateWindowC3`
//! - WindowImm (`0xc37b..0xcc7b`): `nvEvoSetImmPointOutC3`, `UpdateWindowIMM`
//! - CursorImm PIO (`0xc37a..0xcc7a`): `MoveCursorC3`, `WaitForFreeSpace`

use crate::gpu::chip_arch::ArchFamily;

// ============================================================================
// Architecture generation predicates
// ============================================================================

/// Returns true for Blackwell+ NvDisplay v5 (`C9`/`CA`/`CB`/`CC`) where head
/// method stride is `0x800` and ISO/cursor/notifier surfaces use 64-bit
/// physical/GPU address pairs instead of `CTX_DMA + (offset >> 8)`.
pub const fn is_blackwell_disp(family: ArchFamily) -> bool {
    matches!(
        family,
        ArchFamily::Blackwell1 | ArchFamily::Blackwell2 | ArchFamily::Rubin
    )
}

/// Returns true for Turing+ NvDisplay (`C5` and newer, including Ampere/Ada/Hopper/Blackwell).
pub const fn is_c5_plus(family: ArchFamily) -> bool {
    matches!(
        family,
        ArchFamily::Turing
            | ArchFamily::Ampere
            | ArchFamily::Ada
            | ArchFamily::Hopper
            | ArchFamily::Blackwell1
            | ArchFamily::Blackwell2
            | ArchFamily::Rubin
    )
}

/// Returns true for Ampere+ NvDisplay (`C6` and newer, including Ada/Hopper/Blackwell).
pub const fn is_c6_plus(family: ArchFamily) -> bool {
    matches!(
        family,
        ArchFamily::Ampere
            | ArchFamily::Ada
            | ArchFamily::Hopper
            | ArchFamily::Blackwell1
            | ArchFamily::Blackwell2
            | ArchFamily::Rubin
    )
}

// ============================================================================
// Exact NvDisplay DMA pushbuffer framing
// ============================================================================

/// Default single-page display channel DMA pushbuffer ring size (4 KiB).
pub const RING_BYTES: u32 = 0x1000;

/// Maximum encoded byte length of a single [`encode_window_flip`] packet (10 `push_one` = 20 dwords).
pub const MAX_WINDOW_FLIP_BYTES: u32 = 20 * 4;

/// Safe `PUT` byte-offset high-water mark before emitting a ring-wrap `JUMP(0)`:
/// leaves enough space for the largest window flip plus the trailing 4-byte `JUMP(0)`.
pub const PUT_OFFSET_LIMIT: u32 = RING_BYTES - MAX_WINDOW_FLIP_BYTES - 4;

/// Encodes an NvDisplay incrementing method header word:
/// `((count & 0x3ff) << 18) | (method_byte_off & 0xfffc)`.
///
/// Verified against every `or reg, 0x40000` (count = 1) / `0x80000` (count = 2)
/// pushbuffer write in `nv-modeset-kernel.o_binary`.
pub const fn inc_method_hdr(method_byte_off: u32, count: u32) -> u32 {
    ((count & 0x3ff) << 18) | (method_byte_off & 0xfffc)
}

/// Encodes an NvDisplay DMA `JUMP` opcode word targeting `target_byte_off`:
/// `0x2000_0000 | (target_byte_off & 0x1fff_fffc)`.
pub const fn jump_word(target_byte_off: u32) -> u32 {
    0x2000_0000 | (target_byte_off & 0x1fff_fffc)
}

/// Encodes an NvDisplay DMA `SET_SUBDEVICE_MASK` opcode word:
/// `0x6000_0000 | (mask & 0xfff)`.
///
/// Matches `nvEvoSetSubdeviceMask` (`and ebp, 0xfff; or ebp, 0x60000000`).
pub const fn subdevice_mask_word(mask: u32) -> u32 {
    0x6000_0000 | (mask & 0x0fff)
}

/// Error returned by [`PushBuf`] and high-level display method encoders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PushBufError {
    /// Backing slice does not have enough free dwords for the requested packet.
    Full,
    /// Incrementing method payload count was `0` or exceeded 10-bit max (`0x3ff`).
    InvalidCount,
    /// Method byte offset was not 4-byte aligned or exceeded the 16-bit method space.
    MisalignedMethod,
    /// DRM pixel fourcc is not supported on NvDisplay.
    UnsupportedFormat,
    /// Cursor size is not one of the supported hardware square dimensions (32/64/128/256).
    InvalidCursorSize,
    /// Interlaced raster timing is not yet supported by the modeset encoder.
    UnsupportedInterlaced,
}

/// Slice-backed, zero-allocation NvDisplay DMA pushbuffer writer.
///
/// Tracks the write cursor in dwords and produces the byte offset suitable for
/// writing to the channel's BAR0 `PUT` register (`user_area + 0x0`).
pub struct PushBuf<'a> {
    buf: &'a mut [u32],
    cursor: usize,
}

impl<'a> PushBuf<'a> {
    /// Creates a new pushbuffer writer positioned at dword `0`.
    pub fn new(buf: &'a mut [u32]) -> Self {
        Self { buf, cursor: 0 }
    }

    /// Creates a new pushbuffer writer positioned at `start_dword` (clamped to `buf.len()`).
    pub fn new_at(buf: &'a mut [u32], start_dword: usize) -> Self {
        let clamped = if start_dword <= buf.len() {
            start_dword
        } else {
            buf.len()
        };
        Self {
            buf,
            cursor: clamped,
        }
    }

    /// Current write cursor in 32-bit dwords.
    pub const fn dword_offset(&self) -> usize {
        self.cursor
    }

    /// Current write cursor in bytes (`cursor * 4`), ready for BAR0 `PUT`.
    pub const fn byte_offset(&self) -> u32 {
        (self.cursor as u32) << 2
    }

    /// Number of unused 32-bit dwords remaining in the backing slice.
    pub const fn remaining_dwords(&self) -> usize {
        self.buf.len().saturating_sub(self.cursor)
    }

    /// Returns true if the current `PUT` byte offset reached or exceeded [`PUT_OFFSET_LIMIT`].
    pub const fn needs_wrap(&self) -> bool {
        self.byte_offset() >= PUT_OFFSET_LIMIT
    }

    /// Returns the written prefix of the pushbuffer as a `&[u32]` slice.
    pub fn written(&self) -> &[u32] {
        &self.buf[..self.cursor]
    }

    /// Appends a single raw 32-bit pushbuffer word.
    #[inline]
    pub fn push_word(&mut self, word: u32) -> Result<(), PushBufError> {
        if self.cursor >= self.buf.len() {
            return Err(PushBufError::Full);
        }
        self.buf[self.cursor] = word;
        self.cursor += 1;
        Ok(())
    }

    /// Appends a single-dword incrementing method `(hdr(method_off, 1), val)`.
    #[inline]
    pub fn push_one(&mut self, method_off: u32, val: u32) -> Result<(), PushBufError> {
        if (method_off & 0x3) != 0 || method_off > 0xfffc {
            return Err(PushBufError::MisalignedMethod);
        }
        if self.remaining_dwords() < 2 {
            return Err(PushBufError::Full);
        }
        self.buf[self.cursor] = inc_method_hdr(method_off, 1);
        self.buf[self.cursor + 1] = val;
        self.cursor += 2;
        Ok(())
    }

    /// Appends an incrementing method header followed by all dwords in `vals`.
    #[allow(clippy::manual_memcpy)]
    pub fn push_inc(&mut self, method_off: u32, vals: &[u32]) -> Result<(), PushBufError> {
        if vals.is_empty() || vals.len() > 0x3ff {
            return Err(PushBufError::InvalidCount);
        }
        if (method_off & 0x3) != 0 || method_off > 0xfffc {
            return Err(PushBufError::MisalignedMethod);
        }
        let needed = 1 + vals.len();
        if self.remaining_dwords() < needed {
            return Err(PushBufError::Full);
        }
        self.buf[self.cursor] = inc_method_hdr(method_off, vals.len() as u32);
        let mut i = 0usize;
        while i < vals.len() {
            self.buf[self.cursor + 1 + i] = vals[i];
            i += 1;
        }
        self.cursor += needed;
        Ok(())
    }

    /// Appends a `SET_SUBDEVICE_MASK` command word.
    #[inline]
    pub fn push_subdevice_mask(&mut self, mask: u32) -> Result<(), PushBufError> {
        self.push_word(subdevice_mask_word(mask))
    }

    /// Appends a `JUMP` command word targeting `target_byte_off`.
    #[inline]
    pub fn push_jump(&mut self, target_byte_off: u32) -> Result<(), PushBufError> {
        self.push_word(jump_word(target_byte_off))
    }

    /// Emits `JUMP(0)` at the current cursor and resets the cursor to `0` for ring wrap.
    pub fn wrap_to_start(&mut self) -> Result<(), PushBufError> {
        self.push_jump(0)?;
        self.cursor = 0;
        Ok(())
    }
}

// ============================================================================
// Core Channel (`0xc37d..0xcc7d`) method constants & packing helpers
// ============================================================================

/// Core channel commit / latch method (`NVC37D_UPDATE`).
pub const CORE_UPDATE: u32 = 0x0200;
/// Core channel notifier context DMA handle (`NVC37D_SET_CONTEXT_DMA_NOTIFIER`, C3–C7).
pub const CORE_SET_CTX_DMA_NOTIFIER: u32 = 0x0208;
/// Core channel notifier control (`NVC37D_SET_NOTIFIER_CONTROL`).
pub const CORE_SET_NOTIFIER_CTRL: u32 = 0x020c;
/// Core channel global control (`NVC37D_SET_CONTROL`).
pub const CORE_SET_CONTROL: u32 = 0x0210;
/// Core channel head/SOR interlock flags (`NVC37D_SET_INTERLOCK_FLAGS`).
pub const CORE_SET_INTERLOCK_FLAGS: u32 = 0x0218;
/// Core channel window interlock flags (`NVC37D_SET_WINDOW_INTERLOCK_FLAGS`).
pub const CORE_SET_WINDOW_INTERLOCK_FLAGS: u32 = 0x021c;
/// Blackwell C9+ Core channel notifier 64-bit address upper 32 bits (`NVC97D_SET_NOTIFIER_SURFACE_ADDRESS_HI`).
pub const CORE_SET_NOTIFIER_ADDR_HI: u32 = 0x0260;
/// Blackwell C9+ Core channel notifier 64-bit address lower 32 bits + flags (`NVC97D_SET_NOTIFIER_SURFACE_ADDRESS_LO`).
pub const CORE_SET_NOTIFIER_ADDR_LO: u32 = 0x0264;

/// Core channel `SOR_SET_CONTROL` base byte offset (`0x0300 + sor * 0x20`).
pub const SOR_SET_CONTROL_BASE: u32 = 0x0300;
/// Core channel per-SOR method bank stride (`0x20`).
pub const SOR_STRIDE: u32 = 0x0020;

/// Returns the Core channel `SOR_SET_CONTROL(sor)` method byte offset (`0x0300 + sor * 0x20`).
pub const fn sor_set_control_off(sor: u32) -> u32 {
    SOR_SET_CONTROL_BASE + sor * SOR_STRIDE
}

/// `SOR_SET_CONTROL` protocol codes (`bits [11:8]`, verified against `EvoORSetControlC3Helper`).
pub const SOR_PROTOCOL_LVDS: u32 = 0x0;
pub const SOR_PROTOCOL_SINGLE_TMDS_A: u32 = 0x1;
pub const SOR_PROTOCOL_SINGLE_TMDS_B: u32 = 0x2;
pub const SOR_PROTOCOL_DUAL_TMDS: u32 = 0x5;
pub const SOR_PROTOCOL_DP_A: u32 = 0x8;
pub const SOR_PROTOCOL_DP_B: u32 = 0x9;
pub const SOR_PROTOCOL_HDMI_FRL: u32 = 0xc;

/// Packs `SOR_SET_CONTROL(sor)` payload matching `EvoORSetControlC3Helper`:
/// when `owner_mask == 0`, returns `0` (detaches SOR); otherwise
/// `((protocol & 0xf) << 8) | (owner_mask as u32)`.
pub const fn pack_sor_set_control(owner_mask: u8, protocol: u32) -> u32 {
    if owner_mask == 0 {
        0
    } else {
        ((protocol & 0xf) << 8) | (owner_mask as u32)
    }
}

/// Core channel window control bank base (`0x1000 + win * 0x80`).
pub const WIN_CONTROL_BASE: u32 = 0x1000;
/// Core channel per-window method bank stride (`0x80`).
pub const WIN_CONTROL_STRIDE: u32 = 0x0080;
/// `WINDOW_SET_CONTROL` owner value indicating the window is detached from all heads.
pub const WIN_OWNER_NONE: u32 = 0xf;
/// Default `WINDOW_SET_WINDOW_USAGE_BOUNDS` value from `EvoInitWindowMappingC3` (`0x0012_0000`).
pub const WIN_USAGE_BOUNDS_DEFAULT: u32 = 0x0012_0000;

/// Returns the Core channel `WINDOW_SET_CONTROL(win)` method byte offset (`0x1000 + win * 0x80`).
pub const fn win_set_control_off(win: u32) -> u32 {
    WIN_CONTROL_BASE + win * WIN_CONTROL_STRIDE
}

/// Returns the Core channel `WINDOW_SET_WINDOW_FORMAT_USAGE_BOUNDS(win)` offset (`0x1004 + win * 0x80`).
pub const fn win_format_usage_bounds_off(win: u32) -> u32 {
    WIN_CONTROL_BASE + 0x04 + win * WIN_CONTROL_STRIDE
}

/// Returns the Core channel `WINDOW_SET_WINDOW_USAGE_BOUNDS(win)` offset (`0x1010 + win * 0x80`).
pub const fn win_usage_bounds_off(win: u32) -> u32 {
    WIN_CONTROL_BASE + 0x10 + win * WIN_CONTROL_STRIDE
}

/// Core channel head bank base (`0x2000`).
pub const HEAD_BASE: u32 = 0x2000;
/// Head method bank stride on Volta–Ada/Hopper (`C3`–`C7`): `0x400`.
pub const HEAD_STRIDE_LEGACY: u32 = 0x0400;
/// Head method bank stride on Blackwell+ (`C9`+): `0x800`.
pub const HEAD_STRIDE_BLACKWELL: u32 = 0x0800;

/// Computes the per-head method bank base byte offset:
/// `0x2000 + head * (if is_blackwell { 0x800 } else { 0x400 })`.
pub const fn head_base(is_blackwell: bool, head: u32) -> u32 {
    HEAD_BASE
        + head
            * (if is_blackwell {
                HEAD_STRIDE_BLACKWELL
            } else {
                HEAD_STRIDE_LEGACY
            })
}

// Per-head relative method byte offsets (added to `head_base(is_blackwell, head)`).
pub const HEAD_SET_CONTROL_OR: u32 = 0x004;
pub const HEAD_SET_CONTROL: u32 = 0x008;
pub const HEAD_SET_PIXEL_CLOCK_FREQ: u32 = 0x00c;
pub const HEAD_SET_OUTPUT_SCALER: u32 = 0x014;
pub const HEAD_SET_PIXEL_CLOCK_CFG: u32 = 0x01c;
pub const HEAD_SET_DISPLAY_ID_0: u32 = 0x020;
pub const HEAD_SET_PIXEL_CLOCK_FREQ_MAX: u32 = 0x028;
pub const HEAD_SET_VIEWPORT_POINT_IN: u32 = 0x048;
pub const HEAD_SET_VIEWPORT_SIZE_IN: u32 = 0x04c;
pub const HEAD_SET_VIEWPORT_SIZE_OUT: u32 = 0x058;
pub const HEAD_SET_VIEWPORT_POINT_OUT_ADJUST: u32 = 0x05c;
pub const HEAD_SET_RASTER_SIZE: u32 = 0x064;
pub const HEAD_SET_RASTER_SYNC_END: u32 = 0x068;
pub const HEAD_SET_RASTER_BLANK_END: u32 = 0x06c;
pub const HEAD_SET_RASTER_BLANK_START: u32 = 0x070;
pub const HEAD_SET_RASTER_VERT_BLANK2: u32 = 0x074;
pub const HEAD_SET_CTX_DMA_CURSOR_0: u32 = 0x088;
pub const HEAD_SET_OFFSET_CURSOR_0: u32 = 0x090;
pub const HEAD_SET_STORAGE_CURSOR: u32 = 0x098;
pub const HEAD_SET_CONTROL_CURSOR: u32 = 0x09c;
/// Blackwell C9+ upper 4 bits (`[34:31]`) of pixel clock frequency in Hz (`EvoSetRasterParams9`).
pub const HEAD_SET_PIXEL_CLOCK_FREQ_HI: u32 = 0x0c0;
/// Blackwell C9+ upper 4 bits (`[34:31]`) of max pixel clock frequency in Hz (`EvoSetRasterParams9`).
pub const HEAD_SET_PIXEL_CLOCK_FREQ_MAX_HI: u32 = 0x0c4;
/// Blackwell C9+ cursor 64-bit address upper 32 bits (`EvoSetCursorImageC9`).
pub const HEAD_SET_CURSOR_SURFACE_ADDR_HI: u32 = 0x170;
/// Blackwell C9+ cursor 64-bit address lower 32 bits + flags (`EvoSetCursorImageC9`).
pub const HEAD_SET_CURSOR_SURFACE_ADDR_LO: u32 = 0x178;
/// Turing+ (`C57D`–`CC7D`) per-head Display Stream Compression control (`EvoSetDscParamsC5`/`C9`).
pub const HEAD_SET_DSC_CONTROL: u32 = 0x2d4;
/// Turing+ (`C57D`–`CC7D`) per-head DSC PPS packet control (`EvoSetDscParamsC5`/`C9`).
pub const HEAD_SET_DSC_PPS_CONTROL: u32 = 0x2d8;
/// Turing+ (`C57D`–`CC7D`) per-head DSC PPS SDP header (`0x007f_1000` for DP 1.4a).
pub const HEAD_SET_DSC_PPS_HEAD: u32 = 0x2dc;
/// Turing+ (`C57D`–`CC7D`) per-head DSC PPS payload base (`32` consecutive LE dwords `0x2e0..=0x35c`).
pub const HEAD_SET_DSC_PPS_DATA0: u32 = 0x2e0;
/// Maximum encoded byte length of [`CoreEncoder::set_head_dsc_enable`] (`35` `push_one` = `280` B).
pub const MAX_HEAD_DSC_ENABLE_BYTES: u32 = 35 * 2 * 4;

/// `HEAD_SET_OUTPUT_SCALER` 2-tap bypass value (`TAPS_2` horizontal + `TAPS_2` vertical, `EvoSetOutputScalerC3`).
pub const OUTPUT_SCALER_TAPS_2: u32 = 0x0000_0011;
/// `HEAD_SET_OUTPUT_SCALER` 5-tap value (`TAPS_5` horizontal + `TAPS_5` vertical, `EvoSetOutputScalerC3`).
pub const OUTPUT_SCALER_TAPS_5: u32 = 0x0000_0044;
/// Default `HEAD_SET_CONTROL_OR` value: 8 bpc (`depth = 4 << 4 = 0x40`), RGB (`0`), `OWNER = 1`.
pub const HEAD_CONTROL_OR_8BPC_RGB: u32 = 0x0000_0041;

/// Blackwell C9+ 64-bit surface address LO flag bits (`EvoSetISOSurfaceAddressC9` /
/// `EvoSetCoreNotifierSurfaceAddressAndControlC9` / `EvoSetCursorImageC9`):
/// `((addr as u32) & !0xf) | (if bl { 2 } else { 0 }) | (aperture & 0xc) | 1`.
pub const C9_ADDR_LO_VALID: u32 = 0x1;
pub const C9_ADDR_LO_BLOCKLINEAR: u32 = 0x2;
/// Blackwell C9+ video memory aperture (`bits [3:2] = 0b01`, combined with VALID = `0x5`).
pub const C9_ADDR_LO_APERTURE_VIDMEM: u32 = 0x4;
/// Blackwell C9+ coherent system memory aperture (`bits [3:2] = 0b11`, combined with VALID = `0xd`).
pub const C9_ADDR_LO_APERTURE_SYSMEM_COH: u32 = 0xc;
/// Blackwell C9+ non-coherent system memory aperture (`bits [3:2] = 0b00`, combined with VALID = `0x1`).
pub const C9_ADDR_LO_APERTURE_SYSMEM_NONCOH: u32 = 0x0;

/// Packs a 15-bit `(x, y)` pair used by raster & viewport methods:
/// `((y & 0x7fff) << 16) | (x & 0x7fff)`.
pub const fn pack_xy15(x: u16, y: u16) -> u32 {
    (((y as u32) & 0x7fff) << 16) | ((x as u32) & 0x7fff)
}

/// Packs a 16-bit `(x, y)` pair used by `WIN_SET_SIZE` and signed 16-bit cursor/imm coordinates:
/// `((y as u32) << 16) | (x as u32)`.
pub const fn pack_xy16(x: u16, y: u16) -> u32 {
    ((y as u32) << 16) | (x as u32)
}

/// Packs a signed 16-bit `(x, y)` coordinate pair matching `nvEvoSetImmPointOutC3` and `MoveCursorC3`.
pub const fn pack_point_i16(x: i16, y: i16) -> u32 {
    (((y as u16) as u32) << 16) | ((x as u16) as u32)
}

/// Packs a Blackwell C9+ 64-bit surface address `(hi, lo)` pair matching
/// `EvoSetISOSurfaceAddressC9`:
/// - `addr == 0` -> `(0, 0)` (surface disabled)
/// - `addr != 0` -> `((addr >> 32) as u32, ((addr as u32) & !0xf) | (bl ? 2 : 0) | (aperture & 0xc) | 1)`
pub const fn pack_c9_surface_addr(addr: u64, block_linear: bool, aperture: u32) -> (u32, u32) {
    if addr == 0 {
        return (0, 0);
    }
    let hi = (addr >> 32) as u32;
    let bl_bit = if block_linear {
        C9_ADDR_LO_BLOCKLINEAR
    } else {
        0
    };
    let lo = ((addr as u32) & !0xf) | bl_bit | (aperture & 0xc) | C9_ADDR_LO_VALID;
    (hi, lo)
}

/// Packs `HEAD_SET_CONTROL_CURSOR` matching `nvEvoGetHeadSetControlCursorValueC3`:
/// - `enable == false` -> `Some(0x0000_00cf)` (A8R8G8B8 format, disabled)
/// - `enable == true` & `size_px` in `{32, 64, 128, 256}` -> `Some(0x8000_0{0,1,2,3}cf)`
pub const fn pack_cursor_control(enable: bool, size_px: u16) -> Option<u32> {
    if !enable {
        return Some(0x0000_00cf);
    }
    let size_code = match size_px {
        32 => 0u32,
        64 => 1u32,
        128 => 2u32,
        256 => 3u32,
        _ => return None,
    };
    Some(0x8000_00cf | (size_code << 8))
}

/// Splits a 64-bit pixel clock in Hz into `(lo_31bit, hi_4bit)` matching `EvoSetRasterParams9`:
/// - `lo = (freq_hz as u32) & 0x7fff_ffff` (`HEAD_SET_PIXEL_CLOCK_FREQ`)
/// - `hi = ((freq_hz >> 31) as u32) & 0xf` (`HEAD_SET_PIXEL_CLOCK_FREQ_HI`)
pub const fn split_pclk_hz(freq_hz: u64) -> (u32, u32) {
    let lo = (freq_hz as u32) & 0x7fff_ffff;
    let hi = ((freq_hz >> 31) as u32) & 0xf;
    (lo, hi)
}

/// Complete single-head modeset descriptor for [`encode_core_modeset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoreHeadModeset {
    pub head: u32,
    pub sor: u32,
    /// `SOR_PROTOCOL_*` value (e.g. [`SOR_PROTOCOL_DP_A`], [`SOR_PROTOCOL_SINGLE_TMDS_A`]).
    pub sor_protocol: u32,
    /// Single-bit display ID written to `HEAD_SET_DISPLAY_ID_0`.
    pub display_id: u32,
    /// Optional primary composition window to assign to `head` via `WINDOW_SET_CONTROL`.
    pub window: Option<u32>,
    /// Value written to `WINDOW_SET_WINDOW_FORMAT_USAGE_BOUNDS` when `window.is_some()`.
    pub window_format_usage_bounds: u32,
    /// Value written to `WINDOW_SET_WINDOW_USAGE_BOUNDS` when `window.is_some()`.
    pub window_usage_bounds: u32,
    /// Raster total width & height (`HEAD_SET_RASTER_SIZE`).
    pub h_total: u16,
    pub v_total: u16,
    /// Raster sync end X & Y (`HEAD_SET_RASTER_SYNC_END`).
    pub h_sync_end: u16,
    pub v_sync_end: u16,
    /// Raster blank end X & Y (`HEAD_SET_RASTER_BLANK_END`).
    pub h_blank_end: u16,
    pub v_blank_end: u16,
    /// Raster blank start X & Y (`HEAD_SET_RASTER_BLANK_START`).
    pub h_blank_start: u16,
    pub v_blank_start: u16,
    /// Pixel clock in kHz (`freq_hz = pclk_khz * 1000`).
    pub pclk_khz: u32,
    /// Viewport input origin (`HEAD_SET_VIEWPORT_POINT_IN`).
    pub viewport_in_x: u16,
    pub viewport_in_y: u16,
    /// Viewport input dimensions (`HEAD_SET_VIEWPORT_SIZE_IN`).
    pub viewport_in_w: u16,
    pub viewport_in_h: u16,
    /// Viewport output dimensions (`HEAD_SET_VIEWPORT_SIZE_OUT`).
    pub viewport_out_w: u16,
    pub viewport_out_h: u16,
    /// Viewport output origin adjust (`HEAD_SET_VIEWPORT_POINT_OUT_ADJUST`).
    pub viewport_out_adjust_x: u16,
    pub viewport_out_adjust_y: u16,
    /// `HEAD_SET_OUTPUT_SCALER` value (e.g. [`OUTPUT_SCALER_TAPS_2`]).
    pub output_scaler: u32,
    /// `HEAD_SET_CONTROL_OR` value (e.g. [`HEAD_CONTROL_OR_8BPC_RGB`]).
    pub control_or: u32,
    /// `HEAD_SET_CONTROL` value.
    pub head_control: u32,
    /// True for interlaced raster timing.
    pub interlaced: bool,
    /// Optional `CORE_SET_INTERLOCK_FLAGS` (emitted when non-zero).
    pub interlock_flags: u32,
    /// Optional `CORE_SET_WINDOW_INTERLOCK_FLAGS` (emitted when non-zero).
    pub window_interlock_flags: u32,
    /// Payload written to `CORE_UPDATE` (`0x0200`).
    pub update_flags: u32,
}

/// Low-level NvDisplay Core Channel (`0xc37d..0xcc7d`) method encoder.
pub struct CoreEncoder;

impl CoreEncoder {
    /// Encodes `SOR_SET_CONTROL(sor)` (`0x0300 + sor * 0x20`).
    pub fn set_sor_control(
        pb: &mut PushBuf<'_>,
        sor: u32,
        owner_mask: u8,
        protocol: u32,
    ) -> Result<(), PushBufError> {
        pb.push_one(
            sor_set_control_off(sor),
            pack_sor_set_control(owner_mask, protocol),
        )
    }

    /// Encodes `WINDOW_SET_CONTROL(win)` (`0x1000 + win * 0x80`).
    /// Pass `owner = WIN_OWNER_NONE` (`0xf`) to detach the window.
    pub fn set_window_owner(
        pb: &mut PushBuf<'_>,
        window: u32,
        owner: u32,
    ) -> Result<(), PushBufError> {
        pb.push_one(win_set_control_off(window), owner & 0xf)
    }

    /// Encodes `WINDOW_SET_WINDOW_FORMAT_USAGE_BOUNDS` (`0x1004 + win * 0x80`)
    /// and `WINDOW_SET_WINDOW_USAGE_BOUNDS` (`0x1010 + win * 0x80`).
    pub fn set_window_usage_bounds(
        pb: &mut PushBuf<'_>,
        window: u32,
        format_bounds: u32,
        usage_bounds: u32,
    ) -> Result<(), PushBufError> {
        pb.push_one(win_format_usage_bounds_off(window), format_bounds)?;
        pb.push_one(win_usage_bounds_off(window), usage_bounds)
    }

    /// Encodes Core notifier surface address + control:
    /// - Volta–Ada (`C3`–`C7`): `CORE_SET_CTX_DMA_NOTIFIER` (`0x0208`) + `CORE_SET_NOTIFIER_CTRL` (`0x020c`)
    /// - Blackwell (`C9`+): `CORE_SET_NOTIFIER_ADDR_HI/LO` (`0x0260`/`0x0264`) + `CORE_SET_NOTIFIER_CTRL` (`0x020c`)
    pub fn set_notifier(
        pb: &mut PushBuf<'_>,
        family: ArchFamily,
        ctx_dma: u32,
        addr: u64,
        aperture: u32,
        ctrl: u32,
    ) -> Result<(), PushBufError> {
        if is_blackwell_disp(family) {
            let (hi, lo) = pack_c9_surface_addr(addr, false, aperture);
            pb.push_one(CORE_SET_NOTIFIER_ADDR_HI, hi)?;
            pb.push_one(CORE_SET_NOTIFIER_ADDR_LO, lo)?;
        } else {
            pb.push_one(CORE_SET_CTX_DMA_NOTIFIER, ctx_dma)?;
        }
        pb.push_one(CORE_SET_NOTIFIER_CTRL, ctrl)
    }

    /// Encodes `CORE_SET_CONTROL` (`0x0210`).
    pub fn set_control(pb: &mut PushBuf<'_>, val: u32) -> Result<(), PushBufError> {
        pb.push_one(CORE_SET_CONTROL, val)
    }

    /// Encodes `CORE_SET_INTERLOCK_FLAGS` (`0x0218`).
    pub fn set_interlock_flags(pb: &mut PushBuf<'_>, flags: u32) -> Result<(), PushBufError> {
        pb.push_one(CORE_SET_INTERLOCK_FLAGS, flags)
    }

    /// Encodes `CORE_SET_WINDOW_INTERLOCK_FLAGS` (`0x021c`).
    pub fn set_window_interlock_flags(
        pb: &mut PushBuf<'_>,
        flags: u32,
    ) -> Result<(), PushBufError> {
        pb.push_one(CORE_SET_WINDOW_INTERLOCK_FLAGS, flags)
    }

    /// Encodes `CORE_UPDATE` (`0x0200`).
    pub fn update(pb: &mut PushBuf<'_>, flags: u32) -> Result<(), PushBufError> {
        pb.push_one(CORE_UPDATE, flags)
    }

    /// Encodes `HEAD_SET_CONTROL_OR` (`head_base + 0x004`).
    pub fn set_head_control_or(
        pb: &mut PushBuf<'_>,
        family: ArchFamily,
        head: u32,
        val: u32,
    ) -> Result<(), PushBufError> {
        let base = head_base(is_blackwell_disp(family), head);
        pb.push_one(base + HEAD_SET_CONTROL_OR, val)
    }

    /// Encodes `HEAD_SET_CONTROL` (`head_base + 0x008`).
    pub fn set_head_control(
        pb: &mut PushBuf<'_>,
        family: ArchFamily,
        head: u32,
        val: u32,
    ) -> Result<(), PushBufError> {
        let base = head_base(is_blackwell_disp(family), head);
        pb.push_one(base + HEAD_SET_CONTROL, val)
    }

    /// Encodes `HEAD_SET_DISPLAY_ID_0` (`head_base + 0x020`).
    pub fn set_head_display_id(
        pb: &mut PushBuf<'_>,
        family: ArchFamily,
        head: u32,
        display_id: u32,
    ) -> Result<(), PushBufError> {
        let base = head_base(is_blackwell_disp(family), head);
        pb.push_one(base + HEAD_SET_DISPLAY_ID_0, display_id)
    }

    /// Encodes `HEAD_SET_OUTPUT_SCALER` (`head_base + 0x014`).
    pub fn set_head_output_scaler(
        pb: &mut PushBuf<'_>,
        family: ArchFamily,
        head: u32,
        scaler: u32,
    ) -> Result<(), PushBufError> {
        let base = head_base(is_blackwell_disp(family), head);
        pb.push_one(base + HEAD_SET_OUTPUT_SCALER, scaler)
    }

    /// Encodes `HEAD_SET_PIXEL_CLOCK_FREQ` (`+0x00c`), `PIXEL_CLOCK_CFG` (`+0x01c`),
    /// `PIXEL_CLOCK_FREQ_MAX` (`+0x028`), and on Blackwell C9+ also
    /// `PIXEL_CLOCK_FREQ_HI` (`+0x0c0`) and `PIXEL_CLOCK_FREQ_MAX_HI` (`+0x0c4`).
    pub fn set_head_pixel_clock(
        pb: &mut PushBuf<'_>,
        family: ArchFamily,
        head: u32,
        pclk_hz: u64,
        pclk_max_hz: u64,
        cfg: u32,
    ) -> Result<(), PushBufError> {
        let is_bw = is_blackwell_disp(family);
        let base = head_base(is_bw, head);
        let (freq_lo, freq_hi) = split_pclk_hz(pclk_hz);
        let (max_lo, max_hi) = split_pclk_hz(pclk_max_hz);
        pb.push_one(base + HEAD_SET_PIXEL_CLOCK_FREQ, freq_lo)?;
        if is_bw {
            pb.push_one(base + HEAD_SET_PIXEL_CLOCK_FREQ_HI, freq_hi)?;
        }
        pb.push_one(base + HEAD_SET_PIXEL_CLOCK_CFG, cfg)?;
        pb.push_one(base + HEAD_SET_PIXEL_CLOCK_FREQ_MAX, max_lo)?;
        if is_bw {
            pb.push_one(base + HEAD_SET_PIXEL_CLOCK_FREQ_MAX_HI, max_hi)?;
        }
        Ok(())
    }

    /// Encodes a head's cursor surface + storage + control methods:
    /// - Volta–Ada (`C3`–`C7`): `STORAGE_CURSOR`, `CTX_DMA_CURSOR_0`, `OFFSET_CURSOR_0` (`addr >> 8`), `CONTROL_CURSOR`
    /// - Blackwell (`C9`+): `STORAGE_CURSOR`, `CURSOR_SURFACE_ADDR_HI/LO` (`+0x170`/`+0x178`), `CONTROL_CURSOR`
    #[allow(clippy::too_many_arguments)]
    pub fn set_head_cursor_image(
        pb: &mut PushBuf<'_>,
        family: ArchFamily,
        head: u32,
        ctx_dma: u32,
        addr: u64,
        aperture: u32,
        size_px: u16,
        enable: bool,
    ) -> Result<(), PushBufError> {
        let ctrl = pack_cursor_control(enable, size_px).ok_or(PushBufError::InvalidCursorSize)?;
        let is_bw = is_blackwell_disp(family);
        let base = head_base(is_bw, head);
        pb.push_one(base + HEAD_SET_STORAGE_CURSOR, 0)?;
        if is_bw {
            let (hi, lo) = if enable {
                pack_c9_surface_addr(addr, false, aperture)
            } else {
                (0, 0)
            };
            pb.push_one(base + HEAD_SET_CURSOR_SURFACE_ADDR_HI, hi)?;
            pb.push_one(base + HEAD_SET_CURSOR_SURFACE_ADDR_LO, lo)?;
        } else {
            pb.push_one(
                base + HEAD_SET_CTX_DMA_CURSOR_0,
                if enable { ctx_dma } else { 0 },
            )?;
            pb.push_one(
                base + HEAD_SET_OFFSET_CURSOR_0,
                if enable { (addr >> 8) as u32 } else { 0 },
            )?;
        }
        pb.push_one(base + HEAD_SET_CONTROL_CURSOR, ctrl)
    }

    /// Encodes Turing+ (`C57D`–`CC7D`) Core channel per-head DSC enable methods matching
    /// `EvoSetDscParamsC5` (`nvkms-evo3.c:7312-7398`) and `EvoSetDscParamsC9` (`nvkms-evo4.c:1450-1535`):
    /// `HEAD_SET_DSC_CONTROL`, `HEAD_SET_DSC_PPS_CONTROL`, 32 × `HEAD_SET_DSC_PPS_DATA0 + i*4`,
    /// and `HEAD_SET_DSC_PPS_HEAD`. No-op on pre-Turing (`C37D`) where DSC methods do not exist.
    #[allow(clippy::too_many_arguments)]
    pub fn set_head_dsc_enable(
        pb: &mut PushBuf<'_>,
        family: ArchFamily,
        head: u32,
        dsc_ctrl_val: u32,
        pps_ctrl_val: u32,
        pps_head_val: u32,
        pps_dwords: &[u32; 32],
    ) -> Result<(), PushBufError> {
        if !is_c5_plus(family) {
            return Ok(());
        }
        let base = head_base(is_blackwell_disp(family), head);
        pb.push_one(base + HEAD_SET_DSC_CONTROL, dsc_ctrl_val)?;
        pb.push_one(base + HEAD_SET_DSC_PPS_CONTROL, pps_ctrl_val)?;
        let mut i = 0usize;
        while i < 32 {
            pb.push_one(
                base + HEAD_SET_DSC_PPS_DATA0 + (i as u32) * 4,
                pps_dwords[i],
            )?;
            i += 1;
        }
        pb.push_one(base + HEAD_SET_DSC_PPS_HEAD, pps_head_val)
    }

    /// Encodes Turing+ (`C57D`–`CC7D`) Core channel per-head DSC disable methods matching
    /// `EvoSetDscParamsC5`/`C9` (`HEAD_SET_DSC_CONTROL = 0`, `HEAD_SET_DSC_PPS_CONTROL = 0`).
    /// No-op on pre-Turing (`C37D`).
    pub fn set_head_dsc_disable(
        pb: &mut PushBuf<'_>,
        family: ArchFamily,
        head: u32,
    ) -> Result<(), PushBufError> {
        if !is_c5_plus(family) {
            return Ok(());
        }
        let base = head_base(is_blackwell_disp(family), head);
        pb.push_one(base + HEAD_SET_DSC_CONTROL, 0)?;
        pb.push_one(base + HEAD_SET_DSC_PPS_CONTROL, 0)
    }
}

/// High-level Core channel modeset encoder.
///
/// Emits SOR assignment, optional primary window ownership + usage bounds,
/// head Display ID, head control/OR, full raster timings, pixel clock (with
/// Blackwell C9+ HI methods), output scaler, input/output viewports, optional
/// interlock flags, and `CORE_UPDATE` (`0x0200`).
pub fn encode_core_modeset(
    pb: &mut PushBuf<'_>,
    family: ArchFamily,
    mode: &CoreHeadModeset,
) -> Result<(), PushBufError> {
    if mode.interlaced {
        return Err(PushBufError::UnsupportedInterlaced);
    }
    let is_bw = is_blackwell_disp(family);
    let base = head_base(is_bw, mode.head);
    let owner_mask = if mode.head < 8 {
        1u8 << (mode.head as u8)
    } else {
        0
    };

    // 1. SOR control
    CoreEncoder::set_sor_control(pb, mode.sor, owner_mask, mode.sor_protocol)?;

    // 2. Window ownership & usage bounds (if a primary window is attached)
    if let Some(win) = mode.window {
        CoreEncoder::set_window_owner(pb, win, mode.head)?;
        CoreEncoder::set_window_usage_bounds(
            pb,
            win,
            mode.window_format_usage_bounds,
            mode.window_usage_bounds,
        )?;
    }

    // 3. Head Display ID, Control OR, Head Control
    pb.push_one(base + HEAD_SET_DISPLAY_ID_0, mode.display_id)?;
    pb.push_one(base + HEAD_SET_CONTROL_OR, mode.control_or)?;
    pb.push_one(base + HEAD_SET_CONTROL, mode.head_control)?;

    // 4. Raster timings (`EvoSetRasterParams3` / `EvoSetRasterParams9`)
    pb.push_one(
        base + HEAD_SET_RASTER_SIZE,
        pack_xy15(mode.h_total, mode.v_total),
    )?;
    pb.push_one(
        base + HEAD_SET_RASTER_SYNC_END,
        pack_xy15(mode.h_sync_end, mode.v_sync_end),
    )?;
    pb.push_one(
        base + HEAD_SET_RASTER_BLANK_END,
        pack_xy15(mode.h_blank_end, mode.v_blank_end),
    )?;
    pb.push_one(
        base + HEAD_SET_RASTER_BLANK_START,
        pack_xy15(mode.h_blank_start, mode.v_blank_start),
    )?;
    pb.push_one(base + HEAD_SET_RASTER_VERT_BLANK2, 0)?;

    // 5. Pixel clock (kHz -> Hz, split 31-bit lo + 4-bit hi on Blackwell C9+)
    let pclk_hz = (mode.pclk_khz as u64).saturating_mul(1000);
    CoreEncoder::set_head_pixel_clock(pb, family, mode.head, pclk_hz, pclk_hz, 0)?;

    // 6. Output scaler & Viewports (`EvoSetOutputScaler*`, `EvoSetViewport*`)
    pb.push_one(base + HEAD_SET_OUTPUT_SCALER, mode.output_scaler)?;
    pb.push_one(
        base + HEAD_SET_VIEWPORT_POINT_IN,
        pack_xy15(mode.viewport_in_x, mode.viewport_in_y),
    )?;
    pb.push_one(
        base + HEAD_SET_VIEWPORT_SIZE_IN,
        pack_xy15(mode.viewport_in_w, mode.viewport_in_h),
    )?;
    pb.push_one(
        base + HEAD_SET_VIEWPORT_SIZE_OUT,
        pack_xy15(mode.viewport_out_w, mode.viewport_out_h),
    )?;
    pb.push_one(
        base + HEAD_SET_VIEWPORT_POINT_OUT_ADJUST,
        pack_xy16(mode.viewport_out_adjust_x, mode.viewport_out_adjust_y),
    )?;

    // 7. Interlocks (if requested) & Core UPDATE
    if mode.interlock_flags != 0 {
        CoreEncoder::set_interlock_flags(pb, mode.interlock_flags)?;
    }
    if mode.window_interlock_flags != 0 {
        CoreEncoder::set_window_interlock_flags(pb, mode.window_interlock_flags)?;
    }
    CoreEncoder::update(pb, mode.update_flags)
}

// ============================================================================
// Window Channel (`0xc37e..0xcc7e`) method constants, formats & flip encoder
// ============================================================================

/// Window channel commit / latch method (`NVC37E_UPDATE`).
pub const WIN_UPDATE: u32 = 0x0200;
/// Window surface full dimensions (`NVC37E_SET_SIZE`: `(h << 16) | w`).
pub const WIN_SET_SIZE: u32 = 0x0224;
/// Window memory layout & block height (`NVC37E_SET_STORAGE`).
pub const WIN_SET_STORAGE: u32 = 0x0228;
/// Window pixel format & clamp parameters (`NVC37E_SET_PARAMS`).
pub const WIN_SET_PARAMS: u32 = 0x022c;
/// Window plane 0 pitch (in 64-byte units) or block-linear width in blocks (`NVC37E_SET_PLANAR_STORAGE(0)`).
pub const WIN_SET_PLANAR_STORAGE_0: u32 = 0x0230;
/// Window plane 0 ISO context DMA handle (`NVC37E_SET_CONTEXT_DMA_ISO(0)`, C3–C7).
pub const WIN_SET_CTX_DMA_ISO_0: u32 = 0x0240;
/// Window plane 0 ISO surface byte offset shifted right by 8 (`NVC37E_SET_OFFSET_ISO(0)`, C3–C7).
pub const WIN_SET_OFFSET_ISO_0: u32 = 0x0260;
/// Window cropped input size (`NVC37E_SET_CROPPED_SIZE_IN`: `((h & 0x7fff) << 16) | (w & 0x7fff)`).
pub const WIN_SET_CROPPED_SIZE_IN: u32 = 0x0298;
/// Window scaled output size (`NVC37E_SET_SIZE_OUT`: `((h & 0x7fff) << 16) | (w & 0x7fff)`).
pub const WIN_SET_SIZE_OUT: u32 = 0x02a4;
/// Window flip/present control (`NVC37E_SET_PRESENT_CONTROL` / `NVC67E`/`NVC97E`).
pub const WIN_SET_CONTROL: u32 = 0x0308;
/// `NVC37E_SET_PRESENT_CONTROL_MIN_PRESENT_INTERVAL` (`bits [3:0]`).
pub const WIN_PRESENT_CTRL_MIN_INTERVAL_MASK: u32 = 0x0f;
/// `NVC37E_SET_PRESENT_CONTROL_BEGIN_MODE` (`bits [6:4]`).
pub const WIN_PRESENT_CTRL_BEGIN_MODE_SHIFT: u32 = 4;
/// `NVC37E_SET_PRESENT_CONTROL_BEGIN_MODE_NON_TEARING` (`0x0`).
pub const WIN_PRESENT_CTRL_BEGIN_MODE_NON_TEARING: u32 = 0x0;
/// `NVC37E_SET_PRESENT_CONTROL_BEGIN_MODE_IMMEDIATE` (`0x1`, tearing flip).
pub const WIN_PRESENT_CTRL_BEGIN_MODE_IMMEDIATE: u32 = 0x1;

/// Encodes `NVC37E_SET_PRESENT_CONTROL` (`0x0308`, identical across `C37E`–`CA7E`):
/// - `tearing == true`: `BEGIN_MODE_IMMEDIATE` (`1 << 4`) with `MIN_PRESENT_INTERVAL = 0`
/// - `tearing == false`: `BEGIN_MODE_NON_TEARING` (`0 << 4`) with `MIN_PRESENT_INTERVAL = min_present_interval & 0xf`
pub const fn pack_win_present_control(tearing: bool, min_present_interval: u8) -> u32 {
    if tearing {
        WIN_PRESENT_CTRL_BEGIN_MODE_IMMEDIATE << WIN_PRESENT_CTRL_BEGIN_MODE_SHIFT
    } else {
        (WIN_PRESENT_CTRL_BEGIN_MODE_NON_TEARING << WIN_PRESENT_CTRL_BEGIN_MODE_SHIFT)
            | ((min_present_interval as u32) & WIN_PRESENT_CTRL_MIN_INTERVAL_MASK)
    }
}
/// Blackwell C9+ plane 0 ISO 64-bit address upper 32 bits (`NVC97E_SET_SURFACE_ADDRESS_HI_ISO(0)`).
pub const WIN_SET_SURFACE_ADDR_HI_ISO_0: u32 = 0x0658;
/// Blackwell C9+ plane 0 ISO 64-bit address lower 32 bits + flags (`NVC97E_SET_SURFACE_ADDRESS_LO_ISO(0)`).
pub const WIN_SET_SURFACE_ADDR_LO_ISO_0: u32 = 0x0670;

/// Bit 18 (`0x4_0000`) of `WIN_SET_PARAMS`: `CLAMP_BEFORE_BLEND_ENABLE` (bit 19 is `SWAP_UV`).
pub const WIN_PARAMS_CLAMP_LIMITED_RANGE: u32 = 0x0004_0000;

/// Helper to construct a little-endian DRM fourcc code (`fourcc_code(a, b, c, d)`).
pub const fn drm_fourcc(a: u8, b: u8, c: u8, d: u8) -> u32 {
    (a as u32) | ((b as u32) << 8) | ((c as u32) << 16) | ((d as u32) << 24)
}

pub const DRM_FORMAT_XRGB8888: u32 = drm_fourcc(b'X', b'R', b'2', b'4');
pub const DRM_FORMAT_ARGB8888: u32 = drm_fourcc(b'A', b'R', b'2', b'4');
pub const DRM_FORMAT_XBGR8888: u32 = drm_fourcc(b'X', b'B', b'2', b'4');
pub const DRM_FORMAT_ABGR8888: u32 = drm_fourcc(b'A', b'B', b'2', b'4');
pub const DRM_FORMAT_ABGR2101010: u32 = drm_fourcc(b'A', b'B', b'3', b'0');
pub const DRM_FORMAT_XBGR2101010: u32 = drm_fourcc(b'X', b'B', b'3', b'0');
pub const DRM_FORMAT_ABGR16161616F: u32 = drm_fourcc(b'A', b'B', b'4', b'H');
pub const DRM_FORMAT_RGB565: u32 = drm_fourcc(b'R', b'G', b'1', b'6');

/// Maps a standard Linux DRM fourcc to the exact NvDisplay `WIN_SET_PARAMS` hardware
/// format byte verified against `.rodata.CSWTCH.165` / `EvoFlipC5Common` in
/// `nv-modeset-kernel.o_binary`:
/// - `XRGB8888` -> `0xe6`
/// - `ARGB8888` -> `0xcf`
/// - `XBGR8888` -> `0xf9`
/// - `ABGR8888` -> `0xd5`
/// - `ABGR2101010` -> `0xd1`
/// - `XBGR2101010` -> `0xd1` on Turing+ (`is_c5_plus == true`), `0x22` on Volta (`C3`)
/// - `ABGR16161616F` -> `0xca`
/// - `RGB565` -> `0xe8`
pub const fn drm_fourcc_to_nvdisp_format(fourcc: u32, is_c5_plus: bool) -> Option<u8> {
    match fourcc {
        DRM_FORMAT_XRGB8888 => Some(0xe6),
        DRM_FORMAT_ARGB8888 => Some(0xcf),
        DRM_FORMAT_XBGR8888 => Some(0xf9),
        DRM_FORMAT_ABGR8888 => Some(0xd5),
        DRM_FORMAT_ABGR2101010 => Some(0xd1),
        DRM_FORMAT_XBGR2101010 => Some(if is_c5_plus { 0xd1 } else { 0x22 }),
        DRM_FORMAT_ABGR16161616F => Some(0xca),
        DRM_FORMAT_RGB565 => Some(0xe8),
        _ => None,
    }
}

/// Encodes `WIN_SET_STORAGE` (`0x0228`) matching `EvoFlipC3Common+0x3e1..0x409`:
/// - Block-linear: `log2_gobs_per_block_y & 0xf`
/// - Pitch: `0x10` on Volta/Turing (`C3`/`C5`), `0x00` on Ampere+ (`C6`+)
pub const fn pack_win_storage(
    family: ArchFamily,
    block_linear: bool,
    log2_gobs_per_block_y: u8,
) -> u32 {
    if block_linear {
        (log2_gobs_per_block_y as u32) & 0xf
    } else if is_c6_plus(family) {
        0x00
    } else {
        0x10
    }
}

/// Encodes `WIN_SET_PLANAR_STORAGE_0` (`0x0230`) matching `EvoFlipC3Common+0x52b..0x541`:
/// - Pitch: `(pitch_bytes >> 6) & 0x1fff` (64-byte units)
/// - Block-linear: `width_in_blocks & 0x1fff`
pub const fn pack_win_planar_storage(block_linear: bool, pitch_bytes_or_blocks: u32) -> u32 {
    if block_linear {
        pitch_bytes_or_blocks & 0x1fff
    } else {
        (pitch_bytes_or_blocks >> 6) & 0x1fff
    }
}

/// Complete window surface flip descriptor for [`encode_window_flip`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowFlip {
    /// Full surface width & height in pixels (`WIN_SET_SIZE`).
    pub width: u16,
    pub height: u16,
    /// Cropped input width & height in pixels (`WIN_SET_CROPPED_SIZE_IN`).
    pub cropped_w: u16,
    pub cropped_h: u16,
    /// Scaled output width & height in pixels (`WIN_SET_SIZE_OUT`).
    pub out_w: u16,
    pub out_h: u16,
    /// Linux DRM fourcc (mapped via [`drm_fourcc_to_nvdisp_format`]).
    pub drm_fourcc: u32,
    /// `true` for block-linear memory, `false` for linear pitch memory.
    pub block_linear: bool,
    /// `log2(gobs_per_block_y)` when `block_linear == true` (ignored for pitch).
    pub log2_gobs_per_block_y: u8,
    /// Pitch in bytes (for linear) or width in blocks (for block-linear).
    pub pitch_bytes_or_blocks: u32,
    /// ISO context DMA handle (used on Volta–Ada/Hopper `C3`–`C7`).
    pub ctx_dma_iso: u32,
    /// Surface byte offset (shifted `>> 8` on `C3`–`C7`) or 64-bit physical/GPU
    /// base address (on Blackwell `C9`+).
    pub surface_addr: u64,
    /// Blackwell C9+ memory aperture (`C9_ADDR_LO_APERTURE_*`).
    pub aperture: u32,
    /// Sets bit 18 (`0x4_0000`, `CLAMP_BEFORE_BLEND_ENABLE`) in `WIN_SET_PARAMS` when true.
    pub clamp_limited_range: bool,
    /// Payload written to `WIN_SET_CONTROL` (`0x0308`).
    pub control: u32,
    /// Payload written to `WIN_UPDATE` (`0x0200`).
    pub update_flags: u32,
}

/// Low-level NvDisplay Window Channel (`0xc37e..0xcc7e`) method encoder.
pub struct WindowEncoder;

impl WindowEncoder {
    /// Encodes `WIN_SET_CONTROL` (`0x0308`).
    pub fn set_control(pb: &mut PushBuf<'_>, val: u32) -> Result<(), PushBufError> {
        pb.push_one(WIN_SET_CONTROL, val)
    }

    /// Encodes `WIN_SET_SIZE` (`0x0224`).
    pub fn set_size(pb: &mut PushBuf<'_>, width: u16, height: u16) -> Result<(), PushBufError> {
        pb.push_one(WIN_SET_SIZE, pack_xy16(width, height))
    }

    /// Encodes `WIN_SET_CROPPED_SIZE_IN` (`0x0298`).
    pub fn set_cropped_size_in(
        pb: &mut PushBuf<'_>,
        width: u16,
        height: u16,
    ) -> Result<(), PushBufError> {
        pb.push_one(WIN_SET_CROPPED_SIZE_IN, pack_xy15(width, height))
    }

    /// Encodes `WIN_SET_SIZE_OUT` (`0x02a4`).
    pub fn set_size_out(pb: &mut PushBuf<'_>, width: u16, height: u16) -> Result<(), PushBufError> {
        pb.push_one(WIN_SET_SIZE_OUT, pack_xy15(width, height))
    }

    /// Encodes `WIN_SET_STORAGE` (`0x0228`).
    pub fn set_storage(
        pb: &mut PushBuf<'_>,
        family: ArchFamily,
        block_linear: bool,
        log2_gobs_per_block_y: u8,
    ) -> Result<(), PushBufError> {
        pb.push_one(
            WIN_SET_STORAGE,
            pack_win_storage(family, block_linear, log2_gobs_per_block_y),
        )
    }

    /// Encodes `WIN_SET_PARAMS` (`0x022c`).
    pub fn set_params(
        pb: &mut PushBuf<'_>,
        hw_format: u8,
        clamp_limited_range: bool,
    ) -> Result<(), PushBufError> {
        let mut val = hw_format as u32;
        if clamp_limited_range {
            val |= WIN_PARAMS_CLAMP_LIMITED_RANGE;
        }
        pb.push_one(WIN_SET_PARAMS, val)
    }

    /// Encodes `WIN_SET_PLANAR_STORAGE_0` (`0x0230`).
    pub fn set_planar_storage_0(
        pb: &mut PushBuf<'_>,
        block_linear: bool,
        pitch_bytes_or_blocks: u32,
    ) -> Result<(), PushBufError> {
        pb.push_one(
            WIN_SET_PLANAR_STORAGE_0,
            pack_win_planar_storage(block_linear, pitch_bytes_or_blocks),
        )
    }

    /// Encodes plane 0 ISO surface address:
    /// - Volta–Ada (`C3`–`C7`): `WIN_SET_CTX_DMA_ISO_0` (`0x0240`) + `WIN_SET_OFFSET_ISO_0` (`0x0260`, `addr >> 8`)
    /// - Blackwell (`C9`+): `WIN_SET_SURFACE_ADDR_HI_ISO_0` (`0x0658`) + `WIN_SET_SURFACE_ADDR_LO_ISO_0` (`0x0670`)
    pub fn set_iso_surface_addr_0(
        pb: &mut PushBuf<'_>,
        family: ArchFamily,
        ctx_dma: u32,
        addr: u64,
        block_linear: bool,
        aperture: u32,
    ) -> Result<(), PushBufError> {
        if is_blackwell_disp(family) {
            let (hi, lo) = pack_c9_surface_addr(addr, block_linear, aperture);
            pb.push_one(WIN_SET_SURFACE_ADDR_HI_ISO_0, hi)?;
            pb.push_one(WIN_SET_SURFACE_ADDR_LO_ISO_0, lo)
        } else {
            pb.push_one(WIN_SET_CTX_DMA_ISO_0, ctx_dma)?;
            pb.push_one(WIN_SET_OFFSET_ISO_0, (addr >> 8) as u32)
        }
    }

    /// Encodes `WIN_UPDATE` (`0x0200`).
    pub fn update(pb: &mut PushBuf<'_>, flags: u32) -> Result<(), PushBufError> {
        pb.push_one(WIN_UPDATE, flags)
    }
}

/// High-level Window channel page-flip encoder.
///
/// Validates and translates `flip.drm_fourcc` for `family`, then emits
/// `WIN_SET_CONTROL`, `WIN_SET_SIZE`, `WIN_SET_CROPPED_SIZE_IN`, `WIN_SET_SIZE_OUT`,
/// `WIN_SET_STORAGE`, `WIN_SET_PARAMS`, `WIN_SET_PLANAR_STORAGE_0`, the
/// architecture-appropriate ISO surface address methods (`C3`–`C7` vs Blackwell `C9`+),
/// and `WIN_UPDATE` (`0x0200`).
pub fn encode_window_flip(
    pb: &mut PushBuf<'_>,
    family: ArchFamily,
    flip: &WindowFlip,
) -> Result<(), PushBufError> {
    let hw_format = drm_fourcc_to_nvdisp_format(flip.drm_fourcc, is_c5_plus(family))
        .ok_or(PushBufError::UnsupportedFormat)?;

    WindowEncoder::set_control(pb, flip.control)?;
    WindowEncoder::set_size(pb, flip.width, flip.height)?;
    WindowEncoder::set_cropped_size_in(pb, flip.cropped_w, flip.cropped_h)?;
    WindowEncoder::set_size_out(pb, flip.out_w, flip.out_h)?;
    WindowEncoder::set_storage(pb, family, flip.block_linear, flip.log2_gobs_per_block_y)?;
    WindowEncoder::set_params(pb, hw_format, flip.clamp_limited_range)?;
    WindowEncoder::set_planar_storage_0(pb, flip.block_linear, flip.pitch_bytes_or_blocks)?;
    WindowEncoder::set_iso_surface_addr_0(
        pb,
        family,
        flip.ctx_dma_iso,
        flip.surface_addr,
        flip.block_linear,
        flip.aperture,
    )?;
    WindowEncoder::update(pb, flip.update_flags)
}

// ============================================================================
// WindowImm (`0xc37b..0xcc7b`) DMA pushbuffer helpers
// ============================================================================

/// WindowImm DMA channel commit method (`NVC37B_UPDATE`, `UpdateWindowIMM`).
pub const WIN_IMM_UPDATE: u32 = 0x0200;
/// WindowImm DMA channel output point (`NVC37B_SET_POINT_OUT`, `nvEvoSetImmPointOutC3`).
pub const WIN_IMM_SET_POINT_OUT: u32 = 0x0208;

/// Encodes a WindowImm (`0xc37b..0xcc7b`) immediate position update + commit into `pb`,
/// matching `nvEvoSetImmPointOutC3` (`0x40208`) and `UpdateWindowIMM` (`0x40200`).
pub fn encode_window_imm_point_out(
    pb: &mut PushBuf<'_>,
    x: i16,
    y: i16,
    update_flags: u32,
) -> Result<(), PushBufError> {
    pb.push_one(WIN_IMM_SET_POINT_OUT, pack_point_i16(x, y))?;
    pb.push_one(WIN_IMM_UPDATE, update_flags)
}

// ============================================================================
// CursorImm (`0xc37a..0xcc7a`) PIO BAR0 register helpers
// ============================================================================

/// CursorImm PIO `FREE` register offset within the channel's 4 KiB BAR0 user area
/// (`WaitForFreeSpace`: polls `[base + 0x008] != 0`).
pub const CURSOR_PIO_FREE: u32 = 0x0008;
/// CursorImm PIO `UPDATE` register offset (`MoveCursorC3`: writes `0` to `[base + 0x200]`).
pub const CURSOR_PIO_UPDATE: u32 = 0x0200;
/// CursorImm PIO `SET_CURSOR_HOT_SPOT_POINT_OUT` register offset (`MoveCursorC3`: `[base + 0x208]`).
pub const CURSOR_PIO_SET_HOT_SPOT_POINT_OUT: u32 = 0x0208;

/// Ready check for CursorImm PIO `FREE` register (`WaitForFreeSpace`: non-zero means ready).
pub const fn cursor_pio_is_ready(free_reg_val: u32) -> bool {
    free_reg_val != 0
}

/// Pair of BAR0 PIO register writes emitted by `MoveCursorC3` to move a hardware cursor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CursorPioMove {
    /// Register offset for `SET_CURSOR_HOT_SPOT_POINT_OUT` (`+0x208`).
    pub point_out_off: u32,
    /// Packed `((y as u16) << 16) | (x as u16)` coordinate word.
    pub point_out_val: u32,
    /// Register offset for `UPDATE` (`+0x200`).
    pub update_off: u32,
    /// Update value (`0`).
    pub update_val: u32,
}

/// Encodes a CursorImm PIO cursor move matching `MoveCursorC3` bit-for-bit:
/// wait `FREE (+0x008) != 0` -> write `((y << 16) | (x & 0xffff))` to `+0x208`
/// -> wait `FREE (+0x008) != 0` -> write `0` to `+0x200`.
pub const fn encode_cursor_pio_move(x: i16, y: i16) -> CursorPioMove {
    CursorPioMove {
        point_out_off: CURSOR_PIO_SET_HOT_SPOT_POINT_OUT,
        point_out_val: pack_point_i16(x, y),
        update_off: CURSOR_PIO_UPDATE,
        update_val: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pushbuffer_framing_opcodes_and_ring_wrap() {
        // Exact REA framing words:
        assert_eq!(inc_method_hdr(0x0200, 1), 0x0004_0200);
        assert_eq!(inc_method_hdr(0x0208, 1), 0x0004_0208);
        assert_eq!(inc_method_hdr(0x0348, 2), 0x0008_0348);
        assert_eq!(inc_method_hdr(0x2064, 1), 0x0004_2064);
        assert_eq!(inc_method_hdr(0x2864, 1), 0x0004_2864);
        assert_eq!(inc_method_hdr(0x0200, 0x3ff), 0x0ffc_0200);
        // Masks lower 2 bits and count > 10 bits:
        assert_eq!(inc_method_hdr(0x0203, 0x401), 0x0004_0200);

        assert_eq!(jump_word(0), 0x2000_0000);
        assert_eq!(jump_word(0x100), 0x2000_0100);
        assert_eq!(jump_word(0x103), 0x2000_0100);

        assert_eq!(subdevice_mask_word(0x1), 0x6000_0001);
        assert_eq!(subdevice_mask_word(0xfff), 0x6000_0fff);
        assert_eq!(subdevice_mask_word(0xffff), 0x6000_0fff);

        assert_eq!(RING_BYTES, 0x1000);
        assert_eq!(PUT_OFFSET_LIMIT, RING_BYTES - MAX_WINDOW_FLIP_BYTES - 4);

        let mut words = [0u32; 8];
        let mut pb = PushBuf::new(&mut words);
        assert_eq!(pb.byte_offset(), 0);
        pb.push_subdevice_mask(0x1).unwrap();
        pb.push_inc(0x0348, &[0x1111_2222, 0x3333_4444]).unwrap();
        pb.push_one(CORE_UPDATE, 0).unwrap();
        assert_eq!(pb.dword_offset(), 6);
        assert_eq!(pb.byte_offset(), 24);
        assert_eq!(
            pb.written(),
            &[
                0x6000_0001,
                0x0008_0348,
                0x1111_2222,
                0x3333_4444,
                0x0004_0200,
                0x0000_0000,
            ]
        );

        // Misaligned / invalid count / full checks:
        assert_eq!(pb.push_one(0x0202, 0), Err(PushBufError::MisalignedMethod));
        assert_eq!(pb.push_inc(0x0200, &[]), Err(PushBufError::InvalidCount));
        pb.push_one(CORE_UPDATE, 1).unwrap();
        assert_eq!(pb.remaining_dwords(), 0);
        assert_eq!(pb.push_word(0), Err(PushBufError::Full));

        // Ring wrap resets cursor to 0 after writing JUMP(0):
        let mut ring = [0u32; 1024];
        let mut rpb = PushBuf::new_at(&mut ring, (PUT_OFFSET_LIMIT / 4) as usize);
        assert!(rpb.needs_wrap());
        rpb.wrap_to_start().unwrap();
        assert_eq!(rpb.byte_offset(), 0);
        assert_eq!(ring[(PUT_OFFSET_LIMIT / 4) as usize], 0x2000_0000);
    }

    #[test]
    fn core_modeset_volta_turing_vs_blackwell_c9_stride_and_pclk() {
        let mode = CoreHeadModeset {
            head: 1,
            sor: 2,
            sor_protocol: SOR_PROTOCOL_DP_A,
            display_id: 0x0000_0004,
            window: Some(2),
            window_format_usage_bounds: 0xffff_ffff,
            window_usage_bounds: WIN_USAGE_BOUNDS_DEFAULT,
            h_total: 4400,
            v_total: 2250,
            h_sync_end: 88,
            v_sync_end: 10,
            h_blank_end: 384,
            v_blank_end: 82,
            h_blank_start: 4224,
            v_blank_start: 2242,
            pclk_khz: 594_000, // 594 MHz
            viewport_in_x: 0,
            viewport_in_y: 0,
            viewport_in_w: 3840,
            viewport_in_h: 2160,
            viewport_out_w: 3840,
            viewport_out_h: 2160,
            viewport_out_adjust_x: 0,
            viewport_out_adjust_y: 0,
            output_scaler: OUTPUT_SCALER_TAPS_2,
            control_or: HEAD_CONTROL_OR_8BPC_RGB,
            head_control: 0,
            interlaced: false,
            interlock_flags: 0,
            window_interlock_flags: 0,
            update_flags: 0x1,
        };

        // 1. Turing (C5): head 1 base = 0x2000 + 1 * 0x400 = 0x2400
        assert_eq!(head_base(false, 1), 0x2400);
        let mut c5_buf = [0u32; 64];
        let mut c5_pb = PushBuf::new(&mut c5_buf);
        encode_core_modeset(&mut c5_pb, ArchFamily::Turing, &mode).unwrap();
        let c5_expected: &[u32] = &[
            // SOR 2: 0x300 + 2 * 0x20 = 0x340, protocol DP_A (0x8 << 8) | head1 mask (0x2) = 0x802
            inc_method_hdr(0x0340, 1),
            0x0000_0802,
            // Window 2 ownership & usage bounds: 0x1000 + 2 * 0x80 = 0x1100
            inc_method_hdr(0x1100, 1),
            0x0000_0001,
            inc_method_hdr(0x1104, 1),
            0xffff_ffff,
            inc_method_hdr(0x1110, 1),
            0x0012_0000,
            // Head 1 (0x2400): DISPLAY_ID_0, CONTROL_OR, CONTROL
            inc_method_hdr(0x2420, 1),
            0x0000_0004,
            inc_method_hdr(0x2404, 1),
            0x0000_0041,
            inc_method_hdr(0x2408, 1),
            0x0000_0000,
            // Raster timings
            inc_method_hdr(0x2464, 1),
            (2250u32 << 16) | 4400u32,
            inc_method_hdr(0x2468, 1),
            (10u32 << 16) | 88u32,
            inc_method_hdr(0x246c, 1),
            (82u32 << 16) | 384u32,
            inc_method_hdr(0x2470, 1),
            (2242u32 << 16) | 4224u32,
            inc_method_hdr(0x2474, 1),
            0,
            // Pixel clock (594_000_000 Hz)
            inc_method_hdr(0x240c, 1),
            594_000_000,
            inc_method_hdr(0x241c, 1),
            0,
            inc_method_hdr(0x2428, 1),
            594_000_000,
            // Output scaler & viewports
            inc_method_hdr(0x2414, 1),
            0x0000_0011,
            inc_method_hdr(0x2448, 1),
            0,
            inc_method_hdr(0x244c, 1),
            (2160u32 << 16) | 3840u32,
            inc_method_hdr(0x2458, 1),
            (2160u32 << 16) | 3840u32,
            inc_method_hdr(0x245c, 1),
            0,
            // Core UPDATE
            inc_method_hdr(0x0200, 1),
            0x0000_0001,
        ];
        assert_eq!(c5_pb.written(), c5_expected);

        // 2. Blackwell C9: head 1 base = 0x2000 + 1 * 0x800 = 0x2800 + high pixel clock > 2^31 Hz!
        assert_eq!(head_base(true, 1), 0x2800);
        let mut bw_mode = mode;
        bw_mode.pclk_khz = 2_400_000; // 2.4 GHz > 2^31 Hz -> tests HI bit split!
        let (exp_lo, exp_hi) = split_pclk_hz(2_400_000_000u64);
        assert_eq!(exp_hi, 1);
        assert_eq!(exp_lo, (2_400_000_000u64 as u32) & 0x7fff_ffff);

        let mut bw_buf = [0u32; 64];
        let mut bw_pb = PushBuf::new(&mut bw_buf);
        encode_core_modeset(&mut bw_pb, ArchFamily::Blackwell1, &bw_mode).unwrap();
        // Verify head 1 base 0x2800 and Blackwell C9 PIXEL_CLOCK_FREQ_HI (+0x28c0) / MAX_HI (+0x28c4):
        let w = bw_pb.written();
        assert!(w.windows(2).any(|p| p == [inc_method_hdr(0x2820, 1), 0x4]));
        assert!(w
            .windows(2)
            .any(|p| p == [inc_method_hdr(0x2864, 1), (2250 << 16) | 4400]));
        assert!(w
            .windows(2)
            .any(|p| p == [inc_method_hdr(0x280c, 1), exp_lo]));
        assert!(w
            .windows(2)
            .any(|p| p == [inc_method_hdr(0x28c0, 1), exp_hi]));
        assert!(w
            .windows(2)
            .any(|p| p == [inc_method_hdr(0x2828, 1), exp_lo]));
        assert!(w
            .windows(2)
            .any(|p| p == [inc_method_hdr(0x28c4, 1), exp_hi]));
        assert_eq!(w[w.len() - 2..], [inc_method_hdr(0x0200, 1), 1]);
    }

    #[test]
    fn drm_fourcc_table_matches_c3_vs_c5_plus() {
        assert_eq!(
            drm_fourcc_to_nvdisp_format(DRM_FORMAT_XRGB8888, false),
            Some(0xe6)
        );
        assert_eq!(
            drm_fourcc_to_nvdisp_format(DRM_FORMAT_XRGB8888, true),
            Some(0xe6)
        );
        assert_eq!(
            drm_fourcc_to_nvdisp_format(DRM_FORMAT_ARGB8888, false),
            Some(0xcf)
        );
        assert_eq!(
            drm_fourcc_to_nvdisp_format(DRM_FORMAT_XBGR8888, true),
            Some(0xf9)
        );
        assert_eq!(
            drm_fourcc_to_nvdisp_format(DRM_FORMAT_ABGR8888, true),
            Some(0xd5)
        );
        assert_eq!(
            drm_fourcc_to_nvdisp_format(DRM_FORMAT_ABGR2101010, false),
            Some(0xd1)
        );
        assert_eq!(
            drm_fourcc_to_nvdisp_format(DRM_FORMAT_ABGR2101010, true),
            Some(0xd1)
        );
        // Key C3 vs C5+ divergence: XBGR2101010 is 0x22 on Volta C3, 0xd1 on Turing+ C5+!
        assert_eq!(
            drm_fourcc_to_nvdisp_format(DRM_FORMAT_XBGR2101010, false),
            Some(0x22)
        );
        assert_eq!(
            drm_fourcc_to_nvdisp_format(DRM_FORMAT_XBGR2101010, true),
            Some(0xd1)
        );
        assert_eq!(
            drm_fourcc_to_nvdisp_format(DRM_FORMAT_ABGR16161616F, true),
            Some(0xca)
        );
        assert_eq!(
            drm_fourcc_to_nvdisp_format(DRM_FORMAT_RGB565, true),
            Some(0xe8)
        );
        assert_eq!(drm_fourcc_to_nvdisp_format(0xdead_beef, true), None);
    }

    #[test]
    fn window_flip_volta_c3_vs_ampere_c6_vs_blackwell_c9() {
        let base_flip = WindowFlip {
            width: 1920,
            height: 1080,
            cropped_w: 1920,
            cropped_h: 1080,
            out_w: 1920,
            out_h: 1080,
            drm_fourcc: DRM_FORMAT_XBGR2101010,
            block_linear: false,
            log2_gobs_per_block_y: 4,
            pitch_bytes_or_blocks: 1920 * 4, // 7680 bytes -> 7680 >> 6 = 120
            ctx_dma_iso: 0xbeef_0001,
            surface_addr: 0x0000_0002_1234_5600,
            aperture: C9_ADDR_LO_APERTURE_VIDMEM,
            clamp_limited_range: false,
            control: 0,
            update_flags: 0x1,
        };

        // 1. Volta C3 pitch: WIN_SET_STORAGE = 0x10, XBGR2101010 = 0x22, CTX_DMA + OFFSET >> 8
        let mut c3_buf = [0u32; 32];
        let mut c3_pb = PushBuf::new(&mut c3_buf);
        encode_window_flip(&mut c3_pb, ArchFamily::Volta, &base_flip).unwrap();
        assert_eq!(
            c3_pb.written(),
            &[
                inc_method_hdr(WIN_SET_CONTROL, 1),
                0,
                inc_method_hdr(WIN_SET_SIZE, 1),
                (1080 << 16) | 1920,
                inc_method_hdr(WIN_SET_CROPPED_SIZE_IN, 1),
                (1080 << 16) | 1920,
                inc_method_hdr(WIN_SET_SIZE_OUT, 1),
                (1080 << 16) | 1920,
                inc_method_hdr(WIN_SET_STORAGE, 1),
                0x10,
                inc_method_hdr(WIN_SET_PARAMS, 1),
                0x22,
                inc_method_hdr(WIN_SET_PLANAR_STORAGE_0, 1),
                120,
                inc_method_hdr(WIN_SET_CTX_DMA_ISO_0, 1),
                0xbeef_0001,
                inc_method_hdr(WIN_SET_OFFSET_ISO_0, 1),
                (0x0000_0002_1234_5600u64 >> 8) as u32,
                inc_method_hdr(WIN_UPDATE, 1),
                0x1,
            ]
        );

        // 2. Ampere C6 pitch: WIN_SET_STORAGE = 0x00, XBGR2101010 = 0xd1, CTX_DMA + OFFSET >> 8
        let mut c6_buf = [0u32; 32];
        let mut c6_pb = PushBuf::new(&mut c6_buf);
        encode_window_flip(&mut c6_pb, ArchFamily::Ampere, &base_flip).unwrap();
        assert!(c6_pb
            .written()
            .windows(2)
            .any(|p| p == [inc_method_hdr(WIN_SET_STORAGE, 1), 0x00]));
        assert!(c6_pb
            .written()
            .windows(2)
            .any(|p| p == [inc_method_hdr(WIN_SET_PARAMS, 1), 0xd1]));

        // 2b. Ampere C6 with clamp_limited_range: emits CLAMP_BEFORE_BLEND (bit 18) without SWAP_UV (bit 19).
        let mut clamp_flip = base_flip;
        clamp_flip.clamp_limited_range = true;
        let mut clamp_buf = [0u32; 32];
        let mut clamp_pb = PushBuf::new(&mut clamp_buf);
        encode_window_flip(&mut clamp_pb, ArchFamily::Ampere, &clamp_flip).unwrap();
        let params_word = clamp_pb
            .written()
            .windows(2)
            .find_map(|p| (p[0] == inc_method_hdr(WIN_SET_PARAMS, 1)).then_some(p[1]))
            .expect("WIN_SET_PARAMS packet");
        assert_eq!(params_word, 0xd1 | WIN_PARAMS_CLAMP_LIMITED_RANGE);
        assert_ne!(params_word & 0x0004_0000, 0);
        assert_eq!(params_word & 0x0008_0000, 0);

        // 3. Blackwell C9 block-linear: WIN_SET_STORAGE = log2_gobs (4), 64-bit ISO HI/LO!
        let mut bw_flip = base_flip;
        bw_flip.drm_fourcc = DRM_FORMAT_XRGB8888;
        bw_flip.block_linear = true;
        bw_flip.log2_gobs_per_block_y = 4;
        bw_flip.pitch_bytes_or_blocks = 30;
        let mut bw_buf = [0u32; 32];
        let mut bw_pb = PushBuf::new(&mut bw_buf);
        encode_window_flip(&mut bw_pb, ArchFamily::Blackwell2, &bw_flip).unwrap();
        // LO = (0x1234_5600 & !0xf) | 2 (BL) | 4 (VIDMEM) | 1 (VALID) = 0x1234_5607
        assert_eq!(
            bw_pb.written(),
            &[
                inc_method_hdr(WIN_SET_CONTROL, 1),
                0,
                inc_method_hdr(WIN_SET_SIZE, 1),
                (1080 << 16) | 1920,
                inc_method_hdr(WIN_SET_CROPPED_SIZE_IN, 1),
                (1080 << 16) | 1920,
                inc_method_hdr(WIN_SET_SIZE_OUT, 1),
                (1080 << 16) | 1920,
                inc_method_hdr(WIN_SET_STORAGE, 1),
                0x04,
                inc_method_hdr(WIN_SET_PARAMS, 1),
                0xe6,
                inc_method_hdr(WIN_SET_PLANAR_STORAGE_0, 1),
                30,
                inc_method_hdr(WIN_SET_SURFACE_ADDR_HI_ISO_0, 1),
                0x0000_0002,
                inc_method_hdr(WIN_SET_SURFACE_ADDR_LO_ISO_0, 1),
                0x1234_5607,
                inc_method_hdr(WIN_UPDATE, 1),
                0x1,
            ]
        );

        // Unsupported format returns Err(UnsupportedFormat)
        let mut bad_flip = base_flip;
        bad_flip.drm_fourcc = 0;
        let mut err_buf = [0u32; 32];
        let mut err_pb = PushBuf::new(&mut err_buf);
        assert_eq!(
            encode_window_flip(&mut err_pb, ArchFamily::Volta, &bad_flip),
            Err(PushBufError::UnsupportedFormat)
        );
    }

    #[test]
    fn core_notifier_and_cursor_image_c3_vs_c9() {
        // C3 notifier & 64x64 cursor on head 0
        let mut buf = [0u32; 32];
        let mut pb = PushBuf::new(&mut buf);
        CoreEncoder::set_notifier(&mut pb, ArchFamily::Volta, 0xaa01, 0, 0, 0x10).unwrap();
        CoreEncoder::set_head_cursor_image(
            &mut pb,
            ArchFamily::Volta,
            0,
            0xcc01,
            0x0001_2300,
            0,
            64,
            true,
        )
        .unwrap();
        assert_eq!(
            pb.written(),
            &[
                inc_method_hdr(CORE_SET_CTX_DMA_NOTIFIER, 1),
                0xaa01,
                inc_method_hdr(CORE_SET_NOTIFIER_CTRL, 1),
                0x10,
                inc_method_hdr(0x2098, 1),
                0,
                inc_method_hdr(0x2088, 1),
                0xcc01,
                inc_method_hdr(0x2090, 1),
                0x0000_0123,
                inc_method_hdr(0x209c, 1),
                0x8000_01cf,
            ]
        );

        // C9 notifier (sysmem coherent -> 0xc | 1 = 0xd) & 256x256 cursor on head 2 (0x2000 + 2*0x800 = 0x3000)
        let mut bw_buf = [0u32; 32];
        let mut bw_pb = PushBuf::new(&mut bw_buf);
        CoreEncoder::set_notifier(
            &mut bw_pb,
            ArchFamily::Blackwell1,
            0,
            0x0000_0005_abcd_ef00,
            C9_ADDR_LO_APERTURE_SYSMEM_COH,
            0x20,
        )
        .unwrap();
        CoreEncoder::set_head_cursor_image(
            &mut bw_pb,
            ArchFamily::Blackwell1,
            2,
            0,
            0x0000_0003_4567_8900,
            C9_ADDR_LO_APERTURE_VIDMEM,
            256,
            true,
        )
        .unwrap();
        assert_eq!(
            bw_pb.written(),
            &[
                inc_method_hdr(CORE_SET_NOTIFIER_ADDR_HI, 1),
                0x0000_0005,
                inc_method_hdr(CORE_SET_NOTIFIER_ADDR_LO, 1),
                0xabcd_ef0d,
                inc_method_hdr(CORE_SET_NOTIFIER_CTRL, 1),
                0x20,
                inc_method_hdr(0x3098, 1),
                0,
                inc_method_hdr(0x3170, 1),
                0x0000_0003,
                inc_method_hdr(0x3178, 1),
                0x4567_8905,
                inc_method_hdr(0x309c, 1),
                0x8000_03cf,
            ]
        );

        assert_eq!(pack_cursor_control(false, 64), Some(0x0000_00cf));
        assert_eq!(pack_cursor_control(true, 48), None);
    }

    #[test]
    fn window_imm_dma_and_cursor_imm_pio_encoding() {
        // WindowImm DMA: negative X (-16 = 0xfff0), Y (120 = 0x0078)
        let mut buf = [0u32; 8];
        let mut pb = PushBuf::new(&mut buf);
        encode_window_imm_point_out(&mut pb, -16, 120, 0x1).unwrap();
        assert_eq!(
            pb.written(),
            &[0x0004_0208, 0x0078_fff0, 0x0004_0200, 0x0000_0001]
        );

        // CursorImm PIO: FREE at +0x008, point out at +0x208, UPDATE (0) at +0x200
        assert!(!cursor_pio_is_ready(0));
        assert!(cursor_pio_is_ready(4));
        let mv = encode_cursor_pio_move(640, -4);
        assert_eq!(mv.point_out_off, 0x0208);
        assert_eq!(mv.point_out_val, 0xfffc_0280);
        assert_eq!(mv.update_off, 0x0200);
        assert_eq!(mv.update_val, 0);
    }

    #[test]
    fn ada_c77d_core_modeset_and_c67e_window_flip_encoding() {
        // Ada (AD102..AD107) uses NvDisplay v4.1 (0xc77d Core, 0xc67e Window):
        // head_stride = 0x400 (non-Blackwell), CTX_DMA + (off >> 8), pitch storage = 0x00,
        // and supports DP_B (0x9) and HDMI_FRL (0xc) SOR protocols.
        assert!(!is_blackwell_disp(ArchFamily::Ada));
        assert!(is_c6_plus(ArchFamily::Ada));
        assert_eq!(head_base(false, 0), 0x2000);
        assert_eq!(head_base(false, 1), 0x2400);
        assert_eq!(head_base(false, 3), 0x2c00);

        let mut core_buf = [0u32; 64];
        let mut core_pb = PushBuf::new(&mut core_buf);
        let mode = CoreHeadModeset {
            head: 1,
            sor: 2,
            sor_protocol: SOR_PROTOCOL_HDMI_FRL,
            display_id: 0x0000_0004,
            window: Some(1),
            window_format_usage_bounds: 0x0003_ffff,
            window_usage_bounds: 0x0012_0000,
            h_total: 4400,
            v_total: 2250,
            h_sync_end: 87,
            v_sync_end: 9,
            h_blank_end: 383,
            v_blank_end: 81,
            h_blank_start: 4223,
            v_blank_start: 2241,
            pclk_khz: 1_188_000,
            viewport_in_x: 0,
            viewport_in_y: 0,
            viewport_in_w: 3840,
            viewport_in_h: 2160,
            viewport_out_w: 3840,
            viewport_out_h: 2160,
            viewport_out_adjust_x: 0,
            viewport_out_adjust_y: 0,
            output_scaler: OUTPUT_SCALER_TAPS_2,
            control_or: 0x0000_0051, // 10 bpc RGB + COMPLETE_RASTER
            head_control: 0,
            interlaced: false,
            interlock_flags: 0,
            window_interlock_flags: 0,
            update_flags: 0,
        };
        encode_core_modeset(&mut core_pb, ArchFamily::Ada, &mode).unwrap();
        let w = core_pb.written();
        // Verify SOR 2 control header (0x300 + 2*0x20 = 0x340) & HDMI_FRL (0xc << 8) | (1 << 1)
        let sor_hdr = inc_method_hdr(0x0340, 1);
        let sor_pos = w.iter().position(|&v| v == sor_hdr).unwrap();
        assert_eq!(w[sor_pos + 1], (SOR_PROTOCOL_HDMI_FRL << 8) | (1 << 1));
        // Verify head 1 CONTROL_OR at 0x2404
        let ctrl_or_hdr = inc_method_hdr(0x2404, 1);
        let ctrl_or_pos = w.iter().position(|&v| v == ctrl_or_hdr).unwrap();
        assert_eq!(w[ctrl_or_pos + 1], 0x0000_0051);

        // Exercise Ada 0xc67e Window flip encoding (pitch storage = 0x00, ContextDma + off >> 8).
        let mut win_buf = [0u32; 32];
        let mut win_pb = PushBuf::new(&mut win_buf);
        let flip = WindowFlip {
            width: 3840,
            height: 2160,
            cropped_w: 3840,
            cropped_h: 2160,
            out_w: 3840,
            out_h: 2160,
            drm_fourcc: DRM_FORMAT_XRGB8888,
            block_linear: false,
            log2_gobs_per_block_y: 4,
            pitch_bytes_or_blocks: 3840 * 4,
            ctx_dma_iso: 0x0003_0042,
            surface_addr: 0x0010_0000,
            aperture: C9_ADDR_LO_APERTURE_VIDMEM,
            clamp_limited_range: false,
            control: 0,
            update_flags: 0,
        };
        encode_window_flip(&mut win_pb, ArchFamily::Ada, &flip).unwrap();
        let wwords = win_pb.written();
        let find_win = |off: u32| -> Option<u32> {
            wwords
                .windows(2)
                .find(|p| p[0] == inc_method_hdr(off, 1))
                .map(|p| p[1])
        };
        assert_eq!(find_win(WIN_SET_STORAGE), Some(0x00));
        assert_eq!(find_win(WIN_SET_CTX_DMA_ISO_0), Some(0x0003_0042));
        assert_eq!(find_win(WIN_SET_OFFSET_ISO_0), Some(0x0010_0000 >> 8));
    }

    #[test]
    fn blackwell_gb202_ca7d_pclk_hi_stride_and_64bit_surface_encoding() {
        // Blackwell GB202 (Blackwell2, 0xca7d Core, 0xca7e Window):
        // head_stride = 0x800, >2.147 GHz pixel clock splits across PCLK_FREQ + PCLK_FREQ_HI,
        // and surfaces use direct 64-bit HI/LO addresses (no CTX_DMA).
        assert!(is_blackwell_disp(ArchFamily::Blackwell2));
        assert!(is_c6_plus(ArchFamily::Blackwell2));
        assert_eq!(head_base(true, 0), 0x2000);
        assert_eq!(head_base(true, 1), 0x2800);
        assert_eq!(head_base(true, 3), 0x3800);

        // 8K@60Hz / 4K@240Hz DP 2.1 UHBR pixel clock: 2,376,000 kHz = 2,376,000,000 Hz (> 2^31).
        let (lo, hi) = split_pclk_hz(2_376_000_000u64);
        assert_eq!(hi, 1);
        assert_eq!(lo, 2_376_000_000u32 & 0x7fff_ffff);

        let mut core_buf = [0u32; 64];
        let mut core_pb = PushBuf::new(&mut core_buf);
        let mode = CoreHeadModeset {
            head: 1,
            sor: 0,
            sor_protocol: SOR_PROTOCOL_DP_A,
            display_id: 0x0000_0001,
            window: Some(1),
            window_format_usage_bounds: 0x0003_ffff,
            window_usage_bounds: 0x0012_0000,
            h_total: 8800,
            v_total: 4500,
            h_sync_end: 175,
            v_sync_end: 19,
            h_blank_end: 767,
            v_blank_end: 161,
            h_blank_start: 8447,
            v_blank_start: 4481,
            pclk_khz: 2_376_000,
            viewport_in_x: 0,
            viewport_in_y: 0,
            viewport_in_w: 7680,
            viewport_in_h: 4320,
            viewport_out_w: 7680,
            viewport_out_h: 4320,
            viewport_out_adjust_x: 0,
            viewport_out_adjust_y: 0,
            output_scaler: OUTPUT_SCALER_TAPS_2,
            control_or: 0x0000_0051,
            head_control: 0,
            interlaced: false,
            interlock_flags: 0,
            window_interlock_flags: 0,
            update_flags: 0,
        };
        encode_core_modeset(&mut core_pb, ArchFamily::Blackwell2, &mode).unwrap();
        let w = core_pb.written();
        // Head 1 base = 0x2800 -> PCLK_FREQ_HI = 0x28c0, PCLK_MAX_HI = 0x28c4
        let hi_hdr = inc_method_hdr(0x28c0, 1);
        let hi_pos = w.iter().position(|&v| v == hi_hdr).unwrap();
        assert_eq!(w[hi_pos + 1], 1);
        let max_hi_hdr = inc_method_hdr(0x28c4, 1);
        let max_hi_pos = w.iter().position(|&v| v == max_hi_hdr).unwrap();
        assert_eq!(w[max_hi_pos + 1], 1);
    }

    #[test]
    fn core_dsc_enable_and_disable_encoding_ada_blackwell_volta() {
        let mut pps = [0u32; 32];
        for (i, slot) in pps.iter_mut().enumerate() {
            *slot = 0x1000_0000u32 | (i as u32);
        }

        // Ada (C77D, head 1 -> base 0x2400): 35 push_one methods = 70 dwords = 280 bytes.
        let mut buf = [0u32; 80];
        let mut pb = PushBuf::new(&mut buf);
        CoreEncoder::set_head_dsc_enable(
            &mut pb,
            ArchFamily::Ada,
            1,
            0x0000_0231,
            0x0000_007d,
            0x007f_1000,
            &pps,
        )
        .unwrap();
        assert_eq!(pb.byte_offset(), MAX_HEAD_DSC_ENABLE_BYTES);
        let w = pb.written();
        assert_eq!(w[0], inc_method_hdr(0x26d4, 1));
        assert_eq!(w[1], 0x0000_0231);
        assert_eq!(w[2], inc_method_hdr(0x26d8, 1));
        assert_eq!(w[3], 0x0000_007d);
        assert_eq!(w[4], inc_method_hdr(0x26e0, 1));
        assert_eq!(w[5], 0x1000_0000);
        assert_eq!(w[66], inc_method_hdr(0x275c, 1));
        assert_eq!(w[67], 0x1000_001f);
        assert_eq!(w[68], inc_method_hdr(0x26dc, 1));
        assert_eq!(w[69], 0x007f_1000);

        // Disable on Ada head 1: HEAD_SET_DSC_CONTROL=0, HEAD_SET_DSC_PPS_CONTROL=0.
        let mut dis_buf = [0u32; 8];
        let mut dis_pb = PushBuf::new(&mut dis_buf);
        CoreEncoder::set_head_dsc_disable(&mut dis_pb, ArchFamily::Ada, 1).unwrap();
        assert_eq!(
            dis_pb.written(),
            &[inc_method_hdr(0x26d4, 1), 0, inc_method_hdr(0x26d8, 1), 0,]
        );

        // Blackwell (C97D+, head 1 -> base 0x2800): PPS_CONTROL = 0xfb.
        let mut bw_buf = [0u32; 80];
        let mut bw_pb = PushBuf::new(&mut bw_buf);
        CoreEncoder::set_head_dsc_enable(
            &mut bw_pb,
            ArchFamily::Blackwell2,
            1,
            0x0000_0231,
            0x0000_00fb,
            0x007f_1000,
            &pps,
        )
        .unwrap();
        let bw = bw_pb.written();
        assert_eq!(bw[0], inc_method_hdr(0x2ad4, 1));
        assert_eq!(bw[2], inc_method_hdr(0x2ad8, 1));
        assert_eq!(bw[3], 0x0000_00fb);
        assert_eq!(bw[68], inc_method_hdr(0x2adc, 1));

        // Volta (C37D): DSC methods do not exist -> strict no-op.
        let mut v_buf = [0u32; 8];
        let mut v_pb = PushBuf::new(&mut v_buf);
        CoreEncoder::set_head_dsc_enable(
            &mut v_pb,
            ArchFamily::Volta,
            0,
            0x0000_00b1,
            0x0000_007d,
            0x007f_1000,
            &pps,
        )
        .unwrap();
        CoreEncoder::set_head_dsc_disable(&mut v_pb, ArchFamily::Volta, 0).unwrap();
        assert!(v_pb.written().is_empty());
    }

    #[test]
    fn pack_win_present_control_matches_c37e_c97e_layout() {
        // Non-tearing vsync flip: BEGIN_MODE=NON_TEARING (0), MIN_PRESENT_INTERVAL=1.
        assert_eq!(pack_win_present_control(false, 1), 0x0000_0001);
        // Non-tearing with interval 0 (collapsed flip): 0.
        assert_eq!(pack_win_present_control(false, 0), 0x0000_0000);
        // Non-tearing masks interval to 4 bits (3:0).
        assert_eq!(pack_win_present_control(false, 0x1f), 0x0000_000f);
        // Tearing / async flip: BEGIN_MODE=IMMEDIATE (1 << 4), MIN_PRESENT_INTERVAL=0.
        assert_eq!(pack_win_present_control(true, 1), 0x0000_0010);
        assert_eq!(pack_win_present_control(true, 0), 0x0000_0010);
    }
}
