//! Maxwell/Pascal EVO (`v02_01` / `v02_05` / `v02_08`) display supervisor/awaken IRQ
//! state machine, Core channel (`NV947D`–`NV987D`) modeset pushbuffer encoder,
//! `NV917A` CursorImm PIO mover, and `NV9571_DISP_SF_USER` HDMI AVI InfoFrame writer.
//!
//! Evidence sources:
//! - `[D]` Static REA of NVIDIA 580.178.04 `nv-kernel.o_binary` (`_nv040092rm`, `_nv040093rm`,
//!   `_nv040098rm`, `_nv040099rm`, `_nv040108rm`).
//! - `[O]` Stock `580.196.07` warm 1920x1080@60 modeset BAR0 mmiotrace on a real GP104
//!   (`10de:1b81`, EVO `v02_08`):
//!   - `NV_PDISP_DSI_RM_INTR_DISPATCH` (`0x610088`: bit 8 = `AWAKEN`, bit 20 = `SV`)
//!   - `NV_PDISP_DSI_RM_INTR_AWAKEN` (`0x61008c`, W1C) & `MSK`/`EN0` (`0x610090`/`0x6100a0`,
//!     indexed by `1 << evo_v0205_channel_num`: `0x1 -> 0x3 -> ... -> 0x3e1ff`)
//!   - `NV_PDISP_DSI_RM_INTR_SV` (`0x6100ac`: `0x1 = SV1`, `0x2 = SV2`, `0x4 = SV3`, W1C)
//!     and `NV_PDISP_SUPERVISOR_MAIN` (`0x6101d0`: `W 0x8000_0000` `RESTART`)
//!   - EVO Core channel ASSY/ARMED method layout (`0x0200 + sor * 0x20`, `0x0400 + head * 0x300`)
//!     verified against Head 3 1920x1080@60 (`2200x1125`, `148.5 MHz` = `0x08d9_ee20`)
//!   - `NV917A` CursorImm PIO Head 3 (`W 0x654084` hot-spot point out, `W 0x654080` update)
//!   - `NV9571_DISP_SF_USER` Head 3 HDMI AVI InfoFrame (`0x690c00..=0x690c18`)

use crate::gpu::bar0_poll::is_pri_fault_word;
use crate::gpu::chip_arch::ArchFamily;
use crate::gpu::display::display_channels::{
    evo_user_area, evo_v0201_channel_num, evo_v0205_channel_num, regs::NV_UDISP_EVO_SFUSER_BASE,
    DispChannelClass, NV_ERR_INVALID_ARGUMENT, NV_ERR_NOT_SUPPORTED,
};
use crate::gpu::display::nvdisp_pushbuf::{
    pack_point_i16, pack_sor_set_control, pack_xy15, PushBuf, PushBufError,
};
use crate::gpu::registers::RegisterIo;
use crate::gpu::stage::GPU_IS_LOST;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// Maximum EVO display heads and SORs on Maxwell/Pascal (`v02_01`–`v02_08`).
pub const EVO_MAX_HEADS: u32 = 4;
pub const EVO_MAX_SORS: u32 = 4;

/// EVO `PDISP` IRQ, supervisor, and `NV9571_DISP_SF_USER` BAR0 register offsets verified
/// against `[O]` GP104 `580.196.07` warm modeset mmiotraces.
pub mod irq_regs {
    /// Top-level EVO display RM interrupt dispatch status (`bit 8 = AWAKEN`, `bit 20 = SV`).
    pub const NV_PDISP_DSI_RM_INTR_DISPATCH: u32 = 0x0061_0088;
    pub const DISPATCH_AWAKEN_BIT: u32 = 1 << 8;
    pub const DISPATCH_SV_BIT: u32 = 1 << 20;

    /// Per-channel awaken interrupt status (W1C), mask, and enable registers.
    pub const NV_PDISP_DSI_RM_INTR_AWAKEN: u32 = 0x0061_008c;
    pub const NV_PDISP_DSI_RM_INTR_MSK_AWAKEN: u32 = 0x0061_0090;
    pub const NV_PDISP_DSI_RM_INTR_EN0_AWAKEN: u32 = 0x0061_00a0;

    /// Supervisor (`SV1`/`SV2`/`SV3`) interrupt status (W1C) and enable registers.
    pub const NV_PDISP_DSI_RM_INTR_SV: u32 = 0x0061_00ac;
    pub const NV_PDISP_DSI_RM_INTR_EN0_SV: u32 = 0x0061_00b0;
    pub const SV_INTR_SV1: u32 = 1 << 0;
    pub const SV_INTR_SV2: u32 = 1 << 1;
    pub const SV_INTR_SV3: u32 = 1 << 2;
    pub const SV_INTR_ALL: u32 = SV_INTR_SV1 | SV_INTR_SV2 | SV_INTR_SV3;

    /// EVO supervisor main control register (`bit 31 = RESTART` trigger to advance SV1->SV2->SV3).
    pub const NV_PDISP_SUPERVISOR_MAIN: u32 = 0x0061_01d0;
    pub const SUPERVISOR_MAIN_RESTART: u32 = 1 << 31;

    /// Per-head stride inside `NV9571_DISP_SF_USER` (`0x69_0000 + head * 0x400`).
    pub const SF_USER_HEAD_STRIDE: u32 = 0x0400;
    pub const SF_HDMI_AVI_INFOFRAME_CTRL: u32 = 0x00;
    pub const SF_HDMI_AVI_INFOFRAME_CTRL_ENABLE: u32 = 1 << 0;
    pub const SF_HDMI_AVI_INFOFRAME_HEADER: u32 = 0x08;
    pub const SF_HDMI_AVI_INFOFRAME_SUBPACK0_LOW: u32 = 0x0c;
    pub const SF_HDMI_AVI_INFOFRAME_SUBPACK0_HIGH: u32 = 0x10;
    pub const SF_HDMI_AVI_INFOFRAME_SUBPACK1_LOW: u32 = 0x14;
    pub const SF_HDMI_AVI_INFOFRAME_SUBPACK1_HIGH: u32 = 0x18;
}

/// EVO Core channel (`NV947D`–`NV987D`) and `NV917A` CursorImm PIO method byte offsets
/// verified against `NVIDIA/open-gpu-doc` `cl987d.h` and `[O]` GP104 `580.196.07` traces.
pub mod methods {
    /// Core channel commit method (`NV987D_UPDATE`).
    pub const EVO_CORE_UPDATE: u32 = 0x0080;
    /// Core channel per-SOR control base (`NV987D_SOR_SET_CONTROL`: `0x0200 + sor * 0x20`).
    pub const EVO_SOR_SET_CONTROL_BASE: u32 = 0x0200;
    pub const EVO_SOR_SET_CONTROL_STRIDE: u32 = 0x0020;

    /// Core channel per-head bank base (`0x0400 + head * 0x0300`).
    pub const EVO_HEAD_BASE: u32 = 0x0400;
    pub const EVO_HEAD_STRIDE: u32 = 0x0300;

    // Per-head relative method byte offsets (added to `evo_head_base(head)`).
    pub const EVO_HEAD_SET_CONTROL_OUTPUT_RESOURCE: u32 = 0x004;
    pub const EVO_HEAD_SET_CONTROL: u32 = 0x008;
    pub const EVO_HEAD_SET_RASTER_SIZE: u32 = 0x014;
    pub const EVO_HEAD_SET_RASTER_SYNC_END: u32 = 0x018;
    pub const EVO_HEAD_SET_RASTER_BLANK_END: u32 = 0x01c;
    pub const EVO_HEAD_SET_RASTER_BLANK_START: u32 = 0x020;
    pub const EVO_HEAD_SET_RASTER_VERT_BLANK2: u32 = 0x024;
    pub const EVO_HEAD_SET_PIXEL_CLOCK_FREQ: u32 = 0x050;
    pub const EVO_HEAD_SET_PIXEL_CLOCK_CFG: u32 = 0x054;
    pub const EVO_HEAD_SET_PIXEL_CLOCK_FREQ_MAX: u32 = 0x058;
    pub const EVO_HEAD_SET_OFFSET_ISO: u32 = 0x060;
    pub const EVO_HEAD_SET_SIZE: u32 = 0x068;
    pub const EVO_HEAD_SET_STORAGE: u32 = 0x06c;
    pub const EVO_HEAD_SET_PARAMS: u32 = 0x070;
    pub const EVO_HEAD_SET_CONTEXT_DMA_ISO: u32 = 0x074;
    pub const EVO_HEAD_SET_VIEWPORT_SIZE_IN: u32 = 0x0b8;
    pub const EVO_HEAD_SET_VIEWPORT_SIZE_OUT: u32 = 0x0c0;
    pub const EVO_HEAD_SET_VIEWPORT_SIZE_OUT_MIN: u32 = 0x0c4;
    pub const EVO_HEAD_SET_VIEWPORT_SIZE_OUT_MAX: u32 = 0x0c8;

    /// Default progressive `HEAD_SET_RASTER_VERT_BLANK2` observed on `[O]` GP104.
    pub const EVO_VERT_BLANK2_PROGRESSIVE: u32 = 0x0000_0001;
    /// Default `HEAD_SET_PARAMS` for 32-bit `A8R8G8B8` (`format = 0xcf << 8`) observed on `[O]` GP104.
    pub const EVO_HEAD_PARAMS_A8R8G8B8: u32 = 0x0000_cf00;

    /// `NV917A` CursorImm PIO register offsets relative to the channel BAR0 user area.
    pub const EVO_CURSOR_UPDATE: u32 = 0x0080;
    pub const EVO_CURSOR_SET_HOT_SPOT_POINT_OUT: u32 = 0x0084;
}

/// Supervisor stage reported by `NV_PDISP_DSI_RM_INTR_SV` (`0x6100ac`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvoSupervisorEvent {
    Sv1,
    Sv2,
    Sv3,
}

impl EvoSupervisorEvent {
    /// Returns the W1C bit mask in `NV_PDISP_DSI_RM_INTR_SV` (`0x6100ac`).
    pub const fn intr_bit(self) -> u32 {
        match self {
            Self::Sv1 => irq_regs::SV_INTR_SV1,
            Self::Sv2 => irq_regs::SV_INTR_SV2,
            Self::Sv3 => irq_regs::SV_INTR_SV3,
        }
    }
}

/// Computes the `NV_PDISP_DSI_RM_INTR_*_AWAKEN` bit mask (`1 << channel_num`) for an EVO
/// display channel.
///
/// Verified against `[O]` GP104 `580.196.07` progressive awaken enable writes:
/// Core=`0x1`, Base 0..3=`0x2..0x10`, Overlay 0..3=`0x20..0x100`,
/// OverlayImm 0..3=`0x2000..0x1_0000`, CursorImm 0..3=`0x2_0000..0x10_0000`.
pub const fn evo_awaken_bit(
    family: ArchFamily,
    class: DispChannelClass,
    instance: u32,
) -> Result<u32, u32> {
    if matches!(class, DispChannelClass::Core) && instance != 0 {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    let ch = match family {
        ArchFamily::Maxwell1 => match evo_v0201_channel_num(class, instance) {
            Ok(n) => n,
            Err(e) => return Err(e),
        },
        ArchFamily::Maxwell2 | ArchFamily::Pascal => match evo_v0205_channel_num(class, instance) {
            Ok(n) => n,
            Err(e) => return Err(e),
        },
        _ => return Err(NV_ERR_NOT_SUPPORTED),
    };
    Ok(1u32 << ch)
}

/// Unmasks and enables the EVO channel-awaken interrupt bit in both
/// `NV_PDISP_DSI_RM_INTR_MSK_AWAKEN` (`0x610090`) and `NV_PDISP_DSI_RM_INTR_EN0_AWAKEN`
/// (`0x6100a0`), validating inputs and reading both registers before writing.
pub fn enable_channel_awaken_irq(
    io: &mut impl RegisterIo,
    family: ArchFamily,
    class: DispChannelClass,
    instance: u32,
) -> Result<u32, NvStatus> {
    let bit = evo_awaken_bit(family, class, instance).map_err(NvStatus)?;
    let msk = io.read32(irq_regs::NV_PDISP_DSI_RM_INTR_MSK_AWAKEN)?;
    let en0 = io.read32(irq_regs::NV_PDISP_DSI_RM_INTR_EN0_AWAKEN)?;
    if is_pri_fault_word(msk) || is_pri_fault_word(en0) {
        return Err(GPU_IS_LOST);
    }
    let next_msk = msk | bit;
    let next_en0 = en0 | bit;
    io.write32(irq_regs::NV_PDISP_DSI_RM_INTR_MSK_AWAKEN, next_msk)?;
    io.write32(irq_regs::NV_PDISP_DSI_RM_INTR_EN0_AWAKEN, next_en0)?;
    Ok(next_en0)
}

/// Reads and W1C-acknowledges any pending EVO channel-awaken interrupt bits in
/// `NV_PDISP_DSI_RM_INTR_AWAKEN` (`0x61008c`).
pub fn ack_awaken_irq(io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
    let pending = io.read32(irq_regs::NV_PDISP_DSI_RM_INTR_AWAKEN)?;
    if is_pri_fault_word(pending) {
        return Err(GPU_IS_LOST);
    }
    if pending != 0 {
        io.write32(irq_regs::NV_PDISP_DSI_RM_INTR_AWAKEN, pending)?;
    }
    Ok(pending)
}

/// Checks `NV_PDISP_DSI_RM_INTR_DISPATCH` (`0x610088`) and `NV_PDISP_DSI_RM_INTR_SV` (`0x6100ac`)
/// for a pending `SV1` / `SV2` / `SV3` supervisor interrupt and W1C-acknowledges only the
/// returned stage.
///
/// Because the hardware interrupt bit is cleared on acknowledgement, the caller must retain
/// the returned [`EvoSupervisorEvent`] for the current device session until
/// [`restart_supervisor`] completes rather than relying on a second poll for recovery.
pub fn poll_and_ack_supervisor(
    io: &mut impl RegisterIo,
) -> Result<Option<EvoSupervisorEvent>, NvStatus> {
    let dispatch = io.read32(irq_regs::NV_PDISP_DSI_RM_INTR_DISPATCH)?;
    if is_pri_fault_word(dispatch) {
        return Err(GPU_IS_LOST);
    }
    if (dispatch & irq_regs::DISPATCH_SV_BIT) == 0 {
        return Ok(None);
    }
    let sv = io.read32(irq_regs::NV_PDISP_DSI_RM_INTR_SV)?;
    if is_pri_fault_word(sv) {
        return Err(GPU_IS_LOST);
    }
    let ev = if (sv & irq_regs::SV_INTR_SV1) != 0 {
        EvoSupervisorEvent::Sv1
    } else if (sv & irq_regs::SV_INTR_SV2) != 0 {
        EvoSupervisorEvent::Sv2
    } else if (sv & irq_regs::SV_INTR_SV3) != 0 {
        EvoSupervisorEvent::Sv3
    } else {
        return Ok(None);
    };
    io.write32(irq_regs::NV_PDISP_DSI_RM_INTR_SV, ev.intr_bit())?;
    Ok(Some(ev))
}

/// Triggers `NV_PDISP_SUPERVISOR_MAIN_RESTART` (`0x8000_0000` at `0x6101d0`) to advance
/// EVO hardware past the serviced supervisor stage (`SV1 -> SV2 -> SV3 -> armed`).
pub fn restart_supervisor(io: &mut impl RegisterIo) -> Result<(), NvStatus> {
    io.write32(
        irq_regs::NV_PDISP_SUPERVISOR_MAIN,
        irq_regs::SUPERVISOR_MAIN_RESTART,
    )
}

/// Returns the EVO Core channel `SOR_SET_CONTROL(sor)` method byte offset (`0x0200 + sor * 0x20`),
/// or `None` when `sor >= 4`.
pub const fn evo_sor_set_control_off(sor: u32) -> Option<u32> {
    if sor < EVO_MAX_SORS {
        Some(methods::EVO_SOR_SET_CONTROL_BASE + sor * methods::EVO_SOR_SET_CONTROL_STRIDE)
    } else {
        None
    }
}

/// Returns the EVO Core channel per-head method bank base (`0x0400 + head * 0x0300`),
/// or `None` when `head >= 4`.
pub const fn evo_head_base(head: u32) -> Option<u32> {
    if head < EVO_MAX_HEADS {
        Some(methods::EVO_HEAD_BASE + head * methods::EVO_HEAD_STRIDE)
    } else {
        None
    }
}

/// Errors returned by [`encode_evo_core_modeset`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EvoEncodeError {
    PushBuf(PushBufError),
    InvalidHead,
    InvalidSor,
    InvalidTiming,
}

impl From<PushBufError> for EvoEncodeError {
    fn from(err: PushBufError) -> Self {
        Self::PushBuf(err)
    }
}

/// Optional primary scanout surface attached via the EVO Core channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvoCoreSurface {
    /// Context DMA handle bound to the EVO Core channel (`HEAD_SET_CONTEXT_DMA_ISO`).
    pub ctx_dma_iso: u32,
    /// 256-byte aligned surface offset (`offset_bytes >> 8`, `HEAD_SET_OFFSET_ISO`).
    pub offset_256b: u32,
    /// Encoded surface `(width, height)` (`HEAD_SET_SIZE`).
    pub width: u16,
    pub height: u16,
    /// `HEAD_SET_STORAGE` word (pitch/block-linear layout).
    pub storage: u32,
    /// `HEAD_SET_PARAMS` word (e.g. [`methods::EVO_HEAD_PARAMS_A8R8G8B8`]).
    pub params: u32,
}

/// Complete single-head EVO Core channel (`NV947D`–`NV987D`) progressive modeset descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvoCoreModeset {
    pub head: u32,
    pub sor: u32,
    /// `SOR_PROTOCOL_*` value from `nvdisp_pushbuf` (e.g. `SOR_PROTOCOL_SINGLE_TMDS_A = 1`).
    pub sor_protocol: u32,
    /// `HEAD_SET_CONTROL_OUTPUT_RESOURCE` value (e.g. `0x0000_0140` on `[O]` GP104).
    pub control_output_resource: u32,
    /// `HEAD_SET_CONTROL` value (e.g. `0x3708_6000` on `[O]` GP104).
    pub head_control: u32,
    /// Raster total width & height (`HEAD_SET_RASTER_SIZE`, 15-bit max).
    pub h_total: u16,
    pub v_total: u16,
    /// Raster sync end X & Y (`HEAD_SET_RASTER_SYNC_END`, `sync - 1`).
    pub h_sync_end: u16,
    pub v_sync_end: u16,
    /// Raster blank end X & Y (`HEAD_SET_RASTER_BLANK_END`, `sync + back_porch - 1`).
    pub h_blank_end: u16,
    pub v_blank_end: u16,
    /// Raster blank start X & Y (`HEAD_SET_RASTER_BLANK_START`, `total - front_porch - 1`).
    pub h_blank_start: u16,
    pub v_blank_start: u16,
    /// Pixel clock in Hz (`HEAD_SET_PIXEL_CLOCK_FREQ` & `FREQ_MAX`, e.g. `148_500_000`).
    pub pixel_clock_hz: u32,
    /// `HEAD_SET_PIXEL_CLOCK_CFG` value (e.g. `0x0020_0000` on `[O]` GP104).
    pub pixel_clock_cfg: u32,
    /// Active input viewport dimensions (`HEAD_SET_VIEWPORT_SIZE_IN`).
    pub viewport_in_w: u16,
    pub viewport_in_h: u16,
    /// Output viewport dimensions (`HEAD_SET_VIEWPORT_SIZE_OUT`, `OUT_MIN`, and `OUT_MAX`).
    pub viewport_out_w: u16,
    pub viewport_out_h: u16,
    /// True for interlaced modes (rejected by progressive encoder).
    pub interlaced: bool,
    /// Optional ISO surface configuration attached to this head.
    pub surface: Option<EvoCoreSurface>,
    /// Payload written to `EVO_CORE_UPDATE` (`0x0080`).
    pub update_flags: u32,
}

impl EvoCoreModeset {
    /// Validates progressive timing monotonicity and 15-bit raster/viewport bounds.
    const fn validate_timing(&self) -> Result<(), EvoEncodeError> {
        if self.interlaced {
            return Err(EvoEncodeError::PushBuf(PushBufError::UnsupportedInterlaced));
        }
        if self.pixel_clock_hz == 0
            || self.h_total == 0
            || self.v_total == 0
            || self.h_total > 0x7fff
            || self.v_total > 0x7fff
            || self.viewport_in_w == 0
            || self.viewport_in_h == 0
            || self.viewport_out_w == 0
            || self.viewport_out_h == 0
            || self.viewport_in_w > 0x7fff
            || self.viewport_in_h > 0x7fff
            || self.viewport_out_w > 0x7fff
            || self.viewport_out_h > 0x7fff
            || self.h_sync_end >= self.h_blank_end
            || self.h_blank_end >= self.h_blank_start
            || self.h_blank_start >= self.h_total
            || self.v_sync_end >= self.v_blank_end
            || self.v_blank_end >= self.v_blank_start
            || self.v_blank_start >= self.v_total
        {
            return Err(EvoEncodeError::InvalidTiming);
        }
        if let Some(surf) = self.surface {
            if surf.width == 0 || surf.height == 0 || surf.width > 0x7fff || surf.height > 0x7fff {
                return Err(EvoEncodeError::InvalidTiming);
            }
        }
        Ok(())
    }
}

/// Atomically encodes a complete progressive single-head EVO Core modeset packet plus
/// `EVO_CORE_UPDATE` (`0x0080`) into `pb`.
///
/// Validates all parameters and checks remaining pushbuffer capacity before emitting any
/// words so failures leave `pb` completely untouched.
pub fn encode_evo_core_modeset(
    pb: &mut PushBuf<'_>,
    m: &EvoCoreModeset,
) -> Result<u32, EvoEncodeError> {
    let head_base = evo_head_base(m.head).ok_or(EvoEncodeError::InvalidHead)?;
    let sor_off = evo_sor_set_control_off(m.sor).ok_or(EvoEncodeError::InvalidSor)?;
    m.validate_timing()?;

    // 16 base single-dword methods + 5 optional surface methods = 21 max (42 dwords).
    let method_count = if m.surface.is_some() { 21 } else { 16 };
    if pb.remaining_dwords() < method_count * 2 {
        return Err(EvoEncodeError::PushBuf(PushBufError::Full));
    }

    let owner_mask = 1u8 << m.head;
    pb.push_one(sor_off, pack_sor_set_control(owner_mask, m.sor_protocol))?;
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_CONTROL_OUTPUT_RESOURCE,
        m.control_output_resource,
    )?;
    pb.push_one(head_base + methods::EVO_HEAD_SET_CONTROL, m.head_control)?;
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_RASTER_SIZE,
        pack_xy15(m.h_total, m.v_total),
    )?;
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_RASTER_SYNC_END,
        pack_xy15(m.h_sync_end, m.v_sync_end),
    )?;
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_RASTER_BLANK_END,
        pack_xy15(m.h_blank_end, m.v_blank_end),
    )?;
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_RASTER_BLANK_START,
        pack_xy15(m.h_blank_start, m.v_blank_start),
    )?;
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_RASTER_VERT_BLANK2,
        methods::EVO_VERT_BLANK2_PROGRESSIVE,
    )?;
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_PIXEL_CLOCK_FREQ,
        m.pixel_clock_hz,
    )?;
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_PIXEL_CLOCK_CFG,
        m.pixel_clock_cfg,
    )?;
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_PIXEL_CLOCK_FREQ_MAX,
        m.pixel_clock_hz,
    )?;
    if let Some(surf) = m.surface {
        pb.push_one(
            head_base + methods::EVO_HEAD_SET_CONTEXT_DMA_ISO,
            surf.ctx_dma_iso,
        )?;
        pb.push_one(
            head_base + methods::EVO_HEAD_SET_OFFSET_ISO,
            surf.offset_256b,
        )?;
        pb.push_one(
            head_base + methods::EVO_HEAD_SET_SIZE,
            pack_xy15(surf.width, surf.height),
        )?;
        pb.push_one(head_base + methods::EVO_HEAD_SET_STORAGE, surf.storage)?;
        pb.push_one(head_base + methods::EVO_HEAD_SET_PARAMS, surf.params)?;
    }
    let vp_out = pack_xy15(m.viewport_out_w, m.viewport_out_h);
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_VIEWPORT_SIZE_IN,
        pack_xy15(m.viewport_in_w, m.viewport_in_h),
    )?;
    pb.push_one(head_base + methods::EVO_HEAD_SET_VIEWPORT_SIZE_OUT, vp_out)?;
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_VIEWPORT_SIZE_OUT_MIN,
        vp_out,
    )?;
    pb.push_one(
        head_base + methods::EVO_HEAD_SET_VIEWPORT_SIZE_OUT_MAX,
        vp_out,
    )?;
    pb.push_one(methods::EVO_CORE_UPDATE, m.update_flags)?;
    Ok(pb.byte_offset())
}

/// Moves the hardware cursor on an EVO `NV917A` CursorImm PIO channel, matching
/// `[O]` GP104 Head 3 (`W 0x654084 = pack_point_i16(x, y)`, `W 0x654080 = 0`).
pub fn move_evo_cursor_pio(
    io: &mut impl RegisterIo,
    family: ArchFamily,
    head: u32,
    x: i16,
    y: i16,
) -> Result<(), NvStatus> {
    let ch = match family {
        ArchFamily::Maxwell1 => {
            evo_v0201_channel_num(DispChannelClass::CursorImm, head).map_err(NvStatus)?
        }
        ArchFamily::Maxwell2 | ArchFamily::Pascal => {
            evo_v0205_channel_num(DispChannelClass::CursorImm, head).map_err(NvStatus)?
        }
        _ => return Err(status::NOT_SUPPORTED),
    };
    let area = evo_user_area(ch);
    io.write32(
        area.offset + methods::EVO_CURSOR_SET_HOT_SPOT_POINT_OUT,
        pack_point_i16(x, y),
    )?;
    io.write32(area.offset + methods::EVO_CURSOR_UPDATE, 0)
}

/// Programs an EVO `NV9571_DISP_SF_USER` HDMI AVI InfoFrame for `head` (`0..4`), matching
/// `cl9571.h` and `[O]` GP104 Head 3 (`0x690c00`: disable -> write `HEADER` (+0x08),
/// `SUBPACK0_LOW` (+0x0c), `SUBPACK0_HIGH` (+0x10) -> zero `SUBPACK1_LOW`/`HIGH` (+0x14/+0x18)
/// -> enable).
pub fn write_evo_hdmi_avi_infoframe(
    io: &mut impl RegisterIo,
    head: u32,
    header: u32,
    subpack0_low: u32,
    subpack0_high: u32,
) -> Result<(), NvStatus> {
    if head >= EVO_MAX_HEADS {
        return Err(status::INVALID_ARGUMENT);
    }
    let base = NV_UDISP_EVO_SFUSER_BASE + head * irq_regs::SF_USER_HEAD_STRIDE;
    let ctrl = io.read32(base + irq_regs::SF_HDMI_AVI_INFOFRAME_CTRL)?;
    if is_pri_fault_word(ctrl) {
        return Err(GPU_IS_LOST);
    }
    io.write32(
        base + irq_regs::SF_HDMI_AVI_INFOFRAME_CTRL,
        ctrl & !irq_regs::SF_HDMI_AVI_INFOFRAME_CTRL_ENABLE,
    )?;
    io.write32(base + irq_regs::SF_HDMI_AVI_INFOFRAME_HEADER, header)?;
    io.write32(
        base + irq_regs::SF_HDMI_AVI_INFOFRAME_SUBPACK0_LOW,
        subpack0_low,
    )?;
    io.write32(
        base + irq_regs::SF_HDMI_AVI_INFOFRAME_SUBPACK0_HIGH,
        subpack0_high,
    )?;
    io.write32(base + irq_regs::SF_HDMI_AVI_INFOFRAME_SUBPACK1_LOW, 0)?;
    io.write32(base + irq_regs::SF_HDMI_AVI_INFOFRAME_SUBPACK1_HIGH, 0)?;
    io.write32(
        base + irq_regs::SF_HDMI_AVI_INFOFRAME_CTRL,
        ctrl | irq_regs::SF_HDMI_AVI_INFOFRAME_CTRL_ENABLE,
    )
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::gpu::display::nvdisp_pushbuf::{inc_method_hdr, SOR_PROTOCOL_SINGLE_TMDS_A};
    use crate::gpu::test_mmio::MockBar0;
    use std::vec;

    #[test]
    fn awaken_irq_bitmasks_replay_live_gp104_allocation_progression() {
        // [O] GP104 580.196.07 progressive 0x610090 / 0x6100a0 writes across channel allocation.
        let mut bar0 = MockBar0::new();
        bar0.set(irq_regs::NV_PDISP_DSI_RM_INTR_MSK_AWAKEN, 0)
            .set(irq_regs::NV_PDISP_DSI_RM_INTR_EN0_AWAKEN, 0);

        let steps = [
            (DispChannelClass::Core, 0, 0x0000_0001u32),
            (DispChannelClass::Base, 0, 0x0000_0003),
            (DispChannelClass::Base, 1, 0x0000_0007),
            (DispChannelClass::Base, 2, 0x0000_000f),
            (DispChannelClass::Base, 3, 0x0000_001f),
            (DispChannelClass::Overlay, 0, 0x0000_003f),
            (DispChannelClass::OverlayImm, 0, 0x0000_203f),
            (DispChannelClass::Overlay, 1, 0x0000_207f),
            (DispChannelClass::OverlayImm, 1, 0x0000_607f),
            (DispChannelClass::Overlay, 2, 0x0000_60ff),
            (DispChannelClass::OverlayImm, 2, 0x0000_e0ff),
            (DispChannelClass::Overlay, 3, 0x0000_e1ff),
            (DispChannelClass::OverlayImm, 3, 0x0001_e1ff),
            (DispChannelClass::CursorImm, 0, 0x0003_e1ff),
        ];
        for (cls, inst, expected_mask) in steps {
            let got = enable_channel_awaken_irq(&mut bar0, ArchFamily::Pascal, cls, inst).unwrap();
            assert_eq!(got, expected_mask);
            bar0.set(irq_regs::NV_PDISP_DSI_RM_INTR_MSK_AWAKEN, got)
                .set(irq_regs::NV_PDISP_DSI_RM_INTR_EN0_AWAKEN, got);
        }

        // Maxwell1 v02_01 uses dense channel numbering for OverlayImm (bit 9) and CursorImm (bit 13).
        assert_eq!(
            evo_awaken_bit(ArchFamily::Maxwell1, DispChannelClass::OverlayImm, 0),
            Ok(1 << 9)
        );
        assert_eq!(
            evo_awaken_bit(ArchFamily::Maxwell1, DispChannelClass::CursorImm, 0),
            Ok(1 << 13)
        );
        // Invalid Core instance or non-EVO family fails closed without MMIO.
        assert_eq!(
            evo_awaken_bit(ArchFamily::Pascal, DispChannelClass::Core, 1),
            Err(NV_ERR_INVALID_ARGUMENT)
        );
        assert_eq!(
            evo_awaken_bit(ArchFamily::Volta, DispChannelClass::Core, 0),
            Err(NV_ERR_NOT_SUPPORTED)
        );

        // Awaken W1C ack (Core=0x1, Base 3=0x10) and PRI fault abort.
        let mut bar0 = MockBar0::new();
        bar0.set(irq_regs::NV_PDISP_DSI_RM_INTR_AWAKEN, 0x10);
        assert_eq!(ack_awaken_irq(&mut bar0), Ok(0x10));
        assert_eq!(
            bar0.writes,
            vec![(irq_regs::NV_PDISP_DSI_RM_INTR_AWAKEN, 0x10)]
        );
        bar0.set(irq_regs::NV_PDISP_DSI_RM_INTR_AWAKEN, 0xbadf_0010);
        assert_eq!(ack_awaken_irq(&mut bar0), Err(GPU_IS_LOST));
    }

    #[test]
    fn supervisor_sv1_sv2_sv3_handshake_replays_live_gp104_sequence() {
        let mut bar0 = MockBar0::new();
        bar0.set(irq_regs::NV_PDISP_DSI_RM_INTR_DISPATCH, 0x0810_0000);
        bar0.push_reads(irq_regs::NV_PDISP_DSI_RM_INTR_SV, &[0x1, 0x2, 0x4]);

        for expected in [
            EvoSupervisorEvent::Sv1,
            EvoSupervisorEvent::Sv2,
            EvoSupervisorEvent::Sv3,
        ] {
            assert_eq!(poll_and_ack_supervisor(&mut bar0), Ok(Some(expected)));
            restart_supervisor(&mut bar0).unwrap();
        }
        assert_eq!(
            bar0.writes,
            vec![
                (irq_regs::NV_PDISP_DSI_RM_INTR_SV, 0x1),
                (irq_regs::NV_PDISP_SUPERVISOR_MAIN, 0x8000_0000),
                (irq_regs::NV_PDISP_DSI_RM_INTR_SV, 0x2),
                (irq_regs::NV_PDISP_SUPERVISOR_MAIN, 0x8000_0000),
                (irq_regs::NV_PDISP_DSI_RM_INTR_SV, 0x4),
                (irq_regs::NV_PDISP_SUPERVISOR_MAIN, 0x8000_0000),
            ]
        );

        // No SV bit in DISPATCH skips reading RM_INTR_SV; PRI fault returns GPU_IS_LOST.
        let mut bar0 = MockBar0::new();
        bar0.set(irq_regs::NV_PDISP_DSI_RM_INTR_DISPATCH, 0x0800_0000);
        assert_eq!(poll_and_ack_supervisor(&mut bar0), Ok(None));
        assert!(bar0.writes.is_empty());

        bar0.set(irq_regs::NV_PDISP_DSI_RM_INTR_DISPATCH, u32::MAX);
        assert_eq!(poll_and_ack_supervisor(&mut bar0), Err(GPU_IS_LOST));
    }

    #[test]
    fn evo_core_modeset_matches_live_gp104_head3_1080p60_and_is_atomic_on_error() {
        // [O] Zotac GTX 1070 warm modeset Head 3 (0x0d00) on SOR0 (0x0200): 1920x1080@60.
        let modeset = EvoCoreModeset {
            head: 3,
            sor: 0,
            sor_protocol: SOR_PROTOCOL_SINGLE_TMDS_A,
            control_output_resource: 0x0000_0140,
            head_control: 0x3708_6000,
            h_total: 2200,
            v_total: 1125,
            h_sync_end: 43,
            v_sync_end: 4,
            h_blank_end: 191,
            v_blank_end: 40,
            h_blank_start: 2111,
            v_blank_start: 1120,
            pixel_clock_hz: 148_500_000,
            pixel_clock_cfg: 0x0020_0000,
            viewport_in_w: 1920,
            viewport_in_h: 1080,
            viewport_out_w: 1920,
            viewport_out_h: 1080,
            interlaced: false,
            surface: Some(EvoCoreSurface {
                ctx_dma_iso: 0xfeed_0001,
                offset_256b: 0x0004_0000,
                width: 1920,
                height: 1080,
                storage: 0x0000_1e00,
                params: methods::EVO_HEAD_PARAMS_A8R8G8B8,
            }),
            update_flags: 0,
        };
        assert_eq!(evo_sor_set_control_off(0), Some(0x0200));
        assert_eq!(evo_sor_set_control_off(1), Some(0x0220));
        assert_eq!(evo_sor_set_control_off(2), Some(0x0240));
        assert_eq!(evo_sor_set_control_off(3), Some(0x0260));
        assert_eq!(evo_sor_set_control_off(4), None);

        let mut storage = [0u32; 64];
        let mut pb = PushBuf::new(&mut storage);
        let put = encode_evo_core_modeset(&mut pb, &modeset).unwrap();
        assert_eq!(put, 42 * 4);
        let w = pb.written();
        assert_eq!(w[0..2], [inc_method_hdr(0x0200, 1), 0x0000_0108]);
        assert_eq!(w[2..4], [inc_method_hdr(0x0d04, 1), 0x0000_0140]);
        assert_eq!(w[4..6], [inc_method_hdr(0x0d08, 1), 0x3708_6000]);
        assert_eq!(w[6..8], [inc_method_hdr(0x0d14, 1), 0x0465_0898]);
        assert_eq!(w[8..10], [inc_method_hdr(0x0d18, 1), 0x0004_002b]);
        assert_eq!(w[10..12], [inc_method_hdr(0x0d1c, 1), 0x0028_00bf]);
        assert_eq!(w[12..14], [inc_method_hdr(0x0d20, 1), 0x0460_083f]);
        assert_eq!(w[14..16], [inc_method_hdr(0x0d24, 1), 0x0000_0001]);
        assert_eq!(w[16..18], [inc_method_hdr(0x0d50, 1), 0x08d9_ee20]);
        assert_eq!(w[18..20], [inc_method_hdr(0x0d54, 1), 0x0020_0000]);
        assert_eq!(w[20..22], [inc_method_hdr(0x0d58, 1), 0x08d9_ee20]);
        assert_eq!(w[22..24], [inc_method_hdr(0x0d74, 1), 0xfeed_0001]);
        assert_eq!(w[24..26], [inc_method_hdr(0x0d60, 1), 0x0004_0000]);
        assert_eq!(w[26..28], [inc_method_hdr(0x0d68, 1), 0x0438_0780]);
        assert_eq!(w[28..30], [inc_method_hdr(0x0d6c, 1), 0x0000_1e00]);
        assert_eq!(w[30..32], [inc_method_hdr(0x0d70, 1), 0x0000_cf00]);
        assert_eq!(w[32..34], [inc_method_hdr(0x0db8, 1), 0x0438_0780]);
        assert_eq!(w[34..36], [inc_method_hdr(0x0dc0, 1), 0x0438_0780]);
        assert_eq!(w[36..38], [inc_method_hdr(0x0dc4, 1), 0x0438_0780]);
        assert_eq!(w[38..40], [inc_method_hdr(0x0dc8, 1), 0x0438_0780]);
        assert_eq!(w[40..42], [inc_method_hdr(0x0080, 1), 0x0000_0000]);

        // Undersized buffer fails atomically without writing any dwords.
        let mut tiny = [0xaaaa_aaaau32; 41];
        let mut pb_tiny = PushBuf::new(&mut tiny);
        assert_eq!(
            encode_evo_core_modeset(&mut pb_tiny, &modeset),
            Err(EvoEncodeError::PushBuf(PushBufError::Full))
        );
        assert_eq!(pb_tiny.dword_offset(), 0);
        assert_eq!(tiny[0], 0xaaaa_aaaa);

        // Invalid head/SOR/interlaced/non-monotonic timing fail cleanly.
        let mut bad_head = modeset;
        bad_head.head = 4;
        assert_eq!(
            encode_evo_core_modeset(&mut PushBuf::new(&mut storage), &bad_head),
            Err(EvoEncodeError::InvalidHead)
        );
        let mut bad_sor = modeset;
        bad_sor.sor = 4;
        assert_eq!(
            encode_evo_core_modeset(&mut PushBuf::new(&mut storage), &bad_sor),
            Err(EvoEncodeError::InvalidSor)
        );
        let mut bad_interlaced = modeset;
        bad_interlaced.interlaced = true;
        assert_eq!(
            encode_evo_core_modeset(&mut PushBuf::new(&mut storage), &bad_interlaced),
            Err(EvoEncodeError::PushBuf(PushBufError::UnsupportedInterlaced))
        );
        let mut bad_timing = modeset;
        bad_timing.h_blank_start = bad_timing.h_blank_end;
        assert_eq!(
            encode_evo_core_modeset(&mut PushBuf::new(&mut storage), &bad_timing),
            Err(EvoEncodeError::InvalidTiming)
        );
    }

    #[test]
    fn evo_cursor_pio_and_sf_user_avi_infoframe_replay_live_gp104_head3() {
        // [O] GP104 Head 3 CursorImm PIO: 0x654084 then 0x654080.
        let mut bar0 = MockBar0::new();
        move_evo_cursor_pio(&mut bar0, ArchFamily::Pascal, 3, 640, -12).unwrap();
        assert_eq!(
            bar0.writes,
            vec![
                (0x65_4084, pack_point_i16(640, -12)),
                (0x65_4080, 0x0000_0000),
            ]
        );
        // Maxwell1 v02_01 Head 3 CursorImm sits at 0x650000 instead of 0x654000.
        let mut bar0 = MockBar0::new();
        move_evo_cursor_pio(&mut bar0, ArchFamily::Maxwell1, 3, 10, 20).unwrap();
        assert_eq!(
            bar0.writes,
            vec![
                (0x65_0084, pack_point_i16(10, 20)),
                (0x65_0080, 0x0000_0000),
            ]
        );
        assert_eq!(
            move_evo_cursor_pio(&mut bar0, ArchFamily::Volta, 0, 0, 0),
            Err(status::NOT_SUPPORTED)
        );

        // [O] GP104 Head 3 NV9571_DISP_SF_USER (0x690c00): 1080p60 CEA-861 VIC 16 AVI InfoFrame.
        let mut bar0 = MockBar0::new();
        bar0.set(0x69_0c00, 0x0000_0201);
        write_evo_hdmi_avi_infoframe(&mut bar0, 3, 0x000d_0282, 0x8028_00b7, 0x0000_0010).unwrap();
        assert_eq!(
            bar0.writes,
            vec![
                (0x69_0c00, 0x0000_0200),
                (0x69_0c08, 0x000d_0282),
                (0x69_0c0c, 0x8028_00b7),
                (0x69_0c10, 0x0000_0010),
                (0x69_0c14, 0x0000_0000),
                (0x69_0c18, 0x0000_0000),
                (0x69_0c00, 0x0000_0201),
            ]
        );
        assert_eq!(
            write_evo_hdmi_avi_infoframe(&mut bar0, 4, 0, 0, 0),
            Err(status::INVALID_ARGUMENT)
        );
        bar0.set(0x69_0000, 0xbadf_0201);
        assert_eq!(
            write_evo_hdmi_avi_infoframe(&mut bar0, 0, 0, 0, 0),
            Err(GPU_IS_LOST)
        );
    }
}
