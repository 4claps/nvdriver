//! Display channel catalog, user-area/pushbuffer offsets, capability registers,
//! `NV0073` RM control layouts, IRQ callback dispatch, and `nvidia-drm` DMA-BUF/PRIME/GEM
//! metadata structures for NVIDIA 580.178.04 (Maxwell EVO through Blackwell NvDisplay).
//!
//! Every constant, struct layout, status code, bitmask, and register formula is derived
//! directly via REA of `nv-kernel.o_binary` (580.178.04) and `nvidia-drm-ioctl.h`.

use crate::gpu::chip_arch::ArchFamily;

/// RM status codes used by display channel & `NV0073` control handlers.
pub const NV_OK: u32 = 0x0000;
pub const NV_ERR_INVALID_ARGUMENT: u32 = 0x001f;
pub const NV_ERR_INVALID_CLASS: u32 = 0x0021;
pub const NV_ERR_INVALID_STATE: u32 = 0x0040;
pub const NV_ERR_INVALID_OPERATION: u32 = 0x0053;
pub const NV_ERR_NOT_SUPPORTED: u32 = 0x0056;
/// The display/subdevice lookup the `NV0073` handlers perform before touching
/// their payload (`_nv025608rm+0x3a`, `_nv025509rm+0x46`) fails with this code.
pub const NV_ERR_OBJECT_NOT_FOUND: u32 = 0x0057;
/// A map request whose offset is at or past the end of the mapped object
/// (`NV_ERR_INVALID_BASE`, the first check of the stock `NV_ESC_RM_MAP_MEMORY`
/// range validation, `_nv000661rm` -> `memory::map_range`).
pub const NV_ERR_INVALID_BASE: u32 = 0x0020;
/// A map request whose length is zero or runs past the end of the mapped object
/// (`NV_ERR_INVALID_LIMIT`, the second check of the same range validation).
pub const NV_ERR_INVALID_LIMIT: u32 = 0x002e;
/// No pages were available for a display channel's CPU-mappable region
/// (`NV_ERR_NO_MEMORY`).
pub const NV_ERR_NO_MEMORY: u32 = 0x0051;
pub const NV_ERR_TIMEOUT: u32 = 0x0065;
pub const NV_ERR_GENERIC: u32 = 0xffff;

/// `NV04_DISPLAY_COMMON` (`DispCommon`) RM class ID (all architectures).
pub const NV04_DISPLAY_COMMON: u32 = 0x0073;
/// `NVC372_DISPLAY_SW` software display class (Volta–Blackwell).
pub const NVC372_DISPLAY_SW: u32 = 0xc372;
/// `NVC77F_ANY_CHANNEL` / RG-line channel class (Ampere–Blackwell).
pub const NVC77F_ANY_CHANNEL: u32 = 0xc77f;

/// `NV_PDISP_FE_*` and `NV_PDISP_IHUB_*` BAR0 register offsets verified from
/// `nv-kernel.o_binary` (`_nv025114rm`, `_nv024198rm`, `_nv024303rm`, `_nv023736rm`,
/// `_nv024458rm`, `_nv040140rm`, `_nv040150rm`, `_nv040167rm`, `_nv040151rm`,
/// `_nv051392rm`, `_nv051408rm`, `_nv060382rm`, `_nv038785rm`, `_nv060385rm`).
pub mod regs {
    pub const NV_PDISP_FE_PBCLIENT_CONFIG: u32 = 0x0061_0010;
    pub const NV_PDISP_FE_PBCLIENT_ADDR: u32 = 0x0061_0014;
    pub const NV_PDISP_FE_HW_SYS_CAP: u32 = 0x0061_0018;
    pub const NV_PDISP_FE_SW_SYS_CAP: u32 = 0x0061_0020;
    pub const NV_PDISP_FE_SW_MISC_CAPA: u32 = 0x0061_0024;
    pub const NV_PDISP_FE_MISC_CONFIGA: u32 = 0x0061_0034;
    pub const NV_PDISP_FE_HEAD_CTRL_BASE: u32 = 0x0061_0038;
    pub const NV_PDISP_FE_HEAD_CTRL_STRIDE: u32 = 0x0000_0800;
    pub const NV_PDISP_FE_CAP_REG0: u32 = 0x0061_1848;
    pub const NV_PDISP_FE_CAP_REG1: u32 = 0x0061_1400;
    pub const NV_PDISP_FE_CAP_REG2: u32 = 0x0061_1408;
    pub const NV_PDISP_FE_CAP_REG3: u32 = 0x0061_140c;
    pub const NV_PDISP_FE_CAP_REG4: u32 = 0x0000_9080;
    pub const NV_PDISP_FE_SOR_CLK_MUX: u32 = 0x0061_2000;
    pub const NV_PDISP_FE_MISC_CTRL_61206C: u32 = 0x0061_206c;
    pub const NV_PDISP_RG_RASTER_ACTIVE_BASE: u32 = 0x0061_6340;
    pub const NV_PDISP_RG_RASTER_ACTIVE_STRIDE: u32 = 0x0000_0800;
    /// `NV_PDISP_RG_RASTER_V_EXTEND_HEIGHT_*` & multiplier (`_nv035189rm`), stride `0x800`.
    pub const NV_PDISP_RG_RASTER_V_EXTEND_HEIGHT_BP_BASE: u32 = 0x0061_6360;
    pub const NV_PDISP_RG_RASTER_V_EXTEND_HEIGHT_FP_BASE: u32 = 0x0061_6364;
    pub const NV_PDISP_RG_RASTER_V_EXTEND_MULT_BASE: u32 = 0x0061_63c8;

    /// `NV_PDISP_SF_DP_*` DP-MST stream & link control registers (`_nv057193rm`, `_nv057143rm`), stride `0x800`.
    pub const NV_PDISP_SF_STRIDE: u32 = 0x0000_0800;
    pub const NV_PDISP_SF_DP_STREAM_CTL_TS_BASE: u32 = 0x0061_c118;
    pub const NV_PDISP_SF_DP_STREAM_CTL_SLOTS_BASE: u32 = 0x0061_c120;
    pub const NV_PDISP_SF_DP_LINKCTL_BASE: u32 = 0x0061_c130;
    pub const NV_PDISP_SF_DP_STREAM_CTL_ALLOC_BASE: u32 = 0x0061_c14c;

    /// Per-SOR register bank (`_nv051392rm`, `_nv051408rm`), stride `0x800`.
    pub const NV_PDISP_SOR_STRIDE: u32 = 0x0000_0800;
    pub const NV_PDISP_SOR_CAP_BASE: u32 = 0x0062_0004;
    pub const NV_PDISP_SOR_SEQ_CTL_BASE: u32 = 0x0062_0018;
    pub const NV_PDISP_SOR_PWR_BASE: u32 = 0x0062_002c;
    pub const NV_PDISP_SOR_SET_CONTROL_BASE: u32 = 0x0062_0030;

    /// `NV_PDISP_IHUB_COMMON_CAP*` (`_nv060382rm`, `_nv038785rm`, `_nv060385rm`).
    pub const NV_PDISP_IHUB_COMMON_CAPA: u32 = 0x0062_5000;
    pub const NV_PDISP_IHUB_COMMON_CAPB: u32 = 0x0062_5004;
    pub const NV_PDISP_IHUB_COMMON_CAPC: u32 = 0x0062_5008;
    pub const NV_PDISP_IHUB_COMMON_CAPD: u32 = 0x0062_500c;
    pub const NV_PDISP_IHUB_COMMON_CAPE: u32 = 0x0062_5010;

    /// User-area base addresses (`_nv040102rm`, `_nv040104rm`, `_nv040106rm`, `_nv040108rm`, `_nv040109rm`).
    pub const NV_UDISP_EVO_BASE: u32 = 0x0064_0000;
    pub const NV_UDISP_NVDISP_CORE_BASE: u32 = 0x0068_0000;
    pub const NV_UDISP_NVDISP_CORE_SIZE: u32 = 0x0001_0000;
    pub const NV_UDISP_NVDISP_NONCORE_BASE: u32 = 0x0068_f000;
    /// EVO (`v02_*` Maxwell/Pascal) `DispSfUser` BAR0 base (`_nv040108rm`, `0x690000`).
    pub const NV_UDISP_EVO_SFUSER_BASE: u32 = 0x0069_0000;
    /// NvDisplay (`v03_00+` Volta–Blackwell, incl. Ada `0xc771`) `DispSfUser` BAR0 base (`_nv040109rm`, `0x6f0000`).
    pub const NV_UDISP_NVDISP_SFUSER_BASE: u32 = 0x006f_0000;
    pub const NV_UDISP_BLACKWELL_SFUSER_BASE: u32 = 0x006f_0000;
    pub const NV_UDISP_CHANNEL_STRIDE: u32 = 0x0000_1000;
}

/// Exact `DISPCHNCLASS` enum matching `nv-kernel.o_binary` `_nv040104rm` (`0x6435920`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispChannelClass {
    CursorImm = 0,
    OverlayImm = 1,
    Base = 2,
    Core = 3,
    Overlay = 4,
    WindowImm = 5,
    Window = 6,
    Any = 7,
}

impl DispChannelClass {
    /// Maps an RM display channel class ID (`0x917a..0xcc7e`, `0xc77f`) to `DispChannelClass`
    /// with exact parity to `_nv040104rm` in `nv-kernel.o_binary` (580.178.04).
    pub const fn from_rm_class(rm_class: u32) -> Result<Self, u32> {
        match rm_class {
            0x917a | 0xc37a | 0xc57a | 0xc67a | 0xc97a | 0xca7a | 0xcb7a | 0xcc7a => {
                Ok(Self::CursorImm)
            }
            0x917b => Ok(Self::OverlayImm),
            0x927c => Ok(Self::Base),
            0x947d | 0x957d | 0x977d | 0x987d | 0xc37d | 0xc57d | 0xc67d | 0xc77d | 0xc97d
            | 0xca7d | 0xcb7d | 0xcc7d => Ok(Self::Core),
            0x917e => Ok(Self::Overlay),
            0xc37b | 0xc57b | 0xc67b | 0xc97b | 0xca7b | 0xcb7b | 0xcc7b => Ok(Self::WindowImm),
            0xc37e | 0xc57e | 0xc67e | 0xc97e | 0xca7e | 0xcb7e | 0xcc7e => Ok(Self::Window),
            0xc77f => Ok(Self::Any),
            _ => Err(NV_ERR_INVALID_ARGUMENT),
        }
    }

    /// True if this channel class uses a DMA pushbuffer (`is_dma != 0` in `_nv025217rm`).
    /// Matches `nvRMAllocateWindowChannels+0xc6..0x114` which allocates both `Window`
    /// and `WindowImm` via `RmAllocEvoChannel` 40-byte DMA; only `CursorImm` (and legacy
    /// EVO `OverlayImm`) are PIO.
    pub const fn is_dma(self) -> bool {
        matches!(
            self,
            Self::Core | Self::Base | Self::Overlay | Self::Window | Self::WindowImm
        )
    }
}

/// Computes the EVO v02_01 (Maxwell1) channel number, matching `_nv040092rm` bit-for-bit.
/// Returns `Err(NV_ERR_GENERIC)` (`0xffff`) on invalid class/instance.
pub const fn evo_v0201_channel_num(class: DispChannelClass, instance: u32) -> Result<u32, u32> {
    match class {
        DispChannelClass::Core => Ok(0),
        DispChannelClass::Base if instance < 4 => Ok(instance + 1),
        DispChannelClass::Overlay if instance < 4 => Ok(instance + 5),
        DispChannelClass::OverlayImm if instance < 4 => Ok(instance + 9),
        DispChannelClass::CursorImm if instance < 4 => Ok(instance + 13),
        _ => Err(NV_ERR_GENERIC),
    }
}

/// Computes the EVO v02_05 (Maxwell2 / Pascal) channel number, matching `_nv040093rm` bit-for-bit.
/// Returns `Err(NV_ERR_INVALID_ARGUMENT)` (`0x1f`) on invalid class/instance.
pub const fn evo_v0205_channel_num(class: DispChannelClass, instance: u32) -> Result<u32, u32> {
    match class {
        DispChannelClass::Core => Ok(0),
        DispChannelClass::Base if instance < 4 => Ok(instance + 1),
        DispChannelClass::Overlay if instance < 4 => Ok(instance + 5),
        DispChannelClass::OverlayImm if instance < 4 => Ok(instance + 0x0d),
        DispChannelClass::CursorImm if instance < 4 => Ok(instance + 0x11),
        _ => Err(NV_ERR_INVALID_ARGUMENT),
    }
}

/// Computes the NvDisplay v03_00+ (Volta–Blackwell) channel number, matching `_nv040094rm` bit-for-bit.
pub const fn nvdisp_v0300_channel_num(
    class: DispChannelClass,
    instance: u32,
    head_mask: u32,
    window_mask: u32,
) -> Result<u32, u32> {
    match class {
        DispChannelClass::Core => Ok(0),
        DispChannelClass::Window => {
            if instance >= 32 {
                Err(NV_ERR_INVALID_ARGUMENT)
            } else if ((window_mask >> instance) & 1) == 0 {
                Err(NV_ERR_NOT_SUPPORTED)
            } else {
                Ok(instance + 1)
            }
        }
        DispChannelClass::WindowImm => {
            if instance >= 32 {
                Err(NV_ERR_INVALID_ARGUMENT)
            } else if ((window_mask >> instance) & 1) == 0 {
                Err(NV_ERR_NOT_SUPPORTED)
            } else {
                Ok(instance + 0x21)
            }
        }
        DispChannelClass::CursorImm => {
            if instance >= 8 {
                Err(NV_ERR_INVALID_ARGUMENT)
            } else if ((head_mask >> instance) & 1) == 0 {
                Err(NV_ERR_NOT_SUPPORTED)
            } else {
                Ok(instance + 0x49)
            }
        }
        DispChannelClass::Any => Ok(0x7f),
        DispChannelClass::OverlayImm | DispChannelClass::Base | DispChannelClass::Overlay => {
            Err(NV_ERR_INVALID_CLASS)
        }
    }
}

/// User-area (pushbuffer / DMA-control) BAR0 offset and mapping size for a display channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DispUserArea {
    pub offset: u32,
    pub size: u32,
}

/// Computes EVO channel user-area offset & size (`_nv040098rm` / `_nv040099rm`):
/// `(channel_num + 0x640) * 0x1000`, size `0x1000`.
pub const fn evo_user_area(channel_num: u32) -> DispUserArea {
    DispUserArea {
        offset: (channel_num + 0x640) * regs::NV_UDISP_CHANNEL_STRIDE,
        size: regs::NV_UDISP_CHANNEL_STRIDE,
    }
}

/// Computes NvDisplay channel user-area offset & size (`_nv040100rm`):
/// - Core (`channel_num == 0`): `offset = 0x680000`, `size = 0x10000`
/// - Non-core (`channel_num > 0`): `offset = (channel_num + 0x68f) * 0x1000`, `size = 0x1000`
pub const fn nvdisp_user_area(class: DispChannelClass, channel_num: u32) -> DispUserArea {
    let offset = if channel_num == 0 {
        regs::NV_UDISP_NVDISP_CORE_BASE
    } else {
        (channel_num + 0x68f) * regs::NV_UDISP_CHANNEL_STRIDE
    };
    let size = match class {
        DispChannelClass::Core => regs::NV_UDISP_NVDISP_CORE_SIZE,
        DispChannelClass::CursorImm | DispChannelClass::WindowImm | DispChannelClass::Window => {
            regs::NV_UDISP_CHANNEL_STRIDE
        }
        _ => 0,
    };
    DispUserArea { offset, size }
}

/// Returns the `DispSfUser` BAR0 register base and size for `family`, matching
/// `_nv005909rm` in 580.196.07 `nv-kernel.o_binary`: EVO (`Maxwell`/`Pascal`, `_nv040108rm`)
/// at `0x690000`, and NvDisplay `v03_00+` (`Volta`–`Blackwell`, incl. Ada `0xc771`, `_nv040109rm`)
/// at `0x6f0000`.
pub const fn disp_sf_user_area(family: ArchFamily) -> DispUserArea {
    let offset = match family {
        ArchFamily::Kepler => {
            // Kepler's class is metadata only.  No local allocation path
            // accepts it yet, so fail closed if this helper is reached.
            return DispUserArea { offset: 0, size: 0 };
        }
        ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal => {
            regs::NV_UDISP_EVO_SFUSER_BASE
        }
        ArchFamily::Volta
        | ArchFamily::Turing
        | ArchFamily::Ampere
        | ArchFamily::Ada
        | ArchFamily::Hopper
        | ArchFamily::Blackwell1
        | ArchFamily::Blackwell2
        | ArchFamily::Rubin => regs::NV_UDISP_NVDISP_SFUSER_BASE,
    };
    DispUserArea {
        offset,
        size: regs::NV_UDISP_CHANNEL_STRIDE,
    }
}

/// Exact per-SOR register offsets returned by `_nv051392rm` (`NV_PDISP_SOR_*`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SorRegOffsets {
    pub set_control: u32,
    pub cap: u32,
    pub pwr: u32,
}

impl SorRegOffsets {
    /// Matches `_nv051392rm` bit-for-bit:
    /// `set_control = sor * 0x800 + 0x620030`,
    /// `cap = sor * 0x800 + 0x620004`,
    /// `pwr = sor * 0x800 + 0x62002c`.
    pub const fn for_sor(sor_index: u32) -> Self {
        let base = sor_index * regs::NV_PDISP_SOR_STRIDE;
        Self {
            set_control: base + regs::NV_PDISP_SOR_SET_CONTROL_BASE,
            cap: base + regs::NV_PDISP_SOR_CAP_BASE,
            pwr: base + regs::NV_PDISP_SOR_PWR_BASE,
        }
    }
}

/// Computes the updated `NV_PDISP_SOR_SEQ_CTL` (`sor * 0x800 + 0x620018`) value
/// matching `_nv051408rm` bit-for-bit:
/// `(cur & 0xf8f8ffff) | ((protocol & 7) << 16) | ((owner & 7) << 24)`.
pub const fn sor_seq_ctl_rmw(current: u32, protocol: u32, owner: u32) -> u32 {
    (current & 0xf8f8_ffff) | ((protocol & 7) << 16) | ((owner & 7) << 24)
}

/// Computes the updated `NV_PDISP_FE_HEAD_CTRL` (`head * 0x800 + 0x610038`) value
/// matching `_nv040167rm` bit-for-bit (`val == 0` -> `0x3ff`, else `val & 0xffffff`).
pub const fn head_ctrl_rmw(current: u32, requested: u32) -> (u32, u32) {
    let prev = current & 0x00ff_ffff;
    let next = if requested == 0 {
        (current & 0xff00_0000) | 0x3ff
    } else {
        (current & 0xff00_0000) | (requested & 0x00ff_ffff)
    };
    (prev, next)
}

/// Unpacks `NV_PDISP_RG_RASTER_ACTIVE` (`head * 0x800 + 0x616340`, `_nv040140rm`)
/// into `(active_x, active_y)` = `(raw & 0xffff, raw >> 16)`.
pub const fn unpack_raster_active(raw: u32) -> (u32, u32) {
    (raw & 0xffff, raw >> 16)
}

/// Exact 16-byte PIO display channel alloc params (`NV507A`/`NVC37A`/`NVC37B` etc., `_nv025217rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NvDispPioChannelAllocParams {
    pub channel_instance: u32,
    pub h_object_notify: u32,
    pub p_control: u64,
}

/// Exact 40-byte DMA display channel alloc params (`NV947D`/`NVC37D`/`NVC37E` etc., `_nv025217rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NvDispDmaChannelAllocParams {
    pub channel_instance: u32,
    pub h_object_buffer: u32,
    pub h_object_notify: u32,
    pub offset: u32,
    pub p_control: u64,
    pub flags: u32,
    pub initial_get_put_offset: u32,
    pub h_object_error: u32,
    pub pad: u32,
}

impl NvDispDmaChannelAllocParams {
    /// Extracts `connectPbAtGrab` flag matching `_nv025217rm`: `((flags >> 1) ^ 1) & 1`.
    pub const fn connect_pb_at_grab(&self) -> bool {
        (((self.flags >> 1) ^ 1) & 1) != 0
    }

    /// Validates pushbuffer backing size against `pb_size_log2` matching `_nv040165rm`:
    /// requires `buffer_size >= (1 << ((pb_size_log2 + 12) & 31)) - 1`.
    pub const fn validate_pb_size(buffer_size: u64, pb_size_log2: u32) -> Result<(), u32> {
        let min_bytes = (1u64 << ((pb_size_log2.wrapping_add(12)) & 31)) - 1;
        if buffer_size < min_bytes {
            Err(NV_ERR_INVALID_ARGUMENT)
        } else {
            Ok(())
        }
    }
}

/// Exact `NV0073_CTRL_CMD_*` control IDs & parameter sizes verified against
/// `nv-kernel.o_binary` `.rodata+0x4d984e0` (248 entries).
pub mod ctrl {
    pub const NV0073_CTRL_CMD_SYSTEM_GET_CAPS_V2: u32 = 0x0073_0101;
    pub const NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS: u32 = 0x0073_0102;
    pub const NV0073_CTRL_CMD_SYSTEM_GET_SCANLINE: u32 = 0x0073_0103;
    pub const NV0073_CTRL_CMD_SYSTEM_GET_VBLANK_COUNTER: u32 = 0x0073_0104;
    pub const NV0073_CTRL_CMD_SYSTEM_GET_VBLANK_ENABLE: u32 = 0x0073_0105;
    pub const NV0073_CTRL_CMD_SYSTEM_GET_VBLANK_ACTIVE: u32 = 0x0073_0106;
    /// `NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED_DISPLAYS` (`0x00730107`, 12 bytes):
    /// REA of the stock `nvidia-modeset` caller (`_nv003169kms+0x8bf`) shows it
    /// passes only the subdevice instance and iterates the bitmask read from
    /// `params[4]`, feeding each set bit to the per-display status probe.
    pub const NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED_DISPLAYS: u32 = 0x0073_0107;
    /// `NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE` (`0x00730108`, 16 bytes):
    /// REA of `_nv003196kms` (the `nvRmGetConnectedDpys` caller) shows
    /// `+0x00` display index (`pDispEvo->displayOwner`), `+0x04` flags,
    /// `+0x08` displayMask in/out and `+0x0c` retryTimeMs out; the RM handler
    /// returns the connected subset in the same word.
    pub const NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE: u32 = 0x0073_0108;
    /// Historically listed as the V2 form; not issued by the R580 modeset caller.
    pub const NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE_V2: u32 = 0x0073_0109;
    /// `NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE` (`0x0073010c`, 16 bytes): per-subdevice
    /// active display word at `+0xc` (REA `_nv003154kms+0x1ff`).
    pub const NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE: u32 = 0x0073_010c;
    /// `NV0073_CTRL_CMD_SYSTEM_GET_HEAD_ROUTING_MAP` (`0x0073010b`, 20 bytes):
    /// `{subDeviceInstance, displayMask, oldDisplayMask, oldHeadRoutingMap,
    /// headRoutingMap}`; four head bits per display at `+0x10`. NVKMS aborts a
    /// set-mode with "configuration ... is not supported" when this fails.
    pub const NV0073_CTRL_CMD_SYSTEM_GET_HEAD_ROUTING_MAP: u32 = 0x0073_010b;
    pub const NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED: u32 = 0x0073_0116;
    pub const NV0073_CTRL_CMD_SYSTEM_GET_INTERNAL_DISPLAYS: u32 = 0x0073_0129;
    pub const NV0073_CTRL_CMD_SPECIFIC_GET_TYPE: u32 = 0x0073_0240;
    pub const NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2: u32 = 0x0073_0245;
    pub const NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA: u32 = 0x0073_0250;
    /// `NV0073_CTRL_CMD_SPECIFIC_GET_PCLK_LIMIT` (`0x0073028a`, 20 bytes,
    /// `ctrl0073specific.h`): returns the OR pixel-clock ceiling for a display.
    ///
    /// NVKMS `nvDpyProbeMaxPixelClock()` reads `params.orPclkLimit` (`+0xc`)
    /// after this call. The 165 MHz previously returned here is the single-link
    /// TMDS fallback and capped every 4K mode during validation.
    pub const NV0073_CTRL_CMD_SPECIFIC_GET_PCLK_LIMIT: u32 = 0x0073_028a;
    /// HDMI 2.0 TMDS pixel-clock ceiling, 600,000 kHz: the GA10x SOR's
    /// `SOR_CLK_CAP.TMDS_MAX` capability (4K60 RGB at 594 MHz fits).
    pub const HDMI20_TMDS_MAX_PIXEL_CLOCK_KHZ: u32 = 600_000;
    /// Default DFP pixel clock, 165,000 kHz (`0x28488`): the value
    /// `_nv021626rm` (`0x2dc1f0`) writes into a new display object's `+0x5d4`/
    /// `+0x5d8` clock pair, and the fallback `_nv002747kms+0x140` installs when
    /// the display has no detailed timing.
    pub const DFP_DEFAULT_PIXEL_CLOCK_KHZ: u32 = 165_000;
    /// `NV0073_CTRL_CMD_SPECIFIC_GET_ALL_HEAD_MASK` (`0x00730287`, 8 bytes,
    /// `_nv025477rm`): REA of the stock `nvidia-modeset` caller
    /// (`_nv003169kms+0x698`) shows it writes the display index to `params[0]`
    /// and reads the usable-head bitmask from `params[4]`; the masks of every
    /// display are then intersected before the head count is fixed.
    pub const NV0073_CTRL_CMD_SPECIFIC_GET_ALL_HEAD_MASK: u32 = 0x0073_0287;
    /// `NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO` (`0x0073028b`, 56 bytes,
    /// `ctrl0073specific.h`): output-resource type/protocol for a display.
    ///
    /// NVKMS `nvRmGetConnectorORInfo()` copies `params.type` (`+0xc`) and
    /// `params.protocol` (`+0x10`) into the connector. A zero answer makes an
    /// HDMI connector look like a DAC/DVI output, which selects the 165 MHz
    /// single-link TMDS ceiling in `nvDpyProbeMaxPixelClock()`.
    pub const NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO: u32 = 0x0073_028b;
    /// `NV0073_CTRL_CMD_SPECIFIC_GET_VALID_HEAD_WINDOW_ASSIGNMENT` (`0x007302ad`,
    /// 36 bytes). The same REA path treats `NV_ERR_NOT_SUPPORTED` from it as a
    /// signal to fall back to the pre-NvDisplay window/head mapping.
    pub const NV0073_CTRL_CMD_SPECIFIC_GET_VALID_HEAD_WINDOW_ASSIGNMENT: u32 = 0x0073_02ad;
    /// `NV0073_CTRL_CMD_..._NOTIFY` (`0x007302a4`, 16 bytes): NVKMS posts a display
    /// notification through it (`_nv003183kms`, params `{u32, u32, u64, u32}`). Returning
    /// NOT_SUPPORTED makes NVKMS wait 3 s for an event and then abort the KMS device.
    pub const NV0073_CTRL_CMD_NOTIFY: u32 = 0x0073_02a4;
    pub const NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_ENABLE: u32 = 0x0073_0273;
    pub const NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET: u32 = 0x0073_0288;
    pub const NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET_CTRL: u32 = 0x0073_02a9;
    pub const NV0073_CTRL_CMD_SYSTEM_GET_HOTPLUG_UNPLUG_STATE: u32 = 0x0073_0401;
    pub const NV0073_CTRL_CMD_SYSTEM_SET_RG_LINE_CALLBACK: u32 = 0x0073_0402;
    pub const NV0073_CTRL_CMD_DFP_GET_INFO: u32 = 0x0073_1140;
    /// `NV0073_CTRL_DFP_FLAGS_*` from `ctrl0073dfp.h`.
    ///
    /// `NVKMS` `DpyGetStaticDfpProperties()` tests `HDMI_CAPABLE` (`+8`) to set
    /// `pDpyEvo->hdmiCapable`; `nvDpyIsHdmiEvo()` then selects the HDMI TMDS
    /// clock path instead of the DVI 165 MHz ceiling.
    pub const NV0073_CTRL_DFP_FLAGS_LANE_SINGLE: u32 = 1 << 3;
    pub const NV0073_CTRL_DFP_FLAGS_HDMI_CAPABLE: u32 = 1 << 8;
    pub const NV0073_CTRL_DFP_FLAGS_FORMAT_YCBCR422_CAPABLE: u32 = 1 << 11;
    pub const NV0073_CTRL_DFP_FLAGS_FORMAT_YCBCR444_CAPABLE: u32 = 1 << 12;
    pub const NV0073_CTRL_DFP_FLAGS_HDMI_ALLOWED: u32 = 1 << 14;
    pub const NV0073_CTRL_DFP_FLAGS_LINK_SINGLE: u32 = 1 << 20;
    /// DP-MST stream & topology controls (`_nv025343rm`, `_nv025359rm`, `_nv025339rm`).
    pub const NV0073_CTRL_CMD_DP_SET_STREAM_CONFIG: u32 = 0x0073_1362;
    pub const NV0073_CTRL_CMD_DP_GET_CAPS: u32 = 0x0073_1369;
    pub const NV0073_CTRL_CMD_DP_SINGLE_HEAD_MULTI_STREAM_MODE: u32 = 0x0073_136c;
    /// VRR / G-Sync controls (`_nv025569rm`, `_nv025571rm`, `_nv025573rm`, `_nv025557rm`, `_nv025559rm`).
    pub const NV0073_CTRL_CMD_SYSTEM_GET_VRR_STATE: u32 = 0x0073_1701;
    pub const NV0073_CTRL_CMD_SYSTEM_SET_VRR_CONTROL: u32 = 0x0073_1702;
    pub const NV0073_CTRL_CMD_SPECIFIC_SET_VRR: u32 = 0x0073_1703;
    pub const NV0073_CTRL_CMD_SYSTEM_ENABLE_VRR_HEAD: u32 = 0x0073_1704;
    pub const NV0073_CTRL_CMD_SYSTEM_DISABLE_VRR_HEAD: u32 = 0x0073_1705;
    /// `NV30F1` Framelock / G-Sync sync-group controls (`_nv034538rm`, `_nv034531rm`).
    pub const NV30F1_CTRL_CMD_GSYNC_GET_VERSION: u32 = 0x30f1_0101;
    pub const NV30F1_CTRL_CMD_GSYNC_GET_STATUS_SYNC: u32 = 0x30f1_0110;
}

/// Boolean capability flags corresponding to `OBJDISP` offsets in `_nv023264rm`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DispSystemCapsFlags {
    pub cap_b0_bit0: bool, // OBJDISP +0x190d
    pub cap_b0_bit4: bool, // OBJDISP +0x190c
    pub cap_b0_bit6: bool, // OBJDISP +0x193d
    pub cap_b0_bit7: bool, // OBJDISP +0x193f
    pub cap_b1_bit0: bool, // OBJDISP +0x1961
    pub cap_b1_bit1: bool, // OBJDISP +0x1962
    pub cap_b1_bit2: bool, // OBJDISP +0x1963
    pub cap_b1_bit3: bool, // OBJDISP +0x1916
    pub cap_b1_bit4: bool, // OBJDISP +0x197d
    pub cap_b1_bit5: bool, // OBJDISP +0x1922
    /// Inverted polarity in `_nv023264rm`: set when `*(u8*)(OBJDISP + 0x19b7) == 0`.
    pub cap_b1_bit6_inverted: bool,
}

impl DispSystemCapsFlags {
    /// Packs the 2-byte `NV0073_CTRL_SYSTEM_GET_CAPS_V2` (`0x00730101`) capability table,
    /// matching `_nv023264rm` bit-for-bit.
    pub const fn pack(self) -> [u8; 2] {
        let mut b0 = 0u8;
        let mut b1 = 0u8;
        if self.cap_b0_bit0 {
            b0 |= 0x01;
        }
        if self.cap_b0_bit4 {
            b0 |= 0x10;
        }
        if self.cap_b0_bit6 {
            b0 |= 0x40;
        }
        if self.cap_b0_bit7 {
            b0 |= 0x80;
        }
        if self.cap_b1_bit0 {
            b1 |= 0x01;
        }
        if self.cap_b1_bit1 {
            b1 |= 0x02;
        }
        if self.cap_b1_bit2 {
            b1 |= 0x04;
        }
        if self.cap_b1_bit3 {
            b1 |= 0x08;
        }
        if self.cap_b1_bit4 {
            b1 |= 0x10;
        }
        if self.cap_b1_bit5 {
            b1 |= 0x20;
        }
        if !self.cap_b1_bit6_inverted {
            b1 |= 0x40;
        }
        [b0, b1]
    }

    /// Merges `new_caps` into `accum` across SLI subdevices (`param_4 != 0` in `_nv023264rm`):
    /// - Byte 0: AND bits `{0, 4, 6, 7}` (`0xd1`), OR bits `{1, 2, 3, 5}` (`0x2e`).
    /// - Byte 1: AND bits `{0, 1, 2, 3, 5}` (`0x2f`), OR bits `{4, 6, 7}` (`0xd0`).
    pub const fn merge_sli(accum: [u8; 2], new_caps: [u8; 2]) -> [u8; 2] {
        let b0 = (accum[0] & new_caps[0] & 0xd1) | ((accum[0] | new_caps[0]) & 0x2e);
        let b1 = (accum[1] & new_caps[1] & 0x2f) | ((accum[1] | new_caps[1]) & 0xd0);
        [b0, b1]
    }
}

/// `NV0073_CTRL_SYSTEM_GET_NUM_HEADS_PARAMS` (`0x00730102`, 12 bytes, `_nv025644rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073GetNumHeadsParams {
    pub sub_device_instance: u32,
    pub flags: u32,
    pub num_heads: u32,
}

/// `NV0073_CTRL_SPECIFIC_GET_ALL_HEAD_MASK_PARAMS` (`0x00730287`, 8 bytes, `_nv025477rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073GetAllHeadMaskParams {
    pub sub_device_instance: u32,
    pub head_mask: u32,
}

/// `NV0073_CTRL_SYSTEM_GET_SCANLINE_PARAMS` (`0x00730103`, 32 bytes, `_nv025622rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073GetScanlineParams {
    pub sub_device_instance: u32,
    pub head: u32,
    pub current_scanline: u32,
    pub b_in_vblank: u8,
    pub b_dsi_valid: u8,
    pub pad0: u16,
    pub dsi_scanline: u32,
    pub rg_scanline: u32,
    pub b_crc_valid: u8,
    pub pad1: [u8; 3],
    pub rg_vblank: u32,
}

/// `NV0073_CTRL_SYSTEM_GET_SUPPORTED_PARAMS` (`0x00730116`, 12 bytes, `_nv025640rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073GetSupportedParams {
    pub sub_device_instance: u32,
    pub display_mask: u32,
    pub display_mask_ddc: u32,
}

/// `NV0073_CTRL_SYSTEM_GET_SUPPORTED_DISPLAYS_PARAMS` (`0x00730107`, 12 bytes).
///
/// The stock caller only consumes `display_mask`; `display_mask_ddc` is part of
/// the 12-byte block and is zeroed here.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073GetSupportedDisplaysParams {
    pub sub_device_instance: u32,
    pub display_mask: u32,
    pub display_mask_ddc: u32,
}

/// `NV0073_CTRL_SPECIFIC_OR_GET_INFO_PARAMS` (`0x0073028b`, 56 bytes).
///
/// Layout from `ctrl0073specific.h`; `type` is at `+0xc` and `protocol` at
/// `+0x10`. NVKMS treats `SOR` + `SINGLE_TMDS_A` as an HDMI TMDS output.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073OrGetInfoParams {
    pub sub_device_instance: u32,
    pub display_id: u32,
    /// Type-specific OR index (`SOR 0` on the emulated board).
    pub index: u32,
    /// `1` = DAC, `2` = SOR, `3` = PIOR, `5` = DSI.
    pub or_type: u32,
    /// `SOR_SINGLE_TMDS_A = 1`, `SOR_DUAL_TMDS = 5`, `SOR_DP_A = 8`.
    pub protocol: u32,
    pub dither_type: u32,
    pub dither_algo: u32,
    pub location: u32,
    pub root_port_id: u32,
    pub dcb_index: u32,
    /// `NV_DECLARE_ALIGNED(NvU64, 8)`; zero on this board.
    pub vbios_address: u64,
    pub is_lit_by_vbios: u8,
    pub is_disp_dynamic: u8,
    pub reserved: [u8; 6],
}

/// `NV0073_CTRL_DFP_GET_INFO_PARAMS` (`0x00731140`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073DfpGetInfoParams {
    pub sub_device_instance: u32,
    pub display_id: u32,
    /// `NV0073_CTRL_DFP_FLAGS_*` bitfield.
    pub flags: u32,
    pub uhbr_supported_by_dfp: u32,
}

/// One connector entry of [`Nv0073GetConnectorDataParams`] (stride `0x0c`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073ConnectorDataEntry {
    /// First word, stored by the stock caller at `dpy+0xc4`.
    pub connector_index: u32,
    /// Raw connector type, mapped through NVKMS's 23-entry table.
    pub connector_type: u32,
    /// Stored by the stock caller at `dpy+0xc8`.
    pub connector_id: u32,
}

/// `NV0073_CTRL_SPECIFIC_GET_CONNECTOR_DATA_PARAMS` (`0x00730250`, 72 bytes).
///
/// `connector_count` lives at `+0x10`, the first entry at `+0x14`; four entries
/// fit before the 4-byte tail (stock caller `_nv003169kms+0x101a`). The caller
/// also reads the word at `+0x0c` into `dpy+0xd0`, so it is left zero pending
/// the DCB-table read.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073GetConnectorDataParams {
    pub sub_device_instance: u32,
    pub display_id: u32,
    pub reserved0: [u8; 8],
    pub connector_count: u32,
    pub connectors: [Nv0073ConnectorDataEntry; 4],
    pub reserved1: [u8; 4],
}

/// `NV0073_CTRL_SPECIFIC_GET_PCLK_LIMIT_PARAMS` (`0x0073028a`, 20 bytes).
///
/// `ctrl0073specific.h`: `+0x8` is `pclkLimit`, `+0xc` is `orPclkLimit` and
/// `+0x10` is `vbPclkLimit` (all kHz). NVKMS reads `orPclkLimit`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073GetPclkLimitParams {
    /// Dense display index (`*(dpy+0x2940)`).
    pub display_index: u32,
    pub display_id: u32,
    pub pclk_limit_khz: u32,
    pub or_pclk_limit_khz: u32,
    pub vb_pclk_limit_khz: u32,
}

/// `NV0073_CTRL_SPECIFIC_GET_TYPE_PARAMS` (`0x00730240`, 12 bytes, `_nv025511rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073SpecificGetTypeParams {
    pub sub_device_instance: u32,
    pub display_id: u32,
    /// `0` = unknown, `1` = CRT, `2` = DFP.
    pub display_type: u32,
}

/// Header of `NV0073_CTRL_SPECIFIC_GET_EDID_V2_PARAMS` (`0x00730245`, 2064 bytes total, `_nv025485rm`).
/// Followed by `edid_buffer: [u8; 2048]` (`NV0073_CTRL_SPECIFIC_GET_EDID_MAX_EDID_BYTES = 0x800`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073GetEdidV2Header {
    pub sub_device_instance: u32,
    pub display_id: u32,
    pub buffer_size: u32,
    pub flags: u32,
}

pub const NV0073_MAX_EDID_BYTES: usize = 0x800;

impl Nv0073GetEdidV2Header {
    /// Validates `display_id` is a single bit (power of two) and `len <= 0x800`,
    /// matching `_nv025485rm`.
    pub const fn validate_single_display_id(display_id: u32) -> Result<(), u32> {
        if display_id == 0 || ((display_id - 1) & display_id) != 0 {
            Err(NV_ERR_INVALID_ARGUMENT)
        } else {
            Ok(())
        }
    }
}

/// `NV0073_CTRL_SYSTEM_GET_HOTPLUG_UNPLUG_STATE_PARAMS` (`0x00730401`, 16 bytes, `_nv025436rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073HotplugStateParams {
    pub sub_device_instance: u32,
    pub flags: u32,
    pub hotplug_mask: u32,
    pub unplug_mask: u32,
}

/// `NV0073_CTRL_SYSTEM_SET_RG_LINE_CALLBACK_PARAMS` (`0x00730402`, 28 bytes, `_nv025438rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073RgLineCallbackParams {
    pub sub_device_instance: u32,
    pub enable: u32,
    pub head: u32,
    pub rg_line_num: u32,
    pub param1: u32,
    pub param2: u32,
    pub h_memory: u32,
}

/// All 14 `rm_kernel_rmapi_op` opcodes verified from `nv-kernel.o_binary` `0x6ed9510`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RmKernelOp {
    Free = 0x00,
    AllocMemory = 0x02,
    Alloc = 0x15,
    VidHeapControl = 0x20,
    MapMemory = 0x21,
    UnmapMemory = 0x22,
    AllocContextDma2 = 0x27,
    MapMemoryDma = 0x2e,
    UnmapMemoryDma = 0x2f,
    BindContextDma = 0x31,
    Control = 0x36,
    DupObject = 0x37,
    Nvos61 = 0x3d,
    Nvos62 = 0x3e,
}

impl RmKernelOp {
    pub const fn from_u32(op: u32) -> Option<Self> {
        match op {
            0x00 => Some(Self::Free),
            0x02 => Some(Self::AllocMemory),
            0x15 => Some(Self::Alloc),
            0x20 => Some(Self::VidHeapControl),
            0x21 => Some(Self::MapMemory),
            0x22 => Some(Self::UnmapMemory),
            0x27 => Some(Self::AllocContextDma2),
            0x2e => Some(Self::MapMemoryDma),
            0x2f => Some(Self::UnmapMemoryDma),
            0x31 => Some(Self::BindContextDma),
            0x36 => Some(Self::Control),
            0x37 => Some(Self::DupObject),
            0x3d => Some(Self::Nvos61),
            0x3e => Some(Self::Nvos62),
            _ => None,
        }
    }
}

/// Display IRQ event types dispatched to registered modeset/DRM listeners.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DispIrqEventKind {
    Hotplug = 1,
    Vblank = 2,
    RgLine = 3,
}

impl DispIrqEventKind {
    /// Decodes the `kind` number the C side passes.
    pub const fn from_u32(kind: u32) -> Option<Self> {
        match kind {
            1 => Some(Self::Hotplug),
            2 => Some(Self::Vblank),
            3 => Some(Self::RgLine),
            _ => None,
        }
    }
}

/// Registered display IRQ callback slot (hotplug / vblank / RG-line).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DispIrqCallback {
    pub active: bool,
    pub kind: u32,
    pub gpu_id: u32,
    pub head_or_dpy_mask: u32,
    pub rg_line_num: u32,
    pub callback_fn: usize,
    pub user_data: usize,
}

pub const MAX_DISP_IRQ_CALLBACKS: usize = 16;

/// Zero-allocation display IRQ callback table for hotplug, vblank, and RG-line events.
#[derive(Clone, Copy, Debug)]
pub struct DispIrqRegistry {
    slots: [DispIrqCallback; MAX_DISP_IRQ_CALLBACKS],
    hotplug_pending_mask: u32,
    unplug_pending_mask: u32,
    vblank_counters: [u32; 8],
    suspended_gpu_mask: u32,
}

impl DispIrqRegistry {
    pub const fn new() -> Self {
        Self {
            slots: [DispIrqCallback {
                active: false,
                kind: 0,
                gpu_id: 0,
                head_or_dpy_mask: 0,
                rg_line_num: 0,
                callback_fn: 0,
                user_data: 0,
            }; MAX_DISP_IRQ_CALLBACKS],
            hotplug_pending_mask: 0,
            unplug_pending_mask: 0,
            vblank_counters: [0; 8],
            suspended_gpu_mask: 0,
        }
    }

    pub fn register(
        &mut self,
        kind: DispIrqEventKind,
        gpu_id: u32,
        head_or_dpy_mask: u32,
        rg_line_num: u32,
        callback_fn: usize,
        user_data: usize,
    ) -> Result<usize, u32> {
        if callback_fn == 0 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        if matches!(kind, DispIrqEventKind::Vblank | DispIrqEventKind::RgLine)
            && head_or_dpy_mask >= 8
        {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let mut i = 0;
        while i < MAX_DISP_IRQ_CALLBACKS {
            if !self.slots[i].active {
                self.slots[i] = DispIrqCallback {
                    active: true,
                    kind: kind as u32,
                    gpu_id,
                    head_or_dpy_mask,
                    rg_line_num,
                    callback_fn,
                    user_data,
                };
                return Ok(i);
            }
            i += 1;
        }
        Err(NV_ERR_GENERIC)
    }

    pub fn unregister(&mut self, slot: usize) -> bool {
        if slot >= MAX_DISP_IRQ_CALLBACKS || !self.slots[slot].active {
            return false;
        }
        self.slots[slot].active = false;
        self.slots[slot].callback_fn = 0;
        true
    }

    pub const fn slot_info(&self, slot: usize) -> Option<DispIrqCallback> {
        if slot < MAX_DISP_IRQ_CALLBACKS && self.slots[slot].active {
            Some(self.slots[slot])
        } else {
            None
        }
    }

    pub fn has_active(&self, kind: DispIrqEventKind, gpu_id: u32, head_or_dpy_mask: u32) -> bool {
        let mut i = 0;
        while i < MAX_DISP_IRQ_CALLBACKS {
            let s = self.slots[i];
            if s.active
                && s.kind == kind as u32
                && s.gpu_id == gpu_id
                && s.head_or_dpy_mask == head_or_dpy_mask
            {
                return true;
            }
            i += 1;
        }
        false
    }

    pub fn record_hotplug(&mut self, hotplug_mask: u32, unplug_mask: u32) {
        self.hotplug_pending_mask |= hotplug_mask;
        self.unplug_pending_mask |= unplug_mask;
    }

    pub fn take_hotplug_state(&mut self) -> (u32, u32) {
        let out = (self.hotplug_pending_mask, self.unplug_pending_mask);
        self.hotplug_pending_mask = 0;
        self.unplug_pending_mask = 0;
        out
    }

    pub fn increment_vblank(&mut self, head: u32) -> Result<u32, u32> {
        if head >= 8 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        self.vblank_counters[head as usize] = self.vblank_counters[head as usize].wrapping_add(1);
        Ok(self.vblank_counters[head as usize])
    }

    pub const fn vblank_counter(&self, head: u32) -> Result<u32, u32> {
        if head >= 8 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        Ok(self.vblank_counters[head as usize])
    }

    pub fn set_gpu_suspended(&mut self, gpu_index: u32, suspended: bool) {
        if gpu_index < 32 {
            if suspended {
                self.suspended_gpu_mask |= 1u32 << gpu_index;
            } else {
                self.suspended_gpu_mask &= !(1u32 << gpu_index);
            }
        }
    }

    pub const fn is_gpu_suspended(&self, gpu_index: u32) -> bool {
        gpu_index < 32 && ((self.suspended_gpu_mask >> gpu_index) & 1) != 0
    }

    /// Collects matching callbacks for `(kind, gpu_id, head_or_dpy)` into `out` (returns count).
    pub fn collect_matching(
        &self,
        kind: DispIrqEventKind,
        gpu_id: u32,
        head_or_dpy: u32,
        out: &mut [DispIrqCallback],
    ) -> usize {
        let mut n = 0;
        let mut i = 0;
        while i < MAX_DISP_IRQ_CALLBACKS && n < out.len() {
            let s = self.slots[i];
            if s.active && s.kind == kind as u32 && s.gpu_id == gpu_id {
                let matched = match kind {
                    DispIrqEventKind::Hotplug => (s.head_or_dpy_mask & head_or_dpy) != 0,
                    DispIrqEventKind::Vblank | DispIrqEventKind::RgLine => {
                        s.head_or_dpy_mask == head_or_dpy
                    }
                };
                if matched {
                    out[n] = s;
                    n += 1;
                }
            }
            i += 1;
        }
        n
    }
}

impl Default for DispIrqRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Exact `nvidia-drm` UAPI DMA-BUF / PRIME / GEM metadata structures matching
/// `/usr/src/nvidia-srv-580.178.04/nvidia-drm/nvidia-drm-ioctl.h`.
pub mod drm_gem {
    pub const DRM_NVIDIA_GEM_IMPORT_NVKMS_MEMORY: u32 = 0x01;
    pub const DRM_NVIDIA_GEM_IMPORT_USERSPACE_MEMORY: u32 = 0x02;
    pub const DRM_NVIDIA_GET_DEV_INFO: u32 = 0x03;
    pub const DRM_NVIDIA_FENCE_SUPPORTED: u32 = 0x04;
    pub const DRM_NVIDIA_PRIME_FENCE_CONTEXT_CREATE: u32 = 0x05;
    pub const DRM_NVIDIA_GEM_PRIME_FENCE_ATTACH: u32 = 0x06;
    pub const DRM_NVIDIA_GEM_EXPORT_NVKMS_MEMORY: u32 = 0x09;
    pub const DRM_NVIDIA_GEM_MAP_OFFSET: u32 = 0x0a;
    pub const DRM_NVIDIA_GEM_ALLOC_NVKMS_MEMORY: u32 = 0x0b;
    pub const DRM_NVIDIA_GEM_EXPORT_DMABUF_MEMORY: u32 = 0x0d;
    pub const DRM_NVIDIA_GEM_IDENTIFY_OBJECT: u32 = 0x0e;
    pub const DRM_NVIDIA_DMABUF_SUPPORTED: u32 = 0x0f;

    pub const NV_GEM_ALLOC_NO_SCANOUT: u32 = 1 << 0;

    #[repr(u32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum DrmNvidiaGemObjectType {
        Nvkms = 0,
        DmaBuf = 1,
        UserMemory = 2,
        Unknown = 0x7fff_ffff,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DrmNvidiaGemImportNvkmsMemoryParams {
        pub mem_size: u64,
        pub nvkms_params_ptr: u64,
        pub nvkms_params_size: u64,
        pub handle: u32,
        pub pad: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DrmNvidiaGemExportNvkmsMemoryParams {
        pub handle: u32,
        pub pad: u32,
        pub nvkms_params_ptr: u64,
        pub nvkms_params_size: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DrmNvidiaGemAllocNvkmsMemoryParams {
        pub handle: u32,
        pub block_linear: u8,
        pub compressible: u8,
        pub pad0: u16,
        pub memory_size: u64,
        pub flags: u32,
        pub pad1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DrmNvidiaGemExportDmabufMemoryParams {
        pub handle: u32,
        pub pad: u32,
        pub nvkms_params_ptr: u64,
        pub nvkms_params_size: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DrmNvidiaGemIdentifyObjectParams {
        pub handle: u32,
        pub object_type: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DrmNvidiaGetDevInfoParams {
        pub gpu_id: u32,
        pub mig_device: u32,
        pub primary_index: u32,
        pub supports_alloc: u32,
        pub generic_page_kind: u32,
        pub page_kind_generation: u32,
        pub sector_layout: u32,
        pub supports_sync_fd: u32,
        pub supports_semsurf: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct DrmNvidiaPrimeFenceContextCreateParams {
        pub handle: u32,
        pub index: u32,
        pub size: u64,
        pub import_mem_nvkms_params_ptr: u64,
        pub import_mem_nvkms_params_size: u64,
        pub event_nvkms_params_ptr: u64,
        pub event_nvkms_params_size: u64,
    }

    /// DMA-BUF / PRIME export metadata attached to a `nvidia-drm` GEM object.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct NvDmaBufExportMetadata {
        pub gpu_id: u32,
        pub gem_handle: u32,
        pub rm_memory_handle: u32,
        pub object_type: u32,
        pub phys_addr: u64,
        pub size_bytes: u64,
        pub pitch_bytes: u32,
        pub page_kind: u32,
        pub block_linear: u8,
        pub compressible: u8,
        pub scanout_capable: u8,
        pub read_only: u8,
    }
}

// ============================================================================
// Advanced Display Subsystems (REA from nv-kernel.o_binary 580.178.04)
// 1. DP-MST (_nv025343rm, _nv025339rm, _nv057193rm)
// 2. VRR / G-Sync (_nv025573rm, _nv025557rm, _nv025559rm, _nv035189rm)
// 3. HDR10 Static Metadata & CTA-861.3 InfoFrame 0x87 (_nv025538rm, _nv025553rm)
// 4. Multi-Head SLI / Mosaic Framelock — Quadro gate UNLOCKED (_nv031431rm,
//    _nv022998rm, _nv022997rm, NV30F1)
// ============================================================================

/// `NV0073_CTRL_DP_CONFIG_STREAM_PARAMS` (`0x00731362`, 84 bytes, `_nv025343rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073DpConfigStreamParams {
    pub sub_device_instance: u32,
    pub head: u32,
    pub sor_index: u32,
    pub dp_link: u32,
    pub b_enable_override: u8,
    pub b_mst: u8,
    pub pad0: u16,
    pub single_head_multistream_mode: u32,
    pub h_blank_sym: u32,
    pub v_blank_sym: u32,
    pub color_format: u32,
    pub b_enable_two_head_one_or: u8,
    pub pad1: [u8; 3],
    pub slot_start: u32,
    pub slot_end: u32,
    pub pbn: u32,
    pub timeslice: u32,
    pub send_act_reserved: u32,
    pub single_head_multistream_id: u32,
    pub send_act: u8,
    pub pad2: [u8; 3],
    pub b_enable_audio_over_right_panel: u8,
    pub pad3: [u8; 3],
    pub tu_size: u32,
    pub water_mark: u32,
    pub b_enhanced_framing: u8,
    pub pad4: [u8; 3],
}

impl Nv0073DpConfigStreamParams {
    /// Validates DP stream configuration parameters matching `_nv025343rm` bit-for-bit.
    pub const fn validate(&self, two_head_one_or_supported: bool) -> Result<(), u32> {
        if self.single_head_multistream_id > 1 || self.dp_link > 1 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        if self.b_enable_two_head_one_or != 0 {
            if !two_head_one_or_supported {
                return Err(NV_ERR_INVALID_ARGUMENT);
            }
            if (self.head & !2) == 1 {
                return Err(NV_ERR_INVALID_ARGUMENT);
            }
            if self.single_head_multistream_mode != 0 {
                return Err(NV_ERR_INVALID_ARGUMENT);
            }
        }
        Ok(())
    }
}

/// `NV0073_CTRL_DP_SINGLE_HEAD_MULTI_STREAM_PARAMS` (`0x0073136c`, 28 bytes, `_nv025339rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073DpSingleHeadMultiStreamParams {
    pub sub_device_instance: u32,
    pub display_id: u32,
    pub mode: u32,
    pub vbios_master_disp_id: u32,
    pub stream_idx: u32,
    pub flags: u32,
    pub reserved: u32,
}

/// Computes VESA DP 1.4 MST Payload Bandwidth Number (PBN, in 54/64 MB/s units with 1.006x
/// overhead margin) and required MTP time slots (`1..=63`) for `(pclk_khz, bpp, link_rate_mbps, lanes)`.
pub const fn dp_mst_pbn_and_slots(
    pclk_khz: u32,
    bpp: u32,
    link_rate_mbps: u32,
    lane_count: u32,
) -> Result<(u32, u32), u32> {
    if pclk_khz == 0 || bpp == 0 || link_rate_mbps == 0 || lane_count == 0 || lane_count > 4 {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    // Stream bandwidth in kB/s = pclk_khz * bpp / 8.
    // PBN = ceil((bw_kBps * 64 * 1006) / (54 * 1000 * 1000)).
    let num = (pclk_khz as u64) * (bpp as u64) * 8 * 1006;
    let den = 54_000_000u64;
    let pbn = num.div_ceil(den);
    // Total link PBN capacity: link_rate_mbps * lane_count * (8/10 for 8b/10b) * (64/54).
    // In 54/64 MB/s units: (link_rate_mbps * lane_count * 8 * 64) / (10 * 54)
    let link_pbn = ((link_rate_mbps as u64) * (lane_count as u64) * 512) / 540;
    if link_pbn == 0 || pbn > link_pbn {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    let slots = (pbn * 63).div_ceil(link_pbn);
    let slots = if slots == 0 { 1 } else { slots };
    if slots > 63 {
        return Err(NV_ERR_INVALID_ARGUMENT);
    }
    Ok((pbn as u32, slots as u32))
}

/// Exact bit-for-bit port of `_nv057193rm` (`NV_PDISP_SF_DP_STREAM_CTL_*` & `SF_DP_LINKCTL` RMW).
/// Returns `([addr_alloc, addr_slots, addr_ts, addr_linkctl], [val_alloc, val_slots, val_ts, val_linkctl])`.
#[allow(clippy::too_many_arguments)]
pub const fn sf_dp_stream_ctl_rmw(
    sor_index: u32,
    stream_idx: u8,
    cur_alloc: u32,
    cur_slots: u32,
    cur_ts: u32,
    cur_linkctl: u32,
    slot_start: u32,
    slot_count: u32,
    timeslice: u32,
    tu_size: u32,
    watermark: u32,
    send_act: bool,
) -> ([u32; 4], [u32; 4]) {
    let base = sor_index.wrapping_mul(regs::NV_PDISP_SF_STRIDE);
    let shift = (stream_idx.wrapping_mul(8)) & 0x18;
    let field_mask = 0xffu32;
    let clear_mask = !(field_mask << shift);

    let next_alloc = (cur_alloc & clear_mask) | ((slot_start & field_mask) << shift);
    let next_slots = (cur_slots & clear_mask) | ((slot_count & field_mask) << shift);
    let next_ts = (cur_ts & clear_mask) | ((timeslice & field_mask) << shift);

    let tu_bits = (tu_size & 0xf) << 8;
    let wm_bits = (watermark & 0x1f) << 12;
    let next_linkctl = if send_act {
        tu_bits | wm_bits | (cur_linkctl & 0xfffe_00ff) | 0x0040_0000
    } else {
        tu_bits | wm_bits | (cur_linkctl & 0xffbe_00ff)
    };

    (
        [
            base + regs::NV_PDISP_SF_DP_STREAM_CTL_ALLOC_BASE,
            base + regs::NV_PDISP_SF_DP_STREAM_CTL_SLOTS_BASE,
            base + regs::NV_PDISP_SF_DP_STREAM_CTL_TS_BASE,
            base + regs::NV_PDISP_SF_DP_LINKCTL_BASE,
        ],
        [next_alloc, next_slots, next_ts, next_linkctl],
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpMstStreamEntry {
    pub active: bool,
    pub is_mst: bool,
    pub head: u8,
    pub sor_index: u8,
    pub stream_idx: u8,
    pub shms_mode: u8,
    pub slot_start: u8,
    pub slot_end: u8,
    pub pbn: u32,
    pub timeslice: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DpMstTopologyState {
    pub streams: [DpMstStreamEntry; 8],
    pub allocated_slot_mask: u64,
}

impl DpMstTopologyState {
    pub const fn new() -> Self {
        Self {
            streams: [DpMstStreamEntry {
                active: false,
                is_mst: false,
                head: 0,
                sor_index: 0,
                stream_idx: 0,
                shms_mode: 0,
                slot_start: 0,
                slot_end: 0,
                pbn: 0,
                timeslice: 0,
            }; 8],
            allocated_slot_mask: 0,
        }
    }

    pub fn configure_stream(&mut self, p: &Nv0073DpConfigStreamParams) -> Result<(), u32> {
        p.validate(true)?;
        if p.head >= 4 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let idx = ((p.head as usize) << 1) | (p.single_head_multistream_id as usize & 1);
        let mut old_bits = 0u64;
        if self.streams[idx].active && self.streams[idx].is_mst {
            let mut old = self.streams[idx].slot_start;
            while old <= self.streams[idx].slot_end {
                old_bits |= 1u64 << old;
                old += 1;
            }
        }
        let base_mask = self.allocated_slot_mask & !old_bits;
        if p.b_mst != 0 {
            if p.slot_start == 0 || p.slot_end < p.slot_start || p.slot_end > 63 {
                return Err(NV_ERR_INVALID_ARGUMENT);
            }
            let mut slot_bits = 0u64;
            let mut s = p.slot_start;
            while s <= p.slot_end {
                slot_bits |= 1u64 << s;
                s += 1;
            }
            if (base_mask & slot_bits) != 0 {
                return Err(NV_ERR_INVALID_STATE);
            }
            self.allocated_slot_mask = base_mask | slot_bits;
        } else {
            self.allocated_slot_mask = base_mask;
        }
        self.streams[idx] = DpMstStreamEntry {
            active: true,
            is_mst: p.b_mst != 0,
            head: p.head as u8,
            sor_index: p.sor_index as u8,
            stream_idx: p.single_head_multistream_id as u8,
            shms_mode: p.single_head_multistream_mode as u8,
            slot_start: p.slot_start as u8,
            slot_end: p.slot_end as u8,
            pbn: p.pbn,
            timeslice: p.timeslice,
        };
        Ok(())
    }
}

/// `NV0073_CTRL_SPECIFIC_SET_VRR_PARAMS` (`0x00731703`, 44 bytes, `_nv025573rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073VrrTimingParams {
    pub sub_device_instance: u32,
    pub head: u32,
    pub pclk_khz: u32,
    pub h_total: u16,
    pub h_active: u16,
    pub v_active: u16,
    pub h_sync_start: u16,
    pub h_sync_end: u16,
    pub v_sync_start: u16,
    pub v_total_max: u16,
    pub v_sync_end: u16,
    pub v_total_min: u16,
    pub flags: u16,
    pub min_refresh_milli_hz: u32,
    pub max_refresh_milli_hz: u32,
    pub vrr_mode: u32,
}

impl Nv0073VrrTimingParams {
    /// Exact VRR maximum frame extension duration (in 10ns units) from `_nv025573rm`:
    /// `(((h_total as u64) * 100_000) / (pclk_khz as u64)) * ((v_total_max as u64) - (v_total_min as u64))`.
    pub const fn compute_vrr_ext_ns10(&self) -> Result<u64, u32> {
        if self.pclk_khz == 0 || self.head > 7 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let line_ns10 = ((self.h_total as u64) * 100_000) / (self.pclk_khz as u64);
        let delta_v = (self.v_total_max as u64).wrapping_sub(self.v_total_min as u64);
        Ok(line_ns10.wrapping_mul(delta_v))
    }
}

/// `NV0073_CTRL_SYSTEM_ENABLE_VRR_HEAD_PARAMS` (`0x00731704`, 20 bytes, `_nv025557rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073VrrHeadEnableParams {
    pub sub_device_instance: u32,
    pub head: u32,
    pub b_enable_vrr: u8,
    pub b_oneshot_mode: u8,
    pub b_stall_lock: u8,
    pub vrr_flip_mode: u8,
    pub stall_lock_pin: u8,
    pub b_low_latency: u8,
    pub b_force_release: u8,
    pub b_allow_tearing: u8,
    pub b_crash_sync: u8,
    pub pad: [u8; 3],
}

impl Nv0073VrrHeadEnableParams {
    /// Packs the VRR head-enable / stall-lock control word matching `_nv025557rm` bit-for-bit.
    pub const fn pack_vrr_head_enable_flags(&self) -> u32 {
        let base = (self.head & 7)
            | ((self.b_enable_vrr as u32 & 1) << 3)
            | ((self.b_oneshot_mode as u32 & 1) << 4)
            | ((self.b_stall_lock as u32 & 1) << 5)
            | ((self.vrr_flip_mode as u32 & 3) << 6)
            | ((self.stall_lock_pin as u32 & 0x7f) << 8);
        let mut out = if self.b_low_latency != 0 {
            base | 0x18000
        } else {
            base | 0x08000
        };
        if self.b_force_release != 0 {
            out |= 0x40000;
        }
        if self.b_allow_tearing != 0 {
            out |= 0x20000;
        }
        if self.b_crash_sync != 0 {
            out |= 0x80000;
        }
        out
    }
}

/// Computes effective VRR raster vertical total from RG registers (`0x616364`, `0x616360`,
/// `0x6163c8`) matching `_nv035189rm` bit-for-bit.
pub const fn rg_effective_vtotal(
    base_vtotal: u32,
    reg_616364_fp: u32,
    reg_616360_bp: u32,
    reg_6163c8_mult: u32,
) -> u32 {
    let mut ext_fp = if (reg_616364_fp & 0x4000) != 0 {
        (reg_616364_fp >> 16) & 0x3fff
    } else {
        0
    };
    let mut ext_bp = if (reg_616360_bp & 0x4000) != 0 {
        (reg_616360_bp >> 16) & 0x3fff
    } else {
        0
    };
    if ((reg_6163c8_mult >> 4) & 0xf) == 1 {
        ext_fp <<= 1;
    }
    if (reg_6163c8_mult & 0xf) == 1 {
        ext_bp <<= 1;
    }
    ext_bp.wrapping_add(ext_fp).wrapping_add(base_vtotal)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VrrHeadState {
    pub enabled: bool,
    pub stall_locked: bool,
    pub control_flags: u32,
    pub vrr_ext_ns10: u64,
    pub v_total_min: u16,
    pub v_total_max: u16,
    pub min_refresh_milli_hz: u32,
    pub max_refresh_milli_hz: u32,
}

/// CTA-861.3 Dynamic Range and Mastering (HDR10) InfoFrame constants.
pub const CTA861_DRM_INFOFRAME_TYPE: u8 = 0x87;
pub const CTA861_DRM_INFOFRAME_VERSION: u8 = 0x01;
pub const CTA861_DRM_INFOFRAME_PAYLOAD_LEN: u8 = 26;
pub const CTA861_DRM_INFOFRAME_PACKET_LEN: usize = 30;
pub const NV0073_MAX_OD_PACKET_BYTES: u32 = 0x24; // 36 bytes (_nv025553rm)

/// `NV0073_CTRL_SPECIFIC_SET_HDMI_ENABLE_PARAMS` (`0x00730273`, 12 bytes, `_nv025538rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv0073SpecificSetHdmiEnableParams {
    pub sub_device_instance: u32,
    pub display_id: u32,
    pub enable: u8,
    pub pad: [u8; 3],
}

/// `NV0073_CTRL_SPECIFIC_SET_OD_PACKET_PARAMS` (`0x00730288`, 60 bytes, `_nv025553rm`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nv0073SpecificSetOdPacketParams {
    pub sub_device_instance: u32,
    pub display_id: u32,
    pub transmit_control: u32,
    pub packet_size: u32,
    pub head: u32,
    pub b_use_head: u8,
    pub a_packet: [u8; 36],
    pub pad: [u8; 3],
}

impl Default for Nv0073SpecificSetOdPacketParams {
    fn default() -> Self {
        Self {
            sub_device_instance: 0,
            display_id: 0,
            transmit_control: 0,
            packet_size: 0,
            head: 0,
            b_use_head: 0,
            a_packet: [0; 36],
            pad: [0; 3],
        }
    }
}

impl Nv0073SpecificSetOdPacketParams {
    /// Validates OD InfoFrame packet arguments matching `_nv025553rm` bit-for-bit.
    pub const fn validate(&self, num_heads: u32) -> Result<(), u32> {
        if self.display_id == 0 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        if (self.transmit_control as i32) < 0 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        if self.packet_size > NV0073_MAX_OD_PACKET_BYTES {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        if self.b_use_head != 0 && self.head >= num_heads {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        Ok(())
    }
}

/// HDR10 static mastering metadata packed into a 30-byte CTA-861.3 DRM (`0x87`) InfoFrame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hdr10StaticMetadata {
    /// `0` = Traditional Gamma SDR, `2` = SMPTE ST 2084 (PQ / HDR10), `3` = HLG.
    pub eotf: u8,
    /// `0` = Static Metadata Type 1.
    pub metadata_desc_id: u8,
    pub display_primaries_x: [u16; 3],
    pub display_primaries_y: [u16; 3],
    pub white_point_x: u16,
    pub white_point_y: u16,
    pub max_display_mastering_luminance: u16,
    pub min_display_mastering_luminance: u16,
    pub max_cll: u16,
    pub max_fall: u16,
}

impl Hdr10StaticMetadata {
    /// Packs CTA-861.3 DRM InfoFrame (`HB0=0x87, HB1=0x01, HB2=26, PB0=checksum, PB1..PB26`).
    pub const fn pack_cta861_drm_infoframe(&self) -> [u8; CTA861_DRM_INFOFRAME_PACKET_LEN] {
        let mut p = [0u8; CTA861_DRM_INFOFRAME_PACKET_LEN];
        p[0] = CTA861_DRM_INFOFRAME_TYPE;
        p[1] = CTA861_DRM_INFOFRAME_VERSION;
        p[2] = CTA861_DRM_INFOFRAME_PAYLOAD_LEN;
        p[4] = self.eotf & 0x07;
        p[5] = self.metadata_desc_id & 0x07;
        p[6] = self.display_primaries_x[0] as u8;
        p[7] = (self.display_primaries_x[0] >> 8) as u8;
        p[8] = self.display_primaries_y[0] as u8;
        p[9] = (self.display_primaries_y[0] >> 8) as u8;
        p[10] = self.display_primaries_x[1] as u8;
        p[11] = (self.display_primaries_x[1] >> 8) as u8;
        p[12] = self.display_primaries_y[1] as u8;
        p[13] = (self.display_primaries_y[1] >> 8) as u8;
        p[14] = self.display_primaries_x[2] as u8;
        p[15] = (self.display_primaries_x[2] >> 8) as u8;
        p[16] = self.display_primaries_y[2] as u8;
        p[17] = (self.display_primaries_y[2] >> 8) as u8;
        p[18] = self.white_point_x as u8;
        p[19] = (self.white_point_x >> 8) as u8;
        p[20] = self.white_point_y as u8;
        p[21] = (self.white_point_y >> 8) as u8;
        p[22] = self.max_display_mastering_luminance as u8;
        p[23] = (self.max_display_mastering_luminance >> 8) as u8;
        p[24] = self.min_display_mastering_luminance as u8;
        p[25] = (self.min_display_mastering_luminance >> 8) as u8;
        p[26] = self.max_cll as u8;
        p[27] = (self.max_cll >> 8) as u8;
        p[28] = self.max_fall as u8;
        p[29] = (self.max_fall >> 8) as u8;
        let mut sum = 0u8;
        let mut i = 0;
        while i < CTA861_DRM_INFOFRAME_PACKET_LEN {
            if i != 3 {
                sum = sum.wrapping_add(p[i]);
            }
            i += 1;
        }
        p[3] = 0u8.wrapping_sub(sum);
        p
    }

    /// Validates a CTA-861.3 DRM (`0x87`) InfoFrame packet header and checksum.
    pub const fn validate_cta861_drm_infoframe(pkt: &[u8]) -> Result<(), u32> {
        if pkt.len() < CTA861_DRM_INFOFRAME_PACKET_LEN {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        if pkt[0] != CTA861_DRM_INFOFRAME_TYPE
            || pkt[1] != CTA861_DRM_INFOFRAME_VERSION
            || pkt[2] != CTA861_DRM_INFOFRAME_PAYLOAD_LEN
        {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let mut sum = 0u8;
        let mut i = 0;
        while i < CTA861_DRM_INFOFRAME_PACKET_LEN {
            sum = sum.wrapping_add(pkt[i]);
            i += 1;
        }
        if sum != 0 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        Ok(())
    }
}

/// Multi-Head SLI / Mosaic Framelock link verification matching `_nv022997rm`, with NVIDIA's
/// artificial Quadro-only brand gate (`bIsQuadro` in `_nv031431rm` / `_nv022998rm`) UNLOCKED!
///
/// `read_phase_matches` is `[a_to_b_high, a_to_b_low, b_to_a_high, b_to_a_low]`.
pub const fn sli_framelock_pin_toggle_unlocked(
    pin_mask_a: u32,
    pin_mask_b: u32,
    _is_quadro_a: bool,
    _is_quadro_b: bool,
    read_phase_matches: [bool; 4],
) -> u32 {
    // Exact parameter validation from `_nv022997rm`: both masks must be non-zero powers of two.
    if pin_mask_a == 0
        || pin_mask_b == 0
        || ((pin_mask_a - 1) & pin_mask_a) != 0
        || ((pin_mask_b - 1) & pin_mask_b) != 0
    {
        return NV_ERR_INVALID_ARGUMENT;
    }
    // Quadro-only gate from `_nv022998rm` (`pGpu+0x541b` -> `0x56`) is intentionally UNLOCKED:
    // GeForce, Tesla, and Quadro GPUs all execute the 4-phase bidirectional pin toggle check.
    if read_phase_matches[0]
        && read_phase_matches[1]
        && read_phase_matches[2]
        && read_phase_matches[3]
    {
        NV_OK
    } else {
        NV_ERR_INVALID_OPERATION
    }
}

/// Unlocked Framelock / SLI link status query (stock `_nv031431rm` zeros status when `bIsQuadro == 0`;
/// our clean-room driver always returns the true hardware link status regardless of SKU branding).
pub const fn sli_framelock_status_unlocked(
    gpu_present: bool,
    raw_link_flags: u8,
) -> Result<u32, u32> {
    if !gpu_present {
        Err(NV_ERR_INVALID_ARGUMENT)
    } else {
        Ok(raw_link_flags as u32)
    }
}

/// Multi-Head SLI / Mosaic Framelock sync-group state machine (`NV30F1` + `_nv022997rm`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FramelockSyncGroup {
    pub master_gpu_id: u32,
    pub master_head: u8,
    pub slave_gpu_mask: u32,
    pub slave_head_mask: u32,
    pub locked: bool,
    pub house_sync_enabled: bool,
    pub timing_refresh_milli_hz: u32,
}

impl FramelockSyncGroup {
    pub const fn new() -> Self {
        Self {
            master_gpu_id: 0,
            master_head: 0,
            slave_gpu_mask: 0,
            slave_head_mask: 0,
            locked: false,
            house_sync_enabled: false,
            timing_refresh_milli_hz: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn arm_and_lock(
        &mut self,
        master_gpu_id: u32,
        master_head: u8,
        slave_gpu_mask: u32,
        slave_head_mask: u32,
        refresh_milli_hz: u32,
        pin_mask_a: u32,
        pin_mask_b: u32,
    ) -> u32 {
        let rc = sli_framelock_pin_toggle_unlocked(
            pin_mask_a,
            pin_mask_b,
            false,
            false,
            [true, true, true, true],
        );
        if rc != NV_OK {
            self.locked = false;
            return rc;
        }
        self.master_gpu_id = master_gpu_id;
        self.master_head = master_head;
        self.slave_gpu_mask = slave_gpu_mask;
        self.slave_head_mask = slave_head_mask;
        self.timing_refresh_milli_hz = refresh_milli_hz;
        self.locked = true;
        NV_OK
    }
}

// ============================================================================
// Live Display Engine & KMS Channel State Machine (for modeset_ffi + E2E)
// ============================================================================

pub const MAX_DISP_CHANNEL_SLOTS: usize = 64;
pub const MAX_DISP_DMABUF_SLOTS: usize = 8;

/// Size of the CPU-mappable region that belongs to a display channel object.
///
/// NVKMS allocates a display channel with `RM_ALLOC` and then maps the *same*
/// handle with `NV_ESC_RM_MAP_MEMORY` to get the channel's push buffer:
/// `_nv000750kms+0xf9` (`call _nv003178kms` at `0x64a53`) passes
/// `hMemory = *(u32 *)(obj+0x90)` (the handle `_nv002956kms` just handed out and
/// `_nv003172kms` allocated at `0x64a1d`), `offset = 0` (`ecx = 0`) and
/// `length = 0x1000` (`r8d = 0x1000`, `_nv000750kms+0x10b`). The returned
/// linear address is stored at `obj+0x98 + 8*subDeviceIndex` and becomes the
/// push buffer base (`+0xe0`, `+0xe8`). The immediate-channel variant
/// (`_nv003146kms+0x170`) maps `0x88` bytes of the same kind of object, which is
/// a prefix of this one, so one page backs every display channel class.
// The stock core-channel object exposes two regions through the same mapped handle:
// the 0x1000-byte push buffer at offset 0 and the 0x8000-byte ARMed-values region at
// offset 0x1000 (`_nv002887kms`, `_nv003155kms`). Back the whole 0x10000 window.
pub const DISP_CHANNEL_MEM_SIZE: u32 = 0x10000;

/// Bytes of channel memory the stock RM exposes for `rm_class`, or `0` when the
/// class has no CPU-mappable region (only the display channel classes do).
pub const fn disp_channel_mem_size(rm_class: u32) -> u32 {
    if DispChannelClass::from_rm_class(rm_class).is_ok() {
        DISP_CHANNEL_MEM_SIZE
    } else if disp_is_caps_class(rm_class) {
        // Every capability class (including Turing's 0xc573) maps one page so
        // NVKMS can read the ARM/capability image.
        DISP_CAPS_PAGE_SIZE
    } else if matches!(
        rm_class,
        // DispSfUser and DispCapabilities NvDisplay classes: NVKMS maps one page of
        // each to read the capability/ARM bits (`_nv003154kms+0x330` maps 0xc373/0xc673).
        0x9471
            | 0x9571
            | 0xc371
            | 0xc671
            | 0xc771
            | 0xc971
            | 0xca71
            | 0xcb71
            | 0x9473
            | 0x9573
            | 0xc373
            | 0xc673
            | 0xc773
            | 0xc973
            | 0xca73
            | 0xcb73
    ) {
        0x1000
    } else {
        0
    }
}

/// Size of the NvDisplay capability page mapped for the Caps classes.
pub const DISP_CAPS_PAGE_SIZE: u32 = 0x1000;

/// True for the NvDisplay capability classes whose mapped page carries the
/// capability register image (`NVC373_*` / `NVC673_*` offsets).
pub const fn disp_is_caps_class(rm_class: u32) -> bool {
    matches!(
        rm_class,
        0xc373 | 0xc573 | 0xc673 | 0xc773 | 0xc973 | 0xca73 | 0xcb73
    )
}

/// Populates the capability page NVKMS maps at `nvEvoGetCapabilities3()`.
///
/// The stock RM returns an MMIO image of the display capability registers; our
/// emulated object is plain memory, so it must contain the class-header init
/// values or every capability reads as zero. In particular
/// `NVC373_SOR_CLK_CAP_TMDS_MAX` (bits 23:16) drives
/// `nvDpyProbeMaxPixelClock()`: a zero answer caps validation at 0 MHz.
pub fn init_display_caps_page(rm_class: u32, window_mask: u32, page: &mut [u8]) -> bool {
    if !disp_is_caps_class(rm_class) || page.len() < DISP_CAPS_PAGE_SIZE as usize {
        return false;
    }

    // black_box keeps LLVM from turning these stores into a memset call.
    use crate::le::idx::put_u32_opaque as wr;

    // SYS_CAP: advertise the heads/SORs our RM actually enumerates. Claiming
    // more makes NVKMS walk per-head channel slots that were never allocated
    // (`_nv003215kms` power-down path) and dereference NULL.
    wr(page, 0x000, 0x0000_0101); // head 0 + SOR 0
                                  // SYS_CAPB: the same windows the allocator
                                  // accepts and the NV0073 assignment reply
                                  // exposes; zero means the default 0xff.
    wr(
        page,
        0x004,
        if window_mask != 0 { window_mask } else { 0xff },
    );

    // Ampere and newer expose HDMI FRL through SOR_CAP bit 28.
    let hdmi_frl = matches!(rm_class, 0xc673 | 0xc773 | 0xc973 | 0xca73 | 0xcb73);
    let sor_cap = (1u32 << 8) | if hdmi_frl { 1u32 << 28 } else { 0 };
    // SOR_CLK_CAP: DP_MAX 54 (540 MHz), TMDS_MAX 60 (600 MHz), LVDS off.
    let sor_clk = 0x36 | (0x3c << 16);

    let mut i = 0;
    while i < 4 {
        // HEAD_CLK_CAP: PCLK_MAX 133 (1.33 GHz).
        wr(page, 0x5e8 + i * 4, 0x85);
        wr(page, 0x144 + i * 8, sor_cap);
        wr(page, 0x608 + i * 4, sor_clk);
        i += 1;
    }
    true
}

/// Byte offset of the push-buffer PUT inside a display channel's CPU-mapped
/// page (the page `NV_ESC_RM_MAP_MEMORY` of the channel object returns).
///
/// `_nv002731kms+0x58`/`+0x64` (`0x42bc8` loads `chan+0x98[subDevice]`,
/// `0x42bd4` stores `put - pushBufferBase` there) writes offset `0x00` of that
/// page for every subdevice, after `sfence`. Nothing else in the page header is
/// written by NVKMS.
pub const DISP_CHANNEL_PUT_OFFSET: u32 = 0x00;
/// Byte offset of the engine-written GET (completion progress) in the same page.
///
/// `_nv002887kms+0x60` (`0x42dc0`) and `_nv002891kms+0x52` (`0x42ce2`) load
/// `*(u64 *)(chan+0x98[i])` and poll the `u32` at `+0x04`; `_nv002887kms`
/// compares it with `put - base` (`chan+0xf4` is the last value it kicked) and
/// `_nv002891kms` returns "idle" once it equals `chan+0xf4`. The display engine
/// is the only writer of this word, from its own completion path.
pub const DISP_CHANNEL_GET_OFFSET: u32 = 0x04;
/// First byte of the push buffer proper in the channel page: the two progress
/// words are followed by the method stream.
pub const DISP_CHANNEL_PB_OFFSET: u32 = 0x08;
/// Usable push-buffer bytes NVKMS programs into `chan+0xf0`
/// (`_nv000750kms+0x22d`: `movq $0xfd0,0xf0(chan)`, and `+0x238`:
/// `movl $0x3f2,0xf8(chan)` = 1010 words), with the end pointer (`chan+0xe8`)
/// at `base + 0xff8` (`+0x24a`). `0xfd0` bytes of methods + the `0x8`-byte
/// header leave the last `0x28` bytes of the `0x1000`-byte page unused.
pub const DISP_CHANNEL_PB_SIZE: u32 = 0x0fd0;

/// `NVC370_CTRL_CMD_*` (`0xc370_0104`, 20-byte params): the display core
/// channel idle query that NVKMS sends after every push.
///
/// `_nv002846kms` (the per-chip display HAL entry `+0x108` of the table
/// `_nv002652kms` installs at `dev+0xc20`, `.rodata+0x29580` for the `0xcc70`
/// chip family) is the only modeset caller: it fills
/// `{subDevice, *(u64 *)(chan+0x8), 0}` into a 0x14-byte block, sends the
/// control to the device handle `dev+0xc0`, and reads the trailing word back.
/// `_nv003155kms+0x68` treats a returned `1` as "engine is idle" and exits its
/// 200 s wait loop (`0xbebc200` us); any other value keeps it yielding.
pub const NVC370_CTRL_CMD_CHANNEL_IDLE: u32 = 0xc370_0104;

/// `NVC370_CTRL_CMD_*` channel-idle params (`0xc370_0104`, 20 bytes).
///
/// REA of `_nv002846kms`: `+0x00` is the subdevice index, `+0x04..+0x0c` the
/// first eight bytes of `nvkms_chan` copied as one 64-bit store (the channel
/// class in the low word, which the RM only uses for logging), `+0x0c` is
/// zeroed, and `+0x10` is the answer: `1` = idle. The pair is modelled as two
/// words so the C layout stays exactly 0x14 bytes without packing.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nvc370ChannelIdleParams {
    pub sub_device: u32,
    /// Low word of the opaque `nvkms_chan+0x8` value (the channel class id).
    pub channel_lo: u32,
    /// High word of the same value.
    pub channel_hi: u32,
    pub reserved: u32,
    /// `1` when the engine consumed everything the CPU put, `0` otherwise.
    pub status: u32,
}

/// Offset of NVKMS's display notification surface inside a display channel's
/// CPU-mapped window.
///
/// `_nv000750kms` allocates the per-subdevice notification descriptors and
/// `_nv003170kms` stores the surface linear address returned by the display HAL
/// (entry `+0x1d8`, `_nv000167kms` -> `_nv002680kms`) at `desc+0x38+subdev*8`.
/// The emulated RM backs that surface with the `0x8000`-byte region at offset
/// `0x1000` of the same channel object (`DISP_CHANNEL_MEM_SIZE == 0x10000`).
pub const DISP_NOTIFY_SURFACE_OFFSET: u32 = 0x1000;
/// Size of the notification surface region (`0x1000..0x9000` of the window).
pub const DISP_NOTIFY_SURFACE_SIZE: u32 = 0x8000;
/// Distance between consecutive notification slots.
///
/// `_nv002929kms` (display HAL `+0xc8`, the NvDisplay wait) receives a slot
/// index in `esi` and does `shl $2,%esi` before `_nv000172kms` indexes the
/// surface with `[... + index*4]`, so one slot is `4` dwords = `0x10` bytes.
pub const DISP_NOTIFY_SLOT_STRIDE: u32 = 0x10;
/// Highest slot index NVKMS hands out during a device-alloc commit.
///
/// `_nv002784kms` allocates a slot as `1 + subdev*4 + window` while scanning at
/// most four free descriptors per subdevice, so for four subdevices the slots
/// are `1..=16` (plus slot `0`, used directly by `_nv000707kms`).
pub const DISP_NOTIFY_SLOT_MAX: u32 = 16;

/// NvDisplay (Volta and later, including GA10x `0xc670`) completion code.
///
/// `_nv002929kms` waits on
/// `(word & ((0xffffffff >> ((~0x1f & 0x1f) + (0x1e & 0x1f))) << 0x1e)) ==
///  (2 << 0x1e)`, i.e. mask `0xc0000000` and expected `0x80000000`
/// (bits 31:30 = `0b10`). `_nv000172kms` logs
/// `"Lost display notification (%d:0x%08x); continuing."` and writes this same
/// expected value into the word when the 3 s timeout (`0x2dc6c0` us) expires,
/// which is the failure this constant fixes.
pub const DISP_NOTIFY_NVDISP_DONE: u32 = 0x8000_0000;
/// EVO (Maxwell/Pascal) completion code: bit 0 set.
///
/// `_nv000393kms` (HAL `+0xc8`) and `_nv000197kms` (`HAL +0x60`, notification
/// index 4) call `_nv002930kms` with `edx=0, ecx=0, r8d=1`, giving mask `0x1`
/// and expected `0x1`.
pub const DISP_NOTIFY_EVO_DONE: u32 = 0x0000_0001;
/// EVO notification word index 0 (`_nv000393kms`): surface byte offset `0x1000`.
pub const DISP_NOTIFY_EVO_WORD0_OFFSET: u32 = DISP_NOTIFY_SURFACE_OFFSET;
/// EVO notification word index 4 (`_nv000197kms`): `surface + 4*4`.
pub const DISP_NOTIFY_EVO_WORD4_OFFSET: u32 = DISP_NOTIFY_SURFACE_OFFSET + 4 * 4;

/// Forward distance from `from` to `to` on the push-buffer ring, or `None`
/// when either offset is outside the ring. Computed without subtracting first,
/// so a span that crosses zero keeps its true length.
pub fn ring_forward(from: u32, to: u32) -> Option<u32> {
    if from >= DISP_CHANNEL_PB_SIZE || to >= DISP_CHANNEL_PB_SIZE {
        return None;
    }
    Some(if to >= from {
        to - from
    } else {
        DISP_CHANNEL_PB_SIZE - (from - to)
    })
}

/// Completion value the display engine posts to a notification slot for
/// `family`.
pub const fn disp_notify_complete_value(family: ArchFamily) -> u32 {
    match family {
        ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal => DISP_NOTIFY_EVO_DONE,
        _ => DISP_NOTIFY_NVDISP_DONE,
    }
}

/// Byte offset of notification slot `slot` inside a channel window.
pub const fn disp_notify_slot_offset(slot: u32) -> u32 {
    DISP_NOTIFY_SURFACE_OFFSET + slot * DISP_NOTIFY_SLOT_STRIDE
}

/// Publishes the display engine's completion notification(s) into a channel's
/// notification surface (`surface` = the `0x8000` bytes at
/// [`DISP_NOTIFY_SURFACE_OFFSET`], indexed in `u32` words).
///
/// NVKMS clears the word (HAL `+0xb8`, `_nv002842kms` -> `_nv003285kms`, value
/// `0`) immediately before it kicks the push buffer and then polls it (HAL
/// `+0xc8`, `_nv002929kms`/`_nv002930kms`) with `nvkms_yield`. A service pass
/// can therefore run between "slot cleared" and "push exists"; publishing DONE
/// into a slot with no consumed push would let the waiter accept a stale
/// completion. `completed_slots` names exactly the slots whose pushes this pass
/// consumed (bit per slot); every other slot is left untouched.
pub fn disp_notify_publish(surface: &mut [u32], family: ArchFamily, completed_slots: u32) {
    if disp_notify_complete_value(family) == DISP_NOTIFY_EVO_DONE {
        // The two EVO waiters poll independent words: `_nv000393kms` waits on
        // word 0 (slot bit 0) and `_nv000197kms` on word 4 (slot bit 1).
        // Completing both from bit 0 would wake the word-4 waiter early.
        if completed_slots & 1 != 0 && !surface.is_empty() {
            surface[0] = DISP_NOTIFY_EVO_DONE;
        }
        if completed_slots & 2 != 0 && surface.len() > 4 {
            surface[4] = DISP_NOTIFY_EVO_DONE;
        }
        return;
    }
    // NvDisplay: slots 0..=16, each slot is 4 words. Slot 1 (offset 0x10) is
    // the first word `_nv002784kms` arms during `nvKmsAllocDevice`.
    let mut slot = 0u32;
    while slot <= DISP_NOTIFY_SLOT_MAX {
        if completed_slots & (1u32 << slot) == 0 {
            slot += 1;
            continue;
        }
        let index = (slot * 4) as usize;
        if index >= surface.len() {
            break;
        }
        surface[index] = DISP_NOTIFY_NVDISP_DONE;
        slot += 1;
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DispChannelSlot {
    pub active: bool,
    /// RM client that owns this handle. RM handles are per-client, so the same
    /// numeric handle in two clients names two different objects.
    pub client: u32,
    /// True when the slot was allocated through the handle-only API without an
    /// RM client (tests/internal). Scoped `_for` lookups never match it: the
    /// wildcard sentinel is an owner identity here, not a lookup wildcard.
    pub internal: bool,
    /// GPU whose display engine owns this slot. Meaningful only when
    /// `gpu_assigned` is true; a freshly allocated slot starts unowned.
    pub gpu: u32,
    /// True once [`DisplayEngineState::set_channel_gpu_for`] recorded an owner.
    /// Kept separate from `gpu` so GPU ID 0 is distinguishable from "not yet
    /// assigned", which the per-GPU drain must not treat as its own.
    pub gpu_assigned: bool,
    pub h_object: u32,
    /// Monotonic allocation id for this slot lifetime. RM handles are per
    /// client and may be recycled, so `(client, h_object)` alone does not
    /// identify a channel instance; deferred completions key on this too.
    pub alloc_seq: u64,
    pub rm_class: u32,
    pub channel_num: u32,
    pub user_area_offset: u32,
    pub user_area_size: u32,
    pub put_offset: u32,
    pub get_offset: u32,
    /// Monotonic count of PUTs recorded by CPU kicks (`channel_put*`).
    pub kick_seq: u64,
    /// `kick_seq` value of the last completion observed while the engine was
    /// idle. A late sample after that point is stale, not a new kick.
    pub completed_seq: u64,
    pub active_surface_handle: u32,
    pub commit_count: u32,
    pub page_flip_count: u32,
    /// CPU (kernel linear) address of the channel's [`DISP_CHANNEL_MEM_SIZE`]
    /// bytes, as `NV_ESC_RM_MAP_MEMORY` returns it to NVKMS. `0` = no backing.
    pub mem_kva: u64,
    /// Bus address of the same buffer, for the display engine's push buffer
    /// base register once the channel is programmed.
    pub mem_bus: u64,
    /// Bytes of backing at `mem_kva`/`mem_bus`; `0` when the slot has none.
    pub mem_size: u32,
    /// Opaque owner token of the backing allocation, released on `FREE`.
    pub mem_alloc: u64,
}

/// Compact zero-allocation display engine & KMS channel state machine.
#[derive(Clone, Copy, Debug)]
pub struct DisplayEngineState {
    pub family: ArchFamily,
    pub num_heads: u32,
    pub active_head_mask: u32,
    /// Displays driven by a completed modeset (bit per display index), taken
    /// from the routing map (every connected display routes to head 0 on the
    /// emulated one-head SKU); zero until the first modeset.
    pub active_display_mask: u32,
    /// True once this model has applied a modeset (`modeset_head`). Until then
    /// SYSTEM_GET_ACTIVE has no basis to answer authoritatively and reports
    /// NOT_SUPPORTED instead of an invented "no displays".
    pub modeset_seen: bool,
    pub window_mask: u32,
    pub connected_display_mask: u32,
    pub edid_len: u16,
    pub edid_data: [u8; 256],
    pub channels: [DispChannelSlot; MAX_DISP_CHANNEL_SLOTS],
    /// Next channel allocation id (zero is reserved for "no channel").
    pub next_alloc_seq: u64,
    pub sor_seq_ctl: [u32; 4],
    pub head_ctrl: [u32; 4],
    pub raster_active: [u32; 4],
    pub dp_mst: DpMstTopologyState,
    pub vrr: [VrrHeadState; 4],
    pub hdmi_enabled_mask: u32,
    pub hdr10_active_mask: u32,
    pub last_infoframe_len: u8,
    pub last_infoframe: [u8; 36],
    pub framelock: FramelockSyncGroup,
    /// Sticky `NV2080` display-power flag (`_nv058354rm` subdevice `+0x6b1`).
    pub disp_power_enabled: bool,
    pub dmabufs: [drm_gem::NvDmaBufExportMetadata; MAX_DISP_DMABUF_SLOTS],
    pub dmabuf_active: [bool; MAX_DISP_DMABUF_SLOTS],
}

impl DisplayEngineState {
    pub const fn new_headless() -> Self {
        Self {
            family: ArchFamily::Volta,
            num_heads: 0,
            active_head_mask: 0,
            active_display_mask: 0,
            modeset_seen: false,
            window_mask: 0,
            connected_display_mask: 0,
            edid_len: 0,
            edid_data: [0; 256],
            next_alloc_seq: 1,
            channels: [DispChannelSlot {
                active: false,
                client: 0,
                internal: false,
                gpu: 0,
                gpu_assigned: false,
                h_object: 0,
                alloc_seq: 0,
                rm_class: 0,
                channel_num: 0,
                user_area_offset: 0,
                user_area_size: 0,
                put_offset: 0,
                get_offset: 0,
                kick_seq: 0,
                completed_seq: 0,
                active_surface_handle: 0,
                commit_count: 0,
                page_flip_count: 0,
                mem_kva: 0,
                mem_bus: 0,
                mem_size: 0,
                mem_alloc: 0,
            }; MAX_DISP_CHANNEL_SLOTS],
            sor_seq_ctl: [0; 4],
            head_ctrl: [0; 4],
            raster_active: [0; 4],
            dp_mst: DpMstTopologyState::new(),
            vrr: [VrrHeadState {
                enabled: false,
                stall_locked: false,
                control_flags: 0,
                vrr_ext_ns10: 0,
                v_total_min: 0,
                v_total_max: 0,
                min_refresh_milli_hz: 0,
                max_refresh_milli_hz: 0,
            }; 4],
            hdmi_enabled_mask: 0,
            hdr10_active_mask: 0,
            last_infoframe_len: 0,
            last_infoframe: [0; 36],
            framelock: FramelockSyncGroup::new(),
            disp_power_enabled: false,
            dmabufs: [drm_gem::NvDmaBufExportMetadata {
                gpu_id: 0,
                gem_handle: 0,
                rm_memory_handle: 0,
                object_type: 0,
                phys_addr: 0,
                size_bytes: 0,
                pitch_bytes: 0,
                page_kind: 0,
                block_linear: 0,
                compressible: 0,
                scanout_capable: 0,
                read_only: 0,
            }; MAX_DISP_DMABUF_SLOTS],
            dmabuf_active: [false; MAX_DISP_DMABUF_SLOTS],
        }
    }

    /// Configures a display-enabled synthetic or live SKU with `num_heads`, `window_mask`,
    /// `connected_display_mask`, and optional EDID payload.
    pub fn configure_display(
        &mut self,
        family: ArchFamily,
        num_heads: u32,
        window_mask: u32,
        connected_display_mask: u32,
        edid: &[u8],
    ) {
        self.family = family;
        self.num_heads = num_heads.min(4);
        self.active_head_mask = if self.num_heads == 0 {
            0
        } else {
            (1u32 << self.num_heads) - 1
        };
        self.window_mask = window_mask;
        self.connected_display_mask = connected_display_mask;
        let n = edid.len().min(self.edid_data.len());
        let mut i = 0;
        while i < n {
            self.edid_data[i] = core::hint::black_box(edid[i]);
            i += 1;
        }
        self.edid_len = n as u16;
    }

    /// Validates the display selector the stock callers place in `params[0]` of
    /// the `NV0073` queries.
    ///
    /// `_nv003169kms+0x4e2` (`0x67392`) stores the loop index over the
    /// connected-display pointer array (`dev+0x290`, count `dev+0x288` copied to
    /// `dev+0x2dc`) into `dpy+0x2940`.
    /// `_nv002747kms+0x40` passes that word as `params[0]`. The array is dense over
    /// connected displays, so the selector is a `0..count-1` index, not a bit.
    pub fn display_selector_valid(&self, selector: u32) -> bool {
        let mut count = 0u32;
        let mut mask = self.connected_display_mask;
        while mask != 0 {
            count += mask & 1;
            mask >>= 1;
        }
        selector < count
    }

    /// True when `display_id` (a single display bit) names a display this
    /// subdevice can drive.
    ///
    /// The class `+0xd78` op returns the display mask, and
    /// `_nv025509rm+0x6a` ANDs it with `params[4]`. NVKMS builds that word as
    /// `1 << displayId`, where `displayId` is the dense connected-display index
    /// the same callers store in `dpy+0x2940`, so accept either the connector bit
    /// from [`Self::connected_display_mask`] or a bit position inside the
    /// connected-display count.
    pub fn display_bit_valid(&self, display_id: u32) -> bool {
        if display_id == 0 || (display_id & display_id.wrapping_sub(1)) != 0 {
            return false;
        }
        if (self.connected_display_mask & display_id) != 0 {
            return true;
        }
        let mut index = 0u32;
        let mut bit = display_id;
        while (bit & 1) == 0 {
            bit >>= 1;
            index += 1;
        }
        self.display_selector_valid(index)
    }

    /// Handles `NV2080` subdevice control `0x20803d01` (`_nv058354rm`
    /// @`0xd764c0`, method-table entry `.rodata` `0x5dccc30`, `paramSize = 4`).
    ///
    /// The single input word is an enum: `1` = display power off, `2` = display
    /// power on. The RM mirrors the request into a sticky flag (subdevice
    /// `+0x6b1`) and rejects a repeated enable or a disable while already off
    /// with `NV_ERR_INVALID_ARGUMENT`, which is exactly what stock
    /// `nvidia-modeset` provokes during teardown (`_nv003215kms` @`0x68c30`
    /// sends `2` on the enable path and `1` on the disable path).
    pub fn handle_disp_power_ctrl(&mut self, value: u32) -> u32 {
        match value {
            // The RM rejects a repeated transition (`subdevice +0x6b1` sticky
            // bit); match that status instead of hiding a caller-side bug.
            2 => {
                if self.disp_power_enabled {
                    return NV_ERR_INVALID_ARGUMENT;
                }
                self.disp_power_enabled = true;
                NV_OK
            }
            1 => {
                if !self.disp_power_enabled {
                    return NV_ERR_INVALID_ARGUMENT;
                }
                self.disp_power_enabled = false;
                NV_OK
            }
            // Diagnostic encoding: the status surfaces in the bridge trace so an
            // unexpected selector can be identified without a debug print.
            _ => 0x1000 | (value & 0xfff),
        }
    }

    /// Allocates a Display RM object (`DispCommon`, `DispSfUser`, `OBJDISP`, or any
    /// Core/Window/WindowImm/Cursor/Overlay channel), computing exact channel numbers and
    /// user-area BAR0 offsets.
    pub fn alloc_object(
        &mut self,
        h_object: u32,
        rm_class: u32,
        instance: u32,
        initial_put: u32,
    ) -> Result<DispChannelSlot, u32> {
        self.alloc_object_owned(None, h_object, rm_class, instance, initial_put)
    }

    /// Internal owner identity for handle-only allocations. This is never a
    /// lookup wildcard: exact `_for` lookups compare real client IDs only.
    pub const ANY_CLIENT: u32 = u32::MAX;

    /// [`Self::alloc_object`] scoped to one RM client: RM handles are per-client,
    /// so the same handle number in two clients is two different objects.
    pub fn alloc_object_for(
        &mut self,
        client: u32,
        h_object: u32,
        rm_class: u32,
        instance: u32,
        initial_put: u32,
    ) -> Result<DispChannelSlot, u32> {
        self.alloc_object_owned(Some(client), h_object, rm_class, instance, initial_put)
    }

    fn alloc_object_owned(
        &mut self,
        owner: Option<u32>,
        h_object: u32,
        rm_class: u32,
        instance: u32,
        initial_put: u32,
    ) -> Result<DispChannelSlot, u32> {
        if h_object == 0 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let internal = owner.is_none();
        let client = owner.unwrap_or(Self::ANY_CLIENT);
        let mut free_idx = MAX_DISP_CHANNEL_SLOTS;
        let mut i = 0;
        while i < MAX_DISP_CHANNEL_SLOTS {
            if self.channels[i].active
                && self.channels[i].h_object == h_object
                && self.channels[i].internal == internal
                && self.channels[i].client == client
            {
                return Err(NV_ERR_INVALID_STATE);
            }
            if !self.channels[i].active && free_idx == MAX_DISP_CHANNEL_SLOTS {
                free_idx = i;
            }
            i += 1;
        }
        if free_idx == MAX_DISP_CHANNEL_SLOTS {
            return Err(NV_ERR_GENERIC);
        }

        let (ch_num, area) = if let Ok(cls) = DispChannelClass::from_rm_class(rm_class) {
            let is_nvdisp = !matches!(
                self.family,
                ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal
            );
            // The legacy EVO channel classes keep EVO numbering on every family: NVKMS
            // allocates 0x927c base channels per head even on NvDisplay
            // (`_nv003145kms+0x6e` loops `dev+0x25c` heads), while the NvDisplay
            // numbering rule (`_nv025217rm`) rejects that class.
            let is_evo_class = matches!(rm_class, 0x917a | 0x917b | 0x917e | 0x927c);
            if is_nvdisp && !is_evo_class {
                let hmask = if self.active_head_mask != 0 {
                    self.active_head_mask
                } else {
                    0xf
                };
                let wmask = if self.window_mask != 0 {
                    self.window_mask
                } else {
                    0xff
                };
                let n = nvdisp_v0300_channel_num(cls, instance, hmask, wmask)?;
                (n, nvdisp_user_area(cls, n))
            } else {
                let n = match self.family {
                    ArchFamily::Maxwell1 => evo_v0201_channel_num(cls, instance)?,
                    _ => evo_v0205_channel_num(cls, instance)?,
                };
                (n, evo_user_area(n))
            }
        } else if matches!(
            rm_class,
            0x9471 | 0x9571 | 0xc371 | 0xc671 | 0xc771 | 0xc971 | 0xca71 | 0xcb71
        ) {
            (0, disp_sf_user_area(self.family))
        } else {
            (0, DispUserArea { offset: 0, size: 0 })
        };

        let slot = DispChannelSlot {
            active: true,
            client,
            internal,
            gpu: 0,
            gpu_assigned: false,
            h_object,
            alloc_seq: self.next_alloc_seq,
            rm_class,
            channel_num: ch_num,
            user_area_offset: area.offset,
            user_area_size: area.size,
            put_offset: initial_put,
            get_offset: initial_put,
            kick_seq: 0,
            completed_seq: 0,
            active_surface_handle: 0,
            commit_count: 0,
            page_flip_count: 0,
            mem_kva: 0,
            mem_bus: 0,
            mem_size: 0,
            mem_alloc: 0,
        };
        self.next_alloc_seq = self.next_alloc_seq.wrapping_add(1).max(1);
        self.channels[free_idx] = slot;
        Ok(slot)
    }

    /// Commits a pushbuffer update (and optional atomic page-flip surface handle) on an
    /// allocated display channel.
    pub fn commit_channel(
        &mut self,
        h_object: u32,
        new_put_offset: u32,
        surface_handle: u32,
    ) -> Result<DispChannelSlot, u32> {
        let Some(index) = self.unique_channel_index(h_object) else {
            return Err(NV_ERR_INVALID_ARGUMENT);
        };
        let slot = &mut self.channels[index];
        slot.put_offset = new_put_offset;
        slot.get_offset = new_put_offset;
        // A commit is a kick the engine has already executed: mark it
        // completed so a later late sample cannot be mistaken for new work.
        slot.kick_seq = slot.kick_seq.wrapping_add(1);
        slot.completed_seq = slot.kick_seq;
        slot.commit_count = slot.commit_count.wrapping_add(1);
        if surface_handle != 0 {
            slot.active_surface_handle = surface_handle;
            slot.page_flip_count = slot.page_flip_count.wrapping_add(1);
        }
        Ok(*slot)
    }

    /// Publishes the display engine's completion progress for `h_object`.
    ///
    /// This is the value the hardware writes into the channel page's GET word
    /// ([`DISP_CHANNEL_GET_OFFSET`]) once it has executed the methods the CPU
    /// put into the push buffer: NVKMS's push chain writes the PUT byte offset
    /// to `page+0x00` and then polls `page+0x04` until the engine catches up
    /// (`_nv002887kms` for buffer space, `_nv002891kms` and the
    /// [`NVC370_CTRL_CMD_CHANNEL_IDLE`] query for idle). `put` is the word read
    /// back from `page+0x00`; recording it with [`Self::channel_put`] first lets
    /// [`Self::engine_idle`] distinguish "CPU advanced, engine has not run" from
    /// "engine caught up".
    ///
    /// Returns the word to store at `page+0x04`, or `None` when `h_object` is
    /// not a live channel or has no CPU-mapped backing (nothing to publish to).
    /// The emulated engine executes instantly. Callers that hand a PUT newer
    /// than the last [`Self::channel_put`]/[`Self::channel_put_for`] must record
    /// it first (the display tick does): while a push is outstanding, a
    /// completion only advances GET and leaves the pending PUT untouched.
    pub fn engine_progress(&mut self, h_object: u32, put: u32) -> Option<u32> {
        let index = self.unique_channel_index(h_object)?;
        let seq = self.channels[index].kick_seq;
        self.engine_progress_at(index, put, seq)
    }

    /// [`Self::engine_progress`] scoped to one RM client.
    pub fn engine_progress_for(&mut self, client: u32, h_object: u32, put: u32) -> Option<u32> {
        let index = self.channel_index_from(client, h_object)?;
        // A caller that just read the page completes the current sample.
        let seq = self.channels[index].kick_seq;
        self.engine_progress_at(index, put, seq)
    }

    /// [`Self::engine_progress`] for a sample captured with a specific kick
    /// generation (see [`Self::kick_generation`]). A retained sample from an
    /// earlier ring lap is rejected even when its offset matches the current
    /// PUT, while the current kick at that offset still completes.
    pub fn engine_progress_sampled(
        &mut self,
        h_object: u32,
        put: u32,
        sample_seq: u64,
    ) -> Option<u32> {
        let index = self.unique_channel_index(h_object)?;
        self.engine_progress_at(index, put, sample_seq)
    }

    /// [`Self::engine_progress_sampled`] scoped to one RM client.
    pub fn engine_progress_sampled_for(
        &mut self,
        client: u32,
        h_object: u32,
        put: u32,
        sample_seq: u64,
    ) -> Option<u32> {
        let index = self.channel_index_from(client, h_object)?;
        self.engine_progress_at(index, put, sample_seq)
    }

    /// Current kick generation of a live channel, captured together with a
    /// page PUT sample and passed back to [`Self::engine_progress_sampled`].
    pub fn kick_generation(&self, h_object: u32) -> Option<u64> {
        let index = self.unique_channel_index(h_object)?;
        Some(self.channels[index].kick_seq)
    }

    /// [`Self::kick_generation`] scoped to one RM client.
    pub fn kick_generation_for(&self, client: u32, h_object: u32) -> Option<u64> {
        let index = self.channel_index_from(client, h_object)?;
        Some(self.channels[index].kick_seq)
    }

    fn engine_progress_at(&mut self, index: usize, put: u32, sample_seq: u64) -> Option<u32> {
        let slot = &mut self.channels[index];
        if slot.mem_size < DISP_CHANNEL_MEM_SIZE {
            return None;
        }
        // A PUT is a byte offset inside the push-buffer ring; ignore a sample
        // outside it instead of corrupting the offsets.
        if put >= DISP_CHANNEL_PB_SIZE {
            return Some(slot.get_offset);
        }
        if slot.get_offset == slot.put_offset {
            // Idle: a completion only represents new work when it was captured
            // for the kick recorded since the last idle completion. This
            // separates a late sample from a genuine new kick after idle,
            // including a wraparound (0xfc8 -> 0); offset comparison alone
            // cannot tell them apart.
            if sample_seq == slot.kick_seq && slot.kick_seq != slot.completed_seq {
                slot.put_offset = put;
                slot.get_offset = put;
                slot.completed_seq = slot.kick_seq;
            }
            return Some(slot.get_offset);
        }
        // A sample from an earlier lap (at or before the last completed kick)
        // is stale even if its offset falls inside the current pending span.
        if sample_seq <= slot.completed_seq {
            return Some(slot.get_offset);
        }
        // A push is outstanding: a completion may only advance GET within the
        // pending [GET, PUT] span, measured on the ring itself (no 32-bit
        // wrap before the modulus).
        let Some(to_sample) = ring_forward(slot.get_offset, put) else {
            return Some(slot.get_offset);
        };
        let Some(to_put) = ring_forward(slot.get_offset, slot.put_offset) else {
            return Some(slot.get_offset);
        };
        if to_sample <= to_put {
            slot.get_offset = put;
            if slot.get_offset == slot.put_offset {
                slot.completed_seq = slot.kick_seq;
            }
        }
        Some(slot.get_offset)
    }

    /// Records the PUT word the CPU wrote into `page+0x00` without running the
    /// engine. Returns the recorded value, or `None` when `h_object` has no
    /// CPU-mapped page. Between this call and [`Self::engine_progress`] the
    /// channel is not idle, exactly like real hardware with a pending push.
    pub fn channel_put(&mut self, h_object: u32, put: u32) -> Option<u32> {
        let index = self.unique_channel_index(h_object)?;
        if self.channels[index].mem_size < DISP_CHANNEL_MEM_SIZE {
            return None;
        }
        if !self.record_kick(index, put) {
            return None;
        }
        Some(put)
    }

    /// Records a PUT and bumps the kick generation only when the offset
    /// actually advances (a repeated tick with the same page value is not new
    /// work). Returns false for a value outside the push-buffer ring.
    fn record_kick(&mut self, index: usize, put: u32) -> bool {
        if put >= DISP_CHANNEL_PB_SIZE {
            return false;
        }
        let slot = &mut self.channels[index];
        if slot.put_offset != put {
            slot.put_offset = put;
            slot.kick_seq = slot.kick_seq.wrapping_add(1);
        }
        true
    }

    /// [`Self::channel_put`] scoped to one RM client, so a handle allocated by
    /// several clients records the PUT on the client being serviced.
    pub fn channel_put_for(&mut self, client: u32, h_object: u32, put: u32) -> Option<u32> {
        let index = self.channel_index_from(client, h_object)?;
        if self.channels[index].mem_size < DISP_CHANNEL_MEM_SIZE {
            return None;
        }
        if !self.record_kick(index, put) {
            return None;
        }
        Some(put)
    }

    /// Bring-up diagnostic: `(h_object, put, get, mem_size)` for an active slot.
    pub fn diag_channel(&self, index: usize) -> Option<(u32, u32, u32, u32)> {
        if index >= MAX_DISP_CHANNEL_SLOTS {
            return None;
        }
        let slot = &self.channels[index];
        if !slot.active {
            return None;
        }
        Some((
            slot.h_object,
            slot.put_offset,
            slot.get_offset,
            slot.mem_size,
        ))
    }

    /// Bring-up diagnostic: kernel VA and recorded backing size for active
    /// slot `index`, so a bounded dump can never read past the allocation.
    pub fn diag_channel_backing(&self, index: usize) -> Option<(u64, u32)> {
        if index >= MAX_DISP_CHANNEL_SLOTS {
            return None;
        }
        let slot = &self.channels[index];
        if !slot.active || slot.mem_kva == 0 || slot.mem_size == 0 {
            return None;
        }
        Some((slot.mem_kva, slot.mem_size))
    }

    /// Bring-up diagnostic: kernel VA of the backing page for active slot `index`.
    pub fn diag_channel_kva(&self, index: usize) -> Option<u64> {
        if index >= MAX_DISP_CHANNEL_SLOTS {
            return None;
        }
        let slot = &self.channels[index];
        if !slot.active || slot.mem_kva == 0 {
            return None;
        }
        Some(slot.mem_kva)
    }

    /// True when the engine has caught up with the CPU on `h_object`
    /// (`get == put`), i.e. the answer to [`NVC370_CTRL_CMD_CHANNEL_IDLE`] for
    /// that channel. `None` when the handle is not a live channel.
    pub fn engine_idle(&self, h_object: u32) -> Option<bool> {
        let index = self.unique_channel_index(h_object)?;
        Some(self.channels[index].get_offset == self.channels[index].put_offset)
    }

    /// [`Self::engine_idle`] scoped to one RM client.
    pub fn engine_idle_for(&self, client: u32, h_object: u32) -> Option<bool> {
        let index = self.channel_index_from(client, h_object)?;
        Some(self.channels[index].get_offset == self.channels[index].put_offset)
    }

    /// True when every channel with CPU-mapped backing is idle, which is what
    /// the display engine reports to NVKMS's idle query. An engine with no
    /// backed channel has no outstanding work and is idle.
    pub fn engine_all_idle(&self) -> bool {
        let mut i = 0;
        while i < MAX_DISP_CHANNEL_SLOTS {
            let slot = &self.channels[i];
            if slot.active
                && slot.mem_size >= DISP_CHANNEL_MEM_SIZE
                && slot.get_offset != slot.put_offset
            {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Fills `out` with the handles of every live channel that has a CPU-mapped
    /// page, in slot order, and returns the count. The caller reads each page's
    /// PUT word and publishes it through [`Self::engine_progress`].
    /// Handle of the backed channel at slot `index`, if any. Index-based so the
    /// kernel service loop needs no stack array (a 64-slot `[u32; N]` makes LLVM emit
    /// a `memset` GOT relocation).
    pub fn backed_channel_handle_at(&self, index: usize) -> Option<u32> {
        if index >= MAX_DISP_CHANNEL_SLOTS {
            return None;
        }
        let slot = &self.channels[index];
        if slot.active && slot.mem_size >= DISP_CHANNEL_MEM_SIZE {
            Some(slot.h_object)
        } else {
            None
        }
    }

    /// Client of the backed channel at slot `index`, for the service loop's
    /// client-scoped [`Self::engine_progress_for`] lookup.
    pub fn backed_channel_client_at(&self, index: usize) -> u32 {
        if index >= MAX_DISP_CHANNEL_SLOTS {
            return Self::ANY_CLIENT;
        }
        self.channels[index].client
    }

    pub fn backed_channel_handles(&self, out: &mut [u32; MAX_DISP_CHANNEL_SLOTS]) -> usize {
        let mut n = 0;
        let mut i = 0;
        while i < MAX_DISP_CHANNEL_SLOTS {
            let slot = &self.channels[i];
            if slot.active && slot.mem_size >= DISP_CHANNEL_MEM_SIZE {
                out[n] = slot.h_object;
                n += 1;
            }
            i += 1;
        }
        n
    }

    /// True when at least one channel owns a CPU-mapped page, i.e. when the
    /// emulated engine has progress work to publish.
    pub fn any_backed_channel(&self) -> bool {
        let mut i = 0;
        while i < MAX_DISP_CHANNEL_SLOTS {
            let slot = &self.channels[i];
            if slot.active && slot.mem_size >= DISP_CHANNEL_MEM_SIZE {
                return true;
            }
            i += 1;
        }
        false
    }

    /// [`Self::free_object`] scoped to one RM client.
    ///
    /// Handles are per-client, so a free from client A must not inspect a slot
    /// owned by client B that happens to use the same number. `ANY_CLIENT` is
    /// the explicit kernel-internal wildcard: only callers that deliberately
    /// pass it match slots allocated under the wildcard.
    pub fn free_object_for(&mut self, client: u32, h_object: u32) -> bool {
        let Some(index) = self.channel_index_from(client, h_object) else {
            return false;
        };
        if self.channels[index].mem_alloc != 0 {
            return false;
        }
        self.channels[index] = DispChannelSlot::default();
        true
    }

    /// Frees a memoryless display RM object slot.
    ///
    /// A slot that owns a backing allocation (the `mem_alloc` token) is left
    /// intact and `false` is returned: only [`Self::detach_object`] hands the
    /// token back so the caller can release it. Discarding it here would leak
    /// the allocation on every teardown path that forgot to detach.
    pub fn free_object(&mut self, h_object: u32) -> bool {
        let Some(index) = self.unique_channel_index(h_object) else {
            return false;
        };
        if self.channels[index].mem_alloc != 0 {
            return false;
        }
        self.channels[index] = DispChannelSlot::default();
        true
    }
    /// Removes the slot for `h_object` and returns it, so the caller can release
    /// the backing named by [`DispChannelSlot::mem_alloc`].
    pub fn detach_object(&mut self, h_object: u32) -> Option<DispChannelSlot> {
        let index = self.unique_channel_index(h_object)?;
        let slot = self.channels[index];
        self.channels[index] = DispChannelSlot::default();
        Some(slot)
    }

    /// [`Self::detach_object`] scoped to one RM client.
    pub fn detach_object_for(&mut self, client: u32, h_object: u32) -> Option<DispChannelSlot> {
        let index = self.channel_index_from(client, h_object)?;
        let slot = self.channels[index];
        self.channels[index] = DispChannelSlot::default();
        Some(slot)
    }

    /// Removes every channel object and writes the allocation owner of each one
    /// into `tokens` (index = slot), so the caller can release the backings on
    /// `close_gpu` when NVKMS did not free its objects first.
    pub fn take_all_channel_memory(&mut self, tokens: &mut [u64; MAX_DISP_CHANNEL_SLOTS]) {
        let mut i = 0;
        while i < MAX_DISP_CHANNEL_SLOTS {
            if self.channels[i].active {
                tokens[i] = self.channels[i].mem_alloc;
                self.channels[i] = DispChannelSlot::default();
            }
            i += 1;
        }
    }

    /// Records the display GPU that owns a live channel slot.
    ///
    /// Idempotent for the current owner. A slot that already belongs to a
    /// different GPU is refused rather than silently moved: the backing token
    /// did not move, so the old GPU's drain would skip it and the new GPU's
    /// drain would release it. Reassigning needs an explicit transfer path.
    pub fn set_channel_gpu_for(&mut self, client: u32, h_object: u32, gpu: u32) -> bool {
        let Some(index) = self.channel_index_from(client, h_object) else {
            return false;
        };
        let slot = &mut self.channels[index];
        if slot.gpu_assigned && slot.gpu != gpu {
            return false;
        }
        slot.gpu = gpu;
        slot.gpu_assigned = true;
        true
    }

    /// Chunked per-GPU teardown: clears at most `out.len()` live slots owned
    /// by `gpu` and writes each backing token into `out`.
    ///
    /// Only slots whose owner was recorded by [`Self::set_channel_gpu_for`] are
    /// candidates: a fresh slot carries `gpu == 0` because it is unassigned,
    /// not because GPU 0 owns it. Internal (handle-only) slots are never
    /// cleared by a GPU drain.
    pub fn take_gpu_memory_chunk(&mut self, gpu: u32, out: &mut [u64]) -> usize {
        let mut written = 0usize;
        let mut i = 0usize;
        while i < MAX_DISP_CHANNEL_SLOTS && written < out.len() {
            let slot = &self.channels[i];
            if slot.active && !slot.internal && slot.gpu_assigned && slot.gpu == gpu {
                out[written] = slot.mem_alloc;
                self.channels[i] = DispChannelSlot::default();
                written += 1;
            }
            i += 1;
        }
        written
    }

    /// Chunked per-client teardown: clears at most `out.len()` live slots
    /// owned by exact `client` and writes each backing token into `out`.
    /// Callers loop until it returns 0. Used when the RM client root is freed:
    /// `kms_close_device` frees the root, not each local display child.
    pub fn take_client_memory_chunk(&mut self, client: u32, out: &mut [u64]) -> usize {
        let mut written = 0usize;
        let mut i = 0usize;
        while i < MAX_DISP_CHANNEL_SLOTS && written < out.len() {
            let slot = &self.channels[i];
            if slot.active && !slot.internal && slot.client == client {
                out[written] = slot.mem_alloc;
                self.channels[i] = DispChannelSlot::default();
                written += 1;
            }
            i += 1;
        }
        written
    }

    /// Chunked variant of [`Self::take_all_channel_memory`]: clears at most
    /// `out.len()` live slots per call and returns how many owner tokens were written.
    /// Callers loop until it returns 0. Keeps the kernel-side stack frame small (the
    /// full-slot array is 512 bytes at 64 slots, which trips the <=1,024-byte gate and
    /// makes LLVM emit `memcpy`/`memset` GOT relocations).
    pub fn take_channel_memory_chunk(&mut self, out: &mut [u64]) -> usize {
        let mut written = 0usize;
        let mut i = 0usize;
        while i < MAX_DISP_CHANNEL_SLOTS && written < out.len() {
            if self.channels[i].active {
                out[written] = self.channels[i].mem_alloc;
                self.channels[i] = DispChannelSlot::default();
                written += 1;
            }
            i += 1;
        }
        written
    }

    /// True when `h_object` names a live display channel object this engine owns.
    ///
    /// This is the routing rule the `nvidia-modeset` bridge uses to decide whether
    /// an `NV_ESC_RM_MAP_MEMORY`/`FREE` belongs to the display engine (the object is
    /// in `channels`, not in the RM's object table) or to the RM.
    pub fn owns_channel_object(&self, h_object: u32) -> bool {
        self.unique_channel_index(h_object).is_some()
    }

    /// [`Self::owns_channel_object`] scoped to one RM client.
    pub fn owns_channel_object_for(&self, client: u32, h_object: u32) -> bool {
        self.channel_index_from(client, h_object).is_some()
    }

    /// Exact client lookup. Handles are per-client: a scoped request never
    /// matches another client's slot, and `ANY_CLIENT` is only the internal
    /// owner identity, never a wildcard.
    fn channel_index_from(&self, client: u32, h_object: u32) -> Option<usize> {
        let mut i = 0;
        while i < MAX_DISP_CHANNEL_SLOTS {
            let slot = &self.channels[i];
            if slot.active && !slot.internal && slot.client == client && slot.h_object == h_object {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Handle-only lookup for callers that do not name a client. RM handles are
    /// scoped per client, so a handle allocated by more than one client is
    /// ambiguous and resolves to `None`; those callers must use the `_for`
    /// variants with the client they are servicing.
    fn unique_channel_index(&self, h_object: u32) -> Option<usize> {
        let mut found = None;
        let mut i = 0;
        while i < MAX_DISP_CHANNEL_SLOTS {
            if self.channels[i].active && self.channels[i].h_object == h_object {
                if found.is_some() {
                    return None;
                }
                found = Some(i);
            }
            i += 1;
        }
        found
    }

    /// Attaches the real buffer that backs a display channel object's
    /// [`DISP_CHANNEL_MEM_SIZE`] bytes.
    ///
    /// `kva` is the kernel linear address NVKMS receives from `MAP_MEMORY`,
    /// `bus` the address the display engine fetches the push buffer from, and
    /// `alloc_owner` the token that releases the allocation at `FREE`.
    pub fn attach_channel_memory(
        &mut self,
        h_object: u32,
        kva: u64,
        bus: u64,
        size: u32,
        alloc_owner: u64,
    ) -> Result<(), u32> {
        let Some(i) = self.unique_channel_index(h_object) else {
            return Err(NV_ERR_OBJECT_NOT_FOUND);
        };
        self.attach_channel_memory_at(i, kva, bus, size, alloc_owner)
    }

    /// [`Self::attach_channel_memory`] scoped to one RM client.
    pub fn attach_channel_memory_for(
        &mut self,
        client: u32,
        h_object: u32,
        kva: u64,
        bus: u64,
        size: u32,
        alloc_owner: u64,
    ) -> Result<(), u32> {
        let Some(i) = self.channel_index_from(client, h_object) else {
            return Err(NV_ERR_OBJECT_NOT_FOUND);
        };
        self.attach_channel_memory_at(i, kva, bus, size, alloc_owner)
    }

    fn attach_channel_memory_at(
        &mut self,
        i: usize,
        kva: u64,
        bus: u64,
        size: u32,
        alloc_owner: u64,
    ) -> Result<(), u32> {
        if disp_channel_mem_size(self.channels[i].rm_class) == 0 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        if self.channels[i].mem_size != 0 {
            return Err(NV_ERR_INVALID_STATE);
        }
        if kva == 0 || size < disp_channel_mem_size(self.channels[i].rm_class) {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        self.channels[i].mem_kva = kva;
        self.channels[i].mem_bus = bus;
        self.channels[i].mem_size = size;
        self.channels[i].mem_alloc = alloc_owner;
        Ok(())
    }

    /// The channel slot for `h_object`, if it is live (backing included).
    pub fn channel_object(&self, h_object: u32) -> Option<DispChannelSlot> {
        self.unique_channel_index(h_object)
            .map(|i| self.channels[i])
    }

    /// [`Self::channel_object`] scoped to one RM client.
    pub fn channel_object_for(&self, client: u32, h_object: u32) -> Option<DispChannelSlot> {
        self.channel_index_from(client, h_object)
            .map(|i| self.channels[i])
    }

    /// Resolves `NV_ESC_RM_MAP_MEMORY` for a display channel object: returns the
    /// kernel linear address of `[offset, offset+length)` inside the channel's
    /// backing buffer.
    ///
    /// The stock RM maps the channel object itself (`_nv000750kms` allocates the
    /// channel with `RM_ALLOC` and maps the same handle at `0x64a53`), so the
    /// region and its range rules are the object's own; the range checks are the
    /// stock `NV_ESC_RM_MAP_MEMORY` ones (`INVALID_BASE` for an offset at or past
    /// the end, `INVALID_LIMIT` for an empty or overrunning length).
    pub fn map_channel_memory(&self, h_object: u32, offset: u64, length: u64) -> Result<u64, u32> {
        let Some(index) = self.unique_channel_index(h_object) else {
            return Err(NV_ERR_OBJECT_NOT_FOUND);
        };
        self.map_channel_memory_at(index, offset, length)
    }

    /// [`Self::map_channel_memory`] scoped to one RM client.
    pub fn map_channel_memory_for(
        &self,
        client: u32,
        h_object: u32,
        offset: u64,
        length: u64,
    ) -> Result<u64, u32> {
        let Some(index) = self.channel_index_from(client, h_object) else {
            return Err(NV_ERR_OBJECT_NOT_FOUND);
        };
        self.map_channel_memory_at(index, offset, length)
    }

    fn map_channel_memory_at(&self, index: usize, offset: u64, length: u64) -> Result<u64, u32> {
        let slot = &self.channels[index];
        if slot.mem_size == 0 {
            // A display object with no CPU-mappable region (e.g. DispCommon).
            return Err(NV_ERR_INVALID_STATE);
        }
        let size = u64::from(slot.mem_size);
        if offset >= size {
            return Err(NV_ERR_INVALID_BASE);
        }
        if length == 0 || length > size - offset {
            return Err(NV_ERR_INVALID_LIMIT);
        }
        slot.mem_kva.checked_add(offset).ok_or(NV_ERR_INVALID_BASE)
    }

    /// Programs modeset head raster active `(width, height)`, SOR sequence control, and head control.
    pub fn modeset_head(
        &mut self,
        head: u32,
        sor: u32,
        protocol: u32,
        width: u16,
        height: u16,
    ) -> Result<(), u32> {
        if head >= 4 || sor >= 4 || width == 0 || height == 0 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let h = head as usize;
        let s = sor as usize;
        self.raster_active[h] = ((height as u32) << 16) | (width as u32);
        self.sor_seq_ctl[s] = sor_seq_ctl_rmw(self.sor_seq_ctl[s], protocol, 1 << head);
        let (_, next_hc) = head_ctrl_rmw(self.head_ctrl[h], 0);
        self.head_ctrl[h] = next_hc;
        self.active_head_mask |= 1u32 << head;
        // Record the display IDs the routing map sends to this head, not the
        // head index. The emulated one-head SKU routes every connected display
        // to head 0 (SYSTEM_GET_HEAD_ROUTING_MAP replies all zeros), so a
        // profile exposing display 2 must report display 2 from GET_ACTIVE.
        if head == 0 {
            self.active_display_mask |= self.connected_display_mask & 0xff;
        }
        self.modeset_seen = true;
        if head >= self.num_heads {
            self.num_heads = head + 1;
        }
        Ok(())
    }

    /// Exports a DMA-BUF / PRIME GEM object metadata entry.
    pub fn export_dmabuf(&mut self, meta: drm_gem::NvDmaBufExportMetadata) -> Result<usize, u32> {
        if meta.gem_handle == 0 || meta.size_bytes == 0 {
            return Err(NV_ERR_INVALID_ARGUMENT);
        }
        let mut free_idx = MAX_DISP_DMABUF_SLOTS;
        let mut i = 0;
        while i < MAX_DISP_DMABUF_SLOTS {
            if self.dmabuf_active[i] && self.dmabufs[i].gem_handle == meta.gem_handle {
                return Err(NV_ERR_INVALID_STATE);
            }
            if !self.dmabuf_active[i] && free_idx == MAX_DISP_DMABUF_SLOTS {
                free_idx = i;
            }
            i += 1;
        }
        if free_idx == MAX_DISP_DMABUF_SLOTS {
            return Err(NV_ERR_GENERIC);
        }
        self.dmabufs[free_idx] = meta;
        self.dmabuf_active[free_idx] = true;
        Ok(free_idx)
    }

    pub fn release_dmabuf(&mut self, gem_handle: u32) -> bool {
        let mut i = 0;
        while i < MAX_DISP_DMABUF_SLOTS {
            if self.dmabuf_active[i] && self.dmabufs[i].gem_handle == gem_handle {
                self.dmabuf_active[i] = false;
                return true;
            }
            i += 1;
        }
        false
    }

    /// Dispatches `NV0073` (`DispCommon`) RM control commands against live display state
    /// using safe little-endian byte slices (`#![forbid(unsafe_code)]`).
    #[inline(never)]
    pub fn handle_nv0073_ctrl(
        &mut self,
        cmd: u32,
        params: &mut [u8],
        irqs: &mut DispIrqRegistry,
    ) -> Option<u32> {
        use crate::le::idx::{put_u32 as wr_u32, u16 as rd_u16, u32 as rd_u32};

        if (cmd >> 16) != 0x0073 {
            return None;
        }
        match cmd {
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CAPS_V2 => {
                if params.len() < 2 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                // Advertise exactly the capability bits this profile implements
                // and the stock-compatible packer can emit. Byte 0 bits 1,2,3,5
                // and byte 1 bit 7 have no OBJDISP source in `_nv023264rm`, so
                // they must stay clear; all-clear makes NVKMS reject every EDID
                // mode, hence the explicit set below.
                let caps = DispSystemCapsFlags {
                    cap_b0_bit0: true,
                    cap_b0_bit4: true,
                    cap_b0_bit6: true,
                    cap_b0_bit7: true,
                    cap_b1_bit0: true,
                    cap_b1_bit1: true,
                    cap_b1_bit2: true,
                    cap_b1_bit3: true,
                    cap_b1_bit4: true,
                    cap_b1_bit5: true,
                    cap_b1_bit6_inverted: false,
                }
                .pack();
                params[0] = caps[0];
                params[1] = caps[1];
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE => {
                if params.len() < 16 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                // Every display the caller asks about is one NVKMS already
                // enumerated from the DCB/connector data; the emulated board has
                // no hotplug source to disagree, so answer with the queried set.
                // `retryTimeMs` stays 0 (no retry) and `flags` passes through.
                let queried = rd_u32(params, 8);
                wr_u32(params, 8, queried & self.connected_display_mask);
                wr_u32(params, 0x0c, 0);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE => {
                let min_len =
                    crate::rmapi::abi::system_get_active_param_size(crate::rmapi::abi::current())
                        as usize;
                if params.len() < min_len {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                // No production caller applies modesets to this model in the
                // reviewed tree, so before the first recorded modeset there is
                // no authoritative local answer. Return `None` so the caller
                // falls through to the generic RM path (base behavior) instead
                // of an invented "no displays"; once a modeset has been
                // recorded, report it (never the connected mask: a connected
                // display can be inactive).
                if !self.modeset_seen {
                    return None;
                }
                wr_u32(params, 0x0c, self.active_display_mask);
                if params.len() >= 20 {
                    // R620 appended `staleSorIndex` (+0x10, ctrl0073system.h:669).
                    wr_u32(params, 0x10, 0);
                }
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_HEAD_ROUTING_MAP => {
                // `headRoutingMap` (+0x10): four head-index bits per display,
                // packed DISPLAY0 in 3:0 .. DISPLAY7 in 31:28. This SKU has one
                // head, so every display routes to head 0.
                if params.len() < 20 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                // The reply owns both words it reports: clear every display bit
                // the routing map cannot represent instead of echoing the
                // request. Every represented display routes to head 0.
                let requested = rd_u32(params, 4);
                // The routing word has four bits per display for displays
                // 0..=7 only; higher IDs have no field to route.
                wr_u32(params, 4, requested & self.connected_display_mask & 0xff);
                wr_u32(params, 0x10, 0);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS => {
                if params.len() < core::mem::size_of::<Nv0073GetNumHeadsParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let flags = rd_u32(params, 4);
                let num = crate::gpu::display::DisplayProfile::count_heads(
                    self.num_heads,
                    self.active_head_mask,
                    (flags & 1) != 0,
                );
                wr_u32(params, 8, num);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED_DISPLAYS => {
                if params.len() < core::mem::size_of::<Nv0073GetSupportedDisplaysParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                // Only subdevice 0 exists on the emulated SKU; the stock caller
                // always passes 0 and aborts the modeset walk on any error.
                if rd_u32(params, 0) != 0 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                wr_u32(params, 4, self.connected_display_mask);
                wr_u32(params, 8, 0);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_NOTIFY => {
                if params.len() < 16 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                // The emulated display has no event-delivery path, and this
                // control registers a notification the caller will wait on.
                // Claiming NV_OK without registering it would hang that waiter.
                Some(NV_ERR_NOT_SUPPORTED)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_ALL_HEAD_MASK => {
                if params.len() < core::mem::size_of::<Nv0073GetAllHeadMaskParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let sub_device = rd_u32(params, 0);
                // The stock caller loops display index 0..=4 and rejects `> 4`
                // before the control; reject anything the silicon profile cannot
                // route as well.
                if sub_device > 4 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                wr_u32(params, 4, self.active_head_mask);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_VALID_HEAD_WINDOW_ASSIGNMENT => {
                // struct NV0073_CTRL_SPECIFIC_GET_VALID_HEAD_WINDOW_ASSIGNMENT_PARAMS:
                // u32 subDeviceInstance; u8 windowHeadMask[32] (36 bytes).
                const WINDOW_ASSIGN_PARAMS_SIZE: usize = 36;
                // The reply carries 32 head masks (four-byte subdevice word +
                // 32 bytes); window_mask is a full 32-bit allocator mask.
                const WINDOWS_PER_DISP: usize = 32;
                if params.len() < WINDOW_ASSIGN_PARAMS_SIZE {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let sub_device = rd_u32(params, 0);
                let mut i = 0;
                while i < WINDOW_ASSIGN_PARAMS_SIZE {
                    params[i] = core::hint::black_box(0u8);
                    i += 1;
                }
                wr_u32(params, 0, sub_device);
                // NVKMS builds `headForWindow[]` from these masks and intersects
                // `headsWithWindowsMask` with the head mask, clamping `numHeads`.
                // Returning NOT_SUPPORTED is the pre-Volta fallback: it leaves
                // every headForWindow entry INVALID, so the per-head layer
                // channels stay NULL and the GC6 power-down walk dereferences
                // NULL. Assign the windows we expose to head 0.
                // Same effective mask the allocator derives at lines above:
                // a zero window_mask means the profile default 0xff, not
                // "no windows".
                let effective_windows = if self.window_mask != 0 {
                    self.window_mask
                } else {
                    0xff
                };
                let mut win = 0;
                while win < WINDOWS_PER_DISP {
                    // Report only windows the allocator can actually grant, so
                    // a caller cannot pick a window that
                    // `nvdisp_v0300_channel_num` then refuses.
                    params[4 + win] = if (effective_windows >> win) & 1 != 0 {
                        1 // head 0
                    } else {
                        0
                    };
                    win += 1;
                }
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_SCANLINE => {
                if params.len() < core::mem::size_of::<Nv0073GetScanlineParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let head = rd_u32(params, 4);
                if head >= self.num_heads || head >= 4 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let (_, active_y) = unpack_raster_active(self.raster_active[head as usize]);
                wr_u32(params, 8, active_y);
                params[12] = 1; // b_in_vblank
                wr_u32(params, 20, active_y); // rg_scanline
                wr_u32(params, 28, 1); // rg_vblank
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_VBLANK_COUNTER => {
                if params.len() < 12 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let head = rd_u32(params, 4);
                match irqs.vblank_counter(head) {
                    Ok(cnt) => {
                        wr_u32(params, 8, cnt);
                        Some(NV_OK)
                    }
                    Err(e) => Some(e),
                }
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED => {
                if params.len() < core::mem::size_of::<Nv0073GetSupportedParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                wr_u32(params, 4, self.connected_display_mask);
                wr_u32(params, 8, self.connected_display_mask);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO => {
                if params.len() < core::mem::size_of::<Nv0073OrGetInfoParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let sub_device = rd_u32(params, 0);
                let display_id = rd_u32(params, 4);
                // The OR control names the output resource for the requested
                // display; a display without a connector in this profile has no
                // SOR to report (display_id is the single-bit display mask the
                // DFP/connector probes already use).
                if display_id == 0 || (self.connected_display_mask & display_id) == 0 {
                    return Some(NV_ERR_NOT_SUPPORTED);
                }
                // The caller zeroes all 56 bytes; reproduce that so no stale
                // stack data crosses back. black_box keeps LLVM from turning
                // the loop into a memset call (banned in the kernel module).
                let mut i = 0;
                while i < core::mem::size_of::<Nv0073OrGetInfoParams>() {
                    params[i] = core::hint::black_box(0u8);
                    i += 1;
                }
                wr_u32(params, 0, sub_device);
                wr_u32(params, 4, display_id);
                // Emulated board: the HDMI connector hangs off SOR 0 in
                // single-link TMDS mode. `nvDpyProbeMaxPixelClock()` only takes
                // the HDMI clock path when this is SOR/TMDS; otherwise it
                // applies the 165 MHz DVI single-link ceiling.
                wr_u32(params, 0x08, 0); // index
                wr_u32(params, 0x0c, 2); // NV0073_CTRL_SPECIFIC_OR_TYPE_SOR
                wr_u32(params, 0x10, 1); // NV0073_CTRL_SPECIFIC_OR_PROTOCOL_SOR_SINGLE_TMDS_A
                wr_u32(params, 0x14, 3); // dither type: off
                wr_u32(params, 0x18, 0xffff_ffff); // dither algo: unknown
                wr_u32(params, 0x1c, 0); // location: chip
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_DFP_GET_INFO => {
                if params.len() < core::mem::size_of::<Nv0073DfpGetInfoParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let sub_device = rd_u32(params, 0);
                let display_id = rd_u32(params, 4);
                let mut i = 0;
                while i < core::mem::size_of::<Nv0073DfpGetInfoParams>() {
                    params[i] = core::hint::black_box(0u8);
                    i += 1;
                }
                wr_u32(params, 0, sub_device);
                wr_u32(params, 4, display_id);
                if (self.connected_display_mask & display_id) == 0 {
                    // No sink: leave the flags clear.
                    return Some(NV_OK);
                }
                let flags = ctrl::NV0073_CTRL_DFP_FLAGS_LANE_SINGLE
                    | ctrl::NV0073_CTRL_DFP_FLAGS_HDMI_CAPABLE
                    | ctrl::NV0073_CTRL_DFP_FLAGS_FORMAT_YCBCR422_CAPABLE
                    | ctrl::NV0073_CTRL_DFP_FLAGS_FORMAT_YCBCR444_CAPABLE
                    | ctrl::NV0073_CTRL_DFP_FLAGS_HDMI_ALLOWED
                    | ctrl::NV0073_CTRL_DFP_FLAGS_LINK_SINGLE;
                wr_u32(params, 8, flags);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA => {
                if params.len() < core::mem::size_of::<Nv0073GetConnectorDataParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let sub_device = rd_u32(params, 0);
                let display_id = rd_u32(params, 4);
                // Same caller-visible zeroing contract as the status probe.
                let mut i = 0;
                while i < core::mem::size_of::<Nv0073GetConnectorDataParams>() {
                    params[i] = core::hint::black_box(0u8);
                    i += 1;
                }
                wr_u32(params, 0, sub_device);
                wr_u32(params, 4, display_id);
                if (self.connected_display_mask & display_id) == 0 {
                    // count stays zero: NVKMS skips this display's connectors.
                    return Some(NV_OK);
                }
                wr_u32(params, 0x10, 1);
                wr_u32(params, 0x14, 0);
                // Provisional: 0x61 is the DCB connector type for HDMI_C in
                // NVKMS's 23-entry table (mapped value 6). Replace with the
                // DCB-table read once the output-enumeration agent exposes it.
                wr_u32(params, 0x18, 0x61);
                wr_u32(params, 0x1c, 0);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_PCLK_LIMIT => {
                if params.len() < core::mem::size_of::<Nv0073GetPclkLimitParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let display_id = rd_u32(params, 4);
                // `(v - 1) & v` must be zero (0 is allowed here and is rejected
                // by the class-mask test below).
                if (display_id.wrapping_sub(1) & display_id) != 0 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                // Display lookup by `params[0]`.
                if !self.display_selector_valid(rd_u32(params, 0)) {
                    return Some(NV_ERR_OBJECT_NOT_FOUND);
                }
                // The class `+0xd78` op reports the display mask this subdevice
                // can drive; the requested bit must be in it.
                if !self.display_bit_valid(display_id) {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                // GA10x SOR: HDMI 2.0 TMDS ceiling is 600 MHz. NVKMS overrides
                // this with the hardware SOR capability for HDMI sinks, but the
                // non-HDMI path uses `orPclkLimit` directly, so report the real
                // OR limit rather than the 165 MHz DVI fallback.
                let pclk = ctrl::HDMI20_TMDS_MAX_PIXEL_CLOCK_KHZ;
                wr_u32(params, 8, pclk);
                wr_u32(params, 0xc, pclk);
                wr_u32(params, 0x10, 0);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_TYPE => {
                if params.len() < core::mem::size_of::<Nv0073SpecificGetTypeParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let display_id = rd_u32(params, 4);
                if Nv0073GetEdidV2Header::validate_single_display_id(display_id).is_err()
                    || (self.connected_display_mask & display_id) == 0
                {
                    wr_u32(params, 8, 0);
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                wr_u32(params, 8, 2); // DFP
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2 => {
                let hdr_sz = core::mem::size_of::<Nv0073GetEdidV2Header>();
                if params.len() < hdr_sz {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let display_id = rd_u32(params, 4);
                if Nv0073GetEdidV2Header::validate_single_display_id(display_id).is_err() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                if (self.connected_display_mask & display_id) == 0 || self.edid_len == 0 {
                    wr_u32(params, 8, 0);
                    return Some(NV_ERR_NOT_SUPPORTED);
                }
                let avail = params.len().saturating_sub(hdr_sz);
                let copy_len = (self.edid_len as usize).min(avail);
                let mut i = 0;
                while i < copy_len {
                    params[hdr_sz + i] = core::hint::black_box(self.edid_data[i]);
                    i += 1;
                }
                wr_u32(params, 8, copy_len as u32);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_SET_HDMI_ENABLE => {
                if params.len() < core::mem::size_of::<Nv0073SpecificSetHdmiEnableParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let display_id = rd_u32(params, 4);
                if Nv0073GetEdidV2Header::validate_single_display_id(display_id).is_err() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                if params[8] != 0 {
                    self.hdmi_enabled_mask |= display_id;
                } else {
                    self.hdmi_enabled_mask &= !display_id;
                }
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET => {
                if params.len() < core::mem::size_of::<Nv0073SpecificSetOdPacketParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let display_id = rd_u32(params, 4);
                let transmit_control = rd_u32(params, 8);
                let packet_size = rd_u32(params, 12);
                let head = rd_u32(params, 16);
                let b_use_head = params[20];
                let max_heads = if self.num_heads == 0 {
                    4
                } else {
                    self.num_heads
                };
                if display_id == 0
                    || (transmit_control as i32) < 0
                    || packet_size > NV0073_MAX_OD_PACKET_BYTES
                    || (b_use_head != 0 && head >= max_heads)
                {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let len = packet_size as usize;
                let pkt_slice = &params[21..21 + len];
                if len >= CTA861_DRM_INFOFRAME_PACKET_LEN
                    && pkt_slice[0] == CTA861_DRM_INFOFRAME_TYPE
                {
                    if let Err(e) = Hdr10StaticMetadata::validate_cta861_drm_infoframe(pkt_slice) {
                        return Some(e);
                    }
                    self.hdr10_active_mask |= display_id;
                }
                let mut i = 0;
                while i < len && i < 36 {
                    self.last_infoframe[i] = core::hint::black_box(pkt_slice[i]);
                    i += 1;
                }
                self.last_infoframe_len = len as u8;
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_HOTPLUG_UNPLUG_STATE => {
                if params.len() < core::mem::size_of::<Nv0073HotplugStateParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let (hp, unp) = irqs.take_hotplug_state();
                let flags = rd_u32(params, 4) & !1;
                wr_u32(params, 4, flags);
                wr_u32(params, 8, hp);
                wr_u32(params, 12, unp);
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_SET_RG_LINE_CALLBACK => {
                if params.len() < core::mem::size_of::<Nv0073RgLineCallbackParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let head = rd_u32(params, 8);
                if head >= 8 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_DP_SET_STREAM_CONFIG => {
                if params.len() < core::mem::size_of::<Nv0073DpConfigStreamParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let cfg = Nv0073DpConfigStreamParams {
                    sub_device_instance: rd_u32(params, 0x00),
                    head: rd_u32(params, 0x04),
                    sor_index: rd_u32(params, 0x08),
                    dp_link: rd_u32(params, 0x0c),
                    b_enable_override: params[0x10],
                    b_mst: params[0x11],
                    pad0: 0,
                    single_head_multistream_mode: rd_u32(params, 0x14),
                    h_blank_sym: rd_u32(params, 0x18),
                    v_blank_sym: rd_u32(params, 0x1c),
                    color_format: rd_u32(params, 0x20),
                    b_enable_two_head_one_or: params[0x24],
                    pad1: [0; 3],
                    slot_start: rd_u32(params, 0x28),
                    slot_end: rd_u32(params, 0x2c),
                    pbn: rd_u32(params, 0x30),
                    timeslice: rd_u32(params, 0x34),
                    send_act_reserved: rd_u32(params, 0x38),
                    single_head_multistream_id: rd_u32(params, 0x3c),
                    send_act: params[0x40],
                    pad2: [0; 3],
                    b_enable_audio_over_right_panel: params[0x44],
                    pad3: [0; 3],
                    tu_size: rd_u32(params, 0x48),
                    water_mark: rd_u32(params, 0x4c),
                    b_enhanced_framing: params[0x50],
                    pad4: [0; 3],
                };
                match self.dp_mst.configure_stream(&cfg) {
                    Ok(()) => Some(NV_OK),
                    Err(e) => Some(e),
                }
            }
            ctrl::NV0073_CTRL_CMD_DP_SINGLE_HEAD_MULTI_STREAM_MODE => {
                if params.len() < core::mem::size_of::<Nv0073DpSingleHeadMultiStreamParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                if rd_u32(params, 4) == 0 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_VRR_STATE => {
                if params.len() < 8 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let any_enabled = self.vrr[0].enabled
                    || self.vrr[1].enabled
                    || self.vrr[2].enabled
                    || self.vrr[3].enabled;
                wr_u32(params, 4, u32::from(any_enabled));
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SPECIFIC_SET_VRR => {
                if params.len() < core::mem::size_of::<Nv0073VrrTimingParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let p = Nv0073VrrTimingParams {
                    sub_device_instance: rd_u32(params, 0x00),
                    head: rd_u32(params, 0x04),
                    pclk_khz: rd_u32(params, 0x08),
                    h_total: rd_u16(params, 0x0c),
                    h_active: rd_u16(params, 0x0e),
                    v_active: rd_u16(params, 0x10),
                    h_sync_start: rd_u16(params, 0x12),
                    h_sync_end: rd_u16(params, 0x14),
                    v_sync_start: rd_u16(params, 0x16),
                    v_total_max: rd_u16(params, 0x18),
                    v_sync_end: rd_u16(params, 0x1a),
                    v_total_min: rd_u16(params, 0x1c),
                    flags: rd_u16(params, 0x1e),
                    min_refresh_milli_hz: rd_u32(params, 0x20),
                    max_refresh_milli_hz: rd_u32(params, 0x24),
                    vrr_mode: rd_u32(params, 0x28),
                };
                let ext = match p.compute_vrr_ext_ns10() {
                    Ok(v) => v,
                    Err(e) => return Some(e),
                };
                if p.head < 4 {
                    let st = &mut self.vrr[p.head as usize];
                    st.vrr_ext_ns10 = ext;
                    st.v_total_min = p.v_total_min;
                    st.v_total_max = p.v_total_max;
                    st.min_refresh_milli_hz = p.min_refresh_milli_hz;
                    st.max_refresh_milli_hz = p.max_refresh_milli_hz;
                }
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_ENABLE_VRR_HEAD => {
                if params.len() < core::mem::size_of::<Nv0073VrrHeadEnableParams>() {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let p = Nv0073VrrHeadEnableParams {
                    sub_device_instance: rd_u32(params, 0x00),
                    head: rd_u32(params, 0x04),
                    b_enable_vrr: params[0x08],
                    b_oneshot_mode: params[0x09],
                    b_stall_lock: params[0x0a],
                    vrr_flip_mode: params[0x0b],
                    stall_lock_pin: params[0x0c],
                    b_low_latency: params[0x0d],
                    b_force_release: params[0x0e],
                    b_allow_tearing: params[0x0f],
                    b_crash_sync: params[0x10],
                    pad: [0; 3],
                };
                let max_heads = if self.num_heads == 0 {
                    4
                } else {
                    self.num_heads
                };
                if p.head >= max_heads || p.head >= 4 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let packed = p.pack_vrr_head_enable_flags();
                let st = &mut self.vrr[p.head as usize];
                st.enabled = true;
                st.stall_locked = p.b_stall_lock != 0;
                st.control_flags = packed;
                Some(NV_OK)
            }
            ctrl::NV0073_CTRL_CMD_SYSTEM_DISABLE_VRR_HEAD => {
                if params.len() < 8 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let head = rd_u32(params, 4);
                let max_heads = if self.num_heads == 0 {
                    4
                } else {
                    self.num_heads
                };
                if head >= max_heads || head >= 4 {
                    return Some(NV_ERR_INVALID_ARGUMENT);
                }
                let st = &mut self.vrr[head as usize];
                st.enabled = false;
                st.stall_locked = false;
                st.control_flags &= 0xffff_7fff;
                Some(NV_OK)
            }
            _ => None,
        }
    }
}

impl Default for DisplayEngineState {
    fn default() -> Self {
        Self::new_headless()
    }
}

const _: () = {
    assert!(core::mem::size_of::<NvDispPioChannelAllocParams>() == 16);
    assert!(core::mem::size_of::<NvDispDmaChannelAllocParams>() == 40);
    assert!(core::mem::offset_of!(NvDispDmaChannelAllocParams, p_control) == 0x10);
    assert!(core::mem::offset_of!(NvDispDmaChannelAllocParams, h_object_error) == 0x20);
    assert!(core::mem::size_of::<Nv0073GetNumHeadsParams>() == 12);
    assert!(core::mem::size_of::<Nv0073GetScanlineParams>() == 32);
    assert!(core::mem::size_of::<Nv0073GetSupportedParams>() == 12);
    assert!(core::mem::size_of::<Nv0073GetSupportedDisplaysParams>() == 12);
    assert!(core::mem::size_of::<Nv0073GetPclkLimitParams>() == 20);
    assert!(core::mem::size_of::<Nv0073OrGetInfoParams>() == 56);
    assert!(core::mem::offset_of!(Nv0073OrGetInfoParams, or_type) == 0x0c);
    assert!(core::mem::offset_of!(Nv0073OrGetInfoParams, protocol) == 0x10);
    assert!(core::mem::offset_of!(Nv0073OrGetInfoParams, vbios_address) == 0x28);
    assert!(core::mem::size_of::<Nv0073DfpGetInfoParams>() == 16);
    assert!(core::mem::size_of::<Nv0073ConnectorDataEntry>() == 12);
    assert!(core::mem::size_of::<Nv0073GetConnectorDataParams>() == 72);
    assert!(core::mem::offset_of!(Nv0073GetConnectorDataParams, connector_count) == 0x10);
    assert!(core::mem::offset_of!(Nv0073GetConnectorDataParams, connectors) == 0x14);
    assert!(core::mem::size_of::<Nv0073SpecificGetTypeParams>() == 12);
    assert!(core::mem::size_of::<Nv0073GetEdidV2Header>() == 16);
    assert!(core::mem::size_of::<Nv0073HotplugStateParams>() == 16);
    assert!(core::mem::size_of::<Nv0073RgLineCallbackParams>() == 28);
    assert!(core::mem::size_of::<drm_gem::DrmNvidiaGemImportNvkmsMemoryParams>() == 32);
    assert!(core::mem::size_of::<drm_gem::DrmNvidiaGemExportNvkmsMemoryParams>() == 24);
    assert!(core::mem::size_of::<drm_gem::DrmNvidiaGemAllocNvkmsMemoryParams>() == 24);
    assert!(core::mem::size_of::<drm_gem::DrmNvidiaGemExportDmabufMemoryParams>() == 24);
    assert!(core::mem::size_of::<drm_gem::DrmNvidiaGemIdentifyObjectParams>() == 8);
    assert!(core::mem::size_of::<drm_gem::DrmNvidiaGetDevInfoParams>() == 36);
    assert!(core::mem::size_of::<drm_gem::DrmNvidiaPrimeFenceContextCreateParams>() == 48);
    assert!(core::mem::size_of::<Nv0073DpConfigStreamParams>() == 84);
    assert!(core::mem::size_of::<Nv0073DpSingleHeadMultiStreamParams>() == 28);
    assert!(core::mem::size_of::<Nv0073VrrTimingParams>() == 44);
    assert!(core::mem::size_of::<Nv0073VrrHeadEnableParams>() == 20);
    assert!(core::mem::size_of::<Nv0073SpecificSetHdmiEnableParams>() == 12);
    assert!(core::mem::size_of::<Nv0073SpecificSetOdPacketParams>() == 60);
};

#[cfg(test)]
mod tests {
    use super::*;

    /// The C side passes these numbers (`nv_rs_modeset_register_irq_callback`,
    /// `nv_rs_modeset_dispatch_irq`), and the registry stores `kind as u32`.
    #[test]
    fn disp_irq_event_kind_values_are_pinned_and_decode_back() {
        for (kind, value) in [
            (DispIrqEventKind::Hotplug, 1),
            (DispIrqEventKind::Vblank, 2),
            (DispIrqEventKind::RgLine, 3),
        ] {
            assert_eq!(kind as u32, value);
            assert_eq!(DispIrqEventKind::from_u32(kind as u32), Some(kind));
        }
        assert_eq!(DispIrqEventKind::from_u32(0), None);
        assert_eq!(DispIrqEventKind::from_u32(4), None);
    }

    #[test]
    fn disp_channel_class_mapping_matches_nv040104rm() {
        for c in [
            0x917a, 0xc37a, 0xc57a, 0xc67a, 0xc97a, 0xca7a, 0xcb7a, 0xcc7a,
        ] {
            assert_eq!(
                DispChannelClass::from_rm_class(c),
                Ok(DispChannelClass::CursorImm)
            );
            assert!(!DispChannelClass::from_rm_class(c).unwrap().is_dma());
        }
        assert_eq!(
            DispChannelClass::from_rm_class(0x917b),
            Ok(DispChannelClass::OverlayImm)
        );
        assert_eq!(
            DispChannelClass::from_rm_class(0x927c),
            Ok(DispChannelClass::Base)
        );
        assert_eq!(
            DispChannelClass::from_rm_class(0x917e),
            Ok(DispChannelClass::Overlay)
        );
        for c in [
            0x947d, 0x957d, 0x977d, 0x987d, 0xc37d, 0xc57d, 0xc67d, 0xc77d, 0xc97d, 0xca7d, 0xcb7d,
            0xcc7d,
        ] {
            assert_eq!(
                DispChannelClass::from_rm_class(c),
                Ok(DispChannelClass::Core)
            );
            assert!(DispChannelClass::from_rm_class(c).unwrap().is_dma());
        }
        for c in [0xc37b, 0xc57b, 0xc67b, 0xc97b, 0xca7b, 0xcb7b, 0xcc7b] {
            assert_eq!(
                DispChannelClass::from_rm_class(c),
                Ok(DispChannelClass::WindowImm)
            );
            assert!(DispChannelClass::from_rm_class(c).unwrap().is_dma());
        }
        for c in [0xc37e, 0xc57e, 0xc67e, 0xc97e, 0xca7e, 0xcb7e, 0xcc7e] {
            assert_eq!(
                DispChannelClass::from_rm_class(c),
                Ok(DispChannelClass::Window)
            );
            assert!(DispChannelClass::from_rm_class(c).unwrap().is_dma());
        }
        assert_eq!(
            DispChannelClass::from_rm_class(0xc77f),
            Ok(DispChannelClass::Any)
        );
        assert_eq!(
            DispChannelClass::from_rm_class(0xc870),
            Err(NV_ERR_INVALID_ARGUMENT)
        );
        assert_eq!(
            DispChannelClass::from_rm_class(0xdead),
            Err(NV_ERR_INVALID_ARGUMENT)
        );
    }

    #[test]
    fn evo_and_nvdisp_channel_numbers_and_user_areas() {
        assert_eq!(evo_v0201_channel_num(DispChannelClass::Core, 0), Ok(0));
        assert_eq!(evo_v0201_channel_num(DispChannelClass::Base, 3), Ok(4));
        assert_eq!(evo_v0201_channel_num(DispChannelClass::Overlay, 2), Ok(7));
        assert_eq!(
            evo_v0201_channel_num(DispChannelClass::OverlayImm, 1),
            Ok(10)
        );
        assert_eq!(
            evo_v0201_channel_num(DispChannelClass::CursorImm, 3),
            Ok(16)
        );
        assert_eq!(
            evo_v0201_channel_num(DispChannelClass::Base, 4),
            Err(NV_ERR_GENERIC)
        );

        assert_eq!(
            evo_v0205_channel_num(DispChannelClass::OverlayImm, 0),
            Ok(13)
        );
        assert_eq!(
            evo_v0205_channel_num(DispChannelClass::CursorImm, 3),
            Ok(20)
        );
        assert_eq!(
            evo_v0205_channel_num(DispChannelClass::Window, 0),
            Err(NV_ERR_INVALID_ARGUMENT)
        );
        assert_eq!(
            evo_user_area(0),
            DispUserArea {
                offset: 0x640000,
                size: 0x1000
            }
        );
        assert_eq!(
            evo_user_area(17),
            DispUserArea {
                offset: 0x651000,
                size: 0x1000
            }
        );

        assert_eq!(
            nvdisp_v0300_channel_num(DispChannelClass::Core, 0, 0xf, 0xff),
            Ok(0)
        );
        assert_eq!(
            nvdisp_v0300_channel_num(DispChannelClass::Window, 7, 0xf, 0xff),
            Ok(8)
        );
        assert_eq!(
            nvdisp_v0300_channel_num(DispChannelClass::Window, 8, 0xf, 0xff),
            Err(NV_ERR_NOT_SUPPORTED)
        );
        assert_eq!(
            nvdisp_v0300_channel_num(DispChannelClass::WindowImm, 0, 0xf, 0xff),
            Ok(0x21)
        );
        assert_eq!(
            nvdisp_v0300_channel_num(DispChannelClass::CursorImm, 3, 0xf, 0xff),
            Ok(0x4c)
        );
        assert_eq!(
            nvdisp_v0300_channel_num(DispChannelClass::Any, 0, 0xf, 0xff),
            Ok(0x7f)
        );
        assert_eq!(
            nvdisp_v0300_channel_num(DispChannelClass::Base, 0, 0xf, 0xff),
            Err(NV_ERR_INVALID_CLASS)
        );

        assert_eq!(
            nvdisp_user_area(DispChannelClass::Core, 0),
            DispUserArea {
                offset: 0x680000,
                size: 0x10000
            }
        );
        assert_eq!(
            nvdisp_user_area(DispChannelClass::Window, 1),
            DispUserArea {
                offset: 0x690000,
                size: 0x1000
            }
        );
        assert_eq!(
            nvdisp_user_area(DispChannelClass::CursorImm, 0x49),
            DispUserArea {
                offset: 0x6d8000,
                size: 0x1000
            }
        );
        assert_eq!(disp_sf_user_area(ArchFamily::Pascal).offset, 0x690000);
        assert_eq!(disp_sf_user_area(ArchFamily::Volta).offset, 0x6f0000);
        assert_eq!(disp_sf_user_area(ArchFamily::Ada).offset, 0x6f0000);
        assert_eq!(disp_sf_user_area(ArchFamily::Blackwell1).offset, 0x6f0000);
    }

    #[test]
    fn sor_head_caps_and_irq_registry_behavior() {
        let s2 = SorRegOffsets::for_sor(2);
        assert_eq!(s2.cap, 0x621004);
        assert_eq!(s2.pwr, 0x62102c);
        assert_eq!(s2.set_control, 0x621030);
        assert_eq!(sor_seq_ctl_rmw(0xffff_ffff, 5, 3), 0xfbfd_ffff);
        assert_eq!(head_ctrl_rmw(0xaa00_0123, 0), (0x123, 0xaa00_03ff));
        assert_eq!(head_ctrl_rmw(0xaa00_0123, 0x78), (0x123, 0xaa00_0078));
        assert_eq!(unpack_raster_active(0x0438_0780), (1920, 1080));

        let flags = DispSystemCapsFlags {
            cap_b0_bit0: true,
            cap_b0_bit6: true,
            cap_b1_bit1: true,
            cap_b1_bit4: true,
            cap_b1_bit6_inverted: false,
            ..Default::default()
        };
        assert_eq!(flags.pack(), [0x41, 0x52]);
        assert_eq!(
            DispSystemCapsFlags::merge_sli([0xff, 0xff], [0x00, 0x00]),
            [0x2e, 0xd0]
        );

        let dma = NvDispDmaChannelAllocParams {
            flags: 0,
            ..Default::default()
        };
        assert!(dma.connect_pb_at_grab());
        let dma_no = NvDispDmaChannelAllocParams {
            flags: 2,
            ..Default::default()
        };
        assert!(!dma_no.connect_pb_at_grab());
        assert_eq!(
            NvDispDmaChannelAllocParams::validate_pb_size(4096, 0),
            Ok(())
        );
        assert_eq!(
            NvDispDmaChannelAllocParams::validate_pb_size(4094, 0),
            Err(NV_ERR_INVALID_ARGUMENT)
        );

        let mut irqs = DispIrqRegistry::new();
        let slot = irqs
            .register(DispIrqEventKind::Vblank, 0xb300, 1, 0, 0x1234, 0x5678)
            .unwrap();
        let mut out = [DispIrqCallback::default(); 4];
        assert_eq!(
            irqs.collect_matching(DispIrqEventKind::Vblank, 0xb300, 1, &mut out),
            1
        );
        assert_eq!(out[0].callback_fn, 0x1234);
        assert_eq!(irqs.increment_vblank(1), Ok(1));
        assert_eq!(irqs.vblank_counter(1), Ok(1));
        irqs.record_hotplug(0x3, 0x4);
        assert_eq!(irqs.take_hotplug_state(), (0x3, 0x4));
        assert_eq!(irqs.take_hotplug_state(), (0, 0));
        irqs.set_gpu_suspended(2, true);
        assert!(irqs.is_gpu_suspended(2));
        assert!(irqs.unregister(slot));
        assert_eq!(
            irqs.collect_matching(DispIrqEventKind::Vblank, 0xb300, 1, &mut out),
            0
        );
    }

    #[test]
    fn advanced_display_dp_mst_vrr_hdr10_and_unlocked_framelock() {
        // 1. DP-MST PBN/timeslot & SF_DP_STREAM_CTL RMW (_nv057193rm)
        let (pbn, slots) = dp_mst_pbn_and_slots(533_250, 24, 8100, 4).unwrap();
        assert!(pbn > 0 && (1..=63).contains(&slots));
        let (addrs, vals) = sf_dp_stream_ctl_rmw(
            1,
            2,
            0x1122_3344,
            0x5566_7788,
            0x99aa_bbcc,
            0x8000_0001,
            0x05,
            0x1e,
            0x33,
            0x0a,
            0x15,
            true,
        );
        assert_eq!(addrs, [0x61c94c, 0x61c920, 0x61c918, 0x61c930]);
        assert_eq!(vals, [0x1105_3344, 0x551e_7788, 0x9933_bbcc, 0x8041_5a01]);

        // 2. VRR / G-Sync timing (_nv025573rm), stall-lock packing (_nv025557rm), RG vtotal (_nv035189rm)
        let vrr = Nv0073VrrTimingParams {
            sub_device_instance: 0,
            head: 0,
            pclk_khz: 594_000,
            h_total: 4400,
            v_total_min: 2250,
            v_total_max: 4500,
            min_refresh_milli_hz: 48_000,
            max_refresh_milli_hz: 120_000,
            ..Default::default()
        };
        assert_eq!(
            vrr.compute_vrr_ext_ns10().unwrap(),
            ((4400u64 * 100_000) / 594_000) * (4500 - 2250)
        );
        let vrr_en = Nv0073VrrHeadEnableParams {
            head: 2,
            b_enable_vrr: 1,
            b_oneshot_mode: 1,
            b_stall_lock: 1,
            vrr_flip_mode: 2,
            stall_lock_pin: 7,
            b_low_latency: 1,
            b_force_release: 1,
            b_allow_tearing: 0,
            b_crash_sync: 1,
            ..Default::default()
        };
        assert_eq!(vrr_en.pack_vrr_head_enable_flags(), 0x000d_87ba);
        assert_eq!(
            rg_effective_vtotal(2250, (100 << 16) | 0x4000, (50 << 16) | 0x4000, 0x11),
            2250 + 200 + 100
        );

        // 3. HDR10 CTA-861.3 DRM InfoFrame (0x87)
        let hdr = Hdr10StaticMetadata {
            eotf: 2, // SMPTE ST 2084 PQ
            metadata_desc_id: 0,
            display_primaries_x: [34000, 13250, 7500],
            display_primaries_y: [16000, 34500, 3000],
            white_point_x: 15635,
            white_point_y: 16450,
            max_display_mastering_luminance: 1000,
            min_display_mastering_luminance: 50,
            max_cll: 1000,
            max_fall: 400,
        };
        let pkt = hdr.pack_cta861_drm_infoframe();
        assert_eq!(pkt[0], CTA861_DRM_INFOFRAME_TYPE);
        assert_eq!(pkt[1], 1);
        assert_eq!(pkt[2], 26);
        assert_eq!(
            Hdr10StaticMetadata::validate_cta861_drm_infoframe(&pkt),
            Ok(())
        );

        // 4. Multi-Head SLI / Mosaic Framelock — UNLOCKED for non-Quadro GPUs!
        assert_eq!(
            sli_framelock_pin_toggle_unlocked(0x1, 0x2, false, false, [true, true, true, true]),
            NV_OK
        );
        assert_eq!(
            sli_framelock_pin_toggle_unlocked(0x3, 0x2, false, false, [true, true, true, true]),
            NV_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            sli_framelock_pin_toggle_unlocked(0x1, 0x2, false, false, [true, true, false, true]),
            NV_ERR_INVALID_OPERATION
        );
        assert_eq!(sli_framelock_status_unlocked(true, 0x03), Ok(0x03));
        let mut fl = FramelockSyncGroup::new();
        assert_eq!(
            fl.arm_and_lock(0xb300, 0, 0x2, 0x3, 60_000, 0x1, 0x2),
            NV_OK
        );
        assert!(fl.locked);
    }

    #[test]
    fn all_head_mask_and_head_window_assignment() {
        let mut disp = DisplayEngineState::new_headless();
        let mut irqs = DispIrqRegistry::new();
        disp.configure_display(ArchFamily::Ampere, 4, 0xff, 0x01, &[]);

        // GET_ALL_HEAD_MASK: display index in, usable-head mask out (REA
        // `_nv003169kms+0x698`).
        let mut p = [0u8; 8];
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_ALL_HEAD_MASK,
                &mut p,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes([p[4], p[5], p[6], p[7]]), 0xf);

        // Display indices past the caller's routing limit are rejected.
        p[0..4].copy_from_slice(&5u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_ALL_HEAD_MASK,
                &mut p,
                &mut irqs,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );

        // Undersized parameter block.
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_ALL_HEAD_MASK,
                &mut [0u8; 4],
                &mut irqs,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );

        // GET_VALID_HEAD_WINDOW_ASSIGNMENT: all exposed windows map to head 0.
        let mut win = [0xa5u8; 36];
        win[0..4].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_VALID_HEAD_WINDOW_ASSIGNMENT,
                &mut win,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes([win[0], win[1], win[2], win[3]]), 0);
        let mut i = 4;
        while i < 12 {
            assert_eq!(win[i], 1, "window {i} not assigned to head 0");
            i += 1;
        }
        while i < 36 {
            assert_eq!(win[i], 0, "window byte {i} not cleared");
            i += 1;
        }
    }

    #[test]
    fn supported_displays_status_and_connector_data() {
        let mut disp = DisplayEngineState::new_headless();
        let mut irqs = DispIrqRegistry::new();
        disp.configure_display(ArchFamily::Ampere, 4, 0xff, 0x05, &[]);

        // GET_SUPPORTED_DISPLAYS (0x730107): subdevice in, display bitmask out.
        let mut p = [0u8; 12];
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED_DISPLAYS,
                &mut p,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes([p[4], p[5], p[6], p[7]]), 0x05);
        assert_eq!(u32::from_le_bytes([p[8], p[9], p[10], p[11]]), 0);

        // Only subdevice instance 0 is valid.
        p[0..4].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED_DISPLAYS,
                &mut p,
                &mut irqs,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED_DISPLAYS,
                &mut [0u8; 8],
                &mut irqs,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );

        // OR_GET_INFO (0x73028b): SOR + single-link TMDS at +0xc/+0x10.
        let mut s = [0xa5u8; 56];
        s[0..4].copy_from_slice(&0u32.to_le_bytes());
        s[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO,
                &mut s,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes([s[0], s[1], s[2], s[3]]), 0);
        assert_eq!(u32::from_le_bytes([s[4], s[5], s[6], s[7]]), 1);
        assert_eq!(u32::from_le_bytes([s[0x08], s[0x09], s[0x0a], s[0x0b]]), 0);
        assert_eq!(
            u32::from_le_bytes([s[0x0c], s[0x0d], s[0x0e], s[0x0f]]),
            2 // SOR
        );
        assert_eq!(
            u32::from_le_bytes([s[0x10], s[0x11], s[0x12], s[0x13]]),
            1 // SOR_SINGLE_TMDS_A
        );
        assert_eq!(
            u32::from_le_bytes([s[0x14], s[0x15], s[0x16], s[0x17]]),
            3 // dither off
        );
        assert_eq!(
            u32::from_le_bytes([s[0x18], s[0x19], s[0x1a], s[0x1b]]),
            0xffff_ffff
        );
        // The whole block was re-zeroed apart from the fields we fill.
        let mut i = 8;
        while i < 56 {
            if !matches!(i, 0x08..=0x1b) {
                assert_eq!(s[i], 0, "byte {i:#x} not cleared");
            }
            i += 1;
        }
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO,
                &mut [0u8; 55],
                &mut irqs,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );
        // Display bit 1 has no connector in the 0x05 profile: report no OR
        // instead of a default SOR/TMDS resource.
        let mut s = [0u8; 56];
        s[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO,
                &mut s,
                &mut irqs,
            ),
            Some(NV_ERR_NOT_SUPPORTED)
        );

        // DFP_GET_INFO (0x731140): HDMI capable, single TMDS link.
        let mut f = [0xa5u8; 16];
        f[0..4].copy_from_slice(&0u32.to_le_bytes());
        f[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(ctrl::NV0073_CTRL_CMD_DFP_GET_INFO, &mut f, &mut irqs,),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes([f[0], f[1], f[2], f[3]]), 0);
        assert_eq!(u32::from_le_bytes([f[4], f[5], f[6], f[7]]), 1);
        let flags = u32::from_le_bytes([f[8], f[9], f[10], f[11]]);
        assert_ne!(flags & ctrl::NV0073_CTRL_DFP_FLAGS_HDMI_CAPABLE, 0);
        assert_ne!(flags & ctrl::NV0073_CTRL_DFP_FLAGS_HDMI_ALLOWED, 0);
        assert_ne!(flags & ctrl::NV0073_CTRL_DFP_FLAGS_LINK_SINGLE, 0);
        assert_ne!(flags & ctrl::NV0073_CTRL_DFP_FLAGS_LANE_SINGLE, 0);
        assert_eq!(u32::from_le_bytes([f[12], f[13], f[14], f[15]]), 0);
        // A display outside the connected mask reports no HDMI sink.
        let mut f2 = [0u8; 16];
        f2[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(ctrl::NV0073_CTRL_CMD_DFP_GET_INFO, &mut f2, &mut irqs,),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes([f2[8], f2[9], f2[10], f2[11]]), 0);

        // GET_CONNECTOR_DATA (0x730250): count at +0x10, entries at +0x14.
        let mut c = [0xa5u8; 72];
        c[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA,
                &mut c,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes([c[0x10], c[0x11], c[0x12], c[0x13]]), 1);
        assert_eq!(u32::from_le_bytes([c[0x14], c[0x15], c[0x16], c[0x17]]), 0);
        assert_eq!(
            u32::from_le_bytes([c[0x18], c[0x19], c[0x1a], c[0x1b]]),
            0x61
        );
        assert_eq!(u32::from_le_bytes([c[0x1c], c[0x1d], c[0x1e], c[0x1f]]), 0);
        // Trailing bytes after the first 0x0c entry must be zeroed.
        let mut i = 0x20;
        while i < 72 {
            assert_eq!(c[i], 0, "connector byte {i:#x} not cleared");
            i += 1;
        }
        assert_eq!(u32::from_le_bytes([c[4], c[5], c[6], c[7]]), 1);

        // Disconnected display: count 0 and no entry data.
        let mut c2 = [0u8; 72];
        c2[4..8].copy_from_slice(&2u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA,
                &mut c2,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        assert_eq!(
            u32::from_le_bytes([c2[0x10], c2[0x11], c2[0x12], c2[0x13]]),
            0
        );
        assert_eq!(
            u32::from_le_bytes([c2[0x18], c2[0x19], c2[0x1a], c2[0x1b]]),
            0
        );
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA,
                &mut [0u8; 68],
                &mut irqs,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );
    }

    #[test]
    fn boot_display_query_reaches_rm_without_a_synthetic_pixel_clock() {
        let mut disp = DisplayEngineState::new_headless();
        let mut irqs = DispIrqRegistry::new();
        for (family, connected) in [(ArchFamily::Volta, 1), (ArchFamily::Ampere, 3)] {
            disp.configure_display(family, 4, 0xff, connected, &[]);
            let mut params = [0; 8];
            // NV0073_CTRL_SYSTEM_GET_BOOT_DISPLAYS_PARAMS for subdevice zero.
            let result = disp.handle_nv0073_ctrl(0x0073_011e, &mut params, &mut irqs);
            assert_eq!(u32::from_le_bytes(params[4..8].try_into().unwrap()), 0);
            assert_eq!(result, None, "no boot handoff is available in this state");
        }
    }

    #[test]
    fn pclk_limit_matches_nv025509rm() {
        let mut disp = DisplayEngineState::new_headless();
        let mut irqs = DispIrqRegistry::new();
        disp.configure_display(ArchFamily::Ampere, 4, 0xff, 0x05, &[]);

        // params[4] = display bit, params[8]/[0xc] = 600 MHz TMDS limit, [0x10] = 0.
        let mut p = [0xa5u8; 20];
        p[0..4].copy_from_slice(&0u32.to_le_bytes());
        p[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_PCLK_LIMIT,
                &mut p,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        let pclk = ctrl::HDMI20_TMDS_MAX_PIXEL_CLOCK_KHZ;
        assert_eq!(u32::from_le_bytes([p[8], p[9], p[10], p[11]]), pclk);
        assert_eq!(u32::from_le_bytes([p[12], p[13], p[14], p[15]]), pclk);
        assert_eq!(u32::from_le_bytes([p[16], p[17], p[18], p[19]]), 0);

        // Disconnected display bit -> INVALID_ARGUMENT (class mask test).
        let mut d = [0u8; 20];
        d[4..8].copy_from_slice(&0x10u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_PCLK_LIMIT,
                &mut d,
                &mut irqs,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );

        // Zero and multi-bit display ids are rejected by `(v - 1) & v`.
        let mut z = [0u8; 20];
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_PCLK_LIMIT,
                &mut z,
                &mut irqs,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );
        let mut m = [0u8; 20];
        m[4..8].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_PCLK_LIMIT,
                &mut m,
                &mut irqs,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );

        // Undersized parameter block.
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_PCLK_LIMIT,
                &mut [0u8; 16],
                &mut irqs,
            ),
            Some(NV_ERR_INVALID_ARGUMENT)
        );

        // No connected display: lookup by params[0] fails first.
        let mut none = DisplayEngineState::new_headless();
        none.configure_display(ArchFamily::Ampere, 4, 0xff, 0, &[]);
        let mut n = [0u8; 20];
        n[4..8].copy_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            none.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_PCLK_LIMIT,
                &mut n,
                &mut irqs,
            ),
            Some(NV_ERR_OBJECT_NOT_FOUND)
        );
    }

    #[test]
    fn display_power_control_matches_nv058354rm() {
        let mut disp = DisplayEngineState::new_headless();
        // 2 = enable, 1 = disable. The RM tracks a sticky bit and rejects a
        // repeated transition with NV_ERR_INVALID_ARGUMENT. Unknown selectors
        // are surfaced as 0x1000|value so a live trace identifies them.
        assert_eq!(disp.handle_disp_power_ctrl(2), NV_OK);
        assert!(disp.disp_power_enabled);
        assert_eq!(disp.handle_disp_power_ctrl(2), NV_ERR_INVALID_ARGUMENT);
        assert_eq!(disp.handle_disp_power_ctrl(1), NV_OK);
        assert!(!disp.disp_power_enabled);
        assert_eq!(disp.handle_disp_power_ctrl(1), NV_ERR_INVALID_ARGUMENT);
        assert_eq!(disp.handle_disp_power_ctrl(0), 0x1000);
        assert_eq!(disp.handle_disp_power_ctrl(3), 0x1003);
    }

    #[test]
    fn e2e_boot_to_kms_full_pipeline() {
        let mut disp = DisplayEngineState::new_headless();
        let mut irqs = DispIrqRegistry::new();

        // Step 1: Boot synthetic Volta display SKU with 256-byte EDID (base + CTA-861)
        let mut fake_edid = [0u8; 256];
        fake_edid[0..8].copy_from_slice(&[0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00]);
        fake_edid[126] = 1; // 1 CTA-861 extension block
        fake_edid[128] = 0x02; // CTA-861 tag
        fake_edid[129] = 0x03; // Revision 3
        disp.configure_display(ArchFamily::Volta, 4, 0xff, 0x03, &fake_edid);

        // Step 2: EDID read via NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2
        let mut edid_buf = [0u8; 16 + 256];
        edid_buf[4..8].copy_from_slice(&1u32.to_le_bytes());
        edid_buf[8..12].copy_from_slice(&256u32.to_le_bytes());
        let rc = disp.handle_nv0073_ctrl(
            ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2,
            &mut edid_buf,
            &mut irqs,
        );
        assert_eq!(rc, Some(NV_OK));
        assert_eq!(
            u32::from_le_bytes([edid_buf[8], edid_buf[9], edid_buf[10], edid_buf[11]]),
            256
        );
        assert_eq!(edid_buf[16..24], fake_edid[0..8]);

        // Step 3: Modeset Head 0 -> SOR 0 @ 3840x2160
        assert_eq!(disp.modeset_head(0, 0, 5, 3840, 2160), Ok(()));
        assert_eq!(unpack_raster_active(disp.raster_active[0]), (3840, 2160));

        // Step 4: Allocate DispCommon, DispSfUser, Core, Window, WindowImm, Cursor channels
        let common = disp
            .alloc_object(0x1001, NV04_DISPLAY_COMMON, 0, 0)
            .unwrap();
        assert_eq!(common.rm_class, 0x0073);
        let sf = disp.alloc_object(0x1002, 0xc371, 0, 0).unwrap();
        assert_eq!(sf.user_area_offset, 0x6f_0000);
        let core_ch = disp.alloc_object(0x2001, 0xc37d, 0, 0).unwrap();
        assert_eq!(core_ch.channel_num, 0);
        assert_eq!(core_ch.user_area_offset, 0x68_0000);
        let win_ch = disp.alloc_object(0x2002, 0xc37e, 0, 0).unwrap();
        assert_eq!(win_ch.channel_num, 1);
        assert_eq!(win_ch.user_area_offset, 0x69_0000);
        let win_imm = disp.alloc_object(0x2003, 0xc37b, 0, 0).unwrap();
        assert_eq!(win_imm.channel_num, 0x21);
        let cur_ch = disp.alloc_object(0x2004, 0xc37a, 0, 0).unwrap();
        assert_eq!(cur_ch.channel_num, 0x49);

        // Step 5: Configure DP-MST, VRR/G-Sync, HDR10 InfoFrame 0x87, Unlocked Framelock
        let mut mst_buf = [0u8; 84];
        mst_buf[0x11] = 1; // b_mst
        mst_buf[0x28..0x2c].copy_from_slice(&1u32.to_le_bytes()); // slot_start
        mst_buf[0x2c..0x30].copy_from_slice(&30u32.to_le_bytes()); // slot_end
        mst_buf[0x30..0x34].copy_from_slice(&1200u32.to_le_bytes()); // pbn
        mst_buf[0x34..0x38].copy_from_slice(&30u32.to_le_bytes()); // timeslice
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_DP_SET_STREAM_CONFIG,
                &mut mst_buf,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        let mut vrr_buf = [0u8; 44];
        vrr_buf[0x08..0x0c].copy_from_slice(&594_000u32.to_le_bytes());
        vrr_buf[0x0c..0x0e].copy_from_slice(&4400u16.to_le_bytes());
        vrr_buf[0x18..0x1a].copy_from_slice(&4500u16.to_le_bytes());
        vrr_buf[0x1c..0x1e].copy_from_slice(&2250u16.to_le_bytes());
        vrr_buf[0x20..0x24].copy_from_slice(&48_000u32.to_le_bytes());
        vrr_buf[0x24..0x28].copy_from_slice(&120_000u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_SET_VRR,
                &mut vrr_buf,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        let mut vrr_en_buf = [0u8; 20];
        vrr_en_buf[0x08] = 1; // b_enable_vrr
        vrr_en_buf[0x0a] = 1; // b_stall_lock
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_ENABLE_VRR_HEAD,
                &mut vrr_en_buf,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        let hdr_pkt = Hdr10StaticMetadata {
            eotf: 2,
            max_display_mastering_luminance: 1000,
            max_cll: 1000,
            max_fall: 400,
            ..Default::default()
        }
        .pack_cta861_drm_infoframe();
        let mut od_buf = [0u8; 60];
        od_buf[4..8].copy_from_slice(&1u32.to_le_bytes());
        od_buf[8..12].copy_from_slice(&1u32.to_le_bytes());
        od_buf[12..16].copy_from_slice(&(CTA861_DRM_INFOFRAME_PACKET_LEN as u32).to_le_bytes());
        od_buf[20] = 1;
        od_buf[21..21 + CTA861_DRM_INFOFRAME_PACKET_LEN].copy_from_slice(&hdr_pkt);
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET,
                &mut od_buf,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        assert_eq!(disp.hdr10_active_mask, 0x1);
        assert_eq!(
            disp.framelock
                .arm_and_lock(0xb300, 0, 0x03, 0x03, 120_000, 0x1, 0x2),
            NV_OK
        );

        // Step 6: Core & Window channel commit + atomic page-flip
        let committed_core = disp.commit_channel(0x2001, 0x100, 0).unwrap();
        assert_eq!(committed_core.commit_count, 1);
        let flipped_win = disp.commit_channel(0x2002, 0x200, 0xfb01).unwrap();
        assert_eq!(flipped_win.page_flip_count, 1);
        assert_eq!(flipped_win.active_surface_handle, 0xfb01);

        // Step 7: Register & dispatch vblank + RG-line IRQ callbacks
        let vb_slot = irqs
            .register(DispIrqEventKind::Vblank, 0xb300, 0, 0, 0xdead_0001, 0x11)
            .unwrap();
        let rg_slot = irqs
            .register(DispIrqEventKind::RgLine, 0xb300, 0, 1080, 0xdead_0002, 0x22)
            .unwrap();
        assert_eq!(irqs.increment_vblank(0), Ok(1));
        let mut matched = [DispIrqCallback::default(); 4];
        assert_eq!(
            irqs.collect_matching(DispIrqEventKind::Vblank, 0xb300, 0, &mut matched),
            1
        );
        assert_eq!(
            irqs.collect_matching(DispIrqEventKind::RgLine, 0xb300, 0, &mut matched),
            1
        );

        // Step 8: DMA-BUF / PRIME export
        let dmabuf_idx = disp
            .export_dmabuf(drm_gem::NvDmaBufExportMetadata {
                gpu_id: 0xb300,
                gem_handle: 7,
                rm_memory_handle: 0xfb01,
                object_type: drm_gem::DrmNvidiaGemObjectType::DmaBuf as u32,
                phys_addr: 0x1_0000_0000,
                size_bytes: 3840 * 2160 * 4,
                pitch_bytes: 3840 * 4,
                page_kind: 0xfe,
                block_linear: 1,
                compressible: 0,
                scanout_capable: 1,
                read_only: 0,
            })
            .unwrap();
        assert_eq!(dmabuf_idx, 0);

        // Step 9: Clean teardown
        assert!(disp.release_dmabuf(7));
        assert!(irqs.unregister(vb_slot));
        assert!(irqs.unregister(rg_slot));
        for h in [0x2004, 0x2003, 0x2002, 0x2001, 0x1002, 0x1001] {
            // Backed slots hand their allocation token back through detach;
            // free_object refuses them so a token can never be dropped.
            assert!(disp.detach_object(h).is_some());
        }
    }

    #[test]
    fn dp_mst_slot_reconfig_is_transactional_and_sst_releases_old_slots() {
        let mut mst = DpMstTopologyState::new();
        let s0 = Nv0073DpConfigStreamParams {
            head: 0,
            b_mst: 1,
            slot_start: 1,
            slot_end: 10,
            ..Default::default()
        };
        let s1 = Nv0073DpConfigStreamParams {
            head: 1,
            b_mst: 1,
            slot_start: 11,
            slot_end: 20,
            ..Default::default()
        };
        assert_eq!(mst.configure_stream(&s0), Ok(()));
        assert_eq!(mst.configure_stream(&s1), Ok(()));
        let mask_before = mst.allocated_slot_mask;

        // Reconfiguring head 0 to overlap head 1 must fail WITHOUT clearing head 0's slots.
        let bad = Nv0073DpConfigStreamParams {
            head: 0,
            b_mst: 1,
            slot_start: 15,
            slot_end: 25,
            ..Default::default()
        };
        assert_eq!(mst.configure_stream(&bad), Err(NV_ERR_INVALID_STATE));
        assert_eq!(mst.allocated_slot_mask, mask_before);

        // Switching head 0 from MST to SST must release slots 1..=10.
        let sst = Nv0073DpConfigStreamParams {
            head: 0,
            b_mst: 0,
            ..Default::default()
        };
        assert_eq!(mst.configure_stream(&sst), Ok(()));
        assert_eq!(mst.allocated_slot_mask & ((1u64 << 11) - 2), 0);
        // Slots 1..=10 are now free for another stream.
        let reuse = Nv0073DpConfigStreamParams {
            head: 2,
            b_mst: 1,
            slot_start: 1,
            slot_end: 10,
            ..Default::default()
        };
        assert_eq!(mst.configure_stream(&reuse), Ok(()));
    }

    #[test]
    fn export_dmabuf_rejects_duplicate_active_gem_handle() {
        let mut disp = DisplayEngineState::new_headless();
        let meta = drm_gem::NvDmaBufExportMetadata {
            gpu_id: 0xb300,
            gem_handle: 42,
            size_bytes: 4096,
            ..Default::default()
        };
        assert_eq!(disp.export_dmabuf(meta), Ok(0));
        assert_eq!(disp.export_dmabuf(meta), Err(NV_ERR_INVALID_STATE));
        assert!(disp.release_dmabuf(42));
        assert_eq!(disp.export_dmabuf(meta), Ok(0));
    }

    #[test]
    fn only_display_channel_classes_carry_a_cpu_mapping() {
        // `_nv000750kms` maps a channel handle; DispCommon / display-sw classes have
        // no push buffer and therefore no CPU-mappable region.
        assert_eq!(disp_channel_mem_size(0xc67d), DISP_CHANNEL_MEM_SIZE);
        assert_eq!(disp_channel_mem_size(0x917a), DISP_CHANNEL_MEM_SIZE);
        assert_eq!(disp_channel_mem_size(0xc77f), DISP_CHANNEL_MEM_SIZE);
        assert_eq!(disp_channel_mem_size(NV04_DISPLAY_COMMON), 0);
        assert_eq!(disp_channel_mem_size(NVC372_DISPLAY_SW), 0);
        assert_eq!(disp_channel_mem_size(0xc670), 0);
    }

    #[test]
    fn display_channel_map_resolves_through_the_channel_object() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x01, &[]);
        // The live sequence at `_nv000750kms+0xf9`: allocate the core channel
        // (0xc67d on Turing) and then map that same handle for 0x1000 bytes.
        assert_eq!(
            disp.alloc_object(0x1000e, 0xc67d, 0, 0)
                .map(|s| s.channel_num),
            Ok(0)
        );
        assert!(disp.owns_channel_object(0x1000e));
        // Before the backing exists the map must not invent an address.
        assert_eq!(
            disp.map_channel_memory(0x1000e, 0, 0x1000),
            Err(NV_ERR_INVALID_STATE)
        );
        assert_eq!(
            disp.attach_channel_memory(
                0x1000e,
                0xffff_8880_0000_1000,
                0x1_2345_6000,
                DISP_CHANNEL_MEM_SIZE,
                0x42,
            ),
            Ok(())
        );
        assert_eq!(
            disp.map_channel_memory(0x1000e, 0, 0x1000),
            Ok(0xffff_8880_0000_1000)
        );
        assert_eq!(
            disp.map_channel_memory(0x1000e, 0x20, 0xfe0),
            Ok(0xffff_8880_0000_1020)
        );
        // Stock range rules: offset at/past the end is INVALID_BASE, an empty or
        // overrunning length is INVALID_LIMIT.
        assert_eq!(
            disp.map_channel_memory(0x1000e, u64::from(DISP_CHANNEL_MEM_SIZE), 1),
            Err(NV_ERR_INVALID_BASE)
        );
        assert_eq!(
            disp.map_channel_memory(0x1000e, 0, u64::from(DISP_CHANNEL_MEM_SIZE) + 1),
            Err(NV_ERR_INVALID_LIMIT)
        );
        assert_eq!(
            disp.map_channel_memory(0x1000e, 0, 0),
            Err(NV_ERR_INVALID_LIMIT)
        );
        // One backing per object.
        assert_eq!(
            disp.attach_channel_memory(0x1000e, 0x1, 0x2, DISP_CHANNEL_MEM_SIZE, 3),
            Err(NV_ERR_INVALID_STATE)
        );
        // A handle the display engine does not own falls through to the RM.
        assert!(!disp.owns_channel_object(0x1000f));
        assert_eq!(
            disp.map_channel_memory(0x1000f, 0, 0x1000),
            Err(NV_ERR_OBJECT_NOT_FOUND)
        );
        // FREE hands the allocation owner and bus address back to the caller.
        let slot = disp.detach_object(0x1000e).expect("live slot");
        assert_eq!(slot.mem_alloc, 0x42);
        assert_eq!(slot.mem_bus, 0x1_2345_6000);
        assert!(!disp.owns_channel_object(0x1000e));
        assert_eq!(
            disp.map_channel_memory(0x1000e, 0, 0x1000),
            Err(NV_ERR_OBJECT_NOT_FOUND)
        );
    }

    #[test]
    fn display_common_object_has_no_mappable_memory() {
        let mut disp = DisplayEngineState::new_headless();
        assert_eq!(
            disp.alloc_object(0x10001, NV04_DISPLAY_COMMON, 0, 0)
                .map(|s| s.rm_class),
            Ok(NV04_DISPLAY_COMMON)
        );
        assert!(disp.owns_channel_object(0x10001));
        assert_eq!(
            disp.map_channel_memory(0x10001, 0, 8),
            Err(NV_ERR_INVALID_STATE)
        );
        // Attaching a buffer to a class without a CPU-mappable region is refused,
        // so the mapping rule is the class's, not the caller's.
        assert_eq!(
            disp.attach_channel_memory(0x10001, 0x1000, 0x2000, DISP_CHANNEL_MEM_SIZE, 7),
            Err(NV_ERR_INVALID_ARGUMENT)
        );
        assert_eq!(
            disp.attach_channel_memory(0x10002, 0x1000, 0x2000, DISP_CHANNEL_MEM_SIZE, 7),
            Err(NV_ERR_OBJECT_NOT_FOUND)
        );
    }

    /// Live core-channel bring-up: `0xc67d`, `0x1000`-byte page, PUT/GET at
    /// `+0x00`/`+0x04`, methods from `+0x08`.
    fn turing_core_channel() -> DisplayEngineState {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x01, &[]);
        disp.alloc_object(0x2001, 0xc67d, 0, 0).unwrap();
        disp.attach_channel_memory(
            0x2001,
            0xffff_8880_0000_1000,
            0x1_2345_6000,
            DISP_CHANNEL_MEM_SIZE,
            9,
        )
        .unwrap();
        disp
    }

    #[test]
    fn channel_progress_words_are_the_stock_page_header() {
        // `_nv000750kms` maps one 0x1000-byte page per channel; the two progress
        // words sit at the front and the 0xfd0-byte push buffer follows them.
        assert_eq!(DISP_CHANNEL_PUT_OFFSET, 0x00);
        assert_eq!(DISP_CHANNEL_GET_OFFSET, 0x04);
        assert_eq!(DISP_CHANNEL_PB_OFFSET, 0x08);
        assert_eq!(DISP_CHANNEL_PB_SIZE, 0x0fd0);
        const { assert!(DISP_CHANNEL_PB_OFFSET + DISP_CHANNEL_PB_SIZE <= DISP_CHANNEL_MEM_SIZE) };
        // `NVC370_CTRL_CMD_*` idle query wire layout (`_nv002846kms`: 0x14 bytes,
        // `{subDevice, chan+0x8, 0, status}`).
        assert_eq!(core::mem::size_of::<Nvc370ChannelIdleParams>(), 0x14);
        assert_eq!(core::mem::offset_of!(Nvc370ChannelIdleParams, status), 0x10);
        assert_eq!(NVC370_CTRL_CMD_CHANNEL_IDLE, 0xc370_0104);
    }

    #[test]
    fn engine_publishes_the_put_it_was_handed_as_get() {
        let mut disp = turing_core_channel();
        // Fresh channel: PUT == GET == 0, so the engine starts idle.
        assert_eq!(disp.engine_idle(0x2001), Some(true));
        assert!(disp.engine_all_idle());
        // NVKMS wrote 0x400 bytes of methods and kicked; the engine executes
        // them and publishes GET = PUT, which is exactly what `_nv002887kms`
        // reads from page+4.
        assert_eq!(disp.channel_put(0x2001, 0x400), Some(0x400));
        assert_eq!(disp.engine_progress(0x2001, 0x400), Some(0x400));
        assert_eq!(disp.channel_object(0x2001).unwrap().get_offset, 0x400);
        assert_eq!(disp.channel_object(0x2001).unwrap().put_offset, 0x400);
        assert_eq!(disp.engine_idle(0x2001), Some(true));
    }

    #[test]
    fn engine_progress_replays_the_full_push_buffer_wrap() {
        // Observed failure state: the CPU filled the whole 0xfd0-byte buffer
        // (`used` = 4040 = 0xfc8 bytes, 2 words free) and `_nv002887kms(chan, 2)`
        // waited for the engine. Publishing GET = PUT for that push is what
        // makes the wrap branch (`maxGet != 0`) run and free the buffer.
        let mut disp = turing_core_channel();
        let full = DISP_CHANNEL_PB_SIZE - 8;
        assert_eq!(full, 4040);
        assert_eq!(disp.channel_put(0x2001, full), Some(full));
        assert_eq!(disp.engine_progress(0x2001, full), Some(full));
        assert_eq!(disp.engine_idle(0x2001), Some(true));
        // After the wrap NVKMS kicks with PUT = 0; the engine follows it back
        // down (GET is a byte offset in the same buffer, not a monotonic count).
        assert_eq!(disp.channel_put(0x2001, 0), Some(0));
        assert_eq!(disp.engine_progress(0x2001, 0), Some(0));
        assert_eq!(disp.channel_object(0x2001).unwrap().get_offset, 0);
        assert_eq!(disp.channel_object(0x2001).unwrap().put_offset, 0);
        assert_eq!(disp.engine_idle(0x2001), Some(true));
    }

    #[test]
    fn engine_progress_needs_a_live_backed_channel() {
        let mut disp = DisplayEngineState::new_headless();
        disp.alloc_object(0x3001, 0xc67d, 0, 0).unwrap();
        // Allocated but not mapped yet: NVKMS has no page to poll.
        assert_eq!(disp.engine_progress(0x3001, 0x40), None);
        assert!(!disp.any_backed_channel());
        assert_eq!(disp.engine_idle(0x3001), Some(true));
        // Unknown handle: no publish target, and no idle answer.
        assert_eq!(disp.engine_progress(0x3002, 0x40), None);
        assert_eq!(disp.engine_idle(0x3002), None);
        // DispCommon never has a page.
        disp.alloc_object(0x3003, NV04_DISPLAY_COMMON, 0, 0)
            .unwrap();
        assert_eq!(disp.engine_progress(0x3003, 0x40), None);
    }

    #[test]
    fn engine_all_idle_covers_every_backed_channel() {
        let mut disp = turing_core_channel();
        disp.alloc_object(0x2002, 0xc67e, 0, 0).unwrap();
        disp.attach_channel_memory(
            0x2002,
            0xffff_8880_0000_2000,
            0x1_2345_7000,
            DISP_CHANNEL_MEM_SIZE,
            10,
        )
        .unwrap();
        let mut handles = [0u32; MAX_DISP_CHANNEL_SLOTS];
        assert_eq!(disp.backed_channel_handles(&mut handles), 2);
        assert_eq!(&handles[..2], &[0x2001, 0x2002]);
        assert!(disp.any_backed_channel());
        assert!(disp.engine_all_idle());
        // The CPU advanced channel 0x2001's PUT but the engine has not run yet:
        // the idle query must not answer 1 until the completion is published.
        assert_eq!(disp.channel_put(0x2001, 0x80), Some(0x80));
        assert!(!disp.engine_all_idle());
        assert_eq!(disp.engine_idle(0x2001), Some(false));
        assert_eq!(disp.engine_progress(0x2001, 0x80), Some(0x80));
        assert!(disp.engine_all_idle());
        // `commit_channel` records a PUT the same way the hardware sees it.
        disp.commit_channel(0x2002, 0x100, 0).unwrap();
        assert!(disp.engine_all_idle());
        assert_eq!(disp.backed_channel_handles(&mut handles), 2);
        // Freeing the last backed channel leaves nothing to publish.
        disp.detach_object(0x2001);
        disp.detach_object(0x2002);
        assert!(!disp.any_backed_channel());
        assert!(disp.engine_all_idle());
        assert_eq!(disp.backed_channel_handles(&mut handles), 0);
    }

    #[test]
    fn engine_is_busy_between_the_cpu_put_and_the_completion() {
        let mut disp = turing_core_channel();
        // NVKMS writes page+0 (the kernel service mirrors it into the model);
        // until the engine runs, GET still names the previous position.
        assert_eq!(disp.channel_put(0x2001, 0xfc8), Some(0xfc8));
        let slot = disp.channel_object(0x2001).unwrap();
        assert_eq!((slot.put_offset, slot.get_offset), (0xfc8, 0));
        assert_eq!(disp.engine_idle(0x2001), Some(false));
        assert!(!disp.engine_all_idle());
        // The engine's completion path publishes GET = PUT.
        assert_eq!(disp.engine_progress(0x2001, 0xfc8), Some(0xfc8));
        let slot = disp.channel_object(0x2001).unwrap();
        assert_eq!((slot.put_offset, slot.get_offset), (0xfc8, 0xfc8));
        assert_eq!(disp.engine_idle(0x2001), Some(true));
        assert!(disp.engine_all_idle());
        // A PUT outside the push-buffer ring is not a valid kick.
        assert_eq!(disp.channel_put(0x2001, DISP_CHANNEL_PB_SIZE), None);
        assert_eq!(disp.channel_put(0x2001, 0xffff_ffff), None);
        // Channels without a page cannot record a CPU PUT either.
        disp.alloc_object(0x2003, 0xc37d, 0, 0).unwrap();
        assert_eq!(disp.channel_put(0x2003, 0x10), None);
        assert_eq!(disp.channel_put(0x2004, 0x10), None);
    }

    #[test]
    fn display_notification_completion_matches_the_waiter_masks() {
        // `_nv002929kms` -> `_nv000172kms` (NvDisplay HAL +0xc8): it shifts the
        // slot index left by 2 (4 dwords per slot) and builds, from
        // `edx=0x1e, ecx=0x1f, r8d=2`,
        //   mask     = (0xffffffff >> ((~0x1f & 0x1f) + (0x1e & 0x1f))) << 0x1e
        //            = 0xc0000000,
        //   expected = 2 << 0x1e = 0x80000000.
        assert_eq!(DISP_NOTIFY_NVDISP_DONE & 0xc000_0000, 0x8000_0000);
        assert_eq!(disp_notify_complete_value(ArchFamily::Ampere), 0x8000_0000);
        assert_eq!(disp_notify_complete_value(ArchFamily::Turing), 0x8000_0000);
        // First slot `_nv002784kms` arms during `nvKmsAllocDevice`
        // (subdev 0, window 0): 1 + 0*4 + 0 = 1 -> byte 0x10 in the surface.
        assert_eq!(disp_notify_slot_offset(1), 0x1010);
        assert_eq!(
            disp_notify_slot_offset(1) - DISP_NOTIFY_SURFACE_OFFSET,
            0x10
        );

        // EVO HAL `+0xc8` (`_nv000393kms`, word 0) and `_nv000197kms` (word 4)
        // use `edx=0, ecx=0, r8d=1`: mask/expected 0x1.
        assert_eq!(DISP_NOTIFY_EVO_DONE & 1, 1);
        assert_eq!(disp_notify_complete_value(ArchFamily::Pascal), 1);
        assert_eq!(DISP_NOTIFY_EVO_WORD0_OFFSET, 0x1000);
        assert_eq!(DISP_NOTIFY_EVO_WORD4_OFFSET, 0x1010);
    }

    #[test]
    fn display_notification_publish_posts_offset_exact_slots() {
        let mut surface = [0u32; (DISP_NOTIFY_SURFACE_SIZE / 4) as usize];
        disp_notify_publish(&mut surface, ArchFamily::Ampere, u32::MAX);
        // Slot 1 (0x10) is the word that times out today; slots 0..=16 are
        // all armed by `_nv002784kms`/`_nv000707kms` across subdevices/windows.
        for slot in 0..=DISP_NOTIFY_SLOT_MAX {
            assert_eq!(surface[(slot * 4) as usize], DISP_NOTIFY_NVDISP_DONE);
        }
        // The next word belongs to the following slot and stays untouched.
        assert_eq!(surface[(DISP_NOTIFY_SLOT_MAX * 4 + 4) as usize], 0);
        // A word written this way satisfies the waiter exactly.
        assert_eq!(surface[4] & 0xc000_0000, 0x8000_0000);

        let mut evo = [0u32; 8];
        // Word 0 completes only for slot 0; word 4 is a separate waiter.
        disp_notify_publish(&mut evo, ArchFamily::Maxwell2, 1);
        assert_eq!(evo[0], DISP_NOTIFY_EVO_DONE);
        assert_eq!(evo[4], 0);
        assert_eq!(evo[1], 0);
        let mut evo = [0u32; 8];
        // Slot 1 completes word 4 only.
        disp_notify_publish(&mut evo, ArchFamily::Maxwell2, 2);
        assert_eq!(evo[0], 0);
        assert_eq!(evo[4], DISP_NOTIFY_EVO_DONE);
        let mut evo = [0u32; 8];
        disp_notify_publish(&mut evo, ArchFamily::Maxwell2, 3);
        assert_eq!(evo[0], DISP_NOTIFY_EVO_DONE);
        assert_eq!(evo[4], DISP_NOTIFY_EVO_DONE);
        let mut evo = [0u32; 8];
        disp_notify_publish(&mut evo, ArchFamily::Maxwell2, 0);
        assert_eq!(evo, [0u32; 8]);
    }

    #[test]
    fn late_completion_after_idle_keeps_get_monotonic() {
        let mut disp = turing_core_channel();
        assert_eq!(disp.channel_put(0x2001, 0x80), Some(0x80));
        assert_eq!(disp.channel_put(0x2001, 0x100), Some(0x100));
        // The newer push completes and the channel goes idle.
        assert_eq!(disp.engine_progress(0x2001, 0x100), Some(0x100));
        assert_eq!(disp.engine_idle(0x2001), Some(true));
        // A retained older sample must not be mistaken for a new kick.
        assert_eq!(disp.engine_progress(0x2001, 0x80), Some(0x100));
        let slot = disp.channel_object(0x2001).unwrap();
        assert_eq!((slot.put_offset, slot.get_offset), (0x100, 0x100));
        assert_eq!(disp.engine_idle(0x2001), Some(true));
        // A genuine kick that wraps still completes.
        assert_eq!(disp.channel_put(0x2001, 0), Some(0));
        assert_eq!(disp.engine_progress(0x2001, 0), Some(0));
        assert_eq!(disp.engine_idle(0x2001), Some(true));
    }

    #[test]
    fn intermediate_completion_within_a_zero_crossing_span() {
        let mut disp = turing_core_channel();
        assert_eq!(disp.channel_put(0x2001, 0xc00), Some(0xc00));
        assert_eq!(disp.engine_progress(0x2001, 0xc00), Some(0xc00));
        // The CPU wraps: the pending span 0xc00 -> 0x100 is 0x2d0 bytes.
        assert_eq!(disp.channel_put(0x2001, 0x100), Some(0x100));
        // An intermediate completion 0x80 into the span must advance GET; a
        // 32-bit subtraction before the modulus would measure only 0x30.
        assert_eq!(disp.engine_progress(0x2001, 0xc80), Some(0xc80));
        assert_eq!(disp.engine_idle(0x2001), Some(false));
        assert_eq!(disp.engine_progress(0x2001, 0x100), Some(0x100));
        assert_eq!(disp.engine_idle(0x2001), Some(true));
    }

    #[test]
    fn retained_sample_from_an_earlier_lap_is_rejected() {
        let mut disp = turing_core_channel();
        assert_eq!(disp.channel_put(0x2001, 0x80), Some(0x80));
        let old_seq = disp.kick_generation(0x2001).unwrap();
        assert_eq!(
            disp.engine_progress_sampled(0x2001, 0x80, old_seq),
            Some(0x80)
        );
        // Complete a full lap: 0xfc8, then 0.
        assert_eq!(disp.channel_put(0x2001, 0xfc8), Some(0xfc8));
        assert_eq!(disp.engine_progress(0x2001, 0xfc8), Some(0xfc8));
        assert_eq!(disp.channel_put(0x2001, 0), Some(0));
        assert_eq!(disp.engine_progress(0x2001, 0), Some(0));
        // Kick to the same offset again; the retained sample matches by offset
        // but belongs to the previous lap.
        assert_eq!(disp.channel_put(0x2001, 0x80), Some(0x80));
        assert_eq!(disp.engine_progress_sampled(0x2001, 0x80, old_seq), Some(0));
        assert_eq!(disp.engine_idle(0x2001), Some(false));
        let current = disp.kick_generation(0x2001).unwrap();
        assert_eq!(
            disp.engine_progress_sampled(0x2001, 0x80, current),
            Some(0x80)
        );
        assert_eq!(disp.engine_idle(0x2001), Some(true));
    }

    #[test]
    fn recycled_channel_handle_has_a_new_allocation_generation() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x01, &[]);
        let first = disp.alloc_object_for(7, 0x2001, 0xc67d, 0, 0).unwrap();
        disp.detach_object_for(7, 0x2001).unwrap();
        let second = disp.alloc_object_for(7, 0x2001, 0xc67d, 0, 0).unwrap();
        assert_ne!(first.alloc_seq, 0);
        assert_ne!(first.alloc_seq, second.alloc_seq);
    }

    #[test]
    fn client_teardown_retires_only_that_clients_slots() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x01, &[]);
        for (client, handle) in [(1u32, 0x10u32), (1, 0x11), (2, 0x10)] {
            disp.alloc_object_for(client, handle, 0xc67d, 0, 0).unwrap();
        }
        disp.attach_channel_memory_for(1, 0x10, 0x1000, 0x2000, DISP_CHANNEL_MEM_SIZE, 7)
            .unwrap();
        let mut tokens = [0u64; 8];
        assert_eq!(disp.take_client_memory_chunk(1, &mut tokens), 2);
        assert_eq!(&tokens[..2], &[7, 0]);
        assert!(!disp.owns_channel_object_for(1, 0x10));
        assert!(!disp.owns_channel_object_for(1, 0x11));
        assert!(disp.owns_channel_object_for(2, 0x10));
        assert_eq!(disp.take_client_memory_chunk(1, &mut tokens), 0);
    }

    #[test]
    fn gpu_teardown_needs_an_assigned_owner_and_skips_internal_slots() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x01, &[]);
        disp.alloc_object_for(7, 0x2001, 0xc67d, 0, 0).unwrap();
        disp.attach_channel_memory_for(7, 0x2001, 0x1000, 0x2000, DISP_CHANNEL_MEM_SIZE, 7)
            .unwrap();

        let mut tokens = [0u64; 8];
        // A freshly allocated slot is unassigned, so GPU 0 does not own it.
        assert_eq!(disp.take_gpu_memory_chunk(0, &mut tokens), 0);
        assert!(disp.owns_channel_object_for(7, 0x2001));

        // Explicit GPU 0 ownership is distinct from "unassigned".
        assert!(disp.set_channel_gpu_for(7, 0x2001, 0));
        assert_eq!(disp.take_gpu_memory_chunk(0, &mut tokens), 1);
        assert_eq!(tokens[0], 7);
        assert!(!disp.owns_channel_object_for(7, 0x2001));

        // Internal (handle-only) slots stay outside every GPU drain even if a
        // caller forces the ownership fields.
        disp.alloc_object(0x2002, 0xc67d, 0, 0).unwrap();
        let internal = (0..MAX_DISP_CHANNEL_SLOTS)
            .find(|&i| disp.channels[i].active && disp.channels[i].h_object == 0x2002)
            .expect("internal slot");
        disp.channels[internal].gpu = 0;
        disp.channels[internal].gpu_assigned = true;
        assert_eq!(disp.take_gpu_memory_chunk(0, &mut tokens), 0);
        assert!(disp.channels[internal].active);
    }

    #[test]
    fn gpu_assignment_refuses_a_silent_owner_change() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x01, &[]);
        disp.alloc_object_for(7, 0x2001, 0xc67d, 0, 0).unwrap();
        disp.attach_channel_memory_for(7, 0x2001, 0x1000, 0x2000, DISP_CHANNEL_MEM_SIZE, 7)
            .unwrap();

        assert!(disp.set_channel_gpu_for(7, 0x2001, 0));
        // Idempotent for the current owner.
        assert!(disp.set_channel_gpu_for(7, 0x2001, 0));
        // A second owner is refused; the backing did not move with it.
        assert!(!disp.set_channel_gpu_for(7, 0x2001, 1));

        let mut tokens = [0u64; 8];
        assert_eq!(disp.take_gpu_memory_chunk(1, &mut tokens), 0);
        assert!(disp.owns_channel_object_for(7, 0x2001));
        assert_eq!(disp.take_gpu_memory_chunk(0, &mut tokens), 1);
        assert_eq!(tokens[0], 7);
    }

    #[test]
    fn ambiguous_handle_operations_reject_rather_than_guess() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x01, &[]);
        for client in [1u32, 2] {
            disp.alloc_object_for(client, 0x2001, 0xc67d, 0, 0).unwrap();
            disp.attach_channel_memory_for(
                client,
                0x2001,
                0xffff_8880_0000_1000,
                0x1_2345_6000,
                DISP_CHANNEL_MEM_SIZE,
                9,
            )
            .unwrap();
        }
        // Handle-only operations cannot pick a client and must not move the
        // first slot they find.
        assert_eq!(disp.engine_progress(0x2001, 0x80), None);
        assert!(disp.channel_object(0x2001).is_none());
        assert!(disp.detach_object(0x2001).is_none());
        assert!(!disp.free_object(0x2001));
        assert!(!disp.owns_channel_object(0x2001));
        assert_eq!(
            disp.map_channel_memory(0x2001, 0, 4),
            Err(NV_ERR_OBJECT_NOT_FOUND)
        );
        assert_eq!(disp.engine_idle_for(1, 0x2001), Some(true));
        assert_eq!(disp.engine_idle_for(2, 0x2001), Some(true));
    }
    #[test]
    fn display_caps_page_initializes_sor_and_head_limits() {
        let mut page = [0u8; super::DISP_CAPS_PAGE_SIZE as usize];
        assert!(super::init_display_caps_page(0xc673, 0xff, &mut page));
        let rd = |o: usize| u32::from_le_bytes([page[o], page[o + 1], page[o + 2], page[o + 3]]);
        assert_eq!(rd(0x000) & 0x0f, 0x01); // head 0
        assert_eq!(rd(0x000) & 0xf00, 0x100); // SOR 0
        assert_eq!(rd(0x004) & 0xff, 0xff); // windows 0..7
                                            // The capability page advertises exactly the allocator mask.
        let mut narrow = [0u8; super::DISP_CAPS_PAGE_SIZE as usize];
        assert!(super::init_display_caps_page(0xc673, 0x01, &mut narrow));
        assert_eq!(
            u32::from_le_bytes([narrow[4], narrow[5], narrow[6], narrow[7]]),
            0x01
        );
        let mut fallback = [0u8; super::DISP_CAPS_PAGE_SIZE as usize];
        assert!(super::init_display_caps_page(0xc673, 0, &mut fallback));
        assert_eq!(
            u32::from_le_bytes([fallback[4], fallback[5], fallback[6], fallback[7]]),
            0xff
        );
        assert_eq!(rd(0x5e8), 0x85); // head pclk max 1.33 GHz
        assert_eq!(rd(0x144) & (1 << 8), 1 << 8); // single-link TMDS
        assert_eq!(rd(0x144) & (1 << 28), 1 << 28); // HDMI FRL on Ampere
        assert_eq!((rd(0x608) >> 16) & 0xff, 0x3c); // 600 MHz TMDS
        assert_eq!(rd(0x608) & 0xff, 0x36); // 540 MHz DP
        let mut turing = [0u8; super::DISP_CAPS_PAGE_SIZE as usize];
        assert!(super::init_display_caps_page(0xc573, 0xff, &mut turing));
        assert_eq!(
            u32::from_le_bytes([turing[0x144], turing[0x145], turing[0x146], turing[0x147]])
                & (1 << 28),
            0
        );
        let mut channel = [0u8; super::DISP_CAPS_PAGE_SIZE as usize];
        assert!(!super::init_display_caps_page(0xc67d, 0xff, &mut channel));
    }

    #[test]
    fn caps_class_0xc573_has_a_sized_page() {
        // CodeRabbit: accepted by init_display_caps_page but sized 0 before.
        assert_eq!(
            super::disp_channel_mem_size(0xc573),
            super::DISP_CAPS_PAGE_SIZE
        );
        assert_eq!(
            super::disp_channel_mem_size(0xc373),
            super::DISP_CAPS_PAGE_SIZE
        );
        assert_eq!(
            super::disp_channel_mem_size(0xc67d),
            super::DISP_CHANNEL_MEM_SIZE
        );
    }

    #[test]
    fn notify_publish_only_touches_consumed_slots() {
        let mut surface = [0u32; (DISP_NOTIFY_SURFACE_SIZE / 4) as usize];
        disp_notify_publish(&mut surface, ArchFamily::Ampere, 0b10);
        assert_eq!(surface[0], 0, "unconsumed slot 0 was published");
        assert_eq!(surface[4], DISP_NOTIFY_NVDISP_DONE, "slot 1 missing");
        assert_eq!(surface[8], 0, "unconsumed slot 2 was published");
        let mut evo = [0u32; 8];
        disp_notify_publish(&mut evo, ArchFamily::Maxwell2, 0);
        assert_eq!(evo[0], 0);
    }

    #[test]
    fn stale_completion_keeps_the_newer_put_busy() {
        let mut disp = turing_core_channel();
        assert_eq!(disp.channel_put(0x2001, 0x100), Some(0x100));
        // Completion based on an older sample: GET moves to the sample, but the
        // newer PUT must stay recorded so the channel is still busy.
        assert_eq!(disp.engine_progress(0x2001, 0x80), Some(0x80));
        let slot = disp.channel_object(0x2001).unwrap();
        assert_eq!((slot.put_offset, slot.get_offset), (0x100, 0x80));
        assert_eq!(disp.engine_idle(0x2001), Some(false));
        assert!(!disp.engine_all_idle());
        // The real completion then clears it.
        assert_eq!(disp.engine_progress(0x2001, 0x100), Some(0x100));
        assert_eq!(disp.engine_idle(0x2001), Some(true));
    }

    #[test]
    fn scoped_free_ignores_another_clients_handle() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x01, &[]);
        disp.alloc_object_for(1, 0x2001, 0xc37d, 0, 0).unwrap();
        disp.alloc_object_for(2, 0x2001, 0xc37d, 0, 0).unwrap();
        // Client 1's free retires only client 1's memoryless slot.
        assert!(disp.free_object_for(1, 0x2001));
        assert_eq!(disp.engine_idle_for(2, 0x2001), Some(true));
        assert!(!disp.owns_channel_object_for(1, 0x2001));
        assert!(disp.owns_channel_object_for(2, 0x2001));
        // A backed slot in another client cannot make this client's free fail.
        disp.attach_channel_memory_for(
            2,
            0x2001,
            0xffff_8880_0000_1000,
            0x1_2345_6000,
            DISP_CHANNEL_MEM_SIZE,
            9,
        )
        .unwrap();
        assert!(!disp.free_object_for(2, 0x2001));
        assert!(disp.owns_channel_object_for(2, 0x2001));
        assert!(!disp.owns_channel_object_for(1, 0x2001));
    }

    #[test]
    fn far_behind_completion_keeps_the_pending_put() {
        let mut disp = turing_core_channel();
        assert_eq!(disp.channel_put(0x2001, 0x800), Some(0x800));
        // A sample far behind the pending PUT must not replace it: distance
        // heuristics are ambiguous, so pending is only moved by channel_put
        // (or by a completion while the engine is already idle).
        assert_eq!(disp.engine_progress(0x2001, 0x10), Some(0x10));
        let slot = disp.channel_object(0x2001).unwrap();
        assert_eq!((slot.put_offset, slot.get_offset), (0x800, 0x10));
        assert_eq!(disp.engine_idle(0x2001), Some(false));
        // The real completion catches up.
        assert_eq!(disp.engine_progress(0x2001, 0x800), Some(0x800));
        assert_eq!(disp.engine_idle(0x2001), Some(true));
    }

    #[test]
    fn duplicate_handles_resolve_by_client() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x01, &[]);
        for client in [1u32, 2] {
            disp.alloc_object_for(client, 0x2001, 0xc67d, 0, 0).unwrap();
            disp.attach_channel_memory_for(
                client,
                0x2001,
                0xffff_8880_0000_1000,
                0x1_2345_6000,
                DISP_CHANNEL_MEM_SIZE,
                9,
            )
            .unwrap();
        }
        // Record the PUT for client 2 only; client 1 stays idle.
        assert_eq!(disp.channel_put_for(2, 0x2001, 0x80), Some(0x80));
        assert_eq!(disp.engine_idle_for(1, 0x2001), Some(true));
        assert_eq!(disp.engine_idle_for(2, 0x2001), Some(false));
        // A handle-only query is ambiguous and must not guess.
        assert_eq!(disp.channel_put(0x2001, 0x10), None);
        assert_eq!(disp.engine_idle(0x2001), None);
    }

    #[test]
    fn free_object_refuses_backed_slots() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x01, &[]);
        disp.alloc_object(0x2001, 0xc67d, 0, 0).unwrap();
        disp.attach_channel_memory(
            0x2001,
            0xffff_8880_0000_1000,
            0x1_2345_6000,
            DISP_CHANNEL_MEM_SIZE,
            9,
        )
        .unwrap();
        assert!(
            !disp.free_object(0x2001),
            "backed slot was freed, token lost"
        );
        assert!(disp.detach_object(0x2001).is_some());
        // Memoryless objects still take the boolean path.
        disp.alloc_object(0x2002, 0xc37d, 0, 0).unwrap();
        assert!(disp.free_object(0x2002));
    }

    #[test]
    fn capability_reply_uses_stock_packer_bits() {
        let mut disp = DisplayEngineState::new_headless();
        let mut params = [0u8; 2];
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CAPS_V2,
                &mut params,
                &mut DispIrqRegistry::new(),
            ),
            Some(NV_OK)
        );
        // Only bits the stock packer can emit: byte0 {0,4,6,7}, byte1 {0..6}.
        assert_eq!(params, [0xd1, 0x7f]);
    }

    #[test]
    fn connect_state_is_intersected_with_connected_displays() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x05, &[]);
        let mut params = [0u8; 16];
        params[8..12].copy_from_slice(&0x07u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE,
                &mut params,
                &mut DispIrqRegistry::new(),
            ),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes(params[8..12].try_into().unwrap()), 0x05);
    }

    #[test]
    fn get_active_reports_the_driven_display() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 4, 0xff, 0x01, &[]);
        let mut irqs = DispIrqRegistry::new();
        let mut params = [0u8; 16];
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE,
                &mut params,
                &mut irqs,
            ),
            None
        );
        disp.modeset_head(0, 0, 5, 3840, 2160).unwrap();
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE,
                &mut params,
                &mut irqs,
            ),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes(params[12..16].try_into().unwrap()), 1);
        // A profile that exposes display 2 routes it to head 0; GET_ACTIVE
        // must report display 2, not head 0's bit.
        let mut routed = DisplayEngineState::new_headless();
        routed.configure_display(ArchFamily::Turing, 1, 0xff, 0x04, &[]);
        routed.modeset_head(0, 0, 5, 1920, 1080).unwrap();
        let mut p = [0u8; 16];
        assert_eq!(
            routed.handle_nv0073_ctrl(ctrl::NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE, &mut p, &mut irqs,),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes(p[12..16].try_into().unwrap()), 0x04);

        // R620 20-byte struct: under R580 clears trailing `staleSorIndex`; under GMC rejects 16 B
        // and serves 20 B cleanly.
        let mut p20 = [0xffu8; 20];
        assert_eq!(
            routed.handle_nv0073_ctrl(ctrl::NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE, &mut p20, &mut irqs),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes(p20[12..16].try_into().unwrap()), 0x04);
        assert_eq!(u32::from_le_bytes(p20[16..20].try_into().unwrap()), 0);

        crate::rmapi::abi::set_thread_override(Some(crate::rmapi::abi::Abi::Gmc));
        let mut p16_gmc = [0u8; 16];
        let mut p20_gmc = [0xffu8; 20];
        let r16 = routed.handle_nv0073_ctrl(
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE,
            &mut p16_gmc,
            &mut irqs,
        );
        let r20 = routed.handle_nv0073_ctrl(
            ctrl::NV0073_CTRL_CMD_SYSTEM_GET_ACTIVE,
            &mut p20_gmc,
            &mut irqs,
        );
        crate::rmapi::abi::set_thread_override(None);
        assert_eq!(r16, Some(NV_ERR_INVALID_ARGUMENT));
        assert_eq!(r20, Some(NV_OK));
        assert_eq!(
            u32::from_le_bytes(p20_gmc[12..16].try_into().unwrap()),
            0x04
        );
        assert_eq!(u32::from_le_bytes(p20_gmc[16..20].try_into().unwrap()), 0);
    }

    #[test]
    fn notify_is_not_claimed_supported() {
        let mut disp = DisplayEngineState::new_headless();
        let mut params = [0u8; 16];
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_NOTIFY,
                &mut params,
                &mut DispIrqRegistry::new(),
            ),
            Some(NV_ERR_NOT_SUPPORTED)
        );
    }

    #[test]
    fn head_routing_reply_clears_what_it_cannot_route() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Turing, 1, 0xff, 0x0f, &[]);
        let mut params = [0u8; 20];
        params[4..8].copy_from_slice(&0x11u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_HEAD_ROUTING_MAP,
                &mut params,
                &mut DispIrqRegistry::new(),
            ),
            Some(NV_OK)
        );
        // Display 4 cannot be routed by this profile; it must not survive in
        // displayMask. Display 0 stays routed to head 0.
        assert_eq!(u32::from_le_bytes(params[4..8].try_into().unwrap()), 0x01);
        assert_eq!(u32::from_le_bytes(params[16..20].try_into().unwrap()), 0);
        // Display 8 is connected in this profile but has no routing field.
        let mut high = DisplayEngineState::new_headless();
        high.configure_display(ArchFamily::Turing, 1, 0xff, 0x101, &[]);
        let mut p = [0u8; 20];
        p[4..8].copy_from_slice(&0x101u32.to_le_bytes());
        assert_eq!(
            high.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SYSTEM_GET_HEAD_ROUTING_MAP,
                &mut p,
                &mut DispIrqRegistry::new(),
            ),
            Some(NV_OK)
        );
        assert_eq!(u32::from_le_bytes(p[4..8].try_into().unwrap()), 0x01);
    }

    #[test]
    fn zero_window_mask_uses_the_allocator_default() {
        // Allocation treats window_mask == 0 as the profile default 0xff;
        // the assignment reply must agree or every window reads INVALID.
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Ampere, 1, 0, 0x01, &[]);
        let mut params = [0xa5u8; 36];
        params[0..4].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_VALID_HEAD_WINDOW_ASSIGNMENT,
                &mut params,
                &mut DispIrqRegistry::new(),
            ),
            Some(NV_OK)
        );
        let mut win = 0;
        while win < 8 {
            assert_eq!(
                params[4 + win],
                1,
                "window {win} not assigned under 0xff fallback"
            );
            win += 1;
        }
    }

    #[test]
    fn window_assignment_covers_the_full_allocator_mask() {
        // Ampere allocates window 8 when window_mask = 0x100; the reply must
        // expose it or NVKMS sees an accepted window with no head assignment.
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Ampere, 1, 0x100, 0x01, &[]);
        let mut params = [0u8; 36];
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_VALID_HEAD_WINDOW_ASSIGNMENT,
                &mut params,
                &mut DispIrqRegistry::new(),
            ),
            Some(NV_OK)
        );
        let mut win = 0;
        while win < 32 {
            assert_eq!(
                params[4 + win],
                if win == 8 { 1 } else { 0 },
                "window {win} assignment"
            );
            win += 1;
        }
    }

    #[test]
    fn window_assignment_respects_the_effective_window_mask() {
        let mut disp = DisplayEngineState::new_headless();
        disp.configure_display(ArchFamily::Ampere, 1, 0x01, 0x01, &[]);
        let mut params = [0xa5u8; 36];
        params[0..4].copy_from_slice(&0u32.to_le_bytes());
        assert_eq!(
            disp.handle_nv0073_ctrl(
                ctrl::NV0073_CTRL_CMD_SPECIFIC_GET_VALID_HEAD_WINDOW_ASSIGNMENT,
                &mut params,
                &mut DispIrqRegistry::new(),
            ),
            Some(NV_OK)
        );
        assert_eq!(params[4], 1, "window 0 must stay assigned");
        let mut i = 5;
        while i < 12 {
            assert_eq!(params[i], 0, "unsupported window {i} was assigned");
            i += 1;
        }
    }
}
