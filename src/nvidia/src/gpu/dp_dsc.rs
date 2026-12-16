//! Clean-room `#![no_std]` DisplayPort 1.4a DSC (VESA DSC 1.2a) planner, PPS
//! encoder, SST FEC watermark calculator, and EVO3/EVO4 Core DSC method encoder.
//!
//! Derived directly from stock `open-gpu-kernel-modules` (`620.73.04` / `580.178.04`):
//! - `src/common/modeset/timing/nvt_dsc_pps.c` (`DSC_GeneratePPSWithSliceCountMask`,
//!   `DSC_PpsCalc*`, `DSC_PpsConstruct`, `DSC_ValidatePPSData`)
//! - `src/common/displayport/src/dp_deviceimpl.cpp` (`parseDscCaps`, `validateDscCaps`)
//! - `src/common/displayport/inc/dp_linkconfig.h` (`linkOverhead`, `convertMinRateToDataRate`)
//! - `src/common/displayport/src/dp_watermark.cpp` (`isModePossibleSSTWithFEC`)
//! - `src/common/inc/displayport/dpcd14.h` (`0x00060..0x0006f`, `0x00090`, `0x00120`, `0x00160`)
//! - `src/common/sdk/nvidia/inc/ctrl/ctrl0073/ctrl0073dp.h` (`0x0073_1341`, `0x0073_1343`,
//!   `0x0073_1362`, `0x0073_1369`, `0x0073_137a`)
//! - `src/common/sdk/nvidia/inc/class/clc57d.h`, `clc77d.h`, `clc97d.h`,
//!   `src/nvidia-modeset/src/nvkms-evo3.c:7312-7398`, `nvkms-evo4.c:1450-1535`

use crate::le::idx;

// ============================================================================
// Constants: NV0073 RM controls, DPCD 1.4 registers, EVO3/EVO4 Core methods
// ============================================================================

/// `NV0073_CTRL_CMD_DP_AUXCH_CTRL` (48 B on both R580 and R620).
pub const NV0073_CMD_DP_AUXCH_CTRL: u32 = 0x0073_1341;
/// `NV0073_CTRL_CMD_DP_CTRL` (28 B on both R580 and R620).
pub const NV0073_CMD_DP_CTRL: u32 = 0x0073_1343;
/// `NV0073_CTRL_CMD_DP_CONFIG_STREAM` (84 B on both R580 and R620).
pub const NV0073_CMD_DP_CONFIG_STREAM: u32 = 0x0073_1362;
/// `NV0073_CTRL_CMD_DP_GET_CAPS` (60 B on R580, 64 B on R620+).
pub const NV0073_CMD_DP_GET_CAPS: u32 = 0x0073_1369;
/// `NV0073_CTRL_CMD_DP_CONFIGURE_FEC` (12 B on both R580 and R620).
pub const NV0073_CMD_DP_CONFIGURE_FEC: u32 = 0x0073_137a;

/// `NV0073_CTRL_DP_CMD_ENABLE_FEC_TRUE` (bit 15 of `DP_CTRL::cmd`).
pub const NV0073_DP_CMD_ENABLE_FEC_TRUE: u32 = 1 << 15;
/// `NV0073_CTRL_DP_ERR_ENABLE_FEC_ERR` (bit 7 of `DP_CTRL::err`).
pub const NV0073_DP_ERR_ENABLE_FEC: u32 = 1 << 7;

/// `DP_GET_CAPS` parameter block size on R580 (`DSC` at `+0x20`).
pub const DP_GET_CAPS_SIZE_580: usize = 60;
/// `DP_GET_CAPS` parameter block size on R620+ (`DSC` at `+0x24`).
pub const DP_GET_CAPS_SIZE_620: usize = 64;

/// DPCD 1.4 DSC capability block (`0x00060..=0x0006f`, 16 bytes).
pub const DPCD_DSC_CAPS_BASE: u32 = 0x00060;
pub const DPCD_DSC_CAPS_LEN: usize = 16;
/// DPCD 1.4 FEC capability register (`bit 0 = FEC_CAPABLE`).
pub const DPCD_FEC_CAPABILITY: u32 = 0x00090;
/// DPCD 1.4 FEC configuration register (`bit 0 = FEC_READY`).
pub const DPCD_FEC_CONFIGURATION: u32 = 0x00120;
/// DPCD 1.4 DSC enable register (`bit 0 = DECOMPRESSION_ENABLE`).
pub const DPCD_DSC_ENABLE: u32 = 0x00160;

/// DP 1.4a link bandwidth codes (`NV0073_CTRL_DP_DATA_SET_LINK_BW_*`).
pub const DP_LINK_BW_1_62: u32 = 0x06;
pub const DP_LINK_BW_2_70: u32 = 0x0a;
pub const DP_LINK_BW_5_40: u32 = 0x14;
pub const DP_LINK_BW_8_10: u32 = 0x1e;

/// Maximum uncompressed DP 1.4a 4-lane HBR3 usable video bitrate (Mbps).
pub const DP14_MAX_UNCOMPRESSED_MBPS: u64 = 25_920;

/// Maximum number of 32-bit PPS words (`32 * 4 = 128` bytes).
pub const DSC_PPS_DWORDS: usize = 32;

/// Head-relative Core channel method byte offsets (identical on `C57D..CC7D`).
pub const HEAD_SET_DSC_CONTROL: u32 = 0x02d4;
pub const HEAD_SET_DSC_PPS_CONTROL: u32 = 0x02d8;
pub const HEAD_SET_DSC_PPS_HEAD: u32 = 0x02dc;
pub const HEAD_SET_DSC_PPS_DATA0: u32 = 0x02e0;

/// DP 1.4 §2.2.5.9.1 PPS SDP header word:
/// `BYTE0 = 0x00 (SDP ID) | BYTE1 = 0x10 (PPS type) | BYTE2 = 0x7f (128-1 bytes) | BYTE3 = 0x00`.
pub const DP_DSC_PPS_SDP_HEAD: u32 = 0x007f_1000;

/// Color format capability masks matching `nvt_dsc_pps.h` / `ctrl0073dp.h`.
pub const DSC_FMT_RGB: u32 = 1 << 0;
pub const DSC_FMT_YCBCR444: u32 = 1 << 1;
pub const DSC_FMT_SIMPLE422: u32 = 1 << 2;
pub const DSC_FMT_NATIVE422: u32 = 1 << 3;
pub const DSC_FMT_NATIVE420: u32 = 1 << 4;

/// Decoder color depth masks matching `nvt_dsc_pps.h`.
pub const DSC_BPC_8: u32 = 1 << 0;
pub const DSC_BPC_10: u32 = 1 << 1;
pub const DSC_BPC_12: u32 = 1 << 2;

/// Sink slice count mask bits matching DPCD `0x00064` + `0x0006d << 8`.
pub const DSC_SLICES_1: u32 = 1 << 0;
pub const DSC_SLICES_2: u32 = 1 << 1;
pub const DSC_SLICES_4: u32 = 1 << 3;
pub const DSC_SLICES_6: u32 = 1 << 4;
pub const DSC_SLICES_8: u32 = 1 << 5;
pub const DSC_SLICES_10: u32 = 1 << 6;
pub const DSC_SLICES_12: u32 = 1 << 7;
pub const DSC_SLICES_16: u32 = 1 << 8;
pub const DSC_SLICES_20: u32 = 1 << 9;
pub const DSC_SLICES_24: u32 = 1 << 10;

const NUM_BUF_RANGES: usize = 15;
const BPP_UNIT: u32 = 16;
const OFFSET_FRACTIONAL_BITS: u32 = 11;
const PIXELS_PER_GROUP: u32 = 3;
const MAX_PCLK_PER_SLICE_KHZ: u32 = 340_000;
const SINK_MAX_SLICE_WIDTH_DEFAULT: u32 = 2560;
const MIN_BITS_PER_PIXEL: u32 = 8;
const MAX_BITS_PER_PIXEL: u32 = 32;
const MAX_HBLANK_PIXELS: u32 = 7680;
const DP_CONFIG_WATERMARK_ADJUST: u32 = 2;
const DP_CONFIG_WATERMARK_LIMIT: u32 = 20;
const DP_CONFIG_INCREASED_WATERMARK_ADJUST: u32 = 8;
const DP_CONFIG_INCREASED_WATERMARK_LIMIT: u32 = 22;

// ============================================================================
// VESA DSC 1.2a RC QP lookup tables (4:4:4 8/10/12 bpc, `nvt_dsc_pps.c`)
// ============================================================================

#[rustfmt::skip]
static MINQP444_8B: [[u8; 37]; 15] = [
    [ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 5, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    [ 5, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
    [ 5, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    [ 5, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    [ 6, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0],
    [ 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [ 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0],
    [ 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0],
    [ 9, 9, 9, 9, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 5, 5, 5, 5, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1, 1],
    [14,14,13,13,12,12,12,12,11,11,10,10,10,10, 9, 9, 9, 8, 8, 8, 7, 7, 7, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3],
];

#[rustfmt::skip]
static MAXQP444_8B: [[u8; 37]; 15] = [
    [ 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 6, 6, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    [ 8, 7, 7, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    [ 8, 8, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 4, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [ 9, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 5, 4, 4, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    [ 9, 8, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1],
    [ 9, 9, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1],
    [10,10, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8, 8, 7, 7, 6, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1],
    [11,11,10,10, 9, 9, 9, 9, 9, 9, 8, 8, 8, 7, 7, 6, 6, 5, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1],
    [12,11,11,10,10,10, 9, 9, 9, 9, 9, 9, 9, 8, 8, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1],
    [12,12,11,11,10,10,10,10,10,10, 9, 9, 9, 8, 8, 7, 7, 6, 6, 6, 5, 5, 4, 4, 4, 4, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1],
    [12,12,12,11,11,11,10,10,10,10, 9, 9, 9, 9, 8, 8, 8, 7, 7, 7, 6, 6, 5, 5, 5, 5, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1],
    [12,12,12,12,11,11,11,11,11,10,10, 9, 9, 9, 8, 8, 8, 7, 7, 7, 6, 6, 5, 5, 5, 5, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1],
    [13,13,13,13,12,12,11,11,11,11,10,10,10,10, 9, 9, 8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 5, 5, 4, 4, 4, 4, 3, 3, 2, 2, 2],
    [15,15,14,14,13,13,13,13,12,12,11,11,11,11,10,10,10, 9, 9, 9, 8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 5, 5, 5, 4, 4, 4, 4],
];

#[rustfmt::skip]
static MINQP444_10B: [[u8; 49]; 15] = [
    [ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 7, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 7, 7, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 9, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 9, 8, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    [ 9, 9, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 5, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    [ 9, 9, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 0, 0, 0, 0],
    [ 9, 9, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0],
    [10, 9, 9, 8, 8, 8, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0],
    [10,10, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1],
    [10,10,10, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1, 1],
    [10,10,10,10, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1],
    [12,12,12,12,12,12,12,12,12,12,11,11,11,11,11,11,11,11,11,11,10,10, 9, 9, 9, 9, 8, 8, 7, 7, 7, 7, 6, 6, 5, 5, 5, 5, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1],
    [18,18,17,17,16,16,16,16,15,15,14,14,14,14,13,13,13,12,12,12,11,11,11,11,10,10, 9, 9, 9, 9, 9, 8, 8, 7, 7, 7, 7, 7, 6, 6, 5, 5, 5, 5, 4, 4, 3, 3, 3],
];

#[rustfmt::skip]
static MAXQP444_10B: [[u8; 49]; 15] = [
    [ 8, 8, 8, 8, 8, 8, 7, 7, 7, 6, 5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [10,10, 9, 9, 8, 8, 8, 8, 8, 8, 7, 7, 6, 6, 6, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [12,11,11,10, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 7, 6, 6, 5, 5, 5, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [12,12,11,11,10,10,10,10,10,10,10,10, 9, 9, 9, 8, 7, 7, 6, 6, 6, 5, 5, 5, 5, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0],
    [13,12,12,11,11,11,11,11,11,11,11,11,10,10, 9, 8, 8, 7, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    [13,12,12,12,11,11,11,11,11,11,11,11,10,10,10, 9, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0],
    [13,13,12,12,11,11,11,11,11,11,11,11,11,10,10, 9, 8, 8, 7, 7, 7, 7, 7, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1],
    [14,14,13,13,12,12,12,12,12,12,12,12,12,11,11,10, 9, 9, 8, 8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 5, 5, 5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1],
    [15,15,14,14,13,13,13,13,13,13,12,12,12,11,11,10,10, 9, 9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 6, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1],
    [16,15,15,14,14,14,13,13,13,13,13,13,13,12,12,11,10,10, 9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1],
    [16,16,15,15,14,14,14,14,14,14,13,13,13,12,12,11,11,10,10,10, 9, 9, 8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2],
    [16,16,16,15,15,15,14,14,14,14,13,13,13,13,12,12,12,11,11,11,10,10, 9, 9, 9, 9, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 2, 2, 2],
    [16,16,16,16,15,15,15,15,15,14,14,13,13,13,12,12,12,11,11,11,10,10, 9, 9, 9, 9, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 2],
    [17,17,17,17,16,16,15,15,15,15,14,14,14,14,13,13,12,12,12,12,11,11,10,10,10,10, 9, 9, 8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 2],
    [19,19,18,18,17,17,17,17,16,16,15,15,15,15,14,14,14,13,13,13,12,12,12,12,11,11,10,10,10,10,10, 9, 9, 8, 8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 5, 5, 4, 4, 4],
];

#[rustfmt::skip]
static MINQP444_12B: [[u8; 61]; 15] = [
    [ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [ 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [11,10,10, 9, 8, 8, 8, 8, 8, 8, 8, 8, 7, 7, 7, 6, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [11,11,10,10, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 7, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [13,12,12,11,11,11,11,11,11,11,11,11,10,10, 9, 9, 9, 8, 7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [13,12,12,12,11,11,11,11,11,11,11,11,11,11,11,10, 9, 9, 8, 8, 8, 8, 6, 6, 6, 6, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [13,13,12,12,11,11,11,11,11,11,11,11,11,11,11,10, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 7, 7, 7, 6, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    [13,13,12,12,11,11,11,11,11,11,11,11,11,11,11,11,10,10,10,10,10,10, 9, 9, 9, 9, 8, 8, 8, 7, 7, 7, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0],
    [13,13,12,12,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,10,10,10,10, 9, 9, 8, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 5, 5, 5, 4, 4, 4, 4, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0, 0],
    [14,13,13,12,12,12,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,11,10,10,10,10, 9, 9, 8, 8, 8, 8, 8, 8, 7, 7, 7, 7, 7, 6, 6, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 0],
    [14,14,13,13,13,13,13,13,13,13,13,13,13,13,13,12,12,12,12,12,11,11,11,11,11,11,10,10, 9, 9, 9, 9, 9, 9, 9, 9, 8, 8, 8, 7, 7, 7, 6, 6, 6, 5, 5, 5, 5, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1],
    [14,14,14,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,12,12,11,11,11,11,11,11,10,10,10,10, 9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7, 7, 6, 6, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1, 1],
    [14,14,14,14,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,13,12,12,12,12,12,12,11,11,10,10,10,10, 9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6, 5, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1, 1],
    [17,17,17,17,16,16,15,15,15,15,15,15,15,15,15,15,15,15,15,15,14,14,13,13,13,13,12,12,11,11,11,11,10,10, 9, 9, 9, 9, 8, 8, 7, 7, 7, 7, 7, 6, 6, 6, 5, 5, 5, 5, 4, 4, 3, 3, 3, 3, 2, 2, 1],
    [22,22,21,21,20,20,20,20,19,19,18,18,18,18,17,17,17,16,16,16,15,15,15,15,14,14,13,13,13,13,13,12,12,11,11,11,11,11,10,10, 9, 9, 9, 9, 9, 8, 8, 7, 7, 7, 7, 7, 6, 6, 5, 5, 5, 5, 4, 4, 3],
];

#[rustfmt::skip]
static MAXQP444_12B: [[u8; 61]; 15] = [
    [12,12,12,12,12,12,11,11,11,10, 9, 9, 6, 6, 5, 5, 5, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [14,14,13,13,12,12,12,12,12,12,11,11, 9, 9, 9, 8, 8, 7, 7, 7, 7, 5, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [16,15,15,14,13,13,13,13,13,13,13,13,12,12,12,11,10,10, 9, 9, 9, 7, 7, 7, 7, 7, 6, 6, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [16,16,15,15,14,14,14,14,14,14,14,14,13,13,13,12,11,11,10,10,10, 8, 8, 8, 8, 8, 7, 7, 6, 5, 5, 5, 5, 5, 5, 5, 4, 4, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [17,16,16,15,15,15,15,15,15,15,15,15,14,14,13,12,12,11,10,10,10,10, 8, 8, 8, 8, 8, 8, 7, 7, 7, 6, 6, 5, 5, 5, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
    [17,16,16,16,15,15,15,15,15,15,15,15,14,14,14,13,12,12,11,11,11,11, 9, 9, 9, 9, 8, 8, 8, 8, 7, 6, 6, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 0],
    [17,17,16,16,15,15,15,15,15,15,15,15,15,14,14,13,12,12,11,11,11,11,11,10,10,10, 9, 9, 9, 8, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 3, 3, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 0],
    [18,18,17,17,16,16,16,16,16,16,16,16,16,15,15,14,13,13,12,12,12,12,11,11,11,11,10,10,10, 8, 8, 8, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 5, 5, 5, 4, 4, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1],
    [19,19,18,18,17,17,17,17,17,17,16,16,16,15,15,14,14,13,13,13,13,13,12,12,12,12,11,11,10, 9, 8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 6, 6, 6, 5, 5, 5, 5, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1],
    [20,19,19,18,18,18,17,17,17,17,17,17,17,16,16,15,14,14,13,13,13,13,12,12,12,12,11,11,10,10, 9, 9, 9, 9, 8, 8, 8, 8, 8, 7, 7, 6, 6, 6, 5, 5, 5, 5, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 2, 2, 1],
    [20,20,19,19,18,18,18,18,18,18,17,17,17,16,16,15,15,14,14,14,13,13,12,12,12,12,11,11,10,10,10,10,10,10,10,10, 9, 9, 9, 8, 8, 8, 7, 7, 7, 6, 6, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2],
    [20,20,20,19,19,19,18,18,18,18,17,17,17,17,16,16,16,15,15,15,14,14,13,13,13,13,12,12,11,11,11,11,10,10,10,10, 9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 6, 6, 6, 5, 5, 5, 4, 4, 4, 4, 3, 3, 2, 2, 2],
    [20,20,20,20,19,19,19,19,19,18,18,17,17,17,16,16,16,15,15,15,14,14,13,13,13,13,12,12,11,11,11,11,10,10,10,10, 9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7, 7, 6, 5, 5, 5, 4, 4, 4, 4, 3, 3, 2, 2, 2],
    [21,21,21,21,20,20,19,19,19,19,18,18,18,18,17,17,16,16,16,16,15,15,14,14,14,14,13,13,12,12,12,12,11,11,10,10,10,10, 9, 9, 8, 8, 8, 8, 8, 7, 7, 7, 6, 6, 6, 6, 5, 5, 4, 4, 4, 4, 3, 3, 2],
    [23,23,22,22,21,21,21,21,20,20,19,19,19,19,18,18,18,17,17,17,16,16,16,16,15,15,14,14,14,14,14,13,13,12,12,12,12,12,11,11,10,10,10,10,10, 9, 9, 8, 8, 8, 8, 8, 7, 7, 6, 6, 6, 6, 5, 5, 4],
];

static RC_BUF_THRESH_SHIFTED: [u8; 14] = [
    14, 28, 42, 56, 70, 84, 98, 105, 112, 119, 121, 123, 125, 126,
];

static OFS_UND6: [i8; 15] = [
    0, -2, -2, -4, -6, -6, -8, -8, -8, -10, -10, -12, -12, -12, -12,
];
static OFS_UND8: [i8; 15] = [
    2, 0, 0, -2, -4, -6, -8, -8, -8, -10, -10, -10, -12, -12, -12,
];
static OFS_UND12: [i8; 15] = [
    2, 0, 0, -2, -4, -6, -8, -8, -8, -10, -10, -10, -12, -12, -12,
];
static OFS_UND15: [i8; 15] = [10, 8, 6, 4, 2, 0, -2, -4, -6, -8, -10, -10, -12, -12, -12];

static VALID_SLICE_COUNTS: [u32; 10] = [1, 2, 4, 6, 8, 10, 12, 16, 20, 24];

// ============================================================================
// Public types
// ============================================================================

/// Error returned by DSC capability parsing, PPS generation, or SST planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DscError {
    InvalidParameter,
    UnsupportedByGpu,
    UnsupportedBySink,
    FecUnsupported,
    UnsupportedColorFormat,
    UnsupportedBpc,
    InvalidPeakThroughput,
    NoCommonSliceCount,
    InvalidSliceWidth,
    InvalidSliceHeight,
    InvalidBpp,
    InsufficientBandwidth,
    WatermarkFailed,
}

/// GPU DP/DSC capabilities parsed from `NV0073_CTRL_CMD_DP_GET_CAPS` (`0x0073_1369`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpGpuDscCaps {
    /// `NV0073_CTRL_CMD_DP_GET_CAPS_MAX_LINK_RATE_*` (`1=RBR..4=HBR3`).
    pub max_link_rate_enum: u32,
    pub dp_versions_supported: u32,
    pub uhbr_mask: u32,
    pub has_increased_watermark_limits: bool,
    pub fec_supported: bool,
    pub dsc_supported: bool,
    pub encoder_color_format_mask: u32,
    /// Line buffer width in 1024-pixel units (`lineBufferSizeKB` in `ctrl0073common.h`).
    pub line_buf_size_kb: u32,
    pub rate_buf_size_kb: u32,
    /// BPP step in 1/16 bpp units (`1, 2, 4, 8, 16`).
    pub bpp_precision_step_x16: u32,
    pub max_num_hzt_slices: u32,
    pub line_buf_bit_depth: u32,
}

impl DpGpuDscCaps {
    /// Parses a raw `NV0073_CTRL_CMD_DP_GET_CAPS` buffer (both 60 B R580 and 64 B R620+).
    pub fn parse_dp_get_caps(buf: &[u8]) -> Result<Self, DscError> {
        let dsc_off = if buf.len() >= DP_GET_CAPS_SIZE_620 {
            0x24usize
        } else if buf.len() >= DP_GET_CAPS_SIZE_580 {
            0x20usize
        } else {
            return Err(DscError::InvalidParameter);
        };
        let max_link_rate_enum = idx::u32(buf, 0x08) & 0x7;
        let dp_versions_supported = idx::u32(buf, 0x0c);
        let uhbr_mask = idx::u32(buf, 0x10);
        let has_increased_watermark_limits = buf[0x16] != 0;
        let fec_supported = buf[0x19] != 0;
        let dsc_supported = buf[dsc_off] != 0;
        let raw_fmt = idx::u32(buf, dsc_off + 0x04);
        let mut encoder_color_format_mask = 0u32;
        if (raw_fmt & 0x1) != 0 {
            encoder_color_format_mask |= DSC_FMT_RGB;
        }
        if (raw_fmt & 0x2) != 0 {
            encoder_color_format_mask |= DSC_FMT_YCBCR444;
        }
        if (raw_fmt & 0x4) != 0 {
            encoder_color_format_mask |= DSC_FMT_NATIVE422;
        }
        if (raw_fmt & 0x8) != 0 {
            encoder_color_format_mask |= DSC_FMT_NATIVE420;
        }
        let line_buf_size_kb = idx::u32(buf, dsc_off + 0x08);
        let rate_buf_size_kb = idx::u32(buf, dsc_off + 0x0c);
        let bpp_precision_step_x16 = match idx::u32(buf, dsc_off + 0x10) {
            1 => 1,  // 1/16 bpp
            2 => 2,  // 1/8 bpp
            3 => 4,  // 1/4 bpp
            4 => 8,  // 1/2 bpp
            5 => 16, // 1 bpp
            _ => 16,
        };
        let max_num_hzt_slices = idx::u32(buf, dsc_off + 0x14);
        let line_buf_bit_depth = idx::u32(buf, dsc_off + 0x18);
        Ok(Self {
            max_link_rate_enum,
            dp_versions_supported,
            uhbr_mask,
            has_increased_watermark_limits,
            fec_supported,
            dsc_supported,
            encoder_color_format_mask,
            line_buf_size_kb,
            rate_buf_size_kb,
            bpp_precision_step_x16,
            max_num_hzt_slices,
            line_buf_bit_depth,
        })
    }

    /// Converts `max_link_rate_enum` (`1..=4`) into the DP 1.4a link BW code.
    pub const fn max_link_bw_code(&self) -> u32 {
        match self.max_link_rate_enum {
            1 => DP_LINK_BW_1_62,
            2 => DP_LINK_BW_2_70,
            3 => DP_LINK_BW_5_40,
            _ => DP_LINK_BW_8_10,
        }
    }
}

/// Sink DP/DSC capabilities parsed from DPCD `0x00060..=0x0006f` and `0x00090`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpSinkDscCaps {
    pub dsc_supported: bool,
    pub version_major: u8,
    pub version_minor: u8,
    pub slice_count_mask: u32,
    pub max_slices: u32,
    pub line_buf_bit_depth: u32,
    pub block_pred_supported: bool,
    pub max_bpp_x16: u32,
    pub color_format_mask: u32,
    pub color_depth_mask: u32,
    /// Raw DPCD `0x6b[3:0]` throughput index (`1 => 340 Mps .. 0xe => 1000 Mps`).
    pub peak_throughput_mode0: u32,
    /// Raw DPCD `0x6b[7:4]` throughput index.
    pub peak_throughput_mode1: u32,
    pub max_slice_width: u32,
    /// BPP step in 1/16 bpp units (`1, 2, 4, 8, 16`).
    pub bpp_precision_step_x16: u32,
    pub fec_capable: bool,
    /// Maximum DP 1.4a link rate code from DPCD `0x00001` (`0x06`/`0x0a`/`0x14`/`0x1e`).
    pub max_link_bw: u32,
    /// Maximum DP lane count from DPCD `0x00002[4:0]` (`1`, `2`, `4`, or `8`).
    pub max_lanes: u32,
}

impl DpSinkDscCaps {
    /// Parses 16 bytes read from DPCD `0x00060..=0x0006f` plus DPCD `0x00090` (`fec_cap_byte`),
    /// matching `DeviceImpl::parseDscCaps` (`dp_deviceimpl.cpp:2506-2651`) and
    /// `ConnectorImpl::populateDscSinkCaps` (`dp_connectorimpl.cpp:3001-3100`).
    pub fn parse_dpcd(dpcd60: &[u8], fec_cap_byte: u8) -> Result<Self, DscError> {
        if dpcd60.len() < DPCD_DSC_CAPS_LEN {
            return Err(DscError::InvalidParameter);
        }
        let dsc_supported = (dpcd60[0x0] & 0x1) != 0;
        let version_major = dpcd60[0x1] & 0xf;
        let version_minor = (dpcd60[0x1] >> 4) & 0xf;
        let slice_count_mask = ((dpcd60[0xd] as u32) << 8) | (dpcd60[0x4] as u32);

        let max_slices = if (dpcd60[0xd] & 0x4) != 0 {
            24
        } else if (dpcd60[0xd] & 0x2) != 0 {
            20
        } else if (dpcd60[0xd] & 0x1) != 0 {
            16
        } else if (dpcd60[0x4] & 0x80) != 0 {
            12
        } else if (dpcd60[0x4] & 0x40) != 0 {
            10
        } else if (dpcd60[0x4] & 0x20) != 0 {
            8
        } else if (dpcd60[0x4] & 0x10) != 0 {
            6
        } else if (dpcd60[0x4] & 0x08) != 0 {
            4
        } else if (dpcd60[0x4] & 0x02) != 0 {
            2
        } else if (dpcd60[0x4] & 0x01) != 0 {
            1
        } else {
            0
        };

        let line_buf_bit_depth = match dpcd60[0x5] & 0xf {
            0 => 9,
            1 => 10,
            2 => 11,
            3 => 12,
            4 => 13,
            5 => 14,
            6 => 15,
            7 => 16,
            8 => 8,
            _ => 0,
        };

        let block_pred_supported = (dpcd60[0x6] & 0x1) != 0;
        let max_bpp_x16 = (((dpcd60[0x8] & 0x3) as u32) << 8) | (dpcd60[0x7] as u32);
        let color_format_mask = (dpcd60[0x9] & 0x1f) as u32;

        let mut color_depth_mask = 0u32;
        if (dpcd60[0xa] & 0x2) != 0 {
            color_depth_mask |= DSC_BPC_8;
        }
        if (dpcd60[0xa] & 0x4) != 0 {
            color_depth_mask |= DSC_BPC_10;
        }
        if (dpcd60[0xa] & 0x8) != 0 {
            color_depth_mask |= DSC_BPC_12;
        }

        let mut peak_throughput_mode0 = (dpcd60[0xb] & 0xf) as u32;
        let mut peak_throughput_mode1 = ((dpcd60[0xb] >> 4) & 0xf) as u32;
        if peak_throughput_mode0 == 0 {
            peak_throughput_mode0 = 1; // default 340 Mps (dp_connectorimpl.cpp:3078)
        }
        if (color_format_mask & DSC_FMT_NATIVE422) != 0 && peak_throughput_mode1 == 0 {
            peak_throughput_mode1 = 1;
        }

        let mut max_slice_width = (dpcd60[0xc] as u32) * 320;
        if max_slice_width == 0 {
            max_slice_width = SINK_MAX_SLICE_WIDTH_DEFAULT; // 2560 (dp_connectorimpl.cpp:3085)
        }

        let bpp_precision_step_x16 = match dpcd60[0xf] & 0x7 {
            0 => 1,  // 1/16
            1 => 2,  // 1/8
            2 => 4,  // 1/4
            3 => 8,  // 1/2
            4 => 16, // 1
            _ => 16,
        };

        let fec_capable = (fec_cap_byte & 0x1) != 0;

        Ok(Self {
            dsc_supported,
            version_major,
            version_minor,
            slice_count_mask,
            max_slices,
            line_buf_bit_depth,
            block_pred_supported,
            max_bpp_x16,
            color_format_mask,
            color_depth_mask,
            peak_throughput_mode0,
            peak_throughput_mode1,
            max_slice_width,
            bpp_precision_step_x16,
            fec_capable,
            max_link_bw: DP_LINK_BW_8_10,
            max_lanes: 4,
        })
    }

    /// Applies Sink DPCD `0x00001` (`MAX_LINK_RATE`) and `0x00002` (`MAX_LANE_COUNT`)
    /// capabilities (`dp_configcaps.cpp:311-365`) so DSC planning never exceeds what the
    /// sink physically supports.
    pub fn with_link_caps(
        mut self,
        dpcd_max_link_rate: u8,
        dpcd_max_lane_count: u8,
    ) -> Result<Self, DscError> {
        let bw = dp14_norm_link_bw(dpcd_max_link_rate).ok_or(DscError::UnsupportedBySink)?;
        let lanes = dp14_norm_lanes(dpcd_max_lane_count).ok_or(DscError::UnsupportedBySink)?;
        self.max_link_bw = bw;
        self.max_lanes = lanes;
        Ok(self)
    }

    /// Validates mandatory DPCD 1.4 DSC fields (`DeviceImpl::validateDscCaps`).
    pub const fn is_valid(&self) -> bool {
        self.dsc_supported
            && self.version_major == 1
            && (self.version_minor == 1 || self.version_minor == 2)
            && self.slice_count_mask != 0
            && self.max_slices != 0
            && self.line_buf_bit_depth >= 8
            && self.color_format_mask != 0
            && self.color_depth_mask != 0
            && (self.peak_throughput_mode0 != 0 || self.peak_throughput_mode1 != 0)
            && matches!(
                self.max_link_bw,
                DP_LINK_BW_1_62 | DP_LINK_BW_2_70 | DP_LINK_BW_5_40 | DP_LINK_BW_8_10
            )
            && matches!(self.max_lanes, 1 | 2 | 4 | 8)
    }
}

/// DP 1.4a SST watermark calculation result (`dp_watermark.cpp:isModePossibleSSTWithFEC`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpSstWatermark {
    pub tu_size: u32,
    pub watermark: u32,
    pub hblank_sym: u32,
    pub vblank_sym: u32,
}

/// Complete planned DP 1.4a DSC configuration (link + SST watermark + Core methods + PPS).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DpDscPlan {
    pub dsc_enabled: bool,
    pub dual_mode: bool,
    pub bpp_x16: u32,
    pub slice_count: u32,
    pub slice_width: u32,
    pub slice_height: u32,
    pub slice_count_mask: u32,
    pub link_bw: u32,
    pub lane_count: u32,
    pub watermark: DpSstWatermark,
    pub dsc_ctrl_val: u32,
    pub dsc_pps_ctrl_val: u32,
    pub dsc_pps_head_val: u32,
    pub pps: [u32; DSC_PPS_DWORDS],
}

impl Default for DpDscPlan {
    fn default() -> Self {
        Self {
            dsc_enabled: false,
            dual_mode: false,
            bpp_x16: 0,
            slice_count: 0,
            slice_width: 0,
            slice_height: 0,
            slice_count_mask: 0,
            link_bw: 0,
            lane_count: 0,
            watermark: DpSstWatermark::default(),
            dsc_ctrl_val: 0,
            dsc_pps_ctrl_val: 0,
            dsc_pps_head_val: 0,
            pps: [0u32; DSC_PPS_DWORDS],
        }
    }
}

/// Modeset timing & pixel parameters passed into PPS generation / DSC planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DscModeConfig {
    pub active_width: u32,
    pub active_height: u32,
    pub htotal: u32,
    pub pclk_hz: u64,
    pub bpc: u32,
    pub convert_rgb: bool,
    pub dual_mode: bool,
    /// Optional forced BPP * 16 (`0` = auto-maximize within FEC link budget).
    pub override_bpp_x16: u32,
    /// Optional forced slice count (`0` = auto-select minimum valid slice count).
    pub forced_slice_count: u32,
}

/// Summary fields returned by [`generate_pps_with_slice_mask`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DscPpsSummary {
    pub bpp_x16: u32,
    pub slice_count: u32,
    pub slice_width: u32,
    pub slice_height: u32,
    pub chunk_size: u32,
    /// Bit `N - 1` set for each valid slice count `N` (matching `nvt_dsc_pps.c:2414`).
    pub slice_count_mask: u32,
}

// ============================================================================
// Bandwidth, FEC, and EVO3/EVO4 Core method encoding helpers
// ============================================================================

/// Returns the uncompressed DP video bitrate in Mbps (rounded up):
/// `ceil(pclk_hz * 3 * bpc / 1_000_000)`.
pub const fn dp14_uncompressed_req_mbps(pclk_hz: u64, bpc: u32) -> u64 {
    (pclk_hz
        .saturating_mul(3u64 * (bpc as u64))
        .saturating_add(999_999))
        / 1_000_000
}

/// Normalizes a raw DPCD `0x00001` (`MAX_LINK_RATE`) byte to the highest supported
/// standard DP 1.4a 8b/10b link rate code (`0x06`/`0x0a`/`0x14`/`0x1e`).
pub const fn dp14_norm_link_bw(raw: u8) -> Option<u32> {
    if raw >= 0x1e {
        Some(DP_LINK_BW_8_10)
    } else if raw >= 0x14 {
        Some(DP_LINK_BW_5_40)
    } else if raw >= 0x0a {
        Some(DP_LINK_BW_2_70)
    } else if raw >= 0x06 {
        Some(DP_LINK_BW_1_62)
    } else {
        None
    }
}

/// Normalizes a raw DPCD `0x00002` (`MAX_LANE_COUNT`, bits `[4:0]`) byte to a valid
/// single-link DP 1.4a lane count (`1`, `2`, or `4`).
pub const fn dp14_norm_lanes(raw: u8) -> Option<u32> {
    match raw & 0x1f {
        1 => Some(1),
        2 => Some(2),
        4 | 8 => Some(4),
        _ => None,
    }
}

/// Returns the uncompressed 8b/10b usable link capacity in Mbps for `(link_bw, lanes)`.
/// Each unit of `link_bw` is 270 Mbps wire rate = 216 Mbps usable after 8b/10b encoding.
pub const fn dp14_uncompressed_max_mbps(link_bw: u32, lanes: u32) -> u64 {
    if !matches!(
        link_bw,
        DP_LINK_BW_1_62 | DP_LINK_BW_2_70 | DP_LINK_BW_5_40 | DP_LINK_BW_8_10
    ) || !matches!(lanes, 1 | 2 | 4)
    {
        return 0;
    }
    (link_bw as u64) * 216u64 * (lanes as u64)
}

/// Returns `true` when the uncompressed RGB stream exceeds 4-lane DP 1.4a HBR3 (`25,920 Mbps`).
pub const fn dp14_needs_dsc(pclk_hz: u64, bpc: u32) -> bool {
    dp14_uncompressed_req_mbps(pclk_hz, bpc) > DP14_MAX_UNCOMPRESSED_MBPS
}

/// Converts a DP 1.4a link BW code (`0x06`/`0x0a`/`0x14`/`0x1e`) to 10 MHz units (`162..810`).
pub const fn dp14_rate_10m(link_bw: u32) -> Option<u64> {
    match link_bw {
        DP_LINK_BW_1_62 => Some(162),
        DP_LINK_BW_2_70 => Some(270),
        DP_LINK_BW_5_40 => Some(540),
        DP_LINK_BW_8_10 => Some(810),
        _ => None,
    }
}

/// Computes `LinkConfiguration::linkOverhead` in raw bits/sec per lane (`dp_linkconfig.h:350-383`):
/// - With FEC: 3% overhead (FEC + downspread per DP 1.4 spec)
/// - Without FEC: 0.6% downspread overhead
pub const fn dp14_min_rate_bps(rate_10m: u64, enable_fec: bool) -> u64 {
    let raw_bps = rate_10m.saturating_mul(10_000_000);
    if enable_fec {
        raw_bps - raw_bps.saturating_mul(3) / 100
    } else {
        raw_bps - raw_bps.saturating_mul(6) / 1000
    }
}

/// Computes `LinkConfiguration::convertMinRateToDataRate` in bytes/sec per lane (`dp_linkconfig.h:340`).
pub const fn dp14_lane_data_rate_bytes_per_sec(rate_10m: u64, enable_fec: bool) -> u64 {
    let min_rate = dp14_min_rate_bps(rate_10m, enable_fec);
    (min_rate.saturating_mul(8) / 10) / 8
}

/// Computes total usable video bandwidth in bits/sec across `lanes` (`dp_connectorimpl.cpp:2558`).
///
/// For 4-lane HBR3 (`810`) with FEC enabled: `25,142,400,000 bps` (`25.1424 Gbps`).
pub const fn dp14_available_bw_bps(rate_10m: u64, lanes: u32, enable_fec: bool) -> u64 {
    dp14_lane_data_rate_bytes_per_sec(rate_10m, enable_fec)
        .saturating_mul(8)
        .saturating_mul(lanes as u64)
}

/// Encodes `HEAD_SET_DSC_CONTROL` (`0x22d4` + head stride) matching:
/// - `EvoSetDpDscParams` (`nvkms-evo3.c:7330-7339`, `C57D`/`C67D`/`C77D`)
/// - `EvoSetDpDscParamsC9` (`nvkms-evo4.c:1468-1474`, `C97D`+)
/// - `EvoSetDscParamsC5`/`C9` disable (`0x0000_0000`)
pub const fn encode_head_dsc_control(
    core_class: u32,
    enable: bool,
    dual_mode: bool,
    bpc: u32,
) -> u32 {
    if !enable {
        return 0;
    }
    let clamped_bpc = if bpc > 8 { bpc } else { 8 };
    let shift = clamped_bpc - 8;
    let flatness_det_thresh = if shift < 8 { 2u32 << shift } else { 2u32 << 7 };
    let mode_bits = if core_class < 0xc97d && dual_mode {
        1u32 << 1
    } else {
        0u32
    };
    // ENABLE=1 (bit 0) | MODE (bits 2:1, < C97D) | AUTO_RESET=0 (bit 3) |
    // FULL_ICH_ERR_PRECISION=1 (bit 4) | FORCE_ICH_RESET=1 (bit 5) |
    // FLATNESS_DET_THRESH (bits 15:6).
    1u32 | mode_bits | (1u32 << 4) | (1u32 << 5) | ((flatness_det_thresh & 0x3ff) << 6)
}

/// Encodes `HEAD_SET_DSC_PPS_CONTROL` (`0x22d8` + head stride) for DP PPS SDP:
/// - Disabled: `0x0000_0000`
/// - `C57D`/`C67D`/`C77D`: `ENABLE=1 | LOCATION_VSYNC(0<<1) | SIZE=0x1f(<<2) | EVERY_FRAME(0<<10) = 0x7d`
/// - `C97D`+: `ENABLE=1 | LOCATION_VSYNC(1<<1) | SIZE=0x1f(<<3) | EVERY_FRAME(0<<11) = 0xfb`
pub const fn encode_head_dsc_pps_control(core_class: u32, enable: bool) -> u32 {
    if !enable {
        return 0;
    }
    if core_class >= 0xc97d {
        1u32 | (1u32 << 1) | (0x1fu32 << 3)
    } else {
        1u32 | (0x1fu32 << 2)
    }
}

/// Encodes `NV0073_CTRL_CMD_DP_CONFIGURE_FEC_PARAMS` (`0x0073_137a`, 12 bytes).
pub fn encode_dp_configure_fec(subdev: u32, dpy_id: u32, enable_fec: bool) -> [u8; 12] {
    let mut out = [0u8; 12];
    idx::put_u32(&mut out, 0x00, subdev);
    idx::put_u32(&mut out, 0x04, dpy_id);
    out[0x08] = u8::from(enable_fec);
    out
}

/// Encodes `NV0073_CTRL_CMD_DP_CONFIG_STREAM_PARAMS` (`0x0073_1362`, 84 bytes) for DP SST.
#[allow(clippy::too_many_arguments)]
pub fn encode_dp_config_stream_sst(
    subdev: u32,
    head: u32,
    sor_index: u32,
    dp_link: u32,
    watermark: DpSstWatermark,
    enhanced_framing: bool,
    color_format: u32,
    two_head_one_or: bool,
) -> [u8; 84] {
    let mut out = [0u8; 84];
    idx::put_u32(&mut out, 0x00, subdev);
    idx::put_u32(&mut out, 0x04, head);
    idx::put_u32(&mut out, 0x08, sor_index);
    idx::put_u32(&mut out, 0x0c, dp_link);
    out[0x10] = 1; // bEnableOverride = NV_TRUE
    out[0x11] = 0; // bMST = NV_FALSE
    idx::put_u32(&mut out, 0x14, 0); // singleHeadMultistreamMode = NONE
    idx::put_u32(&mut out, 0x18, watermark.hblank_sym);
    idx::put_u32(&mut out, 0x1c, watermark.vblank_sym);
    idx::put_u32(&mut out, 0x20, color_format);
    out[0x24] = u8::from(two_head_one_or);
    // SST substructure starts at +0x44 (`ctrl0073dp.h:1501-1506`):
    out[0x44] = u8::from(enhanced_framing);
    idx::put_u32(&mut out, 0x48, watermark.tu_size);
    idx::put_u32(&mut out, 0x4c, watermark.watermark);
    out[0x50] = 0; // bEnableAudioOverRightPanel = NV_FALSE
    out
}

/// Encodes a native DP AUX read/write `NV0073_CTRL_DP_AUXCH_CTRL_PARAMS` (`0x0073_1341`, 48 bytes).
///
/// Per `EvoAuxBus::transaction` (`dp_evoadapter.cpp:1089-1101`), `params.size` is 0-based
/// (`len - 1`) on input; `len` must be in `1..=16`.
pub fn encode_dp_auxch_native(
    subdev: u32,
    dpy_id: u32,
    addr: u32,
    write_data: &[u8],
    len: usize,
    is_write: bool,
) -> Result<[u8; 48], DscError> {
    if len == 0 || len > 16 || (is_write && write_data.len() < len) {
        return Err(DscError::InvalidParameter);
    }
    let mut out = [0u8; 48];
    idx::put_u32(&mut out, 0x00, subdev);
    idx::put_u32(&mut out, 0x04, dpy_id);
    out[0x08] = 0; // bAddrOnly = NV_FALSE
                   // CMD_TYPE_AUX (1 << 3) | REQ_TYPE_WRITE (0) or REQ_TYPE_READ (1).
    idx::put_u32(&mut out, 0x0c, if is_write { 0x08 } else { 0x09 });
    idx::put_u32(&mut out, 0x10, addr & 0x001f_ffff);
    if is_write {
        let mut i = 0usize;
        while i < len {
            out[0x14 + i] = write_data[i];
            i += 1;
        }
    }
    idx::put_u32(&mut out, 0x24, (len - 1) as u32);
    Ok(out)
}

// ============================================================================
// DP SST FEC Watermark Calculator (`dp_watermark.cpp:402-756`)
// ============================================================================

/// Exact `floor(a * b / d)` without invoking compiler-builtins `__udivti3`
/// (which is precompiled without kernel rethunk/IBT/SLS hardening).
fn mul_div_u64(a: u64, b: u64, d: u64) -> Option<u64> {
    if d == 0 {
        return None;
    }
    if let Some(prod) = a.checked_mul(b) {
        return Some(prod / d);
    }
    let wide = (a as u128) * (b as u128);
    let mut hi = (wide >> 64) as u64;
    let lo = wide as u64;
    if hi >= d {
        return None;
    }
    let mut q = 0u64;
    let mut i = 64u32;
    while i > 0 {
        i -= 1;
        let carry = hi >> 63;
        hi = (hi << 1) | ((lo >> i) & 1);
        q <<= 1;
        if carry != 0 || hi >= d {
            hi = hi.wrapping_sub(d);
            q |= 1;
        }
    }
    Some(q)
}

const fn div_ceil_u64(a: u64, b: u64) -> u64 {
    a.div_ceil(b)
}

const fn fec_total_symbols_per_blk(lanes: u32) -> u32 {
    if lanes == 1 {
        512
    } else {
        256
    }
}

const fn fec_parity_symbols_per_blk(lanes: u32) -> u32 {
    if lanes == 1 {
        12
    } else {
        6
    }
}

const fn fec_parity_sym_sst(lanes: u32, x: u32) -> u32 {
    let tot = fec_total_symbols_per_blk(lanes);
    let par = fec_parity_symbols_per_blk(lanes);
    let rem = x % tot;
    let partial = if rem < par { rem } else { par };
    partial + (x / tot) * par + par + 1
}

/// Computes exact DP 1.4a SST TU/watermark/HBlank/VBlank symbols matching
/// `DisplayPort::isModePossibleSSTWithFEC` (`dp_watermark.cpp:402-756`).
#[allow(clippy::too_many_arguments)]
pub fn calc_sst_watermark(
    rate_10m: u64,
    lanes: u32,
    enable_fec: bool,
    enhanced_framing: bool,
    pclk_hz: u64,
    hactive: u32,
    htotal: u32,
    bpp_or_bpp_x16: u32,
    enable_dsc: bool,
    dual_mode: bool,
    increased_watermark_limits: bool,
) -> Result<DpSstWatermark, DscError> {
    if !matches!(rate_10m, 162 | 270 | 540 | 810) {
        return Err(DscError::InvalidParameter);
    }
    if pclk_hz == 0 || bpp_or_bpp_x16 == 0 || hactive <= 60 || htotal <= hactive {
        return Err(DscError::InvalidParameter);
    }
    if lanes != 1 && lanes != 2 && lanes != 4 {
        return Err(DscError::InvalidParameter);
    }

    let (wm_adjust, wm_min) = if increased_watermark_limits {
        (
            DP_CONFIG_INCREASED_WATERMARK_ADJUST,
            DP_CONFIG_INCREASED_WATERMARK_LIMIT,
        )
    } else {
        (DP_CONFIG_WATERMARK_ADJUST, DP_CONFIG_WATERMARK_LIMIT)
    };
    let dsc_factor: u64 = if enable_dsc { 16 } else { 1 };
    let lane_data_rate = dp14_lane_data_rate_bytes_per_sec(rate_10m, enable_fec);
    let peak_data_rate = rate_10m * 1_000_000;
    let lanes_u64 = lanes as u64;
    let depth_u64 = bpp_or_bpp_x16 as u64;

    let stream_rate_scaled = pclk_hz.saturating_mul(depth_u64);
    let link_cap_scaled = 8u64
        .saturating_mul(lane_data_rate)
        .saturating_mul(lanes_u64)
        .saturating_mul(dsc_factor);

    if stream_rate_scaled >= link_cap_scaled {
        return Err(DscError::InsufficientBandwidth);
    }
    // Bug 200379426: prevent 0-active-symbol TU in SST DSC.
    if enable_dsc && stream_rate_scaled < (link_cap_scaled / 64) {
        return Err(DscError::WatermarkFailed);
    }

    let tu_size: u64 = 64;
    let precision: u64 = 100_000;
    let ratio_den = dsc_factor
        .checked_mul(8)
        .and_then(|v| v.checked_mul(lane_data_rate))
        .and_then(|v| v.checked_mul(lanes_u64))
        .ok_or(DscError::InvalidParameter)?;
    let pclk_depth = pclk_hz
        .checked_mul(depth_u64)
        .ok_or(DscError::InsufficientBandwidth)?;
    let ratio_f =
        mul_div_u64(pclk_depth, precision, ratio_den).ok_or(DscError::InsufficientBandwidth)?;
    if ratio_f > precision {
        return Err(DscError::InsufficientBandwidth);
    }

    let wm_f = (ratio_f * tu_size * (precision - ratio_f)) / precision;
    let w0: i64 = (8 / lanes) as i64;
    let s_coeff: i64 = if enable_fec {
        if lanes == 1 {
            15
        } else {
            10
        }
    } else {
        3 - w0
    };

    let term = (3u64 * ((depth_u64 * precision) / (8 * lanes_u64 * dsc_factor)) + wm_f) / precision;
    let wm_base = (wm_adjust as i64) + (term as i64) + w0 + 3;
    let s_adj = ((ratio_f as i64) * s_coeff) / (precision as i64);
    let wm_signed = wm_base + s_adj;
    if wm_signed < 0 {
        return Err(DscError::WatermarkFailed);
    }
    let mut watermark = wm_signed as u32;

    if watermark < wm_min {
        watermark = wm_min;
    }
    let num_symbols_per_line =
        (((hactive as u64) * depth_u64) / (8 * lanes_u64 * dsc_factor)) as u32;
    if watermark > num_symbols_per_line {
        return Err(DscError::WatermarkFailed);
    }

    let mut blanking_bits: u64 = (3 * 8 * 4) + (2 * 8 * lanes_u64);
    if enable_dsc {
        let slice_count: u64 = if dual_mode { 8 } else { 4 };
        let slice_width = div_ceil_u64(hactive as u64, slice_count);
        let chunk_size = div_ceil_u64(depth_u64 * slice_width, 8 * dsc_factor);
        let chunk_bw = (chunk_size + 1)
            .saturating_mul(slice_count)
            .saturating_mul(pclk_hz);
        let avail_bw = lane_data_rate
            .saturating_mul(lanes_u64)
            .saturating_mul(hactive as u64);
        let lane_aligned_chunk = div_ceil_u64(chunk_size, lanes_u64) * lanes_u64;
        let slice_bits_exact = (slice_width * depth_u64) / dsc_factor;
        if chunk_bw < avail_bw {
            blanking_bits += 8 * lanes_u64;
            blanking_bits += (chunk_size * 8).saturating_sub(slice_bits_exact);
            blanking_bits += slice_count * 8 * (lane_aligned_chunk - chunk_size);
        } else {
            blanking_bits += slice_count * 8 * lanes_u64;
            blanking_bits +=
                slice_count * (lane_aligned_chunk * 8).saturating_sub(slice_bits_exact);
        }
    } else {
        let sw_per_lane = div_ceil_u64(hactive as u64, lanes_u64);
        let padded = div_ceil_u64(sw_per_lane * depth_u64, 8) * 8 * lanes_u64;
        blanking_bits += padded.saturating_sub((hactive as u64) * depth_u64);
    }

    let mut blank_sym_per_lane = div_ceil_u64(blanking_bits, 8 * lanes_u64) as u32;
    if enhanced_framing {
        blank_sym_per_lane += 3;
    }
    let min_hblank_fec = if enable_fec {
        let p = fec_parity_sym_sst(lanes, blank_sym_per_lane);
        blank_sym_per_lane += p;
        p
    } else {
        0
    };

    let min_hblank =
        (div_ceil_u64((blank_sym_per_lane as u64) * pclk_hz, peak_data_rate) + 3) as u32;
    let hblank = htotal - hactive;
    if min_hblank > hblank {
        return Err(DscError::WatermarkFailed);
    }

    let total_hblank_sym = div_ceil_u64((hblank as u64) * peak_data_rate, pclk_hz) as u32;
    let mut hblank_sym_signed =
        ((((hblank - min_hblank) as u64) * peak_data_rate) / pclk_hz) as i64;
    if enable_fec {
        hblank_sym_signed -= fec_parity_sym_sst(lanes, total_hblank_sym) as i64;
        hblank_sym_signed += min_hblank_fec as i64;
    }
    hblank_sym_signed -= 7; // BS + SPKT + margin
    let hblank_sym = if hblank_sym_signed < 0 {
        0u32
    } else {
        hblank_sym_signed as u32
    };

    let mut vblank_sym_signed = ((((hactive as u64) - 3) * peak_data_rate) / pclk_hz) as i64;
    let mut squeezed = ((tu_size as i64) * 3 / 2) - hblank_sym_signed;
    if squeezed < 0 {
        squeezed = 0;
    }
    let msa_sym = ((36 / lanes) + 3) as i64;
    vblank_sym_signed -= squeezed + msa_sym;
    if enable_fec && vblank_sym_signed > 0 {
        vblank_sym_signed -= fec_parity_sym_sst(lanes, vblank_sym_signed as u32) as i64;
    }
    vblank_sym_signed -= 3;
    let vblank_sym = if vblank_sym_signed < 0 {
        0u32
    } else {
        vblank_sym_signed as u32
    };

    // Bug 2760673: ensure vBlankSym has room for the 128-byte DSC PPS SDP.
    if enable_dsc {
        let min_vblank_sym = match lanes {
            1 => 183,
            2 => 89,
            _ => 47,
        };
        if vblank_sym < min_vblank_sym {
            return Err(DscError::WatermarkFailed);
        }
    }

    Ok(DpSstWatermark {
        tu_size: tu_size as u32,
        watermark,
        hblank_sym,
        vblank_sym,
    })
}

// ============================================================================
// VESA DSC 1.2a PPS Generator (`nvt_dsc_pps.c` 1:1 port, compact stack)
// ============================================================================

#[derive(Clone, Copy, Default)]
struct PpsWork {
    dsc_version_major: u8,
    dsc_version_minor: u8,
    bits_per_component: u8,
    linebuf_depth: u8,
    block_pred_enable: u8,
    convert_rgb: u8,
    bits_per_pixel: u16,
    pic_height: u16,
    pic_width: u16,
    slice_height: u16,
    slice_width: u16,
    chunk_size: u16,
    initial_xmit_delay: u16,
    initial_dec_delay: u16,
    initial_scale_value: u8,
    scale_increment_interval: u16,
    scale_decrement_interval: u16,
    first_line_bpg_offset: u8,
    nfl_bpg_offset: u16,
    slice_bpg_offset: u16,
    initial_offset: u16,
    final_offset: u16,
    flatness_min_qp: u8,
    flatness_max_qp: u8,
    rc_model_size: u16,
    rc_edge_factor: u8,
    rc_quant_incr_limit0: u8,
    rc_quant_incr_limit1: u8,
    rc_tgt_offset_hi: u8,
    rc_tgt_offset_lo: u8,
    groups_per_line: u16,
    num_extra_mux_bits: u16,
    range_min_qp: [u8; NUM_BUF_RANGES],
    range_max_qp: [u8; NUM_BUF_RANGES],
    range_bpg_offset: [i8; NUM_BUF_RANGES],
}

const fn slice_count_mask_for_num(slice_num: u32) -> u32 {
    match slice_num {
        1 => DSC_SLICES_1,
        2 => DSC_SLICES_2,
        4 => DSC_SLICES_4,
        6 => DSC_SLICES_6,
        8 => DSC_SLICES_8,
        10 => DSC_SLICES_10,
        12 => DSC_SLICES_12,
        16 => DSC_SLICES_16,
        20 => DSC_SLICES_20,
        24 => DSC_SLICES_24,
        _ => 0,
    }
}

fn slice_count_mask_up_to(max_slice_num: u32, inclusive: bool) -> u32 {
    if max_slice_num == 0 {
        return 0;
    }
    let mut mask = 0u32;
    let mut i = 0usize;
    while i < VALID_SLICE_COUNTS.len() && VALID_SLICE_COUNTS[i] < max_slice_num {
        mask |= slice_count_mask_for_num(VALID_SLICE_COUNTS[i]);
        i += 1;
    }
    if inclusive && i < VALID_SLICE_COUNTS.len() && VALID_SLICE_COUNTS[i] == max_slice_num {
        mask |= slice_count_mask_for_num(VALID_SLICE_COUNTS[i]);
    }
    mask
}

fn higher_slice_count(common_mask: u32, current: u32) -> Option<u32> {
    const MAP: [u32; 11] = [1, 2, 0, 4, 6, 8, 10, 12, 16, 20, 24];
    let mut mask = common_mask;
    let mut i = 0usize;
    while mask != 0 && i < MAP.len() {
        if (mask & 1) != 0 && MAP[i] > current {
            return Some(MAP[i]);
        }
        mask >>= 1;
        i += 1;
    }
    None
}

const fn peak_throughput_mps(idx: u32) -> u32 {
    match idx {
        1 => 340,
        2 => 400,
        3 => 450,
        4 => 500,
        5 => 550,
        6 => 600,
        7 => 650,
        8 => 700,
        9 => 750,
        10 => 800,
        11 => 850,
        12 => 900,
        13 => 950,
        14 => 1000,
        15 => 170,
        0x100 => 680,
        0x200 => 1200,
        0x300 => 1800,
        _ => 0,
    }
}

const fn align_down_bpp(bpp_x16: u32, step_x16: u32) -> u32 {
    let s = match step_x16 {
        1 | 2 | 4 | 8 | 16 => step_x16,
        _ => 16,
    };
    bpp_x16 & !(s - 1)
}

fn min_slice_count_for_mode(
    pic_width: u32,
    pclk_mhz: u32,
    max_slice_width: u32,
    throughput_mps: u32,
    max_slice_count: u32,
    common_mask: u32,
) -> Result<u32, DscError> {
    if max_slice_width == 0 {
        return Err(DscError::InvalidSliceWidth);
    }
    if throughput_mps == 0 {
        return Err(DscError::InvalidPeakThroughput);
    }
    let by_w = pic_width.div_ceil(max_slice_width);
    let by_tp = pclk_mhz.div_ceil(throughput_mps);
    let mut min_sc = if by_w >= by_tp { by_w } else { by_tp };
    if max_slice_count < min_sc {
        return Err(DscError::NoCommonSliceCount);
    }
    if (slice_count_mask_for_num(min_sc) & common_mask) == 0 {
        min_sc = higher_slice_count(common_mask, min_sc).ok_or(DscError::NoCommonSliceCount)?;
    }
    Ok(min_sc)
}

fn calc_extra_bits(w: &mut PpsWork) -> Result<(), DscError> {
    let bpc = w.bits_per_component as u32;
    let mux_word_size: u32 = if bpc >= 12 { 64 } else { 48 };
    let mut extra_bits: u32 = if w.convert_rgb != 0 {
        3 * (mux_word_size + (4 * bpc + 4) - 2)
    } else {
        3 * mux_word_size + (4 * bpc + 4) + 2 * (4 * bpc) - 2
    };
    let slice_bits = 8u32 * (w.chunk_size as u32) * (w.slice_height as u32);
    if slice_bits < extra_bits {
        return Err(DscError::InvalidSliceHeight);
    }
    let rem = (slice_bits - extra_bits) % mux_word_size;
    if rem != 0 {
        let dec = mux_word_size - rem;
        extra_bits = extra_bits.saturating_sub(dec);
    }
    w.num_extra_mux_bits = extra_bits as u16;
    Ok(())
}

fn calc_rc_init(w: &mut PpsWork) -> Result<(), DscError> {
    let bpp = w.bits_per_pixel as u32;
    w.rc_model_size = 8192;
    let initial_offset = if bpp >= 12 * BPP_UNIT {
        2048
    } else if bpp >= 10 * BPP_UNIT {
        5632 - ((bpp - 10 * BPP_UNIT) * 1792 + BPP_UNIT / 2) / BPP_UNIT
    } else if bpp >= 8 * BPP_UNIT {
        6144 - ((bpp - 8 * BPP_UNIT) * 256 + BPP_UNIT / 2) / BPP_UNIT
    } else {
        6144
    };
    if initial_offset > 8192 {
        return Err(DscError::InvalidBpp);
    }
    w.initial_offset = initial_offset as u16;

    let mut init_scale = (8 * 8192) / (8192 - initial_offset);
    if (w.groups_per_line as u32) < init_scale.saturating_sub(8) {
        init_scale = (w.groups_per_line as u32) + 8;
    }
    if init_scale > 63 {
        return Err(DscError::InvalidBpp);
    }
    w.initial_scale_value = init_scale as u8;

    let xmit_delay = (4096 * BPP_UNIT + bpp / 2) / bpp;
    if xmit_delay > 1023 {
        return Err(DscError::InvalidBpp);
    }
    w.initial_xmit_delay = xmit_delay as u16;
    Ok(())
}

fn calc_bpg(w: &mut PpsWork) -> Result<(), DscError> {
    let bpc = w.bits_per_component as u32;
    let bpp = w.bits_per_pixel as u32;
    let sh = w.slice_height as u32;
    let uncompressed_bpg_rate =
        (3 * bpc + if w.convert_rgb != 0 { 2 } else { 0 }) * PIXELS_PER_GROUP;
    let raw_ub = uncompressed_bpg_rate * BPP_UNIT;
    let comp_ub = PIXELS_PER_GROUP * bpp;
    if raw_ub < comp_ub {
        return Err(DscError::InvalidBpp);
    }
    let ub_bpg_ofs = (raw_ub - comp_ub) / BPP_UNIT;

    let mut first_line = if sh >= 8 {
        let clamped = if sh - 8 < 34 { sh - 8 } else { 34 };
        12 + (clamped * 9) / 100
    } else {
        2 * (sh - 1)
    };
    if first_line > ub_bpg_ofs {
        first_line = ub_bpg_ofs;
    }
    if first_line > 31 {
        return Err(DscError::InvalidSliceHeight);
    }
    w.first_line_bpg_offset = first_line as u8;

    let nfl = if sh > 1 {
        ((first_line << OFFSET_FRACTIONAL_BITS) + sh - 2) / (sh - 1)
    } else {
        0
    };
    if nfl > 65535 {
        return Err(DscError::InvalidSliceHeight);
    }
    w.nfl_bpg_offset = nfl as u16;

    let groups_total = (w.groups_per_line as u32) * sh;
    if groups_total == 0 {
        return Err(DscError::InvalidSliceHeight);
    }
    let slice_bpg = (((w.rc_model_size as u32) - (w.initial_offset as u32)
        + (w.num_extra_mux_bits as u32))
        << OFFSET_FRACTIONAL_BITS)
        .div_ceil(groups_total);
    if slice_bpg > 65535 {
        return Err(DscError::InvalidSliceHeight);
    }
    w.slice_bpg_offset = slice_bpg as u16;

    let lhs = ((PIXELS_PER_GROUP * bpp) as u64) << OFFSET_FRACTIONAL_BITS;
    let sub = ((slice_bpg + nfl) as u64) * (BPP_UNIT as u64);
    let floor = ((1 + 5 * PIXELS_PER_GROUP) as u64 * (BPP_UNIT as u64)) << OFFSET_FRACTIONAL_BITS;
    if lhs < sub + floor {
        return Err(DscError::InvalidSliceHeight);
    }

    let rbs_min = (w.rc_model_size as u32) - (w.initial_offset as u32)
        + ((w.initial_xmit_delay as u32) * bpp).div_ceil(BPP_UNIT)
        + (w.groups_per_line as u32) * first_line;
    let hrd_delay = (rbs_min * BPP_UNIT).div_ceil(bpp);
    if hrd_delay < (w.initial_xmit_delay as u32) {
        return Err(DscError::InvalidSliceHeight);
    }
    let dec_delay = hrd_delay - (w.initial_xmit_delay as u32);
    if dec_delay > 65535 {
        return Err(DscError::InvalidSliceHeight);
    }
    w.initial_dec_delay = dec_delay as u16;
    Ok(())
}

fn calc_scale_interval(w: &mut PpsWork) -> Result<(), DscError> {
    let bpp = w.bits_per_pixel as u32;
    let xmit_bits = ((w.initial_xmit_delay as u32) * bpp + 8) / BPP_UNIT;
    let base = (w.rc_model_size as u32) + (w.num_extra_mux_bits as u32);
    if base < xmit_bits {
        return Err(DscError::InvalidSliceHeight);
    }
    let final_offset = base - xmit_bits;
    if final_offset >= (w.rc_model_size as u32) {
        return Err(DscError::InvalidSliceHeight);
    }
    w.final_offset = final_offset as u16;

    let final_scale = (8 * (w.rc_model_size as u32)) / ((w.rc_model_size as u32) - final_offset);
    if final_scale > 63 {
        return Err(DscError::InvalidSliceHeight);
    }
    if final_scale > 9 {
        let denom = (final_scale - 9) * ((w.nfl_bpg_offset as u32) + (w.slice_bpg_offset as u32));
        if denom == 0 {
            return Err(DscError::InvalidSliceHeight);
        }
        let inc = (final_offset << OFFSET_FRACTIONAL_BITS) / denom;
        if inc > 65535 {
            return Err(DscError::InvalidSliceHeight);
        }
        w.scale_increment_interval = inc as u16;
    } else {
        w.scale_increment_interval = 0;
    }

    let dec = if w.initial_scale_value > 8 {
        (w.groups_per_line as u32) / ((w.initial_scale_value as u32) - 8)
    } else {
        4095
    };
    if dec == 0 || dec > 4095 {
        return Err(DscError::InvalidSliceHeight);
    }
    w.scale_decrement_interval = dec as u16;
    Ok(())
}

fn check_slice_height(w: &mut PpsWork) -> Result<(), DscError> {
    calc_extra_bits(w)?;
    calc_bpg(w)?;
    calc_scale_interval(w)
}

fn calc_rc_params(w: &mut PpsWork) -> Result<(), DscError> {
    let bpp = w.bits_per_pixel as u32;
    let bpcm8 = (w.bits_per_component as u32).saturating_sub(8);
    let yuv_mod: u32 = u32::from(w.convert_rgb == 0 && w.dsc_version_minor == 1);
    let qp_mod: i32 = (bpcm8 as i32) * 2 - (yuv_mod as i32);

    w.flatness_min_qp = (3 + qp_mod) as u8;
    w.flatness_max_qp = (12 + qp_mod) as u8;
    w.rc_edge_factor = 6;
    w.rc_quant_incr_limit0 = (11 + qp_mod) as u8;
    w.rc_quant_incr_limit1 = (11 + qp_mod) as u8;
    w.rc_tgt_offset_hi = 3;
    w.rc_tgt_offset_lo = 3;

    if bpp < 6 * BPP_UNIT {
        return Err(DscError::InvalidBpp);
    }
    let idx = ((2 * (bpp - 6 * BPP_UNIT)) / BPP_UNIT) as usize;
    let mut i = 0usize;
    while i < NUM_BUF_RANGES {
        let (min_q, max_q) = match w.bits_per_component {
            8 => {
                if idx >= 37 {
                    return Err(DscError::InvalidBpp);
                }
                (MINQP444_8B[i][idx], MAXQP444_8B[i][idx])
            }
            10 => {
                if idx >= 49 {
                    return Err(DscError::InvalidBpp);
                }
                (MINQP444_10B[i][idx], MAXQP444_10B[i][idx])
            }
            12 => {
                if idx >= 61 {
                    return Err(DscError::InvalidBpp);
                }
                (MINQP444_12B[i][idx], MAXQP444_12B[i][idx])
            }
            _ => return Err(DscError::UnsupportedBpc),
        };
        w.range_min_qp[i] = min_q.saturating_sub(yuv_mod as u8);
        w.range_max_qp[i] = max_q.saturating_sub(yuv_mod as u8);

        let bpp_i = bpp as i32;
        let unit_i = BPP_UNIT as i32;
        let ofs = if bpp <= 6 * BPP_UNIT {
            OFS_UND6[i] as i32
        } else if bpp <= 8 * BPP_UNIT {
            let a = OFS_UND6[i] as i32;
            let b = OFS_UND8[i] as i32;
            a + ((bpp_i - 6 * unit_i) * (b - a) + unit_i) / (2 * unit_i)
        } else if bpp <= 12 * BPP_UNIT {
            OFS_UND8[i] as i32
        } else if bpp <= 15 * BPP_UNIT {
            let a = OFS_UND12[i] as i32;
            let b = OFS_UND15[i] as i32;
            a + ((bpp_i - 12 * unit_i) * (b - a) + (3 * unit_i) / 2) / (3 * unit_i)
        } else {
            OFS_UND15[i] as i32
        };
        w.range_bpg_offset[i] = ofs as i8;
        i += 1;
    }
    Ok(())
}

#[inline]
fn set_pps_byte(pps: &mut [u32; DSC_PPS_DWORDS], byte_idx: usize, val: u8) {
    let w = byte_idx >> 2;
    let shift = (byte_idx & 3) * 8;
    pps[w] |= (val as u32) << shift;
}

#[inline]
fn set_pps_be16(pps: &mut [u32; DSC_PPS_DWORDS], byte_idx: usize, val: u16) {
    set_pps_byte(pps, byte_idx, (val >> 8) as u8);
    set_pps_byte(pps, byte_idx + 1, (val & 0xff) as u8);
}

fn pack_pps_dwords(w: &PpsWork, out: &mut [u32; DSC_PPS_DWORDS]) {
    let mut zero_bytes = [0u8; 4];
    idx::zero(&mut zero_bytes);
    let zero_word = idx::u32(&zero_bytes, 0);
    let mut i = 0usize;
    while i < DSC_PPS_DWORDS {
        out[i] = zero_word;
        i += 1;
    }
    set_pps_byte(
        out,
        0,
        (w.dsc_version_major << 4) | (w.dsc_version_minor & 0xf),
    );
    set_pps_byte(out, 1, 0); // pps_identifier
    set_pps_byte(out, 2, 0);
    set_pps_byte(
        out,
        3,
        (w.bits_per_component << 4) | (w.linebuf_depth & 0xf),
    );
    set_pps_byte(
        out,
        4,
        (w.block_pred_enable << 5)
            | (w.convert_rgb << 4)
            | (((w.bits_per_pixel & 0x3ff) >> 8) as u8),
    );
    set_pps_byte(out, 5, (w.bits_per_pixel & 0xff) as u8);
    set_pps_be16(out, 6, w.pic_height);
    set_pps_be16(out, 8, w.pic_width);
    set_pps_be16(out, 10, w.slice_height);
    set_pps_be16(out, 12, w.slice_width);
    set_pps_be16(out, 14, w.chunk_size);
    set_pps_be16(out, 16, w.initial_xmit_delay & 0x3ff);
    set_pps_be16(out, 18, w.initial_dec_delay);
    set_pps_byte(out, 20, 0);
    set_pps_byte(out, 21, w.initial_scale_value & 0x3f);
    set_pps_be16(out, 22, w.scale_increment_interval);
    set_pps_be16(out, 24, w.scale_decrement_interval & 0x0fff);
    set_pps_byte(out, 26, 0);
    set_pps_byte(out, 27, w.first_line_bpg_offset & 0x1f);
    set_pps_be16(out, 28, w.nfl_bpg_offset);
    set_pps_be16(out, 30, w.slice_bpg_offset);
    set_pps_be16(out, 32, w.initial_offset);
    set_pps_be16(out, 34, w.final_offset);
    set_pps_byte(out, 36, w.flatness_min_qp & 0x1f);
    set_pps_byte(out, 37, w.flatness_max_qp & 0x1f);
    set_pps_be16(out, 38, w.rc_model_size);
    set_pps_byte(out, 40, w.rc_edge_factor & 0xf);
    set_pps_byte(out, 41, w.rc_quant_incr_limit0 & 0x1f);
    set_pps_byte(out, 42, w.rc_quant_incr_limit1 & 0x1f);
    set_pps_byte(
        out,
        43,
        (w.rc_tgt_offset_hi << 4) | (w.rc_tgt_offset_lo & 0xf),
    );

    let mut r = 0usize;
    while r < NUM_BUF_RANGES - 1 {
        set_pps_byte(out, 44 + r, RC_BUF_THRESH_SHIFTED[r]);
        r += 1;
    }
    let mut j = 0usize;
    while j < NUM_BUF_RANGES {
        let x: u16 = (((w.range_min_qp[j] as u16) & 0x1f) << 11)
            | (((w.range_max_qp[j] as u16) & 0x1f) << 6)
            | ((w.range_bpg_offset[j] as u8 as u16) & 0x3f);
        set_pps_be16(out, 58 + j * 2, x);
        j += 1;
    }
}

#[inline]
fn get_pps_byte(pps: &[u32; DSC_PPS_DWORDS], byte_idx: usize) -> u8 {
    let w = pps[byte_idx >> 2];
    ((w >> ((byte_idx & 3) * 8)) & 0xff) as u8
}

#[inline]
fn get_pps_be16(pps: &[u32; DSC_PPS_DWORDS], byte_idx: usize) -> u16 {
    ((get_pps_byte(pps, byte_idx) as u16) << 8) | (get_pps_byte(pps, byte_idx + 1) as u16)
}

/// Validates a packed 128-byte PPS array matching `DSC_ValidatePPSData` (`nvt_dsc_pps.c:1215-1269`).
pub fn validate_pps(pps: &[u32; DSC_PPS_DWORDS]) -> Result<(), DscError> {
    let ver_maj = get_pps_byte(pps, 0) >> 4;
    let ver_min = get_pps_byte(pps, 0) & 0xf;
    let bpc = get_pps_byte(pps, 3) >> 4;
    let linebuf = get_pps_byte(pps, 3) & 0xf;
    let pic_h = get_pps_be16(pps, 6) as u32;
    let pic_w = get_pps_be16(pps, 8) as u32;
    let slice_h = get_pps_be16(pps, 10) as u32;
    let slice_w = get_pps_be16(pps, 12) as u32;
    let chunk_sz = get_pps_be16(pps, 14) as u32;
    let xmit_delay = (get_pps_be16(pps, 16) & 0x3ff) as u32;
    let init_scale = (get_pps_byte(pps, 21) & 0x3f) as u32;
    let scale_dec = (get_pps_be16(pps, 24) & 0x0fff) as u32;
    let first_bpg = (get_pps_byte(pps, 27) & 0x1f) as u32;
    let init_ofs = get_pps_be16(pps, 32) as u32;
    let final_ofs = get_pps_be16(pps, 34) as u32;
    let rc_model = get_pps_be16(pps, 38) as u32;

    if ver_maj != 1 || (ver_min != 1 && ver_min != 2) {
        return Err(DscError::InvalidParameter);
    }
    if bpc != 8 && bpc != 10 && bpc != 12 {
        return Err(DscError::UnsupportedBpc);
    }
    if !(8..=13).contains(&linebuf) || slice_w == 0 || pic_w == 0 {
        return Err(DscError::InvalidParameter);
    }
    if slice_h < 8 || slice_h > pic_h || !pic_h.is_multiple_of(slice_h) {
        return Err(DscError::InvalidSliceHeight);
    }
    if init_ofs > rc_model || init_scale > 63 || xmit_delay > 1023 || first_bpg > 31 {
        return Err(DscError::InvalidParameter);
    }
    if rc_model != 0 && final_ofs >= rc_model {
        return Err(DscError::InvalidParameter);
    }
    if scale_dec == 0 || scale_dec > 4095 {
        return Err(DscError::InvalidParameter);
    }
    let slice_num = pic_w / slice_w;
    if slice_num == 0 || chunk_sz.div_ceil(4) * slice_num > pic_w {
        return Err(DscError::InvalidBpp);
    }
    Ok(())
}

/// Core single-slice-count PPS generation (`_DSC_GeneratePPS` in `nvt_dsc_pps.c:2584-3000`).
#[allow(clippy::too_many_arguments)]
fn generate_pps_single(
    gpu: &DpGpuDscCaps,
    sink: &DpSinkDscCaps,
    mode: &DscModeConfig,
    rate_10m: u64,
    lanes: u32,
    avail_bw_bps: u64,
    forced_slice_count: u32,
    out_pps: Option<&mut [u32; DSC_PPS_DWORDS]>,
) -> Result<DscPpsSummary, DscError> {
    if !gpu.dsc_supported
        || gpu.encoder_color_format_mask == 0
        || gpu.line_buf_size_kb == 0
        || gpu.max_num_hzt_slices == 0
        || gpu.line_buf_bit_depth == 0
    {
        return Err(DscError::UnsupportedByGpu);
    }
    if !sink.is_valid() {
        return Err(DscError::UnsupportedBySink);
    }
    if !matches!(rate_10m, 162 | 270 | 540 | 810) || !matches!(lanes, 1 | 2 | 4) {
        return Err(DscError::InvalidParameter);
    }
    if mode.pclk_hz == 0
        || mode.active_width == 0
        || mode.active_height == 0
        || mode.htotal <= mode.active_width
        || avail_bw_bps == 0
    {
        return Err(DscError::InvalidParameter);
    }
    let pclk_mhz =
        u32::try_from(mode.pclk_hz / 1_000_000).map_err(|_| DscError::InvalidParameter)?;
    if mode.bpc != 8 && mode.bpc != 10 && mode.bpc != 12 {
        return Err(DscError::UnsupportedBpc);
    }
    let bpc_bit = match mode.bpc {
        8 => DSC_BPC_8,
        10 => DSC_BPC_10,
        _ => DSC_BPC_12,
    };
    if sink.color_depth_mask != 0 && (sink.color_depth_mask & bpc_bit) == 0 {
        return Err(DscError::UnsupportedBpc);
    }
    let fmt_bit = if mode.convert_rgb {
        DSC_FMT_RGB
    } else {
        DSC_FMT_YCBCR444
    };
    if (gpu.encoder_color_format_mask & fmt_bit) == 0 || (sink.color_format_mask & fmt_bit) == 0 {
        return Err(DscError::UnsupportedColorFormat);
    }
    let hblank = mode.htotal - mode.active_width;
    if hblank > MAX_HBLANK_PIXELS {
        return Err(DscError::InvalidParameter);
    }
    if mode.dual_mode && gpu.max_num_hzt_slices > 4 {
        return Err(DscError::InvalidParameter);
    }

    let linebuf_depth = if sink.line_buf_bit_depth < gpu.line_buf_bit_depth {
        sink.line_buf_bit_depth
    } else {
        gpu.line_buf_bit_depth
    };
    if !(8..=13).contains(&linebuf_depth) {
        return Err(DscError::InvalidParameter);
    }
    let multi_tile = gpu.max_num_hzt_slices > 4;
    let max_pic_w = if multi_tile {
        16384
    } else if mode.dual_mode {
        8192
    } else {
        5120
    };
    let min_pic_w = if multi_tile || mode.dual_mode { 64 } else { 32 };
    let max_pic_h = if multi_tile { 16384 } else { 8192 };
    if mode.active_width < min_pic_w
        || mode.active_width > max_pic_w
        || mode.active_height < 8
        || mode.active_height > max_pic_h
    {
        return Err(DscError::InvalidParameter);
    }

    let gpu_max_slices = if mode.dual_mode {
        gpu.max_num_hzt_slices * 2
    } else {
        gpu.max_num_hzt_slices
    };
    let max_slice_num = if sink.max_slices < gpu_max_slices {
        sink.max_slices
    } else {
        gpu_max_slices
    };
    let gpu_line_px = gpu.line_buf_size_kb.saturating_mul(1024);
    let max_slice_width = if sink.max_slice_width < gpu_line_px {
        sink.max_slice_width
    } else {
        gpu_line_px
    };

    // Max BPP allowed by FEC-adjusted DP link bandwidth (`nvt_dsc_pps.c:2693-2788`).
    let raw_bpp_x16 = mul_div_u64(avail_bw_bps, BPP_UNIT as u64, mode.pclk_hz)
        .ok_or(DscError::InvalidBpp)?
        .min(u32::MAX as u64) as u32;
    let mut bpp_x16 = if !multi_tile {
        if lanes == 1 {
            let scaled = mul_div_u64(
                avail_bw_bps,
                96u64 * (BPP_UNIT as u64),
                mode.pclk_hz.saturating_mul(100),
            )
            .ok_or(DscError::InvalidBpp)?
            .min(u32::MAX as u64) as u32;
            scaled.saturating_sub(BPP_UNIT / 8)
        } else {
            raw_bpp_x16.saturating_sub(BPP_UNIT / 8)
        }
    } else {
        raw_bpp_x16
    };

    // Short HBlank WAR (Bug 200628516, `nvt_dsc_pps.c:2722-2786`).
    if hblank < 100 {
        let mut min_sc = div_ceil_u64(mode.pclk_hz, (MAX_PCLK_PER_SLICE_KHZ as u64) * 1000) as u32;
        if min_sc > 2 && min_sc < 4 {
            min_sc = 4;
        } else if min_sc > 4 {
            min_sc = 8;
        }
        let sw = mode.active_width.div_ceil(min_sc);
        let proto_ovh = match lanes {
            1 => 42u32,
            2 => 24u32,
            _ => 21u32,
        };
        let dsc_ovh = min_sc * 2;
        let data_rate = rate_10m * 1_000_000;
        if (((hblank as u64) * data_rate) / mode.pclk_hz) < ((proto_ovh + dsc_ovh + 3) as u64) {
            let mut cand = bpp_x16;
            let align_mod = 8 * min_sc * lanes * 16;
            while cand >= MIN_BITS_PER_PIXEL * BPP_UNIT {
                if (cand * sw).is_multiple_of(align_mod) {
                    break;
                }
                cand -= 1;
            }
            bpp_x16 = cand;
        }
    }

    let upper_bpp = {
        let by_bpc = 3 * mode.bpc * BPP_UNIT;
        let by_max = MAX_BITS_PER_PIXEL * BPP_UNIT;
        if by_bpc < by_max {
            by_bpc
        } else {
            by_max
        }
    };
    if bpp_x16 > upper_bpp {
        bpp_x16 = upper_bpp;
    }
    bpp_x16 = align_down_bpp(bpp_x16, sink.bpp_precision_step_x16);

    if mode.override_bpp_x16 != 0 {
        let req = align_down_bpp(mode.override_bpp_x16, sink.bpp_precision_step_x16);
        if req > bpp_x16 {
            return Err(DscError::InvalidBpp);
        }
        if (mode.dual_mode || multi_tile) && req > 256 {
            return Err(DscError::InvalidBpp);
        }
        if sink.max_bpp_x16 != 0 && req > sink.max_bpp_x16 {
            return Err(DscError::InvalidBpp);
        }
        bpp_x16 = req;
    } else {
        if (mode.dual_mode || multi_tile) && bpp_x16 > 256 {
            bpp_x16 = 256;
        }
        // Bug 2686078 (`nvt_dsc_pps.c:2907`): bump 126/127 -> 128.
        if bpp_x16 == 126 || bpp_x16 == 127 {
            bpp_x16 = 128;
        }
        if sink.max_bpp_x16 != 0 && bpp_x16 > sink.max_bpp_x16 {
            bpp_x16 = align_down_bpp(sink.max_bpp_x16, sink.bpp_precision_step_x16);
        }
    }

    if !(MIN_BITS_PER_PIXEL * BPP_UNIT..=MAX_BITS_PER_PIXEL * BPP_UNIT).contains(&bpp_x16) {
        return Err(DscError::InvalidBpp);
    }

    let mut gpu_slice_mask = slice_count_mask_up_to(max_slice_num, true);
    if mode.dual_mode {
        gpu_slice_mask &= !(DSC_SLICES_1 | DSC_SLICES_6);
    }
    let common_mask = gpu_slice_mask & sink.slice_count_mask;
    if common_mask == 0 {
        return Err(DscError::NoCommonSliceCount);
    }

    let tp_mps = peak_throughput_mps(sink.peak_throughput_mode0);
    if tp_mps == 0 {
        return Err(DscError::InvalidPeakThroughput);
    }

    let slice_num = if forced_slice_count == 0 {
        min_slice_count_for_mode(
            mode.active_width,
            pclk_mhz,
            max_slice_width,
            tp_mps,
            max_slice_num,
            common_mask,
        )?
    } else {
        if (slice_count_mask_for_num(forced_slice_count) & common_mask) == 0 {
            return Err(DscError::NoCommonSliceCount);
        }
        forced_slice_count
    };

    let slice_width = mode.active_width.div_ceil(slice_num);
    if slice_width > max_slice_width || slice_width < 32 {
        return Err(DscError::InvalidSliceWidth);
    }
    if (pclk_mhz / slice_num) > tp_mps {
        return Err(DscError::InvalidPeakThroughput);
    }

    let groups_per_line = slice_width.div_ceil(PIXELS_PER_GROUP);
    let chunk_size = (slice_width * bpp_x16).div_ceil(8 * BPP_UNIT);
    // RG data-packet limit (`nvt_dsc_pps.c:1714`).
    if chunk_size.div_ceil(4) * slice_num > mode.active_width {
        return Err(DscError::InvalidBpp);
    }

    let mut work = PpsWork {
        dsc_version_major: 1,
        dsc_version_minor: if sink.version_minor == 1 { 1 } else { 2 },
        bits_per_component: mode.bpc as u8,
        linebuf_depth: linebuf_depth as u8,
        block_pred_enable: u8::from(sink.block_pred_supported),
        convert_rgb: u8::from(mode.convert_rgb),
        bits_per_pixel: bpp_x16 as u16,
        pic_height: mode.active_height as u16,
        pic_width: mode.active_width as u16,
        slice_height: 0,
        slice_width: slice_width as u16,
        chunk_size: chunk_size as u16,
        initial_xmit_delay: 0,
        initial_dec_delay: 0,
        initial_scale_value: 0,
        scale_increment_interval: 0,
        scale_decrement_interval: 0,
        first_line_bpg_offset: 0,
        nfl_bpg_offset: 0,
        slice_bpg_offset: 0,
        initial_offset: 0,
        final_offset: 0,
        flatness_min_qp: 0,
        flatness_max_qp: 0,
        rc_model_size: 0,
        rc_edge_factor: 0,
        rc_quant_incr_limit0: 0,
        rc_quant_incr_limit1: 0,
        rc_tgt_offset_hi: 0,
        rc_tgt_offset_lo: 0,
        groups_per_line: groups_per_line as u16,
        num_extra_mux_bits: 0,
        range_min_qp: [0u8; NUM_BUF_RANGES],
        range_max_qp: [0u8; NUM_BUF_RANGES],
        range_bpg_offset: [0i8; NUM_BUF_RANGES],
    };

    calc_rc_init(&mut work)?;

    // Select largest valid slice_height dividing active_height (`nvt_dsc_pps.c:1812-1822`).
    let mut found_height = false;
    let mut div = 1u32;
    while div <= 16 {
        let sh = mode.active_height / div;
        if sh * div == mode.active_height && sh >= 8 {
            work.slice_height = sh as u16;
            if check_slice_height(&mut work).is_ok() {
                found_height = true;
                break;
            }
        }
        div += 1;
    }
    if !found_height {
        return Err(DscError::InvalidSliceHeight);
    }

    calc_rc_params(&mut work)?;

    if let Some(pps_buf) = out_pps {
        pack_pps_dwords(&work, pps_buf);
    }

    Ok(DscPpsSummary {
        bpp_x16,
        slice_count: slice_num,
        slice_width,
        slice_height: work.slice_height as u32,
        chunk_size,
        slice_count_mask: 1u32 << (slice_num - 1),
    })
}

/// Computes the exact 128-byte VESA DSC 1.2a PPS (`out_pps`) and valid slice-count mask,
/// matching `DSC_GeneratePPSWithSliceCountMask` (`nvt_dsc_pps.c:2277-2454`).
pub fn generate_pps_with_slice_mask(
    gpu: &DpGpuDscCaps,
    sink: &DpSinkDscCaps,
    mode: &DscModeConfig,
    rate_10m: u64,
    lanes: u32,
    avail_bw_bps: u64,
    out_pps: &mut [u32; DSC_PPS_DWORDS],
) -> Result<DscPpsSummary, DscError> {
    if mode.forced_slice_count != 0 {
        return generate_pps_single(
            gpu,
            sink,
            mode,
            rate_10m,
            lanes,
            avail_bw_bps,
            mode.forced_slice_count,
            Some(out_pps),
        );
    }
    if !gpu.dsc_supported || gpu.max_num_hzt_slices == 0 || gpu.line_buf_size_kb == 0 {
        return Err(DscError::UnsupportedByGpu);
    }
    if !sink.is_valid() {
        return Err(DscError::UnsupportedBySink);
    }

    let gpu_max_slices = if mode.dual_mode {
        8
    } else {
        gpu.max_num_hzt_slices
    };
    let max_slice_count = if sink.max_slices < gpu_max_slices {
        sink.max_slices
    } else {
        gpu_max_slices
    };
    let gpu_line_px = gpu.line_buf_size_kb.saturating_mul(1024);
    let max_slice_width = if sink.max_slice_width < gpu_line_px {
        sink.max_slice_width
    } else {
        gpu_line_px
    };

    let mut gpu_mask = slice_count_mask_up_to(max_slice_count, true);
    if mode.dual_mode {
        gpu_mask &= !(DSC_SLICES_1 | DSC_SLICES_6);
    }
    let common_mask = gpu_mask & sink.slice_count_mask;
    if common_mask == 0 {
        return Err(DscError::NoCommonSliceCount);
    }

    let tp_mps = peak_throughput_mps(sink.peak_throughput_mode0);
    if tp_mps == 0 {
        return Err(DscError::InvalidPeakThroughput);
    }

    if !matches!(rate_10m, 162 | 270 | 540 | 810) || !matches!(lanes, 1 | 2 | 4) {
        return Err(DscError::InvalidParameter);
    }
    let pclk_mhz =
        u32::try_from(mode.pclk_hz / 1_000_000).map_err(|_| DscError::InvalidParameter)?;
    let min_sc = min_slice_count_for_mode(
        mode.active_width,
        pclk_mhz,
        max_slice_width,
        tp_mps,
        max_slice_count,
        common_mask,
    )?;
    let reject_mask = slice_count_mask_up_to(min_sc, false);
    let possible_mask = common_mask & !reject_mask;
    if possible_mask == 0 {
        return Err(DscError::NoCommonSliceCount);
    }

    let mut valid_mask = 0u32;
    let mut min_valid_sc = 0u32;
    let mut last_err = DscError::NoCommonSliceCount;
    let mut i = 0usize;
    while i < VALID_SLICE_COUNTS.len() {
        let sc = VALID_SLICE_COUNTS[i];
        if (possible_mask & slice_count_mask_for_num(sc)) != 0 {
            match generate_pps_single(gpu, sink, mode, rate_10m, lanes, avail_bw_bps, sc, None) {
                Ok(_) => {
                    valid_mask |= 1u32 << (sc - 1);
                    if min_valid_sc == 0 || sc < min_valid_sc {
                        min_valid_sc = sc;
                    }
                }
                Err(e) => last_err = e,
            }
        }
        i += 1;
    }

    if valid_mask == 0 || min_valid_sc == 0 {
        return Err(last_err);
    }

    let mut summary = generate_pps_single(
        gpu,
        sink,
        mode,
        rate_10m,
        lanes,
        avail_bw_bps,
        min_valid_sc,
        Some(out_pps),
    )?;
    summary.slice_count_mask = valid_mask;
    Ok(summary)
}

/// Scalar metadata produced by [`plan_dp14_dsc_into_pps`] alongside the 128-byte PPS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DpDscPlanMeta {
    pub dual_mode: bool,
    pub bpp_x16: u32,
    pub slice_count: u32,
    pub slice_width: u32,
    pub slice_height: u32,
    pub slice_count_mask: u32,
    pub link_bw: u32,
    pub lane_count: u32,
    pub watermark: DpSstWatermark,
    pub dsc_ctrl_val: u32,
    pub dsc_pps_ctrl_val: u32,
    pub dsc_pps_head_val: u32,
}

/// Zero-copy DP 1.4a DSC planner that writes the 32-dword PPS directly into `out_pps`
/// so kernel FFI callers incur zero extra `[u32; 32]` stack allocation or `memcpy`.
#[inline(never)]
pub fn plan_dp14_dsc_into_pps(
    gpu: &DpGpuDscCaps,
    sink: &DpSinkDscCaps,
    core_class: u32,
    mode: &DscModeConfig,
    out_pps: &mut [u32; DSC_PPS_DWORDS],
) -> Result<DpDscPlanMeta, DscError> {
    if core_class < 0xc57d || !gpu.dsc_supported {
        return Err(DscError::UnsupportedByGpu);
    }
    if !gpu.fec_supported || !sink.fec_capable {
        return Err(DscError::FecUnsupported);
    }
    if !sink.is_valid() {
        return Err(DscError::UnsupportedBySink);
    }

    let gpu_max_bw = gpu.max_link_bw_code();
    if gpu_max_bw == 0 {
        return Err(DscError::UnsupportedByGpu);
    }
    let eff_max_bw = if sink.max_link_bw < gpu_max_bw {
        sink.max_link_bw
    } else {
        gpu_max_bw
    };
    let lanes = match sink.max_lanes {
        1 => 1u32,
        2 => 2u32,
        4 | 8 => 4u32,
        _ => return Err(DscError::UnsupportedBySink),
    };
    let candidates = [
        DP_LINK_BW_8_10,
        DP_LINK_BW_5_40,
        DP_LINK_BW_2_70,
        DP_LINK_BW_1_62,
    ];

    // Pick the highest capable DP 1.4a rate supported by both GPU and sink (matching
    // `ConnectorImpl` highestAssessedLC for PPS generation, then validating SST FEC watermark).
    let mut chosen_bw = 0u32;
    let mut idx = 0usize;
    while idx < candidates.len() {
        if candidates[idx] <= eff_max_bw {
            chosen_bw = candidates[idx];
            break;
        }
        idx += 1;
    }
    if chosen_bw == 0 {
        return Err(DscError::UnsupportedByGpu);
    }
    let rate_10m = dp14_rate_10m(chosen_bw).ok_or(DscError::InvalidParameter)?;
    let avail_bw = dp14_available_bw_bps(rate_10m, lanes, true);

    let summary =
        generate_pps_with_slice_mask(gpu, sink, mode, rate_10m, lanes, avail_bw, out_pps)?;
    validate_pps(out_pps)?;

    let wm = calc_sst_watermark(
        rate_10m,
        lanes,
        true,
        true,
        mode.pclk_hz,
        mode.active_width,
        mode.htotal,
        summary.bpp_x16,
        true,
        mode.dual_mode,
        gpu.has_increased_watermark_limits,
    )?;

    Ok(DpDscPlanMeta {
        dual_mode: mode.dual_mode,
        bpp_x16: summary.bpp_x16,
        slice_count: summary.slice_count,
        slice_width: summary.slice_width,
        slice_height: summary.slice_height,
        slice_count_mask: summary.slice_count_mask,
        link_bw: chosen_bw,
        lane_count: lanes,
        watermark: wm,
        dsc_ctrl_val: encode_head_dsc_control(core_class, true, mode.dual_mode, mode.bpc),
        dsc_pps_ctrl_val: encode_head_dsc_pps_control(core_class, true),
        dsc_pps_head_val: DP_DSC_PPS_SDP_HEAD,
    })
}

/// Full DP 1.4a DSC planner: selects the highest capable DP 1.4a link rate and lane count
/// supported by both GPU and sink matching stock `ConnectorImpl::highestAssessedLC`, generates
/// the exact 128-byte PPS, validates SST FEC watermarks, and encodes EVO3/EVO4 Core DSC words.
#[inline(never)]
pub fn plan_dp14_dsc(
    gpu: &DpGpuDscCaps,
    sink: &DpSinkDscCaps,
    core_class: u32,
    mode: &DscModeConfig,
    out: &mut DpDscPlan,
) -> Result<(), DscError> {
    // Disarm the output plan before writing into `out.pps` so a late validation/watermark
    // failure can never leave `dsc_enabled == true` paired with stale metadata and a new PPS.
    out.dsc_enabled = false;
    out.dual_mode = false;
    out.bpp_x16 = 0;
    out.slice_count = 0;
    out.slice_width = 0;
    out.slice_height = 0;
    out.slice_count_mask = 0;
    out.link_bw = 0;
    out.lane_count = 0;
    out.watermark = DpSstWatermark::default();
    out.dsc_ctrl_val = 0;
    out.dsc_pps_ctrl_val = 0;
    out.dsc_pps_head_val = 0;
    let meta = plan_dp14_dsc_into_pps(gpu, sink, core_class, mode, &mut out.pps)?;
    out.dsc_enabled = true;
    out.dual_mode = meta.dual_mode;
    out.bpp_x16 = meta.bpp_x16;
    out.slice_count = meta.slice_count;
    out.slice_width = meta.slice_width;
    out.slice_height = meta.slice_height;
    out.slice_count_mask = meta.slice_count_mask;
    out.link_bw = meta.link_bw;
    out.lane_count = meta.lane_count;
    out.watermark = meta.watermark;
    out.dsc_ctrl_val = meta.dsc_ctrl_val;
    out.dsc_pps_ctrl_val = meta.dsc_pps_ctrl_val;
    out.dsc_pps_head_val = meta.dsc_pps_head_val;
    Ok(())
}

// ============================================================================
// Unit tests (verified byte-for-byte against stock ogkm-620.73.04 nvt_dsc_pps.c)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact RTX 4090 (`AD102`, Run 066C `DP_GET_CAPS` 64 B) GPU capabilities.
    fn rtx4090_gpu_caps() -> DpGpuDscCaps {
        let mut raw = [0u8; DP_GET_CAPS_SIZE_620];
        idx::put_u32(&mut raw, 0x08, 4); // HBR3 (8.10G)
        idx::put_u32(&mut raw, 0x0c, 0x3); // DP 1.2 + DP 1.4
        idx::put_u32(&mut raw, 0x10, 0x0); // No UHBR on Ada
        raw[0x14] = 1; // MST
        raw[0x19] = 1; // FEC supported
        raw[0x24] = 1; // DSC supported
        idx::put_u32(&mut raw, 0x28, 0x3); // RGB + YCbCr444
        idx::put_u32(&mut raw, 0x2c, 5); // lineBufKB = 5
        idx::put_u32(&mut raw, 0x30, 6); // rateBufKB = 6
        idx::put_u32(&mut raw, 0x34, 1); // bppPrec = 1 (1/16)
        idx::put_u32(&mut raw, 0x38, 4); // maxSlices = 4
        idx::put_u32(&mut raw, 0x3c, 13); // lineBufBitDepth = 13
        DpGpuDscCaps::parse_dp_get_caps(&raw).unwrap()
    }

    /// Dell `AW3225QF` DP 1.4a DSC 1.2a sink DPCD (`0x60..=0x6f` + `0x90`).
    fn aw3225qf_sink_dpcd(peak_tp_mode0: u8) -> ([u8; 16], u8) {
        let mut dpcd = [0u8; 16];
        dpcd[0x0] = 0x01; // DSC decompression supported
        dpcd[0x1] = 0x21; // major=1, minor=2 (DSC 1.2)
        dpcd[0x2] = 0x02; // 16 KB RC buffer block
        dpcd[0x3] = 0x03; // 4 blocks = 64 KB RC buffer
        dpcd[0x4] = 0x2b; // slices: 1 | 2 | 4 | 8
        dpcd[0x5] = 0x04; // line buffer bit depth = 13
        dpcd[0x6] = 0x01; // block prediction supported
        dpcd[0x7] = 0x00; // max bpp = 0 (unrestricted)
        dpcd[0x8] = 0x00;
        dpcd[0x9] = 0x03; // RGB | YCbCr444
        dpcd[0xa] = 0x0e; // 8 | 10 | 12 bpc
        dpcd[0xb] = peak_tp_mode0 & 0x0f; // e.g. 6 = 600 Mps/slice
        dpcd[0xc] = 8; // 8 * 320 = 2560 max slice width
        dpcd[0xd] = 0x00;
        dpcd[0xf] = 0x00; // 1/16 bpp increment
        (dpcd, 0x01) // DPCD 0x90 bit 0 = FEC capable
    }

    #[test]
    fn dp_get_caps_parses_both_r580_60b_and_r620_64b() {
        let gpu620 = rtx4090_gpu_caps();
        assert_eq!(gpu620.max_link_rate_enum, 4);
        assert_eq!(gpu620.max_link_bw_code(), DP_LINK_BW_8_10);
        assert!(gpu620.fec_supported);
        assert!(gpu620.dsc_supported);
        assert_eq!(
            gpu620.encoder_color_format_mask,
            DSC_FMT_RGB | DSC_FMT_YCBCR444
        );
        assert_eq!(gpu620.line_buf_size_kb, 5);
        assert_eq!(gpu620.rate_buf_size_kb, 6);
        assert_eq!(gpu620.bpp_precision_step_x16, 1);
        assert_eq!(gpu620.max_num_hzt_slices, 4);
        assert_eq!(gpu620.line_buf_bit_depth, 13);

        // Same fields laid out in 60-byte R580 struct (DSC at +0x20).
        let mut raw580 = [0u8; DP_GET_CAPS_SIZE_580];
        idx::put_u32(&mut raw580, 0x08, 4);
        idx::put_u32(&mut raw580, 0x0c, 0x3);
        raw580[0x19] = 1;
        raw580[0x20] = 1;
        idx::put_u32(&mut raw580, 0x24, 0x3);
        idx::put_u32(&mut raw580, 0x28, 5);
        idx::put_u32(&mut raw580, 0x2c, 6);
        idx::put_u32(&mut raw580, 0x30, 1);
        idx::put_u32(&mut raw580, 0x34, 4);
        idx::put_u32(&mut raw580, 0x38, 13);
        let gpu580 = DpGpuDscCaps::parse_dp_get_caps(&raw580).unwrap();
        assert_eq!(gpu580, gpu620);
    }

    #[test]
    fn dpcd_sink_caps_parse_and_validate() {
        let (dpcd, fec) = aw3225qf_sink_dpcd(6);
        let sink = DpSinkDscCaps::parse_dpcd(&dpcd, fec).unwrap();
        assert!(sink.is_valid());
        assert!(sink.fec_capable);
        assert_eq!(sink.version_major, 1);
        assert_eq!(sink.version_minor, 2);
        assert_eq!(sink.max_slices, 8);
        assert_eq!(sink.line_buf_bit_depth, 13);
        assert!(sink.block_pred_supported);
        assert_eq!(sink.max_slice_width, 2560);
        assert_eq!(sink.peak_throughput_mode0, 6);
        assert_eq!(sink.bpp_precision_step_x16, 1);

        // Default fallbacks when peakThroughputMode0=0 and maxSliceWidth=0.
        let mut dpcd_def = dpcd;
        dpcd_def[0xb] = 0;
        dpcd_def[0xc] = 0;
        let sink_def = DpSinkDscCaps::parse_dpcd(&dpcd_def, fec).unwrap();
        assert_eq!(sink_def.peak_throughput_mode0, 1);
        assert_eq!(sink_def.max_slice_width, 2560);
    }

    #[test]
    fn uncompressed_modes_bypass_dsc_threshold() {
        // LG 27GL850: 2560x1440@144Hz, pclk=568.720 MHz -> 13,650 Mbps (8bpc) / 17,062 Mbps (10bpc).
        assert_eq!(dp14_uncompressed_req_mbps(568_720_000, 8), 13_650);
        assert!(!dp14_needs_dsc(568_720_000, 8));
        assert!(!dp14_needs_dsc(568_720_000, 10));

        // Dell AW3225QF base mode: 3840x2160@60Hz, pclk=533.250 MHz -> 12,798 Mbps (8bpc).
        assert_eq!(dp14_uncompressed_req_mbps(533_250_000, 8), 12_798);
        assert!(!dp14_needs_dsc(533_250_000, 8));
        assert!(!dp14_needs_dsc(533_250_000, 10));

        // Exact 25,920 Mbps boundary (pclk=1,080 MHz @ 8bpc = 25,920 Mbps exact -> no DSC).
        assert_eq!(dp14_uncompressed_req_mbps(1_080_000_000, 8), 25_920);
        assert!(!dp14_needs_dsc(1_080_000_000, 8));
        assert!(dp14_needs_dsc(1_080_042_000, 8));

        // Dell AW3225QF 4K@240Hz: pclk=2,331.750 MHz -> 55,962 Mbps (8bpc) / 69,953 Mbps (10bpc).
        assert_eq!(dp14_uncompressed_req_mbps(2_331_750_000, 8), 55_962);
        assert_eq!(dp14_uncompressed_req_mbps(2_331_750_000, 10), 69_953);
        assert!(dp14_needs_dsc(2_331_750_000, 8));
        assert!(dp14_needs_dsc(2_331_750_000, 10));

        // FEC-adjusted 4-lane HBR3 available bandwidth = 25,142,400,000 bps.
        assert_eq!(dp14_available_bw_bps(810, 4, true), 25_142_400_000);
    }

    #[test]
    fn aw3225qf_4k240_8bpc_auto_matches_stock_pps_byte_for_byte() {
        let gpu = rtx4090_gpu_caps();
        let (dpcd, fec) = aw3225qf_sink_dpcd(6);
        let sink = DpSinkDscCaps::parse_dpcd(&dpcd, fec).unwrap();
        let mode = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 2_331_750_000,
            bpc: 8,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 0,
        };
        let mut plan = DpDscPlan::default();
        plan_dp14_dsc(&gpu, &sink, 0xc77d, &mode, &mut plan).unwrap();

        assert!(plan.dsc_enabled);
        assert_eq!(plan.bpp_x16, 170); // 10.625 bpp -> 24.775 Gbps < 25.142 Gbps FEC budget
        assert_eq!(plan.slice_count, 4);
        assert_eq!(plan.slice_width, 960);
        assert_eq!(plan.slice_height, 2160);
        assert_eq!(plan.slice_count_mask, 0x8);
        assert_eq!(plan.link_bw, DP_LINK_BW_8_10);
        assert_eq!(plan.lane_count, 4);
        assert_eq!(
            plan.watermark,
            DpSstWatermark {
                tu_size: 64,
                watermark: 20,
                hblank_sym: 24,
                vblank_sym: 1208,
            }
        );
        assert_eq!(plan.dsc_ctrl_val, 0x0000_00b1);
        assert_eq!(plan.dsc_pps_ctrl_val, 0x0000_007d);
        assert_eq!(plan.dsc_pps_head_val, 0x007f_1000);

        // Exact 32-dword golden vector from stock ogkm-620.73.04 nvt_dsc_pps.c:
        #[rustfmt::skip]
        let expected_pps: [u32; 32] = [
            0x8d000012, 0x7008aa30, 0x7008000f, 0xfb04c003,
            0x1f038201, 0x52b71100, 0x0f002300, 0x0c000f00,
            0xeb10a011, 0x00200c03, 0x330b0b06, 0x382a1c0e,
            0x69625446, 0x7b797770, 0xc2007e7d, 0x40090001,
            0xfc19be09, 0xf819fa19, 0x781a381a, 0xb62a761a,
            0xb42ab62a, 0x345bf43a, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
        ];
        assert_eq!(plan.pps, expected_pps);
    }

    #[test]
    fn aw3225qf_4k240_10bpc_auto_and_explicit_bpp_match_stock_pps() {
        let gpu = rtx4090_gpu_caps();
        let (dpcd, fec) = aw3225qf_sink_dpcd(6);
        let sink = DpSinkDscCaps::parse_dpcd(&dpcd, fec).unwrap();

        // 10bpc auto (170/16 = 10.625 bpp).
        let mode_auto = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 2_331_750_000,
            bpc: 10,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 0,
        };
        let mut plan = DpDscPlan::default();
        plan_dp14_dsc(&gpu, &sink, 0xc77d, &mode_auto, &mut plan).unwrap();
        assert_eq!(plan.bpp_x16, 170);
        assert_eq!(plan.dsc_ctrl_val, 0x0000_0231); // flatnessDetThresh = 2 << 2 = 8
        #[rustfmt::skip]
        let expected_10b_auto: [u32; 32] = [
            0xad000012, 0x7008aa30, 0x7008000f, 0xfb04c003,
            0x1f038201, 0x52b71100, 0x0f002300, 0x0c000f00,
            0xeb10a011, 0x00201007, 0x330f0f06, 0x382a1c0e,
            0x69625446, 0x7b797770, 0x82017e7d, 0x402a0022,
            0xfc3abe2a, 0xf83afa3a, 0x783b383b, 0xb64b763b,
            0xb44bb64b, 0x347cf463, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
        ];
        assert_eq!(plan.pps, expected_10b_auto);

        // 8bpc forced 8.0 bpp (128/16).
        let mode_8b_8bpp = DscModeConfig {
            bpc: 8,
            override_bpp_x16: 128,
            ..mode_auto
        };
        plan_dp14_dsc(&gpu, &sink, 0xc77d, &mode_8b_8bpp, &mut plan).unwrap();
        assert_eq!(plan.bpp_x16, 128);
        assert_eq!(plan.watermark.watermark, 27);
        assert_eq!(plan.watermark.hblank_sym, 25);
        assert_eq!(plan.watermark.vblank_sym, 1209);
        #[rustfmt::skip]
        let expected_8b_8bpp: [u32; 32] = [
            0x8d000012, 0x70088030, 0x7008000f, 0xc003c003,
            0x58030002, 0x3fe12000, 0x0f000d00, 0x07000f00,
            0xf0100018, 0x00200c03, 0x330b0b06, 0x382a1c0e,
            0x69625446, 0x7b797770, 0x02017e7d, 0x40090001,
            0xfc19be09, 0xf819fa19, 0x781a381a, 0xb62ab622,
            0xf42af62a, 0x74633443, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
        ];
        assert_eq!(plan.pps, expected_8b_8bpp);

        // 10bpc forced 8.0 bpp (128/16).
        let mode_10b_8bpp = DscModeConfig {
            override_bpp_x16: 128,
            ..mode_auto
        };
        plan_dp14_dsc(&gpu, &sink, 0xc77d, &mode_10b_8bpp, &mut plan).unwrap();
        #[rustfmt::skip]
        let expected_10b_8bpp: [u32; 32] = [
            0xad000012, 0x70088030, 0x7008000f, 0xc003c003,
            0x58030002, 0x3fe12000, 0x0f000d00, 0x07000f00,
            0xf0100018, 0x00201007, 0x330f0f06, 0x382a1c0e,
            0x69625446, 0x7b797770, 0x02027e7d, 0x402a0022,
            0xfc3abe2a, 0xf83afa3a, 0x783b383b, 0xb64bb643,
            0xf44bf64b, 0x74843464, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
        ];
        assert_eq!(plan.pps, expected_10b_8bpp);

        // 10bpc forced 10.0 bpp (160/16).
        let mode_10b_10bpp = DscModeConfig {
            override_bpp_x16: 160,
            ..mode_auto
        };
        plan_dp14_dsc(&gpu, &sink, 0xc77d, &mode_10b_10bpp, &mut plan).unwrap();
        assert_eq!(plan.watermark.watermark, 21);
        #[rustfmt::skip]
        let expected_10b_10bpp: [u32; 32] = [
            0xad000012, 0x7008a030, 0x7008000f, 0xb004c003,
            0xe0029a01, 0x49ce1900, 0x0f001200, 0x09000f00,
            0xec100016, 0x00201007, 0x330f0f06, 0x382a1c0e,
            0x69625446, 0x7b797770, 0xc2017e7d, 0x402a0022,
            0xfc3abe2a, 0xf83afa3a, 0x783b383b, 0xb64b763b,
            0xf44bb64b, 0x347cf463, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
        ];
        assert_eq!(plan.pps, expected_10b_10bpp);

        // 10bpc forced 12.0 bpp (192/16) at 2,331.75 MHz exceeds HBR3+FEC -> must reject!
        let mode_10b_12bpp = DscModeConfig {
            override_bpp_x16: 192,
            ..mode_auto
        };
        assert_eq!(
            plan_dp14_dsc(&gpu, &sink, 0xc77d, &mode_10b_12bpp, &mut plan),
            Err(DscError::InvalidBpp)
        );
    }

    #[test]
    fn extra_stock_vectors_4k144_12bpc_dual_8slice_match_byte_for_byte() {
        let gpu = rtx4090_gpu_caps();
        let (dpcd_340, fec) = aw3225qf_sink_dpcd(1); // 340 Mps/slice
        let sink_340 = DpSinkDscCaps::parse_dpcd(&dpcd_340, fec).unwrap();

        // 4K@144Hz 8bpc auto (300/16 = 18.75 bpp)
        let mode_4k144_8b = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 1_330_000_000,
            bpc: 8,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 0,
        };
        let mut plan = DpDscPlan::default();
        plan_dp14_dsc(&gpu, &sink_340, 0xc77d, &mode_4k144_8b, &mut plan).unwrap();
        assert_eq!(plan.bpp_x16, 300);
        assert_eq!(plan.watermark.hblank_sym, 64);
        assert_eq!(plan.watermark.vblank_sym, 2228);
        #[rustfmt::skip]
        let expected_4k144_8b: [u32; 32] = [
            0x8d000012, 0x70082c31, 0x7008000f, 0xca08c003,
            0x4802da00, 0xc37f0a00, 0x0f00a000, 0x13000f00,
            0xf8100008, 0x00200c03, 0x330b0b06, 0x382a1c0e,
            0x69625446, 0x7b797770, 0x0a007e7d, 0x46004800,
            0x82088400, 0xfe08c008, 0x3a11fc10, 0x36193819,
            0x74217621, 0xf431b429, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
        ];
        assert_eq!(plan.pps, expected_4k144_8b);

        // 4K@144Hz 10bpc 12.0 bpp (192/16)
        let mode_4k144_12bpp = DscModeConfig {
            bpc: 10,
            override_bpp_x16: 192,
            ..mode_4k144_8b
        };
        plan_dp14_dsc(&gpu, &sink_340, 0xc77d, &mode_4k144_12bpp, &mut plan).unwrap();
        #[rustfmt::skip]
        let expected_4k144_12bpp: [u32; 32] = [
            0xad000012, 0x7008c030, 0x7008000f, 0xa005c003,
            0x90035501, 0xa57f0a00, 0x0f00a000, 0x13000f00,
            0xf4100008, 0x00201007, 0x330f0f06, 0x382a1c0e,
            0x69625446, 0x7b797770, 0x02017e7d, 0x00228011,
            0xbc327e22, 0xf83aba32, 0x383b383b, 0x764b763b,
            0x744b764b, 0xf473b45b, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
        ];
        assert_eq!(plan.pps, expected_4k144_12bpp);

        // 4K@240Hz 12bpc auto
        let (dpcd_600, _) = aw3225qf_sink_dpcd(6);
        let sink_600 = DpSinkDscCaps::parse_dpcd(&dpcd_600, fec).unwrap();
        let mode_12b = DscModeConfig {
            pclk_hz: 2_331_750_000,
            bpc: 12,
            ..mode_4k144_8b
        };
        plan_dp14_dsc(&gpu, &sink_600, 0xc77d, &mode_12b, &mut plan).unwrap();
        assert_eq!(plan.dsc_ctrl_val, 0x0000_0831); // flatnessDetThresh = 2 << 4 = 32
        #[rustfmt::skip]
        let expected_12b: [u32; 32] = [
            0xcd000012, 0x7008aa30, 0x7008000f, 0xfb04c003,
            0x1f038201, 0x5ea31100, 0x0f002300, 0x0c000f00,
            0x3b11a011, 0x0020140b, 0x33131306, 0x382a1c0e,
            0x69625446, 0x7b797770, 0x82027e7d, 0x40430023,
            0xfc5bbe4b, 0xf85bfa5b, 0x785c385c, 0xb66c765c,
            0xb46cb66c, 0x349df47c, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
        ];
        assert_eq!(plan.pps, expected_12b);

        // Dual mode 8 slices on 340 Mps/slice sink (2Head1OR: 2331/8 = 291 <= 340 Mps).
        let mode_dual = DscModeConfig {
            pclk_hz: 2_331_750_000,
            bpc: 10,
            dual_mode: true,
            ..mode_4k144_8b
        };
        plan_dp14_dsc(&gpu, &sink_340, 0xc77d, &mode_dual, &mut plan).unwrap();
        assert_eq!(plan.slice_count, 8);
        assert_eq!(plan.slice_width, 480);
        assert_eq!(plan.slice_count_mask, 0x80);
        assert_eq!(plan.dsc_ctrl_val, 0x0000_0233); // MODE_DUAL bit 1 set
        #[rustfmt::skip]
        let expected_dual: [u32; 32] = [
            0xad000012, 0x7008aa30, 0x7008000f, 0x7e02e001,
            0x3d028201, 0xea7e1100, 0x0f001100, 0x18000f00,
            0xeb10a011, 0x00201007, 0x330f0f06, 0x382a1c0e,
            0x69625446, 0x7b797770, 0x82017e7d, 0x402a0022,
            0xfc3abe2a, 0xf83afa3a, 0x783b383b, 0xb64b763b,
            0xb44bb64b, 0x347cf463, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
            0x00000000, 0x00000000, 0x00000000, 0x00000000,
        ];
        assert_eq!(plan.pps, expected_dual);
    }

    #[test]
    fn evo3_vs_blackwell_dsc_control_and_rm_encoders() {
        // C77D (Ada) vs C97D (Blackwell) PPS_CONTROL location/size shift:
        assert_eq!(encode_head_dsc_pps_control(0xc77d, true), 0x0000_007d);
        assert_eq!(encode_head_dsc_pps_control(0xc97d, true), 0x0000_00fb);
        assert_eq!(encode_head_dsc_pps_control(0xc77d, false), 0);
        assert_eq!(encode_head_dsc_control(0xc77d, false, false, 8), 0);
        assert_eq!(encode_head_dsc_control(0xc97d, true, true, 10), 0x0000_0231); // no MODE bit on C97D

        // Increased watermark limits (flag in DP_GET_CAPS +0x16):
        let wm_inc = calc_sst_watermark(
            810,
            4,
            true,
            true,
            2_331_750_000,
            3840,
            4000,
            170,
            true,
            false,
            true,
        )
        .unwrap();
        assert_eq!(wm_inc.watermark, 23);

        // RM control encoders match ctrl0073dp.h byte-for-byte:
        let fec = encode_dp_configure_fec(0, 0x2000, true);
        assert_eq!(idx::u32(&fec, 0x04), 0x2000);
        assert_eq!(fec[0x08], 1);

        let stream = encode_dp_config_stream_sst(0, 1, 2, 1, wm_inc, true, 0, false);
        assert_eq!(idx::u32(&stream, 0x04), 1); // head
        assert_eq!(idx::u32(&stream, 0x08), 2); // sorIndex
        assert_eq!(idx::u32(&stream, 0x0c), 1); // dpLink = DP_B
        assert_eq!(stream[0x10], 1); // bEnableOverride
        assert_eq!(stream[0x11], 0); // bMST
        assert_eq!(idx::u32(&stream, 0x18), 24); // hBlankSym
        assert_eq!(idx::u32(&stream, 0x1c), 1208); // vBlankSym
        assert_eq!(stream[0x44], 1); // SST.bEnhancedFraming
        assert_eq!(idx::u32(&stream, 0x48), 64); // SST.tuSize
        assert_eq!(idx::u32(&stream, 0x4c), 23); // SST.waterMark

        // AUXCH native read (0x09) and write (0x08), 0-based size:
        let rd = encode_dp_auxch_native(0, 0x2000, DPCD_DSC_CAPS_BASE, &[], 16, false).unwrap();
        assert_eq!(idx::u32(&rd, 0x0c), 0x09);
        assert_eq!(idx::u32(&rd, 0x10), 0x60);
        assert_eq!(idx::u32(&rd, 0x24), 15); // 16 - 1
        let wr = encode_dp_auxch_native(0, 0x2000, DPCD_DSC_ENABLE, &[0x01], 1, true).unwrap();
        assert_eq!(idx::u32(&wr, 0x0c), 0x08);
        assert_eq!(idx::u32(&wr, 0x10), 0x160);
        assert_eq!(wr[0x14], 0x01);
        assert_eq!(idx::u32(&wr, 0x24), 0); // 1 - 1
    }

    #[test]
    fn rejects_missing_fec_or_volta_core() {
        let gpu = rtx4090_gpu_caps();
        let (dpcd, _) = aw3225qf_sink_dpcd(6);
        let sink_no_fec = DpSinkDscCaps::parse_dpcd(&dpcd, 0x00).unwrap();
        let mode = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 2_331_750_000,
            bpc: 8,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 0,
        };
        let mut plan = DpDscPlan::default();
        assert_eq!(
            plan_dp14_dsc(&gpu, &sink_no_fec, 0xc77d, &mode, &mut plan),
            Err(DscError::FecUnsupported)
        );
        let sink_ok = DpSinkDscCaps::parse_dpcd(&dpcd, 0x01).unwrap();
        assert_eq!(
            plan_dp14_dsc(&gpu, &sink_ok, 0xc37d, &mode, &mut plan),
            Err(DscError::UnsupportedByGpu)
        );
    }

    #[test]
    fn ycbcr444_8bpc_dsc11_rc_params_no_underflow() {
        let gpu = rtx4090_gpu_caps();
        let (mut dpcd, fec) = aw3225qf_sink_dpcd(6);
        dpcd[0x1] = 0x11; // DSC 1.1 (major=1, minor=1)
        dpcd[0xa] = 0x03; // RGB + YCbCr 4:4:4
        let sink = DpSinkDscCaps::parse_dpcd(&dpcd, fec).unwrap();
        assert_eq!(sink.version_minor, 1);

        let mode = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 1_269_000_000,
            bpc: 8,
            convert_rgb: false, // YCbCr 4:4:4 + DSC 1.1 -> qp_mod = 0*2 - 1 = -1
            dual_mode: false,
            override_bpp_x16: 128, // 8.0 bpp
            forced_slice_count: 0,
        };
        let mut plan = DpDscPlan::default();
        plan_dp14_dsc(&gpu, &sink, 0xc77d, &mode, &mut plan).unwrap();
        // Verify exact stock nvt_dsc_pps.c:804-809 values:
        // flatness_min_qp=2 (PPS byte 36), flatness_max_qp=11 (byte 37),
        // rc_quant_incr_limit0=10 (byte 41), rc_quant_incr_limit1=10 (byte 42).
        assert_eq!(get_pps_byte(&plan.pps, 0), 0x11);
        assert_eq!(get_pps_byte(&plan.pps, 36), 2);
        assert_eq!(get_pps_byte(&plan.pps, 37), 11);
        assert_eq!(get_pps_byte(&plan.pps, 41), 10);
        assert_eq!(get_pps_byte(&plan.pps, 42), 10);
    }

    #[test]
    fn rejects_invalid_rate_10m_and_overflowing_pclk_hz() {
        let gpu = rtx4090_gpu_caps();
        let (dpcd, fec) = aw3225qf_sink_dpcd(6);
        let sink = DpSinkDscCaps::parse_dpcd(&dpcd, fec).unwrap();

        // Arbitrary rate_10m values must return InvalidParameter rather than overflowing.
        for bad_rate in [0u64, 100, 1000, u64::MAX] {
            assert_eq!(
                calc_sst_watermark(
                    bad_rate,
                    4,
                    true,
                    true,
                    2_331_750_000,
                    3840,
                    4000,
                    170,
                    true,
                    false,
                    false,
                ),
                Err(DscError::InvalidParameter)
            );
            let _ = dp14_available_bw_bps(bad_rate, 4, true);
        }

        // pclk_hz whose MHz exceeds u32::MAX must return InvalidParameter (never truncate to 0).
        let huge_pclk = (u32::MAX as u64 + 1) * 1_000_000;
        let bad_mode = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: huge_pclk,
            bpc: 8,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 0,
        };
        let mut pps = [0u32; DSC_PPS_DWORDS];
        assert_eq!(
            generate_pps_with_slice_mask(
                &gpu,
                &sink,
                &bad_mode,
                810,
                4,
                dp14_available_bw_bps(810, 4, true),
                &mut pps,
            ),
            Err(DscError::InvalidParameter)
        );
        let bad_mode_forced = DscModeConfig {
            forced_slice_count: 4,
            pclk_hz: u64::MAX,
            ..bad_mode
        };
        assert_eq!(
            generate_pps_with_slice_mask(
                &gpu,
                &sink,
                &bad_mode_forced,
                810,
                4,
                dp14_available_bw_bps(810, 4, true),
                &mut pps,
            ),
            Err(DscError::InvalidParameter)
        );
        assert_eq!(
            generate_pps_with_slice_mask(&gpu, &sink, &bad_mode, 999, 4, 1_000_000_000, &mut pps),
            Err(DscError::InvalidParameter)
        );
    }

    #[test]
    fn sst_watermark_validates_minimum_against_line_capacity() {
        // 4L HBR3, FEC, DSC, EF, 100 MHz, hactive=64, htotal=160, 8 bpp (128):
        // raw wm=9, wm_min=20, num_symbols_per_line = (64 * 128) / (8 * 4 * 16) = 16 < 20.
        assert_eq!(
            calc_sst_watermark(
                810,
                4,
                true,
                true,
                100_000_000,
                64,
                160,
                128,
                true,
                false,
                false,
            ),
            Err(DscError::WatermarkFailed)
        );
        // Boundary: hactive=80 gives num_symbols_per_line = 20 == wm_min = 20 -> must pass.
        let wm = calc_sst_watermark(
            810,
            4,
            true,
            true,
            100_000_000,
            80,
            200,
            128,
            true,
            false,
            false,
        )
        .unwrap();
        assert_eq!(wm.watermark, 20);
    }

    #[test]
    fn rejects_zero_max_slice_width_without_panic() {
        let gpu = rtx4090_gpu_caps();
        let (dpcd, fec) = aw3225qf_sink_dpcd(6);
        let mut sink = DpSinkDscCaps::parse_dpcd(&dpcd, fec).unwrap();
        sink.max_slice_width = 0;
        assert!(sink.is_valid());

        let mode = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 1_269_000_000,
            bpc: 8,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 0,
        };
        let mut plan = DpDscPlan::default();
        assert_eq!(
            plan_dp14_dsc(&gpu, &sink, 0xc77d, &mode, &mut plan),
            Err(DscError::InvalidSliceWidth)
        );

        // GPU zero line buffer size is also rejected cleanly without panicking.
        let mut bad_gpu = gpu;
        bad_gpu.line_buf_size_kb = 0;
        let good_sink = DpSinkDscCaps::parse_dpcd(&dpcd, fec).unwrap();
        assert_eq!(
            plan_dp14_dsc(&bad_gpu, &good_sink, 0xc77d, &mode, &mut plan),
            Err(DscError::UnsupportedByGpu)
        );
    }

    #[test]
    fn slice_count_mask_does_not_round_gpu_limit_up() {
        assert_eq!(slice_count_mask_up_to(3, true), DSC_SLICES_1 | DSC_SLICES_2);
        assert_eq!(
            slice_count_mask_up_to(4, true),
            DSC_SLICES_1 | DSC_SLICES_2 | DSC_SLICES_4
        );
        assert_eq!(
            slice_count_mask_up_to(5, true),
            DSC_SLICES_1 | DSC_SLICES_2 | DSC_SLICES_4
        );

        let mut gpu_3 = rtx4090_gpu_caps();
        gpu_3.max_num_hzt_slices = 3;
        let (dpcd, fec) = aw3225qf_sink_dpcd(6);
        let sink = DpSinkDscCaps::parse_dpcd(&dpcd, fec).unwrap();

        // Forced 4 slices must be rejected when GPU max_num_hzt_slices == 3.
        let mode_forced4 = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 1_269_000_000,
            bpc: 8,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 4,
        };
        let mut plan = DpDscPlan::default();
        assert_eq!(
            plan_dp14_dsc(&gpu_3, &sink, 0xc77d, &mode_forced4, &mut plan),
            Err(DscError::NoCommonSliceCount)
        );

        // Auto path needing 4 slices (2331 MHz / 600 Mps -> 4 slices) also rejected on max=3.
        let mode_auto4 = DscModeConfig {
            pclk_hz: 2_331_750_000,
            forced_slice_count: 0,
            ..mode_forced4
        };
        assert_eq!(
            plan_dp14_dsc(&gpu_3, &sink, 0xc77d, &mode_auto4, &mut plan),
            Err(DscError::NoCommonSliceCount)
        );

        // GPU with max_num_hzt_slices == 4 still accepts both forced and auto 4 slices.
        let gpu_4 = rtx4090_gpu_caps();
        plan_dp14_dsc(&gpu_4, &sink, 0xc77d, &mode_forced4, &mut plan).unwrap();
        assert_eq!(plan.slice_count, 4);
        plan_dp14_dsc(&gpu_4, &sink, 0xc77d, &mode_auto4, &mut plan).unwrap();
        assert_eq!(plan.slice_count, 4);
    }

    #[test]
    fn plan_dp14_dsc_disarms_previous_plan_on_late_watermark_failure() {
        let gpu = rtx4090_gpu_caps();
        let (dpcd, fec) = aw3225qf_sink_dpcd(6);
        let sink = DpSinkDscCaps::parse_dpcd(&dpcd, fec).unwrap();

        let ok_mode = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 2_331_750_000,
            bpc: 10,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 0,
        };
        let mut plan = DpDscPlan::default();
        plan_dp14_dsc(&gpu, &sink, 0xc77d, &ok_mode, &mut plan).unwrap();
        assert!(plan.dsc_enabled);
        assert_eq!(plan.bpp_x16, 170);

        // 40 MHz at forced 8 bpp (320 Mbps < 25,142/64 Mbps) passes PPS generation,
        // then fails the min active-symbol TU check inside calc_sst_watermark.
        let prev_pps = plan.pps;
        let bad_mode = DscModeConfig {
            pclk_hz: 40_000_000,
            bpc: 8,
            override_bpp_x16: 128,
            ..ok_mode
        };
        assert_eq!(
            plan_dp14_dsc(&gpu, &sink, 0xc77d, &bad_mode, &mut plan),
            Err(DscError::WatermarkFailed)
        );
        assert_ne!(plan.pps, prev_pps);
        assert!(!plan.dsc_enabled);
        assert_eq!(plan.bpp_x16, 0);
        assert_eq!(plan.watermark, DpSstWatermark::default());
    }

    #[test]
    fn plans_with_sink_lane_and_rate_limits() {
        assert_eq!(dp14_uncompressed_max_mbps(DP_LINK_BW_8_10, 4), 25_920);
        assert_eq!(dp14_uncompressed_max_mbps(DP_LINK_BW_5_40, 4), 17_280);
        assert_eq!(dp14_uncompressed_max_mbps(DP_LINK_BW_8_10, 2), 12_960);
        assert_eq!(dp14_uncompressed_max_mbps(DP_LINK_BW_2_70, 4), 8_640);
        assert_eq!(dp14_uncompressed_max_mbps(DP_LINK_BW_1_62, 4), 5_184);

        let gpu = rtx4090_gpu_caps();
        let (dpcd, fec) = aw3225qf_sink_dpcd(6);

        // 2-lane HBR3 sink (DPCD 0x001=0x1e, 0x002=0x82): 4K@60Hz 10bpc (15,998 Mbps > 12,960).
        let sink_2l = DpSinkDscCaps::parse_dpcd(&dpcd, fec)
            .unwrap()
            .with_link_caps(0x1e, 0x82)
            .unwrap();
        assert_eq!(sink_2l.max_lanes, 2);
        assert_eq!(sink_2l.max_link_bw, DP_LINK_BW_8_10);
        let mode_4k60_10b = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 533_250_000,
            bpc: 10,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 0,
        };
        let mut plan = DpDscPlan::default();
        plan_dp14_dsc(&gpu, &sink_2l, 0xc77d, &mode_4k60_10b, &mut plan).unwrap();
        assert!(plan.dsc_enabled);
        assert_eq!(plan.lane_count, 2);
        assert_eq!(plan.link_bw, DP_LINK_BW_8_10);
        assert!(plan.watermark.vblank_sym >= 89);

        // 4-lane HBR2 GPU/sink with 1 GHz 8bpc (24,000 Mbps > 17,280 Mbps 4L HBR2):
        let mut gpu_hbr2 = gpu;
        gpu_hbr2.max_link_rate_enum = 3; // HBR2
        let sink_4l_hbr3 = DpSinkDscCaps::parse_dpcd(&dpcd, fec)
            .unwrap()
            .with_link_caps(0x1e, 0x84)
            .unwrap();
        let mode_1ghz_8b = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 1_000_000_000,
            bpc: 8,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 0,
        };
        plan_dp14_dsc(&gpu_hbr2, &sink_4l_hbr3, 0xc77d, &mode_1ghz_8b, &mut plan).unwrap();
        assert!(plan.dsc_enabled);
        assert_eq!(plan.lane_count, 4);
        assert_eq!(plan.link_bw, DP_LINK_BW_5_40);

        // Invalid sink link caps are rejected.
        assert_eq!(
            DpSinkDscCaps::parse_dpcd(&dpcd, fec)
                .unwrap()
                .with_link_caps(0x00, 0x84),
            Err(DscError::UnsupportedBySink)
        );
        assert_eq!(
            DpSinkDscCaps::parse_dpcd(&dpcd, fec)
                .unwrap()
                .with_link_caps(0x1e, 0x03),
            Err(DscError::UnsupportedBySink)
        );
    }

    #[test]
    fn vm_test_mock_dpcd_60_fixture_accepted_by_rust_parser() {
        // Exact 16-byte fixture mirrored in tests/vm/test_modeset_dp_dsc.py::mock_dpcd_60.
        const VM_FIXTURE_DPCD_60: [u8; 16] = [
            0x01, 0x21, 0x02, 0x03, 0x2b, 0x04, 0x01, 0x00, 0x00, 0x03, 0x0e, 0x06, 0x08, 0x00,
            0x00, 0x00,
        ];
        let gpu = rtx4090_gpu_caps();
        let sink = DpSinkDscCaps::parse_dpcd(&VM_FIXTURE_DPCD_60, 0x01)
            .unwrap()
            .with_link_caps(0x1e, 0x84)
            .unwrap();
        assert!(sink.is_valid());
        assert_eq!(sink.version_major, 1);
        assert_eq!(sink.version_minor, 2);
        assert_eq!(sink.line_buf_bit_depth, 13);
        assert_eq!(sink.color_format_mask, DSC_FMT_RGB | DSC_FMT_YCBCR444);
        assert_eq!(sink.color_depth_mask, DSC_BPC_8 | DSC_BPC_10 | DSC_BPC_12);

        let mode = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 2_331_750_000,
            bpc: 10,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 0,
        };
        let mut plan = DpDscPlan::default();
        plan_dp14_dsc(&gpu, &sink, 0xc77d, &mode, &mut plan).unwrap();
        assert!(plan.dsc_enabled);
        assert_eq!(plan.bpp_x16, 170);
        assert_eq!(plan.slice_count, 4);
    }

    #[test]
    fn sink_max_bpp_respects_bpp_precision_step() {
        // 4L HBR2 GPU with 1 GHz 8bpc mode + sink advertising whole-BPP increment (step=16)
        // and unaligned max_bpp_x16 = 193 (12 + 1/16 bpp) must round down to 192 (12.0 bpp).
        let mut gpu = rtx4090_gpu_caps();
        gpu.max_link_rate_enum = 3; // HBR2
        let (mut dpcd, fec) = aw3225qf_sink_dpcd(6);
        dpcd[0x7] = 193; // max_bpp_x16 = 193/16
        dpcd[0x8] = 0;
        dpcd[0xf] = 4; // whole-BPP step (16/16)
        let sink = DpSinkDscCaps::parse_dpcd(&dpcd, fec)
            .unwrap()
            .with_link_caps(0x14, 0x84)
            .unwrap();
        assert_eq!(sink.bpp_precision_step_x16, 16);
        assert_eq!(sink.max_bpp_x16, 193);

        let mode_1ghz = DscModeConfig {
            active_width: 3840,
            active_height: 2160,
            htotal: 4000,
            pclk_hz: 1_000_000_000,
            bpc: 8,
            convert_rgb: true,
            dual_mode: false,
            override_bpp_x16: 0,
            forced_slice_count: 0,
        };
        let mut plan = DpDscPlan::default();
        plan_dp14_dsc(&gpu, &sink, 0xc77d, &mode_1ghz, &mut plan).unwrap();
        assert_eq!(plan.bpp_x16, 192);
        assert_eq!(plan.bpp_x16 % 16, 0);

        // Already aligned maximum (192 = 12.0 bpp) stays unchanged.
        dpcd[0x7] = 192;
        let sink_aligned = DpSinkDscCaps::parse_dpcd(&dpcd, fec)
            .unwrap()
            .with_link_caps(0x14, 0x84)
            .unwrap();
        plan_dp14_dsc(&gpu, &sink_aligned, 0xc77d, &mode_1ghz, &mut plan).unwrap();
        assert_eq!(plan.bpp_x16, 192);

        // Exact 8 bpp cutoff (MIN_BITS_PER_PIXEL * 16 = 128): 128 passes, 127 rounds to 112 -> InvalidBpp.
        dpcd[0x7] = 128;
        let sink_at_min = DpSinkDscCaps::parse_dpcd(&dpcd, fec)
            .unwrap()
            .with_link_caps(0x14, 0x84)
            .unwrap();
        plan_dp14_dsc(&gpu, &sink_at_min, 0xc77d, &mode_1ghz, &mut plan).unwrap();
        assert_eq!(plan.bpp_x16, 128);

        dpcd[0x7] = 127;
        let sink_below_min = DpSinkDscCaps::parse_dpcd(&dpcd, fec)
            .unwrap()
            .with_link_caps(0x14, 0x84)
            .unwrap();
        assert_eq!(
            plan_dp14_dsc(&gpu, &sink_below_min, 0xc77d, &mode_1ghz, &mut plan),
            Err(DscError::InvalidBpp)
        );
    }

    #[test]
    fn uncompressed_sst_watermark_6_8_10_12_bpc_and_limits() {
        // 27GL850 2560x1440@144Hz 8bpc on 4L HBR2 uncompressed (13,650 <= 17,176 Mbps).
        let wm_1440p = calc_sst_watermark(
            540,
            4,
            false,
            true,
            568_720_000,
            2560,
            2640,
            24,
            false,
            false,
            false,
        )
        .unwrap();
        assert_eq!(wm_1440p.tu_size, 64);
        assert!(wm_1440p.watermark >= DP_CONFIG_WATERMARK_LIMIT);

        // AW3225QF 4K@60Hz 8bpc on 4L HBR2 uncompressed (12,798 <= 17,176 Mbps).
        let wm_4k60 = calc_sst_watermark(
            540,
            4,
            false,
            true,
            533_250_000,
            3840,
            4000,
            24,
            false,
            false,
            false,
        )
        .unwrap();
        assert_eq!(wm_4k60.tu_size, 64);
        assert!(wm_4k60.watermark >= DP_CONFIG_WATERMARK_LIMIT);

        // Low-bandwidth 1080p60 on 4L HBR3: increased_watermark_limits raises floor from 20 -> 22.
        let wm_base = calc_sst_watermark(
            810,
            4,
            false,
            true,
            148_500_000,
            1920,
            2200,
            24,
            false,
            false,
            false,
        )
        .unwrap();
        let wm_inc = calc_sst_watermark(
            810,
            4,
            false,
            true,
            148_500_000,
            1920,
            2200,
            24,
            false,
            false,
            true,
        )
        .unwrap();
        assert_eq!(wm_base.watermark, DP_CONFIG_WATERMARK_LIMIT);
        assert_eq!(wm_inc.watermark, DP_CONFIG_INCREASED_WATERMARK_LIMIT);

        // 6 bpc, 10 bpc, 12 bpc uncompressed modes succeed within link budget.
        for (rate, bpp) in [(162u64, 18u32), (540, 30), (810, 36)] {
            let wm = calc_sst_watermark(
                rate,
                4,
                false,
                true,
                148_500_000,
                1920,
                2200,
                bpp,
                false,
                false,
                false,
            )
            .unwrap();
            assert_eq!(wm.tu_size, 64);
            assert!(wm.watermark >= DP_CONFIG_WATERMARK_LIMIT);
        }

        // 4K@120Hz 8bpc (28,512 Mbps) exceeds 4L HBR3 uncompressed capacity (25,920 Mbps).
        assert_eq!(
            calc_sst_watermark(
                810,
                4,
                false,
                true,
                1_188_000_000,
                3840,
                4000,
                24,
                false,
                false,
                false,
            ),
            Err(DscError::InsufficientBandwidth)
        );

        // Invalid parameters.
        assert_eq!(
            calc_sst_watermark(
                100,
                4,
                false,
                true,
                148_500_000,
                1920,
                2200,
                24,
                false,
                false,
                false
            ),
            Err(DscError::InvalidParameter)
        );
        assert_eq!(
            calc_sst_watermark(
                540,
                3,
                false,
                true,
                148_500_000,
                1920,
                2200,
                24,
                false,
                false,
                false
            ),
            Err(DscError::InvalidParameter)
        );
        assert_eq!(
            calc_sst_watermark(
                540,
                4,
                false,
                true,
                148_500_000,
                60,
                2200,
                24,
                false,
                false,
                false
            ),
            Err(DscError::InvalidParameter)
        );
        assert_eq!(
            calc_sst_watermark(
                540,
                4,
                false,
                true,
                148_500_000,
                1920,
                1920,
                24,
                false,
                false,
                false
            ),
            Err(DscError::InvalidParameter)
        );
    }
}
