//! Byte-exact translation between R620 (`620.73.04`) userspace RM control structs
//! and R580 (`580.178.04` / `580.196.07`) GSP-RM control structs.
//!
//! When `ga10x_gsp=1` (default) boots Turing–Blackwell GPUs on R580 GSP-RM while the host
//! runs `620.x` userspace (`libcuda.so`, `nvidia-smi`), `server::r620_resized_control()`
//! accepts the R620 buffer lengths, but forwarding those buffers verbatim to R580 GSP-RM
//! causes `NV_ERR_INVALID_ARGUMENT` (`0x1f`) because R580 GSP-RM checks `paramsSize`
//! against its own 580 struct sizes.
//!
//! Every struct layout below is derived from the MIT-licensed `open-gpu-kernel-modules`
//! SDK headers at tags `580.178.04` and `620.73.04` (`[A]`), except `0x2081_0108` which
//! only translates the all-zero unlicensed/bare-metal payload verified against both
//! `gpu.rs` and live stock `620.73.04` captures (`[O]`).
//!
//! The same path serves R595 (`595.112.07`) userspace for the three controls whose 595 size
//! differs from both 580 and 620 and that `libcuda.so.595.112.07` sends (`0x2080_012f` 1,664 B,
//! `0x2080_019f` 400 B, `0x2080_3002` 13,864 B: the paramsSize immediates next to each command
//! in libcuda, equal to the 595 `nv-kernel.o_binary` export table) (`[A]`). Their layouts are
//! `offsetof`/`sizeof` of the open-gpu-kernel-modules `595.112.07` SDK headers compiled against
//! the `580.178.04` ones: ECC adds units 36..41 before an unchanged tail, Skyline widens
//! `skylineVgpcSize` from 12 to 32 bytes, NVLink appends `nvlpwIdx` to each 208-byte link record
//! and `enabledNvlpwMask` after the 64 links (link mask size stays 1). `0x2080_0110` is 68 B in
//! both 595 and 620, so the R620 translation already covers it.

use crate::gpu::ga10x_gsp::{copy, zero};
use crate::le::idx::{self, u32 as rd32};
use crate::rmapi::status;

pub const CMD_DISP_SYSTEM_GET_ACTIVE: u32 = 0x0073_010c;
pub const CMD_DISP_DP_GET_CAPS: u32 = 0x0073_1369;
pub const CMD_GPU_GET_INFO_V2: u32 = 0x2080_0102;
pub const CMD_GPU_GET_NAME_STRING: u32 = 0x2080_0110;
pub const CMD_GPU_QUERY_ECC_STATUS: u32 = 0x2080_012f;
pub const CMD_GPU_GET_SKYLINE_INFO: u32 = 0x2080_019f;
pub const CMD_GPU_GET_FABRIC_PROBE_INFO: u32 = 0x2080_01a3;
pub const CMD_GR_GET_GLOBAL_SM_ORDER: u32 = 0x2080_121b;
pub const CMD_FB_GET_REMAPPED_BANKS: u32 = 0x2080_1361;
pub const CMD_NVLINK_GET_STATUS: u32 = 0x2080_3002;
pub const CMD_NVLINK_GET_PLATFORM_INFO: u32 = 0x2080_3083;
pub const CMD_FAN_COOLER_GET_INFO: u32 = 0x2080_852e;
pub const CMD_FAN_COOLER_GET_STATUS: u32 = 0x2080_852f;
pub const CMD_PMGR_PWR_POLICY_GET_INFO: u32 = 0x2080_a618;
pub const CMD_BINARY_API_108: u32 = 0x2081_0108;

pub const SIZE_580_DISP_GET_ACTIVE: usize = 16;
pub const SIZE_620_DISP_GET_ACTIVE: usize = 20;

/// `NV0073_CTRL_CMD_DP_GET_CAPS_PARAMS` (`ctrl0073dp.h:1725-1745`):
/// 580 is 60 B (`+0x00..+0x1f` common prefix, `+0x1f` `bIsDpTunnelingHwBugWarEnabled`,
/// `+0x20..+0x3c` 28-byte `DSC`); 620 is 64 B (inserts `bPollingEnabledForDpMstDetection`
/// at `+0x1f`, shifts `bIsDpTunnelingHwBugWarEnabled` to `+0x20`, adds
/// `bIsInternalDpTunnelingSupported` at `+0x21` + 2 B pad, shifting `DSC` to `+0x24..+0x40`).
pub const SIZE_580_DISP_DP_GET_CAPS: usize = 60;
pub const SIZE_620_DISP_DP_GET_CAPS: usize = 64;
const DP_GET_CAPS_COMMON_PREFIX: usize = 0x1f;
const DP_GET_CAPS_DSC_OFF_580: usize = 0x20;
const DP_GET_CAPS_DSC_OFF_620: usize = 0x24;
const DP_GET_CAPS_DSC_BYTES: usize = 28;

pub const SIZE_580_GPU_GET_INFO_V2: usize = 564;
pub const SIZE_620_GPU_GET_INFO_V2: usize = 588;
pub const GPU_INFO_V2_MAX_580: usize = 70;
pub const GPU_INFO_V2_MAX_620: usize = 73;
/// Highest `NV2080_CTRL_GPU_INFO_INDEX_*` supported by 580.178.04 (`0x00..=0x45`, 70 items).
pub const GPU_INFO_INDEX_MAX_580: u32 = 0x45;
/// Highest `NV2080_CTRL_GPU_INFO_INDEX_*` supported by 620.73.04 (`0x00..=0x48`, 73 items).
/// The three new indices (`0x46` CPU coherent caching, `0x47` GPU coherent caching,
/// `0x48` CXL device) all report `0` (`NO`) on discrete PCIe GPUs running R580 GSP-RM.
pub const GPU_INFO_INDEX_MAX_620: u32 = 0x48;

pub const SIZE_580_GPU_GET_NAME: usize = 132;
pub const SIZE_620_GPU_GET_NAME: usize = 68;

pub const SIZE_580_GPU_ECC_STATUS: usize = 1_464;
pub const SIZE_620_GPU_ECC_STATUS: usize = 1_824;
/// 36 ECC units * 40 bytes = 1,440 bytes in 580; 45 units * 40 bytes = 1,800 bytes in 620.
const ECC_UNITS_BYTES_580: usize = 1_440;
const ECC_UNITS_BYTES_620: usize = 1_800;
const ECC_TAIL_BYTES: usize = 24;
pub const SIZE_595_GPU_ECC_STATUS: usize = 1_664;
/// 41 units * 40 bytes in 595 (`NV2080_CTRL_GPU_ECC_UNIT_COUNT` 0x29).
const ECC_UNITS_BYTES_595: usize = 1_640;

pub const SIZE_580_SKYLINE_INFO: usize = 220;
pub const SIZE_620_SKYLINE_INFO: usize = 688;
const SKYLINE_COUNT: usize = 9;
const SKYLINE_ENTRY_580: usize = 24;
const SKYLINE_ENTRY_620: usize = 76;
pub const SIZE_595_SKYLINE_INFO: usize = 400;
/// `skylineVgpcSize[32]` + 12 bytes (`NV2080_CTRL_GPU_SKYLINE_INFO_MAX_NON_SINGLETON_VGPCS` 32).
const SKYLINE_ENTRY_595: usize = 44;
/// `singletonVgpcMask`, `maxInstances`, `computeSizeFlag` close every skyline entry.
const SKYLINE_ENTRY_TAIL: usize = 12;

pub const SIZE_580_GLOBAL_SM_ORDER: usize = 9_240;
pub const SIZE_620_GLOBAL_SM_ORDER: usize = 10_264;
const SM_ORDER_MAX_COUNT: usize = 512;
const SM_ORDER_ENTRY_580: usize = 18;
const SM_ORDER_ENTRY_620: usize = 20;
const SM_ORDER_TAIL_580: usize = 0x2400;
const SM_ORDER_TAIL_620: usize = 0x2800;
const SM_ORDER_ROUTE_OFFSET_580: usize = 0x2408;
const SM_ORDER_ROUTE_OFFSET_620: usize = 0x2808;
const SM_ORDER_ROUTE_BYTES: usize = 16;

pub const CMD_PMGR_PWR_MONITOR_GET_INFO: u32 = 0x2080_a612;
pub const SIZE_580_PMGR_PWR_MONITOR_INFO: usize = 11_680;
pub const SIZE_620_PMGR_PWR_MONITOR_INFO: usize = 54_352;
const PWR_MONITOR_CH_COUNT_580: usize = 32;
const PWR_MONITOR_CH_ENTRY_580: usize = 316;
const PWR_MONITOR_CH_ENTRY_620: usize = 328;
const PWR_MONITOR_REL_COUNT_580: usize = 32;
const PWR_MONITOR_REL_ENTRY_SIZE: usize = 48;

pub const SIZE_580_FAN_COOLER_INFO: usize = 528;
pub const SIZE_620_FAN_COOLER_INFO: usize = 1_432;
const FAN_COOLER_COUNT: usize = 16;
const FAN_COOLER_INFO_ENTRY_580: usize = 32;
const FAN_COOLER_INFO_ENTRY_620: usize = 88;

pub const SIZE_580_FAN_COOLER_STATUS: usize = 776;
pub const SIZE_620_FAN_COOLER_STATUS: usize = 844;
const FAN_COOLER_STATUS_ENTRY_580: usize = 48;
const FAN_COOLER_STATUS_ENTRY_620: usize = 52;

pub const SIZE_580_PMGR_PWR_POLICY_INFO: usize = 8_620;
pub const SIZE_620_PMGR_PWR_POLICY_INFO: usize = 20_512;
const PWR_POLICY_COUNT_580: usize = 32;
const PWR_POLICY_ENTRY_580: usize = 228;
const PWR_POLICY_ENTRY_620: usize = 260;
const PWR_POLICY_REL_COUNT_580: usize = 32;
const PWR_POLICY_REL_ENTRY_SIZE: usize = 36;

/// `NV2080_CTRL_CMD_GET_GPU_FABRIC_PROBE_INFO_PARAMS`: 56 B in 580, 320 B in 615/620/621.
pub const SIZE_580_GPU_FABRIC_PROBE_INFO: usize = 56;
pub const SIZE_620_GPU_FABRIC_PROBE_INFO: usize = 320;
/// `NV2080_CTRL_FB_GET_REMAPPED_BANKS_PARAMS`: 16 B (`NOT_SUPPORTED`) in 580, 8,208 B in 620.
pub const SIZE_620_FB_REMAPPED_BANKS: usize = 8_208;
/// `NV2080_CTRL_NVLINK_GET_PLATFORM_INFO_PARAMS` (`ctrl2080nvlink.h:3239-3249` vs `2754-2765`):
/// identical first 39 bytes (`ibGuid`..`lanesPerLink`/`linksPerSpigot`), +1 trailing `NvU8 flags`.
pub const SIZE_580_NVLINK_PLATFORM_INFO: usize = 39;
pub const SIZE_620_NVLINK_PLATFORM_INFO: usize = 40;

/// Returns `true` when an R595/R620 userspace caller passes an oversized control
/// parameter block that has no R580 translation and would otherwise fail with `0x1f`.
pub fn is_unsupported_r620_control_on_580(cmd: u32, caller_size: usize) -> bool {
    cmd == CMD_FB_GET_REMAPPED_BANKS && caller_size == SIZE_620_FB_REMAPPED_BANKS
}

pub const SIZE_580_NVLINK_STATUS: usize = 13_344;
pub const SIZE_620_NVLINK_STATUS: usize = 27_704;
const NVLINK_MAX_580: usize = 64;
const NVLINK_LINK_INFO_580: usize = 208;
const NVLINK_LINK_INFO_620: usize = 216;
const NVLINK_LINKS_OFFSET_580: usize = 32;
const NVLINK_LINKS_OFFSET_620: usize = 40;
pub const SIZE_595_NVLINK_STATUS: usize = 13_864;
/// The 580 record plus a trailing `nvlpwIdx`; links still start at +32 (mask size 1).
const NVLINK_LINK_INFO_595: usize = 216;

pub const SIZE_580_BINAPI_108: usize = 992;
pub const SIZE_620_BINAPI_108: usize = 1_376;

// `NV_CHANNEL_ALLOC_PARAMS` (`NV_CHANNEL_ALLOC_PARAMS_MESSAGE_ID` `0x906f`, shared by every
// channel class), from `src/common/sdk/nvidia/inc/alloc/alloc_channel.h` (`[A]`).
pub const SIZE_580_CHANNEL_ALLOC: usize = 368;
pub const SIZE_620_CHANNEL_ALLOC: usize = 376;
/// `hVASpace` — “pointer-based VASpace” in both; R620 added `hHandleVASpace` beside it.
const CHANNEL_VASPACE: usize = 0x1c;
const CHANNEL_620_HANDLE_VASPACE: usize = 0x20;
/// `hUserdMemory[NV_MAX_SUBDEVICES]` (`NV_MAX_SUBDEVICES` is 8 in both): +0x20 in R580, +0x24 in R620.
const CHANNEL_580_USERD_HANDLES: usize = 0x20;
const CHANNEL_620_USERD_HANDLES: usize = 0x24;
/// `userdOffset[NV_MAX_SUBDEVICES]` (8-aligned): +0x40 in R580, +0x48 in R620.
const CHANNEL_580_USERD_OFFSETS: usize = 0x40;
const CHANNEL_620_USERD_OFFSETS: usize = 0x48;
const CHANNEL_USERD_OFFSETS_BYTES: usize = 64;
/// `engineType` onward: +0x80 in R580, +0x88 in R620 (everything through `tpcConfigID`).
const CHANNEL_580_TAIL: usize = 0x80;
const CHANNEL_620_TAIL: usize = 0x88;
/// `tpcConfigID` ends at +0x174 in R620; the 4 bytes of struct tail padding that follow it are not
/// data, and R580 has no such field after its own `tpcConfigID` at +0x168.
const CHANNEL_620_TAIL_END: usize = SIZE_620_CHANNEL_ALLOC - 4;
/// `cid`: +0x84 in R580, +0x8c in R620 (the one field the kernel writes back).
pub const CHANNEL_580_CID: usize = 0x84;
pub const CHANNEL_620_CID: usize = 0x8c;

/// `true` when `class` is one of the GPFIFO channel classes in `resources` whose parameter
/// block is `NV_CHANNEL_ALLOC_PARAMS` (368 bytes in R580, 376 bytes in R620).
pub const fn is_channel_alloc_class(class: u32) -> bool {
    matches!(
        class,
        0x906f
            | 0xa06f
            | 0xa16f
            | 0xb06f
            | 0xc06f
            | 0xc36f
            | 0xc46f
            | 0xc56f
            | 0xc86f
            | 0xc96f
            | 0xca6f
    )
}

/// Copies the `cid` allocated by R580 GSP-RM (`+0x84`) back into the caller's R620
/// `NV_CHANNEL_ALLOC_PARAMS` buffer (`+0x8c`), leaving all other R620 fields intact.
#[inline(never)]
pub fn channel_alloc_580_cid_to_r620(v580_reply: &[u8], r620_out: &mut [u8]) -> Result<(), u32> {
    if v580_reply.len() < CHANNEL_580_CID + 4 || r620_out.len() < CHANNEL_620_CID + 4 {
        return Err(status::INVALID_ARGUMENT.0);
    }
    wr32(
        r620_out,
        CHANNEL_620_CID,
        idx::u32(v580_reply, CHANNEL_580_CID),
    );
    Ok(())
}

/// Translates an R620 (`620.73.04`) `NV_CHANNEL_ALLOC_PARAMS` (376 bytes) into the R580 layout the
/// whole kernel-side channel path (`gsp_route::channel`, `ga10x_objects::channel_alloc`) reads.
///
/// R620 inserted `NvHandle hHandleVASpace` directly after `hVASpace`, which shifts `hUserdMemory[]`
/// by 4 bytes and every later field (`userdOffset[]`, `engineType`, `cid`, `hObjectEccError`, the
/// four `NV_MEMORY_DESC_PARAMS` and the CC fields) by 8. Without this, an R620 caller's USERD handle
/// at +0x24 is read from +0x20 and the channel allocation is refused with `NV_ERR_INVALID_ARGUMENT`.
#[inline(never)]
pub fn channel_alloc_r620_to_580(r620_in: &[u8], v580_out: &mut [u8]) -> Result<(), u32> {
    // R620's own struct tail (`tpcConfigID` at +0x170) is not a field R580 has, so a truncated
    // 0x170-byte source still carries everything that translates.
    if r620_in.len() < CHANNEL_620_TAIL
        || r620_in.len() < CHANNEL_620_USERD_OFFSETS + CHANNEL_USERD_OFFSETS_BYTES
        || v580_out.len() < SIZE_580_CHANNEL_ALLOC
    {
        return Err(status::INVALID_ARGUMENT.0);
    }
    zero(&mut v580_out[..SIZE_580_CHANNEL_ALLOC]);
    // hObjectError .. hVASpace (+0x00..=+0x1f) keep their offsets.
    copy(
        &mut v580_out[..CHANNEL_580_USERD_HANDLES],
        &r620_in[..CHANNEL_580_USERD_HANDLES],
    );
    // R580 has one VA space field and R620 two: a caller that named only the handle-based one keeps
    // its VA space instead of being given the kernel-side one.
    if idx::u32(v580_out, CHANNEL_VASPACE) == 0 {
        let handle = idx::u32(r620_in, CHANNEL_620_HANDLE_VASPACE);
        if handle != 0 {
            wr32(v580_out, CHANNEL_VASPACE, handle);
        }
    }
    copy(
        &mut v580_out[CHANNEL_580_USERD_HANDLES..CHANNEL_580_USERD_OFFSETS],
        &r620_in[CHANNEL_620_USERD_HANDLES..CHANNEL_620_USERD_OFFSETS],
    );
    copy(
        &mut v580_out
            [CHANNEL_580_USERD_OFFSETS..CHANNEL_580_USERD_OFFSETS + CHANNEL_USERD_OFFSETS_BYTES],
        &r620_in
            [CHANNEL_620_USERD_OFFSETS..CHANNEL_620_USERD_OFFSETS + CHANNEL_USERD_OFFSETS_BYTES],
    );
    let tail_end = CHANNEL_620_TAIL_END.min(r620_in.len());
    copy(
        &mut v580_out[CHANNEL_580_TAIL..CHANNEL_580_TAIL + (tail_end - CHANNEL_620_TAIL)],
        &r620_in[CHANNEL_620_TAIL..tail_end],
    );
    Ok(())
}

pub const GR_INFO_MAX_580: usize = 58;
pub const GR_INFO_MAX_620: usize = 63;
/// Highest `NV0080_CTRL_GR_INFO_INDEX_*` supported by 580.178.04 (`0x00..=0x39`, 58 items).
pub const GR_INFO_INDEX_MAX_580: u32 = 0x39;
/// Highest `NV0080_CTRL_GR_INFO_INDEX_*` supported by 620.73.04 (`0x00..=0x3e`, 63 items).
/// Indices `0x3a..=0x3e` (`LITTER_NUM_CPC_PER_GPC`, `LITTER_HSHUB_*`, `RESERVED1`) report `0`
/// on discrete GPUs running R580 GSP-RM.
pub const GR_INFO_INDEX_MAX_620: u32 = 0x3e;
pub const SIZE_580_GR_INFO_V2: usize = 488;

/// Returns the R580 parameter buffer size when `(cmd, r620_len)` is a supported R620-sized
/// control that must be translated before forwarding to R580 GSP-RM.
pub const fn target_580_size(cmd: u32, params_len: usize) -> Option<usize> {
    match (cmd, params_len) {
        (CMD_DISP_SYSTEM_GET_ACTIVE, SIZE_620_DISP_GET_ACTIVE) => Some(SIZE_580_DISP_GET_ACTIVE),
        (CMD_DISP_DP_GET_CAPS, SIZE_620_DISP_DP_GET_CAPS) => Some(SIZE_580_DISP_DP_GET_CAPS),
        (CMD_GPU_GET_INFO_V2, SIZE_620_GPU_GET_INFO_V2) => Some(SIZE_580_GPU_GET_INFO_V2),
        (CMD_GPU_GET_NAME_STRING, SIZE_620_GPU_GET_NAME) => Some(SIZE_580_GPU_GET_NAME),
        (CMD_GPU_QUERY_ECC_STATUS, SIZE_620_GPU_ECC_STATUS | SIZE_595_GPU_ECC_STATUS) => {
            Some(SIZE_580_GPU_ECC_STATUS)
        }
        (CMD_GPU_GET_SKYLINE_INFO, SIZE_620_SKYLINE_INFO | SIZE_595_SKYLINE_INFO) => {
            Some(SIZE_580_SKYLINE_INFO)
        }
        (CMD_GR_GET_GLOBAL_SM_ORDER, SIZE_620_GLOBAL_SM_ORDER) => Some(SIZE_580_GLOBAL_SM_ORDER),
        (CMD_NVLINK_GET_STATUS, SIZE_620_NVLINK_STATUS | SIZE_595_NVLINK_STATUS) => {
            Some(SIZE_580_NVLINK_STATUS)
        }
        (CMD_NVLINK_GET_PLATFORM_INFO, SIZE_620_NVLINK_PLATFORM_INFO) => {
            Some(SIZE_580_NVLINK_PLATFORM_INFO)
        }
        (CMD_FAN_COOLER_GET_INFO, SIZE_620_FAN_COOLER_INFO) => Some(SIZE_580_FAN_COOLER_INFO),
        (CMD_FAN_COOLER_GET_STATUS, SIZE_620_FAN_COOLER_STATUS) => Some(SIZE_580_FAN_COOLER_STATUS),
        (CMD_PMGR_PWR_MONITOR_GET_INFO, SIZE_620_PMGR_PWR_MONITOR_INFO) => {
            Some(SIZE_580_PMGR_PWR_MONITOR_INFO)
        }
        (CMD_PMGR_PWR_POLICY_GET_INFO, SIZE_620_PMGR_PWR_POLICY_INFO) => {
            Some(SIZE_580_PMGR_PWR_POLICY_INFO)
        }
        (CMD_BINARY_API_108, SIZE_620_BINAPI_108) => Some(SIZE_580_BINAPI_108),
        _ => None,
    }
}

use crate::le::idx::put_u32_opaque as wr32;

/// Bytes of the ECC unit array for a 620 or 595 `0x2080_012f` buffer of `len` bytes.
const fn ecc_units_bytes(len: usize) -> Option<usize> {
    match len {
        SIZE_620_GPU_ECC_STATUS => Some(ECC_UNITS_BYTES_620),
        SIZE_595_GPU_ECC_STATUS => Some(ECC_UNITS_BYTES_595),
        _ => None,
    }
}

/// Skyline entry size for a 620 or 595 `0x2080_019f` buffer of `len` bytes.
const fn skyline_entry(len: usize) -> Option<usize> {
    match len {
        SIZE_620_SKYLINE_INFO => Some(SKYLINE_ENTRY_620),
        SIZE_595_SKYLINE_INFO => Some(SKYLINE_ENTRY_595),
        _ => None,
    }
}

#[inline(never)]
fn all_zero(buf: &[u8]) -> bool {
    for &b in buf {
        if b != 0 {
            return false;
        }
    }
    true
}

/// Encodes a single-RPC R620 request into an R580 request buffer (already zeroed or will
/// be zeroed here). Returns `Err(rm_status)` when the request cannot be safely mapped.
///
/// Note: `0x2080_0102` (`GPU_GET_INFO_V2`) is handled via [`gpu_info_v2_plan`] because a
/// 71–73 entry R620 request can require two 580 RPCs.
#[inline(never)]
pub fn encode_single_req(cmd: u32, r620_in: &[u8], v580_out: &mut [u8]) -> Result<(), u32> {
    zero(v580_out);
    match cmd {
        CMD_DISP_SYSTEM_GET_ACTIVE
            if r620_in.len() == SIZE_620_DISP_GET_ACTIVE
                && v580_out.len() == SIZE_580_DISP_GET_ACTIVE =>
        {
            copy(v580_out, &r620_in[..SIZE_580_DISP_GET_ACTIVE]);
            Ok(())
        }
        CMD_DISP_DP_GET_CAPS
            if r620_in.len() == SIZE_620_DISP_DP_GET_CAPS
                && v580_out.len() == SIZE_580_DISP_DP_GET_CAPS =>
        {
            // Input fields `subDeviceInstance` (+0x00) and `sorIndex` (+0x04) keep their offsets.
            copy(&mut v580_out[..8], &r620_in[..8]);
            Ok(())
        }
        CMD_GPU_GET_NAME_STRING
            if r620_in.len() == SIZE_620_GPU_GET_NAME
                && v580_out.len() == SIZE_580_GPU_GET_NAME =>
        {
            // R620 `subdeviceCtrlCmdGpuGetNameString_IMPL` removed Unicode and always fills
            // ASCII; keep `gpuNameStringFlags = 0` (`ASCII`) in the 580 request.
            Ok(())
        }
        CMD_GPU_QUERY_ECC_STATUS if v580_out.len() == SIZE_580_GPU_ECC_STATUS => {
            let Some(units) = ecc_units_bytes(r620_in.len()) else {
                return Err(status::INVALID_ARGUMENT.0);
            };
            // Preserve tail fields (`bFatalPoisonError`, `uncorrectableError`, `flags`,
            // `grRouteInfo`: 24 bytes at +1800 in 620 / +1640 in 595 -> +1440 in 580).
            copy(
                &mut v580_out[ECC_UNITS_BYTES_580..ECC_UNITS_BYTES_580 + ECC_TAIL_BYTES],
                &r620_in[units..units + ECC_TAIL_BYTES],
            );
            Ok(())
        }
        CMD_GPU_GET_SKYLINE_INFO
            if skyline_entry(r620_in.len()).is_some()
                && v580_out.len() == SIZE_580_SKYLINE_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_GR_GET_GLOBAL_SM_ORDER
            if r620_in.len() == SIZE_620_GLOBAL_SM_ORDER
                && v580_out.len() == SIZE_580_GLOBAL_SM_ORDER =>
        {
            // Preserve input `grRouteInfo` (16 bytes at 0x2808 in 620 -> 0x2408 in 580).
            copy(
                &mut v580_out
                    [SM_ORDER_ROUTE_OFFSET_580..SM_ORDER_ROUTE_OFFSET_580 + SM_ORDER_ROUTE_BYTES],
                &r620_in
                    [SM_ORDER_ROUTE_OFFSET_620..SM_ORDER_ROUTE_OFFSET_620 + SM_ORDER_ROUTE_BYTES],
            );
            Ok(())
        }
        CMD_NVLINK_GET_STATUS
            if r620_in.len() == SIZE_620_NVLINK_STATUS
                && v580_out.len() == SIZE_580_NVLINK_STATUS =>
        {
            // Input field `bSublinkStateInst` is at +32 in 620, +24 in 580.
            v580_out[24] = core::hint::black_box(r620_in[32]);
            Ok(())
        }
        CMD_NVLINK_GET_STATUS
            if r620_in.len() == SIZE_595_NVLINK_STATUS
                && v580_out.len() == SIZE_580_NVLINK_STATUS =>
        {
            // `bSublinkStateInst` is at +24 in both.
            v580_out[24] = core::hint::black_box(r620_in[24]);
            Ok(())
        }
        CMD_FAN_COOLER_GET_INFO
            if r620_in.len() == SIZE_620_FAN_COOLER_INFO
                && v580_out.len() == SIZE_580_FAN_COOLER_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_FAN_COOLER_GET_STATUS
            if r620_in.len() == SIZE_620_FAN_COOLER_STATUS
                && v580_out.len() == SIZE_580_FAN_COOLER_STATUS =>
        {
            // Preserve caller `objMask` (+4..+8).
            copy(&mut v580_out[4..8], &r620_in[4..8]);
            Ok(())
        }
        CMD_PMGR_PWR_MONITOR_GET_INFO
            if r620_in.len() == SIZE_620_PMGR_PWR_MONITOR_INFO
                && v580_out.len() == SIZE_580_PMGR_PWR_MONITOR_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_INFO
            if r620_in.len() == SIZE_620_PMGR_PWR_POLICY_INFO
                && v580_out.len() == SIZE_580_PMGR_PWR_POLICY_INFO =>
        {
            // Output-only control.
            Ok(())
        }
        CMD_NVLINK_GET_PLATFORM_INFO
            if r620_in.len() == SIZE_620_NVLINK_PLATFORM_INFO
                && v580_out.len() == SIZE_580_NVLINK_PLATFORM_INFO =>
        {
            copy(v580_out, &r620_in[..SIZE_580_NVLINK_PLATFORM_INFO]);
            Ok(())
        }
        CMD_BINARY_API_108
            if r620_in.len() == SIZE_620_BINAPI_108 && v580_out.len() == SIZE_580_BINAPI_108 =>
        {
            if !all_zero(r620_in) {
                return Err(status::NOT_SUPPORTED.0);
            }
            Ok(())
        }
        _ => Err(status::INVALID_ARGUMENT.0),
    }
}

/// Decodes a successful R580 GSP-RM reply back into the caller's R620 buffer.
#[inline(never)]
pub fn decode_single_reply(cmd: u32, v580_in: &[u8], r620_out: &mut [u8]) -> Result<(), u32> {
    match cmd {
        CMD_DISP_SYSTEM_GET_ACTIVE
            if v580_in.len() == SIZE_580_DISP_GET_ACTIVE
                && r620_out.len() == SIZE_620_DISP_GET_ACTIVE =>
        {
            copy(&mut r620_out[..SIZE_580_DISP_GET_ACTIVE], v580_in);
            // Trailing `staleSorIndex` (+16..+20) does not exist in 580; clear it.
            zero(&mut r620_out[SIZE_580_DISP_GET_ACTIVE..SIZE_620_DISP_GET_ACTIVE]);
            Ok(())
        }
        CMD_DISP_DP_GET_CAPS
            if v580_in.len() == SIZE_580_DISP_DP_GET_CAPS
                && r620_out.len() == SIZE_620_DISP_DP_GET_CAPS =>
        {
            zero(r620_out);
            copy(
                &mut r620_out[..DP_GET_CAPS_COMMON_PREFIX],
                &v580_in[..DP_GET_CAPS_COMMON_PREFIX],
            );
            // +0x1f (`bPollingEnabledForDpMstDetection`) and +0x21..+0x23
            // (`bIsInternalDpTunnelingSupported` + 2 B pad) are new in 620 and stay zeroed.
            // `bIsDpTunnelingHwBugWarEnabled` shifts from +0x1f (580) to +0x20 (620).
            copy(&mut r620_out[0x20..0x21], &v580_in[0x1f..0x20]);
            copy(
                &mut r620_out
                    [DP_GET_CAPS_DSC_OFF_620..DP_GET_CAPS_DSC_OFF_620 + DP_GET_CAPS_DSC_BYTES],
                &v580_in[DP_GET_CAPS_DSC_OFF_580..DP_GET_CAPS_DSC_OFF_580 + DP_GET_CAPS_DSC_BYTES],
            );
            Ok(())
        }
        CMD_NVLINK_GET_PLATFORM_INFO
            if v580_in.len() == SIZE_580_NVLINK_PLATFORM_INFO
                && r620_out.len() == SIZE_620_NVLINK_PLATFORM_INFO =>
        {
            copy(&mut r620_out[..SIZE_580_NVLINK_PLATFORM_INFO], v580_in);
            // Trailing `flags` byte (+39) was added in R620; clear it.
            zero(&mut r620_out[SIZE_580_NVLINK_PLATFORM_INFO..SIZE_620_NVLINK_PLATFORM_INFO]);
            Ok(())
        }
        CMD_GPU_GET_NAME_STRING
            if v580_in.len() == SIZE_580_GPU_GET_NAME
                && r620_out.len() == SIZE_620_GPU_GET_NAME =>
        {
            // Keep caller's `gpuNameStringFlags` at +0..+4; copy 64-byte ASCII name.
            copy(&mut r620_out[4..SIZE_620_GPU_GET_NAME], &v580_in[4..68]);
            Ok(())
        }
        CMD_GPU_QUERY_ECC_STATUS if v580_in.len() == SIZE_580_GPU_ECC_STATUS => {
            let Some(units) = ecc_units_bytes(r620_out.len()) else {
                return Err(status::INVALID_ARGUMENT.0);
            };
            zero(r620_out);
            // Copy 36 ECC unit entries (the newer units stay zeroed), then the 24-byte tail.
            copy(
                &mut r620_out[..ECC_UNITS_BYTES_580],
                &v580_in[..ECC_UNITS_BYTES_580],
            );
            copy(
                &mut r620_out[units..units + ECC_TAIL_BYTES],
                &v580_in[ECC_UNITS_BYTES_580..ECC_UNITS_BYTES_580 + ECC_TAIL_BYTES],
            );
            Ok(())
        }
        CMD_GPU_GET_SKYLINE_INFO if v580_in.len() == SIZE_580_SKYLINE_INFO => {
            let Some(entry) = skyline_entry(r620_out.len()) else {
                return Err(status::INVALID_ARGUMENT.0);
            };
            let vgpcs = entry - SKYLINE_ENTRY_TAIL;
            zero(r620_out);
            let mut i = 0usize;
            while i < SKYLINE_COUNT {
                let s = i * SKYLINE_ENTRY_580;
                let d = i * entry;
                // skylineVgpcSize[0..12] (the wider entries' indices 12.. remain 0).
                copy(&mut r620_out[d..d + 12], &v580_in[s..s + 12]);
                // singletonVgpcMask, maxInstances, computeSizeFlag (12 bytes).
                copy(
                    &mut r620_out[d + vgpcs..d + entry],
                    &v580_in[s + 12..s + 24],
                );
                i += 1;
            }
            // validEntries at +216 in 580 -> +684 in 620 / +396 in 595.
            let valid = SKYLINE_COUNT * entry;
            copy(&mut r620_out[valid..valid + 4], &v580_in[216..220]);
            Ok(())
        }
        CMD_GR_GET_GLOBAL_SM_ORDER
            if v580_in.len() == SIZE_580_GLOBAL_SM_ORDER
                && r620_out.len() == SIZE_620_GLOBAL_SM_ORDER =>
        {
            zero(r620_out);
            let mut i = 0usize;
            while i < SM_ORDER_MAX_COUNT {
                let s = i * SM_ORDER_ENTRY_580;
                let d = i * SM_ORDER_ENTRY_620;
                // gpcId, localTpcId, localSmId, globalTpcId, virtualGpcId (5 * u16 = 10 B).
                copy(&mut r620_out[d..d + 10], &v580_in[s..s + 10]);
                // virtualDpcId (+10..+12) stays 0 (added in R620).
                // migratableTpcId, ugpuId, physicalCpcId, virtualTpcId (4 * u16 = 8 B).
                copy(&mut r620_out[d + 12..d + 20], &v580_in[s + 10..s + 18]);
                i += 1;
            }
            // numSm, numTpc (4 bytes) + grRouteInfo (16 bytes).
            copy(
                &mut r620_out[SM_ORDER_TAIL_620..SM_ORDER_TAIL_620 + 4],
                &v580_in[SM_ORDER_TAIL_580..SM_ORDER_TAIL_580 + 4],
            );
            copy(
                &mut r620_out
                    [SM_ORDER_ROUTE_OFFSET_620..SM_ORDER_ROUTE_OFFSET_620 + SM_ORDER_ROUTE_BYTES],
                &v580_in
                    [SM_ORDER_ROUTE_OFFSET_580..SM_ORDER_ROUTE_OFFSET_580 + SM_ORDER_ROUTE_BYTES],
            );
            Ok(())
        }
        CMD_NVLINK_GET_STATUS
            if v580_in.len() == SIZE_580_NVLINK_STATUS
                && r620_out.len() == SIZE_620_NVLINK_STATUS =>
        {
            zero(r620_out);
            // enabledLinkMask (+0..+4).
            copy(&mut r620_out[0..4], &v580_in[0..4]);
            // enabledLinks.lenMasks (+8): 620 MAX_MASK_SIZE is 2 (vs 1 in 580).
            if v580_in[8] != 0 {
                r620_out[8] = core::hint::black_box(2);
            }
            // enabledLinks.masks[0] (+16..+24); masks[1] (+24..+32) stays 0.
            copy(&mut r620_out[16..24], &v580_in[16..24]);
            // bSublinkStateInst (+24 -> +32) and bNvleModeEnabled (+25 -> +33).
            r620_out[32] = core::hint::black_box(v580_in[24]);
            r620_out[33] = core::hint::black_box(v580_in[25]);
            // bNvleSelectiveEncryptionEnabled (+34) stays 0.
            // Copy all 64 linkInfo entries; trailing nvlpwIdx (+208..+212) and links 64..128 stay 0.
            let mut i = 0usize;
            while i < NVLINK_MAX_580 {
                let s = NVLINK_LINKS_OFFSET_580 + i * NVLINK_LINK_INFO_580;
                let d = NVLINK_LINKS_OFFSET_620 + i * NVLINK_LINK_INFO_620;
                copy(
                    &mut r620_out[d..d + NVLINK_LINK_INFO_580],
                    &v580_in[s..s + NVLINK_LINK_INFO_580],
                );
                i += 1;
            }
            // Trailing enabledNvlpwMask (+27688) and bNvleModeReady (+27696) stay 0.
            Ok(())
        }
        CMD_NVLINK_GET_STATUS
            if v580_in.len() == SIZE_580_NVLINK_STATUS
                && r620_out.len() == SIZE_595_NVLINK_STATUS =>
        {
            zero(r620_out);
            // enabledLinkMask, enabledLinks (mask size 1 in both), bSublinkStateInst,
            // bNvleModeEnabled: +0..+32 unchanged.
            copy(
                &mut r620_out[..NVLINK_LINKS_OFFSET_580],
                &v580_in[..NVLINK_LINKS_OFFSET_580],
            );
            // 64 link records; each 595 record's trailing nvlpwIdx (+208) stays 0.
            let mut i = 0usize;
            while i < NVLINK_MAX_580 {
                let s = NVLINK_LINKS_OFFSET_580 + i * NVLINK_LINK_INFO_580;
                let d = NVLINK_LINKS_OFFSET_580 + i * NVLINK_LINK_INFO_595;
                copy(
                    &mut r620_out[d..d + NVLINK_LINK_INFO_580],
                    &v580_in[s..s + NVLINK_LINK_INFO_580],
                );
                i += 1;
            }
            // Trailing enabledNvlpwMask (+13856) stays 0.
            Ok(())
        }
        CMD_FAN_COOLER_GET_INFO
            if v580_in.len() == SIZE_580_FAN_COOLER_INFO
                && r620_out.len() == SIZE_620_FAN_COOLER_INFO =>
        {
            zero(r620_out);
            wr32(r620_out, 0, 1);
            copy(&mut r620_out[4..8], &v580_in[4..8]);
            copy(&mut r620_out[0x0c..0x14], &v580_in[0x08..0x10]);
            if rd32(v580_in, 4) != 0 {
                wr32(r620_out, 0x14, 1);
            }
            let mut i = 0usize;
            while i < FAN_COOLER_COUNT {
                let s = 0x10 + i * FAN_COOLER_INFO_ENTRY_580;
                let d = 0x18 + i * FAN_COOLER_INFO_ENTRY_620;
                copy(&mut r620_out[d..d + 4], &v580_in[s..s + 4]);
                copy(&mut r620_out[d + 8..d + 36], &v580_in[s + 4..s + 32]);
                i += 1;
            }
            Ok(())
        }
        CMD_FAN_COOLER_GET_STATUS
            if v580_in.len() == SIZE_580_FAN_COOLER_STATUS
                && r620_out.len() == SIZE_620_FAN_COOLER_STATUS =>
        {
            zero(r620_out);
            wr32(r620_out, 0, 1);
            copy(&mut r620_out[4..8], &v580_in[4..8]);
            let mut i = 0usize;
            while i < FAN_COOLER_COUNT {
                let s = 0x08 + i * FAN_COOLER_STATUS_ENTRY_580;
                let d = 0x0c + i * FAN_COOLER_STATUS_ENTRY_620;
                copy(&mut r620_out[d..d + 4], &v580_in[s..s + 4]);
                copy(&mut r620_out[d + 8..d + 52], &v580_in[s + 4..s + 48]);
                i += 1;
            }
            Ok(())
        }
        CMD_PMGR_PWR_MONITOR_GET_INFO
            if v580_in.len() == SIZE_580_PMGR_PWR_MONITOR_INFO
                && r620_out.len() == SIZE_620_PMGR_PWR_MONITOR_INFO =>
        {
            zero(r620_out);
            copy(&mut r620_out[0x00..0x17], &v580_in[0x00..0x17]);
            r620_out[0x17] = core::hint::black_box(0xff);
            r620_out[0x18] = core::hint::black_box(0xff);
            copy(&mut r620_out[0x1a..0x1c], &v580_in[0x18..0x1a]);
            let mut i = 0usize;
            while i < PWR_MONITOR_CH_COUNT_580 {
                let s = 0x001c + i * PWR_MONITOR_CH_ENTRY_580;
                let d = 0x001c + i * PWR_MONITOR_CH_ENTRY_620;
                copy(&mut r620_out[d..d + 12], &v580_in[s..s + 12]);
                copy(&mut r620_out[d + 16..d + 36], &v580_in[s + 12..s + 32]);
                copy(&mut r620_out[d + 44..d + 328], &v580_in[s + 32..s + 316]);
                i += 1;
            }
            copy(&mut r620_out[0xa41c..0xa420], &v580_in[0x279c..0x27a0]);
            let mut i = 0usize;
            while i < PWR_MONITOR_REL_COUNT_580 {
                let s = 0x27a0 + i * PWR_MONITOR_REL_ENTRY_SIZE;
                let d = 0xa420 + i * PWR_MONITOR_REL_ENTRY_SIZE;
                copy(
                    &mut r620_out[d..d + PWR_MONITOR_REL_ENTRY_SIZE],
                    &v580_in[s..s + PWR_MONITOR_REL_ENTRY_SIZE],
                );
                i += 1;
            }
            copy(&mut r620_out[0xd3f0..0xd3f4], &v580_in[0x0000..0x0004]);
            copy(&mut r620_out[0xd410..0xd414], &v580_in[0x0008..0x000c]);
            copy(&mut r620_out[0xd430..0xd434], &v580_in[0x279c..0x27a0]);
            Ok(())
        }
        CMD_PMGR_PWR_POLICY_GET_INFO
            if v580_in.len() == SIZE_580_PMGR_PWR_POLICY_INFO
                && r620_out.len() == SIZE_620_PMGR_PWR_POLICY_INFO =>
        {
            zero(r620_out);
            copy(&mut r620_out[0x00..0x10], &v580_in[0x00..0x10]);
            copy(&mut r620_out[0x2c..0x30], &v580_in[0x10..0x14]);
            copy(&mut r620_out[0x78..0x7c], &v580_in[0x24..0x28]);
            copy(&mut r620_out[0x98..0xbc], &v580_in[0x28..0x4c]);
            let mut i = 0usize;
            while i < PWR_POLICY_COUNT_580 {
                let s = 0x004c + i * PWR_POLICY_ENTRY_580;
                let d = 0x00c0 + i * PWR_POLICY_ENTRY_620;
                copy(&mut r620_out[d..d + 0x2c], &v580_in[s..s + 0x2c]);
                copy(
                    &mut r620_out[d + 0x2e..d + 0x36],
                    &v580_in[s + 0x2c..s + 0x34],
                );
                copy(
                    &mut r620_out[d + 0x40..d + 0xf0],
                    &v580_in[s + 0x34..s + 0xe4],
                );
                i += 1;
            }
            copy(&mut r620_out[0x41c0..0x41d0], &v580_in[0x1ccc..0x1cdc]);
            let mut i = 0usize;
            while i < PWR_POLICY_REL_COUNT_580 {
                let s = 0x1cdc + i * PWR_POLICY_REL_ENTRY_SIZE;
                let d = 0x41d0 + i * PWR_POLICY_REL_ENTRY_SIZE;
                copy(
                    &mut r620_out[d..d + PWR_POLICY_REL_ENTRY_SIZE],
                    &v580_in[s..s + PWR_POLICY_REL_ENTRY_SIZE],
                );
                i += 1;
            }
            copy(&mut r620_out[0x4f50..0x4f74], &v580_in[0x215c..0x2180]);
            copy(&mut r620_out[0x4fa0..0x4fa4], &v580_in[0x0004..0x0008]);
            copy(&mut r620_out[0x4fc0..0x4fc4], &v580_in[0x0008..0x000c]);
            copy(&mut r620_out[0x4fe0..0x4fe4], &v580_in[0x0010..0x0014]);
            copy(&mut r620_out[0x5000..0x5004], &v580_in[0x1cd8..0x1cdc]);
            Ok(())
        }
        CMD_BINARY_API_108
            if v580_in.len() == SIZE_580_BINAPI_108 && r620_out.len() == SIZE_620_BINAPI_108 =>
        {
            if !all_zero(&v580_in[4..]) {
                // Non-empty license table layout in R620 is not open-header verified; refuse
                // cleanly rather than corrupting unknown fields.
                return Err(status::NOT_SUPPORTED.0);
            }
            // Preserve the 4-byte leading header (bIsVgpu on Open-IOV/vGPU guests) while
            // keeping the empty licensable-feature table zeroed.
            zero(r620_out);
            copy(&mut r620_out[..4], &v580_in[..4]);
            Ok(())
        }
        _ => Err(status::INVALID_ARGUMENT.0),
    }
}

/// Execution plan for translating a 588-byte R620 `0x2080_0102` (`GPU_GET_INFO_V2`) request
/// into 0, 1, or 2 564-byte R580 RPCs. Uses a 73-bit mask (16 bytes total) so it stays in
/// registers and never causes LLVM to emit `memcpy`/`memset`.
#[derive(Clone, Copy)]
pub struct GpuInfoV2Plan {
    /// Bit `i` (0..64) is set if R620 entry `i` has `index <= 0x45` and goes to R580 GSP-RM.
    pub forwarded_lo: u64,
    /// Bit `i - 64` (64..73) is set if R620 entry `i` has `index <= 0x45`.
    pub forwarded_hi: u16,
    pub forwarded_len: u8,
    pub total_count: u8,
}

impl GpuInfoV2Plan {
    #[inline]
    fn is_forwarded(&self, orig: usize) -> bool {
        if orig < 64 {
            (self.forwarded_lo & (1u64 << orig)) != 0
        } else {
            (self.forwarded_hi & (1u16 << (orig - 64))) != 0
        }
    }

    #[inline]
    fn mark_forwarded(&mut self, orig: usize) {
        if orig < 64 {
            self.forwarded_lo |= 1u64 << orig;
        } else {
            self.forwarded_hi |= 1u16 << (orig - 64);
        }
    }
}

/// Validates a 588-byte R620 `0x2080_0102` request and builds a [`GpuInfoV2Plan`].
#[inline(never)]
pub fn gpu_info_v2_plan(r620_in: &[u8]) -> Result<GpuInfoV2Plan, u32> {
    if r620_in.len() != SIZE_620_GPU_GET_INFO_V2 {
        return Err(status::INVALID_ARGUMENT.0);
    }
    let count = idx::u32(r620_in, 0) as usize;
    if count == 0 || count > GPU_INFO_V2_MAX_620 {
        return Err(status::INVALID_ARGUMENT.0);
    }
    let mut plan = GpuInfoV2Plan {
        forwarded_lo: 0,
        forwarded_hi: 0,
        forwarded_len: 0,
        total_count: count as u8,
    };
    let mut i = 0usize;
    while i < count {
        let idx = idx::u32(r620_in, 4 + i * 8);
        if idx > GPU_INFO_INDEX_MAX_620 {
            return Err(status::INVALID_ARGUMENT.0);
        }
        if idx <= GPU_INFO_INDEX_MAX_580 {
            plan.mark_forwarded(i);
            plan.forwarded_len += 1;
        }
        i += 1;
    }
    Ok(plan)
}

/// Packs forwarded entries `[start..end)` (at most 70 entries) into a 564-byte R580
/// `0x2080_0102` request buffer.
#[inline(never)]
pub fn gpu_info_v2_encode_batch(
    plan: &GpuInfoV2Plan,
    start: usize,
    end: usize,
    r620_in: &[u8],
    v580_out: &mut [u8],
) {
    zero(v580_out);
    let n = end.saturating_sub(start).min(GPU_INFO_V2_MAX_580);
    wr32(v580_out, 0, n as u32);
    let total = plan.total_count as usize;
    let mut seen = 0usize;
    let mut orig = 0usize;
    while orig < total {
        if plan.is_forwarded(orig) {
            if seen >= start && seen < start + n {
                let j = seen - start;
                let idx = idx::u32(r620_in, 4 + orig * 8);
                wr32(v580_out, 4 + j * 8, idx);
            }
            seen += 1;
        }
        orig += 1;
    }
}

/// Unpacks a 564-byte R580 `0x2080_0102` reply for forwarded entries `[start..end)` back into `r620_out`.
#[inline(never)]
pub fn gpu_info_v2_decode_batch(
    plan: &GpuInfoV2Plan,
    start: usize,
    end: usize,
    v580_in: &[u8],
    r620_out: &mut [u8],
) {
    let n = end.saturating_sub(start).min(GPU_INFO_V2_MAX_580);
    let total = plan.total_count as usize;
    let mut seen = 0usize;
    let mut orig = 0usize;
    while orig < total {
        if plan.is_forwarded(orig) {
            if seen >= start && seen < start + n {
                let j = seen - start;
                let data = idx::u32(v580_in, 4 + j * 8 + 4);
                wr32(r620_out, 4 + orig * 8 + 4, data);
            }
            seen += 1;
        }
        orig += 1;
    }
}

/// Fills `data = 0` (`NO`) for any R620-only indices (`0x46..=0x48`) present in `r620_out`.
#[inline(never)]
pub fn gpu_info_v2_fill_r620_only(plan: &GpuInfoV2Plan, r620_out: &mut [u8]) {
    let count = plan.total_count as usize;
    let mut i = 0usize;
    while i < count {
        let idx = idx::u32(r620_out, 4 + i * 8);
        if idx > GPU_INFO_INDEX_MAX_580 && idx <= GPU_INFO_INDEX_MAX_620 {
            wr32(r620_out, 4 + i * 8 + 4, 0);
        }
        i += 1;
    }
}

/// Execution plan for translating a pointer-embedded `0x2080_1201` (`GR_GET_INFO`, up to 63
/// entries in R620) into 0, 1, or 2 inline `0x2080_1228` (`GR_GET_INFO_V2`, 488 B, up to 58
/// entries in 580) RPCs. Uses a 64-bit mask (16 bytes total) to avoid `memcpy`/`memset`.
#[derive(Clone, Copy)]
pub struct GrInfoPlan {
    pub forwarded_mask: u64,
    pub forwarded_len: u8,
    pub total_count: u8,
}

/// Validates a `0x2080_1201` (`GR_GET_INFO`) nested list (up to 63 entries) and builds a [`GrInfoPlan`].
#[inline(never)]
pub fn gr_info_plan(count: usize, nested: &[u8]) -> Result<GrInfoPlan, u32> {
    if count == 0 || count > GR_INFO_MAX_620 || nested.len() < count * 8 {
        return Err(status::INVALID_ARGUMENT.0);
    }
    let mut plan = GrInfoPlan {
        forwarded_mask: 0,
        forwarded_len: 0,
        total_count: count as u8,
    };
    let mut i = 0usize;
    while i < count {
        let idx = idx::u32(nested, i * 8);
        if idx > GR_INFO_INDEX_MAX_620 {
            return Err(status::INVALID_ARGUMENT.0);
        }
        if idx <= GR_INFO_INDEX_MAX_580 {
            plan.forwarded_mask |= 1u64 << i;
            plan.forwarded_len += 1;
        }
        i += 1;
    }
    Ok(plan)
}

/// Packs forwarded entries `[start..end)` (at most 58) plus `grRouteInfo` into a 488-byte
/// `0x2080_1228` (`GR_GET_INFO_V2`) buffer.
#[inline(never)]
pub fn gr_info_encode_batch(
    plan: &GrInfoPlan,
    start: usize,
    end: usize,
    nested: &[u8],
    route_info: &[u8],
    v2_out: &mut [u8],
) {
    zero(v2_out);
    let n = end.saturating_sub(start).min(GR_INFO_MAX_580);
    wr32(v2_out, 0, n as u32);
    let total = plan.total_count as usize;
    let mut seen = 0usize;
    let mut orig = 0usize;
    while orig < total {
        if (plan.forwarded_mask & (1u64 << orig)) != 0 {
            if seen >= start && seen < start + n {
                let j = seen - start;
                wr32(v2_out, 4 + j * 8, idx::u32(nested, orig * 8));
            }
            seen += 1;
        }
        orig += 1;
    }
    copy(&mut v2_out[472..488], &route_info[..16]);
}

/// Unpacks a 488-byte `0x2080_1228` reply for `[start..end)` back into `nested`.
#[inline(never)]
pub fn gr_info_decode_batch(
    plan: &GrInfoPlan,
    start: usize,
    end: usize,
    v2_in: &[u8],
    nested: &mut [u8],
) {
    let n = end.saturating_sub(start).min(GR_INFO_MAX_580);
    let total = plan.total_count as usize;
    let mut seen = 0usize;
    let mut orig = 0usize;
    while orig < total {
        if (plan.forwarded_mask & (1u64 << orig)) != 0 {
            if seen >= start && seen < start + n {
                let j = seen - start;
                wr32(nested, orig * 8 + 4, idx::u32(v2_in, 4 + j * 8 + 4));
            }
            seen += 1;
        }
        orig += 1;
    }
}

/// Fills `data = 0` for R620-only `GR_GET_INFO` indices (`0x3a..=0x3e`) in `nested`.
#[inline(never)]
pub fn gr_info_fill_r620_only(plan: &GrInfoPlan, nested: &mut [u8]) {
    let total = plan.total_count as usize;
    let mut i = 0usize;
    while i < total {
        let idx = idx::u32(nested, i * 8);
        if idx > GR_INFO_INDEX_MAX_580 && idx <= GR_INFO_INDEX_MAX_620 {
            wr32(nested, i * 8 + 4, 0);
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec;

    #[test]
    fn channel_alloc_shifts_handle_vaspace_and_userd_fields() {
        // Fill the 376-byte R620 struct with a distinct byte per offset so any shift shows up.
        let mut r620 = [0u8; SIZE_620_CHANNEL_ALLOC];
        for (off, b) in r620.iter_mut().enumerate() {
            *b = (off & 0xff) as u8;
        }
        wr32(&mut r620, 0x00, 0x4e4d_0001); // hObjectError (same offset in both)
        wr32(&mut r620, 0x14, 0x0020_0510); // flags
        wr32(&mut r620, CHANNEL_VASPACE, 0x0000_0000); // pointer-based VA space unset
        wr32(&mut r620, CHANNEL_620_HANDLE_VASPACE, 0x90f1_0007); // handle-based VA space
        wr32(&mut r620, CHANNEL_620_USERD_HANDLES, 0x4e4d_00a1);
        wr32(&mut r620, CHANNEL_620_USERD_OFFSETS, 0x0000_0400);
        wr32(&mut r620, CHANNEL_620_USERD_OFFSETS + 4, 0);
        wr32(&mut r620, 0x88, 4); // engineType GR0
        wr32(&mut r620, CHANNEL_620_CID, 0xdead_0000); // caller's stale cid
        wr32(&mut r620, 0x94, 0x4e4d_00e1); // hObjectEccError
        wr32(&mut r620, 0x98, 0x0000_1234); // instanceMem.base lo
        wr32(&mut r620, 0x170, 0x0000_00aa); // tpcConfigID

        let mut v580 = [0u8; SIZE_580_CHANNEL_ALLOC];
        channel_alloc_r620_to_580(&r620, &mut v580).unwrap();

        // Unshifted prefix.
        assert_eq!(idx::u32(&v580, 0x00), 0x4e4d_0001);
        assert_eq!(idx::u32(&v580, 0x14), 0x0020_0510);
        // The handle-based VA space fills the single R580 field.
        assert_eq!(idx::u32(&v580, CHANNEL_VASPACE), 0x90f1_0007);
        // The USERD handle R620 wrote at +0x24 is what `gsp_route::channel`'s +0x20 read needs.
        assert_eq!(idx::u32(&v580, CHANNEL_580_USERD_HANDLES), 0x4e4d_00a1);
        assert_eq!(idx::u32(&v580, CHANNEL_580_USERD_OFFSETS), 0x0000_0400);
        assert_eq!(idx::u32(&v580, 0x80), 4);
        assert_eq!(idx::u32(&v580, CHANNEL_580_CID), 0xdead_0000);
        assert_eq!(idx::u32(&v580, 0x8c), 0x4e4d_00e1);
        assert_eq!(idx::u32(&v580, 0x90), 0x0000_1234);
        assert_eq!(idx::u32(&v580, 0x168), 0x0000_00aa);
        // R580 has no `tpcConfigID` follow-on and no `hHandleVASpace`: the tail padding stays 0.
        assert_eq!(idx::u32(&v580, 0x16c), 0);

        // A caller that named the pointer-based VA space keeps it.
        wr32(&mut r620, 0x00, 0);
        wr32(&mut r620, CHANNEL_VASPACE, 0x90f1_0009);
        channel_alloc_r620_to_580(&r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, CHANNEL_VASPACE), 0x90f1_0009);

        // Both unset stays 0 (the kernel then supplies its own device VA space).
        wr32(&mut r620, CHANNEL_VASPACE, 0);
        wr32(&mut r620, CHANNEL_620_HANDLE_VASPACE, 0);
        channel_alloc_r620_to_580(&r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, CHANNEL_VASPACE), 0);

        // A short buffer is refused instead of read out of bounds.
        assert_eq!(
            channel_alloc_r620_to_580(&r620[..CHANNEL_620_USERD_OFFSETS], &mut v580).err(),
            Some(status::INVALID_ARGUMENT.0)
        );
        assert_eq!(
            channel_alloc_r620_to_580(&r620, &mut v580[..SIZE_580_CHANNEL_ALLOC - 1]).err(),
            Some(status::INVALID_ARGUMENT.0)
        );

        // A 0x170-byte source (R620 struct read without its 4-byte `tpcConfigID` tail) still
        // carries every field that translates.
        assert_eq!(channel_alloc_r620_to_580(&r620[..0x170], &mut v580), Ok(()));
        assert_eq!(idx::u32(&v580, CHANNEL_580_USERD_HANDLES), 0x4e4d_00a1);
        assert_eq!(idx::u32(&v580, 0x80), 4);
        assert_eq!(idx::u32(&v580, 0x90), 0x0000_1234);

        // `cid` returned by R580 GSP-RM at +0x84 maps back to R620 +0x8c without disturbing +0x84.
        wr32(&mut v580, CHANNEL_580_CID, 0x0000_002a);
        wr32(&mut r620, CHANNEL_580_CID, 0xdead_beef);
        wr32(&mut r620, CHANNEL_620_CID, 0);
        assert_eq!(channel_alloc_580_cid_to_r620(&v580, &mut r620), Ok(()));
        assert_eq!(idx::u32(&r620, CHANNEL_620_CID), 0x0000_002a);
        assert_eq!(idx::u32(&r620, CHANNEL_580_CID), 0xdead_beef);
        assert!(is_channel_alloc_class(0xc56f));
        assert!(is_channel_alloc_class(0xca6f));
        assert!(!is_channel_alloc_class(0x2080));
        assert!(!is_channel_alloc_class(0xa06c));
    }

    #[test]
    fn target_size_matches_only_r620_resized_controls() {
        assert_eq!(target_580_size(CMD_DISP_SYSTEM_GET_ACTIVE, 20), Some(16));
        assert_eq!(target_580_size(CMD_DISP_SYSTEM_GET_ACTIVE, 16), None);
        assert_eq!(target_580_size(CMD_DISP_DP_GET_CAPS, 64), Some(60));
        assert_eq!(target_580_size(CMD_DISP_DP_GET_CAPS, 60), None);
        assert_eq!(target_580_size(CMD_GPU_GET_INFO_V2, 588), Some(564));
        assert_eq!(target_580_size(CMD_GPU_GET_INFO_V2, 564), None);
        assert_eq!(target_580_size(CMD_GPU_GET_NAME_STRING, 68), Some(132));
        assert_eq!(target_580_size(CMD_GPU_GET_NAME_STRING, 132), None);
        assert_eq!(
            target_580_size(CMD_GPU_QUERY_ECC_STATUS, 1_824),
            Some(1_464)
        );
        assert_eq!(target_580_size(CMD_GPU_QUERY_ECC_STATUS, 1_464), None);
        assert_eq!(target_580_size(CMD_GPU_GET_SKYLINE_INFO, 688), Some(220));
        assert_eq!(
            target_580_size(CMD_GR_GET_GLOBAL_SM_ORDER, 10_264),
            Some(9_240)
        );
        assert_eq!(target_580_size(CMD_NVLINK_GET_STATUS, 27_704), Some(13_344));
        assert_eq!(target_580_size(CMD_BINARY_API_108, 1_376), Some(992));
        assert_eq!(target_580_size(CMD_FAN_COOLER_GET_INFO, 1_432), Some(528));
        assert_eq!(target_580_size(CMD_FAN_COOLER_GET_INFO, 528), None);
        assert_eq!(target_580_size(CMD_FAN_COOLER_GET_STATUS, 844), Some(776));
        assert_eq!(target_580_size(CMD_FAN_COOLER_GET_STATUS, 776), None);
        assert_eq!(
            target_580_size(CMD_PMGR_PWR_POLICY_GET_INFO, 20_512),
            Some(8_620)
        );
        assert_eq!(target_580_size(CMD_PMGR_PWR_POLICY_GET_INFO, 8_620), None);
        assert_eq!(
            target_580_size(CMD_PMGR_PWR_MONITOR_GET_INFO, 54_352),
            Some(11_680)
        );
        assert_eq!(target_580_size(CMD_PMGR_PWR_MONITOR_GET_INFO, 11_680), None);
        assert!(!is_unsupported_r620_control_on_580(0x2080_a612, 54_352));
        // R595 sizes (595.112.07 SDK headers, libcuda paramsSize immediates).
        assert_eq!(
            target_580_size(CMD_GPU_QUERY_ECC_STATUS, 1_664),
            Some(1_464)
        );
        assert_eq!(target_580_size(CMD_GPU_GET_SKYLINE_INFO, 400), Some(220));
        assert_eq!(target_580_size(CMD_NVLINK_GET_STATUS, 13_864), Some(13_344));
        assert!(!is_unsupported_r620_control_on_580(0x2080_a612, 11_680));
        assert!(!is_unsupported_r620_control_on_580(0x2080_0102, 54_352));
    }

    #[test]
    fn disp_system_get_active_roundtrip_and_clears_stale_sor() {
        let mut r620 = [0xffu8; SIZE_620_DISP_GET_ACTIVE];
        wr32(&mut r620, 0, 0);
        wr32(&mut r620, 4, 3);
        wr32(&mut r620, 8, 1);
        wr32(&mut r620, 12, 0);

        let mut v580 = [0u8; SIZE_580_DISP_GET_ACTIVE];
        encode_single_req(CMD_DISP_SYSTEM_GET_ACTIVE, &r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, 4), 3);
        assert_eq!(idx::u32(&v580, 8), 1);

        wr32(&mut v580, 12, 0x400);
        decode_single_reply(CMD_DISP_SYSTEM_GET_ACTIVE, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 12), 0x400);
        assert_eq!(idx::u32(&r620, 16), 0);
    }

    #[test]
    fn disp_dp_get_caps_roundtrip_shifts_tunneling_and_dsc() {
        let mut r620 = [0xeeu8; SIZE_620_DISP_DP_GET_CAPS];
        wr32(&mut r620, 0x00, 0);
        wr32(&mut r620, 0x04, 2); // sorIndex

        let mut v580 = [0xaa_u8; SIZE_580_DISP_DP_GET_CAPS];
        encode_single_req(CMD_DISP_DP_GET_CAPS, &r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, 0x00), 0);
        assert_eq!(idx::u32(&v580, 0x04), 2);
        assert!(v580[8..].iter().all(|&b| b == 0));

        // Populate 580 reply: HBR3 (4), DP 1.4 (0x3), UHBR mask 0, bools through +0x1f, DSC (+0x20..+0x3c).
        wr32(&mut v580, 0x08, 4);
        wr32(&mut v580, 0x0c, 0x3);
        wr32(&mut v580, 0x10, 0x0);
        v580[0x14] = 1; // bIsMultistreamSupported
        v580[0x19] = 1; // bFECSupported
        v580[0x1e] = 1; // bAvoidHBR3
        v580[0x1f] = 1; // bIsDpTunnelingHwBugWarEnabled -> shifts to +0x20 in 620
        v580[0x20] = 1; // DSC.bDscSupported -> shifts to +0x24 in 620
        wr32(&mut v580, 0x24, 0x0f); // DSC.encoderColorFormatMask -> +0x28
        wr32(&mut v580, 0x38, 12); // DSC.lineBufferBitDepth -> +0x3c

        decode_single_reply(CMD_DISP_DP_GET_CAPS, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 0x00), 0);
        assert_eq!(idx::u32(&r620, 0x04), 2);
        assert_eq!(idx::u32(&r620, 0x08), 4);
        assert_eq!(idx::u32(&r620, 0x0c), 0x3);
        assert_eq!(idx::u32(&r620, 0x10), 0x0);
        assert_eq!(r620[0x14], 1);
        assert_eq!(r620[0x19], 1);
        assert_eq!(r620[0x1e], 1);
        assert_eq!(r620[0x1f], 0); // bPollingEnabledForDpMstDetection (new in 620)
        assert_eq!(r620[0x20], 1); // bIsDpTunnelingHwBugWarEnabled
        assert_eq!(r620[0x21], 0); // bIsInternalDpTunnelingSupported (new in 620)
        assert_eq!(&r620[0x22..0x24], &[0, 0]); // pad before DSC
        assert_eq!(r620[0x24], 1); // DSC.bDscSupported
        assert_eq!(idx::u32(&r620, 0x28), 0x0f); // DSC.encoderColorFormatMask
        assert_eq!(idx::u32(&r620, 0x3c), 12); // DSC.lineBufferBitDepth
    }

    #[test]
    fn gpu_name_string_translates_ascii_and_preserves_flags() {
        let mut r620 = [0xaa_u8; SIZE_620_GPU_GET_NAME];
        wr32(&mut r620, 0, 0);

        let mut v580 = [0xff_u8; SIZE_580_GPU_GET_NAME];
        encode_single_req(CMD_GPU_GET_NAME_STRING, &r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, 0), 0);

        let name = b"NVIDIA RTX A4500\0";
        v580[4..4 + name.len()].copy_from_slice(name);
        decode_single_reply(CMD_GPU_GET_NAME_STRING, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 0), 0);
        assert!(r620[4..].starts_with(name));
    }

    #[test]
    fn gpu_ecc_status_expands_36_to_45_units_and_preserves_tail() {
        let mut r620 = vec![0u8; SIZE_620_GPU_ECC_STATUS];
        wr32(&mut r620, ECC_UNITS_BYTES_620 + 4, 1); // flags
        wr32(&mut r620, ECC_UNITS_BYTES_620 + 8, 0x1234_5678); // grRouteInfo

        let mut v580 = vec![0u8; SIZE_580_GPU_ECC_STATUS];
        encode_single_req(CMD_GPU_QUERY_ECC_STATUS, &r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, ECC_UNITS_BYTES_580 + 4), 1);
        assert_eq!(idx::u32(&v580, ECC_UNITS_BYTES_580 + 8), 0x1234_5678);

        wr32(&mut v580, 0, 0x0001_0101); // unit 0 enabled/scrub/supported
        wr32(&mut v580, 35 * 40, 0x0001_0001); // unit 35
        v580[ECC_UNITS_BYTES_580] = 1; // bFatalPoisonError
        v580[ECC_UNITS_BYTES_580 + 1] = 2; // uncorrectableError

        decode_single_reply(CMD_GPU_QUERY_ECC_STATUS, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 0), 0x0001_0101);
        assert_eq!(idx::u32(&r620, 35 * 40), 0x0001_0001);
        assert!(r620[ECC_UNITS_BYTES_580..ECC_UNITS_BYTES_620]
            .iter()
            .all(|&b| b == 0));
        assert_eq!(r620[ECC_UNITS_BYTES_620], 1);
        assert_eq!(r620[ECC_UNITS_BYTES_620 + 1], 2);
        assert_eq!(idx::u32(&r620, ECC_UNITS_BYTES_620 + 4), 1);
        assert_eq!(idx::u32(&r620, ECC_UNITS_BYTES_620 + 8), 0x1234_5678);
    }

    #[test]
    fn r595_ecc_status_expands_36_to_41_units_and_preserves_tail() {
        let mut r595 = vec![0u8; SIZE_595_GPU_ECC_STATUS];
        wr32(&mut r595, ECC_UNITS_BYTES_595 + 4, 1); // flags
        wr32(&mut r595, ECC_UNITS_BYTES_595 + 8, 0x1234_5678); // grRouteInfo
        let mut v580 = vec![0u8; SIZE_580_GPU_ECC_STATUS];
        encode_single_req(CMD_GPU_QUERY_ECC_STATUS, &r595, &mut v580).unwrap();
        assert_eq!(rd32(&v580, ECC_UNITS_BYTES_580 + 4), 1);
        assert_eq!(rd32(&v580, ECC_UNITS_BYTES_580 + 8), 0x1234_5678);

        wr32(&mut v580, 35 * 40, 0x0001_0001);
        v580[ECC_UNITS_BYTES_580 + 1] = 2; // uncorrectableError
        r595.fill(0xee);
        decode_single_reply(CMD_GPU_QUERY_ECC_STATUS, &v580, &mut r595).unwrap();
        assert_eq!(rd32(&r595, 35 * 40), 0x0001_0001);
        assert!(r595[ECC_UNITS_BYTES_580..ECC_UNITS_BYTES_595]
            .iter()
            .all(|&b| b == 0));
        assert_eq!(r595[ECC_UNITS_BYTES_595 + 1], 2);
        assert_eq!(rd32(&r595, ECC_UNITS_BYTES_595 + 8), 0x1234_5678);
        // a size of neither generation is refused
        assert!(decode_single_reply(CMD_GPU_QUERY_ECC_STATUS, &v580, &mut r595[..1_600]).is_err());
    }

    #[test]
    fn r595_skyline_info_widens_vgpc_sizes_to_32() {
        let mut r595 = vec![0xee_u8; SIZE_595_SKYLINE_INFO];
        let mut v580 = vec![0u8; SIZE_580_SKYLINE_INFO];
        encode_single_req(CMD_GPU_GET_SKYLINE_INFO, &r595, &mut v580).unwrap();
        for j in 0..12 {
            v580[8 * 24 + j] = (0x80 + j) as u8;
        }
        wr32(&mut v580, 8 * 24 + 12, 0x5555_6666);
        wr32(&mut v580, 8 * 24 + 20, 0x7777_8888);
        wr32(&mut v580, 216, 9);
        decode_single_reply(CMD_GPU_GET_SKYLINE_INFO, &v580, &mut r595).unwrap();
        assert_eq!(r595[8 * 44], 0x80);
        assert_eq!(r595[8 * 44 + 11], 0x8b);
        assert!(r595[8 * 44 + 12..8 * 44 + 32].iter().all(|&b| b == 0));
        assert_eq!(rd32(&r595, 8 * 44 + 32), 0x5555_6666); // singletonVgpcMask
        assert_eq!(rd32(&r595, 8 * 44 + 40), 0x7777_8888); // computeSizeFlag
        assert_eq!(rd32(&r595, 396), 9); // validEntries
    }

    #[test]
    fn r595_nvlink_status_appends_nvlpw_idx_per_link() {
        let mut r595 = vec![0u8; SIZE_595_NVLINK_STATUS];
        r595[24] = 1; // bSublinkStateInst
        let mut v580 = vec![0u8; SIZE_580_NVLINK_STATUS];
        encode_single_req(CMD_NVLINK_GET_STATUS, &r595, &mut v580).unwrap();
        assert_eq!(v580[24], 1);

        wr32(&mut v580, 0, 0x0f);
        v580[8] = 1; // lenMasks
        wr32(&mut v580, 16, 0x0f);
        v580[25] = 1; // bNvleModeEnabled
        let last = NVLINK_LINKS_OFFSET_580 + 63 * NVLINK_LINK_INFO_580;
        wr32(
            &mut v580,
            NVLINK_LINKS_OFFSET_580 + NVLINK_LINK_INFO_580,
            0x2290,
        );
        wr32(&mut v580, last + 204, 0x3344_5566); // last word of link 63
        r595.fill(0xee);
        decode_single_reply(CMD_NVLINK_GET_STATUS, &v580, &mut r595).unwrap();
        assert_eq!(rd32(&r595, 0), 0x0f);
        assert_eq!(r595[8], 1); // 595 MAX_MASK_SIZE is still 1
        assert_eq!(rd32(&r595, 16), 0x0f);
        assert_eq!(r595[24], 1);
        assert_eq!(r595[25], 1);
        assert_eq!(rd32(&r595, 32 + 216), 0x2290);
        assert_eq!(rd32(&r595, 32 + 216 + 208), 0); // link 1 nvlpwIdx
        assert_eq!(rd32(&r595, 32 + 63 * 216 + 204), 0x3344_5566);
        assert!(r595[13_856..].iter().all(|&b| b == 0)); // enabledNvlpwMask
    }

    #[test]
    fn skyline_info_expands_9_entries_from_24_to_76_bytes() {
        let mut r620 = vec![0xee_u8; SIZE_620_SKYLINE_INFO];
        let mut v580 = vec![0u8; SIZE_580_SKYLINE_INFO];
        encode_single_req(CMD_GPU_GET_SKYLINE_INFO, &r620, &mut v580).unwrap();

        // Populate entry 0 and entry 8 in 580 layout.
        for j in 0..12 {
            v580[j] = (j + 1) as u8;
            v580[8 * 24 + j] = (0x80 + j) as u8;
        }
        wr32(&mut v580, 12, 0x1111_2222);
        wr32(&mut v580, 16, 4);
        wr32(&mut v580, 20, 0x3333_4444);
        wr32(&mut v580, 8 * 24 + 12, 0x5555_6666);
        wr32(&mut v580, 8 * 24 + 16, 7);
        wr32(&mut v580, 8 * 24 + 20, 0x7777_8888);
        wr32(&mut v580, 216, 9);

        decode_single_reply(CMD_GPU_GET_SKYLINE_INFO, &v580, &mut r620).unwrap();
        assert_eq!(&r620[0..12], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert!(r620[12..64].iter().all(|&b| b == 0));
        assert_eq!(idx::u32(&r620, 64), 0x1111_2222);
        assert_eq!(idx::u32(&r620, 68), 4);
        assert_eq!(idx::u32(&r620, 72), 0x3333_4444);
        assert_eq!(idx::u32(&r620, 8 * 76 + 64), 0x5555_6666);
        assert_eq!(idx::u32(&r620, 8 * 76 + 68), 7);
        assert_eq!(idx::u32(&r620, 8 * 76 + 72), 0x7777_8888);
        assert_eq!(idx::u32(&r620, 684), 9);
    }

    #[test]
    fn global_sm_order_inserts_virtual_dpc_id_and_preserves_route_info() {
        let mut r620 = vec![0u8; SIZE_620_GLOBAL_SM_ORDER];
        // Write a recognizable 16-byte grRouteInfo at 0x2808.
        wr32(&mut r620, SM_ORDER_ROUTE_OFFSET_620, 0xdead_beef);
        wr32(&mut r620, SM_ORDER_ROUTE_OFFSET_620 + 8, 0xcafe_babe);

        let mut v580 = vec![0u8; SIZE_580_GLOBAL_SM_ORDER];
        encode_single_req(CMD_GR_GET_GLOBAL_SM_ORDER, &r620, &mut v580).unwrap();
        assert_eq!(idx::u32(&v580, SM_ORDER_ROUTE_OFFSET_580), 0xdead_beef);
        assert_eq!(idx::u32(&v580, SM_ORDER_ROUTE_OFFSET_580 + 8), 0xcafe_babe);

        // Fill SM 0 and SM 511 in 580 layout (9 u16s per entry).
        let sm0: [u16; 9] = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        for (k, w) in sm0.iter().enumerate() {
            v580[k * 2..k * 2 + 2].copy_from_slice(&w.to_le_bytes());
        }
        let sm511: [u16; 9] = [10, 11, 12, 13, 14, 15, 16, 17, 18];
        for (k, w) in sm511.iter().enumerate() {
            let off = 511 * 18 + k * 2;
            v580[off..off + 2].copy_from_slice(&w.to_le_bytes());
        }
        v580[SM_ORDER_TAIL_580..SM_ORDER_TAIL_580 + 2].copy_from_slice(&56u16.to_le_bytes());
        v580[SM_ORDER_TAIL_580 + 2..SM_ORDER_TAIL_580 + 4].copy_from_slice(&28u16.to_le_bytes());

        decode_single_reply(CMD_GR_GET_GLOBAL_SM_ORDER, &v580, &mut r620).unwrap();
        let read_u16 = |buf: &[u8], off: usize| u16::from_le_bytes([buf[off], buf[off + 1]]);
        // Expected 620 layout: [gpc, localTpc, localSm, globalTpc, virtualGpc, 0 (virtualDpcId), migTpc, ugpu, physCpc, virtTpc]
        assert_eq!(
            (0..10)
                .map(|k| read_u16(&r620, k * 2))
                .collect::<vec::Vec<_>>(),
            vec![1, 2, 3, 4, 5, 0, 6, 7, 8, 9]
        );
        assert_eq!(
            (0..10)
                .map(|k| read_u16(&r620, 511 * 20 + k * 2))
                .collect::<vec::Vec<_>>(),
            vec![10, 11, 12, 13, 14, 0, 15, 16, 17, 18]
        );
        assert_eq!(read_u16(&r620, SM_ORDER_TAIL_620), 56);
        assert_eq!(read_u16(&r620, SM_ORDER_TAIL_620 + 2), 28);
        assert_eq!(idx::u32(&r620, SM_ORDER_ROUTE_OFFSET_620), 0xdead_beef);
        assert_eq!(idx::u32(&r620, SM_ORDER_ROUTE_OFFSET_620 + 8), 0xcafe_babe);
    }

    #[test]
    fn nvlink_status_expands_64_to_128_links_and_updates_mask_len() {
        let mut r620 = vec![0u8; SIZE_620_NVLINK_STATUS];
        r620[32] = 1; // bSublinkStateInst

        let mut v580 = vec![0u8; SIZE_580_NVLINK_STATUS];
        encode_single_req(CMD_NVLINK_GET_STATUS, &r620, &mut v580).unwrap();
        assert_eq!(v580[24], 1);

        wr32(&mut v580, 0, 0x0f);
        v580[8] = 1; // lenMasks in 580
        wr32(&mut v580, 16, 0x0f);
        v580[25] = 1; // bNvleModeEnabled
        wr32(&mut v580, NVLINK_LINKS_OFFSET_580, 0x1180);
        wr32(
            &mut v580,
            NVLINK_LINKS_OFFSET_580 + NVLINK_LINK_INFO_580,
            0x2290,
        );

        decode_single_reply(CMD_NVLINK_GET_STATUS, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 0), 0x0f);
        assert_eq!(r620[8], 2); // 620 MAX_MASK_SIZE
        assert_eq!(idx::u32(&r620, 16), 0x0f);
        assert_eq!(idx::u32(&r620, 24), 0);
        assert_eq!(r620[32], 1);
        assert_eq!(r620[33], 1);
        assert_eq!(r620[34], 0);
        assert_eq!(idx::u32(&r620, NVLINK_LINKS_OFFSET_620), 0x1180);
        assert_eq!(
            idx::u32(&r620, NVLINK_LINKS_OFFSET_620 + NVLINK_LINK_INFO_620),
            0x2290
        );
        assert_eq!(idx::u32(&r620, 27_688), 0);
        assert_eq!(r620[27_696], 0);
    }

    #[test]
    fn binapi_108_accepts_zero_unlicensed_and_rejects_nonzero() {
        let mut r620 = vec![0u8; SIZE_620_BINAPI_108];
        let mut v580 = vec![0u8; SIZE_580_BINAPI_108];
        encode_single_req(CMD_BINARY_API_108, &r620, &mut v580).unwrap();
        decode_single_reply(CMD_BINARY_API_108, &v580, &mut r620).unwrap();

        // Non-zero input or output is rejected cleanly instead of guessed.
        r620[0] = 1;
        assert_eq!(
            encode_single_req(CMD_BINARY_API_108, &r620, &mut v580),
            Err(status::NOT_SUPPORTED.0)
        );
        v580[0x84] = 1;
        assert_eq!(
            decode_single_reply(CMD_BINARY_API_108, &v580, &mut r620),
            Err(status::NOT_SUPPORTED.0)
        );
    }

    #[test]
    fn binapi_108_preserves_vgpu_header_with_zero_license_table() {
        let mut r620 = vec![0xffu8; SIZE_620_BINAPI_108];
        let mut v580 = vec![0u8; SIZE_580_BINAPI_108];
        // Leading 4-byte vGPU/GRID header (bIsVgpu = 1) with an empty license table.
        wr32(&mut v580, 0, 1);
        decode_single_reply(CMD_BINARY_API_108, &v580, &mut r620).unwrap();
        assert_eq!(idx::u32(&r620, 0), 1);
        assert!(r620[4..].iter().all(|&b| b == 0));

        // Any non-zero byte past the 4-byte header is still refused cleanly.
        v580[4] = 1;
        assert_eq!(
            decode_single_reply(CMD_BINARY_API_108, &v580, &mut r620),
            Err(status::NOT_SUPPORTED.0)
        );
    }

    #[test]
    fn gpu_info_v2_splits_73_entries_and_answers_r620_only_indices() {
        let mut r620 = vec![0u8; SIZE_620_GPU_GET_INFO_V2];
        wr32(&mut r620, 0, 73);
        for i in 0..73u32 {
            wr32(&mut r620, 4 + i as usize * 8, i);
            wr32(&mut r620, 4 + i as usize * 8 + 4, 0xdead_0000 | i);
        }

        let plan = gpu_info_v2_plan(&r620).unwrap();
        assert_eq!(plan.total_count, 73);
        // Indices 0x00..=0x45 (70) forwarded; 0x46, 0x47, 0x48 answered locally as 0.
        assert_eq!(plan.forwarded_len, 70);

        let mut v580 = vec![0u8; SIZE_580_GPU_GET_INFO_V2];
        gpu_info_v2_encode_batch(&plan, 0, 70, &r620, &mut v580);
        assert_eq!(idx::u32(&v580, 0), 70);
        for j in 0..70u32 {
            assert_eq!(idx::u32(&v580, 4 + j as usize * 8), j);
            wr32(&mut v580, 4 + j as usize * 8 + 4, 0x1000 + j);
        }
        gpu_info_v2_decode_batch(&plan, 0, 70, &v580, &mut r620);
        gpu_info_v2_fill_r620_only(&plan, &mut r620);

        for i in 0..70u32 {
            assert_eq!(idx::u32(&r620, 4 + i as usize * 8 + 4), 0x1000 + i);
        }
        for i in 70..73u32 {
            assert_eq!(idx::u32(&r620, 4 + i as usize * 8 + 4), 0);
        }
    }

    #[test]
    fn gpu_info_v2_handles_73_duplicate_580_indices_in_two_batches() {
        let mut r620 = vec![0u8; SIZE_620_GPU_GET_INFO_V2];
        wr32(&mut r620, 0, 73);
        for i in 0..73u32 {
            wr32(&mut r620, 4 + i as usize * 8, 0x11);
        }
        let plan = gpu_info_v2_plan(&r620).unwrap();
        assert_eq!(plan.forwarded_len, 73);

        let mut v580 = vec![0u8; SIZE_580_GPU_GET_INFO_V2];
        // Batch 1: 0..70
        gpu_info_v2_encode_batch(&plan, 0, 70, &r620, &mut v580);
        assert_eq!(idx::u32(&v580, 0), 70);
        for j in 0..70usize {
            wr32(&mut v580, 4 + j * 8 + 4, 42);
        }
        gpu_info_v2_decode_batch(&plan, 0, 70, &v580, &mut r620);

        // Batch 2: 70..73
        gpu_info_v2_encode_batch(&plan, 70, 73, &r620, &mut v580);
        assert_eq!(idx::u32(&v580, 0), 3);
        for j in 0..3usize {
            wr32(&mut v580, 4 + j * 8 + 4, 99);
        }
        gpu_info_v2_decode_batch(&plan, 70, 73, &v580, &mut r620);

        assert_eq!(idx::u32(&r620, 4 + 69 * 8 + 4), 42);
        assert_eq!(idx::u32(&r620, 4 + 72 * 8 + 4), 99);

        // Invalid index (> 0x48) rejected.
        wr32(&mut r620, 4, 0x49);
        assert_eq!(
            gpu_info_v2_plan(&r620).err(),
            Some(status::INVALID_ARGUMENT.0)
        );
    }

    #[test]
    fn gr_info_handles_63_entries_and_r620_only_indices() {
        let mut nested = vec![0u8; 63 * 8];
        for i in 0..63u32 {
            wr32(&mut nested, i as usize * 8, i);
            wr32(&mut nested, i as usize * 8 + 4, 0xaaaa_0000 | i);
        }
        let route = [0x11u8; 16];
        let plan = gr_info_plan(63, &nested).unwrap();
        assert_eq!(plan.total_count, 63);
        // Indices 0x00..=0x39 (58) forwarded; 0x3a..=0x3e (5) answered locally as 0.
        assert_eq!(plan.forwarded_len, 58);

        let mut v2 = vec![0u8; SIZE_580_GR_INFO_V2];
        gr_info_encode_batch(&plan, 0, 58, &nested, &route, &mut v2);
        assert_eq!(idx::u32(&v2, 0), 58);
        assert_eq!(&v2[472..488], &route);
        for j in 0..58u32 {
            assert_eq!(idx::u32(&v2, 4 + j as usize * 8), j);
            wr32(&mut v2, 4 + j as usize * 8 + 4, 0x2000 + j);
        }
        gr_info_decode_batch(&plan, 0, 58, &v2, &mut nested);
        gr_info_fill_r620_only(&plan, &mut nested);

        for i in 0..58u32 {
            assert_eq!(idx::u32(&nested, i as usize * 8 + 4), 0x2000 + i);
        }
        for i in 58..63u32 {
            assert_eq!(idx::u32(&nested, i as usize * 8 + 4), 0);
        }

        // Invalid index (> 0x3e) rejected.
        wr32(&mut nested, 0, 0x3f);
        assert_eq!(
            gr_info_plan(63, &nested).err(),
            Some(status::INVALID_ARGUMENT.0)
        );
    }

    #[test]
    fn fan_cooler_info_and_status_translate_between_r580_and_r620() {
        assert_eq!(
            target_580_size(CMD_FAN_COOLER_GET_INFO, SIZE_620_FAN_COOLER_INFO),
            Some(SIZE_580_FAN_COOLER_INFO)
        );
        assert_eq!(
            target_580_size(CMD_FAN_COOLER_GET_STATUS, SIZE_620_FAN_COOLER_STATUS),
            Some(SIZE_580_FAN_COOLER_STATUS)
        );

        let r620_info_req = vec![0u8; SIZE_620_FAN_COOLER_INFO];
        let mut v580_info = vec![0u8; SIZE_580_FAN_COOLER_INFO];
        encode_single_req(CMD_FAN_COOLER_GET_INFO, &r620_info_req, &mut v580_info).unwrap();
        wr32(&mut v580_info, 4, 0x3);
        wr32(&mut v580_info, 8, 0x3);
        wr32(&mut v580_info, 0x0c, 0xffff_0100);
        wr32(&mut v580_info, 0x10, 2);
        wr32(&mut v580_info, 0x24, 27_000);
        wr32(&mut v580_info, 0x30, 2);
        wr32(&mut v580_info, 0x44, 27_000);

        let mut r620_info = vec![0u8; SIZE_620_FAN_COOLER_INFO];
        decode_single_reply(CMD_FAN_COOLER_GET_INFO, &v580_info, &mut r620_info).unwrap();
        assert_eq!(rd32(&r620_info, 0), 1);
        assert_eq!(rd32(&r620_info, 4), 0x3);
        assert_eq!(rd32(&r620_info, 0x0c), 0x3);
        assert_eq!(rd32(&r620_info, 0x10), 0xffff_0100);
        assert_eq!(rd32(&r620_info, 0x14), 1);
        assert_eq!(rd32(&r620_info, 0x18), 2);
        assert_eq!(rd32(&r620_info, 0x30), 27_000);
        assert_eq!(rd32(&r620_info, 0x70), 2);
        assert_eq!(rd32(&r620_info, 0x88), 27_000);

        let mut r620_status_req = vec![0u8; SIZE_620_FAN_COOLER_STATUS];
        wr32(&mut r620_status_req, 4, 0x3);
        let mut v580_status = vec![0u8; SIZE_580_FAN_COOLER_STATUS];
        encode_single_req(
            CMD_FAN_COOLER_GET_STATUS,
            &r620_status_req,
            &mut v580_status,
        )
        .unwrap();
        assert_eq!(rd32(&v580_status, 4), 0x3);

        wr32(&mut v580_status, 8, 0x202);
        wr32(&mut v580_status, 0x0c, 1098);
        wr32(&mut v580_status, 0x10, 0x4ccd);
        wr32(&mut v580_status, 0x38, 0x202);
        wr32(&mut v580_status, 0x3c, 1171);

        let mut r620_status = vec![0u8; SIZE_620_FAN_COOLER_STATUS];
        decode_single_reply(CMD_FAN_COOLER_GET_STATUS, &v580_status, &mut r620_status).unwrap();
        assert_eq!(rd32(&r620_status, 0), 1);
        assert_eq!(rd32(&r620_status, 4), 0x3);
        assert_eq!(rd32(&r620_status, 0x0c), 0x202);
        assert_eq!(rd32(&r620_status, 0x14), 1098);
        assert_eq!(rd32(&r620_status, 0x18), 0x4ccd);
        assert_eq!(rd32(&r620_status, 0x40), 0x202);
        assert_eq!(rd32(&r620_status, 0x48), 1171);
    }

    #[test]
    fn pmgr_pwr_policy_info_translates_between_r580_and_r620() {
        assert_eq!(
            target_580_size(CMD_PMGR_PWR_POLICY_GET_INFO, SIZE_620_PMGR_PWR_POLICY_INFO),
            Some(SIZE_580_PMGR_PWR_POLICY_INFO)
        );

        let r620_req = vec![0u8; SIZE_620_PMGR_PWR_POLICY_INFO];
        let mut v580 = vec![0u8; SIZE_580_PMGR_PWR_POLICY_INFO];
        encode_single_req(CMD_PMGR_PWR_POLICY_GET_INFO, &r620_req, &mut v580).unwrap();

        wr32(&mut v580, 0x00, 0x140);
        wr32(&mut v580, 0x04, 0x3ffff);
        wr32(&mut v580, 0x08, 0x10401);
        wr32(&mut v580, 0x10, 0x28186);
        wr32(&mut v580, 0x24, 0x200);
        wr32(&mut v580, 0x28, 0x00ff_ff08);
        // Policy 2 (@ 0x004c + 2 * 228 = 0x0214)
        wr32(&mut v580, 0x0214, 1);
        wr32(&mut v580, 0x022c, 300_000);
        wr32(&mut v580, 0x0240, 0x0c00_072b);
        wr32(&mut v580, 0x0284, 0x100);
        // Policy rel 0 (@ 0x1cdc) and tail (@ 0x215c)
        wr32(&mut v580, 0x1cd8, 0x7bff);
        wr32(&mut v580, 0x1ce0, 0x1000_0000);
        wr32(&mut v580, 0x215c, 0xff);
        wr32(&mut v580, 0x217c, 0x7fff_ffff);

        let mut r620 = vec![0u8; SIZE_620_PMGR_PWR_POLICY_INFO];
        decode_single_reply(CMD_PMGR_PWR_POLICY_GET_INFO, &v580, &mut r620).unwrap();
        assert_eq!(rd32(&r620, 0x00), 0x140);
        assert_eq!(rd32(&r620, 0x04), 0x3ffff);
        assert_eq!(rd32(&r620, 0x2c), 0x28186);
        assert_eq!(rd32(&r620, 0x78), 0x200);
        assert_eq!(rd32(&r620, 0x98), 0x00ff_ff08);
        // Policy 2 (@ 0x00c0 + 2 * 260 = 0x02c8)
        assert_eq!(rd32(&r620, 0x02c8), 1);
        assert_eq!(rd32(&r620, 0x02e0), 300_000);
        assert_eq!(rd32(&r620, 0x02f6), 0x0c00_072b);
        assert_eq!(rd32(&r620, 0x0344), 0x100);
        assert_eq!(rd32(&r620, 0x41cc), 0x7bff);
        assert_eq!(rd32(&r620, 0x41d4), 0x1000_0000);
        assert_eq!(rd32(&r620, 0x4f50), 0xff);
        assert_eq!(rd32(&r620, 0x4f70), 0x7fff_ffff);
        assert_eq!(rd32(&r620, 0x4fa0), 0x3ffff);
        assert_eq!(rd32(&r620, 0x5000), 0x7bff);
    }

    #[test]
    fn pmgr_pwr_monitor_info_translates_between_r580_and_r620() {
        assert_eq!(
            target_580_size(
                CMD_PMGR_PWR_MONITOR_GET_INFO,
                SIZE_620_PMGR_PWR_MONITOR_INFO
            ),
            Some(SIZE_580_PMGR_PWR_MONITOR_INFO)
        );

        let r620_req = vec![0u8; SIZE_620_PMGR_PWR_MONITOR_INFO];
        let mut v580 = vec![0u8; SIZE_580_PMGR_PWR_MONITOR_INFO];
        encode_single_req(CMD_PMGR_PWR_MONITOR_GET_INFO, &r620_req, &mut v580).unwrap();

        wr32(&mut v580, 0x00, 1);
        wr32(&mut v580, 0x08, 0x7abf);
        wr32(&mut v580, 0x14, 0x0000_ffff);
        wr32(&mut v580, 0x18, 100);
        // Channel 0 (@ 0x001c)
        wr32(&mut v580, 0x001c, 0xf501);
        wr32(&mut v580, 0x0028, 0x1000);
        wr32(&mut v580, 0x003c, 0x0002_0100);
        // Channel 1 (@ 0x0158)
        wr32(&mut v580, 0x0158, 0xff05);
        wr32(&mut v580, 0x0174, 40);
        // Channel relationship 0 (@ 0x279c mask, @ 0x27a0 entry 0)
        wr32(&mut v580, 0x279c, 0x301f);
        wr32(&mut v580, 0x27a0, 0x300);

        let mut r620 = vec![0u8; SIZE_620_PMGR_PWR_MONITOR_INFO];
        decode_single_reply(CMD_PMGR_PWR_MONITOR_GET_INFO, &v580, &mut r620).unwrap();
        assert_eq!(rd32(&r620, 0x00), 1);
        assert_eq!(rd32(&r620, 0x08), 0x7abf);
        assert_eq!(rd32(&r620, 0x14), 0xff00_ffff);
        assert_eq!(rd32(&r620, 0x18), 0x0064_00ff);
        assert_eq!(rd32(&r620, 0x001c), 0xf501);
        assert_eq!(rd32(&r620, 0x002c), 0x1000);
        assert_eq!(rd32(&r620, 0x0048), 0x0002_0100);
        assert_eq!(rd32(&r620, 0x0164), 0xff05);
        assert_eq!(rd32(&r620, 0x0184), 40);
        assert_eq!(rd32(&r620, 0xa41c), 0x301f);
        assert_eq!(rd32(&r620, 0xa420), 0x300);
        assert_eq!(rd32(&r620, 0xd3f0), 1);
        assert_eq!(rd32(&r620, 0xd410), 0x7abf);
        assert_eq!(rd32(&r620, 0xd430), 0x301f);
    }

    #[test]
    fn nvlink_platform_info_and_remapped_banks_r620_compat() {
        // 0x2080_3083: 40 B (620) <-> 39 B (580), identical prefix + trailing zeroed `flags`.
        assert_eq!(
            target_580_size(CMD_NVLINK_GET_PLATFORM_INFO, SIZE_620_NVLINK_PLATFORM_INFO),
            Some(SIZE_580_NVLINK_PLATFORM_INFO)
        );
        assert_eq!(
            target_580_size(CMD_NVLINK_GET_PLATFORM_INFO, SIZE_580_NVLINK_PLATFORM_INFO),
            None
        );
        let mut r620_req = vec![0u8; SIZE_620_NVLINK_PLATFORM_INFO];
        r620_req[39] = 0x5a;
        let mut v580 = vec![0u8; SIZE_580_NVLINK_PLATFORM_INFO];
        encode_single_req(CMD_NVLINK_GET_PLATFORM_INFO, &r620_req, &mut v580).unwrap();
        for (i, b) in v580.iter_mut().enumerate() {
            *b = (i as u8).wrapping_add(1);
        }
        let mut r620_out = vec![0xffu8; SIZE_620_NVLINK_PLATFORM_INFO];
        decode_single_reply(CMD_NVLINK_GET_PLATFORM_INFO, &v580, &mut r620_out).unwrap();
        assert_eq!(&r620_out[..39], &v580[..39]);
        assert_eq!(r620_out[39], 0);

        // 0x2080_1361 (8,208 B) is reported unsupported (0x56) rather than invalid argument on 580.
        assert!(is_unsupported_r620_control_on_580(
            CMD_FB_GET_REMAPPED_BANKS,
            SIZE_620_FB_REMAPPED_BANKS
        ));
        assert!(!is_unsupported_r620_control_on_580(
            CMD_FB_GET_REMAPPED_BANKS,
            16
        ));
    }
}
