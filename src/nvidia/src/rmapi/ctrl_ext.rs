//! Extended REA-derived RM control handlers (Device `0x0080xxxx` and Subdevice `0x2080xxxx`)
//! matching NVIDIA 580.178.04 (`nv-kernel.o_binary`) on GV100 (Tesla V100).
//!
//! Every handler here was decompiled from `nv-kernel.o_binary` via REA and cross-checked
//! against the original GV100 object state in Unicorn. All handlers and [`dispatch`] are
//! `#[inline(never)]` so kernel stack usage stays well below the 1,024-byte limit, and
//! buffer clears use `core::hint::black_box(0)` so LLVM emits zero `memset`/`memcpy` calls.
use crate::le::idx::{put_u16, put_u32, put_u64, u16 as get_u16, u32 as get_u32};
use crate::rmapi::ctrl_common::{zero_and_return, zero_slice};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

// ---------------------------------------------------------------------------
// Device (`0x0080xxxx`) control IDs
// ---------------------------------------------------------------------------
/// `_nv022143rm` (12 B): copies 3 u32s from `bif+0xbc8/+0xbcc/+0xbd0`
/// ([`dev_bif_get_pcie_power_control_mask`]).
pub const CMD_DEV_BIF_GET_PCIE_POWER_CONTROL_MASK: u32 = 0x0080_0106;
/// `_nv022208rm` -> `_nv030737rm` (12 B): `gpu+0x92c == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_DEV_GPU_GET_VIRTUALIZATION_SWITCH: u32 = 0x0080_028c;
/// `_nv022149rm` (32 B): `hdcp+0x2e8 == 0` on GV100 -> `INVALID_DEVICE` (`0x26`).
pub const CMD_DEV_CIPHER_AES_ENCRYPT: u32 = 0x0080_1201;
/// `_nv022153rm` (16 B): `hdcp+0x2e8 == 0` on GV100 -> `INVALID_DEVICE` (`0x26`).
pub const CMD_DEV_CIPHER_SESSION_KEY: u32 = 0x0080_1202;
/// `_nv022152rm` (4 B): reads `hdcp+0x2e8..0x2ec` flags -> writes `0u32`, returns `OK`.
pub const CMD_DEV_CIPHER_SESSION_KEY_STATUS: u32 = 0x0080_1205;
/// `_nv022162rm` (12 B): validates `size == 8` else `INVALID_ARGUMENT`, zeroes `[4..12]`,
/// sets the chip's DMA cap bits at byte 4 ([`dma_caps`]), returns `OK`.
pub const CMD_DEV_DMA_GET_CAPS: u32 = 0x0080_180d;
/// `_nv022156rm` (4 B): if `*param == 0` sets `device+0x1b8 |= 1` and returns `OK`, else `NOT_SUPPORTED`.
pub const CMD_DEV_DMA_SET_DEFAULT_VASPACE: u32 = 0x0080_1810;

// ---------------------------------------------------------------------------
// Subdevice (`0x2080xxxx`) control IDs
// ---------------------------------------------------------------------------
// GPU (`0x208001xx`)
/// `_nv057848rm` (8 B): `gpu+0x2360 == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_GPU_GET_ENGINE_PARTNER_LIST_2360: u32 = 0x2080_017e;
/// `_nv057809rm` (16 B): `gpu+0x52f8 == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_GPU_GET_COMPUTE_SWIZZLE_ID: u32 = 0x2080_0196;
/// `_nv057846rm` (16 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_GPU_UNSUPPORTED_01B1: u32 = 0x2080_01b1;
/// `_nv057991rm` (32 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_GPU_UNSUPPORTED_01E3: u32 = 0x2080_01e3;
/// `_nv057784rm` (4 B): `gpu+0x543e == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_GPU_SET_POWER_FEATURE_543E: u32 = 0x2080_01eb;
/// `_nv058025rm` (8 B): `gpu+0x9b8 == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_GPU_GET_STATE_9B8_F4: u32 = 0x2080_01f4;
/// `_nv058033rm` (0 B): `gpu+0x9b8 == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_GPU_EXEC_9B8_F6: u32 = 0x2080_01f6;
/// `_nv058034rm` (0 B): `gpu+0x9b8 == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_GPU_EXEC_9B8_F7: u32 = 0x2080_01f7;
/// `_nv058030rm` (1 B): `gpu+0x9b8 == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_GPU_SET_9B8_F8: u32 = 0x2080_01f8;
/// `_nv058029rm` (0 B): `gpu+0x9b8 == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_GPU_RESET_9B8_F9: u32 = 0x2080_01f9;

// TIMER (`0x208004xx`)
/// `_nv058658rm` (0 B): cancels armed timer callback (no-op `OK` when unarmed).
pub const CMD_TIMER_CANCEL: u32 = 0x2080_0402;

// CIPHER (`0x208009xx`)
/// `_nv057502rm` (32 B): `hdcp+0x2e8 == 0` on GV100 -> `INVALID_DEVICE` (`0x26`).
pub const CMD_CIPHER_AES_ENCRYPT: u32 = 0x2080_0901;
/// `_nv057505rm` (16 B): `hdcp+0x2e8 == 0` on GV100 -> `INVALID_DEVICE` (`0x26`).
pub const CMD_CIPHER_SESSION_KEY: u32 = 0x2080_0902;
/// `_nv057504rm` (4 B): reads `hdcp+0x2e8..0x2ec` flags -> writes `0u32`, returns `OK`.
pub const CMD_CIPHER_SESSION_KEY_STATUS: u32 = 0x2080_0905;

// INTERNAL (`0x20800axx`)
/// `_nv057596rm` (36 B): `disp (gpu+0x1f70) == 0` on headless GV100 -> `NOT_SUPPORTED`.
pub const CMD_INTERNAL_DISP_0A01: u32 = 0x2080_0a01;
/// `_nv058065rm` (1 B): reads `nvlink+0x306d0` (`0` on GV100), returns `OK`.
pub const CMD_INTERNAL_NVLINK_GET_306D0: u32 = 0x2080_0a29;
/// `_nv058104rm` (0 B): `perf+0x1ff8 == 0` on GV100 -> `INVALID_STATE` (`0x40`).
pub const CMD_INTERNAL_PERF_CHECK_1FF8: u32 = 0x2080_0a45;
/// `_nv057595rm` (4 B): `disp (gpu+0x1f70) == 0` on headless GV100 -> `NOT_SUPPORTED`.
pub const CMD_INTERNAL_DISP_0A4B: u32 = 0x2080_0a4b;
/// `_nv058146rm` (6 B): exact u16 ID lookup table -> writes `0x0301` or `0x0201` at `[4..6]`, returns `OK`.
pub const CMD_INTERNAL_LOOKUP_DEVID_0A55: u32 = 0x2080_0a55;
/// `_nv058144rm` (2056 B): `gpu+0x2360 == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_INTERNAL_2360_0A57: u32 = 0x2080_0a57;
/// `_nv058145rm` (2112 B): zeroes 2112 bytes, returns `NOT_SUPPORTED`.
pub const CMD_INTERNAL_ZERO_UNSUP_0A5C: u32 = 0x2080_0a5c;
/// `_nv058092rm` (16 B): stores u64 in `nvlink+0x30558[idx]`, returns `OK`.
pub const CMD_INTERNAL_NVLINK_SET_30558: u32 = 0x2080_0a7d;
/// `_nv058100rm` (16 B): writes 10 bytes from `perf+0x8f1f0/+0x355/+0x353` (0 on GV100), returns `OK`.
pub const CMD_INTERNAL_PERF_GET_8F1F0: u32 = 0x2080_0a80;
/// `_nv058066rm` (32 B): `nvlink+0x830[idx] == 0` on GV100 -> `INVALID_ARGUMENT`.
pub const CMD_INTERNAL_NVLINK_GET_830: u32 = 0x2080_0a8e;
/// `_nv058088rm` (1 B): stores byte at `nvlink+0x809`, returns `OK`.
pub const CMD_INTERNAL_NVLINK_SET_809: u32 = 0x2080_0a96;
/// `_nv058094rm` (8 B): scans `perf+0x8aa2c[0..512]`, returns `OK`.
pub const CMD_INTERNAL_PERF_CLEAR_8AA2C: u32 = 0x2080_0aa1;
/// `_nv057383rm` (2 B): writes `bif+0x95c, bif+0x96e` (`[0, 0]` on GV100), returns `OK`.
pub const CMD_INTERNAL_BIF_GET_95C: u32 = 0x2080_0ab0;
/// `_nv058720rm` (9220 B): `gsp (gpu+0x23b8) == 0` on GV100 -> `INVALID_STATE` (`0x40`).
pub const CMD_INTERNAL_GSP_GET_LOG_0ADA: u32 = 0x2080_0ada;
/// `_nv057915rm` (16 B): unconditionally returns `OK`.
pub const CMD_INTERNAL_NOOP_0AE4: u32 = 0x2080_0ae4;
/// `_nv058024rm` (8 B): unconditionally returns `OK`.
pub const CMD_INTERNAL_NOOP_0AE9: u32 = 0x2080_0ae9;
/// `_nv057993rm` (0 B): `disp (gpu+0x1f70) == 0` on headless GV100 -> `NOT_SUPPORTED`.
pub const CMD_INTERNAL_DISP_0AF0: u32 = 0x2080_0af0;
/// `_nv058056rm` (96 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_INTERNAL_UNSUP_0AFA: u32 = 0x2080_0afa;

// FIFO (`0x208011xx`) & GR (`0x208012xx`)
/// `_nv057690rm` (132 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_FIFO_UNSUP_1103: u32 = 0x2080_1103;
/// `_nv058153rm` (16 B): forwards directly to `0x20800ae4` -> unconditionally returns `OK`.
pub const CMD_GR_NOOP_123A: u32 = 0x2080_123a;

// FB (`0x208013xx`)
/// `_nv057746rm` (32 B): writes `[0x18u64, 0x10u64, 0x20u64, flags_u32]` (`flags=0` on GV100), returns `OK`.
pub const CMD_FB_GET_COMPRESSION_CAPS_1352: u32 = 0x2080_1352;
/// `_nv057657rm` (16 B): `sys+0x7e == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_FB_UNSUP_1361: u32 = 0x2080_1361;

// MC (`0x208017xx`) & BUS (`0x208018xx`)
/// `_nv058220rm` (56 B): copies 56 bytes from `mc+0x1608` (zero on GV100), returns `OK`.
pub const CMD_MC_GET_PRIV_INFO_170F: u32 = 0x2080_170f;
/// `_nv057416rm` (640 B): writes `0u8` terminator at `params[0]` when list empty, returns `OK`.
pub const CMD_BUS_GET_PEX_UTIL_LIST_1821: u32 = 0x2080_1821;

// VOLT (`0x208026xx`) & LPWR (`0x208028xx`)
/// `_nv058697rm` (20 B): copies 20 bytes from `volt+0x6b0..0x6c7` (zero on GV100), returns `OK`.
pub const CMD_VOLT_GET_RAIL_INFO_2605: u32 = 0x2080_2605;
/// `_nv058605rm` (56 B): zeroes 56 bytes and copies `volt+0xaec..0xbb4` (zero on GV100), returns `OK`.
pub const CMD_VOLT_GET_DEVICE_INFO_2620: u32 = 0x2080_2620;
/// `_nv058214rm` (4 B): `lpwr+0x27e == 0` on GV100 -> writes `0u32`, returns `OK`.
pub const CMD_LPWR_GET_STATE_2806: u32 = 0x2080_2806;

// NVLINK (`0x208030xx`) — 42 controls verified on GV100 (`OBJNVLINK` slots `0x5a8..0x6e8`
// are all `mov eax, 0x56; ret` on GV100, and `0x20803085` checks `knvlink == 0` -> `0x56`).
pub const CMD_NVLINK_UNSUP_3047: u32 = 0x2080_3047;
pub const CMD_NVLINK_UNSUP_3053: u32 = 0x2080_3053;
pub const CMD_NVLINK_UNSUP_3054: u32 = 0x2080_3054;
pub const CMD_NVLINK_UNSUP_3055: u32 = 0x2080_3055;
pub const CMD_NVLINK_UNSUP_3056: u32 = 0x2080_3056;
pub const CMD_NVLINK_UNSUP_305C: u32 = 0x2080_305c;
pub const CMD_NVLINK_UNSUP_305E: u32 = 0x2080_305e;
pub const CMD_NVLINK_UNSUP_305F: u32 = 0x2080_305f;
pub const CMD_NVLINK_UNSUP_3061: u32 = 0x2080_3061;
pub const CMD_NVLINK_UNSUP_3062: u32 = 0x2080_3062;
pub const CMD_NVLINK_UNSUP_3064: u32 = 0x2080_3064;
pub const CMD_NVLINK_UNSUP_3065: u32 = 0x2080_3065;
pub const CMD_NVLINK_UNSUP_3066: u32 = 0x2080_3066;
pub const CMD_NVLINK_UNSUP_3068: u32 = 0x2080_3068;
pub const CMD_NVLINK_UNSUP_3069: u32 = 0x2080_3069;
pub const CMD_NVLINK_UNSUP_306A: u32 = 0x2080_306a;
pub const CMD_NVLINK_UNSUP_306B: u32 = 0x2080_306b;
pub const CMD_NVLINK_UNSUP_306C: u32 = 0x2080_306c;
pub const CMD_NVLINK_UNSUP_306D: u32 = 0x2080_306d;
pub const CMD_NVLINK_UNSUP_306E: u32 = 0x2080_306e;
pub const CMD_NVLINK_UNSUP_306F: u32 = 0x2080_306f;
pub const CMD_NVLINK_UNSUP_3070: u32 = 0x2080_3070;
pub const CMD_NVLINK_UNSUP_3071: u32 = 0x2080_3071;
pub const CMD_NVLINK_UNSUP_3072: u32 = 0x2080_3072;
pub const CMD_NVLINK_UNSUP_3073: u32 = 0x2080_3073;
pub const CMD_NVLINK_UNSUP_3075: u32 = 0x2080_3075;
pub const CMD_NVLINK_UNSUP_3076: u32 = 0x2080_3076;
pub const CMD_NVLINK_UNSUP_3077: u32 = 0x2080_3077;
pub const CMD_NVLINK_UNSUP_3078: u32 = 0x2080_3078;
pub const CMD_NVLINK_UNSUP_3079: u32 = 0x2080_3079;
pub const CMD_NVLINK_UNSUP_307A: u32 = 0x2080_307a;
pub const CMD_NVLINK_UNSUP_307B: u32 = 0x2080_307b;
pub const CMD_NVLINK_UNSUP_307C: u32 = 0x2080_307c;
pub const CMD_NVLINK_UNSUP_307D: u32 = 0x2080_307d;
pub const CMD_NVLINK_UNSUP_307E: u32 = 0x2080_307e;
pub const CMD_NVLINK_UNSUP_307F: u32 = 0x2080_307f;
pub const CMD_NVLINK_UNSUP_3080: u32 = 0x2080_3080;
pub const CMD_NVLINK_UNSUP_3085: u32 = 0x2080_3085;
pub const CMD_NVLINK_UNSUP_3090: u32 = 0x2080_3090;
pub const CMD_NVLINK_UNSUP_3093: u32 = 0x2080_3093;
pub const CMD_NVLINK_UNSUP_3094: u32 = 0x2080_3094;
pub const CMD_NVLINK_UNSUP_3096: u32 = 0x2080_3096;

// ECC (`0x208034xx`), GSP (`0x208036xx`), VGPU (`0x208040xx`)
/// `_nv057616rm` (32 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_ECC_UNSUP_3403: u32 = 0x2080_3403;
/// `_nv057958rm` (88 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_GSP_UNSUP_3602: u32 = 0x2080_3602;
/// `_nv057847rm` (40 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_GSP_UNSUP_3603: u32 = 0x2080_3603;
/// `_nv058210rm` (1040 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_GSP_UNSUP_3604: u32 = 0x2080_3604;
/// `_nv058666rm` (6616 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_VGPU_UNSUP_4001: u32 = 0x2080_4001;
/// `_nv058678rm` (1 B): stores global vGPU byte and returns `OK`.
pub const CMD_VGPU_SET_FLAG_400B: u32 = 0x2080_400b;

// THERM (`0x208085xx`) & BIOS (`0x208088xx`)
/// `_nv058645rm` (4 B): writes `0u32`, returns `OK`.
pub const CMD_THERM_GET_ZERO_8524: u32 = 0x2080_8524;
/// `_nv057392rm` (624 B): copies 624 bytes from `vbios+0xfdc` (zero on GV100), returns `OK`.
pub const CMD_BIOS_GET_TABLE_880A: u32 = 0x2080_880a;
/// `_nv057405rm` (49 B): `vbios+0x12ce == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_BIOS_GET_BOARD_880F: u32 = 0x2080_880f;

// PERF (`0x2080a0xx` / `0x2080e0xx`), PMGR (`0x2080a6xx`), LPWR (`0x2080a7xx`)
/// `_nv058405rm` (900 B): writes `0u8` count at `params[0]`, returns `OK`.
pub const CMD_PERF_GET_MON_A029: u32 = 0x2080_a029;
/// `_nv058383rm` -> `_nv050422rm` (2 B): GV100 perf caps (`0x02` when `flag==0`, `b & 0xfa` when `flag!=0`).
pub const CMD_PERF_GET_CAPS_A02E: u32 = 0x2080_a02e;
/// `_nv058407rm` (20 B): copies the PERF TEST SPEC record (`perf+0x88198`) to bytes 0-5 and 8-19.
pub const CMD_PERF_GET_INFO_A034: u32 = 0x2080_a034;
/// `_nv058508rm` (56 B): `perf+0x8da2c == 0` on GV100 -> `NOT_SUPPORTED`.
pub const CMD_PERF_GET_INFO_A06D: u32 = 0x2080_a06d;
/// `_nv058411rm` (12 B): copies 12 bytes from `perf+0x8e600/+0x8e604` (zero on GV100), returns `OK`.
pub const CMD_PERF_GET_LIMITS_A088: u32 = 0x2080_a088;
/// `_nv058549rm` (4120 B): unconditionally returns `0xffff` (`UNKNOWN_ESCAPE` / `NV_ERR_GENERIC`).
pub const CMD_PERF_GENERIC_A0B2: u32 = 0x2080_a0b2;
/// `_nv058457rm` (8 B): validates `params[4..8]` in `{3, 9}` else `INVALID_ARGUMENT`; on GV100 `NOT_SUPPORTED`.
pub const CMD_PERF_SET_LIMIT_E0D0: u32 = 0x2080_e0d0;
/// `_nv058567rm` (28 B): if `params[0..4] >= 6` sets `params[4..8] = 1` and returns `OK`.
pub const CMD_PMGR_QUERY_A635: u32 = 0x2080_a635;
/// `_nv058610rm` (8 B): writes `u64::from(*(u32*)(gpu+0x6b40))`, returns `OK` ([`lpwr_get_feature_a709`]).
pub const CMD_LPWR_GET_FEATURE_A709: u32 = 0x2080_a709;
/// `_nv057751rm` (32 B): 4 `(idx, val)` pairs; if any `idx > 3` returns `INVALID_ARGUMENT`, else writes `0` to `val`.
pub const CMD_LPWR_GET_COUNTERS_A70C: u32 = 0x2080_a70c;

// MISC (`0x2080c6xx`, `0x2080c7xx`, `0x2080e6xx`, `0x2080e8xx`)
/// `_nv057756rm` (536 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_MISC_UNSUP_C602: u32 = 0x2080_c602;
/// `_nv057755rm` (20 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_MISC_UNSUP_C603: u32 = 0x2080_c603;
/// `_nv058625rm` (536 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_MISC_UNSUP_C722: u32 = 0x2080_c722;
/// `_nv058557rm` (96 B): unconditionally returns `NOT_SUPPORTED`.
pub const CMD_MISC_UNSUP_E636: u32 = 0x2080_e636;
/// `_nv058211rm` (24 B): clears `[0..16]` and `[17..21]` (preserving byte 16 `bReset` and padding `[21..24]`), returns `OK`.
pub const CMD_MISC_GET_STATS_E805: u32 = 0x2080_e805;

// ---------------------------------------------------------------------------
// Low-level helpers (no memcpy/memset/SIMD)
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Individual `#[inline(never)]` handlers
// ---------------------------------------------------------------------------

/// `0x0080180d` (`_nv022162rm`): validates `*param == 8`, zeroes `[4..12]`, then stores
/// `caps` ([`dma_caps`] of the GPU's chip index) in byte 4.
#[inline(never)]
pub fn dev_dma_get_caps(params: &mut [u8], caps: u8) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) != 8 {
        return status::INVALID_ARGUMENT;
    }
    zero_slice(&mut params[4..12]);
    params[4] = caps;
    status::OK
}

/// Byte 0 of the `0x0080180d` caps table for a chip index, as 580.178.04 builds it.
///
/// The OBJDMA property initializer `_nv005860rm` sets four flags from the chip index
/// (`group = index >> 5`, `bit = index & 0x1f`), and `_nv022162rm` turns each set flag into one
/// cap bit (`reports/dma-caps-rea/`):
///
/// | Flag | Cap bit | Group 0 | Groups 1, 2 | Group 3+ |
/// |---|---|---|---|---|
/// | +0x12d | `0x01` `32BIT_POINTER_ENFORCED` | mask `0xff000000` | same as +0x12b | 0 |
/// | +0x12a | `0x04` `SHADER_ACCESS_SUPPORTED` | mask `0x1f000000` | 0 | 0 |
/// | +0x12b | `0x08` `SPARSE_VIRTUAL_SUPPORTED` | mask `0xfc000000` | `0xf9f8ffef`, `0xfe6` | 0 |
/// | +0x12f | `0x10` `MULTIPLE_VA_SPACES_SUPPORTED` | 1 | 1 | 1 |
///
/// GM107/GM108 (`0x18`, `0x19`) give `0x15`, GM200/GM204/GM206 (`0x1a..=0x1c`) `0x1d`,
/// GP100..GP108 and GV100 (`0x1d..=0x23`) `0x19`. A flag the initializer leaves alone stays 0
/// from the zeroed object. The registry key `RMMmuMemoryMap` (`_nv026097rm`) can later rewrite
/// +0x12d; it is not modelled.
pub const fn dma_caps(chip_index: u32) -> u8 {
    let bit = chip_index & 0x1f;
    let (pointer_32bit, shader_access, sparse) = match chip_index >> 5 {
        0 => (
            (0xff00_0000u32 >> bit) & 1,
            (0x1f00_0000u32 >> bit) & 1,
            (0xfc00_0000u32 >> bit) & 1,
        ),
        1 => {
            let sparse = (0xf9f8_ffefu32 >> bit) & 1;
            (sparse, 0, sparse)
        }
        2 => {
            let sparse = (0x0fe6u32 >> bit) & 1;
            (sparse, 0, sparse)
        }
        _ => (0, 0, 0),
    };
    (pointer_32bit as u8) | ((shader_access as u8) << 2) | ((sparse as u8) << 3) | 0x10
}

/// Chip index the `0x0080180d` reply is built for when the GPU's own index is not resolved (no
/// GPU facts, or a chip outside the Maxwell/Pascal profiles): GV100, `0x23`. This keeps the reply
/// those GPUs had before the reply became per chip (`0x19`).
pub const DMA_CAPS_DEFAULT_CHIP_INDEX: u32 = 0x23;

/// `0x00801810` (`_nv022156rm`): returns `OK` when `*param == 0`, else `NOT_SUPPORTED`.
#[inline(never)]
pub fn dev_dma_set_default_vaspace(params: &[u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::NOT_SUPPORTED
    }
}

/// `pciePowerControlMask` bit 31, `NOT_IN_REGISTRY` (public `nvrm_registry.h`).
pub const PCIE_POWER_CONTROL_NOT_IN_REGISTRY: u32 = 0x8000_0000;

/// `0x00800106` (`_nv022143rm`): `pciePowerControlMask`, `...IdentifiedKeyOrder` and
/// `...IdentifiedKeyLocation` from OBJBIF+0xbc8/+0xbcc/+0xbd0, returns `OK`.
///
/// OBJBIF StateInitLocked (`_nv017792rm`) sets bit 31 of +0xbc8 on every chip, then looks up the
/// `PCIEPowerControl` key (three names, four sources) and the SBIOS key `RMSbiosEnableASPMDT`. A
/// found key replaces +0xbc8 with its value and stores the name and source codes in +0xbcc and
/// +0xbd0; with nothing found the fields stay `[0x8000_0000, 0, 0]` (`reports/pcie-power-control-rea/`).
/// nvdriver does not read these keys, so it answers the nothing-found reply.
#[inline(never)]
pub fn dev_bif_get_pcie_power_control_mask(params: &mut [u8]) -> NvStatus {
    let st = zero_and_return(params, 12, status::OK);
    if st == status::OK {
        put_u32(params, 0, PCIE_POWER_CONTROL_NOT_IN_REGISTRY);
    }
    st
}

/// `0x20800a55` (`_nv058146rm`): exact 44-entry (`0x0301`) + 8-entry (`0x0201`) u16 ID lookup.
#[inline(never)]
pub fn internal_lookup_devid_0a55(params: &mut [u8]) -> NvStatus {
    if params.len() < 6 {
        return status::INVALID_PARAM_STRUCT;
    }
    const GROUP_301: [u16; 44] = [
        0x461f, 0x462f, 0x463f, 0x466e, 0xa76d, 0xa73e, 0x7ec7, 0x7ec6, 0x7ec5, 0x7eb5, 0x7ec4,
        0x7eb4, 0x7ec3, 0x7ec2, 0x7eb2, 0x9a2d, 0x9a2b, 0x9a29, 0x9a27, 0x9a25, 0x9a23, 0x9a21,
        0x9a1f, 0x9a1d, 0x9a1b, 0x8a17, 0x8a0d, 0x8a23, 0x8a21, 0x8a1f, 0x8a1d, 0x1136, 0x1133,
        0x15ef, 0x15e7, 0x15ea, 0x15da, 0x15d3, 0x15c0, 0x1576, 0x1578, 0x5786, 0x57a4, 0x5780,
    ];
    const GROUP_201: [u16; 8] = [
        0x1513, 0x1549, 0x151b, 0x1569, 0x1567, 0x156b, 0x157e, 0x156d,
    ];
    params[4] = 0;
    let id = get_u16(params, 0);
    let mut i = 0;
    while i < GROUP_301.len() {
        if GROUP_301[i] == id {
            put_u16(params, 4, 0x0301);
            return status::OK;
        }
        i += 1;
    }
    let mut j = 0;
    while j < GROUP_201.len() {
        if GROUP_201[j] == id {
            put_u16(params, 4, 0x0201);
            return status::OK;
        }
        j += 1;
    }
    status::OK
}

/// `0x20801352` (`_nv057746rm`): writes `[0x18u64, 0x10u64, 0x20u64, 0u32]`, returns `OK`.
#[inline(never)]
pub fn fb_get_compression_caps_1352(params: &mut [u8]) -> NvStatus {
    if params.len() < 32 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u64(params, 0, 0x18);
    put_u64(params, 8, 0x10);
    put_u64(params, 16, 0x20);
    put_u32(params, 24, 0);
    status::OK
}

/// `0x2080a02e` (`_nv058383rm` -> `_nv050422rm`): GV100 perf caps (`0x02` when `params[1]==0`,
/// `params[0] & 0xfa` when `params[1]!=0`).
#[inline(never)]
pub fn perf_get_caps_a02e(params: &mut [u8]) -> NvStatus {
    if params.len() < 2 {
        return status::INVALID_PARAM_STRUCT;
    }
    if params[1] == 0 {
        params[0] = 0x02;
    } else {
        params[0] &= 0xfa;
    }
    status::OK
}

/// `0x2080e0d0` (`_nv058457rm`): validates `params[4..8]` in `{3, 9}` else `INVALID_ARGUMENT`;
/// returns `NOT_SUPPORTED` on GV100 (`perf+0x12c2[idx] == -1`).
#[inline(never)]
pub fn perf_set_limit_e0d0(params: &[u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    let idx = get_u32(params, 4);
    if idx != 3 && idx != 9 {
        return status::INVALID_ARGUMENT;
    }
    status::NOT_SUPPORTED
}

/// `0x2080a635` (`_nv058567rm`): if `*param >= 6` sets `params[4..8] = 1` and returns `OK`.
#[inline(never)]
pub fn pmgr_query_a635(params: &mut [u8]) -> NvStatus {
    if params.len() < 28 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) >= 6 {
        put_u32(params, 4, 1);
    }
    status::OK
}

/// `0x2080a70c` (`_nv057751rm`): 4 `(idx, val)` pairs; if any `idx > 3` returns `INVALID_ARGUMENT`,
/// else writes `0u32` to `val` (matching `gpu+0x69ec[idx]` on GV100) and returns `OK`.
#[inline(never)]
pub fn lpwr_get_counters_a70c(params: &mut [u8]) -> NvStatus {
    if params.len() < 32 {
        return status::INVALID_PARAM_STRUCT;
    }
    let mut off = 0;
    while off < 32 {
        if get_u32(params, off) > 3 {
            return status::INVALID_ARGUMENT;
        }
        put_u32(params, off + 4, 0);
        off += 8;
    }
    status::OK
}

/// `0x2080e805` (`_nv058211rm`): clears `[0..16]` and `[17..21]` (leaving byte 16 `bReset`
/// and trailing padding `[21..24]` untouched), returns `OK`.
#[inline(never)]
pub fn misc_get_stats_e805(params: &mut [u8]) -> NvStatus {
    if params.len() < 24 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(&mut params[0..16]);
    zero_slice(&mut params[17..21]);
    status::OK
}

/// `0x20800a80` (`_nv058100rm`): writes `perf+0x8f1f0` (8 bytes = 0), `perf+0x355`
/// (byte 8 = 0), and `perf+0x353` (byte 9 = `sli_gpu_boost_sync`), leaving bytes
/// 10..16 untouched, and returns `OK`.
#[inline(never)]
pub fn internal_perf_get_8f1f0(params: &mut [u8], sli_gpu_boost_sync: u8) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(&mut params[0..9]);
    params[9] = sli_gpu_boost_sync;
    status::OK
}

/// Default `perf+0x353` (`SLI_GPU_BOOST_SYNC`) as stock 580.178.04's property initializer
/// `_nv005850rm` sets it for discrete Maxwell, Pascal, and Volta GPUs (before any
/// `RmSliGpuBoostSyncOverride` registry override):
/// - Group 0 (`0xff000000`, indices 24..=31): GM107/GM108, GM200/GM204/GM206, GP100/GP102/GP104 -> 1
/// - Group 1 (index 35 explicit + `0xf9f8ffef`): GP106/GP107/GP108, GV100 -> 1
/// - Tegra (`0x120:0xb`, `0x130:0xb`, `0x140:0xb`), GSP-RM chips, or unknown facts -> 0.
pub const fn perf_sli_gpu_boost_sync_default(architecture: u32, implementation: u32) -> u8 {
    match (architecture, implementation) {
        (0x110, 7 | 8) | (0x120, 0 | 4 | 6) | (0x130, 0 | 2 | 4 | 6 | 7 | 8) | (0x140, 0) => 1,
        _ => 0,
    }
}

/// `0x2080a034` (`_nv058407rm`): fills bytes 0-5 and 8-19 from the VBIOS PERF TEST SPEC
/// record and leaves the 2-byte padding at 6-7 untouched, as stock does; returns `OK`.
/// Without a record (no table, a malformed one, or no GPU facts) the fields are 0.
/// Stock reply verified on hardware by SAFry76 (#1382): Quadro K1200 populated, Tesla M10 zero.
#[inline(never)]
pub fn perf_get_info_a034(
    params: &mut [u8],
    spec: Option<&crate::rmapi::nvml_ctrl::PerfTestSpec>,
) -> NvStatus {
    if params.len() < 20 {
        return status::INVALID_PARAM_STRUCT;
    }
    match spec {
        Some(spec) => {
            crate::le::idx::copy(&mut params[0..6], &spec.reply[0..6]);
            crate::le::idx::copy(&mut params[8..20], &spec.reply[8..20]);
        }
        None => {
            zero_slice(&mut params[0..6]);
            zero_slice(&mut params[8..20]);
        }
    }
    status::OK
}

/// `0x0080028c` (`_nv022208rm` -> `_nv030737rm`, `NV0080_CTRL_CMD_GPU_GET_SPARSE_TEXTURE_COMPUTE_MODE`,
/// 12 bytes = `defaultSetting`, `currentSetting`, `pendingSetting`):
/// - `_nv005825rm` sets `gpu+0x92c = 1` for discrete Maxwell (`0x1f000000`: GM107/GM108,
///   GM200/GM204/GM206) and `0` for all other chips.
/// - `_nv040636rm` keeps `gpu+0x92c = 1` iff `max(ceil_mib(fb_bytes), 128) * 1024 > 0x3e87f`
///   (i.e. `ceil_mib(fb_bytes) >= 251`, > 250 MiB).
/// - When enabled with default `gpu+0x965 == 0` and no `RMOptimizeComputeOrSparseTex` override,
///   `_nv030737rm` writes `[1, 1, 1]` (`COMPUTE`) and returns `OK`; otherwise returns
///   `NOT_SUPPORTED` (`0x56`) without modifying `params`.
#[inline(never)]
pub fn dev_gpu_get_sparse_texture_compute_mode(
    params: &mut [u8],
    architecture: u32,
    implementation: u32,
    fb_size_bytes: u64,
) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    let is_maxwell = matches!(
        (architecture, implementation),
        (0x110, 7 | 8) | (0x120, 0 | 4 | 6)
    );
    let fb_mib = (fb_size_bytes.saturating_add(0xfffff) >> 20).max(0x80);
    if !is_maxwell || fb_mib.saturating_mul(0x400) <= 0x3e87f {
        return status::NOT_SUPPORTED;
    }
    put_u32(params, 0, 1);
    put_u32(params, 4, 1);
    put_u32(params, 8, 1);
    status::OK
}

/// `0x2080a709` (`_nv058610rm`): `u64::from(*(u32*)(gpu+0x6b40))`, then `OK`.
///
/// GPU+`0x6b40` is set once, by GPU HAL slot `0x688`, which the slot `0xb0` routine
/// `_nv031221rm` calls first. The HAL binder `_nv005982rm` installs `_nv030840rm`
/// (`movl $0x7a1200`, 8,000,000) for chip indices `0x18..=0x1c` (Maxwell) and `_nv030841rm`
/// (`movl $0x1312d00`, 20,000,000) for `0x1d..=0x23` (Pascal and GV100), with nothing else
/// writing the field (`reports/lpwr-a709-rea/`). `value` is that word for the GPU, or 0 where it is
/// not established (no GPU facts, or a GSP-RM chip), which was the reply before.
#[inline(never)]
pub fn lpwr_get_feature_a709(params: &mut [u8], value: u32) -> NvStatus {
    let st = zero_and_return(params, 8, status::OK);
    if st == status::OK {
        put_u64(params, 0, u64::from(value));
    }
    st
}

/// GPU+`0x6b40` as stock 580.178.04 sets it, by `PMC_BOOT_0` architecture and implementation
/// (`GpuFacts::arch`), for the discrete chips whose HAL index was resolved: 8,000,000 for
/// GM107/GM108 (`0x110`: 7, 8) and GM200/GM204/GM206 (`0x120`: 0, 4, 6); 20,000,000 for
/// GP100..GP108 (`0x130`: 0, 2, 4, 6, 7, 8) and GV100 (`0x140`: 0). 0 for anything else,
/// Tegra parts and GSP-RM chips included, where it is not derived.
pub const fn lpwr_a709_value(architecture: u32, implementation: u32) -> u32 {
    match (architecture, implementation) {
        (0x110, 7 | 8) | (0x120, 0 | 4 | 6) => 8_000_000,
        (0x130, 0 | 2 | 4 | 6 | 7 | 8) | (0x140, 0) => 20_000_000,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------
// Unified `#[inline(never)]` dispatcher
// ---------------------------------------------------------------------------

/// Dispatch an extended REA-verified RM control. Returns `Some(status)` if handled here,
/// or `None` if the command is not in this module.
#[inline(never)]
pub fn dispatch(cmd: u32, params: &mut [u8]) -> Option<NvStatus> {
    let st = match cmd {
        // ---- Device (`0x0080xxxx`) ----
        CMD_DEV_BIF_GET_PCIE_POWER_CONTROL_MASK => dev_bif_get_pcie_power_control_mask(params),
        CMD_DEV_GPU_GET_VIRTUALIZATION_SWITCH => status::NOT_SUPPORTED,
        CMD_DEV_CIPHER_AES_ENCRYPT | CMD_DEV_CIPHER_SESSION_KEY => status::INVALID_DEVICE,
        CMD_DEV_CIPHER_SESSION_KEY_STATUS => zero_and_return(params, 4, status::OK),
        CMD_DEV_DMA_GET_CAPS => dev_dma_get_caps(params, dma_caps(DMA_CAPS_DEFAULT_CHIP_INDEX)),
        CMD_DEV_DMA_SET_DEFAULT_VASPACE => dev_dma_set_default_vaspace(params),

        // ---- Subdevice: GPU (`0x208001xx`) ----
        CMD_GPU_GET_ENGINE_PARTNER_LIST_2360
        | CMD_GPU_GET_COMPUTE_SWIZZLE_ID
        | CMD_GPU_UNSUPPORTED_01B1
        | CMD_GPU_UNSUPPORTED_01E3
        | CMD_GPU_SET_POWER_FEATURE_543E
        | CMD_GPU_GET_STATE_9B8_F4
        | CMD_GPU_EXEC_9B8_F6
        | CMD_GPU_EXEC_9B8_F7
        | CMD_GPU_SET_9B8_F8
        | CMD_GPU_RESET_9B8_F9 => status::NOT_SUPPORTED,

        // ---- Subdevice: TIMER (`0x208004xx`) ----
        CMD_TIMER_CANCEL => status::OK,

        // ---- Subdevice: CIPHER (`0x208009xx`) ----
        CMD_CIPHER_AES_ENCRYPT | CMD_CIPHER_SESSION_KEY => status::INVALID_DEVICE,
        CMD_CIPHER_SESSION_KEY_STATUS => zero_and_return(params, 4, status::OK),

        // ---- Subdevice: INTERNAL (`0x20800axx`) ----
        CMD_INTERNAL_DISP_0A01
        | CMD_INTERNAL_DISP_0A4B
        | CMD_INTERNAL_2360_0A57
        | CMD_INTERNAL_DISP_0AF0
        | CMD_INTERNAL_UNSUP_0AFA => status::NOT_SUPPORTED,
        CMD_INTERNAL_NVLINK_GET_306D0 => zero_and_return(params, 1, status::OK),
        CMD_INTERNAL_PERF_CHECK_1FF8 | CMD_INTERNAL_GSP_GET_LOG_0ADA => status::INVALID_STATE,
        CMD_INTERNAL_LOOKUP_DEVID_0A55 => internal_lookup_devid_0a55(params),
        CMD_INTERNAL_ZERO_UNSUP_0A5C => zero_and_return(params, 2112, status::NOT_SUPPORTED),
        CMD_INTERNAL_NVLINK_SET_30558
        | CMD_INTERNAL_NVLINK_SET_809
        | CMD_INTERNAL_PERF_CLEAR_8AA2C
        | CMD_INTERNAL_NOOP_0AE4
        | CMD_INTERNAL_NOOP_0AE9 => status::OK,
        CMD_INTERNAL_PERF_GET_8F1F0 => internal_perf_get_8f1f0(params, 0),
        CMD_INTERNAL_NVLINK_GET_830 => status::INVALID_ARGUMENT,
        CMD_INTERNAL_BIF_GET_95C => zero_and_return(params, 2, status::OK),

        // ---- Subdevice: FIFO (`0x208011xx`) & GR (`0x208012xx`) ----
        CMD_FIFO_UNSUP_1103 => status::NOT_SUPPORTED,
        CMD_GR_NOOP_123A => status::OK,

        // ---- Subdevice: FB (`0x208013xx`) ----
        CMD_FB_GET_COMPRESSION_CAPS_1352 => fb_get_compression_caps_1352(params),
        CMD_FB_UNSUP_1361 => status::NOT_SUPPORTED,

        // ---- Subdevice: MC (`0x208017xx`) & BUS (`0x208018xx`) ----
        CMD_MC_GET_PRIV_INFO_170F => zero_and_return(params, 56, status::OK),
        CMD_BUS_GET_PEX_UTIL_LIST_1821 => zero_and_return(params, 1, status::OK),

        // ---- Subdevice: VOLT (`0x208026xx`) & LPWR (`0x208028xx`) ----
        CMD_VOLT_GET_RAIL_INFO_2605 => zero_and_return(params, 20, status::OK),
        CMD_VOLT_GET_DEVICE_INFO_2620 => zero_and_return(params, 56, status::OK),
        CMD_LPWR_GET_STATE_2806 => zero_and_return(params, 4, status::OK),

        // ---- Subdevice: NVLINK (`0x208030xx`) ----
        CMD_NVLINK_UNSUP_3047
        | CMD_NVLINK_UNSUP_3053
        | CMD_NVLINK_UNSUP_3054
        | CMD_NVLINK_UNSUP_3055
        | CMD_NVLINK_UNSUP_3056
        | CMD_NVLINK_UNSUP_305C
        | CMD_NVLINK_UNSUP_305E
        | CMD_NVLINK_UNSUP_305F
        | CMD_NVLINK_UNSUP_3061
        | CMD_NVLINK_UNSUP_3062
        | CMD_NVLINK_UNSUP_3064
        | CMD_NVLINK_UNSUP_3065
        | CMD_NVLINK_UNSUP_3066
        | CMD_NVLINK_UNSUP_3068
        | CMD_NVLINK_UNSUP_3069
        | CMD_NVLINK_UNSUP_306A
        | CMD_NVLINK_UNSUP_306B
        | CMD_NVLINK_UNSUP_306C
        | CMD_NVLINK_UNSUP_306D
        | CMD_NVLINK_UNSUP_306E
        | CMD_NVLINK_UNSUP_306F
        | CMD_NVLINK_UNSUP_3070
        | CMD_NVLINK_UNSUP_3071
        | CMD_NVLINK_UNSUP_3072
        | CMD_NVLINK_UNSUP_3073
        | CMD_NVLINK_UNSUP_3075
        | CMD_NVLINK_UNSUP_3076
        | CMD_NVLINK_UNSUP_3077
        | CMD_NVLINK_UNSUP_3078
        | CMD_NVLINK_UNSUP_3079
        | CMD_NVLINK_UNSUP_307A
        | CMD_NVLINK_UNSUP_307B
        | CMD_NVLINK_UNSUP_307C
        | CMD_NVLINK_UNSUP_307D
        | CMD_NVLINK_UNSUP_307E
        | CMD_NVLINK_UNSUP_307F
        | CMD_NVLINK_UNSUP_3080
        | CMD_NVLINK_UNSUP_3085
        | CMD_NVLINK_UNSUP_3090
        | CMD_NVLINK_UNSUP_3093
        | CMD_NVLINK_UNSUP_3094
        | CMD_NVLINK_UNSUP_3096 => status::NOT_SUPPORTED,

        // ---- Subdevice: ECC (`0x208034xx`), GSP (`0x208036xx`), VGPU (`0x208040xx`) ----
        CMD_ECC_UNSUP_3403 | CMD_GSP_UNSUP_3602 | CMD_GSP_UNSUP_3603 | CMD_GSP_UNSUP_3604
        | CMD_VGPU_UNSUP_4001 => status::NOT_SUPPORTED,
        CMD_VGPU_SET_FLAG_400B => status::OK,

        // ---- Subdevice: THERM (`0x208085xx`) & BIOS (`0x208088xx`) ----
        CMD_THERM_GET_ZERO_8524 => zero_and_return(params, 4, status::OK),
        CMD_BIOS_GET_TABLE_880A => zero_and_return(params, 624, status::OK),
        CMD_BIOS_GET_BOARD_880F => status::NOT_SUPPORTED,

        // ---- Subdevice: PERF (`0x2080a0xx` / `0x2080e0xx`), PMGR (`0x2080a6xx`), LPWR (`0x2080a7xx`) ----
        CMD_PERF_GET_MON_A029 => zero_and_return(params, 1, status::OK),
        CMD_PERF_GET_CAPS_A02E => perf_get_caps_a02e(params),
        CMD_PERF_GET_INFO_A034 => perf_get_info_a034(params, None),
        CMD_PERF_GET_INFO_A06D => status::NOT_SUPPORTED,
        CMD_PERF_GET_LIMITS_A088 => zero_and_return(params, 12, status::OK),
        CMD_PERF_GENERIC_A0B2 => status::UNKNOWN_ESCAPE,
        CMD_PERF_SET_LIMIT_E0D0 => perf_set_limit_e0d0(params),
        CMD_PMGR_QUERY_A635 => pmgr_query_a635(params),
        CMD_LPWR_GET_FEATURE_A709 => lpwr_get_feature_a709(params, 0),
        CMD_LPWR_GET_COUNTERS_A70C => lpwr_get_counters_a70c(params),

        // ---- Subdevice: MISC (`0x2080c6xx`, `0x2080c7xx`, `0x2080e6xx`, `0x2080e8xx`) ----
        CMD_MISC_UNSUP_C602 | CMD_MISC_UNSUP_C603 | CMD_MISC_UNSUP_C722 | CMD_MISC_UNSUP_E636 => {
            status::NOT_SUPPORTED
        }
        CMD_MISC_GET_STATS_E805 => misc_get_stats_e805(params),

        _ => return None,
    };
    Some(st)
}
