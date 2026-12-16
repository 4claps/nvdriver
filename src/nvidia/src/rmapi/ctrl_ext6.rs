#![allow(dead_code)]
//! Additional REA-derived RM control handlers (Batch 6: Device `0x0080xxxx` and
//! Subdevice `0x2080xxxx`) matching NVIDIA 580.178.04 (`nv-kernel.o_binary`) on GV100.
//!
//! Every handler here was decompiled from `nv-kernel.o_binary` via Ghidra REA and
//! cross-checked against the GV100 `OBJGPU` in Unicorn. All handlers and [`dispatch`]
//! are `#[inline(never)]` so kernel stack usage stays <= 1,024 bytes, and buffer clears
//! use `core::hint::black_box(0)` so LLVM emits zero `memset`/`memcpy` calls.
use crate::le::idx::{put_u32, u16 as get_u16, u32 as get_u32};
use crate::rmapi::ctrl_common::{zero_and_return, zero_slice};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// `_nv058628rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_FIFO_1104: u32 = 0x2080_1104;
/// `_nv057711rm` (2056 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x3a`).
pub const CMD_FIFO_1109: u32 = 0x2080_1109;
/// `_nv057719rm` (22424 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_FIFO_110E: u32 = 0x2080_110e;
/// `_nv057694rm` -> `_nv057695rm` (8 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_FIFO_1110: u32 = 0x2080_1110;
/// `_nv057708rm` -> `_nv057709rm` (3212 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_FIFO_1112: u32 = 0x2080_1112;
/// `_nv057725rm` -> `_nv057726rm` (32 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_FIFO_1116: u32 = 0x2080_1116;
/// `_nv057700rm` -> `_nv057701rm` (520 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_FIFO_111A: u32 = 0x2080_111a;
/// `_nv057697rm` -> `_nv057698rm` (264 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_FIFO_111B: u32 = 0x2080_111b;
/// `_nv057718rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x1f`).
pub const CMD_FIFO_1121: u32 = 0x2080_1121;
/// `_nv057714rm` -> `_nv057715rm` (44 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x0`, `stA=0x0`).
pub const CMD_FIFO_1122: u32 = 0x2080_1122;
/// `_nv058156rm` -> fwd `0x20800a02` (16 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1205: u32 = 0x2080_1205;
/// `_nv058150rm` -> `_nv058151rm` (24 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1207: u32 = 0x2080_1207;
/// `_nv058155rm` -> fwd `0x20800a04` (24 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1208: u32 = 0x2080_1208;
/// `_nv058148rm` -> fwd `0x20800a05` (40 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1209: u32 = 0x2080_1209;
/// `_nv058206rm` -> fwd `0x20800a06` (152 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_120A: u32 = 0x2080_120a;
/// `_nv058154rm` -> fwd `0x20800a07` (24 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_120E: u32 = 0x2080_120e;
/// `_nv058181rm` (1944 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_GR_120F: u32 = 0x2080_120f;
/// `_nv058152rm` -> fwd `0x20800a09` (112 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1211: u32 = 0x2080_1211;
/// `_nv058204rm` -> fwd `0x20800a0a` (24 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1212: u32 = 0x2080_1212;
/// `_nv058165rm` -> fwd `0x20800a0c` (32 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1215: u32 = 0x2080_1215;
/// `_nv058166rm` -> fwd `0x20800a0e` (24 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_121C: u32 = 0x2080_121c;
/// `_nv058183rm` -> fwd `0x20800a0f` (3208 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_121D: u32 = 0x2080_121d;
/// `_nv058188rm` -> fwd `0x20800a10` (40 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_121F: u32 = 0x2080_121f;
/// `_nv058187rm` -> fwd `0x20800a11` (16 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1220: u32 = 0x2080_1220;
/// `_nv058186rm` -> fwd `0x20800a12` (272 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1221: u32 = 0x2080_1221;
/// `_nv058189rm` -> fwd `0x20800a13` (276 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1222: u32 = 0x2080_1222;
/// `_nv058172rm` (488 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1228: u32 = 0x2080_1228;
/// `_nv058207rm` -> fwd `0x20800a17` (32 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_122C: u32 = 0x2080_122c;
/// `_nv058158rm` (20 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1231: u32 = 0x2080_1231;
/// `_nv058175rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_GR_1232: u32 = 0x2080_1232;
/// `_nv058176rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_GR_1233: u32 = 0x2080_1233;
/// `_nv058164rm` -> fwd `0x20800a5a` (24 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1235: u32 = 0x2080_1235;
/// `_nv058171rm` -> fwd `0x20800a1b` (152 B): GV100 REA-verified [T3_FORWARDER] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_1236: u32 = 0x2080_1236;
/// `_nv057923rm` (24 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_GR_123B: u32 = 0x2080_123b;
/// `_nv057669rm` -> `_nv057670rm` (20 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x0`, `stA=0x0`).
pub const CMD_FB_1328: u32 = 0x2080_1328;
/// `_nv057658rm` (512 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_FB_1338: u32 = 0x2080_1338;
/// `_nv057655rm` (264 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_FB_133C: u32 = 0x2080_133c;
/// `_nv057678rm` (6152 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_FB_1344: u32 = 0x2080_1344;
/// `_nv057664rm` (3848 B): GV100 REA-verified [T1_UNICORN] (`st0=0x10006`, `stA=0x1f`).
pub const CMD_FB_1346: u32 = 0x2080_1346;
/// `_nv057679rm` (20 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_FB_1347: u32 = 0x2080_1347;
/// `_nv057660rm` -> `_nv057661rm` (1040 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_FB_1348: u32 = 0x2080_1348;
/// `_nv057673rm` (544 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x1f`).
pub const CMD_FB_1351: u32 = 0x2080_1351;
/// `_nv058251rm` -> `_nv058252rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_FB_1356: u32 = 0x2080_1356;
/// `_nv058247rm` -> `_nv058248rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_FB_1358: u32 = 0x2080_1358;
/// `_nv057681rm` (40 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_FB_1362: u32 = 0x2080_1362;
/// `_nv058219rm` (2052 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_MC17_170D: u32 = 0x2080_170d;
/// `_nv057463rm` (8 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1804: u32 = 0x2080_1804;
/// `_nv057465rm` (4 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1805: u32 = 0x2080_1805;
/// `_nv057453rm` (8 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1812: u32 = 0x2080_1812;
/// `_nv057414rm` (8 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1815: u32 = 0x2080_1815;
/// `_nv057450rm` (18 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1816: u32 = 0x2080_1816;
/// `_nv057464rm` (8 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1818: u32 = 0x2080_1818;
/// `_nv057412rm` (4 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1820: u32 = 0x2080_1820;
/// `_nv057413rm` (1 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1824: u32 = 0x2080_1824;
/// `_nv057458rm` (3 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1826: u32 = 0x2080_1826;
/// `_nv057452rm` (12 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1827: u32 = 0x2080_1827;
/// `_nv057426rm` (76 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1828: u32 = 0x2080_1828;
/// `_nv057460rm` -> `_nv057461rm` (32 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_182E: u32 = 0x2080_182e;
/// `_nv057468rm` -> `_nv057469rm` (32 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_182F: u32 = 0x2080_182f;
/// `_nv057437rm` -> `_nv057438rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_BUS_1830: u32 = 0x2080_1830;
/// `_nv057423rm` -> `_nv057424rm` (80 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x40`, `stA=0x40`).
pub const CMD_BUS_1831: u32 = 0x2080_1831;
/// `_nv057455rm` -> `_nv057456rm` (8 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x40`, `stA=0x40`).
pub const CMD_BUS_1832: u32 = 0x2080_1832;
/// `_nv058398rm` -> `_nv058399rm` (780 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF20_200B: u32 = 0x2080_200b;
/// `_nv058413rm` -> `_nv058414rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF20_205A: u32 = 0x2080_205a;
/// `_nv058531rm` -> `_nv058532rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF20_205B: u32 = 0x2080_205b;
/// `_nv058443rm` -> `_nv058444rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF20_205D: u32 = 0x2080_205d;
/// `_nv058509rm` -> `_nv058510rm` (12 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF20_206F: u32 = 0x2080_206f;
/// `_nv058517rm` -> `_nv058518rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF20_2092: u32 = 0x2080_2092;
/// `_nv058513rm` -> `_nv058514rm` (1 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF20_2093: u32 = 0x2080_2093;
/// `_nv058393rm` -> `_nv058394rm` (55888 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF20_2096: u32 = 0x2080_2096;
/// `_nv058632rm` -> `_nv058633rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x1f`, `stA=0x1f`).
pub const CMD_RC_220D: u32 = 0x2080_220d;
/// `_nv057763rm` -> `_nv057764rm` (4 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x0`, `stA=0x0`).
pub const CMD_RC_220E: u32 = 0x2080_220e;
/// `_nv058262rm` (15656 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_NVD_2409: u32 = 0x2080_2409;
/// `_nv058684rm` (16 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR26_2608: u32 = 0x2080_2608;
/// `_nv058606rm` (56 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR26_2621: u32 = 0x2080_2621;
/// `_nv057485rm` -> `_nv057486rm` (16 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_CE_2A01: u32 = 0x2080_2a01;
/// `_nv057482rm` -> `_nv057483rm` (8 B): GV100 REA-verified [T4_GV100_HAL] (`st0=0x56`, `stA=0x56`).
pub const CMD_CE_2A03: u32 = 0x2080_2a03;
/// `_nv058281rm` (3608 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_3014: u32 = 0x2080_3014;
/// `_nv058285rm` (216 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_3028: u32 = 0x2080_3028;
/// `_nv058268rm` (24 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_3029: u32 = 0x2080_3029;
/// `_nv058337rm` (32 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_NVLINK_303B: u32 = 0x2080_303b;
/// `_nv058270rm` (12 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_3042: u32 = 0x2080_3042;
/// `_nv058335rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_3043: u32 = 0x2080_3043;
/// `_nv058283rm` (1560 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_NVLINK_3044: u32 = 0x2080_3044;
/// `_nv058147rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_3046: u32 = 0x2080_3046;
/// `_nv058277rm` (56 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_NVLINK_3088: u32 = 0x2080_3088;
/// `_nv058279rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_NVLINK_308B: u32 = 0x2080_308b;
/// `_nv057731rm` (80 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_LPWR31_3124: u32 = 0x2080_3124;
/// `_nv057732rm` (16 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_LPWR31_3125: u32 = 0x2080_3125;
/// `_nv057617rm` (8 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_ECC34_3405: u32 = 0x2080_3405;
/// `_nv057729rm` (24 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_FLA_3501: u32 = 0x2080_3501;
/// `_nv057728rm` (16 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_FLA_3503: u32 = 0x2080_3503;
/// `_nv057389rm` (288 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_BIF3B_3B03: u32 = 0x2080_3b03;
/// `_nv058348rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_HSHUB3D_3D03: u32 = 0x2080_3d03;
/// `_nv058669rm` (10376 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_VGPU_4004: u32 = 0x2080_4004;
/// `_nv058668rm` (4 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_VGPU_4005: u32 = 0x2080_4005;
/// `_nv058674rm` (776 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_VGPU_4006: u32 = 0x2080_4006;
/// `_nv058676rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_VGPU_4007: u32 = 0x2080_4007;
/// `_nv058672rm` (260 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_VGPU_4009: u32 = 0x2080_4009;
/// `_nv058670rm` (8 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_VGPU_400C: u32 = 0x2080_400c;
/// `_nv058671rm` (1 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_VGPU_400D: u32 = 0x2080_400d;
/// `_nv058677rm` (1 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_VGPU_400E: u32 = 0x2080_400e;
/// `_nv058679rm` (1 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_VGPU_400F: u32 = 0x2080_400f;
/// `_nv057743rm` (4 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_HSHUB82_8203: u32 = 0x2080_8203;
/// `_nv058408rm` (4 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_A042: u32 = 0x2080_a042;
/// `_nv058410rm` (4088 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_A043: u32 = 0x2080_a043;
/// `_nv058357rm` (20 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_A0AB: u32 = 0x2080_a0ab;
/// `_nv058379rm` (1 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_A0BC: u32 = 0x2080_a0bc;
/// `_nv058473rm` (1296 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_A0C5: u32 = 0x2080_a0c5;
/// `_nv058460rm` (400 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_A0CD: u32 = 0x2080_a0cd;
/// `_nv058363rm` (396 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_A0E6: u32 = 0x2080_a0e6;
/// `_nv058365rm` (44 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_A0E8: u32 = 0x2080_a0e8;
/// `_nv058501rm` (1 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_A0F5: u32 = 0x2080_a0f5;
/// `_nv058586rm` (76 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_PMGR_A622: u32 = 0x2080_a622;
/// `_nv057976rm` (972 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_A643: u32 = 0x2080_a643;
/// `_nv057971rm` (776 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_A644: u32 = 0x2080_a644;
/// `_nv057973rm` (776 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_A645: u32 = 0x2080_a645;
/// `_nv058004rm` (2 B): GV100 REA-verified [T2_INTERNAL_0x80] (`st0=0x56`, `stA=0x56`).
pub const CMD_CTRL_2080A7_A7D7: u32 = 0x2080_a7d7;
/// `_nv057611rm` (1544 B): GV100 REA-verified [T1_UNICORN] (`st0=0x0`, `stA=0x0`).
pub const CMD_ECC_B4_B406: u32 = 0x2080_b406;
/// `_nv058256rm` (75008 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_CTRL_2080B7_B703: u32 = 0x2080_b703;
/// `_nv057757rm` (792 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_CTRL_2080C6_C601: u32 = 0x2080_c601;
/// `_nv058626rm` (792 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_CTRL_2080C7_C701: u32 = 0x2080_c701;
/// `_nv058520rm` (8 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_E0_E019: u32 = 0x2080_e019;
/// `_nv058402rm` (1032 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_E0_E08A: u32 = 0x2080_e08a;
/// `_nv058455rm` (557324 B): GV100 REA-verified [T5_GV100_UNSUP] (`st0=0x56`, `stA=0x56`).
pub const CMD_PERF_E0_E0E1: u32 = 0x2080_e0e1;
/// `_nv058588rm` (76 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_PMGR_E6_E623: u32 = 0x2080_e623;
/// `_nv058565rm` (392 B): GV100 REA-verified [T1_UNICORN] (`st0=0x40`, `stA=0x40`).
pub const CMD_PMGR_E6_E633: u32 = 0x2080_e633;
/// `_nv058564rm` (392 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_E6_E634: u32 = 0x2080_e634;
/// `_nv058591rm` (2 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_E6_E635: u32 = 0x2080_e635;
/// `_nv058568rm` (34 B): GV100 REA-verified [T1_UNICORN] (`st0=0x56`, `stA=0x56`).
pub const CMD_PMGR_E6_E639: u32 = 0x2080_e639;

/// `0x20801109` (`_nv057711rm`): `u32@0 > 0x100` -> `INVALID_PARAM_STRUCT` (`0x3a`), `0` -> `OK`,
/// else `INVALID_ARGUMENT`.
#[inline(never)]
fn fifo_1109(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    let cnt = get_u32(params, 0);
    if cnt > 0x100 {
        status::INVALID_PARAM_STRUCT
    } else if cnt == 0 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x20801121` (`_nv057718rm`): `u32@0 == 0` -> `NOT_SUPPORTED` (`0x56`), else `INVALID_ARGUMENT`.
#[inline(never)]
fn fifo_1121(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::NOT_SUPPORTED
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x20801346` (`_nv057664rm`): `u16@0 > 0x78` -> `INVALID_ARGUMENT`, `0` -> `NvStatus(0x10006)`
/// (`NV_WARN_NOTHING_TO_DO`), else `NOT_SUPPORTED`.
#[inline(never)]
fn fb_1346(params: &mut [u8]) -> NvStatus {
    if params.len() < 2 {
        return status::INVALID_PARAM_STRUCT;
    }
    let cnt = get_u16(params, 0);
    if cnt > 0x78 {
        status::INVALID_ARGUMENT
    } else if cnt == 0 {
        NvStatus(0x10006)
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x20801351` (`_nv057673rm`): `u32@24 > 0x40` -> `INVALID_ARGUMENT`, else `OK`.
#[inline(never)]
fn fb_1351(params: &mut [u8]) -> NvStatus {
    if params.len() < 28 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 24) > 0x40 {
        status::INVALID_ARGUMENT
    } else {
        status::OK
    }
}

/// `0x2080303b` (`_nv058337rm`): sets `params[8] = 1`, zeroes `u32@20`, returns `OK`.
#[inline(never)]
fn nvlink_303b(params: &mut [u8]) -> NvStatus {
    if params.len() < 32 {
        return status::INVALID_PARAM_STRUCT;
    }
    params[8] = 1;
    put_u32(params, 20, 0);
    status::OK
}

/// `0x20803044` (`_nv058283rm`): zeroes `params[8..21]` and `params[24..1560]` (`0x600` B), `OK`.
#[inline(never)]
fn nvlink_3044(params: &mut [u8]) -> NvStatus {
    if params.len() < 1560 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(&mut params[8..21]);
    zero_slice(&mut params[24..1560]);
    status::OK
}

/// `0x20803088` (`_nv058277rm`): zeroes `params[4..14]`, `u32@16`, `u64@24 = 2`, `u32@48 = 0`, `OK`.
#[inline(never)]
fn nvlink_3088(params: &mut [u8]) -> NvStatus {
    if params.len() < 56 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(&mut params[4..14]);
    put_u32(params, 16, 0);
    put_u32(params, 24, 2);
    put_u32(params, 28, 0);
    put_u32(params, 48, 0);
    status::OK
}

/// `0x2080205a` (`_nv058413rm`): writes `u32@0 = 1`, returns `OK`.
#[inline(never)]
fn perf_205a(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0, 1);
    status::OK
}

/// `0x20802093` (`_nv058513rm`): `params[0] == 0` -> `ILLEGAL_ACTION`, else `OK`.
#[inline(never)]
fn perf_2093(params: &mut [u8]) -> NvStatus {
    if params.is_empty() {
        return status::INVALID_PARAM_STRUCT;
    }
    if params[0] == 0 {
        status::ILLEGAL_ACTION
    } else {
        status::OK
    }
}

/// `0x20803405` (`_nv057617rm`): `u32@0 == 0` -> writes `params[4]=1, params[5]=1`, `OK`,
/// else `INVALID_ARGUMENT`.
#[inline(never)]
fn ecc_3405(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        params[4] = 1;
        params[5] = 1;
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x2080a042` (`_nv058408rm`): writes GV100 virtual P-state count `u32@0 = 10`, returns `OK`.
#[inline(never)]
fn perf_a042(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    put_u32(params, 0, 10);
    status::OK
}

/// `u32@0 == 0` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn check_u32_0_ok_inv(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `u32@0 == 0` -> `OK`, else `NOT_SUPPORTED`.
#[inline(never)]
fn check_u32_0_ok_unsup(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0 {
        status::OK
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x20801109` (`_nv057711rm`): `count = u32@0 <= 0x100`, each `idx <= 10` -> writes `0`, `OK`.
#[inline(never)]
fn fifo_1109_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get_u32(params, 0) as usize;
    if count > 0x100 {
        return status::INVALID_PARAM_STRUCT;
    }
    let mut i = 0;
    while i < count {
        if 12 + i * 8 > params.len() {
            return status::INVALID_PARAM_STRUCT;
        }
        if get_u32(params, 4 + i * 8) > 10 {
            return status::INVALID_ARGUMENT;
        }
        put_u32(params, 8 + i * 8, 0);
        i += 1;
    }
    status::OK
}

/// `0x2080110e`: `u32@0 == 0 || u32@0 == 0xffffffff` -> `INVALID_ARGUMENT`, else `OBJECT_NOT_FOUND`.
#[inline(never)]
fn fifo_110e_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    let v = get_u32(params, 0);
    if v == 0 || v == 0xffff_ffff {
        status::INVALID_ARGUMENT
    } else {
        status::OBJECT_NOT_FOUND
    }
}

/// `0x2080111a`: `u32@0 == 0` -> `INVALID_PARAM_STRUCT`, `0xffffffff` -> `INVALID_ARGUMENT`,
/// else `OBJECT_NOT_FOUND`.
#[inline(never)]
fn fifo_111a_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    match get_u32(params, 0) {
        0 => status::INVALID_PARAM_STRUCT,
        0xffff_ffff => status::INVALID_ARGUMENT,
        _ => status::OBJECT_NOT_FOUND,
    }
}

/// `0x20801121` / `0x20803014` / `0x2080c601` / `0x2080c701`: `0` -> `OK`, `1` -> `NOT_SUPPORTED`,
/// else `INVALID_ARGUMENT`.
#[inline(never)]
fn check_0ok_1unsup_inv(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    match get_u32(params, 0) {
        0 => status::OK,
        1 => status::NOT_SUPPORTED,
        _ => status::INVALID_ARGUMENT,
    }
}

/// `0x2080120a`: `0` -> `OK`, `1` -> `INVALID_ARGUMENT`, else `NOT_SUPPORTED`.
#[inline(never)]
fn gr_120a_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    match get_u32(params, 0) {
        0 => status::OK,
        1 => status::INVALID_ARGUMENT,
        _ => status::NOT_SUPPORTED,
    }
}

/// `0x2080120e`: `0` -> `NOT_SUPPORTED`, `1` -> `OBJECT_NOT_FOUND`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn gr_120e_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    match get_u32(params, 0) {
        0 => status::NOT_SUPPORTED,
        1 => status::OBJECT_NOT_FOUND,
        _ => status::INVALID_ARGUMENT,
    }
}

/// `0x20801228`: `1` -> `INVALID_STATE`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn gr_1228_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 1 {
        status::INVALID_STATE
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x20801328`: zeroes `params[4..20]`, returns `OK`.
#[inline(never)]
fn fb_1328_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 20 {
        return status::INVALID_PARAM_STRUCT;
    }
    zero_slice(&mut params[4..20]);
    status::OK
}

/// `0x20801346`: `0` -> `WARN_NOTHING_TO_DO (0x10006)`, `1` -> `put_u32(params, 12, 0); OK`,
/// else `INVALID_ARGUMENT`.
#[inline(never)]
fn fb_1346_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    match get_u32(params, 0) {
        0 => NvStatus(0x10006),
        1 => {
            put_u32(params, 12, 0);
            status::OK
        }
        _ => status::INVALID_ARGUMENT,
    }
}

/// `0x20801121`: `u32@0 == 0 || (u32@0 == 1 && u32@4 == 1)` -> `NOT_SUPPORTED`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn fifo_1121_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    let w0 = get_u32(params, 0);
    let w1 = get_u32(params, 4);
    if w0 == 0 || (w0 == 1 && w1 == 1) {
        status::NOT_SUPPORTED
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x20801356` / `0x20803b03`: `0xffffffff` -> `INVALID_ARGUMENT`, else `NOT_SUPPORTED`.
#[inline(never)]
fn check_ff_inv_else_unsup(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 0xffff_ffff {
        status::INVALID_ARGUMENT
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x20801805`: `1` -> `NOT_SUPPORTED`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn check_1unsup_else_inv(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 1 {
        status::NOT_SUPPORTED
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x2080206f` (`_nv058509rm` -> `_nv058510rm`, 12 B): client (`u32@0`) must be in `1..=4`
/// (else `INVALID_ARGUMENT`), flags (`u32@8`) `> 1` is cleared to `0`, and `mode` (`u32@4`)
/// `== 0` (reset, called by `nvidia-smi -rgc` / `nvmlDeviceResetGpuLockedClocks` with
/// `client=2, mode=0, flags=0`) returns `OK` (else `NOT_SUPPORTED`).
#[inline(never)]
fn perf_206f(params: &mut [u8]) -> NvStatus {
    if params.len() < 12 {
        return status::INVALID_PARAM_STRUCT;
    }
    let client = get_u32(params, 0);
    if !(1..=4).contains(&client) {
        return status::INVALID_ARGUMENT;
    }
    if get_u32(params, 8) > 1 {
        put_u32(params, 8, 0);
    }
    if get_u32(params, 4) == 0 {
        status::OK
    } else {
        status::NOT_SUPPORTED
    }
}

/// `0x20801110` / `0x20801212` / `0x2080205b` / `0x2080220d`: `u32@0 <= 1` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn check_le1_ok_inv(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) <= 1 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x2080205d`: `1` -> `OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn perf_205d_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 4 {
        return status::INVALID_PARAM_STRUCT;
    }
    if get_u32(params, 0) == 1 {
        status::OK
    } else {
        status::INVALID_ARGUMENT
    }
}

/// `0x20802093`: `0` -> `ILLEGAL_ACTION`, `1` -> `OK`, else `STATE_IN_USE`.
#[inline(never)]
fn perf_2093_ms(params: &mut [u8]) -> NvStatus {
    if params.is_empty() {
        return status::INVALID_PARAM_STRUCT;
    }
    match params[0] {
        0 => status::ILLEGAL_ACTION,
        1 => status::OK,
        _ => status::STATE_IN_USE,
    }
}

/// `0x20802608`: embedded pointer at `u64@8`; `ptr == 0` -> `OK`, `count > 64` -> `INVALID_ARGUMENT`,
/// else `INVALID_POINTER`.
#[inline(never)]
fn pmgr_2608_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 16 {
        return status::INVALID_PARAM_STRUCT;
    }
    let count = get_u32(params, 0);
    let ptr = u64::from(get_u32(params, 8)) | (u64::from(get_u32(params, 12)) << 32);
    if ptr == 0 {
        status::OK
    } else if count == 0 || count > 64 {
        status::INVALID_ARGUMENT
    } else {
        status::INVALID_POINTER
    }
}

/// `0x20803405`: `0` -> `u32@4 = 0x101; OK`, `1` -> `u32@4 = 0x100; OK`, else `INVALID_ARGUMENT`.
#[inline(never)]
fn ecc_3405_ms(params: &mut [u8]) -> NvStatus {
    if params.len() < 8 {
        return status::INVALID_PARAM_STRUCT;
    }
    match get_u32(params, 0) {
        0 => {
            put_u32(params, 4, 0x101);
            status::OK
        }
        1 => {
            put_u32(params, 4, 0x100);
            status::OK
        }
        _ => status::INVALID_ARGUMENT,
    }
}

/// Dispatch a Batch-6 REA-verified RM control.
#[inline(never)]
pub fn dispatch(cmd: u32, params: &mut [u8]) -> Option<NvStatus> {
    let st = match cmd {
        CMD_FIFO_1109 => fifo_1109_ms(params),
        CMD_FIFO_110E => fifo_110e_ms(params),
        CMD_FIFO_1110 | CMD_GR_1212 | CMD_PERF20_205B | CMD_RC_220D => check_le1_ok_inv(params),
        CMD_FIFO_111A => fifo_111a_ms(params),
        CMD_FIFO_1121 => fifo_1121_ms(params),
        CMD_BUS_1804 | CMD_NVLINK_3014 | CMD_CTRL_2080C6_C601 | CMD_CTRL_2080C7_C701 => {
            check_0ok_1unsup_inv(params)
        }
        CMD_GR_120A => gr_120a_ms(params),
        CMD_GR_120E => gr_120e_ms(params),
        CMD_GR_1228 => gr_1228_ms(params),
        CMD_GR_1236 | CMD_RC_220E => zero_and_return(params, 4, status::OK),
        CMD_FB_1328 => fb_1328_ms(params),
        CMD_FB_1346 => fb_1346_ms(params),
        CMD_FB_1351 => fb_1351(params),
        CMD_FB_1356 | CMD_BIF3B_3B03 => check_ff_inv_else_unsup(params),
        CMD_BUS_1805 => check_1unsup_else_inv(params),
        CMD_PERF20_206F => perf_206f(params),
        CMD_PERF20_205A => perf_205a(params),
        CMD_PERF20_205D => perf_205d_ms(params),
        CMD_PERF20_2093 => perf_2093_ms(params),
        CMD_PMGR26_2608 => pmgr_2608_ms(params),
        CMD_NVLINK_303B => nvlink_303b(params),
        CMD_NVLINK_3044 => nvlink_3044(params),
        CMD_NVLINK_3088 => nvlink_3088(params),
        CMD_NVLINK_308B | CMD_PERF_A0F5 => zero_and_return(params, 1, status::OK),
        CMD_ECC34_3405 => ecc_3405_ms(params),
        CMD_PERF_A042 => perf_a042(params),
        CMD_VGPU_400D => zero_and_return(params, 1, status::OK),
        CMD_ECC_B4_B406 => zero_and_return(params, 1544, status::OK),
        CMD_FIFO_111B => status::INVALID_ARGUMENT,
        CMD_GR_120F | CMD_GR_1232 | CMD_GR_1233 | CMD_FB_1338 | CMD_BUS_1831 | CMD_BUS_1832
        | CMD_NVD_2409 | CMD_HSHUB82_8203 | CMD_PMGR_A622 | CMD_PMGR_E6_E623 | CMD_PMGR_E6_E633 => {
            status::INVALID_STATE
        }
        CMD_FIFO_1112 | CMD_FIFO_1116 | CMD_GR_1205 | CMD_GR_1207 | CMD_GR_1208 | CMD_GR_1209
        | CMD_GR_1211 | CMD_GR_1215 | CMD_GR_121C | CMD_GR_121D | CMD_GR_121F | CMD_GR_1220
        | CMD_GR_1221 | CMD_GR_1222 | CMD_GR_122C | CMD_GR_1231 | CMD_GR_1235 | CMD_GR_123B
        | CMD_FB_133C | CMD_FB_1344 | CMD_FB_1347 | CMD_FB_1348 | CMD_FB_1358 | CMD_FB_1362
        | CMD_MC17_170D | CMD_BUS_1812 | CMD_BUS_1815 | CMD_BUS_1816 | CMD_BUS_1818
        | CMD_BUS_1820 | CMD_BUS_1824 | CMD_BUS_1826 | CMD_BUS_1827 | CMD_BUS_1828
        | CMD_BUS_182E | CMD_BUS_182F | CMD_BUS_1830 | CMD_PERF20_200B | CMD_PERF20_2092
        | CMD_PERF20_2096 | CMD_PMGR26_2621 | CMD_CE_2A01 | CMD_CE_2A03 | CMD_NVLINK_3028
        | CMD_NVLINK_3029 | CMD_NVLINK_3042 | CMD_NVLINK_3043 | CMD_NVLINK_3046
        | CMD_LPWR31_3124 | CMD_LPWR31_3125 | CMD_FLA_3501 | CMD_FLA_3503 | CMD_VGPU_4004
        | CMD_VGPU_4005 | CMD_VGPU_4006 | CMD_VGPU_4007 | CMD_VGPU_4009 | CMD_VGPU_400C
        | CMD_VGPU_400E | CMD_VGPU_400F | CMD_PERF_A043 | CMD_PERF_A0AB | CMD_PERF_A0BC
        | CMD_PERF_A0C5 | CMD_PERF_A0CD | CMD_PERF_A0E6 | CMD_PERF_A0E8 | CMD_PMGR_A643
        | CMD_PMGR_A644 | CMD_PMGR_A645 | CMD_CTRL_2080A7_A7D7 | CMD_CTRL_2080B7_B703
        | CMD_PERF_E0_E019 | CMD_PERF_E0_E08A | CMD_PERF_E0_E0E1 | CMD_PMGR_E6_E634
        | CMD_PMGR_E6_E635 | CMD_PMGR_E6_E639 => status::NOT_SUPPORTED,
        CMD_FIFO_1104 | CMD_FIFO_1122 | CMD_HSHUB3D_3D03 => status::OK,
        _ => return None,
    };
    Some(st)
}
