//! GP100 (Tesla P100) PMU RTOS, stage 3 steps 3.1 to 3.3 (opt-in `gp100_pmu_rtos=4` with
//! `gp100_pmu_step`): the requests NVIDIA's 580 driver sends to its PMU firmware before the
//! first operating point, in the same order, with the same sizes and scratch sizes. Nothing here
//! asks the firmware for a voltage or a clock: the stock regulators are flat through all of
//! these requests on both cards, and the first change comes later (stock #129..#131).
//!
//! Where the stock bytes come from (the second stock recording, report 18b):
//! - the request envelopes (unit, function, RPC size, the few parameter bytes) and the GET
//!   payloads (a zero-filled member with only the group header) are fully explained and built
//!   here;
//! - the board-object members of the SETs and two RPC bodies are not explained byte for byte by
//!   any public source. They come from a private per-card image (`Image`), cut from the stock
//!   recording, loaded through `request_firmware` only for this experiment and never committed.
//!   Every record is checked against `IMAGE_ENTRIES` (stock index, unit, class or function,
//!   surface offset and size) and its CRC32.
//!
//! Step contents (stock indices of the first driver start):
//! - 3.0: nothing is sent (baseline with the tightened guard);
//! - 3.1: PERF SETs 0x1c, 0x1b, 0x19, 0x1a (#1..#4), with `PMGR` also the PMGR SETs 0x2a, 0x26,
//!   0x27, 0x28, 0x29 (#5..#9), then the VOLT SETs device, rail, policy (#17..#19);
//! - 3.2: 3.1, then VOLT_LOAD and VOLT_RAIL_GET_VOLTAGE for rails 0 and 1 (#20..#22);
//! - 3.3: 3.2, then THERM (#23..#29), CLK SETs 1..5, CLK_LOAD VIN and effective average, CLK
//!   SET 6 (#30..#37), VFE active (#38), the VFE variable copy-out (#39), the rail limit
//!   evaluation (#40, #41) and the VF curve copy-out (#42).
//!
//! Steps 4 to 8 (report 18d, the VOLT_LOAD halt of step 3.2): step 3.2 plus one group of the
//! stock requests #10..#16 that steps 0..3 leave out, each in its stock place before #17:
//! - 4: #16, PMGR function 4, the GPIO pin table (`GPIO_PINS`, built here);
//! - 5: #10 and #11, unit 0x0c (a one-object class 0 SET and a 12-byte body; image v2 only);
//! - 6: #12 and #13, unit 0x06 (PMU_UNIT_PG_LOADING in nvgpu) functions 1 and 0x20 on the
//!   high-priority queue, #12 with request flag 2 (stock answers it with status 1);
//! - 7: #15, unit 0x11 (PMU_UNIT_PERFMON_T18X) function 0 (NV_PMU_RPC_ID_PERFMON_T18X_INIT),
//!   flag 2, the perfmon parameters built here (`PERFMON_*`);
//! - 8: all four groups together, in stock order;
//! - 9: step 3.3 with #16 in its stock place (step 4 showed #16 is VOLT_LOAD's prerequisite);
//! - 10, 11, 12: step 9, then step 3.4's sub-steps a, b, c (`gp100_operating_point`): the
//!   first requests that ask the firmware for a voltage and clocks.
//! - 13, 14: step 9, then step 3.5a and 3.5c: 11 with read-only clock-area snapshots and a 4 s
//!   counter watch, and in 14 stock's point with the GPC at 1037000 and back.
//!
//! The groups also combine with any step 1..9 through `STEP_EXTRA_SHIFT`: bit 5 #16, bit 6
//! unit 0x0c, bit 7 unit 0x06, bit 8 perfmon (`EXTRA_*` << 5). For example 3 | 0x20 is step 9.
//! Bit 9 (`EXTRA_IDLE`, report 37 addendum B) is no request: stock's host writes of the PMU
//! idle counters (`PMU_IDLE`) right before #15 and again right after its answer, only when #15
//! goes out.
//!
//! Never sent: #14 (unit 0x04), whose body is the PMU address of a 0x19d0-byte system-memory
//! buffer the stock driver maps at 0x4208000 and we do not map.

/// Request header bytes before the body (the RPC header of every unit).
pub const HEADER_BYTES: usize = 0x10;
/// The largest request of the plan (#40).
pub const MAX_REQUEST: usize = 0x214;

/// Image record kinds.
pub const KIND_MEMBER: u8 = 1;
pub const KIND_BODY: u8 = 2;

/// Image file magic (v1: the first `IMAGE_V1_RECORDS` entries; v2: all of `IMAGE_ENTRIES`)
/// and header size.
pub const IMAGE_MAGIC: [u8; 8] = *b"GP1RPLY1";
pub const IMAGE_MAGIC_V2: [u8; 8] = *b"GP1RPLY2";
pub const IMAGE_V1_RECORDS: usize = 23;
pub const IMAGE_HEADER_BYTES: usize = 16;
pub const RECORD_HEADER_BYTES: usize = 20;

/// The firmware file name prefix and suffix; the PCI bus number goes between them in two
/// lower-case hex digits (`nvidia-rs/gp100-replay-0a.bin`).
pub const IMAGE_PREFIX: &[u8] = b"nvidia-rs/gp100-replay-";
pub const IMAGE_SUFFIX: &[u8] = b".bin\0";
pub const IMAGE_NAME_BYTES: usize = 32;

/// One record the image must hold: a SET member (`KIND_MEMBER`: unit, class, surface offset,
/// zero-filled size) or an RPC body (`KIND_BODY`: unit, function, offset 0x10, body bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageEntry {
    pub stock: u8,
    pub kind: u8,
    pub unit: u8,
    pub id: u8,
    pub offset: u32,
    pub size: u32,
}

const fn member(stock: u8, unit: u8, class: u8, offset: u32, size: u32) -> ImageEntry {
    ImageEntry {
        stock,
        kind: KIND_MEMBER,
        unit,
        id: class,
        offset,
        size,
    }
}

const fn body(stock: u8, unit: u8, function: u8, size: u32) -> ImageEntry {
    ImageEntry {
        stock,
        kind: KIND_BODY,
        unit,
        id: function,
        offset: HEADER_BYTES as u32,
        size,
    }
}

/// Every record of the image, in image order (`scratchpad/scripts/p100-replay-cut.py` writes
/// the same list). The offsets and sizes are the member regions the stock driver zero-fills.
/// Version 2 appends #10 and #11 (unit 0x0c) after the v1 records.
pub const IMAGE_ENTRIES: [ImageEntry; 25] = [
    member(1, 0x13, 0x1c, 0x1d_1130, 0x8410),
    member(2, 0x13, 0x1b, 0x1c_0200, 0x1_0f30),
    member(3, 0x13, 0x19, 0x1a_23b0, 0x1_de50),
    member(4, 0x13, 0x1a, 0x15_a2a0, 0x4_8110),
    member(5, 0x18, 0x2a, 0x1_b6e0, 0x210),
    member(6, 0x18, 0x26, 0x1_b0d0, 0x610),
    member(7, 0x18, 0x27, 0x1_32b0, 0x7e20),
    member(8, 0x18, 0x28, 0x2_03b0, 0x3240),
    member(9, 0x18, 0x29, 0x1_bcf0, 0x46c0),
    member(17, 0x0e, 0x13, 0x1e_4b50, 0x810),
    member(18, 0x0e, 0x12, 0x1e_5770, 0xa20),
    member(19, 0x0e, 0x14, 0x1e_5360, 0x410),
    body(24, 0x14, 0x03, 4),
    member(25, 0x14, 0x22, 0x3_c4b0, 0x410),
    member(26, 0x14, 0x23, 0x3_94b0, 0x3000),
    member(27, 0x14, 0x24, 0x3_cae0, 0x1250),
    member(30, 0x0d, 0x01, 0x7_9d30, 0x3270),
    member(31, 0x0d, 0x02, 0x7_f3f0, 0xaf80),
    member(32, 0x0d, 0x03, 0x7_9500, 0x830),
    member(33, 0x0d, 0x04, 0x7_ebc0, 0x830),
    member(34, 0x0d, 0x05, 0x8_a370, 0x1_0110),
    member(37, 0x0d, 0x06, 0x7_cfa0, 0x1c20),
    body(40, 0x13, 0x0d, 0x204),
    member(10, 0x0c, 0x00, 0x4_3a60, 0x410),
    body(11, 0x0c, 0x01, 12),
];

/// Where a request's bytes come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// BOARDOBJGRP SET: the member from the image, then the 20-byte envelope.
    Set,
    /// BOARDOBJGRP GET (copy-out): a zero-filled region of `size` at `offset` holding the group
    /// header of the SET with stock index `set` (type, 0xff, class, count, object mask).
    Get { set: u8, offset: u32, size: u32 },
    /// The RPC body (from +0x10) from the image.
    Body,
    /// Every byte built here (`pokes`).
    Built,
    /// #16: the GPIO pin table built from `GPIO_PINS`.
    GpioPins,
    /// #15: the perfmon INIT parameters built from `PERFMON_*`.
    Perfmon,
    /// #41: the body is zero except the evaluation mask at +0x50, which is #40's first word.
    Evaluate,
}

/// One stock request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub stock: u8,
    /// 1, 2 or 3: the first step that sends it.
    pub step: u8,
    /// Sent only with `PMGR` (#5..#9).
    pub pmgr: bool,
    pub unit: u8,
    pub function: u8,
    /// RPC size (request bytes).
    pub bytes: u16,
    /// DMEM scratch bytes (from the stock element header).
    pub scratch: u16,
    pub source: Source,
    /// Body bytes for `Built` (offset, value); for BOARDOBJGRP requests +0x10 class, +0x11 GET.
    pub pokes: &'static [(u8, u8)],
    /// 0 for the requests of steps 1..3; otherwise the `EXTRA_*` group of steps 4..8.
    pub extra: u8,
    /// Request byte 0 (control flags): 0, or 2 for the short-reply requests (#12, #15).
    pub flags: u8,
    /// Sent on the high-priority queue (#12, #13), else the low-priority one.
    pub high: bool,
    /// The firmware status byte stock got back (1 for #12, else 0).
    pub expect: u8,
}

/// `Request::extra` groups (steps 4..8).
pub const EXTRA_GPIO: u8 = 1;
pub const EXTRA_0C: u8 = 2;
pub const EXTRA_PG: u8 = 4;
pub const EXTRA_PERFMON: u8 = 8;
pub const EXTRA_ALL: u8 = EXTRA_GPIO | EXTRA_0C | EXTRA_PG | EXTRA_PERFMON;
/// Not a request group: the PMU idle counter writes around #15 (`PMU_IDLE`).
pub const EXTRA_IDLE: u8 = 16;

/// Stock's host writes of the PMU idle counters, in its order: nvgpu `pwr_pmu_idle_mask_r(i)`
/// (0x10a504 + 16 i) and `pwr_pmu_idle_ctrl_r(i)` (0x10a50c + 16 i, 2 = busy) for counters 0,
/// 1, 3..7, and `pwr_pmu_idle_mask_1_r(3)` (0x10aa4c), the kind of setup nvgpu's
/// `gk20a_pmu_init_perfmon_counter` does before its perfmon INIT. Recorded (work3 bar0, every
/// start, both cards, the same 15 values each time) 6 ms after the RTOS INIT message, about
/// 107 ms before #15, and again right after #15's perfmon event. PMU registers only: no clock,
/// voltage or regulator register.
pub const PMU_IDLE: [(u32, u32); 15] = [
    (0x10_a504, 0x20),
    (0x10_a50c, 2),
    (0x10_a514, 0x42_8020),
    (0x10_a51c, 2),
    (0x10_a534, 0x38_0001),
    (0x10_aa4c, 0x70_0000),
    (0x10_a53c, 2),
    (0x10_a544, 0x80),
    (0x10_a54c, 2),
    (0x10_a554, 0x40_0000),
    (0x10_a55c, 2),
    (0x10_a564, 0x2_0000),
    (0x10_a56c, 2),
    (0x10_a574, 0x8000),
    (0x10_a57c, 2),
];
/// The perfmon INIT the idle writes go around.
pub const PERFMON_INIT: u8 = 15;

/// #16's GPIO pin table: (line, kind, function, line register low byte), the lines not listed
/// are all zero. Body: byte 0 the line count (32, Pascal's GPIO lines 0..31), then three bytes
/// per line from body byte 1 + 3 x line. The same 196 body bytes on both cards (body CRC32
/// 571878d2, the decoder's). What is explained:
/// - kind 4 marks the seven GPIO-VID lines of VOLT device 0 (lines 0, 1, 2, 6, 7, 10, 27, the
///   device's line list in stock #17) and line 28;
/// - kind 0x0b marks the five lines the stock host sets to 0x5000 before the RTOS start
///   (0xd61c, 0xd620, 0xd634, 0xd63c, 0xd640: lines 3, 4, 9, 11, 12);
/// - the third byte of line 28, 0x57, is the low byte the stock host writes to its line
///   register (0xd680 = 0x2057: OE, MODE 1, SPECIAL_IDX 0x17; envytools PGPIO, Nouveau
///   gf119_gpio_reset `unk0`).
///
/// Not explained: the function bytes 0x16 (line 9) and 0x17 (line 11).
pub const GPIO_PINS: [(u8, u8, u8, u8); 13] = [
    (0, 4, 0, 0),
    (1, 4, 0, 0),
    (2, 4, 0, 0),
    (3, 0x0b, 0, 0),
    (4, 0x0b, 0, 0),
    (6, 4, 0, 0),
    (7, 4, 0, 0),
    (9, 0x0b, 0x16, 0),
    (10, 4, 0, 0),
    (11, 0x0b, 0x17, 0),
    (12, 0x0b, 0, 0),
    (27, 4, 0, 0),
    (28, 4, 0, 0x57),
];
pub const GPIO_LINES: u8 = 32;

/// #15's perfmon INIT body, nvgpu `nv_pmu_rpc_struct_perfmon_init` (pmuif/perfmon.h) after its
/// RPC header: sample period in microseconds, decrease count, base counter, moving-average
/// samples, counter count, then 14 counters of 12 bytes (`pmu_perfmon_counter_v3`: index,
/// group, flags u16, thresholds and scale zero). nvgpu's own values differ (16700 us, 15, 6,
/// 17, one counter); these are stock's, the same on both cards (body CRC32 40887e00).
pub const PERFMON_SAMPLE_US: u32 = 0x2_8c58;
pub const PERFMON_DECREASE: u8 = 15;
pub const PERFMON_BASE_COUNTER: u8 = 0;
pub const PERFMON_MOVING_AVERAGE: u8 = 17;
/// (index, group, flags) of the counters in use.
pub const PERFMON_COUNTERS: [(u8, u8, u16); 9] = [
    (0, 1, 0x20),
    (1, 1, 0),
    (3, 1, 4),
    (4, 0, 8),
    (5, 1, 0x80),
    (6, 1, 0x10),
    (7, 1, 0x100),
    (0xff, 0, 2),
    (0xff, 0, 0x40),
];
pub const PERFMON_COUNTER_BYTES: usize = 12;
pub const PERFMON_MAX_COUNTERS: usize = 14;

const fn set(stock: u8, step: u8, pmgr: bool, unit: u8, class: u8, scratch: u16) -> Request {
    Request {
        stock,
        step,
        pmgr,
        unit,
        function: 0,
        bytes: 0x14,
        scratch,
        source: Source::Set,
        extra: 0,
        flags: 0,
        high: false,
        expect: 0,
        pokes: match class {
            0x01 => &[(0x10, 0x01)],
            0x02 => &[(0x10, 0x02)],
            0x03 => &[(0x10, 0x03)],
            0x04 => &[(0x10, 0x04)],
            0x05 => &[(0x10, 0x05)],
            0x06 => &[(0x10, 0x06)],
            0x12 => &[(0x10, 0x12)],
            0x13 => &[(0x10, 0x13)],
            0x14 => &[(0x10, 0x14)],
            0x19 => &[(0x10, 0x19)],
            0x1a => &[(0x10, 0x1a)],
            0x1b => &[(0x10, 0x1b)],
            0x1c => &[(0x10, 0x1c)],
            0x22 => &[(0x10, 0x22)],
            0x23 => &[(0x10, 0x23)],
            0x24 => &[(0x10, 0x24)],
            0x26 => &[(0x10, 0x26)],
            0x27 => &[(0x10, 0x27)],
            0x28 => &[(0x10, 0x28)],
            0x29 => &[(0x10, 0x29)],
            0x2a => &[(0x10, 0x2a)],
            _ => &[],
        },
    }
}

const fn built(
    stock: u8,
    step: u8,
    unit: u8,
    function: u8,
    bytes: u16,
    pokes: &'static [(u8, u8)],
) -> Request {
    Request {
        stock,
        step,
        pmgr: false,
        unit,
        function,
        bytes,
        scratch: 0,
        source: Source::Built,
        pokes,
        extra: 0,
        flags: 0,
        high: false,
        expect: 0,
    }
}

/// A request of the `extra` group (steps 4..8).
const fn extra(request: Request, group: u8) -> Request {
    Request {
        extra: group,
        ..request
    }
}

/// Stock #1..#42 without #14, in stock order (#10..#13, #15, #16 only in steps 4..8).
pub const PLAN: [Request; 41] = [
    set(1, 1, false, 0x13, 0x1c, 1056),
    set(2, 1, false, 0x13, 0x1b, 272),
    set(3, 1, false, 0x13, 0x19, 480),
    set(4, 1, false, 0x13, 0x1a, 272),
    set(5, 1, true, 0x18, 0x2a, 16),
    set(6, 1, true, 0x18, 0x26, 48),
    set(7, 1, true, 0x18, 0x27, 1008),
    set(8, 1, true, 0x18, 0x28, 336),
    set(9, 1, true, 0x18, 0x29, 480),
    // Unit 0x0c: a class 0 SET, then function 1 with the image body (both from image v2).
    extra(set(10, 1, false, 0x0c, 0x00, 32), EXTRA_0C),
    extra(
        Request {
            stock: 11,
            step: 1,
            pmgr: false,
            unit: 0x0c,
            function: 0x01,
            bytes: 0x1c,
            scratch: 0,
            source: Source::Body,
            pokes: &[],
            extra: 0,
            flags: 0,
            high: false,
            expect: 0,
        },
        EXTRA_0C,
    ),
    // Unit 0x06 on the high-priority queue: function 1 (flag 2, 40 zero bytes after the header,
    // stock status 1), function 0x20 (12 zero bytes).
    extra(
        Request {
            flags: 2,
            high: true,
            expect: 1,
            ..built(12, 1, 0x06, 0x01, 0x38, &[])
        },
        EXTRA_PG,
    ),
    extra(
        Request {
            high: true,
            ..built(13, 1, 0x06, 0x20, 0x1c, &[])
        },
        EXTRA_PG,
    ),
    // Unit 0x11 PERFMON_T18X INIT (flag 2), unit 0x18 function 4 (GPIO pin table).
    extra(
        Request {
            flags: 2,
            source: Source::Perfmon,
            ..built(15, 1, 0x11, 0x00, 0xc0, &[])
        },
        EXTRA_PERFMON,
    ),
    extra(
        Request {
            source: Source::GpioPins,
            ..built(16, 1, 0x18, 0x04, 0xd4, &[])
        },
        EXTRA_GPIO,
    ),
    set(17, 1, false, 0x0e, 0x13, 0x40),
    set(18, 1, false, 0x0e, 0x12, 0x50),
    set(19, 1, false, 0x0e, 0x14, 0x20),
    // VOLT_LOAD, VOLT_RAIL_GET_VOLTAGE rail 0 and rail 1 (+0x14).
    built(20, 2, 0x0e, 0x03, 0x10, &[]),
    built(21, 2, 0x0e, 0x04, 0x18, &[]),
    built(22, 2, 0x0e, 0x04, 0x18, &[(0x14, 1)]),
    // THERM function 6 (no body), function 3 (image body), SETs 0x22..0x24, enables 0x0a, 4.
    built(23, 3, 0x14, 0x06, 0x1c, &[]),
    Request {
        stock: 24,
        step: 3,
        pmgr: false,
        unit: 0x14,
        function: 0x03,
        bytes: 0x14,
        scratch: 0,
        source: Source::Body,
        pokes: &[],
        extra: 0,
        flags: 0,
        high: false,
        expect: 0,
    },
    set(25, 3, false, 0x14, 0x22, 32),
    set(26, 3, false, 0x14, 0x23, 48),
    set(27, 3, false, 0x14, 0x24, 144),
    built(28, 3, 0x14, 0x0a, 0x14, &[(0x10, 1)]),
    built(29, 3, 0x14, 0x04, 0x14, &[(0x10, 1)]),
    set(30, 3, false, 0x0d, 0x01, 400),
    set(31, 3, false, 0x0d, 0x02, 176),
    set(32, 3, false, 0x0d, 0x03, 64),
    set(33, 3, false, 0x0d, 0x04, 64),
    set(34, 3, false, 0x0d, 0x05, 272),
    // CLK_LOAD feature 2 (VIN) action 0x18, feature 4 (effective average) action 4.
    built(35, 3, 0x0d, 0x0a, 0x20, &[(0x10, 2), (0x14, 0x18)]),
    built(36, 3, 0x0d, 0x0a, 0x20, &[(0x10, 4), (0x14, 4)]),
    set(37, 3, false, 0x0d, 0x06, 224),
    // VFE active.
    built(38, 3, 0x13, 0x02, 0x14, &[(0x10, 1)]),
    Request {
        stock: 39,
        step: 3,
        pmgr: false,
        unit: 0x13,
        function: 0,
        bytes: 0x14,
        scratch: 48,
        source: Source::Get {
            set: 3,
            offset: 0x1d_9540,
            size: 0x3000,
        },
        pokes: &[(0x10, 0x19), (0x11, 1)],
        extra: 0,
        flags: 0,
        high: false,
        expect: 0,
    },
    Request {
        stock: 40,
        step: 3,
        pmgr: false,
        unit: 0x13,
        function: 0x0d,
        bytes: 0x214,
        scratch: 0,
        source: Source::Body,
        pokes: &[],
        extra: 0,
        flags: 0,
        high: false,
        expect: 0,
    },
    Request {
        stock: 41,
        step: 3,
        pmgr: false,
        unit: 0x13,
        function: 0x0e,
        bytes: 0x54,
        scratch: 0,
        source: Source::Evaluate,
        pokes: &[],
        extra: 0,
        flags: 0,
        high: false,
        expect: 0,
    },
    Request {
        stock: 42,
        step: 3,
        pmgr: false,
        unit: 0x0d,
        function: 0,
        bytes: 0x14,
        scratch: 272,
        source: Source::Get {
            set: 34,
            offset: 0xb_8c50,
            size: 0x5_0110,
        },
        pokes: &[(0x10, 0x05), (0x11, 1)],
        extra: 0,
        flags: 0,
        high: false,
        expect: 0,
    },
];

/// The plan, from this crate (callers in other crates take it through this function rather
/// than naming the constant, which would copy its nested slices into their own data).
#[inline(never)]
pub fn plan() -> &'static [Request] {
    &PLAN
}

/// The offset of #41's evaluation mask.
pub const EVALUATE_MASK_OFFSET: usize = 0x50;

/// `gp100_pmu_step`: bits 0..3 the step (0..15), bit 4 adds the PMGR SETs to step 3.1 and later.
/// Steps 4..8 are step 3.2 (`step` 2) plus the `extra` groups; 9 is step 3.3 plus #16; 10, 11
/// and 12 are step 9 followed by step 3.4's sub-steps a, b and c (`point` 1..3), 13 and 14 by
/// step 3.5a and 3.5c (`point` 4, 5; `gp100_operating_point::SubStep`), 15 by the ladder of
/// stage 3.6 (`point` `LADDER_POINT`; `gp100_ladder`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Steps {
    pub step: u8,
    pub pmgr: bool,
    pub extra: u8,
    /// 0, or the sub-step after the plan (3.4: 1 a, 2 b, 3 c; 3.5: 4 a, 5 c; 3.6: 6 the ladder).
    pub point: u8,
}

pub const STEP_PMGR: u32 = 0x10;
/// `Steps::point` of step 15: the ladder (`gp100_ladder`) after step 9.
pub const LADDER_POINT: u8 = 6;
/// The `EXTRA_*` groups as parameter bits 5..8, added to the step's own groups.
pub const STEP_EXTRA_SHIFT: u32 = 5;
const STEP_EXTRA_MASK: u32 = ((EXTRA_ALL | EXTRA_IDLE) as u32) << STEP_EXTRA_SHIFT;

/// The steps of a `gp100_pmu_step` value; None (nothing sent) for anything but steps 0..15 with
/// or without `STEP_PMGR` and the group bits (`STEP_EXTRA_SHIFT`; not with step 0).
#[inline(never)]
pub fn steps(parameter: u32) -> Option<Steps> {
    let value = parameter & !(STEP_PMGR | STEP_EXTRA_MASK);
    let bits = ((parameter & STEP_EXTRA_MASK) >> STEP_EXTRA_SHIFT) as u8;
    if bits != 0 && value == 0 {
        return None;
    }
    let (step, extra, point) = match value {
        0..=3 => (value as u8, 0, 0),
        4 => (2, EXTRA_GPIO, 0),
        5 => (2, EXTRA_0C, 0),
        6 => (2, EXTRA_PG, 0),
        7 => (2, EXTRA_PERFMON, 0),
        8 => (2, EXTRA_ALL, 0),
        9..=15 => (3, EXTRA_GPIO, value as u8 - 9),
        _ => return None,
    };
    Some(Steps {
        step,
        pmgr: parameter & STEP_PMGR != 0,
        extra: extra | bits,
        point,
    })
}

impl Steps {
    #[inline(never)]
    pub fn sends(&self, request: &Request) -> bool {
        request.step <= self.step
            && (!request.pmgr || self.pmgr)
            && (request.extra == 0 || request.extra & self.extra != 0)
    }

    /// The number of requests these steps send.
    #[inline(never)]
    pub fn count(&self) -> usize {
        PLAN.iter().filter(|request| self.sends(request)).count()
    }

    /// Steps 3.1 and later need the private image.
    #[inline(never)]
    pub fn needs_image(&self) -> bool {
        self.step >= 1
    }
}

/// The guard window of stage 3: one step above the snapshot at most, never looser than the
/// outer caps in force. Returns (PWM duty cap, GPIO-VID code floor).
pub fn tight_limits(
    snapshot_duty: u32,
    duty_cap: u32,
    snapshot_code: u32,
    code_floor: u32,
) -> (u32, u32) {
    (
        duty_cap.min(snapshot_duty.saturating_add(1)),
        code_floor.max(snapshot_code.saturating_sub(1)),
    )
}

/// The replay image name for a PCI bus; returns the bytes used (NUL included).
#[inline(never)]
pub fn image_name(bus: u8, out: &mut [u8; IMAGE_NAME_BYTES]) -> usize {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut at = 0;
    for &byte in IMAGE_PREFIX {
        out[at] = core::hint::black_box(byte);
        at += 1;
    }
    out[at] = HEX[usize::from(bus >> 4)];
    out[at + 1] = HEX[usize::from(bus & 0xf)];
    at += 2;
    for &byte in IMAGE_SUFFIX {
        out[at] = core::hint::black_box(byte);
        at += 1;
    }
    at
}

/// CRC-32 (IEEE, as zlib's `crc32`), incremental.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Crc32(u32);

impl Default for Crc32 {
    fn default() -> Self {
        Self::new()
    }
}

impl Crc32 {
    pub const fn new() -> Self {
        Self(0xffff_ffff)
    }

    fn byte(&mut self, byte: u8) {
        let mut crc = self.0 ^ u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
        }
        self.0 = crc;
    }

    pub fn update(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.byte(byte);
        }
    }

    pub fn zeros(&mut self, count: usize) {
        for _ in 0..count {
            self.byte(0);
        }
    }

    pub const fn finish(&self) -> u32 {
        !self.0
    }
}

pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = Crc32::new();
    crc.update(bytes);
    crc.finish()
}

/// Why an image is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageError {
    Magic = 1,
    Length = 2,
    Count = 3,
    /// A record header differs from `IMAGE_ENTRIES` (order, index, kind, unit, id, offset, size).
    Record = 4,
    /// `used` is larger than the size, not a multiple of 4, or runs past the file.
    Used = 5,
    Crc = 6,
    /// Bytes after the last record.
    Trailing = 7,
}

impl ImageError {
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// A checked image (only the file bytes are kept; records are found by walking it, so no
/// table of record positions is copied around).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Image<'a> {
    bytes: &'a [u8],
}

/// The entries of an image by its magic (v1 or v2).
fn entries(bytes: &[u8]) -> Option<&'static [ImageEntry]> {
    match bytes.get(..8)? {
        magic if magic == IMAGE_MAGIC => Some(&IMAGE_ENTRIES[..IMAGE_V1_RECORDS]),
        magic if magic == IMAGE_MAGIC_V2 => Some(&IMAGE_ENTRIES),
        _ => None,
    }
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    let slice = bytes.get(at..at + 4)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// One record of a checked image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Record<'a> {
    pub entry: ImageEntry,
    /// The stored bytes (`used`); the record is zero from there to `entry.size`.
    pub data: &'a [u8],
    pub crc: u32,
}

impl Record<'_> {
    /// The little-endian word at byte `at` of the record (zero past the stored bytes).
    pub fn word(&self, at: usize) -> u32 {
        let mut value = [0u8; 4];
        for (index, byte) in value.iter_mut().enumerate() {
            *byte = self.data.get(at + index).copied().unwrap_or(0);
        }
        u32::from_le_bytes(value)
    }
}

impl<'a> Image<'a> {
    #[inline(never)]
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ImageError> {
        let entries = entries(bytes).ok_or(ImageError::Magic)?;
        let count = word(bytes, 8).ok_or(ImageError::Length)?;
        let total = word(bytes, 12).ok_or(ImageError::Length)?;
        if total as usize != bytes.len() {
            return Err(ImageError::Length);
        }
        if count as usize != entries.len() {
            return Err(ImageError::Count);
        }
        let mut at = IMAGE_HEADER_BYTES;
        for entry in entries.iter() {
            let head = bytes
                .get(at..at + RECORD_HEADER_BYTES)
                .ok_or(ImageError::Length)?;
            let found = ImageEntry {
                stock: head[0],
                kind: head[1],
                unit: head[2],
                id: head[3],
                offset: word(head, 4).ok_or(ImageError::Length)?,
                size: word(head, 8).ok_or(ImageError::Length)?,
            };
            if found != *entry {
                return Err(ImageError::Record);
            }
            let crc = word(head, 12).ok_or(ImageError::Length)?;
            let used = word(head, 16).ok_or(ImageError::Length)? as usize;
            at += RECORD_HEADER_BYTES;
            if used > entry.size as usize || !used.is_multiple_of(4) {
                return Err(ImageError::Used);
            }
            let stored = bytes.get(at..at + used).ok_or(ImageError::Used)?;
            let mut check = Crc32::new();
            check.update(stored);
            check.zeros(entry.size as usize - used);
            if check.finish() != crc {
                return Err(ImageError::Crc);
            }
            at += used;
        }
        if at != bytes.len() {
            return Err(ImageError::Trailing);
        }
        Ok(Self { bytes })
    }

    /// The record of a stock index (the image was checked by `parse`).
    #[inline(never)]
    pub fn record(&self, stock: u8) -> Option<Record<'a>> {
        let mut at = IMAGE_HEADER_BYTES;
        for entry in entries(self.bytes)?.iter() {
            let head = self.bytes.get(at..at + RECORD_HEADER_BYTES)?;
            let crc = word(head, 12)?;
            let used = word(head, 16)? as usize;
            at += RECORD_HEADER_BYTES;
            if entry.stock == stock {
                return Some(Record {
                    entry: *entry,
                    data: self.bytes.get(at..at + used)?,
                    crc,
                });
            }
            at += used;
        }
        None
    }
}

/// The bytes of a BOARDOBJGRP header the GET copies from its SET: type, 0xff, class, count
/// (+0..+8), then the object mask (4 bytes for E32, 32 for E255, 256 for E2048). None for an
/// unknown type.
#[inline(never)]
pub fn get_header_bytes(group_type: u8) -> Option<usize> {
    match group_type {
        1 => Some(8 + 4),
        2 => Some(8 + 32),
        5 => Some(8 + 256),
        _ => None,
    }
}

/// Why a request cannot be built.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildError {
    /// The image has no record for this request (or its source SET).
    Missing = 1,
    /// The record does not fit the request, or the SET header is not a known group type.
    Shape = 2,
    /// #41 before #40 supplied its mask.
    NoMask = 3,
}

impl BuildError {
    pub const fn code(self) -> u32 {
        self as u32
    }
}

/// The request bytes of `request` into `out[..request.bytes]` (returned). `mask` is #40's first
/// body word (for #41). The transport fills +4 and +0xc..+0x10.
#[inline(never)]
pub fn build_request<'o>(
    request: &Request,
    image: &Image<'_>,
    mask: Option<u32>,
    out: &'o mut [u8; MAX_REQUEST],
) -> Result<&'o mut [u8], BuildError> {
    let bytes = usize::from(request.bytes);
    // Byte loops through `black_box`: the kernel module may not call memset/memcpy.
    for byte in out.iter_mut() {
        *byte = core::hint::black_box(0);
    }
    out[0] = request.flags;
    out[1] = request.unit;
    out[2] = request.function;
    for &(offset, value) in request.pokes {
        out[usize::from(offset)] = value;
    }
    match request.source {
        Source::Set | Source::Get { .. } | Source::Built => {}
        Source::GpioPins => {
            out[HEADER_BYTES] = GPIO_LINES;
            for &(line, kind, function, special) in &GPIO_PINS {
                let at = HEADER_BYTES + 1 + 3 * usize::from(line);
                out[at] = kind;
                out[at + 1] = function;
                out[at + 2] = special;
            }
        }
        Source::Perfmon => {
            let body = HEADER_BYTES;
            for (index, byte) in PERFMON_SAMPLE_US.to_le_bytes().into_iter().enumerate() {
                out[body + index] = byte;
            }
            out[body + 4] = PERFMON_DECREASE;
            out[body + 5] = PERFMON_BASE_COUNTER;
            out[body + 6] = PERFMON_MOVING_AVERAGE;
            out[body + 7] = PERFMON_COUNTERS.len() as u8;
            for (slot, &(index, group, flags)) in PERFMON_COUNTERS.iter().enumerate() {
                let at = body + 8 + PERFMON_COUNTER_BYTES * slot;
                out[at] = index;
                out[at + 1] = group;
                out[at + 2] = flags as u8;
                out[at + 3] = (flags >> 8) as u8;
            }
        }
        Source::Body => {
            let record = image.record(request.stock).ok_or(BuildError::Missing)?;
            if record.entry.kind != KIND_BODY || record.entry.size as usize != bytes - HEADER_BYTES
            {
                return Err(BuildError::Shape);
            }
            for (byte, &value) in out[HEADER_BYTES..].iter_mut().zip(record.data) {
                *byte = core::hint::black_box(value);
            }
        }
        Source::Evaluate => {
            let mask = mask.ok_or(BuildError::NoMask)?;
            out[EVALUATE_MASK_OFFSET..EVALUATE_MASK_OFFSET + 4]
                .copy_from_slice(&mask.to_le_bytes());
        }
    }
    Ok(&mut out[..bytes])
}

/// What goes into the surface before a request: the region (offset, size) and the bytes at its
/// start (the rest of the region is zero). None for requests without a member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Member<'a> {
    pub offset: u32,
    pub size: u32,
    pub head: &'a [u8],
}

impl Member<'_> {
    /// The little-endian word at byte `at` of the region.
    pub fn word(&self, at: usize) -> u32 {
        let mut value = [0u8; 4];
        for (index, byte) in value.iter_mut().enumerate() {
            *byte = self.head.get(at + index).copied().unwrap_or(0);
        }
        u32::from_le_bytes(value)
    }

    /// CRC32 of the whole region (as the stock decoder's member CRC).
    pub fn crc32(&self) -> u32 {
        let mut crc = Crc32::new();
        crc.update(self.head);
        crc.zeros(self.size as usize - self.head.len());
        crc.finish()
    }
}

#[inline(never)]
pub fn member_of<'a>(
    request: &Request,
    image: &Image<'a>,
) -> Result<Option<Member<'a>>, BuildError> {
    match request.source {
        Source::Set => {
            let record = image.record(request.stock).ok_or(BuildError::Missing)?;
            if record.entry.kind != KIND_MEMBER || record.entry.unit != request.unit {
                return Err(BuildError::Shape);
            }
            Ok(Some(Member {
                offset: record.entry.offset,
                size: record.entry.size,
                head: record.data,
            }))
        }
        Source::Get { set, offset, size } => {
            let record = image.record(set).ok_or(BuildError::Missing)?;
            let header = record
                .data
                .first()
                .and_then(|&group_type| get_header_bytes(group_type))
                .ok_or(BuildError::Shape)?;
            let class = request.pokes.first().map_or(0, |&(_, class)| class);
            if record.entry.kind != KIND_MEMBER
                || record.entry.unit != request.unit
                || record.data.get(2) != Some(&class)
                || header > size as usize
            {
                return Err(BuildError::Shape);
            }
            // The stored bytes may end inside the mask (the rest of the record is zero).
            Ok(Some(Member {
                offset,
                size,
                head: &record.data[..header.min(record.data.len())],
            }))
        }
        Source::Body | Source::Built | Source::Evaluate | Source::GpioPins | Source::Perfmon => {
            Ok(None)
        }
    }
}

/// CRC32 of a request body (bytes 0x10 up to the RPC size), as the decoder's `body-crc32`.
pub fn body_crc32(request: &[u8]) -> u32 {
    crc32(request.get(HEADER_BYTES..).unwrap_or(&[]))
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{vec, vec::Vec};

    /// A synthetic image: each member holds a small header of its group type (E32 unless the
    /// SET is the source of a GET), each body counts up. No recorded bytes.
    fn synthetic() -> Vec<u8> {
        synthetic_version(2)
    }

    fn synthetic_version(version: u8) -> Vec<u8> {
        let (magic, entries) = match version {
            1 => (IMAGE_MAGIC, &IMAGE_ENTRIES[..IMAGE_V1_RECORDS]),
            _ => (IMAGE_MAGIC_V2, &IMAGE_ENTRIES[..]),
        };
        let mut out = Vec::new();
        out.extend_from_slice(&magic);
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        for &entry in entries {
            let mut data = vec![0u8; entry.size as usize];
            if entry.kind == KIND_MEMBER {
                let (group_type, count) = match entry.stock {
                    3 => (2u8, 8u16),
                    34 => (5, 0xa8),
                    _ => (1, 2),
                };
                data[0] = group_type;
                data[1] = 0xff;
                data[2] = entry.id;
                data[4..6].copy_from_slice(&count.to_le_bytes());
                for bit in 0..usize::from(count) {
                    data[8 + bit / 8] |= 1 << (bit % 8);
                }
                data[0x20] = 0x5a;
            } else {
                for (index, byte) in data.iter_mut().enumerate() {
                    *byte = index as u8 | 1;
                }
            }
            let crc = crc32(&data);
            let mut used = data.len();
            while used > 0 && data[used - 1] == 0 {
                used -= 1;
            }
            used = (used + 3) & !3;
            out.extend_from_slice(&[entry.stock, entry.kind, entry.unit, entry.id]);
            for value in [entry.offset, entry.size, crc, used as u32] {
                out.extend_from_slice(&value.to_le_bytes());
            }
            out.extend_from_slice(&data[..used]);
        }
        let total = out.len() as u32;
        out[12..16].copy_from_slice(&total.to_le_bytes());
        out
    }

    #[test]
    fn crc32_matches_zlib() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        let mut crc = Crc32::new();
        crc.update(b"12345");
        crc.update(b"6789");
        assert_eq!(crc.finish(), 0xcbf4_3926);
        let mut zeros = Crc32::new();
        zeros.zeros(3);
        assert_eq!(zeros.finish(), crc32(&[0, 0, 0]));
    }

    #[test]
    fn plan_is_stock_order_and_fits() {
        for pair in PLAN.windows(2) {
            assert!(pair[0].stock < pair[1].stock);
        }
        for request in PLAN {
            assert!(usize::from(request.bytes) <= MAX_REQUEST);
            // #10..#16 only as extra groups, never #14; every extra request precedes #17.
            assert_eq!((10..=16).contains(&request.stock), request.extra != 0);
            assert_ne!(request.stock, 14);
            assert_eq!(request.flags != 0, matches!(request.stock, 12 | 15));
            assert_eq!(request.high, matches!(request.stock, 12 | 13));
            assert_eq!(request.expect != 0, request.stock == 12);
            // The transport's element limit (request + scratch + 0x17 below 0x800).
            assert!(usize::from(request.bytes) + usize::from(request.scratch) + 0x17 < 0x800);
            if request.function == 0 && request.extra == 0 {
                assert_eq!(request.bytes, 0x14);
                assert_eq!(
                    request.pokes.len(),
                    if matches!(request.source, Source::Get { .. }) {
                        2
                    } else {
                        1
                    }
                );
            }
        }
        // Every image entry is used by exactly one request of the plan (or as a GET's SET).
        for entry in IMAGE_ENTRIES {
            assert_eq!(
                PLAN.iter()
                    .filter(|request| request.stock == entry.stock)
                    .count(),
                1
            );
        }
    }

    #[test]
    fn members_stay_clear_of_queues_and_inside_the_surface() {
        // Queues and the header area end at +0x10644; the surface is GP107's.
        let fits = |offset: u32, size: u32| {
            offset >= 0x1_0644
                && offset + size <= super::super::gp107_pmu_init::SURFACE_BYTES
                && offset.is_multiple_of(4)
                && size.is_multiple_of(4)
        };
        for entry in IMAGE_ENTRIES
            .iter()
            .filter(|entry| entry.kind == KIND_MEMBER)
        {
            assert!(fits(entry.offset, entry.size), "#{}", entry.stock);
        }
        for request in PLAN {
            if let Source::Get { offset, size, .. } = request.source {
                assert!(fits(offset, size), "#{}", request.stock);
            }
        }
        // No two regions overlap.
        let mut regions: Vec<(u32, u32)> = IMAGE_ENTRIES
            .iter()
            .filter(|entry| entry.kind == KIND_MEMBER)
            .map(|entry| (entry.offset, entry.size))
            .collect();
        for request in PLAN {
            if let Source::Get { offset, size, .. } = request.source {
                regions.push((offset, size));
            }
        }
        regions.sort();
        for pair in regions.windows(2) {
            assert!(pair[0].0 + pair[0].1 <= pair[1].0);
        }
    }

    #[test]
    fn no_request_changes_voltage_or_clock() {
        for request in PLAN {
            // VOLT_SET_VOLTAGE / SANITY_CHECK, CLK set, CLK_LOAD of the frequency controllers,
            // PMGR_LOAD and every PERF change request are absent.
            assert!(!(request.unit == 0x0e && matches!(request.function, 2 | 5)));
            assert!(!(request.unit == 0x0d && request.function == 0x0b));
            assert!(
                !(request.unit == 0x0d
                    && request.function == 0x0a
                    && request.pokes.first() == Some(&(0x10, 3)))
            );
            assert!(!(request.unit == 0x18 && request.function == 2));
            assert!(!(request.unit == 0x13 && request.function == 0x0a));
        }
    }

    #[test]
    fn steps_parameter() {
        assert_eq!(
            steps(0),
            Some(Steps {
                step: 0,
                pmgr: false,
                extra: 0,
                point: 0
            })
        );
        assert_eq!(
            steps(3 | STEP_PMGR),
            Some(Steps {
                step: 3,
                pmgr: true,
                extra: 0,
                point: 0
            })
        );
        // Step 15: step 9 and the ladder.
        assert_eq!(
            steps(15),
            Some(Steps {
                step: 3,
                pmgr: false,
                extra: EXTRA_GPIO,
                point: LADDER_POINT,
            })
        );
        assert_eq!(
            steps(15).map(|steps| steps.count()),
            steps(9).map(|steps| steps.count())
        );
        assert_eq!(steps(0x20), None);
        assert_eq!(steps(0x400 | 3), None);
        // Bit 9 (the idle counter writes around #15) is no request: it sends nothing more.
        let idle = steps(271 | 0x200).unwrap();
        assert_eq!(idle.extra, EXTRA_GPIO | EXTRA_PERFMON | EXTRA_IDLE);
        assert_eq!(Some(idle.count()), steps(271).map(|steps| steps.count()));
        assert_eq!(steps(0x200), None);
        let perfmon = PLAN
            .iter()
            .find(|request| request.stock == PERFMON_INIT)
            .unwrap();
        assert_eq!((perfmon.unit, perfmon.extra), (0x11, EXTRA_PERFMON));
        // PMU registers only.
        for &(register, _) in &PMU_IDLE {
            assert!((0x10_a500..0x10_a580).contains(&register) || register == 0x10_aa4c);
        }
        // Steps 4..8: step 3.2 plus one group (8: all), PMGR still optional.
        let sent = |parameter: u32| -> Vec<u8> {
            let steps = steps(parameter).unwrap();
            PLAN.iter()
                .filter(|request| steps.sends(request))
                .map(|request| request.stock)
                .collect()
        };
        let base: Vec<u8> = std::vec![1, 2, 3, 4, 17, 18, 19, 20, 21, 22];
        let with = |extra: &[u8]| -> Vec<u8> {
            let mut list = base.clone();
            list.extend_from_slice(extra);
            list.sort();
            list
        };
        assert_eq!(sent(2), base);
        assert_eq!(sent(4), with(&[16]));
        assert_eq!(sent(5), with(&[10, 11]));
        assert_eq!(sent(6), with(&[12, 13]));
        assert_eq!(sent(7), with(&[15]));
        assert_eq!(sent(8), with(&[10, 11, 12, 13, 15, 16]));
        assert_eq!(sent(4 | STEP_PMGR).len(), 16);
        // Step 9: step 3.3 with #16 before #17; the same as 3 with the #16 bit.
        let mut nine: Vec<u8> = sent(3);
        nine.push(16);
        nine.sort();
        assert_eq!(sent(9), nine);
        assert_eq!(steps(9), steps(3 | 0x20));
        assert_eq!(sent(9).len(), 31);
        assert_eq!(sent(9 | STEP_PMGR).len(), 36);
        // Groups combine: step 9 plus unit 0x0c and perfmon; step 4 plus PG equals 2 + both bits.
        let mut combined = sent(9);
        combined.extend_from_slice(&[10, 11, 15]);
        combined.sort();
        assert_eq!(
            sent(9 | (u32::from(EXTRA_0C | EXTRA_PERFMON) << STEP_EXTRA_SHIFT)),
            combined
        );
        assert_eq!(steps(4 | 0x80), steps(2 | 0x20 | 0x80));
        assert_eq!(steps(8), steps(2 | 0x1e0));
        // Steps 1..3 never send an extra request.
        for parameter in [1, 2, 3, 1 | STEP_PMGR, 3 | STEP_PMGR] {
            assert!(sent(parameter)
                .iter()
                .all(|stock| !(10..=16).contains(stock)));
        }
        assert_eq!(steps(0).map(|s| s.count()), Some(0));
        assert_eq!(steps(1).map(|s| s.count()), Some(7));
        assert_eq!(steps(1 | STEP_PMGR).map(|s| s.count()), Some(12));
        assert_eq!(steps(2).map(|s| s.count()), Some(10));
        assert_eq!(steps(3).map(|s| s.count()), Some(30));
        // Steps 10..12: step 9's requests, then step 3.4 a, b, c; groups still combine.
        for (parameter, point) in [(10, 1), (11, 2), (12, 3), (13, 4), (14, 5)] {
            let with_point = steps(parameter).unwrap();
            assert_eq!(with_point.point, point);
            assert_eq!(sent(parameter), sent(9));
            assert_eq!(
                steps(parameter | 0x40),
                Some(Steps {
                    extra: EXTRA_GPIO | EXTRA_0C,
                    ..with_point
                })
            );
        }
        assert_eq!(steps(9).unwrap().point, 0);
        assert!(!steps(0).unwrap().needs_image());
        assert!(steps(1).unwrap().needs_image());
    }

    #[test]
    fn tight_limits_never_loosen() {
        // Card 0a outer caps: duty 80, code 64.
        assert_eq!(tight_limits(0x3b, 80, 85, 64), (0x3c, 84));
        // The outer cap wins when it is already tighter.
        assert_eq!(tight_limits(79, 62, 60, 64), (62, 64));
        assert_eq!(tight_limits(u32::MAX, 80, 0, 64), (80, 64));
    }

    #[test]
    fn image_name_for_bus() {
        let mut name = [0u8; IMAGE_NAME_BYTES];
        let used = image_name(0x0a, &mut name);
        assert_eq!(&name[..used], b"nvidia-rs/gp100-replay-0a.bin\0");
        let used = image_name(0x9f, &mut name);
        assert_eq!(&name[..used], b"nvidia-rs/gp100-replay-9f.bin\0");
    }

    #[test]
    fn image_parses_and_builds() {
        let bytes = synthetic();
        let image = Image::parse(&bytes).expect("synthetic image");
        let mut out = [0u8; MAX_REQUEST];
        let mut mask = None;
        for request in PLAN {
            let member = member_of(&request, &image).expect("member");
            let built = build_request(&request, &image, mask, &mut out).expect("request");
            assert_eq!(built.len(), usize::from(request.bytes));
            assert_eq!((built[1], built[2]), (request.unit, request.function));
            match request.source {
                Source::Set => {
                    let member = member.expect("set member");
                    let record = image.record(request.stock).unwrap();
                    assert_eq!(member.crc32(), record.crc);
                    assert_eq!(built[0x10], record.entry.id);
                    assert_eq!(built[0x11], 0);
                }
                Source::Get { offset, size, set } => {
                    let member = member.expect("get member");
                    assert_eq!((member.offset, member.size), (offset, size));
                    assert_eq!(built[0x11], 1);
                    let source = image.record(set).unwrap();
                    assert_eq!(member.head[..8], source.data[..8]);
                    // Only the header: nothing of the SET's objects (the 0x5a at +0x20 of an
                    // E32 header would be past it; for E255/E2048 it is inside the mask).
                    assert!(member.head.len() <= 264);
                    assert_eq!(member.crc32(), {
                        let mut crc = Crc32::new();
                        crc.update(member.head);
                        crc.zeros(size as usize - member.head.len());
                        crc.finish()
                    });
                }
                Source::Body => {
                    let record = image.record(request.stock).unwrap();
                    assert_eq!(&built[0x10..], record.data);
                    assert_eq!(body_crc32(built), record.crc);
                    if request.stock == 40 {
                        mask = Some(record.word(0));
                    }
                }
                Source::Evaluate => {
                    assert_eq!(word(built, EVALUATE_MASK_OFFSET), mask);
                }
                Source::Built | Source::GpioPins | Source::Perfmon => {
                    assert!(member.is_none())
                }
            }
            assert_eq!(built[0], request.flags);
        }
        // A v1 image builds everything but unit 0x0c (#10, #11).
        let bytes = synthetic_version(1);
        let image = Image::parse(&bytes).expect("v1 image");
        for request in PLAN {
            let built = member_of(&request, &image)
                .and_then(|_| build_request(&request, &image, Some(1), &mut out).map(|_| ()));
            if matches!(request.stock, 10 | 11) {
                assert_eq!(built, Err(BuildError::Missing), "#{}", request.stock);
            } else {
                assert_eq!(built, Ok(()), "#{}", request.stock);
            }
        }
    }

    #[test]
    fn extra_requests_match_stock_bodies() {
        let bytes = synthetic();
        let image = Image::parse(&bytes).unwrap();
        let mut out = [0u8; MAX_REQUEST];
        let find = |stock| {
            PLAN.iter()
                .find(|request| request.stock == stock)
                .copied()
                .unwrap()
        };
        // Body CRC32s of the stock recording (same on both cards): #12 40 zero bytes, #13 12,
        // #15 the perfmon parameters, #16 the GPIO pin table.
        for (stock, length, crc) in [
            (12u8, 0x38usize, 0xe9ec_3db1u32),
            (13, 0x1c, 0x7bd5_c66f),
            (15, 0xc0, 0x4088_7e00),
            (16, 0xd4, 0x5718_78d2),
        ] {
            let request = find(stock);
            let built = build_request(&request, &image, None, &mut out).unwrap();
            assert_eq!(built.len(), length, "#{stock}");
            assert_eq!(body_crc32(built), crc, "#{stock}");
            assert_eq!(built[..3], [request.flags, request.unit, request.function]);
            // The heap the transport reserves equals stock's element header.
            let heap = (length + usize::from(request.scratch) + 0x17) & !3;
            let stock_heap = match stock {
                12 => 76,
                13 => 48,
                15 => 212,
                _ => 232,
            };
            assert_eq!(heap, stock_heap, "#{stock}");
        }
        let pins = build_request(&find(16), &image, None, &mut out)
            .unwrap()
            .to_vec();
        // The seven GPIO-VID lines of VOLT device 0 are kind 4.
        for line in [0usize, 1, 2, 6, 7, 10, 27] {
            assert_eq!(pins[0x11 + 3 * line], 4, "line {line}");
        }
        assert_eq!(pins[0x10], 32);
        assert_eq!(pins[0x11 + 3 * 28 + 2], 0x57);
        // #10, #11: heaps 72 and 48 as stock.
        for (stock, heap) in [(10u8, 72usize), (11, 48)] {
            let request = find(stock);
            assert_eq!(
                (usize::from(request.bytes) + usize::from(request.scratch) + 0x17) & !3,
                heap
            );
        }
    }

    #[test]
    fn built_envelopes_match_stock_layouts() {
        let bytes = synthetic();
        let image = Image::parse(&bytes).unwrap();
        let mut out = [0u8; MAX_REQUEST];
        let find = |stock| {
            PLAN.iter()
                .find(|request| request.stock == stock)
                .copied()
                .unwrap()
        };
        let rail1 = build_request(&find(22), &image, None, &mut out)
            .unwrap()
            .to_vec();
        assert_eq!(rail1.len(), 0x18);
        assert_eq!(rail1[..3], [0x00, 0x0e, 0x04]);
        assert_eq!(rail1[0x14], 1);
        let vin = build_request(&find(35), &image, None, &mut out)
            .unwrap()
            .to_vec();
        assert_eq!((vin.len(), vin[0x10], vin[0x14]), (0x20, 2, 0x18));
        let load = build_request(&find(20), &image, None, &mut out)
            .unwrap()
            .to_vec();
        assert_eq!(load, [0, 0x0e, 0x03, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            build_request(&find(41), &image, None, &mut out),
            Err(BuildError::NoMask)
        );
    }

    #[test]
    fn get_header_from_e255_and_e2048() {
        let bytes = synthetic();
        let image = Image::parse(&bytes).unwrap();
        let get = PLAN.iter().find(|request| request.stock == 39).unwrap();
        let member = member_of(get, &image).unwrap().unwrap();
        assert!(member.head.len() <= 40);
        assert_eq!(member.head[..9], [2, 0xff, 0x19, 0, 8, 0, 0, 0, 0xff]);
        assert_eq!(member.word(4), 8);
        assert_eq!(member.word(member.size as usize - 4), 0);
        let get = PLAN.iter().find(|request| request.stock == 42).unwrap();
        let member = member_of(get, &image).unwrap().unwrap();
        assert!(member.head.len() <= 264);
        assert_eq!(member.head[8..29], [0xff; 21]);
        assert_eq!(member.word(29) & 0xff, 0);
    }

    #[test]
    fn image_refusals() {
        let good = synthetic();
        let mut bad = good.clone();
        bad[0] = b'X';
        assert_eq!(Image::parse(&bad), Err(ImageError::Magic));
        let mut bad = good.clone();
        bad.push(0);
        assert_eq!(Image::parse(&bad), Err(ImageError::Length));
        let mut bad = good.clone();
        bad[8] = 22;
        assert_eq!(Image::parse(&bad), Err(ImageError::Count));
        // A v2 image under the v1 magic has two records too many.
        let mut bad = good.clone();
        bad[..8].copy_from_slice(&IMAGE_MAGIC);
        assert_eq!(Image::parse(&bad), Err(ImageError::Count));
        assert!(Image::parse(&synthetic_version(1)).is_ok());
        // First record: offset moved (a member must land where the table says).
        let mut bad = good.clone();
        bad[IMAGE_HEADER_BYTES + 4] ^= 0x10;
        assert_eq!(Image::parse(&bad), Err(ImageError::Record));
        // First record: one data byte flipped.
        let mut bad = good.clone();
        bad[IMAGE_HEADER_BYTES + RECORD_HEADER_BYTES] ^= 1;
        assert_eq!(Image::parse(&bad), Err(ImageError::Crc));
        // First record: used not a multiple of 4.
        let mut bad = good.clone();
        bad[IMAGE_HEADER_BYTES + 16] |= 1;
        assert_eq!(Image::parse(&bad), Err(ImageError::Used));
        assert_eq!(Image::parse(&good[..10]), Err(ImageError::Length));
    }
}

#[cfg(test)]
mod p100_vbios_image_check {
    use super::*;
    extern crate std;

    /// NV_RS_P100_IMAGES=<dir>: parse every gp100-replay-*.bin and build every PLAN request.
    #[test]
    fn p100_vbios_images_parse_and_build() {
        let Ok(dir) = std::env::var("NV_RS_P100_IMAGES") else {
            return;
        };
        for f in std::fs::read_dir(&dir).unwrap().flatten() {
            let bytes = std::fs::read(f.path()).unwrap();
            let image = Image::parse(&bytes).expect("image parses");
            let mut out = [0u8; MAX_REQUEST];
            let mut mask = None;
            let mut n = 0;
            for request in PLAN {
                let built =
                    build_request(&request, &image, mask, &mut out).expect("request builds");
                if let Source::Body = request.source {
                    if request.stock == 40 {
                        mask = image.record(40).map(|r| r.word(0));
                    }
                }
                assert_eq!((built[1], built[2]), (request.unit, request.function));
                n += 1;
            }
            std::println!(
                "IMAGE {} ok: {} requests built, eval mask {:x?}",
                f.path().display(),
                n,
                mask
            );
        }
    }
}
