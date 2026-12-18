//! GP100 (Tesla P100) PMU RTOS, stage 3 step 3.4: the first operating point, as NVIDIA's 580
//! driver sends it to its PMU firmware (stock #128..#131 of the second recording, report 18f),
//! in three sub-steps that each start from step 9 (`gp100_replay`):
//! - a: the prerequisites that move nothing. The firmware's clock counters (CLK function 9,
//!   per domain, as `nvidia-smi -q` reads them), both rails read back (VOLT_RAIL_GET_VOLTAGE),
//!   the frequency controllers off (CLK_LOAD feature 3 action 0, stock #128's bytes), both
//!   rails again;
//! - b: a, then one operating point at today's voltages: VOLT_POLICY_SANITY_CHECK, CLK set,
//!   VOLT_SET_VOLTAGE (stock #129, #130, #131), each rail's target and floor the step 9
//!   read-back (#21, #22), the clocks stock's own first point (`FIRST_POINT_KHZ`); then a
//!   dwell, the 0x1000 and 0x8000 counters once more (information only) and both rails;
//! - c: b, then the same point with both targets one 6.25 mV step up (floors and clocks
//!   unchanged), a dwell, the two counters and both rails, then the point back down in stock's
//!   descending order (sanity check, voltage, clocks; stock #159..#161), a dwell, the two
//!   counters and both rails.
//!
//! The frequency controllers stay off: in the recording every triplet runs between an action
//! 0 and an action 2, and every regulator step the firmware takes on its own comes 100 ms or
//! more after an action 2 (report 18f), so none is expected here.
//!
//! Layouts (from the recording; the 216-byte RPCs match nvgpu's `nv_pmu_volt_policy_voltage_data`
//! and `nv_pmu_clk_vf_change_inject` shapes: a client or count byte, then fixed-size lists):
//! - VOLT functions 5 and 2: +0x10 the client (1), +0x14 the rail count, then eight records of
//!   0x18 bytes from +0x18: rail index (u8), target µV (u32 at +4), floor µV (u32 at +8; nvgpu's
//!   `voltage_min_noise_unaware_uv`); an unused record starts with 0xff;
//! - CLK function 0x0b: +0x10 the domain count, then twelve records of 0xc bytes from +0x14:
//!   domain bit, kHz (twice the clock), flags (0); +0xa4 the rail count, two rail records as
//!   above from +0xa8. Ascending order: 0x1000, 0x4000, 0x2000, 0x8000; descending: reversed;
//! - CLK function 9 (148 bytes): the domain bit at +0x10; the reply holds a u32 per domain bit
//!   from +0x14 (+0x14 + 4 x bit: 0x1000 at +0x44, 0x8000 at +0x50), the measured kHz;
//! - CLK_LOAD (32 bytes): +0x10 feature, +0x14 action, +0x1c 4 (stock #128 and every action 0
//!   before a triplet);
//! - VOLT function 4 (24 bytes): +0x14 the rail; the reply's µV at +0x10.
//!
//! Hard limits (`check`), tested before any voltage request is built: a target at most one
//! step (6250 µV) above the read-back, at most the voltage of the guard window in force on its
//! regulator, at or above the voltage stock used at its first point on that card
//! (`first_point_uv`), never zero, never below its floor; every clock exactly
//! `FIRST_POINT_KHZ`, never above `CLOCK_CEILING_KHZ`; every counter non-zero, not above the
//! ceiling, and near the clock it is about to be given (`counter_fits`).
//!
//! Step 3.5 (report 18i/18j), from step 9 as well:
//! - 3.5a (step 13, `SubStep::Watch`): b with a read-only clock-area snapshot (`CLOCK_SNAPSHOT`,
//!   only the registers stock's host reads around its own first point) before #128, right after
//!   the point and after a 4 s watch that samples the 0x1000 and 0x8000 counters every 100 ms;
//! - 3.5c (step 14, `SubStep::Second`): 3.5a, then stock's own point with 0x1000 at 1037000
//!   (`SECOND_POINT_KHZ`) at the read-back voltages in ascending order, watched the same way,
//!   then back to `FIRST_POINT_KHZ` in descending order, watched the same way.
//!
//! Every 3.5 point targets exactly the read-back (floors = targets), its clocks exactly the
//! constant of that point, its targets at or above the voltage stock used with those clocks on
//! that card (`first_point_uv`, `second_point_uv`). The counters are information only.

use super::gp100_guard;

pub const VOLT_UNIT: u8 = 0x0e;
pub const VOLT_SET: u8 = 0x02;
pub const VOLT_RAIL_GET: u8 = 0x04;
pub const VOLT_SANITY: u8 = 0x05;
pub const CLK_UNIT: u8 = 0x0d;
pub const CLK_SAMPLE: u8 = 0x09;
pub const CLK_LOAD: u8 = 0x0a;
pub const CLK_SET: u8 = 0x0b;

/// RPC sizes: the 216-byte operating-point requests, the counter sample, CLK_LOAD, rail get.
pub const POINT_BYTES: usize = 0xd8;
pub const SAMPLE_BYTES: usize = 0x94;
pub const LOAD_BYTES: usize = 0x20;
pub const RAIL_GET_BYTES: usize = 0x18;

/// The clock domains of every stock point, in ascending order.
pub const DOMAINS: [u32; 4] = [0x1000, 0x4000, 0x2000, 0x8000];
/// The highest kHz NVIDIA's driver ever sent per domain (`DOMAINS` order) in a CLK set, over
/// every point of the second stock recording (both cards, all four starts: 0x1000 2657000,
/// 0x4000 2607000, 0x2000 2556000, 0x8000 2379000; report 18g), plus 0.5 % for a counter that
/// reads slightly above its set point (stock measured 2657789 for a set 2657000).
pub const STOCK_MAX_KHZ: [u32; 4] = [2_657_000, 2_607_000, 2_556_000, 2_379_000];
pub const CLOCK_CEILING_KHZ: [u32; 4] = [
    with_headroom(STOCK_MAX_KHZ[0]),
    with_headroom(STOCK_MAX_KHZ[1]),
    with_headroom(STOCK_MAX_KHZ[2]),
    with_headroom(STOCK_MAX_KHZ[3]),
];

const fn with_headroom(khz: u32) -> u32 {
    khz + khz / 200
}

/// Stock's first operating point (#130, both cards, every start's first point): the first value
/// of each clock domain's kHz triple in the PERF P-state member stock uploads at #1 (class 0x1c,
/// one object), in `DOMAINS` order (report 18g). Devinit already leaves 0x4000, 0x2000 and
/// 0x8000 there; 0x1000 is 810000 (the lowest GPC clock stock ever set) where our bring-up
/// leaves about 480..500 000.
pub const FIRST_POINT_KHZ: [u32; 4] = [810_000, 1_544_000, 1_544_000, 1_670_000];

/// The rail voltages stock set at its first point (#129..#131, start 1) on the card at this PCI
/// address, rail 0 then rail 1, µV: card 0a 675.0 / 681.25 mV, card 09 712.5 / 718.75 mV. A
/// point never asks for less, since the clocks of `FIRST_POINT_KHZ` were only ever run at or
/// above these. Any other address gets the higher pair (card 09's).
pub fn first_point_uv(domain: u16, bus: u8, device: u8, function: u8) -> [u32; RAILS] {
    match (domain, bus, device, function) {
        (0, 0x0a, 0, 0) => [675_000, 681_250],
        (0, 0x09, 0, 0) => [712_500, 718_750],
        // 01:00.0 / 02:00.0 (mmiotrace 2026-12-17, every start)
        (0, 0x01, 0, 0) => [712_500, 718_750],
        (0, 0x02, 0, 0) => [725_000, 731_250],
        _ => [712_500, 718_750],
    }
}

/// Stock's own point with the GPC at 1037000 (`DOMAINS` order), the lowest 0x1000 above the
/// first point that stock sent on both cards, with the other three domains at the first point:
/// card 0a start 3 #232..#234, card 09 start 2 #183..#185 and start 3 #210..#212 (report 18j).
pub const SECOND_POINT_KHZ: [u32; 4] = [1_037_000, 1_544_000, 1_544_000, 1_670_000];

/// The rail voltages stock set with `SECOND_POINT_KHZ` on the card at this PCI address, rail 0
/// then rail 1, µV: card 0a 681.25 / 681.25 mV (one point), card 09 712.5 / 718.75 mV (both of
/// its two points). Any other address gets card 09's pair, the higher on both rails.
pub fn second_point_uv(domain: u16, bus: u8, device: u8, function: u8) -> [u32; RAILS] {
    match (domain, bus, device, function) {
        (0, 0x0a, 0, 0) => [681_250, 681_250],
        (0, 0x09, 0, 0) => [712_500, 718_750],
        _ => [712_500, 718_750],
    }
}

/// Which constant clocks a point carries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clocks {
    /// `FIRST_POINT_KHZ`.
    First,
    /// `SECOND_POINT_KHZ` (step 14 only).
    Second,
}

impl Clocks {
    pub const fn khz(self) -> [u32; 4] {
        match self {
            Self::First => FIRST_POINT_KHZ,
            Self::Second => SECOND_POINT_KHZ,
        }
    }
}

/// The counter of domain `index` fits the clock the first point gives it (`counter_fits_clock`).
pub fn counter_fits(index: usize, counter: u32) -> bool {
    counter_fits_clock(index, counter, FIRST_POINT_KHZ[index])
}

/// The counter of domain `index` fits `clock`: 0x1000 at or below 1.001 times the clock (it may
/// be far below, the GPC clock our bring-up leaves), the others within 0.1 % of it on either
/// side.
pub fn counter_fits_clock(index: usize, counter: u32, clock: u32) -> bool {
    let clock = u64::from(clock);
    let counter = u64::from(counter);
    if index == 0 {
        counter * 1000 <= clock * 1001
    } else {
        counter.abs_diff(clock) * 1000 <= clock
    }
}

/// Rail 0 is the GPIO-VID regulator (LOGIC), rail 1 the PWM regulator (SRAM).
pub const RAILS: usize = 2;
/// One regulator step on either rail.
pub const STEP_UV: u32 = 6250;

const VOLT_CLIENT: u8 = 1;
const VOLT_LIST: usize = 0x18;
const VOLT_RECORDS: usize = 8;
const RAIL_RECORD: usize = 0x18;
const CLOCK_LIST: usize = 0x14;
const CLOCK_RECORD: usize = 0xc;
const CLOCK_RAIL_COUNT: usize = 0xa4;
const CLOCK_RAIL_LIST: usize = 0xa8;
const SAMPLE_VALUES: usize = 0x14;
const FREQUENCY_CONTROLLERS: u8 = 3;
const CONTROLLERS_OFF: u8 = 0;
const CONTROLLERS_ON: u8 = 2;
const CONTROLLER_WORD: usize = 0x1c;
const CONTROLLER_MASK: u8 = 4;

/// One rail of a point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rail {
    pub target_uv: u32,
    pub floor_uv: u32,
}

/// One operating point: both rails (`RAILS` order) and the four clocks (`DOMAINS` order).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Point {
    pub rails: [Rail; RAILS],
    pub clocks: [u32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Up,
    Down,
}

/// What a point is checked against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    /// The step 9 read-back per rail (#21, #22), µV.
    pub readback_uv: [u32; RAILS],
    /// The highest voltage the guard window allows per rail, µV (`window_caps`).
    pub cap_uv: [u32; RAILS],
    /// The counter's kHz per domain (`DOMAINS` order).
    pub reported_khz: [u32; 4],
    /// Stock's first-point voltage per rail on this card (`first_point_uv`), µV.
    pub minimum_uv: [u32; RAILS],
    /// Stock's voltage per rail with `SECOND_POINT_KHZ` on this card (`second_point_uv`), µV.
    pub second_minimum_uv: [u32; RAILS],
}

/// Why `check` refuses a point (note value: reason << 8 | rail or domain index).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// No read-back for the rail (0 µV).
    NoReadback = 1,
    /// A target more than one step above the read-back.
    AboveStep = 2,
    /// A target above the guard window's voltage.
    AboveCap = 3,
    /// A zero target or floor.
    Zero = 4,
    /// A floor above its target.
    FloorAboveTarget = 5,
    /// A counter that did not report (0 kHz).
    ClockNotReported = 6,
    // 7 (a clock not equal to the counter) is retired with the constant clocks.
    /// A clock or a counter above `CLOCK_CEILING_KHZ`.
    AboveCeiling = 8,
    /// A clock not equal to the constant of its point (`FIRST_POINT_KHZ`, or in step 14's
    /// second point `SECOND_POINT_KHZ`).
    ClockNotFirstPoint = 9,
    /// A counter that does not fit its clock (`counter_fits`).
    CounterOff = 10,
    /// A target below the voltage stock used with this point's clocks on this card.
    BelowFirstPoint = 11,
    /// Step 3.5: a target or floor not exactly the read-back.
    NotReadback = 12,
    /// One rail's target rises and the other's falls (`order` gives no order for it).
    Mixed = 13,
}

/// A refusal and the rail (0, 1) or domain (0..3, `DOMAINS` order) it concerns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refused {
    pub reason: Refusal,
    pub index: u8,
}

impl Refused {
    pub const fn code(self) -> u32 {
        (self.reason as u32) << 8 | self.index as u32
    }
}

/// The hard limits of step 3.4 (`check_point` with the first-point clocks, one step allowed).
pub fn check(point: &Point, limits: &Limits) -> Result<(), Refused> {
    check_point(point, limits, Clocks::First, false)
}

/// The hard limits of steps 3.4 and 3.5. Every voltage request goes through this first; a point
/// that fails is not sent and the step ends. `exact` (3.5): every target and floor equals the
/// read-back.
pub fn check_point(
    point: &Point,
    limits: &Limits,
    clocks: Clocks,
    exact: bool,
) -> Result<(), Refused> {
    let (allowed, minimum) = match clocks {
        Clocks::First => (FIRST_POINT_KHZ, limits.minimum_uv),
        Clocks::Second => (SECOND_POINT_KHZ, limits.second_minimum_uv),
    };
    for (index, (rail, (&readback, &cap))) in point
        .rails
        .iter()
        .zip(limits.readback_uv.iter().zip(&limits.cap_uv))
        .enumerate()
    {
        let refuse = |reason| {
            Err(Refused {
                reason,
                index: index as u8,
            })
        };
        if readback == 0 {
            return refuse(Refusal::NoReadback);
        }
        if rail.target_uv == 0 || rail.floor_uv == 0 {
            return refuse(Refusal::Zero);
        }
        if rail.target_uv > readback.saturating_add(STEP_UV) {
            return refuse(Refusal::AboveStep);
        }
        if rail.target_uv > cap {
            return refuse(Refusal::AboveCap);
        }
        if rail.floor_uv > rail.target_uv {
            return refuse(Refusal::FloorAboveTarget);
        }
        if rail.target_uv < minimum[index] {
            return refuse(Refusal::BelowFirstPoint);
        }
        if exact && (rail.target_uv != readback || rail.floor_uv != readback) {
            return refuse(Refusal::NotReadback);
        }
    }
    for (index, (&clock, &reported)) in point.clocks.iter().zip(&limits.reported_khz).enumerate() {
        let refuse = |reason| {
            Err(Refused {
                reason,
                index: index as u8,
            })
        };
        if reported == 0 || clock == 0 {
            return refuse(Refusal::ClockNotReported);
        }
        if clock > CLOCK_CEILING_KHZ[index] || reported > CLOCK_CEILING_KHZ[index] {
            return refuse(Refusal::AboveCeiling);
        }
        if clock != allowed[index] {
            return refuse(Refusal::ClockNotFirstPoint);
        }
        if !counter_fits_clock(index, reported, allowed[index]) {
            return refuse(Refusal::CounterOff);
        }
    }
    Ok(())
}

/// The highest voltage per rail the guard window allows: rail 0 the GPIO-VID code floor
/// (1.2 V - 6.25 mV x floor), rail 1 the PWM duty cap (0.3 V + cap / period V).
pub fn window_caps(vid_floor: u32, pwm_cap: u32, pwm_period: u32) -> [u32; RAILS] {
    [
        gp100_guard::vid_microvolts(vid_floor),
        gp100_guard::pwm_microvolts(pwm_cap, pwm_period),
    ]
}

/// The point at the read-back voltages (target = floor) and stock's first-point clocks, with
/// both targets `raise_uv` higher (floors unchanged).
pub fn point_at(limits: &Limits, raise_uv: u32) -> Point {
    point_with(limits, raise_uv, Clocks::First)
}

/// `point_at` with the clocks of `clocks`.
pub fn point_with(limits: &Limits, raise_uv: u32, clocks: Clocks) -> Point {
    let mut point = Point {
        clocks: clocks.khz(),
        ..Point::default()
    };
    for (rail, &readback) in point.rails.iter_mut().zip(&limits.readback_uv) {
        rail.target_uv = readback.saturating_add(raise_uv);
        rail.floor_uv = readback;
    }
    point
}

fn put_u32(out: &mut [u8], at: usize, value: u32) {
    for (destination, byte) in out[at..at + 4].iter_mut().zip(value.to_le_bytes()) {
        *destination = core::hint::black_box(byte);
    }
}

fn word(bytes: &[u8], at: usize) -> u32 {
    let mut value = [0u8; 4];
    for (index, byte) in value.iter_mut().enumerate() {
        *byte = bytes.get(at + index).copied().unwrap_or(0);
    }
    u32::from_le_bytes(value)
}

/// Zeroes `out[..bytes]` (byte loop: the kernel module may not call memset) and writes the
/// unit and function; the transport fills +4 and +0xc..+0x10.
fn start(out: &mut [u8], bytes: usize, unit: u8, function: u8) -> Option<()> {
    let out = out.get_mut(..bytes)?;
    for byte in out.iter_mut() {
        *byte = core::hint::black_box(0);
    }
    out[1] = unit;
    out[2] = function;
    Some(())
}

fn rail_records(point: &Point, out: &mut [u8], list: usize) {
    for (index, rail) in point.rails.iter().enumerate() {
        let at = list + index * RAIL_RECORD;
        out[at] = index as u8;
        put_u32(out, at + 4, rail.target_uv);
        put_u32(out, at + 8, rail.floor_uv);
    }
}

/// VOLT_POLICY_SANITY_CHECK (`VOLT_SANITY`) or VOLT_SET_VOLTAGE (`VOLT_SET`) for `point` into
/// `out`; returns the RPC size. The caller has already passed `check`.
pub fn volt_request(point: &Point, function: u8, out: &mut [u8]) -> Option<usize> {
    if function != VOLT_SANITY && function != VOLT_SET {
        return None;
    }
    start(out, POINT_BYTES, VOLT_UNIT, function)?;
    out[0x10] = VOLT_CLIENT;
    out[0x14] = RAILS as u8;
    rail_records(point, out, VOLT_LIST);
    for index in RAILS..VOLT_RECORDS {
        out[VOLT_LIST + index * RAIL_RECORD] = u8::MAX;
    }
    Some(POINT_BYTES)
}

/// The CLK set for `point`, domains in `direction` order; returns the RPC size.
pub fn clock_request(point: &Point, direction: Direction, out: &mut [u8]) -> Option<usize> {
    start(out, POINT_BYTES, CLK_UNIT, CLK_SET)?;
    out[0x10] = DOMAINS.len() as u8;
    for slot in 0..DOMAINS.len() {
        let index = match direction {
            Direction::Up => slot,
            Direction::Down => DOMAINS.len() - 1 - slot,
        };
        let at = CLOCK_LIST + slot * CLOCK_RECORD;
        put_u32(out, at, DOMAINS[index]);
        put_u32(out, at + 4, point.clocks[index]);
    }
    out[CLOCK_RAIL_COUNT] = RAILS as u8;
    rail_records(point, out, CLOCK_RAIL_LIST);
    Some(POINT_BYTES)
}

/// The counter sample of one domain (CLK function 9); returns the RPC size.
pub fn sample_request(domain: u32, out: &mut [u8]) -> Option<usize> {
    start(out, SAMPLE_BYTES, CLK_UNIT, CLK_SAMPLE)?;
    put_u32(out, 0x10, domain);
    Some(SAMPLE_BYTES)
}

/// The measured kHz of `domain` in a counter reply (0 when the firmware reports none).
pub fn sample_khz(reply: &[u8], domain: u32) -> u32 {
    if domain.count_ones() != 1 || word(reply, 0x10) != domain {
        return 0;
    }
    word(reply, SAMPLE_VALUES + 4 * domain.trailing_zeros() as usize)
}

/// CLK_LOAD feature 3 action 0, the frequency controllers off (stock #128's bytes, body CRC32
/// 4a1168f0); returns the RPC size.
pub fn controllers_off(out: &mut [u8]) -> Option<usize> {
    start(out, LOAD_BYTES, CLK_UNIT, CLK_LOAD)?;
    out[0x10] = FREQUENCY_CONTROLLERS;
    out[0x14] = CONTROLLERS_OFF;
    out[CONTROLLER_WORD] = CONTROLLER_MASK;
    Some(LOAD_BYTES)
}

/// The four CLK_LOAD feature 3 requests stock sends (identical on both cards in every
/// recording; body CRC32 in brackets): action 0 or 2 at +0x14, 4 or 0 at +0x1c.
/// - `HoldOn` (a0 x4, #128 and before every later point) [4a1168f0];
/// - `ResumeHold` (a2 x4, #134 and after every later point) [a62af66f];
/// - `Start` (a2 x0, #136, once after the first point) [29486138];
/// - `Stop` (a0 x0, #166, once at the end) [c573ffa7].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControllerLoad {
    HoldOn,
    ResumeHold,
    Start,
    Stop,
}

impl ControllerLoad {
    /// (action, the byte at +0x1c, stock's request number in start 1 on 0a).
    pub const fn fields(self) -> (u8, u8, u32) {
        match self {
            Self::HoldOn => (CONTROLLERS_OFF, CONTROLLER_MASK, 128),
            Self::ResumeHold => (CONTROLLERS_ON, CONTROLLER_MASK, 134),
            Self::Start => (CONTROLLERS_ON, 0, 136),
            Self::Stop => (CONTROLLERS_OFF, 0, 166),
        }
    }
}

/// One of stock's CLK_LOAD feature 3 requests (`ControllerLoad`); returns the RPC size.
pub fn controller_load(load: ControllerLoad, out: &mut [u8]) -> Option<usize> {
    let (action, word, _) = load.fields();
    start(out, LOAD_BYTES, CLK_UNIT, CLK_LOAD)?;
    out[0x10] = FREQUENCY_CONTROLLERS;
    out[0x14] = action;
    out[CONTROLLER_WORD] = word;
    Some(LOAD_BYTES)
}

/// VOLT_RAIL_GET_VOLTAGE for `rail`; returns the RPC size.
pub fn rail_request(rail: u8, out: &mut [u8]) -> Option<usize> {
    start(out, RAIL_GET_BYTES, VOLT_UNIT, VOLT_RAIL_GET)?;
    out[0x14] = rail;
    Some(RAIL_GET_BYTES)
}

/// The µV in a VOLT_RAIL_GET_VOLTAGE reply.
pub fn rail_uv(reply: &[u8]) -> u32 {
    word(reply, 0x10)
}

/// Step 3.4's sub-steps (`gp100_pmu_step` 10, 11, 12) and step 3.5's (13, 14).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubStep {
    A = 1,
    B = 2,
    C = 3,
    /// 3.5a: b with the clock-area snapshots and the 4 s watch.
    Watch = 4,
    /// 3.5c: 3.5a, then `SECOND_POINT_KHZ` and back.
    Second = 5,
}

impl SubStep {
    pub const fn from_u8(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::A),
            2 => Some(Self::B),
            3 => Some(Self::C),
            4 => Some(Self::Watch),
            5 => Some(Self::Second),
            _ => None,
        }
    }

    /// The actions in order.
    pub fn actions(self) -> &'static [Action] {
        match self {
            Self::A => &PLAN[..4],
            Self::B => &PLAN[..8],
            Self::C => &PLAN,
            Self::Watch => &WATCH_PLAN[..10],
            Self::Second => &WATCH_PLAN,
        }
    }

    /// PWM duty steps the guard allows above the snapshot (the GPIO-VID side follows the
    /// `gp100_pmu_vid_floor` parameter, see report 18f).
    pub const fn duty_rise(self) -> u32 {
        match self {
            Self::A | Self::B | Self::Watch | Self::Second => 0,
            Self::C => 1,
        }
    }

    /// Step 3.5: every target and floor exactly the read-back (`check_point`'s `exact`).
    pub const fn exact(self) -> bool {
        matches!(self, Self::Watch | Self::Second)
    }
}

/// One action of a sub-step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// The counter of every domain, sampled until it reports a value (`SAMPLE_TRIES`).
    Sample,
    /// VOLT_RAIL_GET_VOLTAGE rails 0 and 1, and the regulators read by the host.
    Rails,
    /// CLK_LOAD feature 3 action 0.
    ControllersOff,
    /// The triplet: `raise_uv` above the read-back, the constant `clocks`, in `direction` order.
    Point {
        raise_uv: u32,
        direction: Direction,
        clocks: Clocks,
    },
    /// `DWELL_MS` with the guard checked every pass, nothing sent.
    Dwell,
    /// One sample of each `RESAMPLED` counter, noted only (a status other than 0 still ends the
    /// sub-step).
    Resample,
    /// The `CLOCK_SNAPSHOT` registers, one 32-bit read each, noted only.
    Snapshot,
    /// `WATCH_MS` sampling each `RESAMPLED` counter every `WATCH_GAP_MS` (guard checked on every
    /// pass); noted only (a status other than 0 still ends the sub-step).
    Watch,
}

/// The counters sampled again after each point's dwell.
pub const RESAMPLED: [u32; 2] = [0x1000, 0x8000];

/// Counter samples per domain at most, `SAMPLE_GAP_MS` apart; the first non-zero answer ends the
/// loop. Stock's first sample of a start can read 0, and sub-step a on both cards needed 19
/// samples (about 1.8 s) before 0x1000 reported, so the limit leaves three times that.
pub const SAMPLE_TRIES: u32 = 60;
pub const SAMPLE_GAP_MS: u32 = 100;
/// The watch after a point: the firmware's own steps came 100 to 282 ms after an action 2 in
/// the recording.
pub const DWELL_MS: u32 = 400;
/// Step 3.5's watch: the counter updates about once a second (report 18i), so 4 s covers at
/// least three updates after the point.
pub const WATCH_MS: u32 = 4000;
pub const WATCH_GAP_MS: u32 = 100;
const _: () = assert!(WATCH_MS >= 4000 && WATCH_GAP_MS == SAMPLE_GAP_MS);

const fn up(raise_uv: u32) -> Action {
    Action::Point {
        raise_uv,
        direction: Direction::Up,
        clocks: Clocks::First,
    }
}

const PLAN: [Action; 16] = [
    Action::Sample,
    Action::Rails,
    Action::ControllersOff,
    Action::Rails,
    up(0),
    Action::Dwell,
    Action::Resample,
    Action::Rails,
    up(STEP_UV),
    Action::Dwell,
    Action::Resample,
    Action::Rails,
    Action::Point {
        raise_uv: 0,
        direction: Direction::Down,
        clocks: Clocks::First,
    },
    Action::Dwell,
    Action::Resample,
    Action::Rails,
];

const WATCH_PLAN: [Action; 20] = [
    Action::Sample,
    Action::Rails,
    Action::Snapshot,
    Action::ControllersOff,
    Action::Rails,
    up(0),
    Action::Snapshot,
    Action::Watch,
    Action::Snapshot,
    Action::Rails,
    Action::Point {
        raise_uv: 0,
        direction: Direction::Up,
        clocks: Clocks::Second,
    },
    Action::Snapshot,
    Action::Watch,
    Action::Snapshot,
    Action::Rails,
    Action::Point {
        raise_uv: 0,
        direction: Direction::Down,
        clocks: Clocks::First,
    },
    Action::Snapshot,
    Action::Watch,
    Action::Snapshot,
    Action::Rails,
];

/// The clock-area registers step 3.5 reads, in the order stock's host reads them in its first
/// point (both cards, every start: 0x132810 .. 0x13713c between #129 and #131, 0x137f2c,
/// 0x137180 and 0x137270 right after #131), then 0x137198 and 0x1373a0, which stock's host
/// polls thousands of times while the RTOS runs (0x137198 2418 times, 0x1373a0 814 times on 0a).
/// Each with the value stock read (the same on both cards, except 0x1371d0/d4/d8: card 0a read
/// 0x87100002 / 0x87100000 / 0x87100000 and wrote 0x87100202 before #131; card 09 read
/// 0x87100202, the value given here). Nothing else is read; nothing is written.
pub const CLOCK_SNAPSHOT: [(u32, u32); 22] = [
    (0x13_2810, 9),
    (0x13_7050, 9),
    (0x13_7030, 9),
    (0x13_70f0, 9),
    (0x13_2844, 1),
    (0x13_7120, 3),
    (0x13_7160, 0),
    (0x13_71d0, 0x8710_0202),
    (0x13_7100, 6),
    (0x13_7128, 3),
    (0x13_7168, 0),
    (0x13_71d8, 0x8710_0202),
    (0x13_7124, 3),
    (0x13_7164, 0),
    (0x13_71d4, 0x8710_0202),
    (0x13_717c, 0x4300_0103),
    (0x13_713c, 3),
    (0x13_7f2c, 0x3_0000),
    (0x13_7180, 0x2000_0003),
    (0x13_7270, 0x8710_0006),
    (0x13_7198, 0x0800_0003),
    (0x13_73a0, 0xa),
];

/// Bit n set when snapshot value n differs from stock's (`CLOCK_SNAPSHOT`).
pub fn snapshot_mismatch(values: &[u32; CLOCK_SNAPSHOT.len()]) -> u32 {
    values
        .iter()
        .enumerate()
        .fold(0, |mask, (index, &value)| mask | snapshot_bit(index, value))
}

/// `snapshot_mismatch`'s bit for value `index` alone (0 when it equals stock's).
pub fn snapshot_bit(index: usize, value: u32) -> u32 {
    match CLOCK_SNAPSHOT.get(index) {
        Some(&(_, stock)) if stock == value => 0,
        _ => 1 << index,
    }
}

/// The order of a point's voltage and clock requests (the sanity check always comes first).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// Sanity check, voltage, clocks (domains ascending).
    VoltageFirst,
    /// Sanity check, clocks (domains descending), voltage.
    ClockFirst,
}

impl Order {
    /// The domain order of the clock request: ascending with the voltage first, descending with
    /// the clocks first (stock's own domain order going up and going down).
    pub const fn domains(self) -> Direction {
        match self {
            Self::VoltageFirst => Direction::Up,
            Self::ClockFirst => Direction::Down,
        }
    }
}

/// The only order a point `to` may be sent in after `from`: the voltage first when any target
/// rises, the clocks first when any target falls, None (not sent) when one rises and the other
/// falls; at equal targets the voltage first when the GPC clock (0x1000) rises, the clocks first
/// otherwise. So no clock ever rises before the voltage that covers it (nvgpu's rule: voltage
/// first going up, frequency first going down). Stock sent the opposite (sanity, clocks,
/// voltage when its targets rose; sanity, voltage, clocks when they fell) with the rail targets
/// inside its clock request as well (report 18k).
pub fn order(from: &Point, to: &Point) -> Option<Order> {
    let rises = (0..RAILS).any(|rail| to.rails[rail].target_uv > from.rails[rail].target_uv);
    let falls = (0..RAILS).any(|rail| to.rails[rail].target_uv < from.rails[rail].target_uv);
    match (rises, falls) {
        (true, true) => None,
        (true, false) => Some(Order::VoltageFirst),
        (false, true) => Some(Order::ClockFirst),
        (false, false) if to.clocks[0] > from.clocks[0] => Some(Order::VoltageFirst),
        (false, false) => Some(Order::ClockFirst),
    }
}

/// The firmware requests of a point in `order`: (unit, function) and the stock index noted (the
/// index of the stock request of that function: #129..#131 with the voltage first, #159..#161
/// with the clocks first).
pub const fn triplet(order: Order) -> [(u8, u8, u16); 3] {
    match order {
        Order::VoltageFirst => [
            (VOLT_UNIT, VOLT_SANITY, 129),
            (VOLT_UNIT, VOLT_SET, 131),
            (CLK_UNIT, CLK_SET, 130),
        ],
        Order::ClockFirst => [
            (VOLT_UNIT, VOLT_SANITY, 159),
            (CLK_UNIT, CLK_SET, 161),
            (VOLT_UNIT, VOLT_SET, 160),
        ],
    }
}

/// What a read-back after `action_index` must equal, per rail: the target of the last point
/// sent, or the step 9 read-back before any point.
pub fn expected_rails(sub: SubStep, action_index: usize, readback: [u32; RAILS]) -> [u32; RAILS] {
    let mut expected = readback;
    for action in &sub.actions()[..action_index.min(sub.actions().len())] {
        if let Action::Point { raise_uv, .. } = *action {
            expected = [
                readback[0].saturating_add(raise_uv),
                readback[1].saturating_add(raise_uv),
            ];
        }
    }
    expected
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::gpu::gp100_replay::{crc32, HEADER_BYTES};

    /// Card 0a, step 9: rails 687.5 / 693.75 mV, window floor 82 (no VID rise), duty cap 64.
    fn limits_0a() -> Limits {
        Limits {
            readback_uv: [687_500, 693_750],
            cap_uv: window_caps(82, 64, 160),
            // Sub-step a on card 0a.
            reported_khz: [499_573, 1_544_062, 1_544_062, 1_670_624],
            minimum_uv: first_point_uv(0, 0x0a, 0, 0),
            second_minimum_uv: second_point_uv(0, 0x0a, 0, 0),
        }
    }

    fn body(request: &[u8]) -> u32 {
        crc32(&request[HEADER_BYTES..])
    }

    /// Stock 0a start 1, #129..#131 at 675.0 / 681.25 mV and the idle clocks.
    fn stock_point() -> Point {
        Point {
            rails: [
                Rail {
                    target_uv: 675_000,
                    floor_uv: 675_000,
                },
                Rail {
                    target_uv: 681_250,
                    floor_uv: 681_250,
                },
            ],
            clocks: [810_000, 1_544_000, 1_544_000, 1_670_000],
        }
    }

    #[test]
    fn requests_match_the_stock_layouts() {
        let mut out = [0u8; 0x214];
        let point = stock_point();
        assert_eq!(
            volt_request(&point, VOLT_SANITY, &mut out),
            Some(POINT_BYTES)
        );
        assert_eq!(&out[..3], &[0, 0x0e, 0x05]);
        assert_eq!(body(&out[..POINT_BYTES]), 0x0375_ef53);
        assert_eq!(volt_request(&point, VOLT_SET, &mut out), Some(POINT_BYTES));
        assert_eq!(out[2], 0x02);
        assert_eq!(body(&out[..POINT_BYTES]), 0x0375_ef53);
        assert_eq!(volt_request(&point, 3, &mut out), None);
        assert_eq!(
            clock_request(&point, Direction::Up, &mut out),
            Some(POINT_BYTES)
        );
        assert_eq!(&out[..3], &[0, 0x0d, 0x0b]);
        assert_eq!(body(&out[..POINT_BYTES]), 0x4ec6_bada);
        assert_eq!(controllers_off(&mut out), Some(LOAD_BYTES));
        assert_eq!(body(&out[..LOAD_BYTES]), 0x4a11_68f0);
        // Stock's four CLK_LOAD feature 3 requests, as recorded on both cards.
        for (load, crc) in [
            (ControllerLoad::HoldOn, 0x4a11_68f0),
            (ControllerLoad::ResumeHold, 0xa62a_f66f),
            (ControllerLoad::Start, 0x2948_6138),
            (ControllerLoad::Stop, 0xc573_ffa7),
        ] {
            assert_eq!(controller_load(load, &mut out), Some(LOAD_BYTES));
            assert_eq!(&out[..3], &[0, 0x0d, 0x0a]);
            assert_eq!(body(&out[..LOAD_BYTES]), crc);
        }
        // The descending point: domains reversed, rails as before (stock #161 layout).
        // Stock #159..#161 (the teardown point, 681.25 / 687.5 mV, idle clocks).
        let down = Point {
            rails: [
                Rail {
                    target_uv: 681_250,
                    floor_uv: 681_250,
                },
                Rail {
                    target_uv: 687_500,
                    floor_uv: 687_500,
                },
            ],
            ..point
        };
        clock_request(&down, Direction::Down, &mut out).unwrap();
        assert_eq!(body(&out[..POINT_BYTES]), 0x4482_10d9);
        clock_request(&point, Direction::Down, &mut out).unwrap();
        assert_eq!(word(&out, 0x14), 0x8000);
        assert_eq!(word(&out, 0x18), 1_670_000);
        assert_eq!(word(&out, 0x38), 0x1000);
        assert_eq!(word(&out, 0x3c), 810_000);
        assert_eq!(out[0xa4], 2);
        assert_eq!(word(&out, 0xac), 675_000);
        assert_eq!(out[0xc0], 1);
        assert_eq!(word(&out, 0xc8), 681_250);
        // Counter sample and rail get.
        assert_eq!(sample_request(0x1000, &mut out), Some(SAMPLE_BYTES));
        assert_eq!(&out[..3], &[0, 0x0d, 0x09]);
        assert_eq!(word(&out, 0x10), 0x1000);
        assert!(out[0x14..SAMPLE_BYTES].iter().all(|&byte| byte == 0));
        assert_eq!(rail_request(1, &mut out), Some(RAIL_GET_BYTES));
        assert_eq!(&out[..3], &[0, 0x0e, 0x04]);
        assert_eq!(out[0x14], 1);
        // A buffer too short refuses.
        assert_eq!(volt_request(&point, VOLT_SET, &mut out[..0x40]), None);
    }

    #[test]
    fn counter_replies_decode_per_domain_bit() {
        let mut reply = [0u8; SAMPLE_BYTES];
        put_u32(&mut reply, 0x10, 0x1000);
        put_u32(&mut reply, 0x44, 2_657_789);
        assert_eq!(sample_khz(&reply, 0x1000), 2_657_789);
        assert_eq!(sample_khz(&reply, 0x8000), 0);
        put_u32(&mut reply, 0x10, 0x8000);
        put_u32(&mut reply, 0x50, 2_379_351);
        assert_eq!(sample_khz(&reply, 0x8000), 2_379_351);
        assert_eq!(sample_khz(&reply, 0x9000), 0);
        assert_eq!(sample_khz(&reply[..0x20], 0x8000), 0);
    }

    #[test]
    fn identity_point_passes_and_one_step_needs_the_window() {
        let limits = limits_0a();
        assert_eq!(check(&point_at(&limits, 0), &limits), Ok(()));
        // +1 step: the PWM rail fits the duty cap 64 (700 mV); the VID floor 82 allows none.
        let up = point_at(&limits, STEP_UV);
        assert_eq!(up.rails[0].floor_uv, 687_500);
        assert_eq!(
            check(&up, &limits),
            Err(Refused {
                reason: Refusal::AboveCap,
                index: 0
            })
        );
        let wider = Limits {
            cap_uv: window_caps(81, 64, 160),
            ..limits
        };
        assert_eq!(check(&up, &wider), Ok(()));
        // Card 09: 718.75 / 725 mV, floor 76, duty cap 69.
        let card09 = Limits {
            readback_uv: [718_750, 725_000],
            cap_uv: window_caps(76, 69, 160),
            reported_khz: [480_527, 1_544_062, 1_544_062, 1_670_624],
            minimum_uv: first_point_uv(0, 0x09, 0, 0),
            second_minimum_uv: second_point_uv(0, 0x09, 0, 0),
        };
        assert_eq!(check(&point_at(&card09, 0), &card09), Ok(()));
        assert_eq!(check(&point_at(&card09, STEP_UV), &card09), Ok(()));
    }

    #[test]
    fn hard_limits_refuse() {
        let wide = Limits {
            cap_uv: [1_000_000, 1_000_000],
            ..limits_0a()
        };
        let refused = |point: &Point| check(point, &wide).map_err(|r| (r.reason, r.index));
        // More than one step above the read-back, even inside the window.
        let mut point = point_at(&wide, STEP_UV + 1);
        assert_eq!(refused(&point), Err((Refusal::AboveStep, 0)));
        point.rails[0] = point_at(&wide, STEP_UV).rails[0];
        assert_eq!(refused(&point), Err((Refusal::AboveStep, 1)));
        assert_eq!(
            refused(&point_at(&wide, 2 * STEP_UV)),
            Err((Refusal::AboveStep, 0))
        );
        // Above the window: exactly at the cap passes, one µV over refuses.
        let tight = Limits {
            cap_uv: [687_500, 693_749],
            ..limits_0a()
        };
        assert_eq!(
            check(&point_at(&tight, 0), &tight).map_err(|r| r.code()),
            Err(0x301)
        );
        // Floors never above targets; zero values refused.
        let mut point = point_at(&wide, 0);
        point.rails[1].floor_uv = point.rails[1].target_uv + 1;
        assert_eq!(refused(&point), Err((Refusal::FloorAboveTarget, 1)));
        let mut point = point_at(&wide, 0);
        point.rails[0].floor_uv = 0;
        assert_eq!(refused(&point), Err((Refusal::Zero, 0)));
        let none = Limits {
            readback_uv: [0, 693_750],
            ..wide
        };
        assert_eq!(
            check(&point_at(&none, 0), &none).map_err(|r| r.reason),
            Err(Refusal::NoReadback)
        );
        // Clocks: exactly stock's first point, and the counter must have reported.
        assert_eq!(point_at(&wide, STEP_UV).clocks, FIRST_POINT_KHZ);
        let mut point = point_at(&wide, 0);
        point.clocks[2] += 1;
        assert_eq!(refused(&point), Err((Refusal::ClockNotFirstPoint, 2)));
        point.clocks[2] -= 2;
        assert_eq!(refused(&point), Err((Refusal::ClockNotFirstPoint, 2)));
        let silent = Limits {
            reported_khz: [810_000, 0, 1_544_000, 1_670_000],
            ..wide
        };
        assert_eq!(
            check(&point_at(&silent, 0), &silent).map_err(|r| (r.reason, r.index)),
            Err((Refusal::ClockNotReported, 1))
        );
    }

    #[test]
    fn clocks_never_above_the_stock_ceiling() {
        assert_eq!(
            CLOCK_CEILING_KHZ,
            [2_670_285, 2_620_035, 2_568_780, 2_390_895]
        );
        for index in 0..4 {
            // A clock at the ceiling is not refused as above it (it is not the first point);
            // one kHz over is.
            let limits = limits_0a();
            let mut point = point_at(&limits, 0);
            point.clocks[index] = CLOCK_CEILING_KHZ[index];
            assert_eq!(
                check(&point, &limits).map_err(|r| r.code()),
                Err(0x900 | index as u32)
            );
            point.clocks[index] += 1;
            assert_eq!(
                check(&point, &limits).map_err(|r| r.code()),
                Err(0x800 | index as u32)
            );
            // The same for a counter.
            let mut over = limits;
            over.reported_khz[index] = CLOCK_CEILING_KHZ[index];
            assert_eq!(
                check(&point_at(&over, 0), &over).map_err(|r| r.code()),
                Err(0xa00 | index as u32)
            );
            over.reported_khz[index] += 1;
            assert_eq!(
                check(&point_at(&over, 0), &over).map_err(|r| r.code()),
                Err(0x800 | index as u32)
            );
        }
        // A garbage counter value is refused as above the ceiling, not sent.
        let mut garbage = limits_0a();
        garbage.reported_khz[3] = u32::MAX;
        assert_eq!(
            check(&point_at(&garbage, 0), &garbage).map_err(|r| r.reason),
            Err(Refusal::AboveCeiling)
        );
    }

    #[test]
    fn counters_must_fit_the_first_point() {
        // 0x1000: anything up to the clock + 0.1 % (810810), however low.
        assert!(counter_fits(0, 1));
        assert!(counter_fits(0, 499_573));
        assert!(counter_fits(0, 810_810));
        assert!(!counter_fits(0, 810_811));
        // The others: within 0.1 % on either side (1544000: 1542456..1545544).
        assert!(counter_fits(1, 1_545_544));
        assert!(!counter_fits(1, 1_545_545));
        assert!(counter_fits(2, 1_542_456));
        assert!(!counter_fits(2, 1_542_455));
        assert!(counter_fits(3, 1_671_670));
        assert!(!counter_fits(3, 1_671_671));
        assert!(!counter_fits(3, 1_668_329));
        let mut off = limits_0a();
        off.reported_khz[2] = 1_542_455;
        assert_eq!(
            check(&point_at(&off, 0), &off).map_err(|r| r.code()),
            Err(0xa02)
        );
    }

    #[test]
    fn targets_never_below_stocks_first_point() {
        assert_eq!(first_point_uv(0, 0x0a, 0, 0), [675_000, 681_250]);
        assert_eq!(first_point_uv(0, 0x09, 0, 0), [712_500, 718_750]);
        assert_eq!(first_point_uv(0, 0x41, 0, 0), [712_500, 718_750]);
        for rail in 0..RAILS {
            let mut at = Limits {
                cap_uv: [1_000_000, 1_000_000],
                ..limits_0a()
            };
            at.readback_uv[rail] = at.minimum_uv[rail];
            assert_eq!(check(&point_at(&at, 0), &at), Ok(()));
            let mut below = at;
            below.readback_uv[rail] -= 1;
            assert_eq!(
                check(&point_at(&below, 0), &below).map_err(|r| r.code()),
                Err(0xb00 | rail as u32)
            );
        }
        // Card 0a's read-backs on an unknown address (card 09's pair) are refused.
        let unknown = Limits {
            minimum_uv: first_point_uv(0, 0x41, 0, 0),
            ..limits_0a()
        };
        assert_eq!(
            check(&point_at(&unknown, 0), &unknown).map_err(|r| r.code()),
            Err(0xb00)
        );
    }

    #[test]
    fn sub_steps_build_on_each_other() {
        let a = SubStep::A.actions();
        let b = SubStep::B.actions();
        let c = SubStep::C.actions();
        assert_eq!(
            a,
            &[
                Action::Sample,
                Action::Rails,
                Action::ControllersOff,
                Action::Rails
            ]
        );
        assert_eq!(&b[..a.len()], a);
        assert_eq!(&c[..b.len()], b);
        assert!(!a
            .iter()
            .any(|action| matches!(action, Action::Point { .. })));
        let points: std::vec::Vec<_> = c
            .iter()
            .filter_map(|action| match *action {
                Action::Point {
                    raise_uv,
                    direction,
                    ..
                } => Some((raise_uv, direction)),
                _ => None,
            })
            .collect();
        assert_eq!(
            points,
            [
                (0, Direction::Up),
                (STEP_UV, Direction::Up),
                (0, Direction::Down)
            ]
        );
        // Every point is followed by a dwell and both rails.
        for (index, action) in c.iter().enumerate() {
            if matches!(action, Action::Point { .. }) {
                assert_eq!(c[index + 1], Action::Dwell);
                assert_eq!(c[index + 2], Action::Resample);
                assert_eq!(c[index + 3], Action::Rails);
            }
        }
        assert_eq!(SubStep::from_u8(0), None);
        assert_eq!(SubStep::from_u8(3), Some(SubStep::C));
        assert_eq!(SubStep::C.duty_rise(), 1);
        assert_eq!(SubStep::B.duty_rise(), 0);
        // Voltage first: sanity, voltage, clocks; clocks first: sanity, clocks, voltage.
        assert_eq!(
            triplet(Order::VoltageFirst).map(|(unit, function, _)| (unit, function)),
            [(0x0e, 5), (0x0e, 2), (0x0d, 0x0b)]
        );
        assert_eq!(
            triplet(Order::ClockFirst).map(|(unit, function, _)| (unit, function)),
            [(0x0e, 5), (0x0d, 0x0b), (0x0e, 2)]
        );
        let readback = [687_500, 693_750];
        assert_eq!(expected_rails(SubStep::C, 1, readback), readback);
        assert_eq!(expected_rails(SubStep::C, 11, readback), [693_750, 700_000]);
        assert_eq!(expected_rails(SubStep::C, 15, readback), readback);
        assert_eq!((a.len(), b.len(), c.len()), (4, 8, 16));
    }

    /// A 216-byte point of the given rails (target = floor) and clocks.
    fn stock_at(rails: [u32; RAILS], clocks: [u32; 4]) -> Point {
        Point {
            rails: rails.map(|uv| Rail {
                target_uv: uv,
                floor_uv: uv,
            }),
            clocks,
        }
    }

    #[test]
    fn second_point_requests_match_stock() {
        let mut out = [0u8; 0x214];
        // Card 0a start 3 #232..#234 (681.25 / 681.25 mV).
        let point = stock_at([681_250, 681_250], SECOND_POINT_KHZ);
        volt_request(&point, VOLT_SANITY, &mut out).unwrap();
        assert_eq!(body(&out[..POINT_BYTES]), 0x8174_857b);
        clock_request(&point, Direction::Up, &mut out).unwrap();
        assert_eq!(body(&out[..POINT_BYTES]), 0xb1ee_efb8);
        volt_request(&point, VOLT_SET, &mut out).unwrap();
        assert_eq!(body(&out[..POINT_BYTES]), 0x8174_857b);
        // Card 09 start 2 #183..#185 and start 3 #210..#212 (712.5 / 718.75 mV).
        let point = stock_at([712_500, 718_750], SECOND_POINT_KHZ);
        volt_request(&point, VOLT_SET, &mut out).unwrap();
        assert_eq!(body(&out[..POINT_BYTES]), 0x74e2_4bfa);
        clock_request(&point, Direction::Up, &mut out).unwrap();
        assert_eq!(body(&out[..POINT_BYTES]), 0x0c15_8392);
        // Our builder at the read-backs: the stock layout with only the voltages changed.
        let ours = point_with(&limits_0a(), 0, Clocks::Second);
        assert_eq!(ours, stock_at([687_500, 693_750], SECOND_POINT_KHZ));
        clock_request(&ours, Direction::Up, &mut out).unwrap();
        assert_eq!(word(&out, 0x18), 1_037_000);
        assert_eq!(word(&out, 0xac), 687_500);
        assert_eq!(word(&out, 0xc8), 693_750);
    }

    #[test]
    fn step_3_5_limits() {
        let limits = limits_0a();
        let code =
            |point: &Point, clocks| check_point(point, &limits, clocks, true).map_err(|r| r.code());
        // Both 3.5 points at the read-backs pass.
        assert_eq!(
            code(&point_with(&limits, 0, Clocks::First), Clocks::First),
            Ok(())
        );
        assert_eq!(
            code(&point_with(&limits, 0, Clocks::Second), Clocks::Second),
            Ok(())
        );
        // Exact read-back: one µV either side of target or floor refuses (0xc00 | rail).
        for rail in 0..RAILS {
            let mut point = point_with(&limits, 0, Clocks::Second);
            point.rails[rail].target_uv -= 1;
            point.rails[rail].floor_uv -= 1;
            assert_eq!(code(&point, Clocks::Second), Err(0xc00 | rail as u32));
            let mut point = point_with(&limits, 0, Clocks::Second);
            point.rails[rail].floor_uv -= 1;
            assert_eq!(code(&point, Clocks::Second), Err(0xc00 | rail as u32));
        }
        // A raised point is refused in 3.5 (above the window first if the window is tight).
        let wide = Limits {
            cap_uv: [1_000_000, 1_000_000],
            ..limits
        };
        assert_eq!(
            check_point(
                &point_with(&wide, STEP_UV, Clocks::Second),
                &wide,
                Clocks::Second,
                true
            )
            .map_err(|r| r.code()),
            Err(0xc00)
        );
        // Each clock exactly its point's constant: one kHz either side refuses, and each
        // point's clocks under the other's rule refuse at 0x1000.
        for index in 0..4 {
            for delta in [1i64, -1] {
                let mut point = point_with(&limits, 0, Clocks::Second);
                point.clocks[index] = (i64::from(point.clocks[index]) + delta) as u32;
                assert_eq!(code(&point, Clocks::Second), Err(0x900 | index as u32));
            }
        }
        assert_eq!(
            code(&point_with(&limits, 0, Clocks::Second), Clocks::First),
            Err(0x900)
        );
        assert_eq!(
            code(&point_with(&limits, 0, Clocks::First), Clocks::Second),
            Err(0x900)
        );
        // 0x1000's counter may be at most 1037000 x 1.001 before the second point.
        let mut high = limits;
        high.reported_khz[0] = 1_038_037;
        assert_eq!(
            check_point(
                &point_with(&high, 0, Clocks::Second),
                &high,
                Clocks::Second,
                true
            ),
            Ok(())
        );
        high.reported_khz[0] += 1;
        assert_eq!(
            check_point(
                &point_with(&high, 0, Clocks::Second),
                &high,
                Clocks::Second,
                true
            )
            .map_err(|r| r.code()),
            Err(0xa00)
        );
        // Stock's voltage with the second point's clocks per card, at or above it only.
        assert_eq!(second_point_uv(0, 0x0a, 0, 0), [681_250, 681_250]);
        assert_eq!(second_point_uv(0, 0x09, 0, 0), [712_500, 718_750]);
        assert_eq!(second_point_uv(0, 0x41, 0, 0), [712_500, 718_750]);
        for rail in 0..RAILS {
            let mut at = wide;
            at.readback_uv[rail] = at.second_minimum_uv[rail].max(at.minimum_uv[rail]);
            assert_eq!(
                check_point(
                    &point_with(&at, 0, Clocks::Second),
                    &at,
                    Clocks::Second,
                    true
                ),
                Ok(())
            );
            at.readback_uv[rail] = at.second_minimum_uv[rail] - 1;
            assert_eq!(
                check_point(
                    &point_with(&at, 0, Clocks::Second),
                    &at,
                    Clocks::Second,
                    true
                )
                .map_err(|r| r.code()),
                Err(0xb00 | rail as u32)
            );
        }
        // Card 0a's read-backs on an unknown address are refused (card 09's pair is higher).
        let unknown = Limits {
            second_minimum_uv: second_point_uv(0, 0x41, 0, 0),
            ..limits
        };
        assert_eq!(
            check_point(
                &point_with(&unknown, 0, Clocks::Second),
                &unknown,
                Clocks::Second,
                true
            )
            .map_err(|r| r.code()),
            Err(0xb00)
        );
        // Ceilings unchanged.
        assert!(SECOND_POINT_KHZ
            .iter()
            .zip(&CLOCK_CEILING_KHZ)
            .all(|(clock, ceiling)| clock < ceiling));
        // 3.4's rule is unchanged: one step allowed there.
        assert_eq!(check(&point_at(&wide, STEP_UV), &wide), Ok(()));
    }

    #[test]
    fn step_3_5_plans() {
        let b = SubStep::B.actions();
        let watch = SubStep::Watch.actions();
        let second = SubStep::Second.actions();
        assert_eq!((watch.len(), second.len()), (10, 20));
        assert_eq!(&second[..watch.len()], watch);
        assert!(SubStep::Watch.exact() && SubStep::Second.exact() && !SubStep::C.exact());
        assert_eq!(
            (SubStep::Watch.duty_rise(), SubStep::Second.duty_rise()),
            (0, 0)
        );
        assert_eq!(SubStep::from_u8(4), Some(SubStep::Watch));
        assert_eq!(SubStep::from_u8(5), Some(SubStep::Second));
        assert_eq!(SubStep::from_u8(6), None);
        // 3.5a is b with the snapshots and the watch: b's actions without Dwell and Resample.
        let skeleton: std::vec::Vec<_> = watch
            .iter()
            .filter(|action| !matches!(action, Action::Snapshot | Action::Watch))
            .copied()
            .collect();
        let b_skeleton: std::vec::Vec<_> = b
            .iter()
            .filter(|action| !matches!(action, Action::Dwell | Action::Resample))
            .copied()
            .collect();
        assert_eq!(skeleton, b_skeleton);
        // The snapshot before #128, and after every point: snapshot, watch, snapshot, rails.
        assert_eq!(watch[2], Action::Snapshot);
        assert_eq!(watch[3], Action::ControllersOff);
        let points: std::vec::Vec<_> = second
            .iter()
            .enumerate()
            .filter_map(|(index, action)| match *action {
                Action::Point {
                    raise_uv,
                    direction,
                    clocks,
                } => Some((index, raise_uv, direction, clocks)),
                _ => None,
            })
            .collect();
        assert_eq!(
            points,
            [
                (5, 0, Direction::Up, Clocks::First),
                (10, 0, Direction::Up, Clocks::Second),
                (15, 0, Direction::Down, Clocks::First)
            ]
        );
        for &(index, ..) in &points {
            assert_eq!(
                second[index + 1..index + 5],
                [
                    Action::Snapshot,
                    Action::Watch,
                    Action::Snapshot,
                    Action::Rails
                ]
            );
        }
        // No raise anywhere, so every read-back must equal the step 9 read-back.
        let readback = [687_500, 693_750];
        for index in 0..second.len() {
            assert_eq!(expected_rails(SubStep::Second, index, readback), readback);
        }
    }

    #[test]
    fn snapshot_reads_only_stock_registers() {
        let addresses: std::vec::Vec<u32> = CLOCK_SNAPSHOT.iter().map(|&(a, _)| a).collect();
        // The clock area only, 32-bit aligned, each once, nothing in 0x9a02f0..0x9a0318.
        for (index, &address) in addresses.iter().enumerate() {
            assert!((0x13_2000..0x13_8000).contains(&address));
            assert_eq!(address % 4, 0);
            assert!(!(0x9a_02f0..=0x9a_0318).contains(&address));
            assert!(!addresses[..index].contains(&address));
        }
        // Not GP107's NAFLL registers, which stock's host never reads on GP100.
        for nafll in [
            0x1e_0200, 0x1e_0258, 0x1e_0600, 0x1e_0658, 0x13_6400, 0x13_6458, 0x13_6e00,
        ] {
            assert!(!addresses.contains(&nafll));
        }
        let mut values = CLOCK_SNAPSHOT.map(|(_, stock)| stock);
        assert_eq!(snapshot_mismatch(&values), 0);
        // Card 0a's LDIVs as read before stock's own write.
        values[7] = 0x8710_0002;
        values[11] = 0x8710_0000;
        values[14] = 0x8710_0000;
        assert_eq!(snapshot_mismatch(&values), 1 << 7 | 1 << 11 | 1 << 14);
    }

    #[test]
    fn order_never_raises_a_clock_before_the_voltage() {
        let at = |uv: [u32; RAILS], gpc: u32| stock_at(uv, [gpc, 1_544_000, 1_544_000, 1_670_000]);
        let low = at([681_250, 687_500], 810_000);
        // A rise on either rail: voltage first, whatever the clocks do.
        for to in [
            at([687_500, 687_500], 810_000),
            at([681_250, 693_750], 2_000_000),
            at([687_500, 693_750], 500_000),
        ] {
            assert_eq!(order(&low, &to), Some(Order::VoltageFirst));
            assert_eq!(order(&to, &low), Some(Order::ClockFirst));
        }
        // Equal voltages: by the GPC clock.
        assert_eq!(
            order(&low, &at([681_250, 687_500], 1_037_000)),
            Some(Order::VoltageFirst)
        );
        assert_eq!(
            order(&at([681_250, 687_500], 1_037_000), &low),
            Some(Order::ClockFirst)
        );
        assert_eq!(order(&low, &low), Some(Order::ClockFirst));
        // One up, one down: no order.
        assert_eq!(order(&low, &at([687_500, 681_250], 810_000)), None);
        assert_eq!(Order::VoltageFirst.domains(), Direction::Up);
        assert_eq!(Order::ClockFirst.domains(), Direction::Down);
        // In every order the clock request comes after a voltage request that raises.
        let clock_at = |order| triplet(order).iter().position(|r| r.1 == CLK_SET);
        let volt_at = |order| triplet(order).iter().position(|r| r.1 == VOLT_SET);
        assert!(volt_at(Order::VoltageFirst) < clock_at(Order::VoltageFirst));
        assert!(clock_at(Order::ClockFirst) < volt_at(Order::ClockFirst));
    }
}
