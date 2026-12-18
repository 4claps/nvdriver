//! GP100 (Tesla P100) PMU RTOS, stage 3.6: the ladder (`gp100_pmu_step` 15, report 18k).
//!
//! Each card's ladder is made only of the operating points NVIDIA's 580 driver sent to that
//! card's PMU in the second recording (all four starts), one rung per distinct GPC clock
//! (0x1000), ascending. Where two recorded points share the GPC clock (card 09 at 1695000 and
//! 1847000), the one recorded more often is kept, then the one with the lower other clocks.
//!
//! Per rung:
//! - `clocks`: a recorded point's four kHz values verbatim (`DOMAINS` order: 0x1000, 0x4000,
//!   0x2000, 0x8000);
//! - `stock_uv`: the highest target stock gave each rail with these clocks on this card;
//! - `target_uv`: what the ladder asks for, the running maximum of `stock_uv` up the ladder, so
//!   the targets never fall while the clocks rise. It is at or above `stock_uv` and at most one
//!   6.25 mV step above it (checked again before every move); the floor equals the target;
//! - `recorded`: how many of stock's points had these clocks.
//!
//! Each move's three requests go in `gp100_operating_point::order`: the sanity check, then the
//! voltage before the clocks when a target rises (or the GPC clock rises at equal voltages), the
//! clocks before the voltage when a target falls; a move that raises one rail and lowers the
//! other is refused. A move exists only as the `(Point, Order)` that `check_move` returns.
//!
//! The GPC clock is open loop at or below `FFR_LIMIT_KHZ` (the fixed-frequency regime limit of
//! all nine FLLs in stock's CLK SET class 4, 810 MHz): at the first rung it stays at the boot
//! value, so arrival there only means "at or below the rung"; above it the counter must reach
//! the rung within 0.2 % for `ARRIVAL_STABLE_MS` (`Arrival`).

//!
//! Stage 3.7 (`gp100_pmu_perf`, report 18m): each card's built-in `Plan` uses the same table:
//! rung 0, then `PLAN_TOP_KHZ` (stock's under-load point) in one move and back in one move
//! (`Plan::check_jump`: every limit of a ladder move except adjacency), with `PLAN_MARGIN_STEPS`
//! on every target, the guard window computed from the targets (`plan_window`), and the card's
//! outer limit (`outer_limit_uv`, NVIDIA's own regulator maximum) above everything. Stage 3.8
//! (report 18n): from stage 1 a second move to stock's top (`PLAN_STAGE2_KHZ`), each target at
//! most the outer limit; if it does not arrive the plan goes back to stage 1 and holds it
//! (`AfterStage2`). `gp100_pmu_plan_top=1` keeps stage 1 only.

use super::gp100_operating_point::{order, Order, Point, Rail, CLOCK_CEILING_KHZ, RAILS, STEP_UV};

/// The fixed-frequency regime limit of every FLL in stock's CLK SET class 4 (810 MHz, both
/// cards), in the clock request's kHz.
pub const FFR_LIMIT_KHZ: u32 = 810_000;

/// One rung (see the module documentation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rung {
    pub clocks: [u32; 4],
    pub stock_uv: [u32; RAILS],
    pub target_uv: [u32; RAILS],
    pub recorded: u16,
}

const fn rung(
    clocks: [u32; 4],
    stock_uv: [u32; RAILS],
    target_uv: [u32; RAILS],
    recorded: u16,
) -> Rung {
    Rung {
        clocks,
        stock_uv,
        target_uv,
        recorded,
    }
}

impl Rung {
    /// The point of this rung: the targets, floors equal to them, the clocks.
    pub fn point(&self) -> Point {
        self.point_with(0)
    }

    /// `point` with `margin_uv` (`gp100_pmu_margin` steps) added to both targets and floors.
    pub fn point_with(&self, margin_uv: u32) -> Point {
        self.point_within(margin_uv, u32::MAX)
    }

    /// `point_with`, each target and floor at most `limit_uv` (the plan's outer limit).
    pub fn point_within(&self, margin_uv: u32, limit_uv: u32) -> Point {
        Point {
            rails: self.target_uv.map(|uv| {
                let uv = uv.saturating_add(margin_uv).min(limit_uv);
                Rail {
                    target_uv: uv,
                    floor_uv: uv,
                }
            }),
            clocks: self.clocks,
        }
    }
}

/// The ladder of the card at this PCI address; None (nothing sent) for any other card.
pub fn ladder(domain: u16, bus: u8, device: u8, function: u8) -> Option<&'static [Rung]> {
    match (domain, bus, device, function) {
        (0, 0x0a, 0, 0) => Some(&LADDER_0A),
        (0, 0x09, 0, 0) => Some(&LADDER_09),
        (0, 0x01, 0, 0) => Some(&LADDER_01),
        (0, 0x02, 0, 0) => Some(&LADDER_02),
        _ => None,
    }
}

/// Why a move is refused (note value: reason << 8 | rail, domain or 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    /// The card has no ladder.
    NoLadder = 1,
    /// The rung is past the end of the ladder.
    BeyondLadder = 2,
    /// Not the next rung up or down (the first move must go to rung 0).
    NotAdjacent = 3,
    /// A clock above `CLOCK_CEILING_KHZ`.
    AboveCeiling = 4,
    /// A target below stock's highest voltage for these clocks on this card.
    BelowStock = 5,
    /// A target more than one step above stock's highest voltage for these clocks.
    AboveStockStep = 6,
    /// A target above the guard window's voltage.
    AboveCap = 7,
    /// A move up that lowers a target, or a move down that raises one.
    WrongDirection = 8,
    /// One rail up and the other down.
    Mixed = 9,
    /// A zero target.
    Zero = 10,
    /// A margin of more than `MARGIN_MAX_STEPS` steps, or not a whole number of steps.
    Margin = 11,
    /// `gp100_pmu_perf` asked for, but the card has no plan, a value (`gp100_pmu_perf`,
    /// `gp100_pmu_plan_top`) is unknown, or the plan has no outer limit.
    NoPlan = 12,
}

/// The most steps of 6.25 mV `gp100_pmu_margin` may add to every rung's targets. Stock's
/// regulators were seen one step (card 0a) and three steps (card 09) above the highest target
/// its host asked for, and card 0a's clock does not pass 2151000 kHz at the table's voltage. The
/// guard window (NVIDIA's own regulator maximum per card at most) still bounds every target.
pub const MARGIN_MAX_STEPS: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refused {
    pub reason: Reason,
    pub index: u8,
}

impl Refused {
    pub const fn code(self) -> u32 {
        (self.reason as u32) << 8 | self.index as u32
    }
}

fn refuse<T>(reason: Reason, index: usize) -> Result<T, Refused> {
    Err(Refused {
        reason,
        index: index as u8,
    })
}

/// The hard limits of one move, checked before anything of it is built: from rung `from` (None:
/// the state step 9 left, `current`) to rung `to` of `ladder`, with the guard window's voltage
/// `cap_uv` per rail. Returns the point and its order.
pub fn check_move(
    ladder: &[Rung],
    from: Option<usize>,
    to: usize,
    current: &Point,
    cap_uv: [u32; RAILS],
) -> Result<(Point, Order), Refused> {
    check_move_with(ladder, from, to, current, cap_uv, 0)
}

/// `check_move` with `margin_uv` added to every target of the ladder (at most
/// `MARGIN_MAX_STEPS` whole steps; the table itself is checked against stock as before, and the
/// raised target against the guard window).
pub fn check_move_with(
    ladder: &[Rung],
    from: Option<usize>,
    to: usize,
    current: &Point,
    cap_uv: [u32; RAILS],
    margin_uv: u32,
) -> Result<(Point, Order), Refused> {
    if !margin_uv.is_multiple_of(STEP_UV) || margin_uv / STEP_UV > MARGIN_MAX_STEPS {
        return refuse(Reason::Margin, 0);
    }
    let Some(rung) = ladder.get(to) else {
        return refuse(Reason::BeyondLadder, 0);
    };
    let up = match from {
        None if to == 0 => None,
        Some(from) if to == from + 1 => Some(true),
        Some(from) if from == to + 1 => Some(false),
        _ => return refuse(Reason::NotAdjacent, 0),
    };
    check_to(rung, up, current, cap_uv, margin_uv, u32::MAX)
}

/// The limits of a move to `rung` once its direction is known (`up`: None into rung 0 from the
/// state step 9 left, which may go either way per rail but not mixed). Each target is the table
/// plus `margin_uv`, at most `limit_uv`, and never below stock's highest voltage for the clocks.
fn check_to(
    rung: &Rung,
    up: Option<bool>,
    current: &Point,
    cap_uv: [u32; RAILS],
    margin_uv: u32,
    limit_uv: u32,
) -> Result<(Point, Order), Refused> {
    for (index, (&clock, &ceiling)) in rung.clocks.iter().zip(&CLOCK_CEILING_KHZ).enumerate() {
        if clock == 0 || clock > ceiling {
            return refuse(Reason::AboveCeiling, index);
        }
    }
    for rail in 0..RAILS {
        let table = rung.target_uv[rail];
        if table == 0 {
            return refuse(Reason::Zero, rail);
        }
        if table < rung.stock_uv[rail] {
            return refuse(Reason::BelowStock, rail);
        }
        if table > rung.stock_uv[rail].saturating_add(STEP_UV) {
            return refuse(Reason::AboveStockStep, rail);
        }
        let target = table.saturating_add(margin_uv).min(limit_uv);
        if target < rung.stock_uv[rail] {
            return refuse(Reason::BelowStock, rail);
        }
        if target > cap_uv[rail] {
            return refuse(Reason::AboveCap, rail);
        }
        let now = current.rails[rail].target_uv;
        match up {
            Some(true) if target < now => return refuse(Reason::WrongDirection, rail),
            Some(false) if target > now => return refuse(Reason::WrongDirection, rail),
            _ => {}
        }
    }
    let point = rung.point_within(margin_uv, limit_uv);
    match order(current, &point) {
        Some(order) => Ok((point, order)),
        None => refuse(Reason::Mixed, 0),
    }
}

/// Every move of a climb to rung `top` and back, checked before anything is sent: the rung
/// exists, and each move up from the state step 9 left (`current`) through rung `top`, and each
/// move back down to rung 0, passes `check_move`. Returns the first refusal.
pub fn check_plan(
    ladder: &[Rung],
    top: usize,
    current: &Point,
    cap_uv: [u32; RAILS],
) -> Result<(), Refused> {
    check_plan_with(ladder, top, current, cap_uv, 0)
}

/// `check_plan` with `margin_uv` added to every target (`check_move_with`).
pub fn check_plan_with(
    ladder: &[Rung],
    top: usize,
    current: &Point,
    cap_uv: [u32; RAILS],
    margin_uv: u32,
) -> Result<(), Refused> {
    if top >= ladder.len() {
        return refuse(Reason::BeyondLadder, 0);
    }
    let (mut at, mut from) = (*current, None);
    for to in 0..=top {
        at = check_move_with(ladder, from, to, &at, cap_uv, margin_uv)?.0;
        from = Some(to);
    }
    for to in (0..top).rev() {
        at = check_move_with(ladder, from, to, &at, cap_uv, margin_uv)?.0;
        from = Some(to);
    }
    Ok(())
}

/// `gp100_pmu_perf`: what the built-in plan does at bring-up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Perf {
    /// 0: no plan (the ladder of `gp100_pmu_point`, as before).
    Off,
    /// 1: the plan, held until teardown (unbind, remove, suspend, shutdown).
    UntilTeardown,
    /// 2: the plan, held for `gp100_pmu_hold_s` (tests of the plan itself).
    TimeLimit,
}

impl Perf {
    /// None for any other value (refused: nothing is sent).
    pub const fn from_parameter(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Off),
            1 => Some(Self::UntilTeardown),
            2 => Some(Self::TimeLimit),
            _ => None,
        }
    }

    /// The hold limit in force (s): `HOLD_UNTIL_TEARDOWN` for `UntilTeardown`, otherwise
    /// `hold_limit_s` of `gp100_pmu_hold_s`.
    pub const fn hold_limit_s(self, parameter: u32) -> u32 {
        match self {
            Self::UntilTeardown => HOLD_UNTIL_TEARDOWN,
            Self::Off | Self::TimeLimit => hold_limit_s(parameter),
        }
    }
}

/// A hold limit that never passes: the hold ends at teardown, a guard trip or a failed read.
pub const HOLD_UNTIL_TEARDOWN: u32 = u32::MAX;

/// The plan's top: stock's under-load point (the point its host held most under the compute
/// load in the recordings, 24 times on 0a and 14 times on 09).
pub const PLAN_TOP_KHZ: u32 = 2_531_000;

/// The plan's stage 1 GPC clock on the card at this address: `PLAN_TOP_KHZ` on the ladder cards,
/// stock's base point (2379000, nvidia-smi 1189 MHz) on the cards at 01:00.0 / 02:00.0, which stock never ran at
/// `PLAN_TOP_KHZ`.
pub fn plan_top_khz(domain: u16, bus: u8, device: u8, function: u8) -> u32 {
    match (domain, bus, device, function) {
        (0, 0x01, 0, 0) | (0, 0x02, 0, 0) => 2_379_000,
        _ => PLAN_TOP_KHZ,
    }
}
/// The plan's margin, steps of 6.25 mV on every target (both cards reached `PLAN_TOP_KHZ` with
/// it, report 18m).
pub const PLAN_MARGIN_STEPS: u32 = 2;

/// The voltage nothing may exceed on a card, µV, whatever the parameters: NVIDIA's own regulator
/// maximum on that card in the recordings (0a 800 mV, 09 850 mV). None for any other card.
pub fn outer_limit_uv(domain: u16, bus: u8, device: u8, function: u8) -> Option<u32> {
    match (domain, bus, device, function) {
        (0, 0x0a, 0, 0) => Some(800_000),
        (0, 0x09, 0, 0) => Some(850_000),
        // 01:00.0 / 02:00.0: stock's highest target (825 mV) plus three steps, the most a regulator was
        // seen above its target on the ladder cards.
        (0, 0x01, 0, 0) | (0, 0x02, 0, 0) => Some(843_750),
        _ => None,
    }
}

/// The board both ladders were made on: Tesla P100 PCIe 16 GB (PCI 10de:15f8). The ladders, the
/// first points and the outer limits are NVIDIA's own values on two such cards; a card of any
/// other board gets none of them.
pub const LADDER_VENDOR: u16 = 0x10de;
pub const LADDER_DEVICE: u16 = 0x15f8;

/// True for the board the ladders were made on (`LADDER_VENDOR`:`LADDER_DEVICE`).
pub const fn ladder_board(vendor: u16, device: u16) -> bool {
    vendor == LADDER_VENDOR && device == LADDER_DEVICE
}

/// The rail limit evaluation (stock #41, `gp100_replay`): six words, µV, that NVIDIA's PMU
/// firmware computes for the card it runs on from that card's own VBIOS and fuses and its
/// temperature at that moment, before any voltage or clock request. Per rail (rail 0, then
/// rail 1) three words:
/// - the first is `EVALUATED_CAP_UV` on a cool card and lower on a warm one, the same for both
///   rails (card 09: at the cap up to about 45 C, 1064238 at about 50 C, 1052851 at 62 C);
/// - the middle one is the card's own: about 32 mV apart between the two cards, and it falls as
///   the card warms (`evaluated_range`, `EVALUATED_COLD_UV`, `EVALUATED_WARM_UV`);
/// - the last is `EVALUATED_TOP_UV` on both cards at every temperature.
///
/// What does not move with the temperature is the difference between the two rails' middle
/// words: 4732 µV on card 09 and 5533 µV on card 0a in every start (`evaluated_difference`).
/// These are voltages, shared by every chip of the same speed class, not an identity.
pub const EVALUATED_WORDS: usize = 6;
pub const EVALUATED_CAP_UV: u32 = 1_068_750;
pub const EVALUATED_TOP_UV: u32 = 1_125_000;
/// How far the card's own word may lie above the range recorded on the ladder's card: a card
/// colder than in the recorded starts. The word falls about 0.7 mV per degree (card 09
/// 708329 at 38 C and 696766 at 54 C; card 0a 674454 at 39 C and 666262 at 51 C; run `evalT`,
/// 2026-12-05), so six steps reach down to about -15 C.
pub const EVALUATED_COLD_UV: u32 = 6 * STEP_UV;
/// How far it may lie below that range: a warm card (a reload or a reboot after work). Eight
/// steps reach up to about 105 C; the box's watchdog cuts the power at 85 C.
pub const EVALUATED_WARM_UV: u32 = 8 * STEP_UV;
/// How far the first word may lie below `EVALUATED_CAP_UV` (a warm card: it leaves the cap at
/// about 45 C and falls about 1.7 mV per degree, the same on both cards). Sixteen steps reach
/// past 100 C, and leave it more than 100 mV above the highest voltage of either ladder.
pub const EVALUATED_CAP_WARM_UV: u32 = 16 * STEP_UV;
/// How far the difference between the two rails' own words may be from the ladder card's
/// (it was within 1 µV in every start).
pub const EVALUATED_DIFFERENCE_TOLERANCE_UV: u32 = 8;

/// The card's own evaluated word (the middle one) per rail, lowest and highest, over the
/// starts of our driver on a cool card (about 30 to 45 C) of the card the ladder at this
/// address was made on (dmesg note 0x4c4703ab after #41: 0a 32 starts, 09 27 starts). None for
/// any other address.
pub fn evaluated_range(
    domain: u16,
    bus: u8,
    device: u8,
    function: u8,
) -> Option<[[u32; 2]; RAILS]> {
    match (domain, bus, device, function) {
        (0, 0x0a, 0, 0) => Some([[675_972, 678_628], [681_505, 684_161]]),
        (0, 0x09, 0, 0) => Some([[706_922, 710_605], [711_654, 715_337]]),
        // 01:00.0 / 02:00.0: stock's own #41 answers (4 starts each, mmiotrace 2026-12-17).
        (0, 0x01, 0, 0) => Some([[706_976, 708_315], [711_900, 713_239]]),
        (0, 0x02, 0, 0) => Some([[719_177, 720_561], [723_909, 725_293]]),
        _ => None,
    }
}

/// The difference between the two rails' own words on the ladder's card (rail 1 less rail 0):
/// the same at both ends of `evaluated_range` and at every temperature seen.
pub fn evaluated_difference(range: &[[u32; 2]; RAILS]) -> u32 {
    range[1][0] - range[0][0]
}

/// Why the ladder at a card's address is not the one for that card (nothing is sent).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotThisCard {
    /// Another board than the one the ladders were made on (vendor, device).
    Board { vendor: u16, device: u16 },
    /// No ladder at this address.
    Address,
    /// The firmware's evaluation did not answer (no #41 values).
    Unevaluated,
    /// A word that both ladder cards share is not what they have (index, µV): the last word
    /// not `EVALUATED_TOP_UV`, the first above `EVALUATED_CAP_UV`, more than
    /// `EVALUATED_CAP_WARM_UV` below it, or not the same on both rails.
    Same { index: u8, uv: u32 },
    /// The card's own word of `rail` lies outside the ladder card's range with the tolerances.
    Limit {
        rail: u8,
        uv: u32,
        low_uv: u32,
        high_uv: u32,
    },
    /// The difference between the two rails' own words is not the ladder card's.
    Difference { uv: u32, ladder_uv: u32 },
}

/// Whether the ladder at `address` was made for this card: the board, a ladder at the
/// address, and the rail limits NVIDIA's firmware evaluated for this card (`evaluated`, #41)
/// those of the card the ladder was made on at any temperature: the shared words, the card's
/// own word per rail (`evaluated_range` with `EVALUATED_COLD_UV` above and
/// `EVALUATED_WARM_UV` below), and the difference between the rails (`evaluated_difference`),
/// which is what tells our two cards apart when one is warm.
pub fn ladder_fits(
    vendor: u16,
    device: u16,
    address: (u16, u8, u8, u8),
    evaluated: Option<[u32; EVALUATED_WORDS]>,
) -> Result<(), NotThisCard> {
    if !ladder_board(vendor, device) {
        return Err(NotThisCard::Board { vendor, device });
    }
    let (domain, bus, dev, func) = address;
    let range = evaluated_range(domain, bus, dev, func).ok_or(NotThisCard::Address)?;
    let words = evaluated.ok_or(NotThisCard::Unevaluated)?;
    let cap_low = EVALUATED_CAP_UV - EVALUATED_CAP_WARM_UV;
    for (rail, [low, high]) in range.iter().copied().enumerate() {
        let triple = &words[3 * rail..3 * rail + 3];
        let same = |k: usize| NotThisCard::Same {
            index: (3 * rail + k) as u8,
            uv: triple[k],
        };
        if !(cap_low..=EVALUATED_CAP_UV).contains(&triple[0]) || triple[0] != words[0] {
            return Err(same(0));
        }
        if triple[2] != EVALUATED_TOP_UV {
            return Err(same(2));
        }
        let (low_uv, high_uv) = (
            low.saturating_sub(EVALUATED_WARM_UV),
            high.saturating_add(EVALUATED_COLD_UV),
        );
        let uv = triple[1];
        if !(low_uv..=high_uv).contains(&uv) {
            return Err(NotThisCard::Limit {
                rail: rail as u8,
                uv,
                low_uv,
                high_uv,
            });
        }
    }
    let ladder_uv = evaluated_difference(&range);
    // Both own words passed their ranges, so the subtraction cannot wrap far; a card whose
    // rail 1 word is the lower one gives a large value and is refused.
    let uv = words[4].wrapping_sub(words[1]);
    if uv.abs_diff(ladder_uv) > EVALUATED_DIFFERENCE_TOLERANCE_UV {
        return Err(NotThisCard::Difference { uv, ladder_uv });
    }
    Ok(())
}

/// `gp100_pmu_plan_top`: how high the plan goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlanTop {
    /// 0: stage 1 (`PLAN_TOP_KHZ`), then stage 2, stock's top (`PLAN_STAGE2_KHZ`).
    Stock,
    /// 1: stage 1 only (stage 3.7 as first built, for comparison).
    StageOne,
}

impl PlanTop {
    /// None for any other value (refused: nothing is sent).
    pub const fn from_parameter(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Stock),
            1 => Some(Self::StageOne),
            _ => None,
        }
    }
}

/// Stage 2 of the plan: stock's top point (the clock stock ran the compute phase at, 1328 MHz
/// as nvidia-smi shows it), the last rung of both ladders.
pub const PLAN_STAGE2_KHZ: u32 = 2_657_000;

/// The built-in plan of one card: rung 0, stage 1 (`top`), and with `PlanTop::Stock` stage 2
/// (`high`). Every target is the table plus `margin_uv`, at most `outer_uv`
/// (`Rung::point_within`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub rungs: &'static [Rung],
    /// Stage 1: the rung of `PLAN_TOP_KHZ`.
    pub top: usize,
    /// Stage 2: the rung of `PLAN_STAGE2_KHZ` (None: stage 1 only).
    pub high: Option<usize>,
    pub margin_uv: u32,
    pub outer_uv: u32,
}

impl Plan {
    /// The rung the plan aims to hold: stage 2 when there is one, else stage 1.
    pub fn aim(&self) -> usize {
        self.high.unwrap_or(self.top)
    }

    /// The point of `rung` in this plan (margin added, at most the outer limit).
    pub fn point(&self, rung: usize) -> Option<Point> {
        let rung = self.rungs.get(rung)?;
        Some(rung.point_within(self.margin_uv, self.outer_uv))
    }

    /// The plan's rungs a move may start or end at: rung 0, stage 1, stage 2.
    fn stop(&self, rung: usize) -> bool {
        rung == 0 || rung == self.top || Some(rung) == self.high
    }

    /// `rung` is one of the plan's own rungs (0, stage 1, stage 2), which `check_jump` moves
    /// between; any other rung is reached only by an application clock limit
    /// (`check_limit_jump`).
    pub fn is_stop(&self, rung: usize) -> bool {
        self.stop(rung)
    }

    /// One move of the application clock limit (`gp100_app_clock`) while the plan holds: from
    /// the rung held (`from`) straight to any other rung at or below `ceiling`, the rung the
    /// plan holds without a limit (at most `aim`). Every limit of `check_jump` applies to the
    /// rung moved to (clock ceiling, stock and the one step above it in the table, never below
    /// stock with the margin and the outer limit, the guard window, the direction of both
    /// rails, not mixed); only the plan's rungs are replaced by every rung up to `ceiling`, all
    /// of them points NVIDIA's driver sent to this card.
    pub fn check_limit_jump(
        &self,
        from: usize,
        to: usize,
        ceiling: usize,
        current: &Point,
        cap_uv: [u32; RAILS],
    ) -> Result<(Point, Order), Refused> {
        let margin_uv = self.margin_uv;
        if !margin_uv.is_multiple_of(STEP_UV) || margin_uv / STEP_UV > MARGIN_MAX_STEPS {
            return refuse(Reason::Margin, 0);
        }
        if ceiling > self.aim() || from > ceiling || to > ceiling || from == to {
            return refuse(Reason::NotAdjacent, 0);
        }
        let Some(rung) = self.rungs.get(to) else {
            return refuse(Reason::BeyondLadder, 0);
        };
        if self.rungs.get(from).is_none() {
            return refuse(Reason::BeyondLadder, 0);
        }
        if self.outer_uv == 0 {
            return refuse(Reason::NoPlan, 0);
        }
        check_to(
            rung,
            Some(to > from),
            current,
            cap_uv,
            margin_uv,
            self.outer_uv,
        )
    }

    /// One move of the plan: into rung 0 from the state step 9 left (`from` None), or from one
    /// of the plan's rungs (0, stage 1, stage 2) straight to another. Every limit of a ladder
    /// move applies to the rung moved to (ceiling, stock and the one step above it in the table,
    /// never below stock with the margin and the outer limit, the guard window, the direction
    /// of both rails, not mixed); only adjacency is replaced by the plan's rungs.
    pub fn check_jump(
        &self,
        from: Option<usize>,
        to: usize,
        current: &Point,
        cap_uv: [u32; RAILS],
    ) -> Result<(Point, Order), Refused> {
        let margin_uv = self.margin_uv;
        if !margin_uv.is_multiple_of(STEP_UV) || margin_uv / STEP_UV > MARGIN_MAX_STEPS {
            return refuse(Reason::Margin, 0);
        }
        let Some(rung) = self.rungs.get(to) else {
            return refuse(Reason::BeyondLadder, 0);
        };
        let up = match from {
            None if to == 0 => None,
            Some(from) if from != to && self.stop(from) && self.stop(to) => Some(to > from),
            _ => return refuse(Reason::NotAdjacent, 0),
        };
        if self.outer_uv == 0 {
            return refuse(Reason::NoPlan, 0);
        }
        check_to(rung, up, current, cap_uv, margin_uv, self.outer_uv)
    }

    /// Every move the plan may make, checked before anything is sent: into rung 0, up to stage
    /// 1, from stage 1 up to stage 2 and back, and down to rung 0 from either stage. Returns the
    /// first refusal.
    pub fn check(&self, current: &Point, cap_uv: [u32; RAILS]) -> Result<(), Refused> {
        let len = self.rungs.len();
        if self.top >= len
            || self
                .high
                .is_some_and(|high| high >= len || high <= self.top)
        {
            return refuse(Reason::BeyondLadder, 0);
        }
        let zero = self.check_jump(None, 0, current, cap_uv)?.0;
        if self.top == 0 {
            return Ok(());
        }
        let one = self.check_jump(Some(0), self.top, &zero, cap_uv)?.0;
        self.check_jump(Some(self.top), 0, &one, cap_uv)?;
        if let Some(high) = self.high {
            let two = self.check_jump(Some(self.top), high, &one, cap_uv)?.0;
            self.check_jump(Some(high), self.top, &two, cap_uv)?;
            self.check_jump(Some(high), 0, &two, cap_uv)?;
        }
        Ok(())
    }
}

/// The outcome of one plan move (as the driver saw it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// Sent, the counter arrived, both rails read back their targets.
    Arrived,
    /// Sent, the counter did not arrive within `ARRIVAL_MS` (or a request's status was not 0
    /// before the arrival watch).
    NotArrived,
    /// The counter arrived, but the voltage request's status or the rails read-back was not as
    /// expected.
    Rails,
    /// Refused by the hard limits, or the sanity check did not answer 0: nothing set.
    NotSent,
}

/// Why stage 2 was left (`PLAN_STAGE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Left {
    /// Stage 2 was not part of the plan, or was not tried.
    NotLeft = 0,
    NotArrived = 1,
    Rails = 2,
    /// Nothing of stage 2 was set: the card is still at stage 1.
    NotSent = 3,
}

/// What follows a move from stage 1 to stage 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AfterStage2 {
    /// Hold stage 2.
    Hold,
    /// Nothing was set: hold stage 1 where the card still is.
    StayAtStage1,
    /// Back to stage 1 in one move (clocks first), then hold it if that arrives.
    BackToStage1(Left),
}

impl AfterStage2 {
    pub const fn of(outcome: Outcome) -> Self {
        match outcome {
            Outcome::Arrived => Self::Hold,
            Outcome::NotSent => Self::StayAtStage1,
            Outcome::NotArrived => Self::BackToStage1(Left::NotArrived),
            Outcome::Rails => Self::BackToStage1(Left::Rails),
        }
    }

    /// Why stage 2 was left (`Left::NotLeft` when it is held).
    pub const fn left(self) -> Left {
        match self {
            Self::Hold => Left::NotLeft,
            Self::StayAtStage1 => Left::NotSent,
            Self::BackToStage1(left) => left,
        }
    }
}

/// After the move back from stage 2: hold stage 1 only when it arrived and its rails read back;
/// otherwise go down to rung 0 (the failure path, as when stage 1 fails).
pub const fn hold_after_fallback(outcome: Outcome) -> bool {
    matches!(outcome, Outcome::Arrived)
}

/// The plan of the card at this PCI address (None for any other card).
pub fn plan(domain: u16, bus: u8, device: u8, function: u8, top: PlanTop) -> Option<Plan> {
    let rungs = ladder(domain, bus, device, function)?;
    let outer_uv = outer_limit_uv(domain, bus, device, function)?;
    let at = |khz: u32| rungs.iter().position(|rung| rung.clocks[0] == khz);
    let high = match top {
        PlanTop::Stock => Some(at(PLAN_STAGE2_KHZ)?),
        PlanTop::StageOne => None,
    };
    Some(Plan {
        rungs,
        top: at(plan_top_khz(domain, bus, device, function))?,
        high,
        margin_uv: PLAN_MARGIN_STEPS * STEP_UV,
        outer_uv,
    })
}

/// The guard window in PWM duty and GPIO-VID code for a card whose voltage may never pass
/// `outer_uv`: (the highest duty, the lowest code) at or below it (PWM period `period`).
pub fn outer_bounds(outer_uv: u32, period: u32) -> (u32, u32) {
    let duty = u64::from(outer_uv.saturating_sub(300_000)) * u64::from(period) / 1_000_000;
    let code = 1_200_000u32.saturating_sub(outer_uv).div_ceil(6250);
    (duty as u32, code)
}

/// The guard window of a plan, computed in the driver: (PWM duty cap, GPIO-VID code floor) for
/// the targets of the rung it aims to hold (`Plan::aim`: stage 2, else stage 1; margin added, at
/// most the outer limit), or the boot voltages where higher (`boot_uv`, the
/// regulators at arm), never past the card's outer limit; then `pwm_parameter` and
/// `vid_parameter` (`gp100_pmu_pwm_cap`, `gp100_pmu_vid_floor`; 0 not given) can only tighten
/// it.
pub fn plan_window(
    plan: &Plan,
    boot_uv: [u32; RAILS],
    period: u32,
    pwm_parameter: u32,
    vid_parameter: u32,
) -> (u32, u32) {
    let top = plan.point(plan.aim()).unwrap_or_default();
    let rail0 = top.rails[0].target_uv.max(boot_uv[0]);
    let rail1 = top.rails[1].target_uv.max(boot_uv[1]);
    let duty = (u64::from(rail1.saturating_sub(300_000)) * u64::from(period)).div_ceil(1_000_000);
    let code = 1_200_000u32.saturating_sub(rail0) / 6250;
    within_outer(
        duty as u32,
        code,
        plan.outer_uv,
        period,
        pwm_parameter,
        vid_parameter,
    )
}

/// (`cap`, `floor`) bounded by the outer limit, then tightened (never loosened) by the
/// parameters (0: not given).
pub fn within_outer(
    cap: u32,
    floor: u32,
    outer_uv: u32,
    period: u32,
    pwm_parameter: u32,
    vid_parameter: u32,
) -> (u32, u32) {
    let (outer_duty, outer_code) = outer_bounds(outer_uv, period);
    let mut cap = cap.min(outer_duty);
    let mut floor = floor.max(outer_code);
    if pwm_parameter != 0 {
        cap = cap.min(pwm_parameter);
    }
    if vid_parameter != 0 {
        floor = floor.max(vid_parameter);
    }
    (cap, floor)
}

/// The guard parameters for holding at `rung` from a card whose regulators read `boot_uv` at
/// arm: (`gp100_pmu_pwm_cap`, `gp100_pmu_vid_floor`). The PWM duty (period 160) of the higher of
/// the rung's and the boot rail 1 voltage, the GPIO-VID code of the higher of the rung's and the
/// boot rail 0 voltage.
pub fn guard_parameters(rung: &Rung, boot_uv: [u32; RAILS]) -> (u32, u32) {
    let rail0 = rung.target_uv[0].max(boot_uv[0]);
    let rail1 = rung.target_uv[1].max(boot_uv[1]);
    let duty = (rail1.saturating_sub(300_000) as u64 * 160).div_ceil(1_000_000) as u32;
    let code = 1_200_000u32.saturating_sub(rail0) / 6250;
    (duty, code)
}

/// The 0x1000 counter is within 0.2 % of `clock`. The counter reads up to 0.1 % above the clock
/// asked for (card 0a at 987000 wandered between 987890 and above 987987, the 0.1 % edge); the
/// nearest rungs are 0.99 % apart.
pub fn within(clock: u32, khz: u32) -> bool {
    u64::from(khz.abs_diff(clock)) * 500 <= u64::from(clock)
}

/// Waits for the 0x1000 counter to show a rung's GPC clock. At or below `FFR_LIMIT_KHZ` any
/// sample at or below 1.001 times the clock arrives (open loop there). Above it every sample
/// must stay within 0.2 % of the clock for `ARRIVAL_STABLE_MS`: the counter updates about once
/// a second, so that spans a whole counting window at the clock. New values are not required,
/// because a steady clock repeats one value (card 09 at 1037000 read 1037810 for 7 s). A sample
/// outside 0.2 % starts the wait again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Arrival {
    since_ms: Option<u32>,
}

impl Arrival {
    /// No stable stretch yet (`default`, usable in a `const fn`).
    pub const fn new() -> Self {
        Self { since_ms: None }
    }

    /// `ms`: the time of this sample on any steady clock.
    pub fn feed(&mut self, clock: u32, khz: u32, ms: u32) -> bool {
        if clock <= FFR_LIMIT_KHZ {
            return u64::from(khz) * 1000 <= u64::from(clock) * 1001;
        }
        if !within(clock, khz) {
            self.since_ms = None;
            return false;
        }
        let since = *self.since_ms.get_or_insert(ms);
        ms.saturating_sub(since) >= ARRIVAL_STABLE_MS
    }
}

/// How long the counter must stay within 0.2 % of a rung's clock, ms (more than one counter
/// update, which come about 1020 ms apart).
pub const ARRIVAL_STABLE_MS: u32 = 1300;
/// Longest wait for `Arrival`, ms: the counter reached 1037000 about 1.9 s after the point in
/// step 14 and updates about once a second.
pub const ARRIVAL_MS: u32 = 8000;
/// Counter samples during the wait, ms apart.
pub const ARRIVAL_GAP_MS: u32 = 100;
/// `gp100_pmu_hold_s` when not given (the module parameter's default), and the most it may be,
/// s. 0 walks back down at once, without a hold.
pub const HOLD_DEFAULT_S: u32 = 90;
pub const HOLD_MAX_S: u32 = 3600;

/// The hold time limit in force for a `gp100_pmu_hold_s` value.
pub const fn hold_limit_s(parameter: u32) -> u32 {
    if parameter > HOLD_MAX_S {
        HOLD_MAX_S
    } else {
        parameter
    }
}

/// Why a hold ended (`HOLD_END`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldEnd {
    /// Unbind or remove: walked down before the firmware stopped.
    Teardown = 1,
    /// `gp100_pmu_hold_s` passed.
    TimeLimit = 2,
    /// The guard latched (it already stopped the PMU and restored both regulators).
    Trip = 3,
    /// The climb did not reach the rung asked for: walked down at once.
    Failure = 4,
    /// `gp100_pmu_hold_s` 0: walked down at once.
    NoHold = 5,
}

/// CRC32 of every value of `LADDER_0A` then `LADDER_09` (clocks, stock, target, recorded; u32
/// little endian), pinned by the tests.
pub const LADDERS_CRC: u32 = 0x66c6_013a;

/// Card 0a (PCI 0000:0a:00.0).
#[rustfmt::skip]
// Stock's 987000 kHz point (recorded once, at 681.25 / 681.25 mV) is left out: it sits at the
// bottom of the clock generator's range. At 681.25 / 687.5 mV the counter wanders around 987.9
// MHz, and one step higher (687.5 / 693.75 mV, `gp100_pmu_margin=1`) the clock does not go
// below 998.9 MHz, so the rung never arrives there.
pub const LADDER_0A: [Rung; 50] = [
    rung([810_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 8),
    rung([1_037_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 681_250], [681_250, 687_500], 1),
    rung([1_063_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 681_250], [681_250, 687_500], 1),
    rung([1_088_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 681_250], [681_250, 687_500], 1),
    rung([1_139_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 681_250], [681_250, 687_500], 1),
    rung([1_164_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 1),
    rung([1_189_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 3),
    rung([1_215_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 2),
    rung([1_240_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 3),
    rung([1_265_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 1),
    rung([1_316_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 2),
    rung([1_341_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 1),
    rung([1_392_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 1),
    rung([1_442_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 681_250], [681_250, 687_500], 1),
    rung([1_518_000, 1_544_000, 1_544_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 2),
    rung([1_569_000, 1_569_000, 1_544_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 2),
    rung([1_645_000, 1_620_000, 1_594_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 1),
    rung([1_670_000, 1_695_000, 1_645_000, 1_670_000], [681_250, 681_250], [681_250, 687_500], 2),
    rung([1_695_000, 1_670_000, 1_620_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 1),
    rung([1_721_000, 1_695_000, 1_645_000, 1_670_000], [681_250, 681_250], [681_250, 687_500], 1),
    rung([1_746_000, 1_746_000, 1_695_000, 1_670_000], [681_250, 681_250], [681_250, 687_500], 1),
    rung([1_797_000, 1_797_000, 1_746_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 1),
    rung([1_822_000, 1_797_000, 1_746_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 1),
    rung([1_847_000, 1_847_000, 1_797_000, 1_670_000], [681_250, 681_250], [681_250, 687_500], 1),
    rung([1_873_000, 1_847_000, 1_797_000, 1_670_000], [681_250, 687_500], [681_250, 687_500], 2),
    rung([1_898_000, 1_898_000, 1_847_000, 1_721_000], [681_250, 681_250], [681_250, 687_500], 1),
    rung([1_923_000, 1_898_000, 1_847_000, 1_721_000], [681_250, 681_250], [681_250, 687_500], 2),
    rung([1_949_000, 1_949_000, 1_898_000, 1_771_000], [681_250, 687_500], [681_250, 687_500], 1),
    rung([1_974_000, 1_949_000, 1_898_000, 1_771_000], [681_250, 687_500], [681_250, 687_500], 2),
    rung([1_999_000, 2_050_000, 1_999_000, 1_847_000], [681_250, 687_500], [681_250, 687_500], 1),
    rung([2_050_000, 2_050_000, 1_999_000, 1_847_000], [681_250, 687_500], [681_250, 687_500], 2),
    rung([2_075_000, 2_050_000, 1_999_000, 1_847_000], [681_250, 681_250], [681_250, 687_500], 1),
    rung([2_100_000, 2_126_000, 2_075_000, 1_923_000], [681_250, 687_500], [681_250, 687_500], 2),
    rung([2_126_000, 2_126_000, 2_075_000, 1_923_000], [681_250, 681_250], [681_250, 687_500], 1),
    rung([2_151_000, 2_126_000, 2_075_000, 1_923_000], [681_250, 687_500], [681_250, 687_500], 3),
    rung([2_176_000, 2_176_000, 2_126_000, 1_974_000], [681_250, 687_500], [681_250, 687_500], 2),
    rung([2_202_000, 2_176_000, 2_126_000, 1_974_000], [681_250, 687_500], [681_250, 687_500], 2),
    rung([2_227_000, 2_227_000, 2_176_000, 2_025_000], [693_750, 693_750], [693_750, 693_750], 3),
    rung([2_252_000, 2_227_000, 2_176_000, 2_025_000], [693_750, 693_750], [693_750, 693_750], 3),
    rung([2_278_000, 2_278_000, 2_227_000, 2_050_000], [700_000, 700_000], [700_000, 700_000], 3),
    rung([2_328_000, 2_328_000, 2_278_000, 2_100_000], [712_500, 712_500], [712_500, 712_500], 2),
    rung([2_354_000, 2_328_000, 2_278_000, 2_100_000], [712_500, 712_500], [712_500, 712_500], 2),
    rung([2_379_000, 2_379_000, 2_328_000, 2_151_000], [725_000, 725_000], [725_000, 725_000], 8),
    rung([2_430_000, 2_404_000, 2_354_000, 2_176_000], [731_250, 731_250], [731_250, 731_250], 1),
    rung([2_455_000, 2_455_000, 2_404_000, 2_227_000], [743_750, 743_750], [743_750, 743_750], 1),
    rung([2_505_000, 2_505_000, 2_455_000, 2_252_000], [750_000, 750_000], [750_000, 750_000], 24),
    rung([2_531_000, 2_505_000, 2_455_000, 2_252_000], [750_000, 750_000], [750_000, 750_000], 24),
    rung([2_556_000, 2_505_000, 2_455_000, 2_278_000], [762_500, 762_500], [762_500, 762_500], 4),
    rung([2_581_000, 2_556_000, 2_505_000, 2_328_000], [775_000, 775_000], [775_000, 775_000], 1),
    rung([2_657_000, 2_607_000, 2_556_000, 2_379_000], [793_750, 793_750], [793_750, 793_750], 6),
];

/// P100-PCIE-16GB card 01 (PCI 0000:01:00.0): every operating point NVIDIA's 580 driver sent it in
/// four starts (mmiotrace 2026-12-17, one under llama-bench load), one rung per GPC clock.
#[rustfmt::skip]
pub const LADDER_01: [Rung; 3] = [
    rung([810_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 8),
    rung([2_379_000, 2_354_000, 2_303_000, 2_126_000], [750_000, 750_000], [750_000, 750_000], 4),
    rung([2_657_000, 2_607_000, 2_556_000, 2_379_000], [825_000, 825_000], [825_000, 825_000], 2),
];

/// P100-PCIE-16GB card 02 (PCI 0000:02:00.0), recorded as card 01.
#[rustfmt::skip]
pub const LADDER_02: [Rung; 5] = [
    rung([810_000, 1_544_000, 1_544_000, 1_670_000], [725_000, 731_250], [725_000, 731_250], 8),
    rung([2_379_000, 2_354_000, 2_303_000, 2_126_000], [762_500, 762_500], [762_500, 762_500], 4),
    rung([2_607_000, 2_556_000, 2_505_000, 2_328_000], [812_500, 812_500], [812_500, 812_500], 1),
    rung([2_632_000, 2_607_000, 2_556_000, 2_379_000], [825_000, 825_000], [825_000, 825_000], 1),
    rung([2_657_000, 2_607_000, 2_556_000, 2_379_000], [825_000, 825_000], [825_000, 825_000], 3),
];

/// Card 09 (PCI 0000:09:00.0).
#[rustfmt::skip]
pub const LADDER_09: [Rung; 47] = [
    rung([810_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 8),
    rung([1_037_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 2),
    rung([1_063_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 2),
    rung([1_113_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_164_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 3),
    rung([1_189_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_215_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 2),
    rung([1_240_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_265_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_316_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 3),
    rung([1_366_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 2),
    rung([1_392_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_417_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_442_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_468_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_493_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_518_000, 1_544_000, 1_544_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_620_000, 1_620_000, 1_594_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 2),
    rung([1_645_000, 1_620_000, 1_594_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 2),
    rung([1_695_000, 1_670_000, 1_620_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_797_000, 1_847_000, 1_797_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_822_000, 1_822_000, 1_771_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_847_000, 1_822_000, 1_771_000, 1_670_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_898_000, 1_923_000, 1_873_000, 1_746_000], [712_500, 718_750], [712_500, 718_750], 2),
    rung([1_949_000, 1_923_000, 1_873_000, 1_746_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_974_000, 1_974_000, 1_923_000, 1_797_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([1_999_000, 1_974_000, 1_923_000, 1_797_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([2_025_000, 2_025_000, 1_974_000, 1_822_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([2_050_000, 2_025_000, 1_974_000, 1_822_000], [712_500, 718_750], [712_500, 718_750], 2),
    rung([2_075_000, 2_075_000, 2_025_000, 1_873_000], [712_500, 718_750], [712_500, 718_750], 1),
    rung([2_100_000, 2_075_000, 2_025_000, 1_873_000], [712_500, 718_750], [712_500, 718_750], 2),
    rung([2_126_000, 2_126_000, 2_075_000, 1_923_000], [712_500, 718_750], [712_500, 718_750], 3),
    rung([2_151_000, 2_126_000, 2_075_000, 1_923_000], [712_500, 718_750], [712_500, 718_750], 2),
    rung([2_176_000, 2_176_000, 2_126_000, 1_974_000], [725_000, 725_000], [725_000, 725_000], 3),
    rung([2_252_000, 2_227_000, 2_176_000, 2_025_000], [731_250, 731_250], [731_250, 731_250], 1),
    rung([2_278_000, 2_278_000, 2_227_000, 2_050_000], [743_750, 743_750], [743_750, 743_750], 3),
    rung([2_303_000, 2_278_000, 2_227_000, 2_050_000], [743_750, 743_750], [743_750, 743_750], 2),
    rung([2_328_000, 2_328_000, 2_278_000, 2_100_000], [750_000, 750_000], [750_000, 750_000], 2),
    rung([2_354_000, 2_328_000, 2_278_000, 2_100_000], [750_000, 750_000], [750_000, 750_000], 2),
    rung([2_379_000, 2_379_000, 2_328_000, 2_151_000], [762_500, 762_500], [762_500, 762_500], 8),
    rung([2_455_000, 2_455_000, 2_404_000, 2_227_000], [781_250, 781_250], [781_250, 781_250], 2),
    rung([2_480_000, 2_455_000, 2_404_000, 2_227_000], [781_250, 781_250], [781_250, 781_250], 9),
    rung([2_505_000, 2_505_000, 2_455_000, 2_252_000], [793_750, 793_750], [793_750, 793_750], 8),
    rung([2_531_000, 2_505_000, 2_455_000, 2_252_000], [793_750, 793_750], [793_750, 793_750], 14),
    rung([2_556_000, 2_505_000, 2_455_000, 2_278_000], [800_000, 800_000], [800_000, 800_000], 4),
    rung([2_581_000, 2_556_000, 2_505_000, 2_328_000], [812_500, 812_500], [812_500, 812_500], 1),
    rung([2_657_000, 2_607_000, 2_556_000, 2_379_000], [831_250, 831_250], [831_250, 831_250], 6),
];

/// Controllers-on test mode (`gp100_pmu_ctrl`): the highest voltage on either regulator of
/// either card, µV. NVIDIA's own maximum under load: both regulators of both cards climbed to
/// 850 mV and stayed there during llama-bench under NVIDIA's driver (09 18.1 s, 0a 11.6 s of
/// 46 s). PWM duty 88 of 160, GPIO-VID code 56.
pub const CTRL_MAX_UV: u32 = 850_000;
/// The longest wait, after the controllers are switched off, for both regulators to be back at
/// the held targets, ms (10 controller periods of 100 ms).
pub const CTRL_SETTLE_MS: u32 = 1000;
/// The gap between two reads of the regulators during that wait, ms.
pub const CTRL_SETTLE_GAP_MS: u32 = 50;

/// `gp100_pmu_ctrl`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ctrl {
    /// 0: the controllers stay off (as tested).
    Off,
    /// 1: switched on once the plan holds its top stage, off again before the way down.
    On,
}

impl Ctrl {
    /// None for any other value (refused: the controllers stay off).
    pub const fn from_parameter(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Off),
            1 => Some(Self::On),
            _ => None,
        }
    }
}

/// Why the controllers were not switched on (`CTRL_ON`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CtrlRefused {
    /// No plan (`gp100_pmu_perf` 0, a refused value, or a card without one).
    NoPlan = 1,
    /// The plan holds a stage below its top (the fallback to stage 1).
    NotTop = 2,
    /// `gp100_pmu_ctrl` is not 0 or 1.
    Parameter = 3,
    /// The firmware's transport is not ready.
    Transport = 4,
}

/// Whether the controllers may be switched on: `ctrl` asks for them, there is a plan, and the
/// card holds the plan's top (`Plan::aim`). Ok(false): not asked for.
pub fn ctrl_allowed(
    ctrl: Option<Ctrl>,
    plan: Option<&Plan>,
    held: usize,
) -> Result<bool, CtrlRefused> {
    match (ctrl, plan) {
        (None, _) => Err(CtrlRefused::Parameter),
        (Some(Ctrl::Off), _) => Ok(false),
        (Some(Ctrl::On), None) => Err(CtrlRefused::NoPlan),
        (Some(Ctrl::On), Some(plan)) if held != plan.aim() => Err(CtrlRefused::NotTop),
        (Some(Ctrl::On), Some(_)) => Ok(true),
    }
}

/// The outer limit in controllers-on mode: `CTRL_MAX_UV` on a card that has an outer limit at
/// all (0a and 09), none otherwise. Only the guard window uses it; the plan's targets keep the
/// card's own outer limit (`Plan::outer_uv`, 0a 800 mV), so what the plan sends is unchanged.
pub fn ctrl_outer_uv(card_outer_uv: Option<u32>) -> Option<u32> {
    card_outer_uv.map(|_| CTRL_MAX_UV)
}

/// The guard window in controllers-on mode: (PWM duty cap, GPIO-VID code floor) at
/// `CTRL_MAX_UV` on both regulators, tightened (never loosened) by `gp100_pmu_pwm_cap` and
/// `gp100_pmu_vid_floor` (0: not given).
pub fn ctrl_window(period: u32, pwm_parameter: u32, vid_parameter: u32) -> (u32, u32) {
    let (duty, code) = outer_bounds(CTRL_MAX_UV, period);
    within_outer(
        duty,
        code,
        CTRL_MAX_UV,
        period,
        pwm_parameter,
        vid_parameter,
    )
}

/// The first regulator (0 GPIO-VID, 1 PWM) below its held target, if any: in controllers-on
/// mode the floor sent is the target, so the firmware may add voltage but not remove it.
pub fn below_held(host_uv: [u32; RAILS], target_uv: [u32; RAILS]) -> Option<usize> {
    (0..RAILS).find(|&rail| host_uv[rail] < target_uv[rail])
}

/// Hold sampling (`gp100_pmu_sample`): ms between two samples of the held clock and both rails.
pub const SAMPLE_PERIOD_MS: u32 = 2000;

/// True when `khz` is more than 0.2 % under the held clock `held` (the tolerance `within` and
/// `Arrival` use for a rung's clock).
pub const fn sample_low(held: u32, khz: u32) -> bool {
    khz < held && (held - khz) as u64 * 500 > held as u64
}

/// Count, lowest, highest and last of one sampled value (lowest and highest 0 with no value).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spread {
    pub count: u32,
    pub min: u32,
    pub max: u32,
    pub last: u32,
}

impl Spread {
    pub fn feed(&mut self, value: u32) {
        if self.count == 0 {
            (self.min, self.max) = (value, value);
        } else {
            self.min = self.min.min(value);
            self.max = self.max.max(value);
        }
        self.count = self.count.saturating_add(1);
        self.last = value;
    }

    /// count, min, max, last.
    pub const fn values(&self) -> [u32; 4] {
        [self.count, self.min, self.max, self.last]
    }
}

/// What the hold's samples saw. A sample is one clock counter request then one sensed-voltage
/// request per rail; the first request that fails ends that sample (no retry), and a failed
/// sample never ends the hold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HoldSamples {
    /// Samples started, and those that ended with a failed or timed-out request.
    pub started: u32,
    pub failed: u32,
    /// The 0x1000 counter (kHz; a 0 answer counts as failed and is not fed).
    pub clock: Spread,
    /// Each rail's voltage as the firmware senses it (µV).
    pub firmware: [Spread; 2],
    /// Each rail's voltage from the host's PWM and VID registers (µV), read with the sample.
    pub host: [Spread; 2],
    /// ms into the hold of the first sample more than 0.2 % under the held clock (None: none).
    pub first_low_ms: Option<u32>,
    /// The longest and the total time of a sample, µs (what a sample costs under the node lock).
    pub longest_us: u32,
    pub total_us: u32,
    /// Sampling stopped for the rest of the hold: the transport failed (a timeout leaves it
    /// failed, so no later request can be sent).
    pub stopped: bool,
    /// ms into the hold of the last sample started.
    pub last_ms: Option<u32>,
    /// The other three counters (`DOMAINS[1..]`: 0x4000, 0x2000, 0x8000; kHz), information
    /// only: all three in the first sample, then one per sample in turn. A read that fails or
    /// answers 0 is counted in `domain_failed` and not fed.
    pub domains: [Spread; OTHER_DOMAINS],
    pub domain_failed: u32,
    /// Samples that read the other domains so far (the rotation's position).
    pub domain_rounds: u32,
    /// The last sample was more than 0.2 % under the held clock (`low_edge`).
    pub low: bool,
    /// Changes into and out of low so far (`low_edge`).
    pub edges: u32,
}

/// Changes into and out of low noted per hold (`HoldSamples::low_edge`, `SAMPLE_EDGE`): at
/// one sample every `SAMPLE_PERIOD_MS` that is at most one note group every 2 s, and 64
/// changes keep the notes of a long hold bounded.
pub const MAX_LOW_EDGES: u32 = 64;

/// The counters sampled besides 0x1000 (`gp100_operating_point::DOMAINS[1..]`).
pub const OTHER_DOMAINS: usize = 3;

impl HoldSamples {
    /// True when a sample is due at `now_ms` into the hold: the first `SAMPLE_PERIOD_MS` in,
    /// then every `SAMPLE_PERIOD_MS`, never after sampling stopped.
    pub fn due(&self, now_ms: u32) -> bool {
        if self.stopped {
            return false;
        }
        match self.last_ms {
            None => now_ms >= SAMPLE_PERIOD_MS,
            Some(last) => now_ms.saturating_sub(last) >= SAMPLE_PERIOD_MS,
        }
    }

    pub fn start(&mut self, now_ms: u32) {
        self.started = self.started.saturating_add(1);
        self.last_ms = Some(now_ms);
    }

    /// A clock answer; true the first time it is more than 0.2 % under `held`.
    pub fn clock(&mut self, held: u32, khz: u32, now_ms: u32) -> bool {
        self.clock.feed(khz);
        if self.first_low_ms.is_none() && sample_low(held, khz) {
            self.first_low_ms = Some(now_ms);
            return true;
        }
        false
    }

    /// A clock answer's change into low (Some(true): more than 0.2 % under `held`, the last
    /// was not) or out of it (Some(false)); None when it did not change, or after
    /// `MAX_LOW_EDGES` changes (the state is still followed).
    pub fn low_edge(&mut self, held: u32, khz: u32) -> Option<bool> {
        let low = sample_low(held, khz);
        if low == self.low {
            return None;
        }
        self.low = low;
        self.edges = self.edges.saturating_add(1);
        (self.edges <= MAX_LOW_EDGES).then_some(low)
    }

    /// Which of `DOMAINS[1..]` (0, 1, 2) this sample reads: all three in the first sample
    /// (one full round right after the hold starts), then one per sample in turn.
    pub fn other_domains(&self) -> core::ops::Range<usize> {
        if self.domain_rounds == 0 {
            0..OTHER_DOMAINS
        } else {
            let next = (self.domain_rounds as usize - 1) % OTHER_DOMAINS;
            next..next + 1
        }
    }

    /// One other domain's answer (`slot` in `DOMAINS[1..]`); 0 counts as failed.
    pub fn domain(&mut self, slot: usize, khz: Option<u32>) {
        match (khz, self.domains.get_mut(slot)) {
            (Some(khz), Some(spread)) if khz != 0 => spread.feed(khz),
            _ => self.domain_failed = self.domain_failed.saturating_add(1),
        }
    }

    /// The per-domain values of `HOLD_DOMAINS` in `DOMAINS` order (0x1000 from `clock`): the
    /// target, count, lowest, highest, last; then the failed reads of the other domains.
    pub fn domain_values(&self, targets: [u32; 4]) -> [u32; 21] {
        let mut out = [0u32; 21];
        let spreads = [
            &self.clock,
            &self.domains[0],
            &self.domains[1],
            &self.domains[2],
        ];
        let values = spreads.iter().zip(targets).flat_map(|(spread, target)| {
            [target, spread.count, spread.min, spread.max, spread.last]
        });
        for (slot, value) in out.iter_mut().zip(values.chain([self.domain_failed])) {
            *slot = value;
        }
        out
    }

    pub fn finish(&mut self, failed: bool, us: u32) {
        if failed {
            self.failed = self.failed.saturating_add(1);
        }
        self.longest_us = self.longest_us.max(us);
        self.total_us = self.total_us.saturating_add(us);
    }
}

/// The host clock divider NVIDIA's driver raises during a load (report 18q): clock area index
/// 8 (control word 0x137250 + 4 x 8), on the divider path from SPPLL0 (27 MHz x 60 = 1620 MHz).
/// Its clock is 2 x 1620 / (div + 2) MHz with div the word's low 6 bits: `HUB_IDLE` (div 6)
/// 405 MHz, `HUB_P0` (div 3) 648 MHz. Stock writes `HUB_P0` once its first load point is set
/// and `HUB_IDLE` after the last point; these two words are the only ones written.
pub const HUB_REGISTER: u32 = 0x13_7270;
/// SPPLL0 behind the divider (kHz).
pub const HUB_SOURCE_KHZ: u32 = 1_620_000;
/// The boot word: 2 x 1620 / (6 + 2) = 405 MHz.
pub const HUB_IDLE: u32 = 0x8710_0006;
/// Stock's word under load: 2 x 1620 / (3 + 2) = 648 MHz.
pub const HUB_P0: u32 = 0x8710_0003;

/// The clock a divider word gives (kHz): 2 x 1620 MHz / ((word & 0x3f) + 2).
pub const fn hub_khz(word: u32) -> u32 {
    2 * HUB_SOURCE_KHZ / ((word & 0x3f) + 2)
}

/// `gp100_pmu_hub`: 0 off, 1 on (with the plan only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hub {
    Off,
    On,
}

impl Hub {
    pub fn from_parameter(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Off),
            1 => Some(Self::On),
            _ => None,
        }
    }
}

/// Why the divider was not raised, or was put back at once (`HUB_ON`'s last value; 0: raised).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HubRefused {
    /// The word read was not `HUB_IDLE`: nothing written.
    NotIdle = 1,
    /// The read failed: nothing written.
    ReadFailed = 2,
    /// The read back after the write was not `HUB_P0`: `HUB_IDLE` written back at once.
    ReadBack = 3,
    /// The write failed: `HUB_IDLE` written back at once (if it reads `HUB_P0`, see
    /// `hub_restore`).
    WriteFailed = 4,
}

/// The way up: the word to write, `HUB_P0`, only when the word read is exactly `HUB_IDLE`.
pub fn hub_raise(read: Option<u32>) -> Result<u32, HubRefused> {
    match read {
        Some(HUB_IDLE) => Ok(HUB_P0),
        Some(_) => Err(HubRefused::NotIdle),
        None => Err(HubRefused::ReadFailed),
    }
}

/// The read back after writing `HUB_P0`: None when it holds, otherwise the word to write back
/// at once (`HUB_IDLE`).
pub fn hub_checked(readback: Option<u32>) -> Option<u32> {
    (readback != Some(HUB_P0)).then_some(HUB_IDLE)
}

/// The way out: `HUB_IDLE` only when this driver wrote `HUB_P0` and the register still reads
/// `HUB_P0`; anything else read is left as it is.
pub fn hub_restore(written: bool, read: Option<u32>) -> Option<u32> {
    (written && read == Some(HUB_P0)).then_some(HUB_IDLE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::gp100_operating_point::{
        window_caps, Direction, FIRST_POINT_KHZ, SECOND_POINT_KHZ, STOCK_MAX_KHZ,
    };

    const BOOT_0A: [u32; RAILS] = [687_500, 693_750];
    const BOOT_09: [u32; RAILS] = [718_750, 725_000];

    const CARD_0A: (u16, u8, u8, u8) = (0, 0x0a, 0, 0);
    const CARD_09: (u16, u8, u8, u8) = (0, 0x09, 0, 0);

    /// #41's six words with the card's own words `own` (rail 0, rail 1), a cool card.
    fn evaluated(own: [u32; RAILS]) -> Option<[u32; EVALUATED_WORDS]> {
        evaluated_warm(EVALUATED_CAP_UV, own)
    }

    /// The same with the first word `cap` (below `EVALUATED_CAP_UV` on a warm card).
    fn evaluated_warm(cap: u32, own: [u32; RAILS]) -> Option<[u32; EVALUATED_WORDS]> {
        Some([cap, own[0], EVALUATED_TOP_UV, cap, own[1], EVALUATED_TOP_UV])
    }

    /// Our two cards pass with every evaluation recorded on them (the range ends, and values
    /// recorded in single starts: 0a 0x0a59ac / 0x0a6f49, 09 0x0ad704 / 0x0ae980).
    #[test]
    fn our_two_cards_fit_their_ladders() {
        for own in [
            [675_972, 681_505],
            [678_628, 684_161],
            [0x0a_59ac, 0x0a_6f49],
        ] {
            assert_eq!(ladder_fits(0x10de, 0x15f8, CARD_0A, evaluated(own)), Ok(()));
        }
        for own in [
            [706_922, 711_654],
            [710_605, 715_337],
            [0x0a_d704, 0x0a_e980],
        ] {
            assert_eq!(ladder_fits(0x10de, 0x15f8, CARD_09, evaluated(own)), Ok(()));
        }
        // The tolerances: a cold card up to six steps above the recorded range, a warm one
        // down to eight steps below it, not more (both rails move together).
        for (address, low, high) in [
            (CARD_0A, [675_972, 681_505], [678_628, 684_161]),
            (CARD_09, [706_922, 711_654], [710_605, 715_337]),
        ] {
            let warm = low.map(|uv| uv - EVALUATED_WARM_UV);
            let cold = high.map(|uv| uv + EVALUATED_COLD_UV);
            assert_eq!(
                ladder_fits(0x10de, 0x15f8, address, evaluated(warm)),
                Ok(())
            );
            assert_eq!(
                ladder_fits(0x10de, 0x15f8, address, evaluated(cold)),
                Ok(())
            );
            for (own, uv) in [
                (warm.map(|uv| uv - 1), warm[0] - 1),
                (cold.map(|uv| uv + 1), cold[0] + 1),
            ] {
                assert_eq!(
                    ladder_fits(0x10de, 0x15f8, address, evaluated(own)),
                    Err(NotThisCard::Limit {
                        rail: 0,
                        uv,
                        low_uv: warm[0],
                        high_uv: cold[0],
                    })
                );
            }
        }
    }

    /// Every start of 2026-12-05 on the two cards, cool and warm (run `evalT` and the three
    /// loads before it; the temperature is the sensor's at that second where it was logged).
    /// The warm starts were refused by the first form of this check, which wanted the first
    /// word exact and the own word within two steps of the cool range.
    #[test]
    fn our_two_cards_fit_their_ladders_cool_and_warm() {
        const CAP: u32 = EVALUATED_CAP_UV;
        // (first word, own word rail 0, own word rail 1)
        for (cap, rail0, rail1) in [
            (CAP, 710_494, 715_226),       // cold boot
            (CAP, 704_980, 709_712),       // reload after the service test
            (1_064_238, 701_498, 706_230), // reload after eight model runs
            (CAP, 708_329, 713_061),       // 38 C
            (1_052_851, 696_766, 701_498), // 54 C, after a 100 s burn
            (CAP, 705_449, 710_181),       // 42 C
            (CAP, 706_007, 710_739),       // 41 C
        ] {
            let words = evaluated_warm(cap, [rail0, rail1]);
            assert_eq!(ladder_fits(0x10de, 0x15f8, CARD_09, words), Ok(()));
            assert_eq!(rail1 - rail0, 4_732);
        }
        for (cap, rail0, rail1) in [
            (CAP, 678_472, 684_005),       // cold boot
            (CAP, 674_343, 679_875),       // reload after the service test
            (CAP, 671_106, 676_639),       // reload after eight model runs
            (CAP, 672_825, 678_357),       // 41 C
            (1_058_813, 666_262, 671_795), // 51 C, after a 100 s burn
            (CAP, 674_454, 679_987),       // 39 C
            (CAP, 675_057, 680_590),       // 39 C
        ] {
            let words = evaluated_warm(cap, [rail0, rail1]);
            assert_eq!(ladder_fits(0x10de, 0x15f8, CARD_0A, words), Ok(()));
            assert!((rail1 - rail0).abs_diff(5_533) <= 1);
        }
        let ranges = [
            evaluated_range(0, 0x09, 0, 0),
            evaluated_range(0, 0x0a, 0, 0),
        ];
        assert_eq!(evaluated_difference(&ranges[0].unwrap()), 4_732);
        assert_eq!(evaluated_difference(&ranges[1].unwrap()), 5_533);
        // The same difference at both ends of each recorded range.
        for range in ranges.map(Option::unwrap) {
            assert_eq!(range[1][1] - range[0][1], evaluated_difference(&range));
        }
    }

    /// A 15f8 card with other evaluated limits is refused at either address: the other card's
    /// values (the difference between the rails tells them apart at any temperature), own
    /// words outside the tolerances, and shared words that are not the ladder cards'.
    #[test]
    fn a_15f8_card_with_other_limits_is_refused_at_either_address() {
        let card_09 = evaluated([0x0a_d704, 0x0a_e980]);
        let card_0a = evaluated([0x0a_59ac, 0x0a_6f49]);
        // Card 09 at 0a's address: its own words are inside 0a's widened range (a cold 0a
        // would read as much), the difference between the rails is not 0a's.
        assert_eq!(
            ladder_fits(0x10de, 0x15f8, CARD_0A, card_09),
            Err(NotThisCard::Difference {
                uv: 4_732,
                ladder_uv: 5_533,
            })
        );
        // Card 0a at 09's address: a warm 09 would read as low, the difference is not 09's.
        assert_eq!(
            ladder_fits(0x10de, 0x15f8, CARD_09, card_0a),
            Err(NotThisCard::Difference {
                uv: 5_533,
                ladder_uv: 4_732,
            })
        );
        // Warm or cold, the other card stays refused.
        for shift in [0u32, 6_250, 25_000] {
            let warm_09 = evaluated([0x0a_d704 - shift, 0x0a_e980 - shift]);
            let cold_0a = evaluated([0x0a_59ac + shift, 0x0a_6f49 + shift]);
            assert!(ladder_fits(0x10de, 0x15f8, CARD_0A, warm_09).is_err());
            assert!(ladder_fits(0x10de, 0x15f8, CARD_09, cold_0a).is_err());
        }
        // The difference: within the tolerance, and just past it either way.
        let tolerance = EVALUATED_DIFFERENCE_TOLERANCE_UV;
        for (rail1, fits) in [
            (683_849 + tolerance, true),
            (683_849 - tolerance, true),
            (683_849 + tolerance + 1, false),
            (683_849 - tolerance - 1, false),
        ] {
            let words = evaluated([678_316, rail1]);
            assert_eq!(ladder_fits(0x10de, 0x15f8, CARD_0A, words).is_ok(), fits);
        }
        // Rail 1's word the lower one (the difference would wrap): refused.
        assert_eq!(
            ladder_fits(0x10de, 0x15f8, CARD_0A, evaluated([678_316, 678_000])),
            Err(NotThisCard::Difference {
                uv: 678_000u32.wrapping_sub(678_316),
                ladder_uv: 5_533,
            })
        );
        // The last word of a rail, changed.
        let mut words = card_0a.unwrap();
        words[5] = 1_100_000;
        assert_eq!(
            ladder_fits(0x10de, 0x15f8, CARD_0A, Some(words)),
            Err(NotThisCard::Same {
                index: 5,
                uv: 1_100_000
            })
        );
        // The first word: above the cap, too far below it, or not the same on both rails.
        let own = [678_316, 683_849];
        let floor = EVALUATED_CAP_UV - EVALUATED_CAP_WARM_UV;
        assert_eq!(
            ladder_fits(0x10de, 0x15f8, CARD_0A, evaluated_warm(floor, own)),
            Ok(())
        );
        for cap in [EVALUATED_CAP_UV + 1, floor - 1] {
            assert_eq!(
                ladder_fits(0x10de, 0x15f8, CARD_0A, evaluated_warm(cap, own)),
                Err(NotThisCard::Same { index: 0, uv: cap })
            );
        }
        let mut words = evaluated_warm(1_058_813, own).unwrap();
        words[3] = 1_058_812;
        assert_eq!(
            ladder_fits(0x10de, 0x15f8, CARD_0A, Some(words)),
            Err(NotThisCard::Same {
                index: 3,
                uv: 1_058_812
            })
        );
        // No evaluation, or no ladder at the address.
        let none = ladder_fits(0x10de, 0x15f8, CARD_0A, None);
        assert_eq!(none, Err(NotThisCard::Unevaluated));
        let elsewhere = ladder_fits(0x10de, 0x15f8, (0, 0x0b, 0, 0), card_0a);
        assert_eq!(elsewhere, Err(NotThisCard::Address));
        // The two ladder cards' differences are far apart against the tolerance, and the
        // first word's floor is above the highest voltage either ladder holds.
        let a = evaluated_difference(&evaluated_range(0, 0x0a, 0, 0).unwrap());
        let b = evaluated_difference(&evaluated_range(0, 0x09, 0, 0).unwrap());
        assert!(a.abs_diff(b) > 50 * tolerance);
        assert!(floor > 850_000 + 100_000);
    }

    /// Other boards (the 12 GB PCIe board, the SXM2 module, any other id) are refused at
    /// either address, whatever their evaluation.
    #[test]
    fn other_boards_are_refused() {
        let own = evaluated([0x0a_59ac, 0x0a_6f49]);
        for (vendor, device) in [(0x10de, 0x15f7), (0x10de, 0x15f9), (0x10de, 0x1db1), (0, 0)] {
            for address in [CARD_0A, CARD_09] {
                assert_eq!(
                    ladder_fits(vendor, device, address, own),
                    Err(NotThisCard::Board { vendor, device })
                );
            }
        }
        assert!(ladder_board(0x10de, 0x15f8));
        assert!(!ladder_board(0x10df, 0x15f8));
    }

    /// The state step 9 left on a card: the read-backs, the boot clocks.
    fn boot(uv: [u32; RAILS]) -> Point {
        Point {
            rails: uv.map(|uv| Rail {
                target_uv: uv,
                floor_uv: uv,
            }),
            clocks: [499_573, 1_544_062, 1_544_062, 1_670_624],
        }
    }

    /// The guard window's voltages for holding at `rung` (`guard_parameters`, period 160).
    fn caps(rung: &Rung, boot_uv: [u32; RAILS]) -> [u32; RAILS] {
        let (duty, code) = guard_parameters(rung, boot_uv);
        window_caps(code, duty, 160)
    }

    fn cards() -> [(&'static [Rung], [u32; RAILS]); 2] {
        [(&LADDER_0A, BOOT_0A), (&LADDER_09, BOOT_09)]
    }

    #[test]
    fn ladders_are_stock_points_in_ascending_order() {
        assert_eq!((LADDER_0A.len(), LADDER_09.len()), (50, 47));
        assert_eq!(ladder(0, 0x0a, 0, 0).map(<[Rung]>::len), Some(50));
        assert_eq!(ladder(0, 0x09, 0, 0).map(<[Rung]>::len), Some(47));
        assert_eq!(ladder(0, 0x0b, 0, 0), None);
        assert_eq!(ladder(1, 0x0a, 0, 0), None);
        assert_eq!(ladder(0, 0x0a, 0, 1), None);
        for (ladder, _) in cards() {
            assert_eq!(ladder[0].clocks, FIRST_POINT_KHZ);
            assert_eq!(ladder[ladder.len() - 1].clocks[0], STOCK_MAX_KHZ[0]);
            for pair in ladder.windows(2) {
                assert!(pair[0].clocks[0] < pair[1].clocks[0]);
                for rail in 0..RAILS {
                    assert!(pair[0].target_uv[rail] <= pair[1].target_uv[rail]);
                }
            }
            for rung in ladder {
                assert!(rung.recorded >= 1);
                for (clock, max) in rung.clocks.iter().zip(STOCK_MAX_KHZ) {
                    assert!(*clock > 0 && *clock <= max);
                }
                for rail in 0..RAILS {
                    let (target, stock) = (rung.target_uv[rail], rung.stock_uv[rail]);
                    assert_eq!(target % STEP_UV, 0);
                    assert!(target >= stock && target <= stock + STEP_UV);
                }
            }
        }
        // The second point (step 14) is rung 1 on both cards.
        assert_eq!(LADDER_0A[1].clocks, SECOND_POINT_KHZ);
        assert_eq!(LADDER_09[1].clocks, SECOND_POINT_KHZ);
        // The top rungs: stock's highest point, 793.75 mV on 0a and 831.25 mV on 09.
        assert_eq!(LADDER_0A[49].target_uv, [793_750, 793_750]);
        assert_eq!(LADDER_09[46].target_uv, [831_250, 831_250]);
        assert_eq!(LADDER_0A[49].clocks, STOCK_MAX_KHZ);
        // Rung 0 is one step below the read-backs on both rails of both cards.
        assert_eq!(LADDER_0A[0].target_uv, BOOT_0A.map(|uv| uv - STEP_UV));
        assert_eq!(LADDER_09[0].target_uv, BOOT_09.map(|uv| uv - STEP_UV));
        // Every value of both tables, pinned.
        let mut crc = crate::gpu::gp100_replay::Crc32::new();
        for (ladder, _) in cards() {
            for rung in ladder {
                let words = rung
                    .clocks
                    .iter()
                    .chain(&rung.stock_uv)
                    .chain(&rung.target_uv);
                for word in words.chain(core::iter::once(&u32::from(rung.recorded))) {
                    crc.update(&word.to_le_bytes());
                }
            }
        }
        assert_eq!(crc.finish(), LADDERS_CRC);
    }

    #[test]
    fn every_climb_passes_and_follows_the_order_rule() {
        for (ladder, boot_uv) in cards() {
            for top in 0..ladder.len() {
                let cap = caps(&ladder[top], boot_uv);
                assert_eq!(check_plan(ladder, top, &boot(boot_uv), cap), Ok(()));
            }
            let cap = caps(&ladder[ladder.len() - 1], boot_uv);
            // Into rung 0 both targets fall: the clocks first.
            let (mut at, order) = check_move(ladder, None, 0, &boot(boot_uv), cap).unwrap();
            assert_eq!(order, Order::ClockFirst);
            // Up: always the voltage first; down: always the clocks first.
            for to in 1..ladder.len() {
                let (next, order) = check_move(ladder, Some(to - 1), to, &at, cap).unwrap();
                assert_eq!(order, Order::VoltageFirst);
                assert_eq!(order.domains(), Direction::Up);
                at = next;
            }
            for to in (0..ladder.len() - 1).rev() {
                let (next, order) = check_move(ladder, Some(to + 1), to, &at, cap).unwrap();
                assert_eq!(order, Order::ClockFirst);
                at = next;
            }
            assert_eq!(at, ladder[0].point());
        }
    }

    #[test]
    fn guard_parameters_per_card() {
        // (pwm_cap, vid_floor): the higher of the rung and boot per rail.
        assert_eq!(guard_parameters(&LADDER_0A[0], BOOT_0A), (63, 82));
        assert_eq!(guard_parameters(&LADDER_0A[1], BOOT_0A), (63, 82));
        assert_eq!(guard_parameters(&LADDER_0A[49], BOOT_0A), (79, 65));
        assert_eq!(guard_parameters(&LADDER_09[1], BOOT_09), (68, 77));
        assert_eq!(guard_parameters(&LADDER_09[46], BOOT_09), (85, 59));
        // Within the caps the coordinator gave: 0a duty 80 / code 64, 09 duty 88 / code 56.
        for (ladder, boot_uv, duty_cap, code_floor) in [
            (&LADDER_0A[..], BOOT_0A, 80, 64),
            (&LADDER_09[..], BOOT_09, 88, 56),
        ] {
            for rung in ladder {
                let (duty, code) = guard_parameters(rung, boot_uv);
                assert!(duty <= duty_cap && code >= code_floor);
                let cap = window_caps(code, duty, 160);
                assert!(rung.target_uv[0] <= cap[0] && rung.target_uv[1] <= cap[1]);
            }
        }
    }

    fn code(result: Result<(Point, Order), Refused>) -> u32 {
        result.map_or_else(Refused::code, |_| 0)
    }

    #[test]
    fn every_refusal() {
        let start = boot(BOOT_0A);
        let cap = caps(&LADDER_0A[49], BOOT_0A);
        let at = |rung: usize| LADDER_0A[rung].point();
        let check =
            |from, to, current: &Point, cap| code(check_move(&LADDER_0A, from, to, current, cap));
        assert_eq!(check(None, 0, &start, cap), 0);
        // Past the end.
        assert_eq!(check(Some(49), 50, &at(49), cap), 0x200);
        assert_eq!(
            check_plan(&LADDER_0A, 50, &start, cap).unwrap_err().code(),
            0x200
        );
        // Not the next rung: the first move must go to rung 0, then one rung at a time.
        assert_eq!(check(None, 1, &start, cap), 0x300);
        assert_eq!(check(Some(0), 2, &at(0), cap), 0x300);
        assert_eq!(check(Some(3), 1, &at(3), cap), 0x300);
        assert_eq!(check(Some(2), 2, &at(2), cap), 0x300);
        // A rail above the guard window: the top rung needs duty 79 and code 65.
        let low_cap = caps(&LADDER_0A[48], BOOT_0A);
        assert_eq!(check(Some(48), 49, &at(48), low_cap), 0x700);
        assert_eq!(
            check_plan(&LADDER_0A, 49, &start, low_cap)
                .unwrap_err()
                .code(),
            0x700
        );
        let rail1_cap = [cap[0], low_cap[1]];
        assert_eq!(check(Some(48), 49, &at(48), rail1_cap), 0x701);
        // Wrong direction: a move up that would lower a target, a move down that would raise one.
        assert_eq!(check(Some(1), 2, &at(49), cap), 0x800);
        assert_eq!(check(Some(3), 2, &at(0), cap), 0);
        let mut below = at(0);
        below.rails[1].target_uv -= STEP_UV;
        assert_eq!(check(Some(3), 2, &below, cap), 0x801);
        // Mixed: one rail up, the other down.
        let mut mixed = start;
        mixed.rails[0].target_uv = 650_000;
        mixed.rails[1].target_uv = 750_000;
        assert_eq!(check(None, 0, &mixed, cap), 0x900);
        // Tables that break the rules (never built: the real ones are constants).
        let good = LADDER_0A[1];
        let bad = |change: fn(&mut Rung)| {
            let mut rung = good;
            change(&mut rung);
            let ladder = [LADDER_0A[0], rung];
            code(check_move(&ladder, Some(0), 1, &at(0), cap))
        };
        assert_eq!(bad(|_| {}), 0);
        assert_eq!(bad(|r| r.clocks[0] = CLOCK_CEILING_KHZ[0] + 1), 0x400);
        assert_eq!(bad(|r| r.clocks[3] = CLOCK_CEILING_KHZ[3] + 1), 0x403);
        assert_eq!(bad(|r| r.clocks[2] = 0), 0x402);
        assert_eq!(bad(|r| r.target_uv[1] = r.stock_uv[1] - STEP_UV), 0x501);
        assert_eq!(bad(|r| r.target_uv[0] = r.stock_uv[0] + 2 * STEP_UV), 0x600);
        assert_eq!(bad(|r| r.target_uv[1] = 0), 0xa01);
        assert_eq!(
            Refused {
                reason: Reason::NoLadder,
                index: 0
            }
            .code(),
            0x100
        );
    }

    #[test]
    fn arrival() {
        // At or below the fixed-frequency limit: the counter only has to stay at or below.
        let mut first = Arrival::default();
        assert!(first.feed(810_000, 499_600, 0));
        assert!(!first.feed(810_000, 811_000, 100));
        assert!(first.feed(810_000, 810_810, 200));
        // Step 14 on card 0a: 961710 at 863 ms (no), 1037811 from 1880 ms on, arrived once it
        // has stayed for ARRIVAL_STABLE_MS.
        let mut second = Arrival::default();
        assert!(!second.feed(1_037_000, 597_553, 0));
        assert!(!second.feed(1_037_000, 961_710, 863));
        assert!(!second.feed(1_037_000, 1_037_811, 1880));
        assert!(!second.feed(1_037_000, 1_037_810, 2904));
        assert!(second.feed(1_037_000, 1_037_810, 3180));
        // A steady clock that repeats one value arrives too.
        let mut steady = Arrival::default();
        assert!(!steady.feed(1_037_000, 1_037_810, 100));
        assert!(!steady.feed(1_037_000, 1_037_810, 1399));
        assert!(steady.feed(1_037_000, 1_037_810, 1400));
        // A value outside 0.2 % starts the wait again.
        let mut again = Arrival::default();
        for (khz, ms, arrived) in [
            (1_037_811, 0, false),
            (1_030_000, 1000, false),
            (1_037_100, 2000, false),
            (1_036_990, 3299, false),
            (1_036_990, 3300, true),
        ] {
            assert_eq!(again.feed(1_037_000, khz, ms), arrived, "{khz} at {ms}");
        }
        assert!(within(2_657_000, 2_657_789));
        assert!(within(987_000, 988_010));
        assert!(!within(2_657_000, 2_662_315));
        assert!(!within(1_037_000, 1_063_000));
    }

    #[test]
    fn margin() {
        // Card 0a with one step: rung 0 is the boot voltage, rung 36 one step above the table,
        // the top rung 800 mV (NVIDIA's own regulator maximum on that card, duty 80 / code 64).
        let (rungs, boot_uv) = cards()[0];
        let current = boot(boot_uv);
        let top = rungs.len() - 1;
        assert_eq!(
            rungs[0].point_with(STEP_UV).rails.map(|r| r.target_uv),
            boot_uv
        );
        assert_eq!(
            rungs[top].point_with(STEP_UV).rails.map(|r| r.target_uv),
            [800_000; RAILS]
        );
        assert_eq!(
            check_plan_with(rungs, top, &current, [800_000; RAILS], STEP_UV),
            Ok(())
        );
        // The guard window still bounds it: one step short of the top rung's raised target.
        assert_eq!(
            check_plan_with(rungs, top, &current, [793_750; RAILS], STEP_UV).map_err(|r| r.reason),
            Err(Reason::AboveCap)
        );
        // No more than MARGIN_MAX_STEPS whole steps.
        for margin_uv in [4 * STEP_UV, STEP_UV + 1] {
            assert_eq!(
                check_plan_with(rungs, 0, &current, [900_000; RAILS], margin_uv)
                    .map_err(|r| r.reason),
                Err(Reason::Margin)
            );
        }
        // Card 09 with three steps: the top rung is 850 mV (duty 88 / code 56).
        let (rungs, boot_uv) = cards()[1];
        let top = rungs.len() - 1;
        assert_eq!(
            rungs[top]
                .point_with(3 * STEP_UV)
                .rails
                .map(|r| r.target_uv),
            [850_000; RAILS]
        );
        assert_eq!(
            check_plan_with(rungs, top, &boot(boot_uv), [850_000; RAILS], 3 * STEP_UV),
            Ok(())
        );
        // Without a margin nothing changes.
        assert_eq!(rungs[top].point_with(0), rungs[top].point());
    }

    /// The plan of a card in the tests (as `plan` gives it for its address).
    fn card_plan(bus: u8) -> Plan {
        plan(0, bus, 0, 0, PlanTop::Stock).unwrap()
    }

    fn targets(point: Point) -> [u32; RAILS] {
        point.rails.map(|rail| rail.target_uv)
    }

    /// The guard window's voltages of a plan at the usual boot read-backs.
    fn plan_caps(plan: &Plan, boot_uv: [u32; RAILS]) -> [u32; RAILS] {
        let (duty, code) = plan_window(plan, boot_uv, 160, 0, 0);
        window_caps(code, duty, 160)
    }

    #[test]
    fn plans_per_card() {
        let (a, b) = (card_plan(0x0a), card_plan(0x09));
        assert_eq!((a.top, a.high, b.top, b.high), (46, Some(49), 43, Some(46)));
        assert_eq!((a.aim(), b.aim()), (49, 46));
        assert_eq!(a.rungs[a.top].clocks[0], PLAN_TOP_KHZ);
        assert_eq!(b.rungs[b.top].clocks[0], PLAN_TOP_KHZ);
        assert_eq!(a.rungs[49].clocks, STOCK_MAX_KHZ);
        assert_eq!(b.rungs[46].clocks, STOCK_MAX_KHZ);
        assert_eq!((a.margin_uv, b.margin_uv), (12_500, 12_500));
        assert_eq!((a.outer_uv, b.outer_uv), (800_000, 850_000));
        assert_eq!(plan(0, 0x0b, 0, 0, PlanTop::Stock), None);
        assert_eq!(outer_limit_uv(0, 0x0a, 0, 1), None);
        // Stage 1 as in stage 3.7: 762.5 mV on 0a, 806.25 mV on 09.
        assert_eq!(targets(a.point(a.top).unwrap()), [762_500; RAILS]);
        assert_eq!(targets(b.point(b.top).unwrap()), [806_250; RAILS]);
        assert_eq!(
            a.point(a.top).unwrap().clocks,
            [2_531_000, 2_505_000, 2_455_000, 2_252_000]
        );
        // Stage 2: 0a at its outer limit (793.75 + 12.5 would be 806.25), 09 at 843.75 mV.
        assert_eq!(targets(a.point(49).unwrap()), [800_000; RAILS]);
        assert_eq!(a.point(49).unwrap().rails[0].floor_uv, 800_000);
        assert_eq!(targets(b.point(46).unwrap()), [843_750; RAILS]);
        // Stage 1 only (`gp100_pmu_plan_top=1`).
        let one = plan(0, 0x0a, 0, 0, PlanTop::StageOne).unwrap();
        assert_eq!((one.top, one.high, one.aim()), (46, None, 46));
        assert_eq!(PlanTop::from_parameter(0), Some(PlanTop::Stock));
        assert_eq!(PlanTop::from_parameter(1), Some(PlanTop::StageOne));
        assert_eq!(PlanTop::from_parameter(2), None);
    }

    #[test]
    fn plan_window_per_card() {
        // The outer limits as duty / code: 800 mV = duty 80 / code 64, 850 mV = 88 / 56.
        assert_eq!(outer_bounds(800_000, 160), (80, 64));
        assert_eq!(outer_bounds(850_000, 160), (88, 56));
        // Between steps: the duty rounds down and the code up (never above the limit).
        assert_eq!(outer_bounds(803_000, 160), (80, 64));
        let (a, b) = (card_plan(0x0a), card_plan(0x09));
        // From stage 2: 800 mV (duty 80 / code 64, the outer limit) on 0a, 843.75 mV (duty 87 /
        // code 57) on 09.
        assert_eq!(plan_window(&a, BOOT_0A, 160, 0, 0), (80, 64));
        assert_eq!(plan_window(&b, BOOT_09, 160, 0, 0), (87, 57));
        assert_eq!(window_caps(64, 80, 160), [800_000; RAILS]);
        assert_eq!(window_caps(57, 87, 160), [843_750; RAILS]);
        // Stage 1 only: the stage 3.7 windows, 762.5 mV (74 / 70) and 806.25 mV (81 / 63).
        let one = |bus| plan(0, bus, 0, 0, PlanTop::StageOne).unwrap();
        assert_eq!(plan_window(&one(0x0a), BOOT_0A, 160, 0, 0), (74, 70));
        assert_eq!(plan_window(&one(0x09), BOOT_09, 160, 0, 0), (81, 63));
        // Lower start values (tonight's hand-over: one step under) change nothing.
        let low = BOOT_0A.map(|uv| uv - STEP_UV);
        assert_eq!(plan_window(&a, low, 160, 0, 0), (80, 64));
        // The parameters only tighten.
        assert_eq!(plan_window(&b, BOOT_09, 160, 85, 0), (85, 57));
        assert_eq!(plan_window(&b, BOOT_09, 160, 100, 0), (87, 57));
        assert_eq!(plan_window(&b, BOOT_09, 160, 0, 60), (87, 60));
        assert_eq!(plan_window(&b, BOOT_09, 160, 0, 40), (87, 57));
        // Boot above the target (never seen): never past the outer limit.
        assert_eq!(plan_window(&a, [900_000; RAILS], 160, 0, 0), (80, 64));
        let high = Plan {
            outer_uv: 750_000,
            ..a
        };
        assert_eq!(plan_window(&high, BOOT_0A, 160, 0, 0), (72, 72));
        // The outer limit applies to the ladder's own parameters too.
        assert_eq!(within_outer(100, 40, 800_000, 160, 0, 0), (80, 64));
        assert_eq!(within_outer(70, 75, 800_000, 160, 0, 0), (70, 75));
    }

    #[test]
    fn every_plan_moves_up_and_back() {
        for (plan, boot_uv) in [(card_plan(0x0a), BOOT_0A), (card_plan(0x09), BOOT_09)] {
            let cap = plan_caps(&plan, boot_uv);
            let high = plan.high.unwrap();
            for start in [boot_uv, boot_uv.map(|uv| uv - STEP_UV)] {
                assert_eq!(plan.check(&boot(start), cap), Ok(()));
            }
            let start = boot(boot_uv);
            // Into rung 0 (one step above boot with the margin): the voltage first.
            let (zero, order) = plan.check_jump(None, 0, &start, cap).unwrap();
            assert_eq!(Some(zero), plan.point(0));
            assert_eq!(order, Order::VoltageFirst);
            // Stage 1, then stage 2: each the voltage first.
            let (one, order) = plan.check_jump(Some(0), plan.top, &zero, cap).unwrap();
            assert_eq!(Some(one), plan.point(plan.top));
            assert_eq!(order, Order::VoltageFirst);
            let (two, order) = plan.check_jump(Some(plan.top), high, &one, cap).unwrap();
            assert_eq!(Some(two), plan.point(high));
            assert_eq!(order, Order::VoltageFirst);
            assert_eq!(order.domains(), Direction::Up);
            // The step from stage 1 to stage 2 is 37.5 mV on both cards.
            for rail in 0..RAILS {
                assert_eq!(
                    two.rails[rail].target_uv - one.rails[rail].target_uv,
                    6 * STEP_UV
                );
            }
            // The fallback and both ways down: the clocks first.
            let (back, order) = plan.check_jump(Some(high), plan.top, &two, cap).unwrap();
            assert_eq!(back, one);
            assert_eq!(order, Order::ClockFirst);
            for (from, at) in [(high, two), (plan.top, one)] {
                let (down, order) = plan.check_jump(Some(from), 0, &at, cap).unwrap();
                assert_eq!(down, zero);
                assert_eq!(order, Order::ClockFirst);
            }
            // Never above the outer limit, never below stock's highest voltage for the clocks.
            for rung in [0, plan.top, high] {
                let point = plan.point(rung).unwrap();
                for rail in 0..RAILS {
                    assert!(point.rails[rail].target_uv <= plan.outer_uv);
                    assert!(point.rails[rail].target_uv >= plan.rungs[rung].stock_uv[rail]);
                }
            }
            // A window one step short of stage 2 refuses the whole plan before anything is sent;
            // stage 1 only still fits.
            let short = cap.map(|uv| uv - STEP_UV);
            assert_eq!(
                plan.check(&start, short).map_err(|r| r.reason),
                Err(Reason::AboveCap)
            );
            let one_only = Plan { high: None, ..plan };
            assert_eq!(one_only.check(&start, short), Ok(()));
        }
    }

    #[test]
    fn the_outer_limit_clamps_and_refuses() {
        let plan = card_plan(0x0a);
        // Whatever the margin, no plan target passes the outer limit.
        for steps in 0..=MARGIN_MAX_STEPS {
            let margin = Plan {
                margin_uv: steps * STEP_UV,
                ..plan
            };
            for rung in 0..plan.rungs.len() {
                let point = margin.point(rung).unwrap();
                assert!(point.rails.iter().all(|rail| rail.target_uv <= 800_000));
            }
        }
        // An outer limit below stock's highest voltage at stage 2 (793.75 mV) refuses it: the
        // clamp never takes a target below stock.
        let low = Plan {
            outer_uv: 787_500,
            ..plan
        };
        let cap = [800_000; RAILS];
        let one = low.point(low.top).unwrap();
        assert_eq!(code(low.check_jump(Some(low.top), 49, &one, cap)), 0x500);
        assert_eq!(
            low.check(&boot(BOOT_0A), cap).map_err(|r| r.reason),
            Err(Reason::BelowStock)
        );
        // A window above the outer limit does not raise a target past it.
        let wide = [900_000; RAILS];
        let (two, _) = plan.check_jump(Some(plan.top), 49, &one, wide).unwrap();
        assert_eq!(targets(two), [800_000; RAILS]);
        // No outer limit: refused.
        let none = Plan {
            outer_uv: 0,
            ..plan
        };
        assert_eq!(code(none.check_jump(None, 0, &boot(BOOT_0A), cap)), 0xc00);
    }

    #[test]
    fn jump_refusals() {
        let plan = card_plan(0x0a);
        let (top, high) = (plan.top, plan.high.unwrap());
        let cap = [800_000; RAILS];
        let at = |rung: usize| plan.point(rung).unwrap();
        let jump = |from, to, current: &Point| code(plan.check_jump(from, to, current, cap));
        // Only into rung 0, and between the plan's rungs (0, stage 1, stage 2).
        assert_eq!(jump(None, top, &boot(BOOT_0A)), 0x300);
        assert_eq!(jump(Some(0), 0, &at(0)), 0x300);
        assert_eq!(jump(Some(3), 5, &at(3)), 0x300);
        assert_eq!(jump(Some(top), 1, &at(top)), 0x300);
        assert_eq!(jump(Some(top), 47, &at(top)), 0x300);
        assert_eq!(jump(Some(high), high, &at(high)), 0x300);
        assert_eq!(jump(Some(0), plan.rungs.len(), &at(0)), 0x200);
        assert_eq!(jump(Some(plan.rungs.len()), 0, &at(0)), 0x300);
        // Without stage 2 its rung is not one of the plan's.
        let one_only = Plan { high: None, ..plan };
        assert_eq!(
            code(one_only.check_jump(Some(top), high, &at(top), cap)),
            0x300
        );
        // Direction: up must not lower a target, down must not raise one.
        assert_eq!(jump(Some(top), high, &boot([805_000; RAILS])), 0x800);
        assert_eq!(jump(Some(high), top, &boot([700_000; RAILS])), 0x800);
        assert_eq!(jump(Some(top), 0, &boot([650_000; RAILS])), 0x800);
        // The margin rules as for the ladder.
        let wide = Plan {
            margin_uv: 4 * STEP_UV,
            ..plan
        };
        assert_eq!(code(wide.check_jump(Some(0), top, &at(0), cap)), 0xb00);
        // A plan whose stages are out of order or past the end.
        let bad = Plan {
            high: Some(top),
            ..plan
        };
        assert_eq!(bad.check(&boot(BOOT_0A), cap).unwrap_err().code(), 0x200);
        let past = Plan {
            top: plan.rungs.len(),
            high: None,
            ..plan
        };
        assert_eq!(past.check(&boot(BOOT_0A), cap).unwrap_err().code(), 0x200);
    }

    #[test]
    fn the_fallback_decision() {
        assert_eq!(AfterStage2::of(Outcome::Arrived), AfterStage2::Hold);
        assert_eq!(AfterStage2::of(Outcome::NotSent), AfterStage2::StayAtStage1);
        assert_eq!(
            AfterStage2::of(Outcome::NotArrived),
            AfterStage2::BackToStage1(Left::NotArrived)
        );
        assert_eq!(
            AfterStage2::of(Outcome::Rails),
            AfterStage2::BackToStage1(Left::Rails)
        );
        assert_eq!(AfterStage2::Hold.left(), Left::NotLeft);
        assert_eq!(AfterStage2::StayAtStage1.left(), Left::NotSent);
        assert_eq!(AfterStage2::of(Outcome::Rails).left() as u32, 2);
        // Back at stage 1: held only when that move arrived with its rails.
        assert!(hold_after_fallback(Outcome::Arrived));
        for outcome in [Outcome::NotArrived, Outcome::Rails, Outcome::NotSent] {
            assert!(!hold_after_fallback(outcome));
        }
    }

    #[test]
    fn perf_parameter() {
        assert_eq!(Perf::from_parameter(0), Some(Perf::Off));
        assert_eq!(Perf::from_parameter(1), Some(Perf::UntilTeardown));
        assert_eq!(Perf::from_parameter(2), Some(Perf::TimeLimit));
        assert_eq!(Perf::from_parameter(3), None);
        assert_eq!(Perf::UntilTeardown.hold_limit_s(90), HOLD_UNTIL_TEARDOWN);
        assert_eq!(Perf::UntilTeardown.hold_limit_s(0), HOLD_UNTIL_TEARDOWN);
        assert_eq!(Perf::TimeLimit.hold_limit_s(30), 30);
        assert_eq!(Perf::TimeLimit.hold_limit_s(100_000), HOLD_MAX_S);
        assert_eq!(Perf::Off.hold_limit_s(0), 0);
    }

    #[test]
    fn hold_limit() {
        assert_eq!(hold_limit_s(HOLD_DEFAULT_S), 90);
        assert_eq!(hold_limit_s(0), 0);
        assert_eq!(hold_limit_s(100_000), HOLD_MAX_S);
    }

    /// Report 52: card 0a holding rung 0x2e (2531000) slipped to 2505951 and back.
    #[test]
    fn every_change_into_and_out_of_low_is_seen_and_bounded() {
        let held = 2_531_000;
        let mut s = HoldSamples::default();
        assert_eq!(s.low_edge(held, 2_531_400), None);
        assert_eq!(s.low_edge(held, 2_505_951), Some(true));
        assert_eq!(s.low_edge(held, 2_505_951), None);
        assert_eq!(s.low_edge(held, 2_531_400), Some(false));
        // Inside 0.2 % (5062 kHz) is not low.
        assert_eq!(s.low_edge(held, held - 5_062), None);
        assert_eq!(s.edges, 2);
        // The rung held changes (the card moved to 0x2d): judged against the new clock.
        assert_eq!(s.low_edge(2_505_000, 2_505_951), None);
        // Bounded: no more notes after `MAX_LOW_EDGES` changes, the state still followed.
        let mut s = HoldSamples::default();
        let mut noted = 0;
        for index in 0..200 {
            let khz = if index % 2 == 0 { 2_505_951 } else { held };
            if s.low_edge(held, khz).is_some() {
                noted += 1;
            }
        }
        assert_eq!(noted, MAX_LOW_EDGES);
        assert!(!s.low);
        assert_eq!(s.edges, 200);
    }

    #[test]
    fn hold_samples() {
        assert!(!sample_low(2_657_000, 2_657_000));
        assert!(!sample_low(2_657_000, 2_700_000));
        // 0.2 % of 2657000 is 5314 kHz.
        assert!(!sample_low(2_657_000, 2_657_000 - 5_314));
        assert!(sample_low(2_657_000, 2_657_000 - 5_315));
        let mut s = HoldSamples::default();
        assert!(!s.due(1_999));
        assert!(s.due(2_000));
        s.start(2_000);
        assert!(!s.due(3_999));
        assert!(!s.clock(2_657_000, 2_657_800, 2_010));
        assert!(s.clock(2_657_000, 2_600_000, 2_020));
        // Only the first low sample says so.
        assert!(!s.clock(2_657_000, 2_500_000, 4_020));
        assert_eq!(s.first_low_ms, Some(2_020));
        assert_eq!(s.clock.values(), [3, 2_500_000, 2_657_800, 2_500_000]);
        s.finish(false, 900);
        s.finish(true, 2_000_100);
        assert_eq!(
            (s.failed, s.longest_us, s.total_us),
            (1, 2_000_100, 2_001_000)
        );
        assert!(s.due(4_000));
        s.stopped = true;
        assert!(!s.due(100_000));
        assert_eq!(Spread::default().values(), [0; 4]);
    }

    #[test]
    fn controllers_on_limits() {
        use crate::gpu::gp100_guard::{pwm_microvolts, vid_microvolts};
        assert_eq!(Ctrl::from_parameter(0), Some(Ctrl::Off));
        assert_eq!(Ctrl::from_parameter(1), Some(Ctrl::On));
        assert_eq!(Ctrl::from_parameter(2), None);
        // NVIDIA's maximum under load on both cards: duty 88 / code 56.
        assert_eq!(ctrl_window(160, 0, 0), (88, 56));
        assert_eq!(pwm_microvolts(88, 160), 850_000);
        assert_eq!(vid_microvolts(56), 850_000);
        // Nothing above 850 mV passes, whatever the parameters or the period.
        for period in [100, 159, 160, 161, 200, 256] {
            for parameter in 0..256 {
                let (cap, floor) = ctrl_window(period, parameter, parameter);
                assert!(
                    pwm_microvolts(cap, period) <= CTRL_MAX_UV,
                    "{period} {parameter}"
                );
                assert!(vid_microvolts(floor) <= CTRL_MAX_UV, "{period} {parameter}");
                let (cap, floor) = ctrl_window(period, parameter, 0);
                assert!(pwm_microvolts(cap, period) <= CTRL_MAX_UV);
                assert!(vid_microvolts(floor) <= CTRL_MAX_UV);
            }
        }
        // The parameters only tighten.
        assert_eq!(ctrl_window(160, 87, 57), (87, 57));
        assert_eq!(ctrl_window(160, 120, 40), (88, 56));
        // The mode's outer limit is 850 mV on both cards, none on any other.
        assert_eq!(ctrl_outer_uv(outer_limit_uv(0, 0x0a, 0, 0)), Some(850_000));
        assert_eq!(ctrl_outer_uv(outer_limit_uv(0, 0x09, 0, 0)), Some(850_000));
        assert_eq!(ctrl_outer_uv(outer_limit_uv(0, 0x0b, 0, 0)), None);
        // The plans and their targets stay as tested (0a stage 2 at 800 mV), inside the window.
        for (bus, stage2_uv) in [(0x0a, [800_000, 800_000]), (0x09, [843_750, 843_750])] {
            let plan = plan(0, bus, 0, 0, PlanTop::Stock).unwrap();
            let top = plan.point(plan.aim()).unwrap();
            assert_eq!(top.rails.map(|rail| rail.target_uv), stage2_uv);
            assert!(top.rails.iter().all(|rail| rail.floor_uv == rail.target_uv));
            assert!(top.rails.iter().all(|rail| rail.target_uv <= CTRL_MAX_UV));
            // Allowed only at the plan's top.
            assert_eq!(
                ctrl_allowed(Some(Ctrl::On), Some(&plan), plan.aim()),
                Ok(true)
            );
            assert_eq!(
                ctrl_allowed(Some(Ctrl::On), Some(&plan), plan.top),
                Err(CtrlRefused::NotTop)
            );
            assert_eq!(
                ctrl_allowed(Some(Ctrl::Off), Some(&plan), plan.aim()),
                Ok(false)
            );
            assert_eq!(
                ctrl_allowed(None, Some(&plan), plan.aim()),
                Err(CtrlRefused::Parameter)
            );
            let one = super::plan(0, bus, 0, 0, PlanTop::StageOne).unwrap();
            assert_eq!(ctrl_allowed(Some(Ctrl::On), Some(&one), one.top), Ok(true));
        }
        assert_eq!(
            ctrl_allowed(Some(Ctrl::On), None, 0),
            Err(CtrlRefused::NoPlan)
        );
        // Below the held target on either regulator.
        let held = [800_000, 800_000];
        assert_eq!(below_held(held, held), None);
        assert_eq!(below_held([850_000, 806_250], held), None);
        assert_eq!(below_held([793_750, 850_000], held), Some(0));
        assert_eq!(below_held([800_000, 793_750], held), Some(1));
    }

    #[test]
    fn hold_samples_rotate_the_other_domains() {
        let mut s = HoldSamples::default();
        // The first sample reads all three, then one each in turn.
        assert_eq!(s.other_domains(), 0..3);
        s.domain_rounds = 1;
        assert_eq!(s.other_domains(), 0..1);
        s.domain_rounds = 2;
        assert_eq!(s.other_domains(), 1..2);
        s.domain_rounds = 3;
        assert_eq!(s.other_domains(), 2..3);
        s.domain_rounds = 4;
        assert_eq!(s.other_domains(), 0..1);
        s.domain(0, Some(2_607_100));
        s.domain(1, Some(1_544_062));
        s.domain(2, Some(0));
        s.domain(2, None);
        s.domain(7, Some(1));
        assert_eq!(s.domain_failed, 3);
        s.clock(2_657_000, 2_647_524, 0);
        let v = s.domain_values([2_657_000, 2_607_000, 2_556_000, 2_379_000]);
        assert_eq!(&v[..5], &[2_657_000, 1, 2_647_524, 2_647_524, 2_647_524]);
        assert_eq!(&v[5..10], &[2_607_000, 1, 2_607_100, 2_607_100, 2_607_100]);
        assert_eq!(&v[10..15], &[2_556_000, 1, 1_544_062, 1_544_062, 1_544_062]);
        assert_eq!(&v[15..21], &[2_379_000, 0, 0, 0, 0, 3]);
    }

    #[test]
    fn hub_words_are_stocks_clocks() {
        assert_eq!(hub_khz(HUB_IDLE), 405_000);
        assert_eq!(hub_khz(HUB_P0), 648_000);
        assert_eq!(Hub::from_parameter(0), Some(Hub::Off));
        assert_eq!(Hub::from_parameter(1), Some(Hub::On));
        assert_eq!(Hub::from_parameter(2), None);
    }

    #[test]
    fn hub_writes_only_the_two_words() {
        // Reads: both words, their neighbours, every divider under both high halves seen on
        // the card, and a spread over the whole range.
        let fixed = [0, u32::MAX, 0xbadf_5040, 0x8710_0000, HUB_IDLE, HUB_P0];
        let dividers = (0..64u32).flat_map(|div| {
            [
                0x8710_0000 | div,
                0x0710_0000 | div,
                HUB_IDLE ^ (1 << (div % 32)),
            ]
        });
        let spread = (0..4096u32).map(|i| i.wrapping_mul(0x9e37_79b9));
        let reads = fixed.into_iter().chain(dividers).chain(spread).map(Some);
        for read in reads.chain([None]) {
            match hub_raise(read) {
                Ok(word) => {
                    assert_eq!(read, Some(HUB_IDLE));
                    assert_eq!(word, HUB_P0);
                }
                Err(code) => {
                    assert_ne!(read, Some(HUB_IDLE));
                    let want = if read.is_some() {
                        HubRefused::NotIdle
                    } else {
                        HubRefused::ReadFailed
                    };
                    assert_eq!(code, want);
                }
            }
            for written in [false, true] {
                let restore = hub_restore(written, read);
                assert!(restore.is_none() || restore == Some(HUB_IDLE));
                assert_eq!(restore.is_some(), written && read == Some(HUB_P0));
            }
            let back = hub_checked(read);
            assert!(back.is_none() || back == Some(HUB_IDLE));
            assert_eq!(back.is_none(), read == Some(HUB_P0));
        }
    }
}

#[cfg(test)]
mod bus01_02_ladders {
    use super::super::gp100_operating_point::{first_point_uv, Point, Rail, FIRST_POINT_KHZ};
    use super::*;

    /// Both 01:00.0 / 02:00.0 plans: rung 0, stage 1 (1189 MHz), stage 2 (1328 MHz), back down, every jump
    /// passing the plan's own checks with the margin and the outer limit, from step 9's state
    /// at stock's first-point voltages.
    #[test]
    fn bus01_02_plans_walk_up_and_down() {
        for bus in [0x01u8, 0x02] {
            let plan = plan(0, bus, 0, 0, PlanTop::Stock).expect("plan");
            assert_eq!(plan.rungs[plan.top].clocks[0], 2_379_000);
            assert_eq!(plan.high.map(|h| plan.rungs[h].clocks[0]), Some(2_657_000));
            let boot = first_point_uv(0, bus, 0, 0);
            let mut current = Point {
                rails: boot.map(|uv| Rail {
                    target_uv: uv,
                    floor_uv: uv,
                }),
                clocks: FIRST_POINT_KHZ,
            };
            let cap = [plan.outer_uv; RAILS];
            let mut at = None;
            for to in [0, plan.top, plan.high.unwrap(), plan.top, 0] {
                let (point, _order) = plan
                    .check_jump(at, to, &current, cap)
                    .unwrap_or_else(|r| panic!("bus {bus:x} to {to}: {r:?}"));
                extern crate std;
                std::println!(
                    "bus {bus:02x} rung {to}: {:?} uV, {:?} kHz",
                    point.rails.map(|r| r.target_uv),
                    point.clocks
                );
                assert!(point.rails.iter().all(|r| r.target_uv <= plan.outer_uv));
                current = point;
                at = Some(to);
            }
        }
    }
}
