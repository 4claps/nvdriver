//! Evaluation of the VBIOS voltage map, version `0x20` (read by [`super::vbios_voltage_map`]):
//! the requested voltage, in microvolts, of one entry and of one chain of linked entries.
//!
//! The arithmetic is that of 580.178.04:
//! - load-time inputs: `_nv060929rm` (speedo), `_nv000274rm` (header word 10, byte 4);
//! - one entry: `_nv016671rm` (midpoint fallback, clamp to the entry limits), with the mode
//!   methods `_nv016411rm` (modes 0 and 2), `_nv016415rm` (mode 2 gate), `_nv016412rm` and
//!   `_nv016416rm` (mode 1), `_nv016417rm` (mode 3);
//! - a chain: `_nv060919rm` (entry byte 1 links the next entry; the values are added);
//! - the voltage-device step: `_nv016578rm` (round up to a device level).
//!
//! This module is pure computation on ROM bytes and caller-supplied inputs. It reads no register,
//! programs nothing and does not choose which entry a clock or P-state uses. The caller supplies
//! the fuse values (VBIOS fields 7 and 8), the temperature, the mode 2 gate and the device levels.
//!
//! Not modelled: the registry overrides `RMHwSpeedoOverride`, `RmPmgrSpeedoCoefficient` and
//! `RmPmgrSpeedoOffset` (`_nv060929rm`), and the case where stock's voltage object is not loaded
//! (`volt+0x14a`/`+0x14c` clear), in which a mode 3 entry reads 0 before its clamp.
//!
//! REA record: `reports/vbios-voltage-map-rea/evaluation.md`. The test vectors are outputs of the
//! original instructions (`tools/generate_vbios_voltage_map_oracle.py`).

use super::vbios_voltage_map::{
    voltage_map20_entry, VoltageMapEntry, VoltageMapHeader, VoltageMapMode,
};

/// Entry byte 1 value that ends a chain.
const NO_LINK: u8 = 0xff;
/// `_nv060929rm` refuses the whole table when a chain has more entries than this.
const MAX_CHAIN: u8 = 5;
/// How deep mode 3 entries may refer to other mode 3 entries. Stock has no bound (a cycle
/// recurses without end); this bound is this module's own. It bounds the recursion depth, and so
/// the stack used by one evaluation.
const MAX_NESTING: u8 = 8;
/// Entry evaluations one public call may make. Stock has no such bound; this module's own. Each
/// mode 3 level evaluates two chains of up to [`MAX_CHAIN`] entries with no reuse, so without it a
/// table within [`MAX_NESTING`] could need about 10^8 evaluations. The deepest voltage map we know
/// of (83 GM10x/GM20x images) needs 12 for one chain; a call that would need more than this
/// returns `None` instead of a value.
const MAX_EVALUATIONS: u16 = 256;
/// The fixed temperature of selector 1, 127.0 degrees Celsius in 8.8, and its square.
const FIXED_TEMPERATURE: i32 = 0x7f00;
const FIXED_TEMPERATURE_SQUARED: i32 = 0x3f01;

/// `(v * v) >> shift`, rounded on bit `shift - 1`, in 32-bit arithmetic: how stock squares the
/// speedo (shift 12, `_nv060929rm`) and a temperature reading (shift 16, `_nv016416rm`).
fn rounded_square(v: u32, shift: u32) -> u32 {
    let square = v.wrapping_mul(v);
    (square >> shift) + ((square >> (shift - 1)) & 1)
}

/// The inputs stock fixes when it loads the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoltageMapCalibration {
    speedo: u32,
    speedo_squared: u32,
    evaluate: bool,
}

impl VoltageMapCalibration {
    /// `fuse_speedo` and `fuse_version` are the values of VBIOS fields 7 and 8 (speedo and speedo
    /// version). Reading them is the caller's job; this module does not know where they live.
    ///
    /// A non-zero header word 10 replaces the fuse speedo. Entries are evaluated only when the
    /// header supplied the speedo or the fuse version equals header byte 4 bits 2:0; otherwise every
    /// entry reads as the midpoint of its limits.
    pub fn new(header: &VoltageMapHeader, fuse_speedo: u32, fuse_version: u32) -> Self {
        let header_speedo = header.word10.filter(|&word| word != 0).map(u32::from);
        let speedo = header_speedo.unwrap_or(fuse_speedo);
        Self {
            speedo,
            speedo_squared: rounded_square(speedo, 12),
            evaluate: header_speedo.is_some() || fuse_version == u32::from(header.byte4 & 7),
        }
    }

    /// The speedo the entries are evaluated at.
    pub fn speedo(&self) -> u32 {
        self.speedo
    }

    /// `false` when every entry reads as the midpoint of its limits.
    pub fn evaluates(&self) -> bool {
        self.evaluate
    }
}

/// The temperature input of a mode 1 entry, by stock's selector value. Other modes ignore it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Temperature {
    /// Selector 0: a reading in signed 8.8 degrees Celsius. Stock takes it from the thermal
    /// provider 1 (`_nv060923rm`); which sensor that is, is not derived here.
    Reading(i32),
    /// Selector 1: 127.0 degrees Celsius.
    Fixed,
    /// Selector 2: no temperature terms.
    None,
}

/// A version `0x20` voltage map that stock would load, with its calibration.
#[derive(Clone, Copy, Debug)]
pub struct VoltageMap<'a> {
    rom: &'a [u8],
    table: u32,
    header: VoltageMapHeader,
    calibration: VoltageMapCalibration,
    mode2_enabled: bool,
}

impl<'a> VoltageMap<'a> {
    /// `header` must be what [`super::vbios_voltage_map::voltage_map20_header`] returned for the
    /// same `rom` and `table`. `mode2_enabled` is the gate a mode 2 entry needs to return its value
    /// (stock: `volt+0x6ca` and `+0x6cb` set, `+0x153` clear); without it a mode 2 entry reads 0.
    ///
    /// `None` when stock would refuse the table at load: a chain of more than five entries (which
    /// includes every cycle). Also `None`, by this module's rule, when a link names no entry.
    pub fn new(
        rom: &'a [u8],
        table: u32,
        header: VoltageMapHeader,
        calibration: VoltageMapCalibration,
        mode2_enabled: bool,
    ) -> Option<Self> {
        let map = Self {
            rom,
            table,
            header,
            calibration,
            mode2_enabled,
        };
        let mut index = 0;
        while index < header.entry_count {
            map.chain_end(index)?;
            index += 1;
        }
        Some(map)
    }

    fn entry(&self, index: u8) -> Option<VoltageMapEntry> {
        voltage_map20_entry(self.rom, self.table, &self.header, index)
    }

    /// Walks the chain from `index`; `None` when it is longer than stock accepts or leaves the table.
    fn chain_end(&self, mut index: u8) -> Option<()> {
        let mut length = 0;
        while index != NO_LINK {
            length += 1;
            if length > MAX_CHAIN {
                return None;
            }
            index = self.entry(index)?.byte1;
        }
        Some(())
    }

    /// The value of entry `index` alone (`_nv016671rm`): the mode's result clamped to the entry
    /// limits (lower limit first), or the midpoint of the limits when the calibration does not
    /// evaluate or a mode 3 entry names no entry. `None` for an index at or above the entry count,
    /// and by this module's bounds when mode 3 entries nest deeper than [`MAX_NESTING`] or the
    /// evaluation needs more than [`MAX_EVALUATIONS`] entry evaluations.
    pub fn entry_uv(&self, index: u8, temperature: Temperature) -> Option<i32> {
        self.entry_value(index, temperature, 0, &mut { MAX_EVALUATIONS })
    }

    /// The requested voltage of the chain that starts at entry `index` (`_nv060919rm`, unsigned
    /// result): the sum of the entry values, 0 when the sum is negative, `u32::MAX` when it does
    /// not fit. Stock then rounds it to a level of the voltage device ([`round_up_to_level`]).
    /// `None` in the same cases as [`Self::entry_uv`]; the bounds apply to the whole chain.
    pub fn chain_uv(&self, index: u8, temperature: Temperature) -> Option<u32> {
        let sum = self.chain_sum(index, temperature, 0, &mut { MAX_EVALUATIONS })?;
        Some(u32::try_from(sum.max(0)).unwrap_or(u32::MAX))
    }

    /// `budget` is the number of entry evaluations still allowed in this public call.
    fn chain_sum(
        &self,
        mut index: u8,
        temperature: Temperature,
        depth: u8,
        budget: &mut u16,
    ) -> Option<i64> {
        if index >= self.header.entry_count {
            return None;
        }
        let mut sum = 0i64;
        while index != NO_LINK {
            sum += i64::from(self.entry_value(index, temperature, depth, budget)?);
            index = self.entry(index)?.byte1;
        }
        Some(sum)
    }

    fn entry_value(
        &self,
        index: u8,
        temperature: Temperature,
        depth: u8,
        budget: &mut u16,
    ) -> Option<i32> {
        *budget = budget.checked_sub(1)?;
        let entry = self.entry(index)?;
        let midpoint = entry.min.wrapping_add(entry.max) / 2;
        if !self.calibration.evaluate {
            return Some(midpoint);
        }
        let value = match entry.mode {
            VoltageMapMode::Mode0(coefficients) => self.mode0(coefficients),
            VoltageMapMode::Mode2(coefficients) if self.mode2_enabled => self.mode0(coefficients),
            VoltageMapMode::Mode2(_) => 0,
            VoltageMapMode::Mode1(coefficients) => self.mode1(coefficients, temperature),
            VoltageMapMode::Mode3(pair) => {
                let (first, second) = (pair as u8, (pair >> 8) as u8);
                if first >= self.header.entry_count || second >= self.header.entry_count {
                    midpoint
                } else {
                    let depth = depth.checked_add(1).filter(|&depth| depth <= MAX_NESTING)?;
                    let first = self.signed_chain(first, temperature, depth, budget)?;
                    first.max(self.signed_chain(second, temperature, depth, budget)?)
                }
            }
        };
        Some(value.max(entry.min).min(entry.max))
    }

    /// `_nv060919rm` with a signed result (how a mode 3 entry reads the chains it names): the sum
    /// saturated to `i32`, not rounded to a device level.
    fn signed_chain(
        &self,
        index: u8,
        temperature: Temperature,
        depth: u8,
        budget: &mut u16,
    ) -> Option<i32> {
        let sum = self.chain_sum(index, temperature, depth, budget)?;
        Some(sum.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32)
    }

    /// `_nv016411rm`: `(c1*S + (c2*S*S + 5000) / 10000 + c0 + 5) / 10` in 64-bit arithmetic
    /// (wrapping, division toward zero), kept to its low 32 bits.
    fn mode0(&self, [c0, c1, c2]: [i32; 3]) -> i32 {
        let speedo = i64::from(self.calibration.speedo);
        let square = i64::from(c2)
            .wrapping_mul(speedo)
            .wrapping_mul(speedo)
            .wrapping_add(5000)
            / 10_000;
        (speedo
            .wrapping_mul(i64::from(c1))
            .wrapping_add(square)
            .wrapping_add(i64::from(c0))
            .wrapping_add(5)
            / 10) as i32
    }

    /// `_nv016412rm` and `_nv016416rm`, in 32-bit arithmetic: a value in units of 2^-24 V from the
    /// speedo and temperature terms, then converted to microvolts.
    fn mode1(&self, c: [i32; 6], temperature: Temperature) -> i32 {
        let speedo = self.calibration.speedo as i32;
        let base = c[1]
            .wrapping_mul(speedo)
            .wrapping_add(c[4].wrapping_mul(self.calibration.speedo_squared as i32))
            .wrapping_add(c[0]);
        let (t, t_squared) = match temperature {
            Temperature::Reading(t) => (t, rounded_square(t as u32, 16) as i32),
            Temperature::Fixed => (FIXED_TEMPERATURE, FIXED_TEMPERATURE_SQUARED),
            Temperature::None => (0, 0),
        };
        // S * T in 8.8, shifted to whole units; bit 7 moves the result one step away from zero.
        let product = t.wrapping_mul(speedo);
        let mut speedo_t = product >> 8;
        if product & 0x80 != 0 {
            speedo_t += if product < 0 { -1 } else { 1 };
        }
        let sum = t_squared
            .wrapping_mul(c[5])
            .wrapping_add(speedo_t.wrapping_mul(c[3]))
            .wrapping_add(t.wrapping_mul(c[2]))
            .wrapping_add(base);
        let fraction = (sum as u32) << 8;
        let micro = fraction / 4295 + u32::from(fraction % 4295 > 2147);
        (sum >> 24)
            .wrapping_mul(1_000_000)
            .wrapping_add(micro as i32)
    }
}

/// `_nv016578rm` as `_nv060919rm` calls it (round up): the first of `levels` at or above `uv`,
/// else the last level. With `bound` clear a value below the first or above the last level is
/// returned unchanged; with no levels the value is returned unchanged.
///
/// `levels` are the device's voltages in its own order (for a PWM device, stock builds them from
/// the voltage device table, duty 0 upwards). The search follows that order and assumes it rises.
pub fn round_up_to_level(uv: u32, levels: &[u32], bound: bool) -> u32 {
    let (Some(&first), Some(&last)) = (levels.first(), levels.last()) else {
        return uv;
    };
    if !bound && (uv < first || uv > last) {
        return uv;
    }
    levels
        .iter()
        .copied()
        .find(|&level| uv <= level)
        .unwrap_or(last)
}

#[cfg(test)]
#[path = "vbios_voltage_map_eval_tests.rs"]
mod tests;
