//! Live memory clock readback for Maxwell (`GM107`–`GM206`).
//!
//! In stock 580.178.04 `nv-kernel.o_binary`, `_nv005865rm+0x1387` (`0xb401f7`,
//! chip-tag bitmask `0x1f00_0000` = `0x18..=0x1c`) wires all five Maxwell chips
//! (`GM107`, `GM108`, `GM200`, `GM204`, `GM206`) to the same MCLK PLL register
//! reader `_nv020507rm` (`0x132000`/`0x132004`, `0x132020..=0x132030`).

const CRYSTAL_STRAP: u32 = 0x10_1000;
const MEMORY_SOURCE: u32 = 0x13_73f4;
const REFERENCE_SOURCE: u32 = 0x13_7320;
const REFERENCE_PLL_CONTROL: u32 = 0x13_2020;
const REFERENCE_PLL_COEFF: u32 = 0x13_2024;
const REFERENCE_PLL_MODE: u32 = 0x13_202c;
const REFERENCE_PLL_FRACTION: u32 = 0x13_2030;
const MEMORY_PLL_CONTROL: u32 = 0x13_2000;
const MEMORY_PLL_COEFF: u32 = 0x13_2004;
const PLL_ENABLED_LOCKED: u32 = 0x0002_0001;
const FRACTION_SCALE: i32 = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryClockRoute {
    /// `MEMORY_SOURCE[3:0] == 1`: MCLK is the reference PLL output.
    ReferencePll,
    /// `MEMORY_SOURCE[3:0] == 2`: the reference PLL feeds the memory PLL.
    CascadedMemoryPll,
}

/// Read-only snapshot of the crystal-fed GM107–GM206 memory clock registers.
///
/// The raw fields are the prior state observed by `_nv020507rm`; this type
/// carries no transition order, timing-table values or write policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryClockState {
    pub route: MemoryClockRoute,
    pub crystal_strap: u32,
    pub memory_source: u32,
    pub reference_source: u32,
    pub reference_pll_control: u32,
    pub reference_pll_coeff: u32,
    pub reference_pll_mode: u32,
    /// Raw fraction word when `reference_pll_mode & 0x100` selects fractional mode.
    pub reference_pll_fraction: Option<u32>,
    pub memory_pll_control: Option<u32>,
    pub memory_pll_coeff: Option<u32>,
    pub crystal_khz: u32,
    pub reference_khz: u32,
    pub mclk_khz: u32,
}

/// Samples the selected memory clock route and the raw registers behind it.
/// An unreadable register, unlocked PLL, unsupported source or changed route
/// yields no sample.
pub fn live_mclk_state(mut read: impl FnMut(u32) -> Option<u32>) -> Option<MemoryClockState> {
    let mut read = |reg| read(reg).filter(|&value| !super::hbm_clock::is_bus_error(value));
    let memory_source = read(MEMORY_SOURCE)?;
    let route = match memory_source & 0xf {
        1 => MemoryClockRoute::ReferencePll,
        2 => MemoryClockRoute::CascadedMemoryPll,
        _ => return None,
    };
    let reference_source = read(REFERENCE_SOURCE)?;
    if reference_source & 0x0003_0003 != 0 {
        return None;
    }
    let crystal_strap = read(CRYSTAL_STRAP)?;
    let crystal_khz = match crystal_strap & 0x0040_0040 {
        0x0000_0000 => 13_500,
        0x0000_0040 => 14_318,
        0x0040_0000 => 27_000,
        _ => 25_000,
    };

    let reference_pll_control = read(REFERENCE_PLL_CONTROL)?;
    if reference_pll_control & PLL_ENABLED_LOCKED != PLL_ENABLED_LOCKED {
        return None;
    }
    let reference_pll_coeff = read(REFERENCE_PLL_COEFF)?;
    let post_divider = ((reference_pll_coeff >> 16) & 0x3f).max(1);
    let reference_pll_mode = read(REFERENCE_PLL_MODE)?;
    let reference_pll_fraction = if reference_pll_mode & 0x100 != 0 {
        Some(read(REFERENCE_PLL_FRACTION)?)
    } else {
        None
    };
    // The reference PLL numerator combines an integer coefficient with a
    // signed fraction in units of 1/8192 and a fixed half-step offset.
    let fraction = reference_pll_fraction
        .map(|raw| i32::from((raw >> 16) as i16) + FRACTION_SCALE / 2)
        .unwrap_or(0);
    let reference_khz = pll_khz(crystal_khz, reference_pll_coeff, post_divider, fraction)?;
    let (memory_pll_control, memory_pll_coeff, mclk_khz) =
        if route == MemoryClockRoute::CascadedMemoryPll {
            let control = read(MEMORY_PLL_CONTROL)?;
            if control & PLL_ENABLED_LOCKED != PLL_ENABLED_LOCKED {
                return None;
            }
            let coeff = read(MEMORY_PLL_COEFF)?;
            let post_divider = if coeff & (1 << 28) != 0 {
                2
            } else {
                ((coeff >> 16) & 0x3f).max(1)
            };
            (
                Some(control),
                Some(coeff),
                pll_khz(reference_khz, coeff, post_divider, 0)?,
            )
        } else {
            (None, None, reference_khz)
        };

    // Discard a sample if the active route changed between selector reads.
    if read(MEMORY_SOURCE)? & 0xf != memory_source & 0xf {
        return None;
    }
    Some(MemoryClockState {
        route,
        crystal_strap,
        memory_source,
        reference_source,
        reference_pll_control,
        reference_pll_coeff,
        reference_pll_mode,
        reference_pll_fraction,
        memory_pll_control,
        memory_pll_coeff,
        crystal_khz,
        reference_khz,
        mclk_khz,
    })
}

/// Returns the selected memory clock in kHz for the crystal-fed PLL routes.
/// An unreadable register, unlocked PLL or unsupported source yields no sample.
pub fn live_mclk_khz(read: impl FnMut(u32) -> Option<u32>) -> Option<u32> {
    live_mclk_state(read).map(|state| state.mclk_khz)
}

fn pll_khz(input_khz: u32, coeff: u32, post_divider: u32, fraction: i32) -> Option<u32> {
    let divider = (coeff & 0xff) * post_divider;
    let multiplier = ((coeff >> 8) & 0xff) as i32 * FRACTION_SCALE + fraction;
    if divider == 0 || multiplier <= 0 {
        return None;
    }
    let khz =
        u64::from(input_khz) * multiplier as u64 / (u64::from(divider) * FRACTION_SCALE as u64);
    u32::try_from(khz).ok().filter(|&khz| khz != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GTX_750_TI_REFERENCE: [(u32, u32); 7] = [
        (CRYSTAL_STRAP, 0x8040_009a),
        (MEMORY_SOURCE, 0x1111),
        (REFERENCE_SOURCE, 0),
        (REFERENCE_PLL_CONTROL, 0x2003_0001),
        (REFERENCE_PLL_COEFF, 0x0003_2c01),
        (REFERENCE_PLL_MODE, 0x300),
        (REFERENCE_PLL_FRACTION, 0x1000_1009),
    ];

    fn sample(regs: &[(u32, u32)]) -> Option<u32> {
        live_mclk_khz(|off| regs.iter().find(|&&(reg, _)| reg == off).map(|&(_, v)| v))
    }

    fn state(regs: &[(u32, u32)]) -> Option<MemoryClockState> {
        live_mclk_state(|off| regs.iter().find(|&&(reg, _)| reg == off).map(|&(_, v)| v))
    }

    #[test]
    fn gtx_750_ti_reference_pll_route() {
        assert_eq!(sample(&GTX_750_TI_REFERENCE), Some(405_000));
    }

    #[test]
    fn gtx_750_ti_cascaded_pll_route() {
        // Stock trace carries the second PLL coefficient forward from before
        // the selector switch. There is no intervening BAR write to it.
        let regs = [
            (CRYSTAL_STRAP, 0x8040_009a),
            (MEMORY_SOURCE, 0x12),
            (REFERENCE_SOURCE, 0),
            (REFERENCE_PLL_CONTROL, 0x2003_0001),
            (REFERENCE_PLL_COEFF, 0x000e_3701),
            (REFERENCE_PLL_MODE, 0x300),
            (REFERENCE_PLL_FRACTION, 0x1000_1009),
            (MEMORY_PLL_CONTROL, 0x9803_0001),
            (MEMORY_PLL_COEFF, 0x0001_1901),
        ];
        assert_eq!(sample(&regs), Some(2_700_000));
    }

    #[test]
    fn reference_route_state_preserves_raw_registers() {
        assert_eq!(
            state(&GTX_750_TI_REFERENCE),
            Some(MemoryClockState {
                route: MemoryClockRoute::ReferencePll,
                crystal_strap: 0x8040_009a,
                memory_source: 0x1111,
                reference_source: 0,
                reference_pll_control: 0x2003_0001,
                reference_pll_coeff: 0x0003_2c01,
                reference_pll_mode: 0x300,
                reference_pll_fraction: Some(0x1000_1009),
                memory_pll_control: None,
                memory_pll_coeff: None,
                crystal_khz: 27_000,
                reference_khz: 405_000,
                mclk_khz: 405_000,
            })
        );
    }

    #[test]
    fn cascaded_route_state_preserves_raw_registers() {
        let regs = [
            (CRYSTAL_STRAP, 0x8040_009a),
            (MEMORY_SOURCE, 0x12),
            (REFERENCE_SOURCE, 0),
            (REFERENCE_PLL_CONTROL, 0x2003_0001),
            (REFERENCE_PLL_COEFF, 0x000e_3701),
            (REFERENCE_PLL_MODE, 0x300),
            (REFERENCE_PLL_FRACTION, 0x1000_1009),
            (MEMORY_PLL_CONTROL, 0x9803_0001),
            (MEMORY_PLL_COEFF, 0x0001_1901),
        ];
        assert_eq!(
            state(&regs),
            Some(MemoryClockState {
                route: MemoryClockRoute::CascadedMemoryPll,
                crystal_strap: 0x8040_009a,
                memory_source: 0x12,
                reference_source: 0,
                reference_pll_control: 0x2003_0001,
                reference_pll_coeff: 0x000e_3701,
                reference_pll_mode: 0x300,
                reference_pll_fraction: Some(0x1000_1009),
                memory_pll_control: Some(0x9803_0001),
                memory_pll_coeff: Some(0x0001_1901),
                crystal_khz: 27_000,
                reference_khz: 108_000,
                mclk_khz: 2_700_000,
            })
        );
    }

    #[test]
    fn gtx_850m_reference_pll_states() {
        // GTX 850M (10de:1391, DDR3), read with the 580.178.04 driver, where
        // `nvidia-smi` reported 405, 800 and 900 MHz in P8, P5 and P0.
        for (coeff, fraction, khz) in [
            (0x0003_2c01, 0x1000_1017, 405_000),
            (0x0002_3a01, 0x184c_000f, 800_000),
            (0x0001_2001, 0x1aab_1011, 900_001),
        ] {
            let regs = [
                (CRYSTAL_STRAP, 0x8040_00ae),
                (MEMORY_SOURCE, 0x11),
                (REFERENCE_SOURCE, 0),
                (REFERENCE_PLL_CONTROL, 0x2003_0001),
                (REFERENCE_PLL_COEFF, coeff),
                (REFERENCE_PLL_MODE, 0x300),
                (REFERENCE_PLL_FRACTION, fraction),
            ];
            assert_eq!(sample(&regs), Some(khz));
        }
    }

    #[test]
    fn gm200_gtx_980_ti_reference_pll_route() {
        // Physical MSI GeForce GTX 980 Ti (GM200, 10de:17c8 / 1462:3232, VBIOS
        // 84.00.36.00.07) read-only BAR0 snapshot at boot P8 (405 MHz MCLK in
        // VBIOS P-state Table 4.0).
        let regs = [
            (CRYSTAL_STRAP, 0x8040_008a),
            (MEMORY_SOURCE, 0x0000_0011),
            (REFERENCE_SOURCE, 0),
            (REFERENCE_PLL_CONTROL, 0x2003_0001),
            (REFERENCE_PLL_COEFF, 0x0002_1d01),
            (REFERENCE_PLL_MODE, 0x0000_0300),
            (REFERENCE_PLL_FRACTION, 0x1000_0003),
        ];
        assert_eq!(sample(&regs), Some(405_000));
    }

    #[test]
    fn reference_pll_integer_mode() {
        let mut regs = GTX_750_TI_REFERENCE;
        regs[5].1 = 0;
        assert_eq!(sample(&regs[..6]), Some(396_000));
    }

    #[test]
    fn unavailable_sample() {
        assert_eq!(sample(&[]), None);
        for (index, value) in [
            (1, 0),
            (2, 2),
            (3, 0x2001_0001),
            (4, 0x0003_2c00),
            (6, 0xbad0_da00),
        ] {
            let mut regs = GTX_750_TI_REFERENCE;
            regs[index].1 = value;
            assert_eq!(sample(&regs), None);
        }
    }

    #[test]
    fn selector_changes_during_sample() {
        let mut selector_reads = 0;
        let result = live_mclk_khz(|off| {
            if off == MEMORY_SOURCE {
                selector_reads += 1;
                if selector_reads == 2 {
                    return Some(0x12);
                }
            }
            GTX_750_TI_REFERENCE
                .iter()
                .find(|&&(reg, _)| reg == off)
                .map(|&(_, v)| v)
        });
        assert_eq!(result, None);
    }
}
