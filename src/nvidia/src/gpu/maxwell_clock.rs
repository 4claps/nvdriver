//! Live core clock readback (GPC, XBAR, SYS, NVD) for Maxwell (`GM10x` / `GM20x`).
//!
//! Maxwell GPUs predate Pascal's NAFLL (`0x132a58`..`0x136658`) and drive
//! `GPC2CLK`, `XBAR2CLK`, and `SYS2CLK` through either the OneSrc bypass tree
//! (`SPPLL0`/`SPPLL1`/`XTAL` -> LDIV) or each domain's dedicated PLL+PLDIV,
//! selected by `NV_PTRIM_SYS_SEL_VCO` (`0x137100`). `NVDCLK` is OneSrc-only.
//!
//! Register addresses, mux bitmasks, LDIV half-step arithmetic, and PLL/SDM
//! formulas match 580.178.04 `nv-kernel.o_binary` (`_nv020150rm` / `_nv020152rm`,
//! `_nv020439rm`, `_nv020461rm`, `_nv021061rm`, `_nv021064rm`, `_nv021065rm`,
//! `_nv021066rm`).

use super::hbm_clock::is_bus_error;
use super::pmu_level::{
    CLOCK_MUX_TABLE, CLOCK_PLL_COEFFICIENT as SPPLL0_COEFF, CLOCK_PLL_CONFIG as SPPLL0_CFG,
};

const CRYSTAL_STRAP: u32 = 0x10_1000;
const SEL_VCO: u32 = 0x13_7100;

const SPPLL1_CFG: u32 = 0x00_e820;
const SPPLL1_COEFF: u32 = 0x00_e824;

const MUX_INPUT_XTAL: usize = 8;
const MUX_INPUT_XTAL4X: usize = 11;
const MUX_INPUT_SPPLL0: usize = 12;
const MUX_INPUT_SPPLL1: usize = 13;

const PLL_CFG_ENABLE: u32 = 1 << 0;
const PLL_CFG_BYPASS: u32 = 1 << 1;
const PLL_CFG_LOCKED: u32 = 1 << 17;
const PLL_CFG2_EN_SDM: u32 = 1 << 8;
/// `NV_PTRIM_SYS_GPCPLL_DVFS1` (`0x137014`) bit 29 (`_nv021016rm` `r12d == 13`): `EN_SDM`.
const GPCPLL_DVFS1_EN_SDM: u32 = 1 << 29;
const FRACTION_SCALE: i32 = 8192;

#[derive(Clone, Copy)]
enum PllSdmRegs {
    /// Maxwell `GPCPLL` (`0x137000`): `EN_SDM` in `DVFS1` (`0x137014`) bit 29,
    /// committed signed 8-bit `SDM_DIN << 8` in `CFG2` (`0x13700c`) bits `[7:0]`
    /// (`_nv021016rm` `0x23bd1f`/`0x23bd30`, matching `gm107_p0_boost`).
    GpcNaPll { cfg2: u32, dvfs1: u32 },
    /// Standard `ClkSdmVco` (`_nv021065rm` `0x1fe2f8..0x1fe312`): `EN_SDM` in
    /// `CFG2` bit 8, signed 16-bit `SDM_DIN` in `SSD0` bits `[31:16]`.
    SdmVco { cfg2: u32, ssd0: u32 },
}

#[derive(Clone, Copy)]
struct TwoXDomainRegs {
    sel_vco_bit: u32,
    alt_src: u32,
    alt_ldiv: u32,
    ref_src: u32,
    ref_ldiv: u32,
    pll_cfg: u32,
    pll_coeff: u32,
    sdm: PllSdmRegs,
}

const GPC2CLK: TwoXDomainRegs = TwoXDomainRegs {
    sel_vco_bit: 1 << 0,
    alt_src: 0x13_7160,
    alt_ldiv: 0x13_71d0,
    ref_src: 0x13_7120,
    ref_ldiv: 0x13_7140,
    pll_cfg: 0x13_7000,
    pll_coeff: 0x13_7004,
    sdm: PllSdmRegs::GpcNaPll {
        cfg2: 0x13_700c,
        dvfs1: 0x13_7014,
    },
};

const XBAR2CLK: TwoXDomainRegs = TwoXDomainRegs {
    sel_vco_bit: 1 << 2,
    alt_src: 0x13_7168,
    alt_ldiv: 0x13_71d8,
    ref_src: 0x13_7128,
    ref_ldiv: 0x13_7148,
    pll_cfg: 0x13_7040,
    pll_coeff: 0x13_7044,
    sdm: PllSdmRegs::SdmVco {
        cfg2: 0x13_704c,
        ssd0: 0x13_7050,
    },
};

const SYS2CLK: TwoXDomainRegs = TwoXDomainRegs {
    sel_vco_bit: 1 << 7,
    alt_src: 0x13_717c,
    alt_ldiv: 0x13_726c,
    ref_src: 0x13_713c,
    ref_ldiv: 0x13_715c,
    pll_cfg: 0x13_70e0,
    pll_coeff: 0x13_70e4,
    sdm: PllSdmRegs::SdmVco {
        cfg2: 0x13_70ec,
        ssd0: 0x13_70f0,
    },
};

const NVDCLK_SRC: u32 = 0x13_7180;
const NVDCLK_LDIV: u32 = 0x13_7270;

/// Live 1x core clock frequencies in kHz sampled from Maxwell PTRIM registers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MaxwellCoreClocks {
    pub gpc_khz: Option<u32>,
    pub xbar_khz: Option<u32>,
    pub sys_khz: Option<u32>,
    pub nvd_khz: Option<u32>,
}

/// Reads the live 1x `GPC`, `XBAR`, `SYS`, and `NVD` clock frequencies in kHz
/// on `GM10x` / `GM20x`. Unreadable registers, unlocked PLLs, or unsupported
/// sources yield `None` per domain without affecting the others.
pub fn live_core_clocks_khz(mut read: impl FnMut(u32) -> Option<u32>) -> MaxwellCoreClocks {
    let mut rd = |reg: u32| read(reg).filter(|&v| !is_bus_error(v));
    let Some(crystal_khz) = read_crystal_khz(&mut rd) else {
        return MaxwellCoreClocks::default();
    };
    let sppll0_khz = read_sppll_khz(&mut rd, crystal_khz, SPPLL0_CFG, SPPLL0_COEFF);
    let sppll1_khz = read_sppll_khz(&mut rd, crystal_khz, SPPLL1_CFG, SPPLL1_COEFF);
    MaxwellCoreClocks {
        gpc_khz: read_2x_domain_khz(&mut rd, crystal_khz, sppll0_khz, sppll1_khz, GPC2CLK),
        xbar_khz: read_2x_domain_khz(&mut rd, crystal_khz, sppll0_khz, sppll1_khz, XBAR2CLK),
        sys_khz: read_2x_domain_khz(&mut rd, crystal_khz, sppll0_khz, sppll1_khz, SYS2CLK),
        nvd_khz: read_onesrc_khz(
            &mut rd,
            crystal_khz,
            sppll0_khz,
            sppll1_khz,
            NVDCLK_SRC,
            NVDCLK_LDIV,
        ),
    }
}

fn read_crystal_khz(rd: &mut impl FnMut(u32) -> Option<u32>) -> Option<u32> {
    Some(match rd(CRYSTAL_STRAP)? & 0x0040_0040 {
        0x0000_0000 => 13_500,
        0x0000_0040 => 14_318,
        0x0040_0000 => 27_000,
        _ => 25_000,
    })
}

/// Reads an `SPPLL` (`0xe800`/`0xe804` or `0xe820`/`0xe824`) matching `_nv021066rm`:
/// `CFG` bit 0 enabled, bit 1 clear, bit 17 locked, `out = crystal_khz * N / M`.
fn read_sppll_khz(
    rd: &mut impl FnMut(u32) -> Option<u32>,
    crystal_khz: u32,
    cfg_reg: u32,
    coeff_reg: u32,
) -> Option<u32> {
    let cfg = rd(cfg_reg)?;
    if cfg & (PLL_CFG_ENABLE | PLL_CFG_LOCKED) != (PLL_CFG_ENABLE | PLL_CFG_LOCKED)
        || cfg & PLL_CFG_BYPASS != 0
    {
        return None;
    }
    let coeff = rd(coeff_reg)?;
    let m = u64::from(coeff & 0xff);
    let n = u64::from((coeff >> 8) & 0xff);
    if m == 0 || n == 0 {
        return None;
    }
    u32::try_from(u64::from(crystal_khz).checked_mul(n)? / m)
        .ok()
        .filter(|&khz| khz != 0)
}

/// Evaluates a OneSrc mux + LDIV pair matching `_nv021062rm` (`CLOCK_MUX_TABLE`)
/// and `_nv021061rm` (`out = input * 2 / ((field & 0x3f) + 2)`).
fn read_onesrc_khz(
    rd: &mut impl FnMut(u32) -> Option<u32>,
    crystal_khz: u32,
    sppll0_khz: Option<u32>,
    sppll1_khz: Option<u32>,
    src_reg: u32,
    ldiv_reg: u32,
) -> Option<u32> {
    let word = rd(src_reg)?;
    let input = CLOCK_MUX_TABLE
        .iter()
        .position(|&(mask, value)| word & mask == value)?;
    let (input_khz, byte_shift) = match input {
        MUX_INPUT_XTAL => return Some(crystal_khz),
        MUX_INPUT_XTAL4X => return crystal_khz.checked_mul(4),
        MUX_INPUT_SPPLL0 => (sppll0_khz?, 0u32),
        MUX_INPUT_SPPLL1 => (sppll1_khz?, 8u32),
        _ => return None,
    };
    let ldiv = rd(ldiv_reg)?;
    let steps = u64::from(((ldiv >> byte_shift) & 0x3f) + 2);
    let khz = u32::try_from(u64::from(input_khz).checked_mul(2)? / steps)
        .ok()
        .filter(|&khz| khz != 0)?;
    // Discard the sample if the mux changed between reads.
    (rd(src_reg)? == word).then_some(khz)
}

/// Reads a 2x domain (`GPC2CLK`, `XBAR2CLK`, `SYS2CLK`) and returns the 1x clock in kHz.
fn read_2x_domain_khz(
    rd: &mut impl FnMut(u32) -> Option<u32>,
    crystal_khz: u32,
    sppll0_khz: Option<u32>,
    sppll1_khz: Option<u32>,
    dom: TwoXDomainRegs,
) -> Option<u32> {
    let sel_vco = rd(SEL_VCO)?;
    let use_vco = (sel_vco & dom.sel_vco_bit) != 0;
    let out_2x_khz = if !use_vco {
        read_onesrc_khz(
            rd,
            crystal_khz,
            sppll0_khz,
            sppll1_khz,
            dom.alt_src,
            dom.alt_ldiv,
        )?
    } else {
        let ref_khz = read_onesrc_khz(
            rd,
            crystal_khz,
            sppll0_khz,
            sppll1_khz,
            dom.ref_src,
            dom.ref_ldiv,
        )?;
        let cfg = rd(dom.pll_cfg)?;
        if cfg & (PLL_CFG_ENABLE | PLL_CFG_LOCKED) != (PLL_CFG_ENABLE | PLL_CFG_LOCKED)
            || cfg & PLL_CFG_BYPASS != 0
        {
            return None;
        }
        let coeff = rd(dom.pll_coeff)?;
        let m = u64::from(coeff & 0xff);
        let n = i32::from(((coeff >> 8) & 0xff) as u8);
        let pl = u64::from((coeff >> 16) & 0x3f);
        if m == 0 || n == 0 || pl == 0 {
            return None;
        }
        let sdm_din = match dom.sdm {
            PllSdmRegs::GpcNaPll { cfg2, dvfs1 } => {
                if (rd(dvfs1)? & GPCPLL_DVFS1_EN_SDM) != 0 {
                    // `_nv021016rm` `0x23bd1f`: committed signed 8-bit SDM in `0x13700c[7:0] << 8`.
                    Some(i32::from((rd(cfg2)? & 0xff) as i8) << 8)
                } else {
                    None
                }
            }
            PllSdmRegs::SdmVco { cfg2, ssd0 } => {
                if (rd(cfg2)? & PLL_CFG2_EN_SDM) != 0 {
                    Some(i32::from((rd(ssd0)? >> 16) as i16))
                } else {
                    None
                }
            }
        };
        let vco_khz = if let Some(sdm_din) = sdm_din {
            if !(-4096..=4096).contains(&sdm_din) {
                return None;
            }
            let num = n * FRACTION_SCALE + sdm_din + FRACTION_SCALE / 2;
            if num <= 0 {
                return None;
            }
            u64::from(ref_khz).checked_mul(num as u64)? / (m * FRACTION_SCALE as u64)
        } else {
            u64::from(ref_khz).checked_mul(n as u64)? / m
        };
        u32::try_from(vco_khz / pl).ok().filter(|&khz| khz != 0)?
    };
    let khz = out_2x_khz / 2;
    if khz == 0 {
        return None;
    }
    ((rd(SEL_VCO)? & dom.sel_vco_bit != 0) == use_vco).then_some(khz)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Physical MSI GeForce GTX 980 Ti (GM200, 10de:17c8 / 1462:3232, VBIOS 84.00.36.00.07)
    /// idle P8 BAR0 register snapshot: all 2x domains on SPPLL0 (1620 MHz) / 2 = 810 MHz (405 MHz 1x),
    /// NVDCLK on SPPLL0 / 2.5 = 648 MHz.
    const GM200_980TI_IDLE_P8: [(u32, u32); 14] = [
        (CRYSTAL_STRAP, 0x8040_008a),
        (SEL_VCO, 0x0000_0000),
        (SPPLL0_CFG, 0x0103_0005),
        (SPPLL0_COEFF, 0x0506_3c01),
        (SPPLL1_CFG, 0x0103_0005),
        (SPPLL1_COEFF, 0x0506_3c01),
        (GPC2CLK.alt_src, 0x0000_0003),
        (GPC2CLK.alt_ldiv, 0x8710_0002),
        (XBAR2CLK.alt_src, 0x0000_0003),
        (XBAR2CLK.alt_ldiv, 0x8710_0002),
        (SYS2CLK.alt_src, 0x0000_0003),
        (SYS2CLK.alt_ldiv, 0x8710_0002),
        (NVDCLK_SRC, 0x2000_0003),
        (NVDCLK_LDIV, 0x8710_0003),
    ];

    fn lookup(table: &[(u32, u32)], reg: u32) -> Option<u32> {
        table.iter().find(|&&(r, _)| r == reg).map(|&(_, v)| v)
    }

    #[test]
    fn reads_physical_gm200_980ti_idle_p8_clocks() {
        let clocks = live_core_clocks_khz(|reg| lookup(&GM200_980TI_IDLE_P8, reg));
        assert_eq!(
            clocks,
            MaxwellCoreClocks {
                gpc_khz: Some(405_000),
                xbar_khz: Some(405_000),
                sys_khz: Some(405_000),
                nvd_khz: Some(648_000),
            }
        );
    }

    #[test]
    fn reads_vco_pll_and_sdm_boost_path() {
        // GPC2CLK on GPCPLL: ref = SPPLL0 (1620 MHz) / 4 (ldiv=6) = 405 MHz;
        // M = 6, N = 35, PL = 1, SDM disabled -> 405 * 35 / 6 = 2362.5 MHz 2x -> 1181.25 MHz 1x.
        // XBAR2CLK on XBARPLL with SDM enabled (+2048 -> +0.25 + 0.5 = +0.75):
        // ref = 405 MHz, M = 6, N = 30, PL = 1 -> 405 * 30.75 / 6 = 2075.625 MHz 2x -> 1037.812 MHz 1x.
        // SYS2CLK on SPPLL1 (1620 MHz) via byte-1 LDIV=0x04 (div 3.0) -> 540 MHz 2x -> 270 MHz 1x.
        // NVDCLK on XTAL4X (108 MHz).
        let regs = [
            (CRYSTAL_STRAP, 0x8040_008a),
            (SEL_VCO, GPC2CLK.sel_vco_bit | XBAR2CLK.sel_vco_bit),
            (SPPLL0_CFG, 0x0103_0005),
            (SPPLL0_COEFF, 0x0506_3c01),
            (SPPLL1_CFG, 0x0103_0005),
            (SPPLL1_COEFF, 0x0506_3c01),
            (GPC2CLK.ref_src, 0x0000_0003),
            (GPC2CLK.ref_ldiv, 0x8710_0606),
            (GPC2CLK.pll_cfg, 0x0003_0005),
            (GPC2CLK.pll_coeff, 0x0001_2306),
            (0x13_700c, 0x0200_0000),
            (0x13_7014, 0x0000_0000),
            (XBAR2CLK.ref_src, 0x0000_0003),
            (XBAR2CLK.ref_ldiv, 0x8710_0606),
            (XBAR2CLK.pll_cfg, 0x0003_0005),
            (XBAR2CLK.pll_coeff, 0x0001_1e06),
            (0x13_704c, PLL_CFG2_EN_SDM),
            (0x13_7050, 0x0800_0000),
            (SYS2CLK.alt_src, 0x0000_0103),
            (SYS2CLK.alt_ldiv, 0x8710_0402),
            (NVDCLK_SRC, 0x0003_0000),
            (NVDCLK_LDIV, 0x8710_0000),
        ];
        let clocks = live_core_clocks_khz(|reg| lookup(&regs, reg));
        assert_eq!(clocks.gpc_khz, Some(1_181_250));
        assert_eq!(clocks.xbar_khz, Some(1_037_812));
        assert_eq!(clocks.sys_khz, Some(270_000));
        assert_eq!(clocks.nvd_khz, Some(108_000));
    }

    #[test]
    fn reads_gm107_p0_boost_gpcpll_sdm_state() {
        // Matches `gm107_p0_boost` stock replay (`0x137004 = 0x12408`, `0x13700c = 0x0200_0808`,
        // `0x137014 = 0xe600_1e00` with `EN_SDM` bit 29 set and committed SDM byte `0x08` -> +2048).
        // With SPPLL0 = 1620 MHz / 4 = 405 MHz, M=8, N=36, P=1, SDM=+2048 -> N_eff = 36.75 ->
        // 405_000 * 36.75 / 8 = 1_860_468 kHz (2x) -> 930_234 kHz (1x).
        let regs = [
            (CRYSTAL_STRAP, 0x8040_008a),
            (SEL_VCO, GPC2CLK.sel_vco_bit),
            (SPPLL0_CFG, 0x0103_0005),
            (SPPLL0_COEFF, 0x0506_3c01),
            (GPC2CLK.ref_src, 0x0000_0003),
            (GPC2CLK.ref_ldiv, 0x8710_0606),
            (GPC2CLK.pll_cfg, 0x0003_0025),
            (GPC2CLK.pll_coeff, 0x0001_2408),
            (0x13_700c, 0x0200_0808),
            (0x13_7014, 0xe600_1e00),
        ];
        let clocks = live_core_clocks_khz(|reg| lookup(&regs, reg));
        assert_eq!(clocks.gpc_khz, Some(930_234));

        // EVGA GTX 750 Ti (GM107, 10de:1380) stock 580.178.04 State B with negative signed SDM
        // (`0x137004 = 0x12908`, `0x13700c = 0x0200_f4f4`, `0x137014 = 0xe600_1e00`, `0x137100 = 5`):
        // M=8, N=41, P=1, SDM=-12<<8=-3072 -> N_eff = 41 + 0.5 - 0.375 = 41.125 ->
        // 405_000 * 41.125 / 8 = 2_081_953 kHz (2x) -> 1_040_976 kHz (1x) base PLL+SDM frequency
        // prior to dynamic NAPLL DFS droop compensation.
        let state_b = [
            (CRYSTAL_STRAP, 0x8040_009a),
            (SEL_VCO, 0x0000_0005),
            (SPPLL0_CFG, 0x0103_0005),
            (SPPLL0_COEFF, 0x0506_3c01),
            (GPC2CLK.ref_src, 0x0000_0003),
            (GPC2CLK.ref_ldiv, 0x8710_0606),
            (GPC2CLK.pll_cfg, 0x0003_0025),
            (GPC2CLK.pll_coeff, 0x0001_2908),
            (0x13_700c, 0x0200_f4f4),
            (0x13_7014, 0xe600_1e00),
        ];
        assert_eq!(
            live_core_clocks_khz(|reg| lookup(&state_b, reg)).gpc_khz,
            Some(1_040_976)
        );
    }

    #[test]
    fn rejects_pri_errors_unlocked_pll_and_mid_read_switch() {
        let mut sel_reads = 0usize;
        let clocks = live_core_clocks_khz(|reg| {
            if reg == SEL_VCO {
                sel_reads += 1;
                // Flip GPC VCO bit on the confirmation read so GPC is discarded.
                return Some(if sel_reads == 2 { 1 } else { 0 });
            }
            if reg == XBAR2CLK.alt_ldiv {
                return Some(0xbadf_5000);
            }
            lookup(&GM200_980TI_IDLE_P8, reg)
        });
        assert_eq!(clocks.gpc_khz, None);
        assert_eq!(clocks.xbar_khz, None);
        assert_eq!(clocks.sys_khz, Some(405_000));
        assert_eq!(clocks.nvd_khz, Some(648_000));
    }
}
