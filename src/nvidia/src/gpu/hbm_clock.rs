//! Live GV100 (Tesla V100) HBM2 memory-clock unlocker.
//!
//! Raises GV100 HBM2 memory clock from NVIDIA's driver-locked 877.5 MHz (`NDIV = 65`)
//! to 1053.0 MHz (`NDIV = 78`, +20% bandwidth, default) or 1080.0 MHz (`NDIV = 80`, +23%)
//! via a single write to the write-only multicast HBM PLL coefficient register `0x98BC98`,
//! with full `PMC_BOOT_0` canary, PRI-ring read-guard, lock polling on every FBPA partition
//! the FBIO floorsweep fuse leaves enabled (16 on a Tesla V100, 12 on a three-stack
//! CMP 100-210), readback verification, and automatic rollback on failure.
//!
//! Hardware register map & safety invariants derived from `FBR-RAM-Downloader` (`v100-unlock`, MIT).
use crate::gpu::registers::RegisterIo;

/// `NV_PMC_BOOT_0` chip-ID canary register (`0x000000`).
pub const PMC_BOOT_0: u32 = 0x0000_0000;
/// Expected `NV_PMC_BOOT_0` value on GV100 (`Tesla V100`).
pub const BOOT0_GV100: u32 = 0x1400_00a1;

/// Write-only multicast HBM PLL coefficient register (`0x98BC98`): one write updates all
/// 16 FBPA memory partitions simultaneously. NEVER read `0x988000..0x98C000` (hangs PRI ring).
pub const HBMPLL_COEFF_MC: u32 = 0x0098_bc98;
pub const NO_READ_START: u32 = 0x0098_8000;
pub const NO_READ_END: u32 = 0x0098_c000;

/// 16 FBPA memory partitions across 4 HBM2 stacks on GV100.
pub const FBPA_COUNT: usize = 16;

/// `NV_PTOP_SCAL_NUM_FBPAS` (`0x2243c`): FBPA partition count of the chip. The first read of
/// 580.178.04 `_nv030402rm` \[D\]; reads `0x10` on a Tesla V100 under the stock driver \[O\]
/// and on the #399 CMP 100-210 (reporter's read) \[O\].
pub const PTOP_SCAL_NUM_FBPAS: u32 = 0x0002_243c;
/// FBIO floorsweep fuse word: bit `i` set = FBPA partition `i` is fused off. 580.178.04 reads
/// it as OBJFUSE query `0xff000033` (`_nv029006rm`), which GV100 OBJFUSE+0x110 `_nv028950rm`
/// resolves to fuse word `0xc14`, shift 0, mask `0xffff` \[D\]; the fuse block is at `0x21000`.
/// Reads `0` on a Tesla V100 under the stock driver and `0xf` on the #399 CMP 100-210 \[O\].
pub const FUSE_OPT_FBIO: u32 = 0x0002_1c14;
/// Field mask `_nv028950rm` returns for the FBIO fuse word.
pub const FUSE_OPT_FBIO_MASK: u32 = 0xffff;
pub const FBPA_CFG_BASE: u32 = 0x0090_3c90;
pub const FBPA_COEFF_BASE: u32 = 0x0090_3c98;
pub const FBPA_STRIDE: u32 = 0x4000;
/// `PLL_LOCK` bit in `FBPA_CFG` (`bit 5`).
pub const CFG_PLL_LOCK: u32 = 1 << 5;

/// 8 HBM PLLs (each driving 2 partitions), each with a 36-bit free-running DRAM cycle counter.
pub const HBM_PLL_COUNT: usize = 8;
pub const DRAM_COUNTER_BASE: u32 = 0x0013_0000;
pub const DRAM_COUNTER_STRIDE: u32 = 0x100;

/// Stock GV100 HBM PLL dividers (`MHz = 27.0 * NDIV / MDIV / PLDIV = 13.5 * NDIV`).
pub const STOCK_MDIV: u8 = 2;
pub const STOCK_PLDIV: u8 = 1;
/// Lowest stock NDIV (V100-FHHL: 810.0 MHz).
pub const MIN_STOCK_NDIV: u8 = 60;
/// Default daily target NDIV (`78` = 1053.0 MHz, +20% bandwidth over 877.5 MHz).
pub const DEFAULT_TARGET_NDIV: u8 = 78;
/// Sprint target NDIV (`80` = 1080.0 MHz, +23% bandwidth).
pub const SPRINT_TARGET_NDIV: u8 = 80;
/// Hard safety ceiling (`82` = 1107.0 MHz, V100S factory spec).
pub const MAX_SAFE_NDIV: u8 = 82;

const LOCK_POLL_US: u32 = 20;
const LOCK_TIMEOUT_POLLS: u32 = 25_000; // 500 ms

#[inline]
pub const fn fbpa_cfg(i: usize) -> u32 {
    FBPA_CFG_BASE + (i as u32) * FBPA_STRIDE
}

#[inline]
pub const fn fbpa_coeff(i: usize) -> u32 {
    FBPA_COEFF_BASE + (i as u32) * FBPA_STRIDE
}

#[inline]
pub const fn dram_counter_lo(j: usize) -> u32 {
    DRAM_COUNTER_BASE + (j as u32) * DRAM_COUNTER_STRIDE + 0x34
}

#[inline]
pub const fn dram_counter_hi(j: usize) -> u32 {
    DRAM_COUNTER_BASE + (j as u32) * DRAM_COUNTER_STRIDE + 0x38
}

pub use super::bar0_poll::is_pri_fault_word as is_bus_error;

#[inline]
pub const fn is_forbidden_read(off: u32) -> bool {
    off >= NO_READ_START && off < NO_READ_END
}

/// GV100 HBM PLL coefficient: `PLDIV` in `[21:16]`, `NDIV` in `[15:8]`, `MDIV` in `[7:0]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmCoeff(pub u32);

impl HbmCoeff {
    #[inline]
    pub const fn mdiv(self) -> u8 {
        self.0 as u8
    }

    #[inline]
    pub const fn ndiv(self) -> u8 {
        (self.0 >> 8) as u8
    }

    #[inline]
    pub const fn pldiv(self) -> u8 {
        ((self.0 >> 16) & 0x3f) as u8
    }

    #[inline]
    pub const fn with_ndiv(self, ndiv: u8) -> Self {
        Self((self.0 & !0xff00) | ((ndiv as u32) << 8))
    }

    /// Frequency in kHz (`27_000 * NDIV / (MDIV * PLDIV)`).
    #[inline]
    pub const fn khz(self) -> u32 {
        let m = if self.mdiv() == 0 {
            1
        } else {
            self.mdiv() as u32
        };
        let p = if self.pldiv() == 0 {
            1
        } else {
            self.pldiv() as u32
        };
        (27_000u32 * (self.ndiv() as u32)) / (m * p)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HbmUnlockStatus {
    /// Disabled (`target_ndiv == 0`) or non-GV100 silicon.
    Skipped,
    /// Card is already at or above `target_ndiv` (e.g. V100S at 1107 MHz).
    AlreadyAtOrAbove { current: HbmCoeff },
    /// Successfully raised HBM2 clock and verified lock + readback on every enabled partition.
    Unlocked {
        from: HbmCoeff,
        to: HbmCoeff,
        lock_us: u32,
    },
    /// Survey/lock/readback failed; card was left untouched or verified rolled back to `from`.
    FailedRolledBack,
    /// Lock/readback failed and rollback to `from` could not be verified.
    /// Callers must treat the live clock as unknown and retain `from` for teardown restore.
    FailedUnverified { from: HbmCoeff },
}

/// Which check of the GV100 HBM2 baseline survey refused the card (#399).
///
/// Discriminants are shared with `nv_rs_hbm_clock_outcome_log` in `gpu_owner.c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum HbmSurveyFaultKind {
    /// `PMC_BOOT_0` was unreadable or is not the GV100 chip ID.
    CanaryMismatch = 1,
    /// An FBPA PLL config register read failed or returned a PRI bus-error word.
    CfgUnreadable = 2,
    /// An FBPA PLL coefficient register read failed or returned a PRI bus-error word.
    CoeffUnreadable = 3,
    /// An FBPA PLL config register reads back without `PLL_LOCK`.
    PllUnlocked = 4,
    /// An FBPA PLL coefficient differs from the first enabled partition's.
    CoeffMismatch = 5,
    /// `NV_PTOP_SCAL_NUM_FBPAS` was unreadable, `0`, or above the [`FBPA_COUNT`] partitions
    /// this module has registers for; `value` is the raw word.
    FbpaCountUnusable = 6,
    /// The FBIO floorsweep fuse word was unreadable or leaves no partition enabled; `value`
    /// is the raw word.
    FbioFuseUnusable = 7,
}

/// First check that made [`survey_gv100_hbm_checked`] refuse the card, with the partition
/// index and the raw BAR0 word that failed it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmSurveyFault {
    pub kind: HbmSurveyFaultKind,
    /// FBPA partition index `0..FBPA_COUNT`; [`HbmSurveyFault::NO_FBPA`] for the canary and
    /// the enabled-partition mask.
    pub fbpa: u8,
    /// Raw word read from the register; `u32::MAX` when the read itself failed.
    pub value: u32,
}

impl HbmSurveyFault {
    pub const NO_FBPA: u8 = FBPA_COUNT as u8;
}

/// Guarded BAR0 read. `Err` carries the refused raw word (a PRI bus-error pattern), or
/// `u32::MAX` when the offset is in the no-read window or the read itself failed.
fn read_or_raw(io: &mut impl RegisterIo, off: u32) -> Result<u32, u32> {
    if is_forbidden_read(off) {
        return Err(u32::MAX);
    }
    match io.read32(off) {
        Ok(v) if is_bus_error(v) => Err(v),
        Ok(v) => Ok(v),
        Err(_) => Err(u32::MAX),
    }
}

fn safe_read(io: &mut impl RegisterIo, off: u32) -> Option<u32> {
    read_or_raw(io, off).ok()
}

fn check_canary(io: &mut impl RegisterIo) -> bool {
    safe_read(io, PMC_BOOT_0) == Some(BOOT0_GV100)
}

fn canary_fault(io: &mut impl RegisterIo) -> Result<(), HbmSurveyFault> {
    let value = match read_or_raw(io, PMC_BOOT_0) {
        Ok(BOOT0_GV100) => return Ok(()),
        Ok(v) | Err(v) => v,
    };
    Err(HbmSurveyFault {
        kind: HbmSurveyFaultKind::CanaryMismatch,
        fbpa: HbmSurveyFault::NO_FBPA,
        value,
    })
}

/// Enabled-FBPA mask arithmetic of 580.178.04 `_nv030402rm` (GV100 GPU HAL slot +0x3a0) \[D\]:
/// the 32-bit complement of the FBIO fuse field, zero-extended to 64 bits, cut to the low
/// `num_fbpas` bits when `num_fbpas <= 64`, and `0` when the chip reports no FBPA.
pub const fn fbio_enabled_mask(num_fbpas: u32, fbio_fuse: u32) -> u64 {
    if num_fbpas == 0 {
        return 0;
    }
    let enabled = !(fbio_fuse & FUSE_OPT_FBIO_MASK) as u64;
    if num_fbpas <= 64 {
        enabled & (u64::MAX >> (64 - num_fbpas))
    } else {
        enabled
    }
}

/// Reads the mask of FBPA partitions the FBIO floorsweep fuse leaves enabled, the way
/// `_nv030402rm` does: `NV_PTOP_SCAL_NUM_FBPAS`, then the FBIO fuse word (#399).
///
/// `None` when either read fails, when no partition is enabled, or when the chip reports
/// more partitions than the [`FBPA_COUNT`] this module has registers for.
pub fn gv100_enabled_fbpa_mask(io: &mut impl RegisterIo) -> Option<u16> {
    gv100_enabled_fbpa_mask_checked(io).ok()
}

/// [`gv100_enabled_fbpa_mask`] with the reason for a refusal, as an [`HbmSurveyFault`].
fn gv100_enabled_fbpa_mask_checked(io: &mut impl RegisterIo) -> Result<u16, HbmSurveyFault> {
    let fault = |kind, value| HbmSurveyFault {
        kind,
        fbpa: HbmSurveyFault::NO_FBPA,
        value,
    };
    // Both words are read, in stock order, before either is judged.
    let num_fbpas = read_or_raw(io, PTOP_SCAL_NUM_FBPAS);
    let fbio_fuse = read_or_raw(io, FUSE_OPT_FBIO);
    let num_fbpas = match num_fbpas {
        Ok(n) if n != 0 && n as usize <= FBPA_COUNT => n,
        Ok(raw) | Err(raw) => return Err(fault(HbmSurveyFaultKind::FbpaCountUnusable, raw)),
    };
    let fbio_fuse = fbio_fuse.map_err(|raw| fault(HbmSurveyFaultKind::FbioFuseUnusable, raw))?;
    match fbio_enabled_mask(num_fbpas, fbio_fuse) {
        0 => Err(fault(HbmSurveyFaultKind::FbioFuseUnusable, fbio_fuse)),
        // num_fbpas <= FBPA_COUNT, so the mask fits in FBPA_COUNT bits.
        mask => Ok(mask as u16),
    }
}

#[inline]
const fn fbpa_enabled(mask: u16, i: usize) -> bool {
    (mask >> i) & 1 != 0
}

/// Surveys the GV100 FBPA partitions the FBIO floorsweep fuse leaves enabled; returns
/// `Some(coeff)` iff every one of them is locked, they agree on the same coefficient, and
/// `PMC_BOOT_0` passes the canary before and after. Fused-off partitions answer with a PRI
/// bus error and are not read.
pub fn survey_gv100_hbm(io: &mut impl RegisterIo) -> Option<HbmCoeff> {
    survey_gv100_hbm_checked(io).ok()
}

/// [`survey_gv100_hbm`] with the reason for a refusal: the same reads in the same order,
/// reporting the first check that failed instead of collapsing every failure to `None`.
pub fn survey_gv100_hbm_checked(io: &mut impl RegisterIo) -> Result<HbmCoeff, HbmSurveyFault> {
    survey_gv100_hbm_checked_with_mask(io).map(|(coeff, _)| coeff)
}

fn survey_gv100_hbm_checked_with_mask(
    io: &mut impl RegisterIo,
) -> Result<(HbmCoeff, u16), HbmSurveyFault> {
    canary_fault(io)?;
    let enabled = gv100_enabled_fbpa_mask_checked(io)?;
    let coeff = survey_gv100_hbm_for_mask(io, enabled)?;
    Ok((coeff, enabled))
}

/// Surveys the FBPA partitions named by a non-zero `enabled` mask after `canary_fault` has
/// already passed, finishing with the post-survey `PMC_BOOT_0` canary check.
fn survey_gv100_hbm_for_mask(
    io: &mut impl RegisterIo,
    enabled: u16,
) -> Result<HbmCoeff, HbmSurveyFault> {
    // The mask is non-zero; its lowest enabled partition is the reference coefficient.
    let reference = enabled.trailing_zeros() as usize;
    let mut first = 0u32;
    for i in 0..FBPA_COUNT {
        if !fbpa_enabled(enabled, i) {
            continue;
        }
        let fault = |kind, value| HbmSurveyFault {
            kind,
            fbpa: i as u8,
            value,
        };
        let cfg = read_or_raw(io, fbpa_cfg(i))
            .map_err(|raw| fault(HbmSurveyFaultKind::CfgUnreadable, raw))?;
        let coeff = read_or_raw(io, fbpa_coeff(i))
            .map_err(|raw| fault(HbmSurveyFaultKind::CoeffUnreadable, raw))?;
        if (cfg & CFG_PLL_LOCK) == 0 {
            return Err(fault(HbmSurveyFaultKind::PllUnlocked, cfg));
        }
        if i == reference {
            first = coeff;
        } else if coeff != first {
            return Err(fault(HbmSurveyFaultKind::CoeffMismatch, coeff));
        }
    }
    canary_fault(io)?;
    Ok(HbmCoeff(first))
}

fn survey_gv100_hbm_with_fallback(
    io: &mut impl RegisterIo,
    fallback_mask: Option<u16>,
) -> Result<HbmCoeff, HbmSurveyFault> {
    survey_gv100_hbm_checked_with_mask_fallback(io, fallback_mask).map(|(coeff, _)| coeff)
}

fn survey_gv100_hbm_checked_with_mask_fallback(
    io: &mut impl RegisterIo,
    fallback_mask: Option<u16>,
) -> Result<(HbmCoeff, u16), HbmSurveyFault> {
    canary_fault(io)?;
    let enabled = match gv100_enabled_fbpa_mask_checked(io) {
        Ok(mask) => mask,
        Err(fault) => match fallback_mask.filter(|&m| m != 0) {
            Some(cached) => cached,
            None => return Err(fault),
        },
    };
    let coeff = survey_gv100_hbm_for_mask(io, enabled)?;
    Ok((coeff, enabled))
}

/// Writes `coeff` and waits for every enabled partition to lock and read it back.
/// `Err(Some(fault))` means the `PMC_BOOT_0` canary or the enabled-partition mask refused the
/// card before the write, so `coeff` was never written; `Err(None)` means it failed at or
/// after the write.
fn program_coeff(
    io: &mut impl RegisterIo,
    coeff: HbmCoeff,
    delay_us: impl FnMut(u32),
) -> Result<u32, Option<HbmSurveyFault>> {
    program_coeff_with_fallback(io, coeff, None, delay_us)
}

enum ProgramCoeffErr {
    PreWriteBusy,
    Survey(HbmSurveyFault),
    WriteOrLock,
}

/// Like [`program_coeff`], but when `fallback_mask` is `Some(non_zero)` (rollback / teardown
/// restore of a previously surveyed card), a transient read failure on the static floorsweep
/// fuses falls back to the cached silicon mask rather than blocking the baseline restore.
/// The `PMC_BOOT_0` canary is still strictly enforced before any write, and `pre_write_ok`
/// runs immediately before `HBMPLL_COEFF_MC` (`0x98BC98`) is written.
fn program_coeff_guarded<R: RegisterIo>(
    io: &mut R,
    coeff: HbmCoeff,
    fallback_mask: Option<u16>,
    mut pre_write_ok: impl FnMut(&mut R) -> bool,
    mut delay_us: impl FnMut(u32),
) -> Result<u32, ProgramCoeffErr> {
    canary_fault(io).map_err(ProgramCoeffErr::Survey)?;
    // Resolved before the write: a card whose enabled partitions cannot be told is not written,
    // unless a rollback/restore already holds the silicon's verified floorsweep mask.
    let enabled = match gv100_enabled_fbpa_mask_checked(io) {
        Ok(mask) => mask,
        Err(fault) => match fallback_mask.filter(|&m| m != 0) {
            Some(cached) => cached,
            None => return Err(ProgramCoeffErr::Survey(fault)),
        },
    };
    if !pre_write_ok(io) {
        return Err(ProgramCoeffErr::PreWriteBusy);
    }
    io.write32(HBMPLL_COEFF_MC, coeff.0)
        .map_err(|_| ProgramCoeffErr::WriteOrLock)?;
    // Post-write PRI probe on the first enabled partition; partition 0 may be fused off (#399).
    safe_read(io, fbpa_coeff(enabled.trailing_zeros() as usize))
        .ok_or(ProgramCoeffErr::WriteOrLock)?;
    if !check_canary(io) {
        return Err(ProgramCoeffErr::WriteOrLock);
    }
    let mut elapsed_us = 0u32;
    for _ in 0..LOCK_TIMEOUT_POLLS {
        let mut all_locked = true;
        for i in 0..FBPA_COUNT {
            if !fbpa_enabled(enabled, i) {
                continue;
            }
            match safe_read(io, fbpa_cfg(i)) {
                Some(cfg) if (cfg & CFG_PLL_LOCK) != 0 => {}
                _ => {
                    all_locked = false;
                    break;
                }
            }
        }
        if all_locked {
            return match survey_gv100_hbm_with_fallback(io, fallback_mask) {
                Ok(confirmed) if confirmed == coeff => Ok(elapsed_us),
                _ => Err(ProgramCoeffErr::WriteOrLock),
            };
        }
        delay_us(LOCK_POLL_US);
        elapsed_us = elapsed_us.saturating_add(LOCK_POLL_US);
    }
    Err(ProgramCoeffErr::WriteOrLock)
}

fn program_coeff_with_fallback(
    io: &mut impl RegisterIo,
    coeff: HbmCoeff,
    fallback_mask: Option<u16>,
    delay_us: impl FnMut(u32),
) -> Result<u32, Option<HbmSurveyFault>> {
    program_coeff_guarded(io, coeff, fallback_mask, |_| true, delay_us).map_err(|err| match err {
        ProgramCoeffErr::Survey(f) => Some(f),
        ProgramCoeffErr::PreWriteBusy | ProgramCoeffErr::WriteOrLock => None,
    })
}

/// Attempts to raise a GV100 card's HBM2 clock to `target_ndiv` (default `78` = 1053 MHz).
///
/// - Returns `Skipped` if `target_ndiv == 0` or the card is not a GV100.
/// - Clamps `target_ndiv` to `MAX_SAFE_NDIV` (`82` = 1107 MHz).
/// - Never lowers a card already at or above `target_ndiv`.
/// - Automatically rolls back to `from` if lock or readback fails.
pub fn unlock_gv100_hbm(
    io: &mut impl RegisterIo,
    target_ndiv: u8,
    delay_us: impl FnMut(u32),
) -> HbmUnlockStatus {
    unlock_gv100_hbm_noted(io, target_ndiv, delay_us).0
}

/// [`unlock_gv100_hbm`] plus the read that stopped it before the target write, when one did:
/// with `Skipped` the failed `PMC_BOOT_0` canary, with `FailedRolledBack` the refused survey
/// or the `PMC_BOOT_0` canary just before the target write (the rollback then ran and was
/// verified). `None` beside `FailedRolledBack` means the target was written and the rollback
/// verified.
/// Same register accesses in the same order as before; the fault is taken from them.
fn unlock_gv100_hbm_noted(
    io: &mut impl RegisterIo,
    target_ndiv: u8,
    mut delay_us: impl FnMut(u32),
) -> (HbmUnlockStatus, Option<HbmSurveyFault>) {
    if target_ndiv == 0 {
        return (HbmUnlockStatus::Skipped, None);
    }
    if let Err(fault) = canary_fault(io) {
        return (HbmUnlockStatus::Skipped, Some(fault));
    }
    let target = target_ndiv.min(MAX_SAFE_NDIV);
    let (from, enabled) = match survey_gv100_hbm_checked_with_mask(io) {
        Ok(surveyed) => surveyed,
        Err(fault) => return (HbmUnlockStatus::FailedRolledBack, Some(fault)),
    };
    if from.mdiv() != STOCK_MDIV
        || from.pldiv() != STOCK_PLDIV
        || from.ndiv() < MIN_STOCK_NDIV
        || from.ndiv() > MAX_SAFE_NDIV
    {
        return (HbmUnlockStatus::Skipped, None);
    }
    if from.ndiv() >= target {
        return (HbmUnlockStatus::AlreadyAtOrAbove { current: from }, None);
    }
    let to = from.with_ndiv(target);
    match program_coeff(io, to, &mut delay_us) {
        Ok(lock_us) => (HbmUnlockStatus::Unlocked { from, to, lock_us }, None),
        // Fresh-mask refusal before the target write: nothing was written to HBMPLL_COEFF_MC,
        // so skip rollback instead of issuing an unnecessary write that could fail.
        Err(Some(refused))
            if matches!(
                refused.kind,
                HbmSurveyFaultKind::FbpaCountUnusable | HbmSurveyFaultKind::FbioFuseUnusable
            ) =>
        {
            (HbmUnlockStatus::FailedRolledBack, Some(refused))
        }
        // The rollback runs otherwise; a canary refusal before the target write is kept so
        // a verified rollback of a target that was never written is not logged as one.
        Err(refused) => match program_coeff_with_fallback(io, from, Some(enabled), &mut delay_us) {
            Ok(_) => (HbmUnlockStatus::FailedRolledBack, refused),
            Err(_) => (HbmUnlockStatus::FailedUnverified { from }, refused),
        },
    }
}

/// Restores a GV100 card's HBM2 clock back to `original` on driver teardown.
pub fn restore_gv100_hbm(
    io: &mut impl RegisterIo,
    original: HbmCoeff,
    delay_us: impl FnMut(u32),
) -> bool {
    program_coeff(io, original, delay_us).is_ok()
}

/// Programs GV100 HBM2 PLL to `target_ndiv` in `[MIN_STOCK_NDIV, MAX_SAFE_NDIV]`
/// (supporting both upward unlock and downward stability backoff / live sysfs step-down).
pub fn set_gv100_hbm_ndiv(
    io: &mut impl RegisterIo,
    target_ndiv: u8,
    delay_us: impl FnMut(u32),
) -> HbmUnlockStatus {
    set_gv100_hbm_ndiv_noted(io, target_ndiv, delay_us).0
}

/// [`set_gv100_hbm_ndiv`] plus the survey or `PMC_BOOT_0` canary fault that stopped it
/// before the target write; `None` beside `FailedRolledBack` means the target was written and
/// the rollback verified.
fn set_gv100_hbm_ndiv_noted(
    io: &mut impl RegisterIo,
    target_ndiv: u8,
    delay_us: impl FnMut(u32),
) -> (HbmUnlockStatus, Option<HbmSurveyFault>) {
    set_gv100_hbm_ndiv_noted_with_fallback(io, target_ndiv, None, delay_us)
}

/// Phase of a guarded live `HBMPLL_COEFF_MC` write.
///
/// Both phases require strict GPU quiescence (`NV_PGRAPH_STATUS == 0`, zero raw GR/FB busy
/// cycles, no RMAPI activity). Callers may additionally gate [`HbmWritePhase::Target`] on
/// unchanged operator policy and instability epoch so a stale raise never commits after a
/// concurrent sysfs replacement or memory fault, while allowing [`HbmWritePhase::Rollback`]
/// to restore the known-good previous coefficient whenever the GPU is quiescent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HbmWritePhase {
    Target,
    Rollback,
}

/// Like [`set_gv100_hbm_ndiv_noted_with_fallback`], returning `None` if `pre_write_ok`
/// rejects the target write immediately before `HBMPLL_COEFF_MC` (`0x98BC98`) is touched.
/// The third tuple element is `Some(from)` when a failed target write could not roll back
/// immediately because live GPU traffic arrived during the lock poll, allowing the caller
/// to retry verified rollback on the next quiescent tick.
fn set_gv100_hbm_ndiv_guarded<R: RegisterIo>(
    io: &mut R,
    target_ndiv: u8,
    fallback_mask: Option<u16>,
    mut pre_write_ok: impl FnMut(&mut R, HbmWritePhase) -> bool,
    mut delay_us: impl FnMut(u32),
) -> Option<(HbmUnlockStatus, Option<HbmSurveyFault>, Option<HbmCoeff>)> {
    if target_ndiv == 0 {
        return Some((HbmUnlockStatus::Skipped, None, None));
    }
    let target = target_ndiv.clamp(MIN_STOCK_NDIV, MAX_SAFE_NDIV);
    let (from, enabled) = match survey_gv100_hbm_checked_with_mask_fallback(io, fallback_mask) {
        Ok(surveyed) => surveyed,
        Err(fault) => return Some((HbmUnlockStatus::FailedRolledBack, Some(fault), None)),
    };
    if from.mdiv() != STOCK_MDIV
        || from.pldiv() != STOCK_PLDIV
        || from.ndiv() < MIN_STOCK_NDIV
        || from.ndiv() > MAX_SAFE_NDIV
    {
        return Some((HbmUnlockStatus::Skipped, None, None));
    }
    if from.ndiv() == target {
        return Some((
            HbmUnlockStatus::AlreadyAtOrAbove { current: from },
            None,
            None,
        ));
    }
    let to = from.with_ndiv(target);
    let write_fallback = fallback_mask.map(|_| enabled);
    match program_coeff_guarded(
        io,
        to,
        write_fallback,
        |io| pre_write_ok(io, HbmWritePhase::Target),
        &mut delay_us,
    ) {
        Ok(lock_us) => Some((HbmUnlockStatus::Unlocked { from, to, lock_us }, None, None)),
        Err(ProgramCoeffErr::PreWriteBusy) => None,
        // Pre-write canary or floorsweep-mask refusal before the target write: nothing was
        // written to `HBMPLL_COEFF_MC`, so skip the unnecessary rollback and preserve the
        // existing refusal information without risking an unverified rollback write.
        Err(ProgramCoeffErr::Survey(refused)) => {
            Some((HbmUnlockStatus::FailedRolledBack, Some(refused), None))
        }
        // Keep the rollback write under the quiescence gate so a lock/readback failure
        // never writes `HBMPLL_COEFF_MC` into live traffic; if activity arrived during the
        // lock poll or rollback fails to lock/verify, report `FailedUnverified` AND return
        // `Some(from)` so the deferred controller retries verified rollback on the next
        // strictly quiescent tick.
        Err(ProgramCoeffErr::WriteOrLock) => {
            match program_coeff_guarded(
                io,
                from,
                Some(enabled),
                |io| pre_write_ok(io, HbmWritePhase::Rollback),
                &mut delay_us,
            ) {
                // Return `Some(from)` alongside `FailedRolledBack` so `step_to_guarded` can
                // queue the exact pre-step coefficient (not `self.baseline`) if the follow-up
                // session survey fails and transitions to `ClockUnknown`.
                Ok(_) => Some((HbmUnlockStatus::FailedRolledBack, None, Some(from))),
                Err(_) => Some((HbmUnlockStatus::FailedUnverified { from }, None, Some(from))),
            }
        }
    }
}

/// Like [`set_gv100_hbm_ndiv_noted`], but when `fallback_mask` is `Some(non_zero)` (used for
/// downward safety steps — live ECC backoff or sysfs return to baseline — on an already
/// surveyed card), a transient read failure on the static floorsweep fuses falls back to the
/// cached silicon mask so the card is never stranded at an elevated clock.
fn set_gv100_hbm_ndiv_noted_with_fallback(
    io: &mut impl RegisterIo,
    target_ndiv: u8,
    fallback_mask: Option<u16>,
    delay_us: impl FnMut(u32),
) -> (HbmUnlockStatus, Option<HbmSurveyFault>) {
    set_gv100_hbm_ndiv_guarded(io, target_ndiv, fallback_mask, |_, _| true, delay_us)
        .map_or((HbmUnlockStatus::Skipped, None), |(st, fault, _)| {
            (st, fault)
        })
}

/// Stock GV100 Tesla V100 HBM2 NDIV (`65` = 877.5 MHz at 27 MHz XTAL / 2).
pub const STOCK_V100_NDIV: u8 = 65;

/// Deterministic GV100 HBM2 stability backoff ladder (NDIV -> MHz at 27 MHz XTAL / 2):
/// `82` (1107.0 MHz) -> `78` (1053.0 MHz) -> `74` (999.0 MHz) -> `70` (945.0 MHz)
/// -> `67` (904.5 MHz) -> `65` (877.5 MHz stock).
pub const HBM_BACKOFF_LADDER: [u8; 6] = [82, 78, 74, 70, 67, STOCK_V100_NDIV];

/// Returns the next lower stability rung strictly below `current_ndiv`, or `None` if already
/// at or below stock (`65` = 877.5 MHz).
#[inline]
pub const fn next_lower_hbm_ndiv(current_ndiv: u8) -> Option<u8> {
    let mut i = 0usize;
    while i < HBM_BACKOFF_LADDER.len() {
        let rung = HBM_BACKOFF_LADDER[i];
        if rung < current_ndiv {
            return Some(rung);
        }
        i += 1;
    }
    None
}

/// Memory-subsystem trigger reason for adaptive HBM2 stability backoff (#260).
///
/// Bitmask values are shared with `nv_rs_hbm_clock_backoff_log` in `gpu_owner.c` so each
/// de-rate logs the exact hardware signal(s) that caused it at `pr_warn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum HbmBackoffReason {
    /// New FBPA DRAM single-bit ECC error (SEC counter incremented).
    EccSbe = 1 << 0,
    /// New FBPA DRAM double-bit ECC error (DED counter incremented).
    EccDbe = 1 << 1,
    /// Hardware CE VRAM scrub timed out waiting for completion semaphore.
    CeTimeout = 1 << 2,
    /// Live RC recovery for a DRAM/ECC Xid (48, 63, 64, 94, 95).
    EccPoisonXid = 1 << 3,
}

impl HbmBackoffReason {
    #[inline]
    pub const fn bit(self) -> u32 {
        self as u32
    }
}

/// Returns `true` only for NVIDIA Xid codes indicating genuine DRAM/ECC memory errors
/// (Xid 48 DBE, Xid 63/64 ECC page retirement, Xid 94/95 contained/uncontained ECC poison).
/// Non-ECC software/MMU/channel faults (e.g., Xid 31 MMU fault, Xid 13 GR exception) must
/// not trigger HBM2 clock de-rating (#260).
#[inline]
pub const fn is_hbm_ecc_xid(xid_code: u32) -> bool {
    matches!(xid_code, 48 | 63 | 64 | 94 | 95)
}

/// Adaptive HBM2 stability backoff controller: starts at the requested NDIV and
/// automatically steps down on genuine memory-subsystem instability (FBPA ECC SBE/DBE,
/// ECC poison Xids, or CE scrub timeout) until stable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmAutoBackoff {
    pub user_ndiv: u8,
    pub active_ndiv: u8,
    pub ceiling_ndiv: u8,
    pub backoff_count: u32,
}

impl HbmAutoBackoff {
    pub const fn new(initial_ndiv: u8) -> Self {
        Self {
            user_ndiv: initial_ndiv,
            active_ndiv: initial_ndiv,
            ceiling_ndiv: MAX_SAFE_NDIV,
            backoff_count: 0,
        }
    }

    /// Called when an uncorrectable FBPA DRAM double-bit error (DBE) occurs at an unlocked
    /// clock (#1538): immediately disqualifies unlocked HBM2 clocks for the remainder of the
    /// session by stepping straight back to the stock baseline NDIV and locking `ceiling_ndiv`
    /// there so passive polling cannot re-raise it.
    pub fn on_dbe_disqualify(&mut self, baseline_ndiv: u8) -> Option<u8> {
        let floor = if baseline_ndiv != 0 {
            baseline_ndiv.min(STOCK_V100_NDIV)
        } else {
            STOCK_V100_NDIV
        };
        if self.active_ndiv <= floor {
            self.ceiling_ndiv = self.ceiling_ndiv.min(floor);
            return None;
        }
        self.active_ndiv = floor;
        self.ceiling_ndiv = floor;
        self.backoff_count = self.backoff_count.saturating_add(1);
        Some(floor)
    }

    /// Called when a memory-subsystem instability signal (CE scrub timeout, FBPA ECC
    /// SBE/DBE, or ECC poison Xid) occurs.
    /// Returns `Some(new_ndiv)` when HBM2 should be stepped down to the next lower rung.
    pub fn on_instability(&mut self) -> Option<u8> {
        if self.active_ndiv <= STOCK_V100_NDIV {
            return None;
        }
        let next = next_lower_hbm_ndiv(self.active_ndiv)?;
        self.active_ndiv = next;
        self.ceiling_ndiv = next;
        self.backoff_count = self.backoff_count.saturating_add(1);
        Some(next)
    }

    /// Polls `v100_hbm_ndiv` when no explicit sysfs write event was observed.
    /// Returns `Some(target)` only when the value differs from the last applied `user_ndiv`
    /// so automatic backoffs are preserved across polling ticks.
    pub fn on_user_request(&mut self, requested_ndiv: u8) -> Option<u8> {
        if requested_ndiv == self.user_ndiv {
            return None;
        }
        self.on_user_write(requested_ndiv)
    }

    /// Called on an explicit sysfs write to `v100_hbm_ndiv` / `v100_hbm_ndiv_map` (#260).
    /// Unlike value-polling [`Self::on_user_request`], re-writing the *same* `requested_ndiv`
    /// after an adaptive backoff re-applies `target` and restores `ceiling_ndiv` whenever
    /// `target != active_ndiv`.
    pub fn on_user_write(&mut self, requested_ndiv: u8) -> Option<u8> {
        self.user_ndiv = requested_ndiv;
        let target = if requested_ndiv == 0 {
            STOCK_V100_NDIV
        } else {
            requested_ndiv.clamp(MIN_STOCK_NDIV, MAX_SAFE_NDIV)
        };
        self.ceiling_ndiv = target;
        if target != self.active_ndiv {
            self.active_ndiv = target;
            Some(target)
        } else {
            None
        }
    }
}

/// GV100 FBPA ECC register offsets (16 partitions at `0x0090_0000 + i * 0x4000`,
/// 2 subpartitions per partition at `+4 * s`, matching 580.178.04 `dev_fbpa.h` and
/// physical Tesla V100 BAR0 readback):
/// - `+0x0478 + 4*s`: `NV_PFB_FBPA_ECC_STATUS`
/// - `+0x0480 + 4*s`: `NV_PFB_FBPA_ECC_SEC_COUNT`
/// - `+0x0488 + 4*s`: `NV_PFB_FBPA_ECC_DED_COUNT`
pub const FBPA_ECC_BASE: u32 = 0x0090_0000;
pub const FBPA_ECC_STRIDE: u32 = 0x0000_4000;
pub const FBPA_ECC_SUBPARTITIONS: u32 = 2;
pub const FBPA_ECC_SUBP_STRIDE: u32 = 4;
pub const FBPA_ECC_STATUS_OFF: u32 = 0x0478;
pub const FBPA_ECC_SEC_COUNT_OFF: u32 = 0x0480;
pub const FBPA_ECC_DED_COUNT_OFF: u32 = 0x0488;

/// Live snapshot of GV100 BAR0 FBPA DRAM ECC counters across all 16 partitions.
/// GV100 FBPA hardware ECC counters are 16-bit saturating (`& 0xffff`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FbpaEccSnapshot {
    pub total_sbe: u64,
    pub total_dbe: u64,
    pub per_fbpa_sbe: [u16; FBPA_COUNT],
    pub per_fbpa_dbe: [u16; FBPA_COUNT],
    pub valid_partitions: u32,
}

impl FbpaEccSnapshot {
    pub const fn zero() -> Self {
        Self {
            total_sbe: 0,
            total_dbe: 0,
            per_fbpa_sbe: [0; FBPA_COUNT],
            per_fbpa_dbe: [0; FBPA_COUNT],
            valid_partitions: 0,
        }
    }
}

#[inline]
fn is_valid_bar0_word(v: u32) -> bool {
    v != 0xffff_ffff && (v >> 20) != 0xbad
}

/// Polls all 16 GV100 FBPA ECC partitions across both subpartitions
/// (`0x900000 + i*0x4000 + {0x478, 0x480, 0x488} + 4*s`).
/// Floorswept or `0xbadf` partitions are skipped safely.
pub fn poll_gv100_fbpa_ecc(io: &mut impl RegisterIo) -> FbpaEccSnapshot {
    let mut snap = FbpaEccSnapshot {
        total_sbe: 0,
        total_dbe: 0,
        per_fbpa_sbe: [core::hint::black_box(0u16); FBPA_COUNT],
        per_fbpa_dbe: [core::hint::black_box(0u16); FBPA_COUNT],
        valid_partitions: 0,
    };
    for i in 0..FBPA_COUNT {
        let base = FBPA_ECC_BASE + (i as u32) * FBPA_ECC_STRIDE;
        let mut part_valid = false;
        let mut part_sbe = 0u16;
        let mut part_dbe = 0u16;
        for s in 0..FBPA_ECC_SUBPARTITIONS {
            let subp = s * FBPA_ECC_SUBP_STRIDE;
            let Ok(status) = io.read32(base + FBPA_ECC_STATUS_OFF + subp) else {
                continue;
            };
            if !is_valid_bar0_word(status) {
                continue;
            }
            let Ok(sec) = io.read32(base + FBPA_ECC_SEC_COUNT_OFF + subp) else {
                continue;
            };
            let Ok(ded) = io.read32(base + FBPA_ECC_DED_COUNT_OFF + subp) else {
                continue;
            };
            if !is_valid_bar0_word(sec) || !is_valid_bar0_word(ded) {
                continue;
            }
            part_valid = true;
            // Lower 16 bits hold the saturated subpartition error counter on GV100 FBPA.
            part_sbe = part_sbe.saturating_add((sec & 0xffff) as u16);
            part_dbe = part_dbe.saturating_add((ded & 0xffff) as u16);
        }
        if part_valid {
            snap.per_fbpa_sbe[i] = part_sbe;
            snap.per_fbpa_dbe[i] = part_dbe;
            snap.total_sbe = snap.total_sbe.saturating_add(u64::from(part_sbe));
            snap.total_dbe = snap.total_dbe.saturating_add(u64::from(part_dbe));
            snap.valid_partitions += 1;
        }
    }
    snap
}

/// Lifecycle state of an [`HbmSession`]. Any state other than [`HbmSessionState::Ready`]
/// inhibits further HBMPLL register writes to protect the card from blind stepping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HbmSessionState {
    Ready,
    SurveyFailed,
    RolledBack,
    ClockUnknown,
}

/// Safe HBM2 clock management session combining verified baseline survey/restore
/// (`SurveyFailed`/`RolledBack`/`ClockUnknown` write-inhibit) with [`HbmAutoBackoff`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmSession {
    pub state: HbmSessionState,
    pub baseline: Option<HbmCoeff>,
    pub current_khz: u32,
    pub backoff: HbmAutoBackoff,
    /// The read that refused the card in the latest start or step, when one did: the
    /// baseline survey, the step's own survey or canary, or the survey after a rollback.
    pub survey_fault: Option<HbmSurveyFault>,
    /// The NDIV the latest start or step acted on: the `v100_hbm_ndiv` request at start,
    /// or the effective target of a step (for `v100_hbm_ndiv = 0` with a baseline, the
    /// baseline NDIV being restored). Zero only when no target was requested.
    pub target_ndiv: u8,
    /// Enabled FBPA partition mask cached from the baseline survey so a transient fuse-read
    /// glitch at teardown cannot block restoring the card to `baseline`.
    pub enabled_fbpa_mask: Option<u16>,
}

/// What an [`HbmSession`] step did to the HBM2 clock, for the kernel log (#399).
///
/// [`HbmUnlockStatus`] alone cannot be logged: `FailedRolledBack` covers both "the survey
/// refused the card, nothing was written" and "the PLL did not take the new NDIV and was
/// rolled back", and `Skipped` covers both "no target requested" and "PLL is not at a stock
/// coefficient". Discriminants are shared with `nv_rs_hbm_clock_outcome_log` in `gpu_owner.c`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum HbmOutcome {
    /// No target requested (`v100_hbm_ndiv = 0`); baseline surveyed, clock untouched.
    Disabled = 0,
    /// Target requested but the surveyed PLL is not a stock coefficient; clock untouched.
    NonStockPll = 1,
    /// Clock already at (or, for the initial unlock, above) the target; clock untouched.
    AlreadyAtTarget = 2,
    /// New NDIV programmed, locked and read back on every partition.
    Unlocked = 3,
    /// A survey refused the card before the target write (the baseline survey, the one a
    /// start or step runs first, or the `PMC_BOOT_0` canary just before the target write);
    /// the target coefficient was never written and writes stay inhibited. A rollback may
    /// still have rewritten the unchanged baseline, so this is not "no PLL write at all".
    SurveyFailed = 4,
    /// PLL did not lock or read back at the target; verified back at the previous clock.
    RolledBack = 5,
    /// Lock/readback failed and the rollback could not be verified; live clock unknown.
    ClockUnknown = 6,
    /// Request ignored because an earlier failure left the session write-inhibited.
    WriteInhibited = 7,
    /// PLL did not lock or read back at the target and the rollback was verified, but the
    /// survey after it failed; live clock unknown.
    RolledBackSurveyLost = 8,
    /// Target requested but `PMC_BOOT_0` did not read as GV100 just before the attempt;
    /// clock untouched. Says nothing about the PLL coefficient.
    CanaryFailed = 9,
}

impl HbmSession {
    /// Surveys the card's HBM2 PLL baseline and, when `target_ndiv > 0`, attempts the
    /// initial flagship unlock. If survey fails, enters `SurveyFailed` (`current_khz = 0`).
    pub fn begin(
        io: &mut impl RegisterIo,
        target_ndiv: u8,
        mut delay_us: impl FnMut(u32),
    ) -> (Self, HbmUnlockStatus) {
        let (base, enabled_mask) = match survey_gv100_hbm_checked_with_mask(io) {
            Ok(surveyed) => surveyed,
            Err(fault) => {
                let mut backoff = HbmAutoBackoff::new(STOCK_V100_NDIV);
                backoff.user_ndiv = target_ndiv;
                return (
                    Self {
                        state: HbmSessionState::SurveyFailed,
                        baseline: None,
                        current_khz: 0,
                        backoff,
                        survey_fault: Some(fault),
                        target_ndiv,
                        enabled_fbpa_mask: None,
                    },
                    HbmUnlockStatus::FailedRolledBack,
                );
            }
        };
        let mut backoff = HbmAutoBackoff::new(base.ndiv());
        backoff.user_ndiv = target_ndiv;
        let (st, fault) = unlock_gv100_hbm_noted(io, target_ndiv, &mut delay_us);
        match st {
            HbmUnlockStatus::Unlocked { from, to, .. } => {
                backoff.active_ndiv = to.ndiv();
                (
                    Self {
                        state: HbmSessionState::Ready,
                        baseline: Some(from),
                        current_khz: to.khz(),
                        backoff,
                        survey_fault: None,
                        target_ndiv,
                        enabled_fbpa_mask: Some(enabled_mask),
                    },
                    st,
                )
            }
            HbmUnlockStatus::AlreadyAtOrAbove { current } => {
                backoff.active_ndiv = current.ndiv();
                (
                    Self {
                        state: HbmSessionState::Ready,
                        baseline: Some(base),
                        current_khz: current.khz(),
                        backoff,
                        survey_fault: None,
                        target_ndiv,
                        enabled_fbpa_mask: Some(enabled_mask),
                    },
                    st,
                )
            }
            HbmUnlockStatus::Skipped => (
                Self {
                    state: HbmSessionState::Ready,
                    baseline: Some(base),
                    current_khz: base.khz(),
                    backoff,
                    survey_fault: fault,
                    target_ndiv,
                    enabled_fbpa_mask: Some(enabled_mask),
                },
                st,
            ),
            HbmUnlockStatus::FailedRolledBack => {
                let after = survey_gv100_hbm_checked(io);
                let (state, khz, survey_fault) = match (fault, after) {
                    // Refused before the target write: not a rollback, whatever the survey after says.
                    (Some(refused), Ok(cur)) => {
                        (HbmSessionState::SurveyFailed, cur.khz(), Some(refused))
                    }
                    (Some(refused), Err(_)) => (HbmSessionState::SurveyFailed, 0, Some(refused)),
                    (None, Ok(cur)) => (HbmSessionState::RolledBack, cur.khz(), None),
                    // Rollback verified by the unlock, then lost sight of the clock.
                    (None, Err(lost)) => (HbmSessionState::ClockUnknown, 0, Some(lost)),
                };
                (
                    Self {
                        state,
                        baseline: Some(base),
                        current_khz: khz,
                        backoff,
                        survey_fault,
                        target_ndiv,
                        enabled_fbpa_mask: Some(enabled_mask),
                    },
                    st,
                )
            }
            HbmUnlockStatus::FailedUnverified { from } => (
                Self {
                    state: HbmSessionState::ClockUnknown,
                    baseline: Some(from),
                    current_khz: 0,
                    backoff,
                    survey_fault: fault,
                    target_ndiv,
                    enabled_fbpa_mask: Some(enabled_mask),
                },
                st,
            ),
        }
    }

    #[inline]
    pub const fn write_inhibited(&self) -> bool {
        !matches!(self.state, HbmSessionState::Ready)
    }

    /// Returns `true` iff this session has a verified HBM clock (neither currently in
    /// `ClockUnknown` nor carrying an inherited `ClockUnknown` fault without a fresh
    /// verified survey/restore).
    #[inline]
    pub const fn is_clock_verified(&self, inherited_clock_unknown: bool) -> bool {
        !matches!(self.state, HbmSessionState::ClockUnknown)
            && (!inherited_clock_unknown || self.current_khz != 0)
    }

    /// Re-surveys the HBM2 PLL when a fresh runtime inherited `ClockUnknown` from a prior
    /// runtime teardown and its startup survey failed (`SurveyFailed`, `current_khz == 0`).
    /// Performs read-only survey checks; once the transient fault clears, populates
    /// `baseline`/`current_khz` while keeping writes inhibited (`RolledBack`) so the caller
    /// can release any retained PFIFO pause.
    pub fn resurvey_inherited_unknown(&mut self, io: &mut impl RegisterIo) -> bool {
        if self.state != HbmSessionState::SurveyFailed || self.current_khz != 0 {
            return false;
        }
        match survey_gv100_hbm_checked_with_mask(io) {
            Ok((cur, enabled_mask)) => {
                self.state = HbmSessionState::RolledBack;
                self.baseline = Some(cur);
                self.current_khz = cur.khz();
                self.backoff.active_ndiv = cur.ndiv();
                self.backoff.ceiling_ndiv = cur.ndiv();
                self.survey_fault = None;
                self.enabled_fbpa_mask = Some(enabled_mask);
                true
            }
            Err(fault) => {
                self.survey_fault = Some(fault);
                false
            }
        }
    }

    /// Classifies `status` — as just returned by [`HbmSession::begin`], [`HbmSession::step_to`]
    /// or one of the `on_*` steps of this session — for the kernel log. `Disabled` is
    /// reserved for a start or step whose effective target was zero: a refused baseline
    /// restoration (`v100_hbm_ndiv = 0`) is classified by its actual skip reason.
    pub const fn outcome(&self, status: HbmUnlockStatus) -> HbmOutcome {
        match status {
            HbmUnlockStatus::Unlocked { .. } => HbmOutcome::Unlocked,
            HbmUnlockStatus::AlreadyAtOrAbove { .. } => HbmOutcome::AlreadyAtTarget,
            HbmUnlockStatus::FailedUnverified { .. } => HbmOutcome::ClockUnknown,
            HbmUnlockStatus::FailedRolledBack => match self.state {
                HbmSessionState::SurveyFailed => HbmOutcome::SurveyFailed,
                // `FailedRolledBack` means the rollback itself was verified (an unverified
                // one is `FailedUnverified`); the clock was lost by the survey after it.
                HbmSessionState::ClockUnknown => HbmOutcome::RolledBackSurveyLost,
                HbmSessionState::Ready | HbmSessionState::RolledBack => HbmOutcome::RolledBack,
            },
            HbmUnlockStatus::Skipped => {
                if self.write_inhibited() {
                    HbmOutcome::WriteInhibited
                } else if self.target_ndiv == 0 {
                    HbmOutcome::Disabled
                } else if self.survey_fault.is_some() {
                    HbmOutcome::CanaryFailed
                } else {
                    HbmOutcome::NonStockPll
                }
            }
        }
    }

    /// Programs a new NDIV target if not write-inhibited. On lock failure, rolls back
    /// and inhibits further writes (`RolledBack` or `ClockUnknown`).
    pub fn step_to(
        &mut self,
        io: &mut impl RegisterIo,
        target_ndiv: u8,
        delay_us: impl FnMut(u32),
    ) -> HbmUnlockStatus {
        self.step_to_guarded(io, target_ndiv, |_, _| true, delay_us)
            .map_or(HbmUnlockStatus::Skipped, |(st, _)| st)
    }

    /// Like [`Self::step_to`], returning `None` without mutating session state if
    /// `pre_write_ok` rejects the target write right before `HBMPLL_COEFF_MC` (`0x98BC98`).
    fn step_to_guarded<R: RegisterIo>(
        &mut self,
        io: &mut R,
        target_ndiv: u8,
        pre_write_ok: impl FnMut(&mut R, HbmWritePhase) -> bool,
        mut delay_us: impl FnMut(u32),
    ) -> Option<(HbmUnlockStatus, Option<HbmCoeff>)> {
        if self.write_inhibited() {
            return Some((HbmUnlockStatus::Skipped, None));
        }
        // Downward safety steps (live ECC backoff or sysfs return to baseline) fall back to
        // the cached static silicon floorsweep mask on a transient fuse-read glitch so an
        // elevated clock can always be lowered while the GPU stays in service. Upward steps
        // still require a fresh fuse read.
        let downward_fallback = self.baseline.and_then(|base| {
            let clamped = target_ndiv.clamp(MIN_STOCK_NDIV, MAX_SAFE_NDIV);
            if target_ndiv != 0 && base.with_ndiv(clamped).khz() <= self.current_khz {
                self.enabled_fbpa_mask
            } else {
                None
            }
        });
        let (st, fault, deferred_rollback) = set_gv100_hbm_ndiv_guarded(
            io,
            target_ndiv,
            downward_fallback,
            pre_write_ok,
            &mut delay_us,
        )?;
        self.target_ndiv = target_ndiv;
        self.survey_fault = fault;
        match st {
            HbmUnlockStatus::Unlocked { to, .. } => {
                self.backoff.active_ndiv = to.ndiv();
                self.current_khz = to.khz();
            }
            HbmUnlockStatus::AlreadyAtOrAbove { current } => {
                self.backoff.active_ndiv = current.ndiv();
                self.current_khz = current.khz();
            }
            HbmUnlockStatus::FailedRolledBack => {
                let after = survey_gv100_hbm_with_fallback(io, downward_fallback);
                // Refused before the target write: a survey failure, not a rollback.
                self.state = match (fault, &after) {
                    (Some(_), _) => HbmSessionState::SurveyFailed,
                    (None, Ok(_)) => HbmSessionState::RolledBack,
                    (None, Err(_)) => HbmSessionState::ClockUnknown,
                };
                match after {
                    Ok(cur) => {
                        self.backoff.active_ndiv = cur.ndiv();
                        self.current_khz = cur.khz();
                    }
                    Err(lost) => {
                        self.current_khz = 0;
                        if fault.is_none() {
                            self.survey_fault = Some(lost);
                        }
                    }
                }
            }
            HbmUnlockStatus::FailedUnverified { from } => {
                if self.baseline.is_none() {
                    self.baseline = Some(from);
                }
                self.state = HbmSessionState::ClockUnknown;
                self.current_khz = 0;
            }
            HbmUnlockStatus::Skipped => {}
        }
        let queued_rollback = if self.state == HbmSessionState::ClockUnknown {
            deferred_rollback
        } else {
            None
        };
        Some((st, queued_rollback))
    }

    /// Retries a deferred rollback to `from` on a later strictly quiescent tick after an
    /// earlier lock/readback failure could not roll back immediately due to live traffic.
    ///
    /// Returns `None` if `pre_write_ok` still observes traffic right before writing
    /// `HBMPLL_COEFF_MC` (caller keeps retrying on later quiet ticks). On verified restore,
    /// transitions `ClockUnknown -> RolledBack` with verified `current_khz` while keeping
    /// writes inhibited.
    fn retry_quiesced_rollback<R: RegisterIo>(
        &mut self,
        io: &mut R,
        from: HbmCoeff,
        mut pre_write_ok: impl FnMut(&mut R) -> bool,
        mut delay_us: impl FnMut(u32),
    ) -> Option<HbmUnlockStatus> {
        match program_coeff_guarded(
            io,
            from,
            self.enabled_fbpa_mask,
            &mut pre_write_ok,
            &mut delay_us,
        ) {
            Err(ProgramCoeffErr::PreWriteBusy) => None,
            Ok(_) => {
                self.target_ndiv = from.ndiv();
                match survey_gv100_hbm_with_fallback(io, self.enabled_fbpa_mask) {
                    Ok(cur) if cur.ndiv() == from.ndiv() => {
                        self.state = HbmSessionState::RolledBack;
                        self.current_khz = cur.khz();
                        self.backoff.active_ndiv = cur.ndiv();
                        self.survey_fault = None;
                        Some(HbmUnlockStatus::FailedRolledBack)
                    }
                    Ok(_) => {
                        self.state = HbmSessionState::ClockUnknown;
                        self.current_khz = 0;
                        self.survey_fault = None;
                        Some(HbmUnlockStatus::FailedUnverified { from })
                    }
                    Err(lost) => {
                        self.state = HbmSessionState::ClockUnknown;
                        self.current_khz = 0;
                        self.survey_fault = Some(lost);
                        Some(HbmUnlockStatus::FailedRolledBack)
                    }
                }
            }
            Err(ProgramCoeffErr::Survey(fault)) => {
                self.state = HbmSessionState::ClockUnknown;
                self.current_khz = 0;
                self.survey_fault = Some(fault);
                Some(HbmUnlockStatus::FailedUnverified { from })
            }
            Err(ProgramCoeffErr::WriteOrLock) => {
                self.state = HbmSessionState::ClockUnknown;
                self.current_khz = 0;
                self.survey_fault = None;
                Some(HbmUnlockStatus::FailedUnverified { from })
            }
        }
    }

    /// Steps down one rung on instability (CE timeout / ECC error / RC fault).
    pub fn on_instability(
        &mut self,
        io: &mut impl RegisterIo,
        delay_us: impl FnMut(u32),
    ) -> Option<HbmUnlockStatus> {
        if self.write_inhibited() {
            return None;
        }
        let next = self.backoff.on_instability()?;
        Some(self.step_to(io, next, delay_us))
    }

    /// Polls `v100_hbm_ndiv` when no explicit sysfs write generation change occurred.
    /// Writing `0` actively restores the surveyed hardware baseline NDIV.
    pub fn on_user_request(
        &mut self,
        io: &mut impl RegisterIo,
        requested_ndiv: u8,
        delay_us: impl FnMut(u32),
    ) -> Option<HbmUnlockStatus> {
        if self.write_inhibited() {
            return None;
        }
        let mut target = self.backoff.on_user_request(requested_ndiv)?;
        if requested_ndiv == 0 {
            if let Some(base) = self.baseline {
                target = base.ndiv();
                self.backoff.ceiling_ndiv = target;
                self.backoff.active_ndiv = target;
            }
        }
        Some(self.step_to(io, target, delay_us))
    }

    /// Applies an explicit sysfs write to `v100_hbm_ndiv` / `v100_hbm_ndiv_map` (#260),
    /// allowing the user to re-apply the *same* NDIV value after an adaptive backoff.
    pub fn on_user_write(
        &mut self,
        io: &mut impl RegisterIo,
        requested_ndiv: u8,
        delay_us: impl FnMut(u32),
    ) -> Option<HbmUnlockStatus> {
        if self.write_inhibited() {
            return None;
        }
        if requested_ndiv == 0 {
            if let Some(base) = self.baseline {
                self.backoff.user_ndiv = 0;
                let target = base.ndiv();
                self.backoff.ceiling_ndiv = target;
                if target == self.backoff.active_ndiv {
                    return None;
                }
                self.backoff.active_ndiv = target;
                return Some(self.step_to(io, target, delay_us));
            }
        }
        let target = self.backoff.on_user_write(requested_ndiv)?;
        Some(self.step_to(io, target, delay_us))
    }

    /// Restores the verified baseline HBM2 PLL coefficient on teardown and verifies readback.
    pub fn restore(&mut self, io: &mut impl RegisterIo, mut delay_us: impl FnMut(u32)) -> bool {
        let Some(base) = self.baseline else {
            return false;
        };
        if let Err(fault) =
            program_coeff_with_fallback(io, base, self.enabled_fbpa_mask, &mut delay_us)
        {
            self.state = HbmSessionState::ClockUnknown;
            self.current_khz = 0;
            self.survey_fault = fault;
            return false;
        }
        match survey_gv100_hbm_with_fallback(io, self.enabled_fbpa_mask) {
            Ok(cur) if cur.ndiv() == base.ndiv() => {
                self.state = HbmSessionState::RolledBack;
                self.current_khz = cur.khz();
                self.backoff.active_ndiv = cur.ndiv();
                self.survey_fault = None;
                true
            }
            Ok(_) => {
                self.state = HbmSessionState::ClockUnknown;
                self.current_khz = 0;
                self.survey_fault = None;
                false
            }
            Err(fault) => {
                self.state = HbmSessionState::ClockUnknown;
                self.current_khz = 0;
                self.survey_fault = Some(fault);
                false
            }
        }
    }
}

/// Checks whether GV100 graphics and framebuffer/memory engines are strictly quiescent
/// before attempting a live `HBMPLL_COEFF_MC` (`0x98BC98`) write.
///
/// Requires strictly zero raw GR and FB busy cycle counts (`HwIdleSample::is_strictly_idle`,
/// never relying on `< 1%` percentage truncation), no RMAPI activity in the tick, and
/// `NV_PGRAPH_STATUS == 0`.
pub fn is_gv100_engines_idle(
    io: &mut impl RegisterIo,
    hw_idle: Option<crate::gpu::pmu_pmgr::HwIdleSample>,
    activity_seen: bool,
) -> bool {
    if activity_seen {
        return false;
    }
    if !hw_idle.is_some_and(|s| s.is_strictly_idle()) {
        return false;
    }
    is_gv100_pre_write_quiescent(io)
}

/// Immediate pre-write quiescence check executed right before `HBMPLL_COEFF_MC` (`0x98BC98`)
/// is written, after the 16-FBPA survey completes: confirms `NV_PGRAPH_STATUS == 0` and
/// strictly zero GR/FB busy cycles since the tick's counter reset so a channel doorbell
/// arriving during the survey aborts the PLL write cleanly.
pub fn is_gv100_pre_write_quiescent(io: &mut impl RegisterIo) -> bool {
    safe_read(io, crate::gpu::ctxsw_dump::NV_PGRAPH_STATUS) == Some(0)
        && crate::gpu::pmu_pmgr::hw_idle_counters_zero(io)
}

/// Outcome of a quiescence-gated live HBM2 step produced by [`HbmDeferredStep::poll_and_apply`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmDeferredOutcome {
    pub status: HbmUnlockStatus,
    pub backoff_reason_mask: u32,
    pub requested_ndiv: u8,
    pub write_inhibited_user_write: bool,
}

/// Maximum number of failed quiescent rollback verification attempts before giving up and
/// leaving the session write-inhibited in [`HbmSessionState::ClockUnknown`].
pub const MAX_DEFERRED_ROLLBACK_RETRIES: u8 = 3;

/// Maximum 1 Hz ticks an SBE/scrub adaptive HBM2 backoff may wait for organic GPU idle
/// before the runtime thread actively pauses `NV_PFIFO_SCHED_DISABLE` to drain and step down
/// (#1538). Uncorrectable DBEs never wait (`dbe_urgent == true` triggers immediate quiesce).
pub const MAX_SBE_DEFER_TICKS: u16 = 5;

/// Coalesces and defers live GV100 HBM2 PLL changes (adaptive ECC backoff and sysfs
/// `v100_hbm_ndiv` writes) until the GPU is quiescent so `HBMPLL_COEFF_MC` (`0x98BC98`)
/// is never written mid-workload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HbmDeferredStep {
    pub pending_user_ndiv: Option<u8>,
    pub pending_user_explicit: bool,
    /// Normalized effective NDIV of an upward sysfs request cancelled by fresh ECC
    /// instability; suppressed from passive re-queuing until an explicit write or a change
    /// to a different effective NDIV occurs.
    pub suppressed_effective_ndiv: Option<u8>,
    pub pending_backoff: bool,
    pub pending_backoff_reasons: u32,
    /// Consecutive busy 1 Hz ticks spent waiting for organic idle while `pending_backoff`
    /// is queued (#1538).
    pub pending_backoff_ticks: u16,
    /// True when an uncorrectable DRAM DBE (or ECC poison Xid) triggered `pending_backoff`:
    /// bypasses the organic-idle wait and reverts directly to stock baseline NDIV (#1538).
    pub dbe_urgent: bool,
    /// Previous known-good coefficient awaiting verified rollback on the next strictly
    /// quiescent tick after an earlier target-write lock/readback failure could not roll
    /// back immediately because live GPU traffic arrived during the lock poll.
    pub pending_rollback: Option<HbmCoeff>,
    /// Number of failed quiescent rollback verification attempts consumed for `pending_rollback`.
    pub pending_rollback_retries: u8,
}

#[inline]
const fn effective_user_target_ndiv(requested_ndiv: u8, session: &HbmSession) -> u8 {
    if requested_ndiv == 0 {
        match session.baseline {
            Some(base) => base.ndiv(),
            None => STOCK_V100_NDIV,
        }
    } else if requested_ndiv < MIN_STOCK_NDIV {
        MIN_STOCK_NDIV
    } else if requested_ndiv > MAX_SAFE_NDIV {
        MAX_SAFE_NDIV
    } else {
        requested_ndiv
    }
}

#[inline]
const fn dbe_floor_ndiv(session: &HbmSession) -> u8 {
    match session.baseline {
        Some(base) => {
            let b = base.ndiv();
            if b != 0 && b < STOCK_V100_NDIV {
                b
            } else {
                STOCK_V100_NDIV
            }
        }
        None => STOCK_V100_NDIV,
    }
}

#[inline]
const fn required_backoff_target(session: &HbmSession, dbe_urgent: bool) -> Option<u8> {
    if dbe_urgent {
        let floor = dbe_floor_ndiv(session);
        if session.backoff.active_ndiv > floor {
            Some(floor)
        } else {
            None
        }
    } else {
        next_lower_hbm_ndiv(session.backoff.active_ndiv)
    }
}

#[inline]
const fn satisfies_pending_backoff(
    session: &HbmSession,
    dbe_urgent: bool,
    effective_ndiv: u8,
) -> bool {
    if effective_ndiv >= session.backoff.active_ndiv {
        return false;
    }
    match required_backoff_target(session, dbe_urgent) {
        Some(target) => effective_ndiv <= target,
        None => true,
    }
}

impl HbmDeferredStep {
    pub const fn new() -> Self {
        Self {
            pending_user_ndiv: None,
            pending_user_explicit: false,
            suppressed_effective_ndiv: None,
            pending_backoff: false,
            pending_backoff_reasons: 0,
            pending_backoff_ticks: 0,
            dbe_urgent: false,
            pending_rollback: None,
            pending_rollback_retries: 0,
        }
    }

    /// Returns `true` when applying pending work will touch HBMPLL hardware (deferred
    /// rollback, queued sysfs change, or queued ECC backoff), so callers only pause
    /// engine scheduling on ticks that actually need to program the PLL.
    pub const fn has_pending_hw_step(&self, session: &HbmSession) -> bool {
        self.pending_rollback.is_some()
            || (!session.write_inhibited()
                && (self.pending_user_ndiv.is_some()
                    || (self.pending_backoff
                        && required_backoff_target(session, self.dbe_urgent).is_some())))
    }

    /// Queues an explicit sysfs write to `v100_hbm_ndiv` / `v100_hbm_ndiv_map`.
    ///
    /// Returns `true` when the write schedules an actual clock change (superseding any
    /// prior instability backoff), and `false` for a same-target no-op or write-inhibited
    /// session so same-tick ECC instability is not dropped. Records `session.backoff.user_ndiv`
    /// even on an equal-active no-op so a later ECC backoff is not undone by passive polling.
    pub fn record_user_write(&mut self, requested_ndiv: u8, session: &mut HbmSession) -> bool {
        self.suppressed_effective_ndiv = None;
        if session.write_inhibited() {
            // If an earlier unverified PLL step exhausted its bounded automatic deferred
            // rollback budget and left the session in `ClockUnknown` (holding PFIFO paused),
            // allow an explicit operator baseline request (`0` or `baseline.ndiv()`) to
            // rearm a fresh bounded rollback recovery pass so the held scheduler can be
            // recovered once the transient fault clears.
            if session.state == HbmSessionState::ClockUnknown
                && let Some(base) = session.baseline
            {
                let effective = effective_user_target_ndiv(requested_ndiv, session);
                if requested_ndiv == 0 || effective == base.ndiv() {
                    self.pending_rollback = Some(base);
                    self.pending_rollback_retries = 0;
                    self.pending_user_ndiv = None;
                    self.pending_user_explicit = false;
                    return false;
                }
            }
            self.pending_user_ndiv = Some(requested_ndiv);
            self.pending_user_explicit = true;
            return false;
        }
        let effective = effective_user_target_ndiv(requested_ndiv, session);
        if effective == session.backoff.active_ndiv {
            // Same-target rewrite is a no-op: record the accepted user target so a future
            // ECC backoff is preserved, clear any obsolete queued override, and preserve
            // any pending/same-tick instability backoff.
            session.backoff.user_ndiv = requested_ndiv;
            session.backoff.ceiling_ndiv = effective;
            self.pending_user_ndiv = None;
            self.pending_user_explicit = false;
            return false;
        }
        self.pending_user_ndiv = Some(requested_ndiv);
        self.pending_user_explicit = true;
        self.pending_backoff = false;
        self.pending_backoff_reasons = 0;
        true
    }

    /// Reconciles passive polling of the effective `v100_hbm_ndiv` target (including per-BDF
    /// map additions or removals) with any queued or instability-suppressed target.
    pub fn record_user_request(&mut self, requested_ndiv: u8, session: &mut HbmSession) {
        let effective = effective_user_target_ndiv(requested_ndiv, session);
        if self
            .suppressed_effective_ndiv
            .is_some_and(|sup| sup != effective)
        {
            self.suppressed_effective_ndiv = None;
        }
        if self.suppressed_effective_ndiv == Some(effective) {
            return;
        }
        let satisfies_safety = satisfies_pending_backoff(session, self.dbe_urgent, effective);
        if let Some(pending) = self.pending_user_ndiv {
            if requested_ndiv == pending {
                return;
            }
            if requested_ndiv == session.backoff.user_ndiv
                || effective == session.backoff.active_ndiv
            {
                if effective == session.backoff.active_ndiv {
                    session.backoff.user_ndiv = requested_ndiv;
                    session.backoff.ceiling_ndiv = effective;
                }
                self.pending_user_ndiv = None;
                self.pending_user_explicit = false;
            } else if !self.pending_backoff || satisfies_safety {
                self.pending_user_ndiv = Some(requested_ndiv);
                self.pending_user_explicit = false;
                if !self.pending_backoff {
                    self.pending_backoff_reasons = 0;
                }
            } else {
                // Pending ECC safety backoff is active and the passive replacement does
                // not reach the required safety rung: withdraw any stale user request
                // without dropping the backoff, and prevent passive polling from undoing it.
                self.pending_user_ndiv = None;
                self.pending_user_explicit = false;
                if effective < session.backoff.active_ndiv {
                    session.backoff.user_ndiv = requested_ndiv;
                } else {
                    self.suppressed_effective_ndiv = Some(effective);
                }
            }
            return;
        }
        if requested_ndiv != session.backoff.user_ndiv {
            if effective == session.backoff.active_ndiv {
                session.backoff.user_ndiv = requested_ndiv;
                session.backoff.ceiling_ndiv = effective;
            } else if self.pending_backoff && !satisfies_safety {
                // Passive settings change (e.g. removing a per-BDF override) must not
                // erase an already queued ECC backoff unless it reaches the safety rung.
                if effective < session.backoff.active_ndiv {
                    session.backoff.user_ndiv = requested_ndiv;
                } else {
                    self.suppressed_effective_ndiv = Some(effective);
                }
            } else {
                self.pending_user_ndiv = Some(requested_ndiv);
                self.pending_user_explicit = false;
                if !self.pending_backoff {
                    self.pending_backoff_reasons = 0;
                }
            }
        }
    }

    /// Records a memory-subsystem instability event while busy or idle.
    ///
    /// Multiple events arriving before the GPU becomes quiescent coalesce into a single
    /// one-rung step-down so a burst under load does not collapse every rung at once.
    /// - Queued upward raises are cancelled and suppressed by normalized effective NDIV.
    /// - Queued decreases weaker than the required safety rung (e.g. `82 -> 80` when the
    ///   next safety rung is `78`) are superseded by the safety backoff (while recording
    ///   `user_ndiv` so passive polling cannot later undo the backoff).
    /// - Queued decreases that already reach or beat the required safety rung (e.g. `0 -> 65`)
    ///   stay queued while ALSO retaining `pending_backoff` in case the decrease is withdrawn
    ///   before quiescence; once applied cleanly to `<= required_rung`, `pending_backoff` clears.
    pub fn record_instability(&mut self, session: &mut HbmSession, reason_mask: u32) {
        let is_dbe = (reason_mask
            & (HbmBackoffReason::EccDbe.bit() | HbmBackoffReason::EccPoisonXid.bit()))
            != 0;
        let next_dbe_urgent = self.dbe_urgent || is_dbe;
        if let Some(pending) = self.pending_user_ndiv {
            let eff = effective_user_target_ndiv(pending, session);
            if !satisfies_pending_backoff(session, next_dbe_urgent, eff) {
                if eff < session.backoff.active_ndiv {
                    // Weaker decrease (e.g. 82 -> 80 while safety rung is 78): record the
                    // user's choice so passive polling won't re-raise after the 82 -> 78 step.
                    session.backoff.user_ndiv = pending;
                } else {
                    self.suppressed_effective_ndiv = Some(eff);
                }
                self.pending_user_ndiv = None;
                self.pending_user_explicit = false;
            }
        }
        if !self.pending_backoff {
            self.pending_backoff_ticks = 0;
        }
        self.pending_backoff = true;
        self.pending_backoff_reasons |= reason_mask;
        if is_dbe {
            self.dbe_urgent = true;
        }
    }

    /// Records one busy 1 Hz tick where organic GPU idle was not observed while a safety
    /// backoff was pending (#1538).
    pub fn observe_busy_tick(&mut self) {
        if self.pending_backoff {
            self.pending_backoff_ticks = self.pending_backoff_ticks.saturating_add(1);
        }
    }

    /// Returns `true` when a pending safety backoff must actively quiesce the GPU
    /// (pause `NV_PFIFO_SCHED_DISABLE` and drain `NV_PGRAPH_STATUS`) instead of waiting
    /// indefinitely for organic idle (#1538):
    /// - Immediately on any uncorrectable DBE / ECC poison Xid at an unlocked clock.
    /// - After [`MAX_SBE_DEFER_TICKS`] consecutive busy 1 Hz ticks for SBE / scrub backoffs.
    pub fn needs_active_quiesce(&self, session: &HbmSession) -> bool {
        if session.write_inhibited() || !self.pending_backoff {
            return false;
        }
        let floor = session
            .baseline
            .map_or(STOCK_V100_NDIV, |b| b.ndiv().min(STOCK_V100_NDIV));
        if self.dbe_urgent && session.backoff.active_ndiv > floor {
            return true;
        }
        self.pending_backoff_ticks >= MAX_SBE_DEFER_TICKS
            && next_lower_hbm_ndiv(session.backoff.active_ndiv).is_some()
    }

    /// Applies at most one queued HBM2 PLL step once `engines_idle` is true and
    /// `pre_write_ok` still confirms quiescence right before `HBMPLL_COEFF_MC` (`0x98BC98`).
    ///
    /// If `pre_write_ok` returns `false` right before the register write (e.g. a userspace
    /// channel doorbell arrived during the 16-FBPA survey), aborts before writing any PLL
    /// register, leaves `session` untouched, and retains the queued step for the next idle tick.
    /// When `session.write_inhibited()` is true, clears queued work immediately without
    /// waiting for quiescence and reports an explicit user write so the caller can log
    /// [`HbmOutcome::WriteInhibited`].
    #[inline(never)]
    pub fn poll_and_apply_quiesced<R: RegisterIo>(
        &mut self,
        session: &mut HbmSession,
        io: &mut R,
        engines_idle: bool,
        mut pre_write_ok: impl FnMut(&mut R, HbmWritePhase) -> bool,
        delay_us: impl FnMut(u32),
    ) -> Option<HbmDeferredOutcome> {
        // Priority 1: complete a deferred rollback from an earlier lock/readback failure
        // whose immediate rollback was blocked by live traffic, even though the session is
        // write-inhibited (`ClockUnknown`). Verified rollback transitions to `RolledBack`
        // (keeping writes inhibited) and restores known `current_khz`.
        if let Some(rollback_coeff) = self.pending_rollback {
            if engines_idle {
                if let Some(status) = session.retry_quiesced_rollback(
                    io,
                    rollback_coeff,
                    |io| pre_write_ok(io, HbmWritePhase::Rollback),
                    delay_us,
                ) {
                    if session.state == HbmSessionState::RolledBack {
                        self.pending_rollback = None;
                        self.pending_rollback_retries = 0;
                    } else {
                        self.pending_rollback_retries =
                            self.pending_rollback_retries.saturating_add(1);
                        if self.pending_rollback_retries >= MAX_DEFERRED_ROLLBACK_RETRIES {
                            self.pending_rollback = None;
                        }
                    }
                    return Some(HbmDeferredOutcome {
                        status,
                        backoff_reason_mask: 0,
                        requested_ndiv: rollback_coeff.ndiv(),
                        write_inhibited_user_write: false,
                    });
                }
                return None;
            }
        }
        if session.write_inhibited() {
            let pending_user = self.pending_user_ndiv.take();
            let explicit = self.pending_user_explicit;
            self.pending_user_explicit = false;
            self.pending_backoff = false;
            self.pending_backoff_reasons = 0;
            self.pending_backoff_ticks = 0;
            self.dbe_urgent = false;
            if let Some(ndiv) = pending_user {
                if explicit {
                    return Some(HbmDeferredOutcome {
                        status: HbmUnlockStatus::Skipped,
                        backoff_reason_mask: 0,
                        requested_ndiv: ndiv,
                        write_inhibited_user_write: true,
                    });
                }
            }
            return None;
        }
        if self.pending_backoff
            && self.pending_user_ndiv.is_none()
            && required_backoff_target(session, self.dbe_urgent).is_none()
        {
            self.pending_backoff = false;
            self.pending_backoff_reasons = 0;
            self.pending_backoff_ticks = 0;
            self.dbe_urgent = false;
        }
        if !engines_idle {
            return None;
        }
        if let Some(ndiv) = self.pending_user_ndiv.take() {
            let explicit = self.pending_user_explicit;
            self.pending_user_explicit = false;
            if !explicit && ndiv == session.backoff.user_ndiv {
                return None;
            }
            let target = effective_user_target_ndiv(ndiv, session);
            if target == session.backoff.active_ndiv {
                session.backoff.user_ndiv = ndiv;
                session.backoff.ceiling_ndiv = target;
                return None;
            }
            let saved_backoff = session.backoff;
            let required_rung = required_backoff_target(session, self.dbe_urgent);
            session.backoff.user_ndiv = ndiv;
            session.backoff.ceiling_ndiv = target;
            session.backoff.active_ndiv = target;
            match session.step_to_guarded(io, target, pre_write_ok, delay_us) {
                Some((status, deferred_rollback)) => {
                    if let Some(rb) = deferred_rollback {
                        self.pending_rollback = Some(rb);
                        self.pending_rollback_retries = 0;
                    }
                    // If a pending ECC backoff was retained alongside a downward user
                    // decrease that satisfies it (either landing at/below the next safety
                    // rung, or lowering further when already on the bottom rung), clear it.
                    if self.pending_backoff
                        && matches!(
                            status,
                            HbmUnlockStatus::Unlocked { to, .. }
                                if to.ndiv() < saved_backoff.active_ndiv
                                    && required_rung.is_none_or(|r| to.ndiv() <= r)
                        )
                    {
                        self.pending_backoff = false;
                        self.pending_backoff_reasons = 0;
                        self.pending_backoff_ticks = 0;
                        self.dbe_urgent = false;
                    }
                    return Some(HbmDeferredOutcome {
                        status,
                        backoff_reason_mask: 0,
                        requested_ndiv: ndiv,
                        write_inhibited_user_write: false,
                    });
                }
                None => {
                    session.backoff = saved_backoff;
                    self.pending_user_ndiv = Some(ndiv);
                    self.pending_user_explicit = explicit;
                    return None;
                }
            }
        }
        if self.pending_backoff {
            let saved_backoff = session.backoff;
            let baseline_ndiv = session.baseline.map_or(STOCK_V100_NDIV, |b| b.ndiv());
            let next_opt = if self.dbe_urgent {
                session.backoff.on_dbe_disqualify(baseline_ndiv)
            } else {
                session.backoff.on_instability()
            };
            let Some(next) = next_opt else {
                self.pending_backoff = false;
                self.pending_backoff_reasons = 0;
                self.pending_backoff_ticks = 0;
                self.dbe_urgent = false;
                return None;
            };
            match session.step_to_guarded(io, next, pre_write_ok, delay_us) {
                Some((status, deferred_rollback)) => {
                    if let Some(rb) = deferred_rollback {
                        self.pending_rollback = Some(rb);
                        self.pending_rollback_retries = 0;
                    }
                    self.pending_backoff = false;
                    let reasons = self.pending_backoff_reasons;
                    self.pending_backoff_reasons = 0;
                    self.pending_backoff_ticks = 0;
                    self.dbe_urgent = false;
                    return Some(HbmDeferredOutcome {
                        status,
                        backoff_reason_mask: reasons,
                        requested_ndiv: session.target_ndiv,
                        write_inhibited_user_write: false,
                    });
                }
                None => {
                    session.backoff = saved_backoff;
                    return None;
                }
            }
        }
        None
    }

    /// Convenience wrapper around [`Self::poll_and_apply_quiesced`] using
    /// [`is_gv100_pre_write_quiescent`] as the pre-write gate.
    #[inline]
    pub fn poll_and_apply(
        &mut self,
        session: &mut HbmSession,
        io: &mut impl RegisterIo,
        engines_idle: bool,
        delay_us: impl FnMut(u32),
    ) -> Option<HbmDeferredOutcome> {
        self.poll_and_apply_quiesced(
            session,
            io,
            engines_idle,
            |io, _| is_gv100_pre_write_quiescent(io),
            delay_us,
        )
    }
}

fn parse_dec_u32(s: &[u8]) -> Option<u32> {
    if s.is_empty() {
        return None;
    }
    let mut acc = 0u32;
    for &b in s {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(u32::from(b - b'0'))?;
    }
    Some(acc)
}

fn parse_hex_u16(s: &[u8]) -> Option<u16> {
    if s.is_empty() {
        return None;
    }
    let mut acc = 0u16;
    for &b in s {
        let d = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        acc = acc.checked_mul(16)?.checked_add(u16::from(d))?;
    }
    Some(acc)
}

fn find_byte(s: &[u8], needle: u8) -> Option<usize> {
    let mut i = 0;
    while i < s.len() {
        if s[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn rfind_byte(s: &[u8], needle: u8) -> Option<usize> {
    let mut i = s.len();
    while i > 0 {
        i -= 1;
        if s[i] == needle {
            return Some(i);
        }
    }
    None
}

fn parse_bdf_entry_bytes(entry_raw: &[u8]) -> Option<(Option<u16>, u8, u8, u8, u32)> {
    let entry = entry_raw.trim_ascii();
    if entry.is_empty() {
        return None;
    }
    let eq_pos = find_byte(entry, b'=')?;
    let bdf = entry[..eq_pos].trim_ascii();
    let val = parse_dec_u32(entry[eq_pos + 1..].trim_ascii())?;
    let dot_pos = rfind_byte(bdf, b'.')?;
    let func = parse_hex_u16(&bdf[dot_pos + 1..]).and_then(|v| u8::try_from(v).ok())?;
    let dev_part = &bdf[..dot_pos];
    let c1 = find_byte(dev_part, b':')?;
    let after_c1 = &dev_part[c1 + 1..];
    let (dom_opt, b_bytes, d_bytes) = match find_byte(after_c1, b':') {
        Some(c2) => {
            let d_tail = &after_c1[c2 + 1..];
            if find_byte(d_tail, b':').is_some() {
                return None;
            }
            let dom = parse_hex_u16(&dev_part[..c1])?;
            (Some(dom), &after_c1[..c2], d_tail)
        }
        None => (None, &dev_part[..c1], after_c1),
    };
    let bus = parse_hex_u16(b_bytes).and_then(|v| u8::try_from(v).ok())?;
    let dev = parse_hex_u16(d_bytes).and_then(|v| u8::try_from(v).ok())?;
    Some((dom_opt, bus, dev, func, val))
}

/// Pure byte-slice parser for comma-separated per-PCI-BDF clock overrides such as
/// `b"0000:81:00.0=67,82:00.0=82"` (avoids pulling prebuilt `libcore` `from_utf8`/`memchr`
/// into `#![no_std]` kernel objects under `-Z function-return=thunk-extern`).
pub fn parse_bdf_clock_override_bytes(
    spec: &[u8],
    domain: u16,
    bus: u8,
    dev: u8,
    func: u8,
) -> Option<u32> {
    let mut matched = None;
    let mut rest = spec;
    while !rest.is_empty() {
        let (entry_raw, next) = match find_byte(rest, b',') {
            Some(pos) => (&rest[..pos], &rest[pos + 1..]),
            None => (rest, &[][..]),
        };
        rest = next;
        let Some((dom_opt, b, d, f, val)) = parse_bdf_entry_bytes(entry_raw) else {
            continue;
        };
        if dom_opt.is_none_or(|dom| dom == domain) && b == bus && d == dev && f == func {
            matched = Some(val);
        }
    }
    matched
}

/// Parses a comma-separated per-PCI-BDF clock override specification such as
/// `"0000:81:00.0=67,82:00.0=82"` (case-insensitive hex BDF, decimal NDIV value)
/// and returns the override for `(domain, bus, dev, func)` if present.
/// Supports both full `dddd:bb:dd.f=val` and short `bb:dd.f=val` (matches any domain).
pub fn parse_bdf_clock_override(
    spec: &str,
    domain: u16,
    bus: u8,
    dev: u8,
    func: u8,
) -> Option<u32> {
    parse_bdf_clock_override_bytes(spec.as_bytes(), domain, bus, dev, func)
}

// ============================================================================
// Multi-generation HBM2 / HBM2e support: GP100 (P100/CMP 100-100),
// GV100 (V100/CMP 100-210), and GA100 (A100/CMP 170HX) — Issues #1 & #170.
// ============================================================================

/// GP100 HBMPLL unicast CFG base (`0x901248`, stride `0x4000`, 580.178.04 `_nv020152rm`).
pub const GP100_HBMPLL_CFG_BASE: u32 = 0x0090_1248;
/// GP100 HBMPLL unicast COEFF base (`0x901250`, stride `0x4000`, 580.178.04 `_nv020152rm`).
pub const GP100_HBMPLL_COEFF_BASE: u32 = 0x0090_1250;
/// GP100 HBMPLL broadcast COEFF write register (`0x9A1250`, 580.178.04 `_nv020152rm`).
pub const GP100_HBMPLL_COEFF_BC: u32 = 0x009a_1250;
/// GP100 active HBMPLL FBPA sites (4 stacks: sites 2, 6, 10, 14).
pub const GP100_HBMPLL_SITES: [u8; 4] = [2, 6, 10, 14];
/// GP100 stock HBM2 NDIV (`53` -> 715.5 MHz at `MDIV=2, PLDIV=1`).
pub const GP100_STOCK_NDIV: u8 = 53;
/// GP100 conservative safety bounds (`45` = 607.5 MHz .. `66` = 891.0 MHz).
pub const GP100_MIN_NDIV: u8 = 45;
pub const GP100_MAX_SAFE_NDIV: u8 = 66;
pub const GP100_BACKOFF_LADDER: [u8; 5] = [66, 62, 58, 55, GP100_STOCK_NDIV];

/// GV100 active HBMPLL FBPA sites (`0..16`).
pub const GV100_HBMPLL_SITES: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// GA100 FBPA0 HBMPLL priv-level mask (`0x903C7C`); bit 4 (`0x10`) = host level-0 write enable.
pub const GA100_HBMPLL_PLM: u32 = 0x0090_3c7c;
/// `WRITE_PROTECTION_LEVEL0_ENABLE` bit in `GA100_HBMPLL_PLM`.
pub const GA100_PLM_WRITE_L0: u32 = 1 << 4;
/// GA100 active HBMPLL FBPA sites (`0..12`, 6 HBM2e stacks x 2 FBPAs).
pub const GA100_HBMPLL_SITES: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
/// GA100 stock HBM2e NDIV (`64` -> 1728.0 MHz at `MDIV=1, PLDIV=1`).
pub const GA100_STOCK_NDIV: u8 = 64;
/// GA100 conservative safety bounds (`30` = 810 MHz .. `80` = 2160 MHz; serving ref `70` = 1890 MHz).
pub const GA100_MIN_NDIV: u8 = 30;
pub const GA100_MAX_SAFE_NDIV: u8 = 80;
pub const GA100_BACKOFF_LADDER: [u8; 6] = [80, 76, 72, 70, 67, GA100_STOCK_NDIV];

/// GA100 full-sequence HBM2e clock/refresh auxiliary registers (`170tune` / `cmpunlocker`).
pub const GA100_PRI_FENCE: u32 = 0x0012_11fc;
pub const GA100_FBIO_BCAST: u32 = 0x009a_0590;
pub const GA100_HBM_SREF: u32 = 0x009a_031c;
pub const GA100_DDLL_CAL: u32 = 0x009a_11dc;
pub const GA100_DDLL_ST0: u32 = 0x009a_0674;
pub const GA100_DDLL_ST1: u32 = 0x009a_0678;

/// Supported HBM2 / HBM2e GPU generations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HbmArch {
    Gp100,
    Gv100,
    Ga100,
}

impl HbmArch {
    #[inline]
    pub const fn log_id(self) -> u32 {
        match self {
            Self::Gp100 => 1,
            Self::Gv100 => 2,
            Self::Ga100 => 3,
        }
    }
}

/// Result of checking an optional HBMPLL priv-level mask before writing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HbmPlmStatus {
    /// No PLM gate or level-0 host writes are enabled.
    Writable,
    /// Host level-0 write protection is closed (e.g. stock GA100 `0xFFFF_FFCF`).
    Closed { raw_plm: u32 },
    /// Register read returned a bus/PRI error.
    BusError,
}

/// Architecture-parameterized HBM2 / HBM2e PLL profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmArchProfile {
    pub arch: HbmArch,
    /// Expected `BootId::boot0_arch` (`0x130` GP100, `0x140` GV100, `0x170` GA100).
    pub boot0_arch: u32,
    /// Expected `BootId::boot0_impl` (`0x0` for GP100, GV100, GA100).
    pub boot0_impl: u32,
    pub fbpa_cfg_base: u32,
    pub fbpa_coeff_base: u32,
    pub fbpa_stride: u32,
    pub coeff_write_reg: u32,
    pub plm_reg: Option<u32>,
    pub plm_write_l0_mask: u32,
    pub sites: &'static [u8],
    pub expected_mdiv: u8,
    /// Optional alternate valid stock MDIV (e.g. GP100 boards reporting `0x00013501` with
    /// `MDIV=1, NDIV=53, PLDIV=1` feeding the fixed `/2` HBM2 divider alongside `MDIV=2`).
    pub alt_expected_mdiv: Option<u8>,
    pub expected_pldiv: u8,
    pub min_ndiv: u8,
    pub stock_ndiv: u8,
    pub max_safe_ndiv: u8,
    pub backoff_ladder: &'static [u8],
}

impl HbmArchProfile {
    #[inline]
    pub const fn accepts_mdiv(&self, mdiv: u8) -> bool {
        if mdiv == self.expected_mdiv {
            return true;
        }
        match self.alt_expected_mdiv {
            Some(alt) => mdiv == alt,
            None => false,
        }
    }

    /// Computes effective HBM clock frequency in kHz for `coeff` under `self`.
    /// On GP100 boards reporting `MDIV=1` (`0x00013501`, 1431 MHz VCO feeding a fixed `/2`
    /// HBM2 clock divider), returns `13_500 * NDIV / PLDIV` (= `715_500 kHz` at `NDIV=53`).
    #[inline]
    pub const fn coeff_khz(&self, coeff: HbmCoeff) -> u32 {
        match self.arch {
            HbmArch::Gp100 if coeff.mdiv() == 1 => {
                let p = if coeff.pldiv() == 0 {
                    1
                } else {
                    coeff.pldiv() as u32
                };
                (13_500u32 * (coeff.ndiv() as u32)) / p
            }
            _ => coeff.khz(),
        }
    }
    #[inline]
    pub const fn site_cfg(&self, site: u8) -> u32 {
        self.fbpa_cfg_base + (site as u32) * self.fbpa_stride
    }

    #[inline]
    pub const fn site_coeff(&self, site: u8) -> u32 {
        self.fbpa_coeff_base + (site as u32) * self.fbpa_stride
    }

    #[inline]
    pub const fn matches_boot0(&self, boot0: u32) -> bool {
        if is_bus_error(boot0) || boot0 == 0 {
            return false;
        }
        let id = crate::gpu::chip_arch::BootId::decode(boot0, 0);
        id.boot0_arch == self.boot0_arch && id.boot0_impl == self.boot0_impl
    }

    /// Returns the next lower stability rung strictly below `current_ndiv`.
    pub const fn next_lower_ndiv(&self, current_ndiv: u8) -> Option<u8> {
        let mut i = 0usize;
        while i < self.backoff_ladder.len() {
            let rung = self.backoff_ladder[i];
            if rung < current_ndiv {
                return Some(rung);
            }
            i += 1;
        }
        None
    }
}

/// GP100 (`Tesla P100` / `CMP 100-100`) HBM2 profile (`_nv020152rm`).
/// Accepts both `MDIV=2` (`0x00013502`) and `MDIV=1` (`0x00013501`, 1431 MHz VCO with fixed `/2`
/// HBM2 clock divider), preserving the board's existing `MDIV`/`PLDIV` bits on NDIV updates.
pub const PROFILE_GP100: HbmArchProfile = HbmArchProfile {
    arch: HbmArch::Gp100,
    boot0_arch: 0x130,
    boot0_impl: 0x0,
    fbpa_cfg_base: GP100_HBMPLL_CFG_BASE,
    fbpa_coeff_base: GP100_HBMPLL_COEFF_BASE,
    fbpa_stride: FBPA_STRIDE,
    coeff_write_reg: GP100_HBMPLL_COEFF_BC,
    plm_reg: None,
    plm_write_l0_mask: 0,
    sites: &GP100_HBMPLL_SITES,
    expected_mdiv: STOCK_MDIV,
    alt_expected_mdiv: Some(1),
    expected_pldiv: STOCK_PLDIV,
    min_ndiv: GP100_MIN_NDIV,
    stock_ndiv: GP100_STOCK_NDIV,
    max_safe_ndiv: GP100_MAX_SAFE_NDIV,
    backoff_ladder: &GP100_BACKOFF_LADDER,
};

/// GV100 (`Tesla V100` / `CMP 100-210`) HBM2 profile (`_nv020153rm`).
pub const PROFILE_GV100: HbmArchProfile = HbmArchProfile {
    arch: HbmArch::Gv100,
    boot0_arch: 0x140,
    boot0_impl: 0x0,
    fbpa_cfg_base: FBPA_CFG_BASE,
    fbpa_coeff_base: FBPA_COEFF_BASE,
    fbpa_stride: FBPA_STRIDE,
    coeff_write_reg: HBMPLL_COEFF_MC,
    plm_reg: None,
    plm_write_l0_mask: 0,
    sites: &GV100_HBMPLL_SITES,
    expected_mdiv: STOCK_MDIV,
    alt_expected_mdiv: None,
    expected_pldiv: STOCK_PLDIV,
    min_ndiv: MIN_STOCK_NDIV,
    stock_ndiv: STOCK_V100_NDIV,
    max_safe_ndiv: MAX_SAFE_NDIV,
    backoff_ladder: &HBM_BACKOFF_LADDER,
};

/// GA100 (`A100` / `CMP 170HX`) HBM2e profile (`170tune` / `cmpunlocker`).
pub const PROFILE_GA100: HbmArchProfile = HbmArchProfile {
    arch: HbmArch::Ga100,
    boot0_arch: 0x170,
    boot0_impl: 0x0,
    fbpa_cfg_base: FBPA_CFG_BASE,
    fbpa_coeff_base: FBPA_COEFF_BASE,
    fbpa_stride: FBPA_STRIDE,
    coeff_write_reg: HBMPLL_COEFF_MC,
    plm_reg: Some(GA100_HBMPLL_PLM),
    plm_write_l0_mask: GA100_PLM_WRITE_L0,
    sites: &GA100_HBMPLL_SITES,
    expected_mdiv: 1,
    alt_expected_mdiv: None,
    expected_pldiv: 1,
    min_ndiv: GA100_MIN_NDIV,
    stock_ndiv: GA100_STOCK_NDIV,
    max_safe_ndiv: GA100_MAX_SAFE_NDIV,
    backoff_ladder: &GA100_BACKOFF_LADDER,
};

/// Live HBM2 memory clock of a GP100 (Tesla P100) in kHz, from the PLL coefficient word read at
/// FBPA site 2 (`0x909250`). Uses the same frequency rule as the unlock path
/// ([`HbmArchProfile::coeff_khz`]), so a card holding `0x0001_3501` reports 715 500 kHz and not the
/// 1 431 000 kHz VCO frequency. `None` for an unreadable word or a result outside 400 to 1 500 MHz.
#[inline]
pub const fn gp100_live_mclk_khz(raw_coeff: u32) -> Option<u32> {
    if (raw_coeff >> 20) == 0xbad || raw_coeff == u32::MAX || raw_coeff == 0 {
        return None;
    }
    let khz = PROFILE_GP100.coeff_khz(HbmCoeff(raw_coeff));
    if khz >= 400_000 && khz <= 1_500_000 {
        Some(khz)
    } else {
        None
    }
}

/// Resolves the static [`HbmArchProfile`] matching `PMC_BOOT_0`, if any.
#[inline]
pub const fn profile_for_boot0(boot0: u32) -> Option<&'static HbmArchProfile> {
    if PROFILE_GP100.matches_boot0(boot0) {
        Some(&PROFILE_GP100)
    } else if PROFILE_GV100.matches_boot0(boot0) {
        Some(&PROFILE_GV100)
    } else if PROFILE_GA100.matches_boot0(boot0) {
        Some(&PROFILE_GA100)
    } else {
        None
    }
}

fn check_profile_canary(io: &mut impl RegisterIo, profile: &HbmArchProfile) -> bool {
    match safe_read(io, PMC_BOOT_0) {
        Some(boot0) => profile.matches_boot0(boot0),
        None => false,
    }
}

/// Checks whether host level-0 writes to the HBMPLL COEFF register are permitted.
pub fn check_plm_writable(io: &mut impl RegisterIo, profile: &HbmArchProfile) -> HbmPlmStatus {
    let Some(plm_reg) = profile.plm_reg else {
        return HbmPlmStatus::Writable;
    };
    let Some(raw_plm) = safe_read(io, plm_reg) else {
        return HbmPlmStatus::BusError;
    };
    if (raw_plm & profile.plm_write_l0_mask) != 0 {
        HbmPlmStatus::Writable
    } else {
        HbmPlmStatus::Closed { raw_plm }
    }
}

/// Surveys all active HBMPLL sites for `profile`; returns `Some(coeff)` iff every site is
/// locked (without all-ones / PRI bus errors), agrees on the same coefficient, and passes
/// `PMC_BOOT_0` canary before and after.
pub fn survey_hbm_for_profile(
    io: &mut impl RegisterIo,
    profile: &HbmArchProfile,
) -> Option<HbmCoeff> {
    if profile.sites.is_empty() || !check_profile_canary(io, profile) {
        return None;
    }
    let mut first = 0u32;
    let mut idx = 0usize;
    while idx < profile.sites.len() {
        let site = profile.sites[idx];
        let cfg = safe_read(io, profile.site_cfg(site))?;
        let coeff = safe_read(io, profile.site_coeff(site))?;
        if (cfg & CFG_PLL_LOCK) == 0 {
            return None;
        }
        if idx == 0 {
            first = coeff;
        } else if coeff != first {
            return None;
        }
        idx += 1;
    }
    if !check_profile_canary(io, profile) {
        return None;
    }
    Some(HbmCoeff(first))
}

fn program_coeff_for_profile(
    io: &mut impl RegisterIo,
    profile: &HbmArchProfile,
    coeff: HbmCoeff,
    mut delay_us: impl FnMut(u32),
) -> Option<u32> {
    if profile.sites.is_empty() || !check_profile_canary(io, profile) {
        return None;
    }
    if check_plm_writable(io, profile) != HbmPlmStatus::Writable {
        return None;
    }
    io.write32(profile.coeff_write_reg, coeff.0).ok()?;
    let _ = safe_read(io, profile.site_coeff(profile.sites[0]))?;
    if !check_profile_canary(io, profile) {
        return None;
    }
    let mut elapsed_us = 0u32;
    let mut polls = 0u32;
    while polls < LOCK_TIMEOUT_POLLS {
        let mut all_locked = true;
        let mut idx = 0usize;
        while idx < profile.sites.len() {
            let site = profile.sites[idx];
            match safe_read(io, profile.site_cfg(site)) {
                Some(cfg) if (cfg & CFG_PLL_LOCK) != 0 => {}
                _ => {
                    all_locked = false;
                    break;
                }
            }
            idx += 1;
        }
        if all_locked {
            let confirmed = survey_hbm_for_profile(io, profile)?;
            if confirmed == coeff {
                return Some(elapsed_us);
            }
            return None;
        }
        delay_us(LOCK_POLL_US);
        elapsed_us = elapsed_us.saturating_add(LOCK_POLL_US);
        polls += 1;
    }
    None
}

/// Programs a GP100 / GV100 / GA100 HBM PLL to an exact `target_ndiv` (clamped to the
/// profile's safe range), verifying PLM (on GA100), all-site PLL lock, and readback, with
/// automatic rollback to `from` on failure.
///
/// Unlike [`unlock_gv100_hbm`], which is strictly raise-only, this exact-target setter
/// writes in either direction (raising or lowering) whenever `from.ndiv() != target` and
/// returns [`HbmUnlockStatus::Unlocked`] on verified lock; it returns
/// [`HbmUnlockStatus::AlreadyAtOrAbove`] only when `from.ndiv() == target` (no-op).
/// Returns [`HbmUnlockStatus::Skipped`] when `target_ndiv == 0`, silicon does not match
/// `profile`, or GA100 PLM is closed (`WRITE_L0 == 0`).
pub fn set_hbm_ndiv_for_profile(
    io: &mut impl RegisterIo,
    profile: &HbmArchProfile,
    target_ndiv: u8,
    mut delay_us: impl FnMut(u32),
) -> HbmUnlockStatus {
    if target_ndiv == 0 || !check_profile_canary(io, profile) {
        return HbmUnlockStatus::Skipped;
    }
    if check_plm_writable(io, profile) != HbmPlmStatus::Writable {
        return HbmUnlockStatus::Skipped;
    }
    let target = target_ndiv.clamp(profile.min_ndiv, profile.max_safe_ndiv);
    let Some(from) = survey_hbm_for_profile(io, profile) else {
        return HbmUnlockStatus::FailedRolledBack;
    };
    if !profile.accepts_mdiv(from.mdiv())
        || from.pldiv() != profile.expected_pldiv
        || from.ndiv() < profile.min_ndiv
        || from.ndiv() > profile.max_safe_ndiv
    {
        return HbmUnlockStatus::Skipped;
    }
    if from.ndiv() == target {
        return HbmUnlockStatus::AlreadyAtOrAbove { current: from };
    }
    let to = from.with_ndiv(target);
    match program_coeff_for_profile(io, profile, to, &mut delay_us) {
        Some(lock_us) => HbmUnlockStatus::Unlocked { from, to, lock_us },
        None => {
            if program_coeff_for_profile(io, profile, from, &mut delay_us).is_some() {
                HbmUnlockStatus::FailedRolledBack
            } else {
                HbmUnlockStatus::FailedUnverified { from }
            }
        }
    }
}

/// Restores a GP100 / GV100 / GA100 HBM PLL back to `original` on teardown.
pub fn restore_hbm_for_profile(
    io: &mut impl RegisterIo,
    profile: &HbmArchProfile,
    original: HbmCoeff,
    delay_us: impl FnMut(u32),
) -> bool {
    program_coeff_for_profile(io, profile, original, delay_us).is_some()
}

/// Resolves the effective NDIV override for a PCI BDF (`map` overrides `global`, with an
/// explicit `0` entry forcing stock even if `global > 0`).
pub fn effective_hbm_ndiv_for_bdf(
    global_ndiv: u32,
    map_spec: &[u8],
    domain: u16,
    bus: u8,
    dev: u8,
    func: u8,
) -> u8 {
    let raw = if !map_spec.is_empty() {
        parse_bdf_clock_override_bytes(map_spec, domain, bus, dev, func).unwrap_or(global_ndiv)
    } else {
        global_ndiv
    };
    if raw > u32::from(u8::MAX) {
        u8::MAX
    } else {
        raw as u8
    }
}

/// Multi-generation HBM2/HBM2e runtime clock session with baseline restore & backoff.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MultiGenHbmSession {
    pub profile: &'static HbmArchProfile,
    pub state: HbmSessionState,
    pub baseline: Option<HbmCoeff>,
    pub active_ndiv: u8,
    pub current_khz: u32,
    pub backoff_enabled: bool,
    pub needs_restore: bool,
}

impl MultiGenHbmSession {
    /// Surveys baseline HBMPLL state for `profile` and, if `target_ndiv > 0`, applies it.
    pub fn begin(
        io: &mut impl RegisterIo,
        profile: &'static HbmArchProfile,
        target_ndiv: u8,
        mut delay_us: impl FnMut(u32),
    ) -> (Self, HbmUnlockStatus) {
        let Some(base) = survey_hbm_for_profile(io, profile) else {
            return (
                Self {
                    profile,
                    state: HbmSessionState::SurveyFailed,
                    baseline: None,
                    active_ndiv: profile.stock_ndiv,
                    current_khz: 0,
                    backoff_enabled: false,
                    needs_restore: false,
                },
                HbmUnlockStatus::FailedRolledBack,
            );
        };
        let st = set_hbm_ndiv_for_profile(io, profile, target_ndiv, &mut delay_us);
        match st {
            HbmUnlockStatus::Unlocked { from, to, .. } => (
                Self {
                    profile,
                    state: HbmSessionState::Ready,
                    baseline: Some(from),
                    active_ndiv: to.ndiv(),
                    current_khz: profile.coeff_khz(to),
                    backoff_enabled: true,
                    needs_restore: true,
                },
                st,
            ),
            HbmUnlockStatus::AlreadyAtOrAbove { current } => (
                Self {
                    profile,
                    state: HbmSessionState::Ready,
                    baseline: None,
                    active_ndiv: current.ndiv(),
                    current_khz: profile.coeff_khz(current),
                    backoff_enabled: target_ndiv != 0,
                    needs_restore: false,
                },
                st,
            ),
            HbmUnlockStatus::Skipped => (
                Self {
                    profile,
                    state: HbmSessionState::Ready,
                    baseline: None,
                    active_ndiv: base.ndiv(),
                    current_khz: profile.coeff_khz(base),
                    backoff_enabled: false,
                    needs_restore: false,
                },
                st,
            ),
            HbmUnlockStatus::FailedRolledBack => {
                // `FailedRolledBack` means either the setter's pre-write survey failed (no write
                // attempted) or rollback to the pre-write coefficient verified. In neither case
                // did `begin()` leave a pending restore obligation.
                let (state, active, khz) = match survey_hbm_for_profile(io, profile) {
                    Some(cur) => (
                        HbmSessionState::RolledBack,
                        cur.ndiv(),
                        profile.coeff_khz(cur),
                    ),
                    None => (HbmSessionState::ClockUnknown, base.ndiv(), 0),
                };
                (
                    Self {
                        profile,
                        state,
                        baseline: None,
                        active_ndiv: active,
                        current_khz: khz,
                        backoff_enabled: false,
                        needs_restore: false,
                    },
                    st,
                )
            }
            HbmUnlockStatus::FailedUnverified { from } => (
                Self {
                    profile,
                    state: HbmSessionState::ClockUnknown,
                    baseline: Some(from),
                    active_ndiv: from.ndiv(),
                    current_khz: 0,
                    backoff_enabled: false,
                    needs_restore: true,
                },
                st,
            ),
        }
    }

    /// Steps down one stability ladder rung if live ECC or compute instability is observed.
    pub fn step_down_on_instability(
        &mut self,
        io: &mut impl RegisterIo,
        mut delay_us: impl FnMut(u32),
    ) -> Option<HbmUnlockStatus> {
        if !self.backoff_enabled || self.state != HbmSessionState::Ready {
            return None;
        }
        let live = survey_hbm_for_profile(io, self.profile)?;
        let Some(next) = self.profile.next_lower_ndiv(live.ndiv()) else {
            self.active_ndiv = live.ndiv();
            self.current_khz = self.profile.coeff_khz(live);
            return None;
        };
        let st = set_hbm_ndiv_for_profile(io, self.profile, next, &mut delay_us);
        match st {
            HbmUnlockStatus::Unlocked { from, to, .. } => {
                if self.baseline.is_none() {
                    self.baseline = Some(from);
                }
                self.needs_restore = true;
                self.active_ndiv = to.ndiv();
                self.current_khz = self.profile.coeff_khz(to);
            }
            HbmUnlockStatus::AlreadyAtOrAbove { current } => {
                self.active_ndiv = current.ndiv();
                self.current_khz = self.profile.coeff_khz(current);
            }
            HbmUnlockStatus::FailedRolledBack => match survey_hbm_for_profile(io, self.profile) {
                Some(cur) if cur.ndiv() == live.ndiv() => {
                    self.state = HbmSessionState::RolledBack;
                    self.active_ndiv = cur.ndiv();
                    self.current_khz = self.profile.coeff_khz(cur);
                }
                Some(cur) => {
                    // Do not create a new restore obligation when no unrolled-back write occurred,
                    // while preserving any obligation from an earlier tune.
                    self.state = HbmSessionState::ClockUnknown;
                    self.active_ndiv = cur.ndiv();
                    self.current_khz = 0;
                }
                None => {
                    self.state = HbmSessionState::ClockUnknown;
                    self.current_khz = 0;
                }
            },
            HbmUnlockStatus::FailedUnverified { from } => {
                if self.baseline.is_none() {
                    self.baseline = Some(from);
                }
                self.state = HbmSessionState::ClockUnknown;
                self.current_khz = 0;
                self.needs_restore = true;
            }
            HbmUnlockStatus::Skipped => {
                self.state = HbmSessionState::ClockUnknown;
                self.current_khz = 0;
            }
        }
        Some(st)
    }

    /// Restores the factory baseline HBMPLL coefficient on teardown.
    pub fn restore(&mut self, io: &mut impl RegisterIo, mut delay_us: impl FnMut(u32)) -> bool {
        if !self.needs_restore {
            return false;
        }
        let Some(base) = self.baseline else {
            return false;
        };
        if !restore_hbm_for_profile(io, self.profile, base, &mut delay_us) {
            self.state = HbmSessionState::ClockUnknown;
            self.current_khz = 0;
            return false;
        }
        self.active_ndiv = base.ndiv();
        self.current_khz = self.profile.coeff_khz(base);
        self.baseline = None;
        self.needs_restore = false;
        true
    }
}

/// Canonical order- and format-independent 64-bit hash of a `v100_hbm_ndiv_map`
/// byte buffer, treating short `bb:dd.f=val` entries as having `default_domain`
/// so equivalent parsed rewrites (e.g. `81:00.0=81` vs `0000:81:00.0=81` or
/// whitespace/order changes) hash identically while edits to another GPU's value
/// produce a distinct hash.
pub fn hash_bdf_clock_map_bytes_for_domain(spec: &[u8], default_domain: u16) -> u64 {
    let mut acc = 0u64;
    let mut count = 0u64;
    let mut rest = spec;
    while !rest.is_empty() {
        let (entry_raw, next) = match find_byte(rest, b',') {
            Some(pos) => (&rest[..pos], &rest[pos + 1..]),
            None => (rest, &[][..]),
        };
        rest = next;
        let entry = entry_raw.trim_ascii();
        if entry.is_empty() {
            continue;
        }
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        if let Some((dom_opt, b, d, f, val)) = parse_bdf_entry_bytes(entry) {
            let dom = dom_opt.unwrap_or(default_domain);
            // Hash the NDIV value that the consumer applies (clamped to u8::MAX).
            let val = val.min(255);
            let canonical = [
                1u8,
                (dom & 0xff) as u8,
                (dom >> 8) as u8,
                b,
                d,
                f,
                (val & 0xff) as u8,
                ((val >> 8) & 0xff) as u8,
                ((val >> 16) & 0xff) as u8,
                ((val >> 24) & 0xff) as u8,
            ];
            let mut i = 0;
            while i < canonical.len() {
                h ^= u64::from(canonical[i]);
                h = h.wrapping_mul(0x0100_0000_01b3);
                i += 1;
            }
        } else {
            // Preserve unparseable tokens in the hash so edits to malformed entries stay distinct.
            h ^= 0xff;
            h = h.wrapping_mul(0x0100_0000_01b3);
            let mut i = 0;
            while i < entry.len() {
                h ^= u64::from(entry[i]);
                h = h.wrapping_mul(0x0100_0000_01b3);
                i += 1;
            }
        }
        // Finalize per-entry avalanche before commutative accumulation.
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
        h ^= h >> 33;
        acc = acc.wrapping_add(h);
        count += 1;
    }
    acc ^ count.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// Canonical 64-bit hash of a `v100_hbm_ndiv_map` byte buffer assuming PCI domain 0
/// for short `bb:dd.f=val` entries.
pub fn hash_bdf_clock_map_bytes(spec: &[u8]) -> u64 {
    hash_bdf_clock_map_bytes_for_domain(spec, 0)
}

/// Snapshot of the HBM NDIV sysfs parameters as seen by one GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmNdivSnapshot {
    pub ndiv: u8,
    pub map_entry: Option<u8>,
    pub map_hash: u64,
    pub global_gen: u32,
    pub map_gen: u32,
}

/// Per-GPU tracker determining whether a new sysfs write to `v100_hbm_ndiv` or
/// `v100_hbm_ndiv_map` explicitly targeted this GPU (and should therefore clear
/// an active backoff and re-apply even when the requested NDIV equals the
/// previous request).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HbmWriteTracker {
    prev_map_entry: Option<u8>,
    prev_map_hash: u64,
    seen_global_gen: u32,
    seen_map_gen: u32,
}

impl HbmWriteTracker {
    pub const fn new(initial: HbmNdivSnapshot) -> Self {
        Self {
            prev_map_entry: initial.map_entry,
            prev_map_hash: initial.map_hash,
            seen_global_gen: initial.global_gen,
            seen_map_gen: initial.map_gen,
        }
    }

    /// Observe the latest sysfs snapshot and return `true` iff an explicit write
    /// targeted this GPU:
    /// - When governed by a per-BDF map entry (`cur.map_entry.is_some()`), returns
    ///   `true` on a new `map_gen` only if this GPU's entry changed OR the user
    ///   re-wrote the identical map string. Editing another GPU's entry in the
    ///   shared map leaves this GPU's backed-off clock intact.
    /// - When governed by global `v100_hbm_ndiv` (`cur.map_entry.is_none()`),
    ///   returns `true` on a new `global_gen`.
    pub fn observe(&mut self, cur: HbmNdivSnapshot) -> bool {
        let global_wrote = cur.global_gen != self.seen_global_gen;
        let map_wrote = cur.map_gen != self.seen_map_gen;
        let targets_this_gpu = if cur.map_entry.is_some() {
            map_wrote
                && (cur.map_entry != self.prev_map_entry || cur.map_hash == self.prev_map_hash)
        } else {
            global_wrote
        };
        self.prev_map_entry = cur.map_entry;
        self.prev_map_hash = cur.map_hash;
        self.seen_global_gen = cur.global_gen;
        self.seen_map_gen = cur.map_gen;
        targets_this_gpu
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nv_rs_abi::NvStatus;

    struct MockGv100 {
        boot0: u32,
        coeff: [u32; FBPA_COUNT],
        cfg: [u32; FBPA_COUNT],
        num_fbpas: u32,
        fbio_fuse: u32,
        writes: usize,
        read_forbidden: bool,
    }

    impl MockGv100 {
        fn new(ndiv: u8) -> Self {
            let c = HbmCoeff(0x0001_0002 | ((ndiv as u32) << 8)).0;
            Self {
                boot0: BOOT0_GV100,
                coeff: [c; FBPA_COUNT],
                cfg: [CFG_PLL_LOCK; FBPA_COUNT],
                // Tesla V100 under the stock driver: 0x2243c = 0x10, 0x21c14 = 0.
                num_fbpas: 0x10,
                fbio_fuse: 0,
                writes: 0,
                read_forbidden: false,
            }
        }
    }

    impl RegisterIo for MockGv100 {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if is_forbidden_read(offset) {
                self.read_forbidden = true;
                return Err(NvStatus::INVALID_ARGUMENT);
            }
            if offset == PMC_BOOT_0 {
                return Ok(self.boot0);
            }
            if offset == PTOP_SCAL_NUM_FBPAS {
                return Ok(self.num_fbpas);
            }
            if offset == FUSE_OPT_FBIO {
                return Ok(self.fbio_fuse);
            }
            for i in 0..FBPA_COUNT {
                if offset == fbpa_cfg(i) {
                    return Ok(self.cfg[i]);
                }
                if offset == fbpa_coeff(i) {
                    return Ok(self.coeff[i]);
                }
            }
            Ok(0)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.writes += 1;
            if offset == HBMPLL_COEFF_MC {
                // The multicast write reaches the partitions that exist; a fused-off one
                // keeps answering with its bus-error word.
                for c in self.coeff.iter_mut().filter(|c| !is_bus_error(**c)) {
                    *c = value;
                }
            }
            Ok(())
        }
    }

    #[test]
    fn gv100_hbm_unlock_877_to_1053_and_restore() {
        let mut gpu = MockGv100::new(65);
        assert_eq!(HbmCoeff(gpu.coeff[0]).khz(), 877_500);
        let st = unlock_gv100_hbm(&mut gpu, DEFAULT_TARGET_NDIV, |_| {});
        assert_eq!(
            st,
            HbmUnlockStatus::Unlocked {
                from: HbmCoeff(0x0001_4102),
                to: HbmCoeff(0x0001_4e02),
                lock_us: 0,
            }
        );
        assert!(!gpu.read_forbidden);
        assert_eq!(HbmCoeff(gpu.coeff[0]).khz(), 1_053_000);
        assert!(restore_gv100_hbm(&mut gpu, HbmCoeff(0x0001_4102), |_| {}));
        assert_eq!(HbmCoeff(gpu.coeff[0]).khz(), 877_500);
    }

    #[test]
    fn gv100_hbm_leaves_v100s_untouched_and_skips_non_gv100() {
        let mut v100s = MockGv100::new(82);
        assert_eq!(
            unlock_gv100_hbm(&mut v100s, DEFAULT_TARGET_NDIV, |_| {}),
            HbmUnlockStatus::AlreadyAtOrAbove {
                current: HbmCoeff(0x0001_5202),
            }
        );
        assert_eq!(v100s.writes, 0);

        let mut other = MockGv100::new(65);
        other.boot0 = 0x1620_00a1; // TU102
        assert_eq!(
            unlock_gv100_hbm(&mut other, DEFAULT_TARGET_NDIV, |_| {}),
            HbmUnlockStatus::Skipped
        );
        assert_eq!(other.writes, 0);
    }

    #[test]
    fn adaptive_hbm_backoff_ladder_and_bidirectional_step_down() {
        let mut backoff = HbmAutoBackoff::new(82);
        assert_eq!(backoff.on_instability(), Some(78));
        assert_eq!(backoff.on_instability(), Some(74));
        assert_eq!(backoff.on_instability(), Some(70));
        assert_eq!(backoff.on_instability(), Some(67));
        assert_eq!(backoff.on_instability(), Some(65));
        assert_eq!(backoff.on_instability(), None);
        assert_eq!(backoff.backoff_count, 5);

        // User can explicitly override via sysfs (both up and down to stock 0 -> 65).
        assert_eq!(backoff.on_user_request(78), Some(78));
        assert_eq!(backoff.on_user_request(0), Some(65));

        // Issue #260: after backing off from 81 -> 78, polling 81 must preserve backoff,
        // while an explicit sysfs re-write of the *same* 81 must climb back to 81.
        let mut b2 = HbmAutoBackoff::new(81);
        assert_eq!(b2.on_instability(), Some(78));
        assert_eq!(b2.on_user_request(81), None);
        assert_eq!(b2.active_ndiv, 78);
        assert_eq!(b2.on_user_write(81), Some(81));
        assert_eq!(b2.active_ndiv, 81);
        assert_eq!(b2.ceiling_ndiv, 81);
        // Re-writing 81 when already running at 81 is a no-op.
        assert_eq!(b2.on_user_write(81), None);

        // Issue #260: only DRAM/ECC Xids qualify for HBM backoff, not generic MMU/GR Xids.
        for ecc_xid in [48, 63, 64, 94, 95] {
            assert!(is_hbm_ecc_xid(ecc_xid), "expected ECC Xid {ecc_xid}");
        }
        for non_ecc_xid in [0, 8, 13, 31, 32, 43, 45, 79] {
            assert!(
                !is_hbm_ecc_xid(non_ecc_xid),
                "unexpected ECC Xid {non_ecc_xid}"
            );
        }

        // Bidirectional hardware PLL programming: 65 -> 82 -> 67 -> 65.
        let mut gpu = MockGv100::new(65);
        assert!(matches!(
            set_gv100_hbm_ndiv(&mut gpu, 82, |_| {}),
            HbmUnlockStatus::Unlocked { to, .. } if to.ndiv() == 82
        ));
        assert!(matches!(
            set_gv100_hbm_ndiv(&mut gpu, 67, |_| {}),
            HbmUnlockStatus::Unlocked { from, to, .. } if from.ndiv() == 82 && to.ndiv() == 67
        ));
        assert!(matches!(
            set_gv100_hbm_ndiv(&mut gpu, 65, |_| {}),
            HbmUnlockStatus::Unlocked { from, to, .. } if from.ndiv() == 67 && to.ndiv() == 65
        ));
    }

    /// GV100 whose multicast PLL write can be made to misbehave, for the outcome tests.
    struct MockStubbornGv100 {
        gpu: MockGv100,
        /// Writes of this NDIV are dropped: the partitions keep the previous coefficient.
        refuse_ndiv: Option<u8>,
        /// Every write drops `PLL_LOCK` on all partitions for good.
        writes_kill_lock: bool,
    }

    impl MockStubbornGv100 {
        fn new(ndiv: u8) -> Self {
            Self {
                gpu: MockGv100::new(ndiv),
                refuse_ndiv: None,
                writes_kill_lock: false,
            }
        }
    }

    impl RegisterIo for MockStubbornGv100 {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.gpu.read32(offset)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if offset == HBMPLL_COEFF_MC {
                if self.writes_kill_lock {
                    self.gpu.cfg = [0; FBPA_COUNT];
                }
                if self.refuse_ndiv == Some(HbmCoeff(value).ndiv()) {
                    self.gpu.writes += 1;
                    return Ok(());
                }
            }
            self.gpu.write32(offset, value)
        }
    }

    /// Issue #399: the BAR0 words a CMP 100-210 (10de:1df4, 12 GB, three HBM2 stacks) reports.
    /// `0x2243c = 0x10`, FBIO fuse `0x21c14 = 0xf`; partitions 0..=3 answer with a PRI bus
    /// error, 4..=15 are locked (cfg `0x29`) at NDIV 65 (coeff `0x14102`).
    fn cmp_100_210_three_stack() -> MockGv100 {
        let mut gpu = MockGv100::new(65);
        assert_eq!(gpu.coeff[4], 0x0001_4102);
        gpu.fbio_fuse = 0xf;
        gpu.cfg = [0x0000_0029; FBPA_COUNT];
        gpu.cfg[..4].fill(0xbadf_2010);
        gpu.coeff[..4].fill(0xbadf_2010);
        gpu
    }

    #[test]
    fn fbio_enabled_mask_matches_nv030402rm_arithmetic() {
        // Tesla V100 under the stock driver [O]: 0x2243c = 0x10, 0x21c14 = 0.
        assert_eq!(fbio_enabled_mask(0x10, 0), 0xffff);
        // Issue #399 CMP 100-210 [O]: 0x2243c = 0x10, 0x21c14 = 0xf.
        assert_eq!(fbio_enabled_mask(0x10, 0xf), 0xfff0);
        // Only the 16-bit field _nv028950rm returns takes part.
        assert_eq!(fbio_enabled_mask(0x10, 0xffff_000f), 0xfff0);
        assert_eq!(fbio_enabled_mask(0x10, 0xffff), 0);
        // No FBPA reported: stock caches 0 whatever the fuse says.
        assert_eq!(fbio_enabled_mask(0, 0), 0);
        assert_eq!(fbio_enabled_mask(4, 0x1), 0xe);
        // The complement is taken in 32 bits and zero-extended, so counts above 32 keep
        // bits 16..=31 set and never reach bit 32; above 64 nothing is cut.
        assert_eq!(fbio_enabled_mask(32, 0), 0xffff_ffff);
        assert_eq!(fbio_enabled_mask(64, 0), 0xffff_ffff);
        assert_eq!(fbio_enabled_mask(65, 0xf), 0xffff_fff0);
        assert_eq!((PTOP_SCAL_NUM_FBPAS, FUSE_OPT_FBIO), (0x2243c, 0x21c14));
    }

    #[test]
    fn gv100_hbm_survey_and_unlock_skip_fused_off_fbpas() {
        // Issue #399: three-stack CMP 100-210. The survey used to demand all 16 partitions.
        let mut gpu = cmp_100_210_three_stack();
        assert_eq!(
            survey_gv100_hbm_checked(&mut gpu),
            Ok(HbmCoeff(0x0001_4102))
        );
        assert_eq!(gv100_enabled_fbpa_mask(&mut gpu), Some(0xfff0));

        // Unlock, live step and restore run on the 12 enabled partitions: the post-write
        // probe reads FBPA 4, not fused-off FBPA 0, and the lock wait skips FBPA 0..=3.
        let (mut sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert_eq!(
            st,
            HbmUnlockStatus::Unlocked {
                from: HbmCoeff(0x0001_4102),
                to: HbmCoeff(0x0001_5202),
                lock_us: 0,
            }
        );
        assert_eq!(sess.outcome(st), HbmOutcome::Unlocked);
        assert_eq!(sess.current_khz, 1_107_000);
        assert_eq!(gpu.coeff[4..], [0x0001_5202; 12]);
        assert!(matches!(
            sess.on_instability(&mut gpu, |_| {}),
            Some(HbmUnlockStatus::Unlocked { to, .. }) if to.ndiv() == 78
        ));
        assert!(sess.restore(&mut gpu, |_| {}));
        assert_eq!(sess.current_khz, 877_500);
        assert_eq!(gpu.coeff[..4], [0xbadf_2010; 4]);
        assert_eq!(gpu.coeff[4..], [0x0001_4102; 12]);
        assert!(!gpu.read_forbidden);

        // An enabled partition must still be readable, locked and in agreement; the
        // reference coefficient is the first enabled partition's.
        let mut unlocked = cmp_100_210_three_stack();
        unlocked.cfg[4] = 0x0000_0009;
        assert_eq!(
            survey_gv100_hbm_checked(&mut unlocked),
            Err(HbmSurveyFault {
                kind: HbmSurveyFaultKind::PllUnlocked,
                fbpa: 4,
                value: 0x0000_0009,
            })
        );
        let mut split = cmp_100_210_three_stack();
        split.coeff[15] = 0x0001_5202;
        assert_eq!(
            survey_gv100_hbm_checked(&mut split),
            Err(HbmSurveyFault {
                kind: HbmSurveyFaultKind::CoeffMismatch,
                fbpa: 15,
                value: 0x0001_5202,
            })
        );
        let mut dead = cmp_100_210_three_stack();
        dead.cfg[9] = 0xbadf_1100;
        assert_eq!(survey_gv100_hbm(&mut dead), None);

        // Unreadable or out-of-range floorsweep inputs refuse the card before any write.
        for (num_fbpas, fbio_fuse, kind, value) in [
            (0u32, 0u32, HbmSurveyFaultKind::FbpaCountUnusable, 0),
            (17, 0, HbmSurveyFaultKind::FbpaCountUnusable, 17),
            (u32::MAX, 0, HbmSurveyFaultKind::FbpaCountUnusable, u32::MAX),
            (
                0xbadf_1100,
                0,
                HbmSurveyFaultKind::FbpaCountUnusable,
                0xbadf_1100,
            ),
            (
                0x10,
                0xbadf_1100,
                HbmSurveyFaultKind::FbioFuseUnusable,
                0xbadf_1100,
            ),
            (0x10, 0xffff, HbmSurveyFaultKind::FbioFuseUnusable, 0xffff),
        ] {
            let mut gpu = MockGv100::new(65);
            gpu.num_fbpas = num_fbpas;
            gpu.fbio_fuse = fbio_fuse;
            let fault = HbmSurveyFault {
                kind,
                fbpa: HbmSurveyFault::NO_FBPA,
                value,
            };
            assert_eq!(gv100_enabled_fbpa_mask(&mut gpu), None);
            assert_eq!(survey_gv100_hbm_checked(&mut gpu), Err(fault));
            let (sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
            assert_eq!(sess.outcome(st), HbmOutcome::SurveyFailed);
            assert_eq!(sess.survey_fault, Some(fault));
            assert!(!restore_gv100_hbm(&mut gpu, HbmCoeff(0x0001_4102), |_| {}));
            assert_eq!(gpu.writes, 0);
        }

        // A chip reporting fewer partitions is surveyed on those only.
        let mut eight = MockGv100::new(65);
        eight.num_fbpas = 8;
        eight.cfg[8..].fill(0xbadf_2010);
        eight.coeff[8..].fill(0xbadf_2010);
        assert_eq!(gv100_enabled_fbpa_mask(&mut eight), Some(0x00ff));
        assert_eq!(survey_gv100_hbm(&mut eight), Some(HbmCoeff(0x0001_4102)));
    }

    #[test]
    fn gv100_hbm_mask_lost_before_the_target_write_is_not_a_rollback() {
        // FBIO fuse reads: 1 start survey, 2 unlock survey, 3 program_coeff before the target
        // write (fails here: nothing is written and no rollback write is issued), 4 the survey
        // after.
        let mut gpu = MockGlitchGv100::new(FUSE_OPT_FBIO, 3, 4, 0xbadf_1100);
        gpu.gpu.gpu.fbio_fuse = 0xf;
        gpu.gpu.gpu.cfg = [0x0000_0029; FBPA_COUNT];
        gpu.gpu.gpu.cfg[..4].fill(0xbadf_2010);
        gpu.gpu.gpu.coeff[..4].fill(0xbadf_2010);
        let (sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert_eq!(st, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(sess.outcome(st), HbmOutcome::SurveyFailed);
        assert_eq!(
            sess.survey_fault,
            Some(HbmSurveyFault {
                kind: HbmSurveyFaultKind::FbioFuseUnusable,
                fbpa: HbmSurveyFault::NO_FBPA,
                value: 0xbadf_1100,
            })
        );
        // Neither target nor rollback wrote: the PLL stays completely untouched.
        assert_eq!(gpu.gpu.gpu.writes, 0);
        assert_eq!(gpu.gpu.gpu.coeff[4..], [0x0001_4102; 12]);
        assert_eq!(sess.current_khz, 877_500);
    }

    #[test]
    fn gv100_hbm_restore_uses_cached_mask_when_fuse_read_glitches_but_honors_canary() {
        let mut gpu = cmp_100_210_three_stack();
        let (mut sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert!(matches!(st, HbmUnlockStatus::Unlocked { .. }));
        assert_eq!(sess.enabled_fbpa_mask, Some(0xfff0));
        assert_eq!(gpu.coeff[4..], [0x0001_5202; 12]);

        // Even if FUSE_OPT_FBIO or PTOP_SCAL_NUM_FBPAS reads back a PRI error while tuned,
        // live ECC backoff (on_instability) and sysfs return to baseline (on_user_write(0))
        // fall back to the cached floorsweep mask instead of stranding the elevated clock.
        gpu.fbio_fuse = 0xbadf_1100;
        gpu.num_fbpas = 0xbadf_2010;
        let stepped = sess.on_instability(&mut gpu, |_| {});
        assert!(matches!(
            stepped,
            Some(HbmUnlockStatus::Unlocked { to, .. }) if to.ndiv() == 78
        ));
        assert_eq!(sess.state, HbmSessionState::Ready);
        assert_eq!(sess.current_khz, 1_053_000);
        assert_eq!(gpu.coeff[4..], [0x0001_4e02; 12]);

        let returned = sess.on_user_write(&mut gpu, 0, |_| {});
        assert!(matches!(
            returned,
            Some(HbmUnlockStatus::Unlocked { to, .. }) if to.ndiv() == 65
        ));
        assert_eq!(sess.state, HbmSessionState::Ready);
        assert_eq!(sess.current_khz, 877_500);
        assert_eq!(gpu.coeff[4..], [0x0001_4102; 12]);

        // Re-raise with healthy fuses, then verify teardown restore() under a fuse glitch.
        gpu.fbio_fuse = 0xf;
        gpu.num_fbpas = FBPA_COUNT as u32;
        assert!(matches!(
            sess.on_user_write(&mut gpu, 82, |_| {}),
            Some(HbmUnlockStatus::Unlocked { to, .. }) if to.ndiv() == 82
        ));
        gpu.fbio_fuse = 0xbadf_1100;
        gpu.num_fbpas = 0xbadf_2010;
        assert!(sess.restore(&mut gpu, |_| {}));
        assert_eq!(gpu.coeff[4..], [0x0001_4102; 12]);
        assert_eq!(sess.current_khz, 877_500);
        assert_eq!(sess.survey_fault, None);

        // If PMC_BOOT_0 fails the canary, restore() still refuses without writing.
        gpu.boot0 = 0xffff_ffff;
        let writes_before = gpu.writes;
        assert!(!sess.restore(&mut gpu, |_| {}));
        assert_eq!(gpu.writes, writes_before);
        assert_eq!(sess.state, HbmSessionState::ClockUnknown);
        assert_eq!(
            sess.survey_fault,
            Some(HbmSurveyFault {
                kind: HbmSurveyFaultKind::CanaryMismatch,
                fbpa: HbmSurveyFault::NO_FBPA,
                value: 0xffff_ffff,
            })
        );
    }

    #[test]
    fn hbm_survey_reports_the_first_failed_check() {
        let mut ok = MockGv100::new(65);
        assert_eq!(survey_gv100_hbm_checked(&mut ok), Ok(HbmCoeff(0x0001_4102)));

        // FBPA 0..=3 do not answer but the fuse leaves them enabled: refused at FBPA 0.
        let mut swept = cmp_100_210_three_stack();
        swept.fbio_fuse = 0;
        assert_eq!(
            survey_gv100_hbm_checked(&mut swept),
            Err(HbmSurveyFault {
                kind: HbmSurveyFaultKind::CfgUnreadable,
                fbpa: 0,
                value: 0xbadf_2010,
            })
        );
        assert_eq!(survey_gv100_hbm(&mut swept), None);

        let mut coeff_bad = MockGv100::new(65);
        coeff_bad.coeff[9] = 0xbadf_1100;
        assert_eq!(
            survey_gv100_hbm_checked(&mut coeff_bad),
            Err(HbmSurveyFault {
                kind: HbmSurveyFaultKind::CoeffUnreadable,
                fbpa: 9,
                value: 0xbadf_1100,
            })
        );

        let mut unlocked = MockGv100::new(65);
        unlocked.cfg[7] = 0x0000_0009;
        assert_eq!(
            survey_gv100_hbm_checked(&mut unlocked),
            Err(HbmSurveyFault {
                kind: HbmSurveyFaultKind::PllUnlocked,
                fbpa: 7,
                value: 0x0000_0009,
            })
        );

        let mut split = MockGv100::new(65);
        split.coeff[15] = 0x0001_5202;
        assert_eq!(
            survey_gv100_hbm_checked(&mut split),
            Err(HbmSurveyFault {
                kind: HbmSurveyFaultKind::CoeffMismatch,
                fbpa: 15,
                value: 0x0001_5202,
            })
        );

        let mut other = MockGv100::new(65);
        other.boot0 = 0x1620_00a1; // TU102
        assert_eq!(
            survey_gv100_hbm_checked(&mut other),
            Err(HbmSurveyFault {
                kind: HbmSurveyFaultKind::CanaryMismatch,
                fbpa: HbmSurveyFault::NO_FBPA,
                value: 0x1620_00a1,
            })
        );
        let mut no_count = MockGv100::new(65);
        no_count.num_fbpas = 0;
        assert_eq!(
            survey_gv100_hbm_checked(&mut no_count),
            Err(HbmSurveyFault {
                kind: HbmSurveyFaultKind::FbpaCountUnusable,
                fbpa: HbmSurveyFault::NO_FBPA,
                value: 0,
            })
        );

        let mut all_fused = MockGv100::new(65);
        all_fused.fbio_fuse = 0xffff;
        assert_eq!(
            survey_gv100_hbm_checked(&mut all_fused),
            Err(HbmSurveyFault {
                kind: HbmSurveyFaultKind::FbioFuseUnusable,
                fbpa: HbmSurveyFault::NO_FBPA,
                value: 0xffff,
            })
        );
        for gpu in [
            &ok, &swept, &coeff_bad, &unlocked, &split, &other, &no_count, &all_fused,
        ] {
            assert_eq!(gpu.writes, 0);
            assert!(!gpu.read_forbidden);
        }
    }

    #[test]
    fn hbm_session_outcome_names_every_start_and_step_result() {
        // Values are shared with nv_rs_hbm_clock_outcome_log in kernel-open/nvidia/gpu_owner.c.
        assert_eq!(HbmOutcome::Disabled as u32, 0);
        assert_eq!(HbmOutcome::NonStockPll as u32, 1);
        assert_eq!(HbmOutcome::AlreadyAtTarget as u32, 2);
        assert_eq!(HbmOutcome::Unlocked as u32, 3);
        assert_eq!(HbmOutcome::SurveyFailed as u32, 4);
        assert_eq!(HbmOutcome::RolledBack as u32, 5);
        assert_eq!(HbmOutcome::ClockUnknown as u32, 6);
        assert_eq!(HbmOutcome::WriteInhibited as u32, 7);
        assert_eq!(HbmSurveyFaultKind::CanaryMismatch as u32, 1);
        assert_eq!(HbmSurveyFaultKind::CfgUnreadable as u32, 2);
        assert_eq!(HbmSurveyFaultKind::CoeffUnreadable as u32, 3);
        assert_eq!(HbmSurveyFaultKind::PllUnlocked as u32, 4);
        assert_eq!(HbmSurveyFaultKind::CoeffMismatch as u32, 5);
        assert_eq!(HbmSurveyFaultKind::FbpaCountUnusable as u32, 6);
        assert_eq!(HbmSurveyFaultKind::FbioFuseUnusable as u32, 7);

        // Issue #399: with FBPA 0..=3 unreadable while the fuse leaves them enabled, the start
        // fails in the survey, for a requested target and for the default 0 alike, and the
        // session carries the reason. Before, this start and a PLL that would not lock were
        // the same silent `FailedRolledBack`.
        for target in [82u8, 0u8] {
            let mut swept = cmp_100_210_three_stack();
            swept.fbio_fuse = 0;
            let (sess, st) = HbmSession::begin(&mut swept, target, |_| {});
            assert_eq!(st, HbmUnlockStatus::FailedRolledBack);
            assert_eq!(sess.outcome(st), HbmOutcome::SurveyFailed);
            assert_eq!(
                sess.survey_fault,
                Some(HbmSurveyFault {
                    kind: HbmSurveyFaultKind::CfgUnreadable,
                    fbpa: 0,
                    value: 0xbadf_2010,
                })
            );
            assert_eq!(sess.current_khz, 0);
            assert!(sess.write_inhibited());
            assert_eq!(swept.writes, 0);
        }

        // No target: baseline surveyed, nothing written.
        let mut gpu = MockGv100::new(65);
        let (sess, st) = HbmSession::begin(&mut gpu, 0, |_| {});
        assert_eq!(sess.outcome(st), HbmOutcome::Disabled);
        assert_eq!(
            (sess.current_khz, sess.survey_fault, gpu.writes),
            (877_500, None, 0)
        );

        // Verified unlock.
        let mut gpu = MockGv100::new(65);
        let (sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert_eq!(sess.outcome(st), HbmOutcome::Unlocked);

        // V100S already at 1107 MHz.
        let mut gpu = MockGv100::new(82);
        let (sess, st) = HbmSession::begin(&mut gpu, 78, |_| {});
        assert_eq!(sess.outcome(st), HbmOutcome::AlreadyAtTarget);
        assert_eq!((sess.current_khz, gpu.writes), (1_107_000, 0));

        // Target requested but the PLL is not at a stock M divider.
        let mut gpu = MockGv100::new(65);
        gpu.coeff = [0x0001_4103; FBPA_COUNT];
        let (sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert_eq!(st, HbmUnlockStatus::Skipped);
        assert_eq!(sess.outcome(st), HbmOutcome::NonStockPll);
        assert_eq!(gpu.writes, 0);

        // The PLL does not take NDIV 82 and is verified back at 877.5 MHz.
        let mut gpu = MockStubbornGv100::new(65);
        gpu.refuse_ndiv = Some(82);
        let (mut sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert_eq!(st, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(sess.state, HbmSessionState::RolledBack);
        assert_eq!(sess.outcome(st), HbmOutcome::RolledBack);
        assert_eq!((sess.current_khz, sess.survey_fault), (877_500, None));
        // A later request is dropped by the write-inhibit; step_to reports it as such.
        assert!(sess.on_user_write(&mut gpu, 78, |_| {}).is_none());
        let st = sess.step_to(&mut gpu, 78, |_| {});
        assert_eq!(st, HbmUnlockStatus::Skipped);
        assert_eq!(sess.outcome(st), HbmOutcome::WriteInhibited);

        // The write loses PLL lock and the rollback cannot be verified.
        let mut gpu = MockStubbornGv100::new(65);
        gpu.writes_kill_lock = true;
        let (sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert!(matches!(st, HbmUnlockStatus::FailedUnverified { .. }));
        assert_eq!(sess.outcome(st), HbmOutcome::ClockUnknown);
        assert_eq!(sess.current_khz, 0);

        // A live step from a healthy session that rolls back is named the same way.
        let mut gpu = MockStubbornGv100::new(65);
        let (mut sess, _) = HbmSession::begin(&mut gpu, 0, |_| {});
        gpu.refuse_ndiv = Some(80);
        let st = sess
            .on_user_write(&mut gpu, 80, |_| {})
            .expect("step attempted");
        assert_eq!(sess.outcome(st), HbmOutcome::RolledBack);
        assert_eq!(sess.current_khz, 877_500);
    }

    /// [`MockStubbornGv100`] that answers `bad_value` for reads number `bad_from..bad_until`
    /// (counted from 1) of one watched register, to fail a chosen read of a session step.
    struct MockGlitchGv100 {
        gpu: MockStubbornGv100,
        watch: u32,
        watch_reads: usize,
        bad_from: usize,
        bad_until: usize,
        bad_value: u32,
    }

    impl MockGlitchGv100 {
        fn new(watch: u32, bad_from: usize, bad_until: usize, bad_value: u32) -> Self {
            Self {
                gpu: MockStubbornGv100::new(65),
                watch,
                watch_reads: 0,
                bad_from,
                bad_until,
                bad_value,
            }
        }
    }

    impl RegisterIo for MockGlitchGv100 {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if offset == self.watch {
                self.watch_reads += 1;
                if (self.bad_from..self.bad_until).contains(&self.watch_reads) {
                    return Ok(self.bad_value);
                }
            }
            self.gpu.read32(offset)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.gpu.write32(offset, value)
        }
    }

    fn pll_unlocked(fbpa: u8) -> HbmSurveyFault {
        HbmSurveyFault {
            kind: HbmSurveyFaultKind::PllUnlocked,
            fbpa,
            value: 0x0000_0009,
        }
    }

    #[test]
    fn hbm_verified_rollback_survives_a_later_survey_failure() {
        assert_eq!(HbmOutcome::RolledBackSurveyLost as u32, 8);

        // A verified rollback stays a verified rollback when the survey after it fails.
        // FBPA 5 cfg reads: 1 start survey, 2 unlock survey, 3 lock wait + 4 readback at
        // NDIV 82 (refused), 5 lock wait + 6 readback of the rollback, 7 the survey after.
        let mut gpu = MockGlitchGv100::new(fbpa_cfg(5), 7, usize::MAX, 0x0000_0009);
        gpu.gpu.refuse_ndiv = Some(82);
        let (sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert_eq!(st, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(gpu.gpu.gpu.writes, 2);
        assert_eq!(HbmCoeff(gpu.gpu.gpu.coeff[0]).ndiv(), 65);
        assert_ne!(sess.outcome(st), HbmOutcome::ClockUnknown);
        assert_eq!(sess.outcome(st), HbmOutcome::RolledBackSurveyLost);
        assert_eq!(sess.survey_fault, Some(pll_unlocked(5)));
        // The live clock is unknown after that later failure, and writes stay inhibited.
        assert_eq!(
            (sess.state, sess.current_khz),
            (HbmSessionState::ClockUnknown, 0)
        );

        // A live step whose rollback is verified but whose survey after it fails.
        // FBPA 5 cfg reads: 1 start, 2 step survey, 3-4 NDIV 80 refused, 5-6 rollback, 7 after.
        let mut gpu = MockGlitchGv100::new(fbpa_cfg(5), 7, usize::MAX, 0x0000_0009);
        let (mut sess, _) = HbmSession::begin(&mut gpu, 0, |_| {});
        gpu.gpu.refuse_ndiv = Some(80);
        let st = sess
            .on_user_write(&mut gpu, 80, |_| {})
            .expect("step attempted");
        assert_eq!(gpu.gpu.gpu.writes, 2);
        assert_ne!(sess.outcome(st), HbmOutcome::ClockUnknown);
        assert_eq!(sess.outcome(st), HbmOutcome::RolledBackSurveyLost);
        assert_eq!(sess.survey_fault, Some(pll_unlocked(5)));
        assert_eq!(
            (sess.state, sess.current_khz),
            (HbmSessionState::ClockUnknown, 0)
        );
    }

    #[test]
    fn hbm_survey_refusal_before_a_write_is_not_a_rollback() {
        // The survey inside the unlock refuses the card before any write. That is a survey
        // failure, not a rollback, whether the survey after it passes (read 3 good) ...
        let mut gpu = MockGlitchGv100::new(fbpa_cfg(5), 2, 3, 0x0000_0009);
        let (sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert_eq!(st, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(gpu.gpu.gpu.writes, 0);
        assert_eq!(sess.outcome(st), HbmOutcome::SurveyFailed);
        assert_eq!(sess.survey_fault, Some(pll_unlocked(5)));
        assert_eq!(
            (sess.state, sess.current_khz),
            (HbmSessionState::SurveyFailed, 877_500)
        );
        assert_eq!(sess.baseline, Some(HbmCoeff(0x0001_4102)));
        assert!(sess.write_inhibited());
        // ... or fails too.
        let mut gpu = MockGlitchGv100::new(fbpa_cfg(5), 2, usize::MAX, 0x0000_0009);
        let (sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert_eq!(gpu.gpu.gpu.writes, 0);
        assert_eq!(sess.outcome(st), HbmOutcome::SurveyFailed);
        assert_eq!(sess.survey_fault, Some(pll_unlocked(5)));
        assert_eq!(
            (sess.state, sess.current_khz),
            (HbmSessionState::SurveyFailed, 0)
        );

        // Same for a live step: start (read 1) is fine, the step's survey (read 2) is not.
        let mut gpu = MockGlitchGv100::new(fbpa_cfg(5), 2, 3, 0x0000_0009);
        let (mut sess, st) = HbmSession::begin(&mut gpu, 0, |_| {});
        assert_eq!(sess.outcome(st), HbmOutcome::Disabled);
        let st = sess
            .on_user_write(&mut gpu, 80, |_| {})
            .expect("step attempted");
        assert_eq!(st, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(gpu.gpu.gpu.writes, 0);
        assert_eq!(sess.outcome(st), HbmOutcome::SurveyFailed);
        assert_eq!(sess.survey_fault, Some(pll_unlocked(5)));
        assert_eq!(
            (sess.state, sess.current_khz),
            (HbmSessionState::SurveyFailed, 877_500)
        );
    }

    #[test]
    fn hbm_canary_refusal_before_the_target_write_is_not_a_rollback() {
        let canary = Some(HbmSurveyFault {
            kind: HbmSurveyFaultKind::CanaryMismatch,
            fbpa: HbmSurveyFault::NO_FBPA,
            value: u32::MAX,
        });
        // PMC_BOOT_0 reads: 1-2 start survey, 3 unlock canary, 4-5 unlock survey, 6 the
        // canary just before the NDIV 82 write (fails once), 7-10 the rollback to NDIV 65
        // (canary, canary after the write, readback survey), 11-12 the survey after.
        // NDIV 82 was never written, so the verified rollback must not be logged as one.
        let mut gpu = MockGlitchGv100::new(PMC_BOOT_0, 6, 7, u32::MAX);
        let (sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert_eq!(st, HbmUnlockStatus::FailedRolledBack);
        assert_eq!((gpu.watch_reads, gpu.gpu.gpu.writes), (12, 1));
        assert_eq!(HbmCoeff(gpu.gpu.gpu.coeff[0]).ndiv(), 65);
        assert_ne!(sess.outcome(st), HbmOutcome::RolledBack);
        assert_eq!(sess.outcome(st), HbmOutcome::SurveyFailed);
        assert_eq!(sess.survey_fault, canary);
        assert_eq!(
            (sess.state, sess.current_khz),
            (HbmSessionState::SurveyFailed, 877_500)
        );

        // Same for a live step: reads 1-2 start survey, 3-4 step survey, 5 the canary just
        // before the NDIV 80 write (fails once). Live steps skip the unnecessary rollback
        // on a pre-write canary refusal, leaving the PLL untouched (0 writes) and the
        // follow-up survey confirming the unchanged baseline clock.
        let mut gpu = MockGlitchGv100::new(PMC_BOOT_0, 5, 6, u32::MAX);
        let (mut sess, _) = HbmSession::begin(&mut gpu, 0, |_| {});
        let st = sess
            .on_user_write(&mut gpu, 80, |_| {})
            .expect("step attempted");
        assert_eq!(st, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(gpu.gpu.gpu.writes, 0);
        assert_ne!(sess.outcome(st), HbmOutcome::RolledBack);
        assert_eq!(sess.outcome(st), HbmOutcome::SurveyFailed);
        assert_eq!(sess.survey_fault, canary);
        assert_eq!(
            (sess.state, sess.current_khz),
            (HbmSessionState::SurveyFailed, 877_500)
        );
    }

    #[test]
    fn hbm_skip_on_a_failed_canary_is_not_a_non_stock_pll() {
        assert_eq!(HbmOutcome::CanaryFailed as u32, 9);
        // The start survey reads a stock coefficient (canary reads 1 and 2), then the
        // unlock's own canary read (3) fails. The PLL is stock; the skip is a canary failure.
        let mut gpu = MockGlitchGv100::new(PMC_BOOT_0, 3, 4, u32::MAX);
        let (sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert_eq!(st, HbmUnlockStatus::Skipped);
        assert_eq!((gpu.watch_reads, gpu.gpu.gpu.writes), (3, 0));
        assert_ne!(sess.outcome(st), HbmOutcome::NonStockPll);
        assert_eq!(sess.outcome(st), HbmOutcome::CanaryFailed);
        assert_eq!(
            sess.survey_fault,
            Some(HbmSurveyFault {
                kind: HbmSurveyFaultKind::CanaryMismatch,
                fbpa: HbmSurveyFault::NO_FBPA,
                value: u32::MAX,
            })
        );
        assert_eq!(
            (sess.state, sess.current_khz),
            (HbmSessionState::Ready, 877_500)
        );

        // A coefficient the unlock rejects is still NonStockPll, with no fault recorded, and
        // a fault from an earlier step does not leak into the next one.
        let mut gpu = MockGlitchGv100::new(PMC_BOOT_0, 3, 4, u32::MAX);
        let (mut sess, _) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert!(sess.survey_fault.is_some());
        gpu.gpu.gpu.coeff = [0x0001_4103; FBPA_COUNT];
        let st = sess.step_to(&mut gpu, 80, |_| {});
        assert_eq!(st, HbmUnlockStatus::Skipped);
        assert_eq!(sess.outcome(st), HbmOutcome::NonStockPll);
        assert_eq!(sess.survey_fault, None);

        // A refused baseline restoration (`v100_hbm_ndiv = 0` after a rejected request) is
        // reported as the refusal, not as Disabled: start at MDIV 3 / NDIV 65, request 80
        // (rejected, but it moves the active NDIV), then 0 (restore to 65, also rejected).
        let mut gpu = MockGv100::new(65);
        gpu.coeff = [0x0001_4103; FBPA_COUNT];
        let (mut sess, st) = HbmSession::begin(&mut gpu, 0, |_| {});
        assert_eq!(sess.outcome(st), HbmOutcome::Disabled);
        let st = sess
            .on_user_write(&mut gpu, 80, |_| {})
            .expect("step attempted");
        assert_eq!(st, HbmUnlockStatus::Skipped);
        assert_eq!(sess.outcome(st), HbmOutcome::NonStockPll);
        let st = sess
            .on_user_write(&mut gpu, 0, |_| {})
            .expect("baseline restoration attempted");
        assert_eq!(st, HbmUnlockStatus::Skipped);
        assert_eq!(sess.target_ndiv, 65);
        assert_eq!(sess.outcome(st), HbmOutcome::NonStockPll);
        assert_eq!(gpu.writes, 0);
    }

    #[test]
    fn hbm_session_survey_backoff_inhibit_and_fbpa_ecc_poll() {
        // 1. Normal session: survey 65 -> unlock 82 -> instability step-down 78 -> verified restore 65.
        let mut gpu = MockGv100::new(65);
        let (mut sess, st) = HbmSession::begin(&mut gpu, 82, |_| {});
        assert_eq!(sess.state, HbmSessionState::Ready);
        assert_eq!(sess.current_khz, 1_107_000);
        assert!(matches!(st, HbmUnlockStatus::Unlocked { to, .. } if to.ndiv() == 82));
        let st2 = sess.on_instability(&mut gpu, |_| {});
        assert!(matches!(st2, Some(HbmUnlockStatus::Unlocked { to, .. }) if to.ndiv() == 78));
        assert_eq!(sess.current_khz, 1_053_000);
        // Polling the same requested NDIV preserves backoff; explicit sysfs re-write climbs back.
        assert!(sess.on_user_request(&mut gpu, 82, |_| {}).is_none());
        let st_reapply = sess.on_user_write(&mut gpu, 82, |_| {});
        assert!(matches!(
            st_reapply,
            Some(HbmUnlockStatus::Unlocked { from, to, .. }) if from.ndiv() == 78 && to.ndiv() == 82
        ));
        assert_eq!(sess.current_khz, 1_107_000);
        // Re-writing 82 while already at 82 is a no-op.
        assert!(sess.on_user_write(&mut gpu, 82, |_| {}).is_none());
        assert!(sess.restore(&mut gpu, |_| {}));
        assert_eq!(sess.current_khz, 877_500);

        // 1b. Non-65 surveyed hardware baseline is restored verbatim when user writes 0.
        let mut custom_gpu = MockGv100::new(66);
        let (mut custom_sess, _) = HbmSession::begin(&mut custom_gpu, 80, |_| {});
        assert_eq!(custom_sess.current_khz, 1_080_000);
        let st_zero = custom_sess.on_user_request(&mut custom_gpu, 0, |_| {});
        assert!(matches!(
            st_zero,
            Some(HbmUnlockStatus::Unlocked { to, .. }) if to.ndiv() == 66
        ));
        assert_eq!(custom_sess.current_khz, 891_000);

        // 2. Survey failure enters SurveyFailed with write-inhibit and current_khz == 0.
        let mut bad = MockGv100::new(65);
        bad.cfg[0] = 0; // unlocked PLL -> survey_gv100_hbm returns None
        let (mut bad_sess, _) = HbmSession::begin(&mut bad, 82, |_| {});
        assert_eq!(bad_sess.state, HbmSessionState::SurveyFailed);
        assert!(bad_sess.write_inhibited());
        assert_eq!(bad_sess.current_khz, 0);
        let writes_before = bad.writes;
        assert!(bad_sess.on_user_request(&mut bad, 78, |_| {}).is_none());
        assert!(bad_sess.on_instability(&mut bad, |_| {}).is_none());
        assert_eq!(bad.writes, writes_before);

        // 3. FBPA ECC register polling skips 0xbadf partitions and sums both subpartitions
        //    at exact GV100 offsets: +0x478/+0x47c status, +0x480/+0x484 SEC, +0x488/+0x48c DED.
        assert_eq!(FBPA_ECC_STATUS_OFF, 0x0478);
        assert_eq!(FBPA_ECC_SEC_COUNT_OFF, 0x0480);
        assert_eq!(FBPA_ECC_DED_COUNT_OFF, 0x0488);
        struct MockEcc {
            sbe: [[u32; 2]; FBPA_COUNT],
            dbe: [[u32; 2]; FBPA_COUNT],
            floorswept_mask: u16,
        }
        impl RegisterIo for MockEcc {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset >= FBPA_ECC_BASE {
                    let idx = ((offset - FBPA_ECC_BASE) / FBPA_ECC_STRIDE) as usize;
                    let reg = (offset - FBPA_ECC_BASE) % FBPA_ECC_STRIDE;
                    if idx < FBPA_COUNT {
                        if (self.floorswept_mask & (1u16 << idx)) != 0 {
                            return Ok(0xbadf_5040);
                        }
                        return Ok(match reg {
                            0x0478 | 0x047c => 0x0000_0002,
                            0x0480 => self.sbe[idx][0],
                            0x0484 => self.sbe[idx][1],
                            0x0488 => self.dbe[idx][0],
                            0x048c => self.dbe[idx][1],
                            _ => 0,
                        });
                    }
                }
                Ok(0)
            }
            fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
                Ok(())
            }
        }
        let mut mock_ecc = MockEcc {
            sbe: [[0; 2]; FBPA_COUNT],
            dbe: [[0; 2]; FBPA_COUNT],
            floorswept_mask: 1u16 << 15,
        };
        mock_ecc.sbe[0][0] = 3;
        mock_ecc.sbe[6][0] = 137;
        mock_ecc.sbe[6][1] = 2;
        mock_ecc.sbe[7][0] = 5;
        mock_ecc.dbe[7][1] = 1;
        mock_ecc.sbe[15][0] = 99; // floorswept -> ignored
        let snap = poll_gv100_fbpa_ecc(&mut mock_ecc);
        assert_eq!(snap.valid_partitions, 15);
        assert_eq!(snap.total_sbe, 147);
        assert_eq!(snap.total_dbe, 1);
        assert_eq!(snap.per_fbpa_sbe[0], 3);
        assert_eq!(snap.per_fbpa_sbe[6], 139);
        assert_eq!(snap.per_fbpa_sbe[7], 5);
        assert_eq!(snap.per_fbpa_dbe[7], 1);
        assert_eq!(snap.per_fbpa_sbe[15], 0);
    }

    #[test]
    fn per_bdf_clock_override_parses_full_and_short_bdfs() {
        let spec = "0000:81:00.0=67, 82:00.0=82, 0001:b3:00.0=0, bogus, 81:00.1=74";
        assert_eq!(parse_bdf_clock_override(spec, 0, 0x81, 0, 0), Some(67));
        assert_eq!(parse_bdf_clock_override(spec, 0, 0x82, 0, 0), Some(82));
        assert_eq!(parse_bdf_clock_override(spec, 1, 0xb3, 0, 0), Some(0));
        assert_eq!(parse_bdf_clock_override(spec, 0, 0xb3, 0, 0), None);
        assert_eq!(parse_bdf_clock_override(spec, 0, 0x81, 0, 1), Some(74));
        assert_eq!(parse_bdf_clock_override(spec, 0, 0xc1, 0, 0), None);
        assert_eq!(parse_bdf_clock_override("", 0, 0x81, 0, 0), None);
    }

    struct MockMultiGenHbm {
        boot0: u32,
        profile: &'static HbmArchProfile,
        plm: u32,
        coeff: [u32; 16],
        cfg: [u32; 16],
        writes: usize,
        last_write_reg: u32,
        inject_all_ones_cfg_after_write: bool,
        inject_all_ones_cfg_on_write: Option<usize>,
    }

    impl MockMultiGenHbm {
        fn new(boot0: u32, profile: &'static HbmArchProfile, ndiv: u8, plm: u32) -> Self {
            let c = ((profile.expected_pldiv as u32) << 16)
                | ((ndiv as u32) << 8)
                | (profile.expected_mdiv as u32);
            Self {
                boot0,
                profile,
                plm,
                coeff: [c; 16],
                cfg: [CFG_PLL_LOCK; 16],
                writes: 0,
                last_write_reg: 0,
                inject_all_ones_cfg_after_write: false,
                inject_all_ones_cfg_on_write: None,
            }
        }
    }

    impl RegisterIo for MockMultiGenHbm {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if is_forbidden_read(offset) {
                panic!("forbidden multicast PRI read at 0x{offset:x}");
            }
            if offset == PMC_BOOT_0 {
                return Ok(self.boot0);
            }
            if self.profile.plm_reg == Some(offset) {
                return Ok(self.plm);
            }
            for &site in self.profile.sites {
                if offset == self.profile.site_cfg(site) {
                    if (self.inject_all_ones_cfg_after_write && self.writes > 0)
                        || self.inject_all_ones_cfg_on_write == Some(self.writes)
                    {
                        return Ok(u32::MAX);
                    }
                    return Ok(self.cfg[site as usize]);
                }
                if offset == self.profile.site_coeff(site) {
                    return Ok(self.coeff[site as usize]);
                }
            }
            Ok(0)
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.writes += 1;
            self.last_write_reg = offset;
            if offset == self.profile.coeff_write_reg {
                for &site in self.profile.sites {
                    self.coeff[site as usize] = value;
                }
            }
            Ok(())
        }
    }

    #[test]
    fn profile_selection_matches_gp100_gv100_ga100_and_rejects_others() {
        assert_eq!(
            profile_for_boot0(0x1300_00a1).map(|p| p.arch),
            Some(HbmArch::Gp100)
        );
        assert_eq!(
            profile_for_boot0(0x1400_00a1).map(|p| p.arch),
            Some(HbmArch::Gv100)
        );
        assert_eq!(
            profile_for_boot0(0x1700_00a1).map(|p| p.arch),
            Some(HbmArch::Ga100)
        );
        assert_eq!(profile_for_boot0(0x1320_00a1), None); // GP102 GDDR5X
        assert_eq!(profile_for_boot0(0x1720_00a1), None); // GA102 GDDR6X
        assert_eq!(profile_for_boot0(u32::MAX), None);
    }

    #[test]
    fn gp100_p100_unlock_backoff_and_restore_use_4_sites_and_broadcast_reg() {
        let mut mock = MockMultiGenHbm::new(0x1300_00a1, &PROFILE_GP100, GP100_STOCK_NDIV, 0);
        let base = survey_hbm_for_profile(&mut mock, &PROFILE_GP100).unwrap();
        assert_eq!(base.ndiv(), 53);
        assert_eq!(base.khz(), 715_500); // 715.5 MHz

        let (mut sess, st) = MultiGenHbmSession::begin(&mut mock, &PROFILE_GP100, 62, |_| {});
        assert!(matches!(st, HbmUnlockStatus::Unlocked { to, .. } if to.ndiv() == 62));
        assert_eq!(mock.last_write_reg, GP100_HBMPLL_COEFF_BC);
        assert_eq!(sess.active_ndiv, 62);
        assert_eq!(sess.current_khz, 837_000); // 837.0 MHz

        // Backoff steps down ladder 62 -> 58.
        let step = sess.step_down_on_instability(&mut mock, |_| {}).unwrap();
        assert!(matches!(step, HbmUnlockStatus::Unlocked { to, .. } if to.ndiv() == 58));
        assert_eq!(sess.active_ndiv, 58);

        // Teardown restores exact stock 715.5 MHz (NDIV 53).
        assert!(sess.restore(&mut mock, |_| {}));
        assert_eq!(sess.active_ndiv, 53);
        assert_eq!(sess.current_khz, 715_500);
    }

    #[test]
    fn ga100_rejects_closed_plm_and_unlocks_when_plm_write_l0_open() {
        // Stock GA100 with closed PLM (0xFFFF_FFCF -> bit 4 = 0): zero writes!
        let mut closed =
            MockMultiGenHbm::new(0x1700_00a1, &PROFILE_GA100, GA100_STOCK_NDIV, 0xffff_ffcf);
        assert_eq!(
            check_plm_writable(&mut closed, &PROFILE_GA100),
            HbmPlmStatus::Closed {
                raw_plm: 0xffff_ffcf
            }
        );
        let st = set_hbm_ndiv_for_profile(&mut closed, &PROFILE_GA100, 70, |_| {});
        assert_eq!(st, HbmUnlockStatus::Skipped);
        assert_eq!(closed.writes, 0);

        // Unlocked GA100 (CMP 170HX PLM 0xFFFF_FFDF -> bit 4 = 1): 1728 -> 1890 MHz!
        let mut open =
            MockMultiGenHbm::new(0x1700_00a1, &PROFILE_GA100, GA100_STOCK_NDIV, 0xffff_ffdf);
        let base = survey_hbm_for_profile(&mut open, &PROFILE_GA100).unwrap();
        assert_eq!(base.ndiv(), 64);
        assert_eq!(base.khz(), 1_728_000);

        let (mut sess, st2) = MultiGenHbmSession::begin(&mut open, &PROFILE_GA100, 70, |_| {});
        assert!(matches!(st2, HbmUnlockStatus::Unlocked { to, .. } if to.ndiv() == 70));
        assert_eq!(open.last_write_reg, HBMPLL_COEFF_MC);
        assert_eq!(sess.current_khz, 1_890_000);

        assert!(sess.restore(&mut open, |_| {}));
        assert_eq!(sess.active_ndiv, 64);
        assert_eq!(sess.current_khz, 1_728_000);
    }

    #[test]
    fn ga100_all_ones_false_lock_distinguishes_verified_and_unverified_rollback() {
        // 1. Transient all-ones on write 1 only -> rollback write 2 verifies -> FailedRolledBack.
        let mut verified =
            MockMultiGenHbm::new(0x1700_00a1, &PROFILE_GA100, GA100_STOCK_NDIV, 0xffff_ffdf);
        verified.inject_all_ones_cfg_on_write = Some(1);
        let st_ok = set_hbm_ndiv_for_profile(&mut verified, &PROFILE_GA100, 72, |_| {});
        assert_eq!(st_ok, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(HbmCoeff(verified.coeff[0]).ndiv(), GA100_STOCK_NDIV);

        // 2. Persistent all-ones across rollback -> FailedUnverified { from }.
        let mut unverified =
            MockMultiGenHbm::new(0x1700_00a1, &PROFILE_GA100, GA100_STOCK_NDIV, 0xffff_ffdf);
        let stock_coeff = HbmCoeff(unverified.coeff[0]);
        unverified.inject_all_ones_cfg_after_write = true;
        let st_unv = set_hbm_ndiv_for_profile(&mut unverified, &PROFILE_GA100, 72, |_| {});
        assert_eq!(
            st_unv,
            HbmUnlockStatus::FailedUnverified { from: stock_coeff }
        );
        // Rollback still attempted writing the stock NDIV back after the failed lock attempt.
        assert_eq!(HbmCoeff(unverified.coeff[0]).ndiv(), GA100_STOCK_NDIV);
    }

    #[test]
    fn multigen_session_disabled_or_skipped_never_writes_pll() {
        // Disabled (`target_ndiv == 0`) on a V100S already above stock NDIV (82 > 65):
        // must survey without enabling backoff or restore writes.
        let mut v100s = MockMultiGenHbm::new(0x1400_00a1, &PROFILE_GV100, 82, 0);
        let (mut sess, st) = MultiGenHbmSession::begin(&mut v100s, &PROFILE_GV100, 0, |_| {});
        assert_eq!(st, HbmUnlockStatus::Skipped);
        assert!(!sess.backoff_enabled);
        assert!(!sess.needs_restore);
        assert_eq!(sess.baseline, None);
        assert!(sess.step_down_on_instability(&mut v100s, |_| {}).is_none());
        assert!(!sess.restore(&mut v100s, |_| {}));
        assert_eq!(v100s.writes, 0);

        // Closed GA100 PLM (`Skipped`) likewise performs zero writes on backoff/restore.
        let mut closed = MockMultiGenHbm::new(0x1700_00a1, &PROFILE_GA100, 70, 0xffff_ffcf);
        let (mut ga_sess, ga_st) =
            MultiGenHbmSession::begin(&mut closed, &PROFILE_GA100, 76, |_| {});
        assert_eq!(ga_st, HbmUnlockStatus::Skipped);
        assert!(!ga_sess.backoff_enabled);
        assert!(ga_sess
            .step_down_on_instability(&mut closed, |_| {})
            .is_none());
        assert!(!ga_sess.restore(&mut closed, |_| {}));
        assert_eq!(closed.writes, 0);
    }

    #[test]
    fn multigen_session_uncertain_backoff_invalidates_state_but_keeps_baseline() {
        let mut mock = MockMultiGenHbm::new(0x1300_00a1, &PROFILE_GP100, GP100_STOCK_NDIV, 0);
        let stock = HbmCoeff(mock.coeff[0]);
        let (mut sess, st) = MultiGenHbmSession::begin(&mut mock, &PROFILE_GP100, 62, |_| {});
        assert!(matches!(st, HbmUnlockStatus::Unlocked { to, .. } if to.ndiv() == 62));
        assert_eq!(sess.baseline, Some(stock));

        // Inject persistent bus error once the step-down write occurs so neither
        // the step-down nor its rollback can verify.
        mock.writes = 0;
        mock.inject_all_ones_cfg_after_write = true;
        let step = sess.step_down_on_instability(&mut mock, |_| {}).unwrap();
        assert!(matches!(step, HbmUnlockStatus::FailedUnverified { .. }));
        assert_eq!(sess.state, HbmSessionState::ClockUnknown);
        assert_eq!(sess.current_khz, 0);
        assert_eq!(sess.baseline, Some(stock));
        assert!(sess.needs_restore);

        // Further automatic backoff is inhibited while ClockUnknown.
        let writes_before = mock.writes;
        assert!(sess.step_down_on_instability(&mut mock, |_| {}).is_none());
        assert_eq!(mock.writes, writes_before);

        // Once hardware recovers, teardown restore still recovers the saved factory baseline.
        mock.inject_all_ones_cfg_after_write = false;
        assert!(sess.restore(&mut mock, |_| {}));
        assert_eq!(sess.active_ndiv, GP100_STOCK_NDIV);
        assert_eq!(sess.current_khz, stock.khz());
        assert!(!sess.needs_restore);
    }

    #[test]
    fn hbm_write_tracker_preserves_backoff_when_other_gpu_map_entry_changes() {
        let snap = |map: &str, global: u8, global_gen: u32, map_gen: u32, bus: u8| {
            let entry = parse_bdf_clock_override(map, 0, bus, 0, 0).map(|v| v.min(255) as u8);
            HbmNdivSnapshot {
                ndiv: entry.unwrap_or(global),
                map_entry: entry,
                map_hash: hash_bdf_clock_map_bytes(map.as_bytes()),
                global_gen,
                map_gen,
            }
        };

        // Initial map: GPU A (0x81) = 81, GPU B (0x82) = 82.
        let mut tracker_a = HbmWriteTracker::new(snap("81:00.0=81,82:00.0=82", 0, 0, 1, 0x81));
        let mut tracker_b = HbmWriteTracker::new(snap("81:00.0=81,82:00.0=82", 0, 0, 1, 0x82));

        // Unchanged poll -> neither GPU sees a write.
        assert!(!tracker_a.observe(snap("81:00.0=81,82:00.0=82", 0, 0, 1, 0x81)));
        assert!(!tracker_b.observe(snap("81:00.0=81,82:00.0=82", 0, 0, 1, 0x82)));

        // User edits ONLY GPU B (82 -> 80). GPU A's backed-off clock must NOT reset!
        assert!(!tracker_a.observe(snap("81:00.0=81,82:00.0=80", 0, 0, 2, 0x81)));
        assert!(tracker_b.observe(snap("81:00.0=81,82:00.0=80", 0, 0, 2, 0x82)));

        // User explicitly re-writes the exact same map string (with trailing newline)
        // to re-apply GPU A after backoff -> targets GPU A!
        assert!(tracker_a.observe(snap("81:00.0=81,82:00.0=80\n", 0, 0, 3, 0x81)));
        assert!(tracker_b.observe(snap("81:00.0=81,82:00.0=80\n", 0, 0, 3, 0x82)));

        // Unrelated global v100_hbm_ndiv write does NOT disturb map-governed GPU A.
        assert!(!tracker_a.observe(snap("81:00.0=81,82:00.0=80", 78, 1, 3, 0x81)));

        // Equivalent parsed map rewrites (short vs full domain BDF, whitespace, entry order)
        // MUST be recognized as an explicit re-apply for GPU A.
        assert!(tracker_a.observe(snap("0000:82:00.0=80, 0000:81:00.0=81", 78, 1, 4, 0x81)));
        // Editing another GPU's value still does NOT trigger GPU A.
        assert!(!tracker_a.observe(snap("0000:82:00.0=78, 0000:81:00.0=81", 78, 1, 5, 0x81)));
        // Values above 255 clamp to 255 in the consumer, so 256 and 255 must hash identically
        // and be treated as an explicit re-apply rather than another GPU's edit.
        let mut tracker_hi = HbmWriteTracker::new(snap("81:00.0=256,82:00.0=80", 0, 0, 1, 0x81));
        assert!(tracker_hi.observe(snap("81:00.0=255,82:00.0=80", 0, 0, 2, 0x81)));

        // GPU C (0x83, not in map) IS governed by global v100_hbm_ndiv, and is NOT
        // disturbed by map edits for A/B.
        let mut tracker_c = HbmWriteTracker::new(snap("81:00.0=81,82:00.0=80", 78, 1, 3, 0x83));
        assert!(!tracker_c.observe(snap("81:00.0=82,82:00.0=80", 78, 1, 4, 0x83)));
        assert!(tracker_c.observe(snap("81:00.0=82,82:00.0=80", 78, 2, 4, 0x83)));
    }

    #[test]
    fn multigen_session_already_at_target_saves_first_backoff_baseline() {
        let mut mock = MockMultiGenHbm::new(0x1300_00a1, &PROFILE_GP100, 62, 0);
        let coeff_62 = HbmCoeff(mock.coeff[0]);
        let (mut sess, st) = MultiGenHbmSession::begin(&mut mock, &PROFILE_GP100, 62, |_| {});
        assert_eq!(st, HbmUnlockStatus::AlreadyAtOrAbove { current: coeff_62 });
        assert_eq!(sess.baseline, None);
        assert!(!sess.needs_restore);
        assert_eq!(mock.writes, 0);

        // First backoff replaces 62 -> 58 and saves 62 as the restore baseline.
        let step = sess.step_down_on_instability(&mut mock, |_| {}).unwrap();
        assert!(
            matches!(step, HbmUnlockStatus::Unlocked { from, to, .. } if from == coeff_62 && to.ndiv() == 58)
        );
        assert_eq!(sess.baseline, Some(coeff_62));
        assert!(sess.needs_restore);

        // Teardown restores 62.
        assert!(sess.restore(&mut mock, |_| {}));
        assert_eq!(sess.active_ndiv, 62);
        assert_eq!(HbmCoeff(mock.coeff[0]).ndiv(), 62);
    }

    #[test]
    fn multigen_session_survey_failure_without_write_never_schedules_restore() {
        // Custom RegisterIo that succeeds on the first survey in begin() (4 sites),
        // then fails every subsequent CFG read before any write is attempted.
        struct FailAfterFirstSurvey {
            inner: MockMultiGenHbm,
            cfg_reads: usize,
            fail_after: usize,
        }
        impl RegisterIo for FailAfterFirstSurvey {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if self
                    .inner
                    .profile
                    .sites
                    .iter()
                    .any(|&s| self.inner.profile.site_cfg(s) == offset)
                {
                    self.cfg_reads += 1;
                    if self.cfg_reads > self.fail_after {
                        return Ok(u32::MAX);
                    }
                }
                self.inner.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.inner.write32(offset, value)
            }
        }

        let mut io = FailAfterFirstSurvey {
            inner: MockMultiGenHbm::new(0x1300_00a1, &PROFILE_GP100, GP100_STOCK_NDIV, 0),
            cfg_reads: 0,
            fail_after: 4, // exactly 1 full GP100 survey (4 sites)
        };
        let (mut sess, st) = MultiGenHbmSession::begin(&mut io, &PROFILE_GP100, 62, |_| {});
        assert_eq!(st, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(io.inner.writes, 0);
        assert!(!sess.needs_restore);
        assert_eq!(sess.baseline, None);

        // Even once reads recover, restore() must not write the PLL.
        io.fail_after = usize::MAX;
        assert!(!sess.restore(&mut io, |_| {}));
        assert_eq!(io.inner.writes, 0);
    }

    #[test]
    fn multigen_session_step_down_reads_live_ndiv_and_never_raises_clock() {
        let mut mock = MockMultiGenHbm::new(0x1300_00a1, &PROFILE_GP100, GP100_STOCK_NDIV, 0);
        let (mut sess, st) = MultiGenHbmSession::begin(&mut mock, &PROFILE_GP100, 62, |_| {});
        assert!(matches!(st, HbmUnlockStatus::Unlocked { to, .. } if to.ndiv() == 62));
        assert_eq!(sess.active_ndiv, 62);

        // Simulate hardware externally dropping to NDIV 55 while cached active_ndiv is still 62.
        let lowered = HbmCoeff(mock.coeff[0]).with_ndiv(55).0;
        mock.coeff.fill(lowered);
        // Step down must read live 55 and target 53 (NOT raise to 58 from cached 62).
        let step = sess.step_down_on_instability(&mut mock, |_| {}).unwrap();
        assert!(
            matches!(step, HbmUnlockStatus::Unlocked { from, to, .. } if from.ndiv() == 55 && to.ndiv() == 53)
        );
        assert_eq!(sess.active_ndiv, 53);
    }

    #[test]
    fn gp100_live_mclk_reads_the_memory_clock_not_the_vco() {
        // Word held by two Tesla P100-PCIE-16GB (10de:15f8): PLDIV=1, NDIV=53, MDIV=1.
        // Plain `HbmCoeff::khz` gives the 1431 MHz VCO; the memory clock is half of it.
        assert_eq!(HbmCoeff(0x0001_3501).khz(), 1_431_000);
        assert_eq!(gp100_live_mclk_khz(0x0001_3501), Some(715_500));
        // The MDIV=2 form of the same clock.
        assert_eq!(gp100_live_mclk_khz(0x0001_3502), Some(715_500));
        // One overclock step is 13.5 MHz: NDIV 62 is 837 MHz.
        assert_eq!(gp100_live_mclk_khz(0x0001_3e01), Some(837_000));
        // Unreadable words and out-of-range results are not published.
        assert_eq!(gp100_live_mclk_khz(0), None);
        assert_eq!(gp100_live_mclk_khz(u32::MAX), None);
        assert_eq!(gp100_live_mclk_khz(0xbadf_1100), None);
        assert_eq!(gp100_live_mclk_khz(0x0001_0a01), None);
    }

    #[test]
    fn gp100_accepts_independently_captured_mdiv1_coeff_0x00013501_and_rejects_mdiv3() {
        // Independently captured GP100 stock register value: PLDIV=1, NDIV=53 (0x35), MDIV=1.
        let mut mock = MockMultiGenHbm::new(0x1300_00a1, &PROFILE_GP100, GP100_STOCK_NDIV, 0);
        mock.coeff.fill(0x0001_3501);

        let (mut sess, st) = MultiGenHbmSession::begin(&mut mock, &PROFILE_GP100, 62, |_| {});
        assert!(
            matches!(st, HbmUnlockStatus::Unlocked { from, to, .. } if from.0 == 0x0001_3501 && to.0 == 0x0001_3e01)
        );
        assert_eq!(PROFILE_GP100.coeff_khz(HbmCoeff(0x0001_3501)), 715_500);
        assert_eq!(sess.current_khz, 837_000);
        assert!(sess.restore(&mut mock, |_| {}));
        assert_eq!(mock.coeff[0], 0x0001_3501);
        assert_eq!(sess.current_khz, 715_500);

        // Unsupported MDIV=3 (0x0001_3503) is still safely skipped with zero writes.
        let mut bad = MockMultiGenHbm::new(0x1300_00a1, &PROFILE_GP100, GP100_STOCK_NDIV, 0);
        bad.coeff.fill(0x0001_3503);
        let st_bad = set_hbm_ndiv_for_profile(&mut bad, &PROFILE_GP100, 62, |_| {});
        assert_eq!(st_bad, HbmUnlockStatus::Skipped);
        assert_eq!(bad.writes, 0);
    }

    #[test]
    fn multigen_session_refreshes_clock_at_lowest_rung_and_clears_baseline_on_restore() {
        // 1. Live drop to lowest rung (53) refreshes active_ndiv/current_khz without writing PLL.
        let mut mock = MockMultiGenHbm::new(0x1300_00a1, &PROFILE_GP100, GP100_STOCK_NDIV, 0);
        let (mut sess, _) = MultiGenHbmSession::begin(&mut mock, &PROFILE_GP100, 62, |_| {});
        assert_eq!(sess.active_ndiv, 62);
        let writes_before = mock.writes;
        let at_floor = HbmCoeff(mock.coeff[0]).with_ndiv(53).0;
        mock.coeff.fill(at_floor);
        assert!(sess.step_down_on_instability(&mut mock, |_| {}).is_none());
        assert_eq!(mock.writes, writes_before);
        assert_eq!(sess.active_ndiv, 53);
        assert_eq!(sess.current_khz, 715_500);

        // 2. Successful restore clears baseline so a later backoff captures the new live clock (66).
        let mut mock2 = MockMultiGenHbm::new(0x1300_00a1, &PROFILE_GP100, 62, 0);
        let (mut sess2, _) = MultiGenHbmSession::begin(&mut mock2, &PROFILE_GP100, 62, |_| {});
        assert_eq!(sess2.baseline, None);
        assert!(sess2.step_down_on_instability(&mut mock2, |_| {}).is_some());
        assert_eq!(sess2.active_ndiv, 58);
        assert_eq!(sess2.baseline.map(|c| c.ndiv()), Some(62));
        assert!(sess2.restore(&mut mock2, |_| {}));
        assert_eq!(sess2.baseline, None);
        assert!(!sess2.needs_restore);
        // External shift to NDIV 66 -> next backoff records 66 as baseline, not stale 62.
        let shifted = HbmCoeff(mock2.coeff[0]).with_ndiv(66).0;
        mock2.coeff.fill(shifted);
        assert!(sess2.step_down_on_instability(&mut mock2, |_| {}).is_some());
        assert_eq!(sess2.active_ndiv, 62);
        assert_eq!(sess2.baseline.map(|c| c.ndiv()), Some(66));
        assert!(sess2.restore(&mut mock2, |_| {}));
        assert_eq!(HbmCoeff(mock2.coeff[0]).ndiv(), 66);
    }

    #[test]
    fn gv100_engines_idle_requires_zero_util_no_activity_and_zero_pgraph_status() {
        use crate::gpu::pmu_pmgr::HwIdleSample;
        let idle = HwIdleSample {
            gpu_pct: 0,
            mem_pct: 0,
            raw_gr_busy: 0,
            raw_fb_busy: 0,
        };
        let sub_1pct_fb = HwIdleSample {
            gpu_pct: 0,
            mem_pct: 0,
            raw_gr_busy: 0,
            raw_fb_busy: 50,
        };
        let sub_1pct_gr = HwIdleSample {
            gpu_pct: 0,
            mem_pct: 0,
            raw_gr_busy: 12,
            raw_fb_busy: 0,
        };

        let mut mock = MockGv100::new(65);
        // MockGv100 returns 0 for NV_PGRAPH_STATUS (0x400700) and PMU idle counters by default.
        assert!(is_gv100_engines_idle(&mut mock, Some(idle), false));
        // Any RMAPI activity, sub-1% non-zero raw GR/FB count, or missing counters -> busy.
        assert!(!is_gv100_engines_idle(&mut mock, Some(idle), true));
        assert!(!is_gv100_engines_idle(&mut mock, Some(sub_1pct_fb), false));
        assert!(!is_gv100_engines_idle(&mut mock, Some(sub_1pct_gr), false));
        assert!(!is_gv100_engines_idle(&mut mock, None, false));

        struct BusyPgraph {
            base: MockGv100,
            pgraph_status: u32,
            fb_busy_cnt: u32,
        }
        impl RegisterIo for BusyPgraph {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == crate::gpu::ctxsw_dump::NV_PGRAPH_STATUS {
                    return Ok(self.pgraph_status);
                }
                if offset
                    == crate::gpu::pmu_pmgr::PMU_IDLE_COUNT_BASE
                        + 2 * crate::gpu::pmu_pmgr::PMU_IDLE_STRIDE
                {
                    return Ok(self.fb_busy_cnt);
                }
                self.base.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                self.base.write32(offset, value)
            }
        }
        let mut busy = BusyPgraph {
            base: MockGv100::new(65),
            pgraph_status: 1,
            fb_busy_cnt: 0,
        };
        assert!(!is_gv100_engines_idle(&mut busy, Some(idle), false));
        busy.pgraph_status = 0xbadf_0001;
        assert!(!is_gv100_engines_idle(&mut busy, Some(idle), false));
        busy.pgraph_status = 0;
        busy.fb_busy_cnt = 5;
        assert!(!is_gv100_engines_idle(&mut busy, Some(idle), false));
        busy.fb_busy_cnt = 0;
        assert!(is_gv100_engines_idle(&mut busy, Some(idle), false));
    }

    #[test]
    fn hbm_deferred_step_defers_and_coalesces_busy_backoffs_until_idle() {
        let mut mock = MockGv100::new(65);
        let (mut sess, st) = HbmSession::begin(&mut mock, 82, |_| {});
        assert!(matches!(st, HbmUnlockStatus::Unlocked { .. }));
        assert_eq!(sess.backoff.active_ndiv, 82);
        let writes_after_unlock = mock.writes;

        let mut deferred = HbmDeferredStep::new();
        // Multiple ECC SBE/DBE signals while the GPU is busy MUST NOT write HBMPLL_COEFF_MC.
        deferred.record_instability(&mut sess, HbmBackoffReason::EccSbe.bit());
        assert!(deferred
            .poll_and_apply(&mut sess, &mut mock, false, |_| {})
            .is_none());
        deferred.record_instability(&mut sess, HbmBackoffReason::CeTimeout.bit());
        assert!(deferred
            .poll_and_apply(&mut sess, &mut mock, false, |_| {})
            .is_none());
        assert_eq!(mock.writes, writes_after_unlock);
        assert_eq!(sess.backoff.active_ndiv, 82);

        // If work starts mid-survey right before HBMPLL_COEFF_MC is written, pre_write_ok
        // aborts before any PLL write, keeps session Ready, and retains the queued backoff.
        assert!(deferred
            .poll_and_apply_quiesced(&mut sess, &mut mock, true, |_, _| false, |_| {})
            .is_none());
        assert_eq!(mock.writes, writes_after_unlock);
        assert_eq!(sess.state, HbmSessionState::Ready);
        assert_eq!(sess.backoff.active_ndiv, 82);
        assert!(deferred.pending_backoff);

        // On the next idle tick, coalesces into ONE rung step (82 -> 78) with combined reasons.
        let out = deferred
            .poll_and_apply(&mut sess, &mut mock, true, |_| {})
            .expect("queued backoff should apply when idle");
        assert!(matches!(
            out.status,
            HbmUnlockStatus::Unlocked { from, to, .. } if from.ndiv() == 82 && to.ndiv() == 78
        ));
        assert_eq!(
            out.backoff_reason_mask,
            HbmBackoffReason::EccSbe.bit() | HbmBackoffReason::CeTimeout.bit()
        );
        assert_eq!(sess.backoff.active_ndiv, 78);
        assert_eq!(mock.writes, writes_after_unlock + 1);
        // No second step on the next idle tick without a new instability signal.
        assert!(deferred
            .poll_and_apply(&mut sess, &mut mock, true, |_| {})
            .is_none());
    }

    #[test]
    fn hbm_deferred_step_handles_busy_sysfs_writes_and_instability_precedence() {
        let mut mock = MockGv100::new(65);
        let (mut sess, _) = HbmSession::begin(&mut mock, 82, |_| {});
        let writes_after_unlock = mock.writes;

        let mut deferred = HbmDeferredStep::new();
        // Weak decrease (82 -> 80) queued while busy, then ECC arrives (safety rung = 78):
        // safety backoff supersedes the weaker decrease and steps directly 82 -> 78 on idle.
        assert!(deferred.record_user_write(80, &mut sess));
        deferred.record_instability(&mut sess, HbmBackoffReason::EccSbe.bit());
        let out_78 = deferred
            .poll_and_apply(&mut sess, &mut mock, true, |_| {})
            .expect("ECC backoff should supersede weaker 82 -> 80 decrease");
        assert!(matches!(
            out_78.status,
            HbmUnlockStatus::Unlocked { from, to, .. } if from.ndiv() == 82 && to.ndiv() == 78
        ));
        assert_eq!(out_78.backoff_reason_mask, HbmBackoffReason::EccSbe.bit());
        assert_eq!(sess.backoff.user_ndiv, 80);
        assert_eq!(sess.backoff.active_ndiv, 78);

        // Equal-active explicit write of 78 returns false (does not drop same-tick ECC),
        // AND updates user_ndiv=78 so a later ECC backoff to 74 is NOT undone by passive polling.
        assert!(!deferred.record_user_write(78, &mut sess));
        assert_eq!(sess.backoff.user_ndiv, 78);
        deferred.record_instability(&mut sess, HbmBackoffReason::EccSbe.bit());
        let out_74 = deferred
            .poll_and_apply(&mut sess, &mut mock, true, |_| {})
            .expect("same-tick ECC backoff must still run after equal-active write");
        assert!(matches!(
            out_74.status,
            HbmUnlockStatus::Unlocked { from, to, .. } if from.ndiv() == 78 && to.ndiv() == 74
        ));
        assert_eq!(sess.backoff.active_ndiv, 74);
        // Unchanged passive poll of 78 must NOT undo the 78 -> 74 backoff.
        deferred.record_user_request(78, &mut sess);
        assert!(deferred
            .poll_and_apply(&mut sess, &mut mock, true, |_| {})
            .is_none());
        assert_eq!(sess.backoff.active_ndiv, 74);

        // User queues clamped upward raise (83 -> effective 82) while busy, then fresh SBE
        // occurs before idle, then per-BDF override is removed leaving global 82 (same
        // effective NDIV 82): normalized suppression MUST hold so 74 -> 70 backoff runs.
        assert!(deferred.record_user_write(83, &mut sess));
        assert!(deferred
            .poll_and_apply(&mut sess, &mut mock, false, |_| {})
            .is_none());
        deferred.record_instability(&mut sess, HbmBackoffReason::EccSbe.bit());
        deferred.record_user_request(82, &mut sess);
        assert!(deferred.pending_user_ndiv.is_none());
        assert!(deferred.pending_backoff);
        let out = deferred
            .poll_and_apply(&mut sess, &mut mock, true, |_| {})
            .expect("backoff should survive normalized 83 -> 82 passive poll");
        assert!(matches!(
            out.status,
            HbmUnlockStatus::Unlocked { from, to, .. } if from.ndiv() == 74 && to.ndiv() == 70
        ));
        assert_eq!(out.backoff_reason_mask, HbmBackoffReason::EccSbe.bit());
        assert_eq!(sess.backoff.active_ndiv, 70);

        // Removing a queued per-BDF override (82 -> global 70) invalidates the pending target
        // even when HbmWriteTracker reports no explicit global write.
        assert!(deferred.record_user_write(82, &mut sess));
        assert_eq!(deferred.pending_user_ndiv, Some(82));
        deferred.record_user_request(70, &mut sess);
        assert_eq!(deferred.pending_user_ndiv, None);
        assert_eq!(sess.backoff.user_ndiv, 70);
        assert!(deferred
            .poll_and_apply(&mut sess, &mut mock, true, |_| {})
            .is_none());

        // User queues baseline restore (0 -> 65) while busy, then SBE occurs before idle:
        // downward/baseline user request is preserved (and clears retained pending_backoff
        // once hardware reaches 65 <= safety rung 67).
        assert!(deferred.record_user_write(0, &mut sess));
        deferred.record_instability(&mut sess, HbmBackoffReason::EccSbe.bit());
        assert!(deferred.pending_backoff);
        assert!(deferred
            .poll_and_apply(&mut sess, &mut mock, false, |_| {})
            .is_none());
        let out2 = deferred
            .poll_and_apply(&mut sess, &mut mock, true, |_| {})
            .expect("downward user write should apply on idle");
        assert!(matches!(
            out2.status,
            HbmUnlockStatus::Unlocked { from, to, .. } if from.ndiv() == 70 && to.ndiv() == 65
        ));
        assert_eq!(out2.backoff_reason_mask, 0);
        assert!(!deferred.pending_backoff);
        assert_eq!(sess.backoff.active_ndiv, 65);
        assert_eq!(mock.writes, writes_after_unlock + 4);
    }

    #[test]
    fn hbm_deferred_step_recovers_deferred_rollback_on_later_quiescent_tick() {
        struct LockFailOnTargetWrite {
            base: MockGv100,
            fail_next_write: bool,
        }
        impl RegisterIo for LockFailOnTargetWrite {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.base.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == HBMPLL_COEFF_MC {
                    self.base.cfg = if self.fail_next_write {
                        [0; FBPA_COUNT]
                    } else {
                        [CFG_PLL_LOCK; FBPA_COUNT]
                    };
                }
                self.base.write32(offset, value)
            }
        }
        let mut mock = LockFailOnTargetWrite {
            base: MockGv100::new(65),
            fail_next_write: false,
        };
        let (mut sess, st) = HbmSession::begin(&mut mock, 74, |_| {});
        assert!(matches!(st, HbmUnlockStatus::Unlocked { .. }));
        let from_coeff = HbmCoeff(mock.base.coeff[0]);
        assert_eq!(from_coeff.ndiv(), 74);

        let mut deferred = HbmDeferredStep::new();
        // Queue a raise to 82, but simulate lock timeout on the target write AND live GPU
        // traffic arriving during the lock poll so the immediate rollback is refused.
        assert!(deferred.record_user_write(82, &mut sess));
        mock.fail_next_write = true;
        let out_unverified = deferred
            .poll_and_apply_quiesced(
                &mut sess,
                &mut mock,
                true,
                |_, phase| matches!(phase, HbmWritePhase::Target),
                |_| {},
            )
            .expect("target lock failure with busy rollback reports FailedUnverified");
        assert!(matches!(
            out_unverified.status,
            HbmUnlockStatus::FailedUnverified { from } if from == from_coeff
        ));
        assert_eq!(sess.state, HbmSessionState::ClockUnknown);
        assert_eq!(sess.current_khz, 0);
        assert_eq!(deferred.pending_rollback, Some(from_coeff));

        // While GPU stays busy, an explicit sysfs write reports WriteInhibited WITHOUT
        // discarding pending_rollback.
        assert!(!deferred.record_user_write(70, &mut sess));
        let out_inhibited = deferred
            .poll_and_apply_quiesced(&mut sess, &mut mock, false, |_, _| false, |_| {})
            .expect("explicit write while ClockUnknown reports WriteInhibited");
        assert!(out_inhibited.write_inhibited_user_write);
        assert_eq!(deferred.pending_rollback, Some(from_coeff));

        // If the first quiescent rollback retry also fails lock/readback, keep
        // pending_rollback armed so a subsequent quiet tick can still restore `from`.
        let out_retry_fail = deferred
            .poll_and_apply_quiesced(
                &mut sess,
                &mut mock,
                true,
                |_, phase| matches!(phase, HbmWritePhase::Rollback),
                |_| {},
            )
            .expect("failed rollback retry should report FailedUnverified");
        assert!(matches!(
            out_retry_fail.status,
            HbmUnlockStatus::FailedUnverified { from } if from == from_coeff
        ));
        assert_eq!(sess.state, HbmSessionState::ClockUnknown);
        assert_eq!(deferred.pending_rollback, Some(from_coeff));

        // On a later quiescent tick once the PLL settles, pending_rollback restores `from`
        // and transitions ClockUnknown -> RolledBack (staying write-inhibited with verified khz).
        mock.fail_next_write = false;
        let out_recovered = deferred
            .poll_and_apply_quiesced(
                &mut sess,
                &mut mock,
                true,
                |_, phase| matches!(phase, HbmWritePhase::Rollback),
                |_| {},
            )
            .expect("deferred rollback should restore and verify previous clock when idle");
        assert_eq!(out_recovered.status, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(sess.state, HbmSessionState::RolledBack);
        assert_eq!(sess.current_khz, from_coeff.khz());
        assert_eq!(sess.backoff.active_ndiv, 74);
        assert_eq!(deferred.pending_rollback, None);
        assert_eq!(deferred.pending_rollback_retries, 0);
        assert!(sess.write_inhibited());

        // Sustained lock/readback failure on deferred rollback must stop retrying after
        // MAX_DEFERRED_ROLLBACK_RETRIES instead of reprogramming forever.
        let mut mock2 = LockFailOnTargetWrite {
            base: MockGv100::new(65),
            fail_next_write: false,
        };
        let (mut sess2, _) = HbmSession::begin(&mut mock2, 74, |_| {});
        let mut deferred2 = HbmDeferredStep::new();
        assert!(deferred2.record_user_write(82, &mut sess2));
        mock2.fail_next_write = true;
        assert!(deferred2
            .poll_and_apply_quiesced(
                &mut sess2,
                &mut mock2,
                true,
                |_, phase| matches!(phase, HbmWritePhase::Target),
                |_| {},
            )
            .is_some());
        assert!(deferred2.pending_rollback.is_some());
        for attempt in 1..=MAX_DEFERRED_ROLLBACK_RETRIES {
            let out = deferred2
                .poll_and_apply_quiesced(
                    &mut sess2,
                    &mut mock2,
                    true,
                    |_, phase| matches!(phase, HbmWritePhase::Rollback),
                    |_| {},
                )
                .expect("retry attempt should run");
            assert!(matches!(
                out.status,
                HbmUnlockStatus::FailedUnverified { .. }
            ));
            assert_eq!(deferred2.pending_rollback_retries, attempt);
            if attempt < MAX_DEFERRED_ROLLBACK_RETRIES {
                assert!(deferred2.pending_rollback.is_some());
            } else {
                assert_eq!(deferred2.pending_rollback, None);
            }
        }
        assert!(!deferred2.has_pending_hw_step(&sess2));
        assert!(deferred2
            .poll_and_apply_quiesced(&mut sess2, &mut mock2, true, |_, _| true, |_| {})
            .is_none());
    }

    #[test]
    fn hbm_deferred_step_canary_refusal_before_write_never_schedules_deferred_rollback() {
        // PMC_BOOT_0 reads: 1-2 begin survey, 3-4 step survey, 5 pre-write canary (fails once).
        let mut gpu = MockGlitchGv100::new(PMC_BOOT_0, 5, 6, u32::MAX);
        let (mut sess, _) = HbmSession::begin(&mut gpu, 0, |_| {});
        let mut deferred = HbmDeferredStep::new();
        assert!(deferred.record_user_write(80, &mut sess));

        // Even if traffic resumes and vetoes Rollback after the pre-write canary failure,
        // the target was never written: keep the unchanged verified clock (`SurveyFailed`)
        // and do NOT queue deferred rollback.
        let out = deferred
            .poll_and_apply_quiesced(
                &mut sess,
                &mut gpu,
                true,
                |_, phase| matches!(phase, HbmWritePhase::Target),
                |_| {},
            )
            .expect("canary failure should return FailedRolledBack / SurveyFailed");
        assert_eq!(out.status, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(sess.state, HbmSessionState::SurveyFailed);
        assert_eq!(sess.current_khz, 877_500);
        assert_eq!(gpu.gpu.gpu.writes, 0);
        assert_eq!(deferred.pending_rollback, None);
    }

    #[test]
    fn hbm_deferred_step_allows_immediate_rollback_when_target_gate_changes() {
        let mut mock = MockGv100::new(65);
        let (mut sess, _) = HbmSession::begin(&mut mock, 74, |_| {});
        let mut deferred = HbmDeferredStep::new();
        assert!(deferred.record_user_write(82, &mut sess));
        // Target write fails lock after writing 82; meanwhile operator changed sysfs or an
        // instability arrived so `Target` would now return false, yet GPU is still quiescent
        // so `Rollback` returns true and rolls back immediately without entering ClockUnknown.
        struct FailOnlyFirstWrite {
            base: MockGv100,
            writes_seen: u32,
        }
        impl RegisterIo for FailOnlyFirstWrite {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.base.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == HBMPLL_COEFF_MC {
                    self.writes_seen += 1;
                    self.base.cfg = if self.writes_seen == 1 {
                        [0; FBPA_COUNT]
                    } else {
                        [CFG_PLL_LOCK; FBPA_COUNT]
                    };
                }
                self.base.write32(offset, value)
            }
        }
        let mut flaky = FailOnlyFirstWrite {
            base: mock,
            writes_seen: 0,
        };
        let mut target_valid = true;
        let out = deferred
            .poll_and_apply_quiesced(
                &mut sess,
                &mut flaky,
                true,
                |_, phase| match phase {
                    HbmWritePhase::Target => {
                        let ok = target_valid;
                        target_valid = false; // policy/instability changed right after target check
                        ok
                    }
                    HbmWritePhase::Rollback => true, // GPU still quiescent
                },
                |_| {},
            )
            .expect("immediate rollback should succeed when GPU stays quiescent");
        assert_eq!(out.status, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(sess.state, HbmSessionState::RolledBack);
        assert_eq!(sess.backoff.active_ndiv, 74);
        assert_eq!(deferred.pending_rollback, None);
    }

    #[test]
    fn hbm_deferred_step_passive_map_removal_preserves_pending_ecc_backoff_and_failed_rollback_enqueues_retry(
    ) {
        let mut mock = MockGv100::new(65);
        let (mut sess, _) = HbmSession::begin(&mut mock, 82, |_| {});
        assert_eq!(sess.backoff.active_ndiv, 82);
        let mut deferred = HbmDeferredStep::new();

        // Queue ECC backoff (required rung = 78).
        deferred.record_instability(&mut sess, HbmBackoffReason::EccDbe.bit());
        assert!(deferred.pending_backoff);

        // Passive fallback to 80 (e.g. removing per-BDF override while global target is 80)
        // is weaker than safety rung 78: must NOT erase pending_backoff or queue 80 ahead of it.
        deferred.record_user_request(80, &mut sess);
        assert!(deferred.pending_backoff);
        assert_eq!(deferred.pending_user_ndiv, None);
        assert_eq!(sess.backoff.user_ndiv, 80);

        // Now fail BOTH target write and immediate rollback with lock failure (not PreWriteBusy):
        // deferred rollback must still be queued so a later idle tick can recover once lock clears.
        struct FailFirstTwoWrites {
            base: MockGv100,
            writes: usize,
        }
        impl RegisterIo for FailFirstTwoWrites {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.base.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == HBMPLL_COEFF_MC {
                    self.writes += 1;
                    self.base.cfg = if self.writes <= 2 {
                        [0; FBPA_COUNT]
                    } else {
                        [CFG_PLL_LOCK; FBPA_COUNT]
                    };
                }
                self.base.write32(offset, value)
            }
        }
        let mut flaky = FailFirstTwoWrites {
            base: mock,
            writes: 0,
        };
        let out = deferred
            .poll_and_apply_quiesced(&mut sess, &mut flaky, true, |_, _| true, |_| {})
            .expect("step should run");
        assert!(matches!(
            out.status,
            HbmUnlockStatus::FailedUnverified { .. }
        ));
        assert_eq!(sess.state, HbmSessionState::ClockUnknown);
        assert!(deferred.pending_rollback.is_some());

        // Next quiescent tick recovers the deferred rollback and restores ClockUnknown -> RolledBack.
        let out2 = deferred
            .poll_and_apply_quiesced(&mut sess, &mut flaky, true, |_, _| true, |_| {})
            .expect("deferred rollback retry should run");
        assert_eq!(out2.status, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(sess.state, HbmSessionState::RolledBack);
        assert_eq!(deferred.pending_rollback, None);
    }

    #[test]
    fn hbm_deferred_step_bottom_rung_passive_decrease_and_prewrite_canary_refusal() {
        // At NDIV 65 (bottom ECC rung), queue ECC on a busy tick, then remove an override
        // of 65 to expose a lower global target of 60: passive decrease must be queued and applied.
        let mut mock = MockGv100::new(65);
        let (mut sess, _) = HbmSession::begin(&mut mock, 65, |_| {});
        assert_eq!(sess.backoff.active_ndiv, 65);
        assert_eq!(sess.backoff.user_ndiv, 65);
        let mut deferred = HbmDeferredStep::new();

        deferred.record_instability(&mut sess, HbmBackoffReason::EccDbe.bit());
        assert!(deferred.pending_backoff);

        deferred.record_user_request(60, &mut sess);
        assert_eq!(deferred.pending_user_ndiv, Some(60));
        let out = deferred
            .poll_and_apply_quiesced(&mut sess, &mut mock, true, |_, _| true, |_| {})
            .expect("65 -> 60 passive decrease must run");
        assert!(matches!(out.status, HbmUnlockStatus::Unlocked { to, .. } if to.ndiv() == 60));
        assert_eq!(sess.backoff.active_ndiv, 60);
        assert!(!deferred.pending_backoff);

        // Pre-write canary refusal during live target step skips rollback completely
        // (zero writes to HBMPLL_COEFF_MC) and keeps SurveyFailed without deferred rollback.
        struct FailCanaryBeforeTargetWrite {
            base: MockGv100,
            boot0_reads: usize,
            coeff_writes: usize,
        }
        impl RegisterIo for FailCanaryBeforeTargetWrite {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                if offset == PMC_BOOT_0 {
                    self.boot0_reads += 1;
                    // Reads 1..=2 succeed for initial canary + survey; read 3 is the canary
                    // inside `program_coeff_guarded` right before writing the target.
                    if self.boot0_reads == 3 {
                        return Ok(0);
                    }
                }
                self.base.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == HBMPLL_COEFF_MC {
                    self.coeff_writes += 1;
                }
                self.base.write32(offset, value)
            }
        }
        let mut canary_io = FailCanaryBeforeTargetWrite {
            base: mock,
            boot0_reads: 0,
            coeff_writes: 0,
        };
        let (st, fault, retry) =
            set_gv100_hbm_ndiv_guarded(&mut canary_io, 74, None, |_, _| true, |_| {})
                .expect("pre-write canary refusal returns Some");
        assert_eq!(canary_io.coeff_writes, 0);
        assert_eq!(st, HbmUnlockStatus::FailedRolledBack);
        assert!(fault.is_some());
        assert_eq!(retry, None);

        // Inherited ClockUnknown must stay unverified when a fresh session hits SurveyFailed.
        let mut dead_io = MockGv100::new(65);
        dead_io.boot0 = 0;
        let (failed_sess, _) = HbmSession::begin(&mut dead_io, 78, |_| {});
        assert_eq!(failed_sess.state, HbmSessionState::SurveyFailed);
        assert_eq!(failed_sess.current_khz, 0);
        assert!(!failed_sess.is_clock_verified(true));
        assert!(failed_sess.is_clock_verified(false));

        // Exhausting automatic deferred rollback retries leaves ClockUnknown, and an
        // explicit operator baseline request (`0`) rearms bounded recovery once the fault clears.
        struct FailForNWrites {
            base: MockGv100,
            writes: usize,
            fail_until: usize,
        }
        impl RegisterIo for FailForNWrites {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                self.base.read32(offset)
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == HBMPLL_COEFF_MC {
                    self.writes += 1;
                    self.base.cfg = if self.writes <= self.fail_until {
                        [0; FBPA_COUNT]
                    } else {
                        [CFG_PLL_LOCK; FBPA_COUNT]
                    };
                }
                self.base.write32(offset, value)
            }
        }
        let mut recover_io = FailForNWrites {
            base: MockGv100::new(65),
            writes: 0,
            fail_until: 5, // target + immediate rollback + 3 automatic deferred retries
        };
        let (mut sess2, _) = HbmSession::begin(&mut recover_io.base, 74, |_| {});
        let mut def2 = HbmDeferredStep::new();
        assert!(def2.record_user_write(82, &mut sess2));
        // Initial target + immediate rollback fail -> ClockUnknown with pending_rollback.
        let _ = def2
            .poll_and_apply_quiesced(&mut sess2, &mut recover_io, true, |_, _| true, |_| {})
            .expect("initial step fails unverified");
        assert_eq!(sess2.state, HbmSessionState::ClockUnknown);
        assert!(def2.pending_rollback.is_some());
        for _ in 0..MAX_DEFERRED_ROLLBACK_RETRIES {
            let _ = def2
                .poll_and_apply_quiesced(&mut sess2, &mut recover_io, true, |_, _| true, |_| {})
                .expect("deferred rollback retry");
        }
        assert_eq!(sess2.state, HbmSessionState::ClockUnknown);
        assert_eq!(def2.pending_rollback, None);
        // Non-baseline write stays write-inhibited and does not rearm rollback.
        assert!(!def2.record_user_write(82, &mut sess2));
        assert_eq!(def2.pending_rollback, None);
        // Explicit baseline request (`0`) rearms rollback recovery and clears ClockUnknown.
        assert!(!def2.record_user_write(0, &mut sess2));
        assert_eq!(def2.pending_rollback, sess2.baseline);
        let recovered = def2
            .poll_and_apply_quiesced(&mut sess2, &mut recover_io, true, |_, _| true, |_| {})
            .expect("rearmed baseline recovery should run");
        assert_eq!(recovered.status, HbmUnlockStatus::FailedRolledBack);
        assert_eq!(sess2.state, HbmSessionState::RolledBack);
        assert_eq!(def2.pending_rollback, None);
    }

    #[test]
    fn dbe_triggers_immediate_active_quiesce_and_reverts_straight_to_stock() {
        let mut io = MockGv100::new(65);
        let (mut sess, _) = HbmSession::begin(&mut io, 82, |_| {});
        assert_eq!(sess.backoff.active_ndiv, 82);
        let mut def = HbmDeferredStep::new();

        // DBE while busy: immediately demands active quiesce (0 ticks waited).
        def.record_instability(&mut sess, HbmBackoffReason::EccDbe.bit());
        assert!(def.dbe_urgent);
        assert!(def.needs_active_quiesce(&sess));
        // While organic idle is false, poll_and_apply_quiesced defers without writing PLL.
        assert!(def
            .poll_and_apply_quiesced(&mut sess, &mut io, false, |_, _| true, |_| {})
            .is_none());
        // Once actively quiesced, DBE reverts straight from 82 -> STOCK_V100_NDIV (65),
        // skipping intermediate rungs, and locks ceiling_ndiv at 65.
        let out = def
            .poll_and_apply_quiesced(&mut sess, &mut io, true, |_, _| true, |_| {})
            .expect("DBE backoff must apply once quiesced");
        assert_eq!(sess.backoff.active_ndiv, STOCK_V100_NDIV);
        assert_eq!(sess.backoff.ceiling_ndiv, STOCK_V100_NDIV);
        assert!(!def.dbe_urgent);
        assert!(!def.pending_backoff);
        assert_eq!(out.backoff_reason_mask, HbmBackoffReason::EccDbe.bit());
        // Passive polling of v100_hbm_ndiv=82 does not re-raise above 65.
        def.record_user_request(82, &mut sess);
        assert!(def.pending_user_ndiv.is_none());
    }

    #[test]
    fn sbe_backoff_triggers_active_quiesce_after_bounded_busy_ticks() {
        let mut io = MockGv100::new(65);
        let (mut sess, _) = HbmSession::begin(&mut io, 82, |_| {});
        let mut def = HbmDeferredStep::new();
        def.record_instability(&mut sess, HbmBackoffReason::EccSbe.bit());
        assert!(!def.dbe_urgent);
        for _ in 0..(MAX_SBE_DEFER_TICKS - 1) {
            def.observe_busy_tick();
            assert!(!def.needs_active_quiesce(&sess));
        }
        def.observe_busy_tick();
        assert!(def.needs_active_quiesce(&sess));
        let out = def
            .poll_and_apply_quiesced(&mut sess, &mut io, true, |_, _| true, |_| {})
            .expect("SBE backoff applies after bounded deferral");
        assert_eq!(sess.backoff.active_ndiv, 78);
        assert_eq!(out.backoff_reason_mask, HbmBackoffReason::EccSbe.bit());
        assert_eq!(def.pending_backoff_ticks, 0);
    }
}
