//! Fan 2.0 / 3.0 PWM Cooler & Acoustic Policy Controller (`OBJFAN` / `RmFan2XOverride`).
//!
//! Reads and programs NVIDIA hardware PWM fan duty cycle (`NV_THERM_PWM0` / `NV_THERM_PWM1`),
//! tachometer RPM (`NV_PMGR_TACH0`), zero-RPM fan-stop hysteresis, and linear thermal
//! fan curves for GeForce/Quadro/workstation cards and Linux `hwmon` (`pwm1`/`fan1_input`).

use crate::gpu::hbm_clock::is_bus_error;
use crate::gpu::registers::RegisterIo;
use nv_rs_abi::NvStatus;

/// `NV_THERM_PWM0` shared/active thermal fan PWM period register (`0x200d8`;
/// verified in 580.178.04 `_nv059252rm` / `_nv059264rm`: `[12:0]` = period,
/// bit `24` = active/shared).
pub const NV_THERM_PWM0_SHARED: u32 = 0x0002_00d8;
/// `NV_THERM_PWM1` shared/active thermal fan PWM duty register (`0x200dc`;
/// verified in 580.178.04 `_nv059252rm`: `[12:0]` = duty high-time).
pub const NV_THERM_PWM1_SHARED: u32 = 0x0002_00dc;
/// Bit 24 of `NV_THERM_PWM0_SHARED`: shared/active PWM output enable (`_nv059264rm`).
pub const PWM0_SHARED_ACTIVE_BIT: u32 = 1 << 24;
const PWM_SHARED_MASK: u32 = 0x1fff;

/// Decodes live fan PWM duty cycle from `NV_THERM_PWM0_SHARED` (`0x200d8`) and
/// `NV_THERM_PWM1_SHARED` (`0x200dc`) as a `UFXP16_16` fraction in `0..=0x10000`
/// (matching `NV2080_CTRL_FAN_COOLER_STATUS_ACTIVE_PWM` `levelCurrent`/`levelTarget`).
///
/// Returns `None` on PRI errors, when `PWM0` bit 24 is clear (e.g., headless
/// passively cooled boards), or when the period field is zero.
pub fn read_live_pwm_fxp16(pwm0: u32, pwm1: u32) -> Option<u32> {
    if is_bus_error(pwm0) || is_bus_error(pwm1) {
        return None;
    }
    if (pwm0 & PWM0_SHARED_ACTIVE_BIT) == 0 {
        return None;
    }
    let period = pwm0 & PWM_SHARED_MASK;
    if period == 0 {
        return None;
    }
    let duty = (pwm1 & PWM_SHARED_MASK).min(period);
    let fxp = ((u64::from(duty) << 16) + u64::from(period) / 2) / u64::from(period);
    Some((fxp as u32).min(0x1_0000))
}

/// `NV_THERM_PWM0` (PWM period in clock ticks).
pub const NV_THERM_PWM0: u32 = 0x0002_00e0;
/// `NV_THERM_PWM1` (PWM high-time duty cycle; bit 31 = trigger/setting_new).
pub const NV_THERM_PWM1: u32 = 0x0002_00e4;
/// `NV_PMGR_TACH0` (fan tachometer pulse period register).
pub const NV_PMGR_TACH0: u32 = 0x0000_e728;

pub const PWM1_SETTING_NEW_BIT: u32 = 1 << 31;

/// Fan operating policy mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FanMode {
    AutoCurve,
    ManualPercent(u8),
}

/// Fan 2.0 / 3.0 cooler & acoustic curve state (`RmFan2XOverride`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanCoolerState {
    pub mode: FanMode,
    pub zero_rpm_stop_temp_c: u8,
    pub zero_rpm_start_temp_c: u8,
    pub max_temp_c: u8,
    pub min_duty_pct: u8,
    pub max_duty_pct: u8,
    pub current_duty_pct: u8,
    pub fan_running: bool,
}

impl Default for FanCoolerState {
    fn default() -> Self {
        Self::new()
    }
}

impl FanCoolerState {
    pub const fn new() -> Self {
        Self {
            mode: FanMode::AutoCurve,
            zero_rpm_stop_temp_c: 45,
            zero_rpm_start_temp_c: 55,
            max_temp_c: 83,
            min_duty_pct: 30,
            max_duty_pct: 100,
            current_duty_pct: 0,
            fan_running: false,
        }
    }

    /// Evaluates the acoustic/thermal fan curve with zero-RPM hysteresis for `temp_c`
    /// and returns the target duty cycle percentage (`0..=100`).
    pub fn evaluate_curve(&mut self, temp_c: u8) -> u8 {
        if let FanMode::ManualPercent(pct) = self.mode {
            let clamped = pct.min(100);
            self.current_duty_pct = clamped;
            self.fan_running = clamped > 0;
            return clamped;
        }
        if !self.fan_running {
            if temp_c < self.zero_rpm_start_temp_c {
                self.current_duty_pct = 0;
                return 0;
            }
            self.fan_running = true;
        } else if temp_c <= self.zero_rpm_stop_temp_c {
            self.fan_running = false;
            self.current_duty_pct = 0;
            return 0;
        }

        let max_duty = self.max_duty_pct.min(100);
        let min_duty = self.min_duty_pct.min(max_duty);
        if temp_c >= self.max_temp_c {
            self.current_duty_pct = max_duty;
            return max_duty;
        }
        let span_t = u32::from(self.max_temp_c.saturating_sub(self.zero_rpm_start_temp_c)).max(1);
        let delta_t = u32::from(temp_c.saturating_sub(self.zero_rpm_start_temp_c));
        let span_d = u32::from(max_duty.saturating_sub(min_duty));
        let duty =
            (u32::from(min_duty) + (delta_t * span_d) / span_t).min(u32::from(max_duty)) as u8;
        self.current_duty_pct = duty;
        duty
    }

    /// Programs hardware `NV_THERM_PWM1` duty cycle (`0..=100%`) relative to `NV_THERM_PWM0` period.
    pub fn apply_pwm_duty(
        &mut self,
        io: &mut impl RegisterIo,
        duty_pct: u8,
    ) -> Result<(), NvStatus> {
        let pct = duty_pct.min(100);
        let raw_pwm0 = io.read32(NV_THERM_PWM0)?;
        if raw_pwm0 == u32::MAX {
            return Err(NvStatus(0x0f)); // NV_ERR_GPU_IS_LOST
        }
        let period = raw_pwm0 & 0x7fff_ffff;
        let effective_period = if period == 0 { 1000 } else { period };
        let hi = ((u64::from(effective_period) * u64::from(pct)) / 100) as u32;
        io.write32(NV_THERM_PWM1, PWM1_SETTING_NEW_BIT | (hi & 0x7fff_ffff))?;
        self.current_duty_pct = pct;
        self.fan_running = pct > 0;
        Ok(())
    }

    /// Reads current fan tachometer RPM from `NV_PMGR_TACH0`.
    pub fn read_tach_rpm(&self, io: &mut impl RegisterIo) -> Result<u32, NvStatus> {
        let raw = io.read32(NV_PMGR_TACH0)?;
        if raw == u32::MAX {
            return Err(NvStatus(0x0f)); // NV_ERR_GPU_IS_LOST
        }
        let period = raw & 0x00ff_ffff;
        if period == 0 {
            return Ok(0);
        }
        // Standard 2-pulses-per-rev tachometer @ 108 MHz reference: RPM = (60 * 108_000_000) / (2 * period).
        Ok((3_240_000_000u64 / u64::from(period)) as u32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockFanRegs {
        pwm0: u32,
        pwm1: u32,
        tach0: u32,
    }

    impl RegisterIo for MockFanRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            match offset {
                NV_THERM_PWM0 => Ok(self.pwm0),
                NV_THERM_PWM1 => Ok(self.pwm1),
                NV_PMGR_TACH0 => Ok(self.tach0),
                _ => Ok(0),
            }
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if offset == NV_THERM_PWM1 {
                self.pwm1 = value;
            }
            Ok(())
        }
    }

    #[test]
    fn fan_zero_rpm_hysteresis_pwm_and_tach_work() {
        let mut regs = MockFanRegs {
            pwm0: 1000,
            pwm1: 0,
            tach0: 1_620_000, // 2000 RPM
        };
        let mut fan = FanCoolerState::new();
        assert_eq!(fan.evaluate_curve(50), 0); // below 55C start threshold
        assert!(fan.evaluate_curve(60) >= 30); // spun up
        assert!(fan.evaluate_curve(50) >= 30); // hysteresis keeps spinning above 45C
        assert_eq!(fan.evaluate_curve(45), 0); // stops at <= 45C

        fan.mode = FanMode::ManualPercent(75);
        let pct = fan.evaluate_curve(40);
        assert_eq!(pct, 75);
        fan.apply_pwm_duty(&mut regs, pct).unwrap();
        assert_eq!(regs.pwm1, PWM1_SETTING_NEW_BIT | 750);
        assert_eq!(fan.read_tach_rpm(&mut regs).unwrap(), 2000);

        // Over-range max_duty_pct is clamped to 100%, and lost GPU reads fail cleanly.
        fan.mode = FanMode::AutoCurve;
        fan.max_duty_pct = 150;
        assert_eq!(fan.evaluate_curve(90), 100);
        regs.pwm0 = u32::MAX;
        regs.tach0 = u32::MAX;
        assert_eq!(fan.apply_pwm_duty(&mut regs, 50), Err(NvStatus(0x0f)));
        assert_eq!(fan.read_tach_rpm(&mut regs), Err(NvStatus(0x0f)));
    }

    #[test]
    fn shared_pwm_decodes_gm200_zero_rpm_and_active_duty() {
        // Physical MSI GeForce GTX 980 Ti (GM200, 10de:17c8 / 1462:3232) idle Zero Frozr:
        // 0x200d8 = 0x0100_00d8 (active, period 216), 0x200dc = 0x0000_0000 (0% duty).
        assert_eq!(read_live_pwm_fxp16(0x0100_00d8, 0x0000_0000), Some(0));
        // 50% duty (108 / 216) -> 0x8000 (UFXP16_16), 100% (216 / 216) -> 0x10000.
        assert_eq!(read_live_pwm_fxp16(0x0100_00d8, 0x0000_006c), Some(0x8000));
        assert_eq!(
            read_live_pwm_fxp16(0x0100_00d8, 0x0000_00d8),
            Some(0x1_0000)
        );
        // Duty above period clamps to 100%.
        assert_eq!(
            read_live_pwm_fxp16(0x0100_00d8, 0x0000_01ff),
            Some(0x1_0000)
        );
        // Headless / inactive PWM (bit 24 clear), zero period, or PRI error yields None.
        assert_eq!(read_live_pwm_fxp16(0x0000_00d8, 0x0000_006c), None);
        assert_eq!(read_live_pwm_fxp16(0x0100_0000, 0x0000_0000), None);
        assert_eq!(read_live_pwm_fxp16(0xbadf_5040, 0x0000_0000), None);
        assert_eq!(read_live_pwm_fxp16(0x0100_00d8, u32::MAX), None);
    }
}
