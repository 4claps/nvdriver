//! PCIe Gen1–Gen5 Link Speed Switching & ASPM Controller (`OBJBIF`).
//!
//! Implements GV100–Blackwell XVE/XP PCIe link status inspection, dynamic Gen1–Gen5
//! target link speed programming, and ASPM L0s/L1 control (`RMEnableASPMAtLoad`,
//! `RMDisableGpuASPMFlags`, `RMBifAggressiveAspm`, `RMAspmL1War3729821`).

use crate::gpu::registers::RegisterIo;
use nv_rs_abi::NvStatus;

/// `NV_XVE_LINK_CONTROL_STATUS` (PCIe capability Link Control/Status mirrored in BAR0).
pub const NV_XVE_LINK_CONTROL_STATUS: u32 = 0x0008_8088;
/// `NV_XVE_LINK_CONTROL_STATUS_2` (Target Link Speed in bits `[3:0]`).
pub const NV_XVE_LINK_CONTROL_STATUS_2: u32 = 0x0008_80a8;
/// `NV_XVE_PRIV_XV_0` (ASPM CYAs / L0s & L1 hardware disables).
pub const NV_XVE_PRIV_XV_0: u32 = 0x0008_8150;

pub const LINK_CTRL_RETRAIN_BIT: u32 = 1 << 5;
pub const LINK_STATUS_TRAINING_BIT: u32 = 1 << 27;
pub const LINK_CTRL_ASPM_MASK: u32 = 0x3;

/// Standard PCIe link generations (encoded 1..=5 in `LINK_STATUS[19:16]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum PcieSpeed {
    Gen1 = 1,
    Gen2 = 2,
    Gen3 = 3,
    Gen4 = 4,
    Gen5 = 5,
}

impl PcieSpeed {
    pub const fn from_raw(raw: u8) -> Option<Self> {
        match raw {
            1 => Some(Self::Gen1),
            2 => Some(Self::Gen2),
            3 => Some(Self::Gen3),
            4 => Some(Self::Gen4),
            5 => Some(Self::Gen5),
            _ => None,
        }
    }

    pub const fn from_u32(raw: u32) -> Option<Self> {
        if raw > u8::MAX as u32 {
            return None;
        }
        Self::from_raw(raw as u8)
    }

    pub const fn gts(self) -> u8 {
        match self {
            Self::Gen1 => 2, // 2.5 GT/s
            Self::Gen2 => 5,
            Self::Gen3 => 8,
            Self::Gen4 => 16,
            Self::Gen5 => 32,
        }
    }
}

/// Resolves the upstream root port / bridge maximum supported PCIe generation (`PCI_EXP_LNKCAP_SLS`),
/// falling back to `fallback` when no upstream PCIe bridge is present (e.g. a virtualized root bus).
#[inline]
pub const fn resolve_upstream_max_speed(upstream_raw: u32, fallback: PcieSpeed) -> PcieSpeed {
    if upstream_raw >= 1 && upstream_raw <= 5 {
        match PcieSpeed::from_raw(upstream_raw as u8) {
            Some(s) => s,
            None => fallback,
        }
    } else {
        fallback
    }
}

/// Resolves the effective `force_pcie_gen` setting for `(domain, bus, dev, func)`:
/// returns a matching entry from `force_pcie_gen_map` (including explicit `0` to disable on
/// a specific GPU/riser), otherwise falls back to the global `force_pcie_gen` parameter (#168).
#[inline]
pub fn effective_pcie_gen_for_bdf(
    global_gen: u32,
    map_spec: &[u8],
    domain: u16,
    bus: u8,
    dev: u8,
    func: u8,
) -> u32 {
    if !map_spec.is_empty() {
        if let Some(val) =
            crate::gpu::hbm_clock::parse_bdf_clock_override_bytes(map_spec, domain, bus, dev, func)
        {
            return val;
        }
    }
    global_gen
}

/// Applies an opt-in PCIe link-speed override with upstream bridge coordination:
/// - Validates `req_gen` in `u32` before narrowing (rejecting out-of-range values like `258`).
/// - Clamps to `min(device_max, upstream_max)`.
/// - Saves the upstream bridge's original `PCI_EXP_LNKCTL2_TLS` before raising it, and
///   restores the saved upstream target if link retraining fails.
pub fn apply_pcie_gen_override_with_upstream<R: RegisterIo>(
    req_gen: u32,
    device_max: PcieSpeed,
    upstream_raw: u32,
    get_upstream_tls: impl FnOnce() -> u32,
    mut set_upstream_tls: impl FnMut(u32) -> i32,
    io: &mut R,
    delay_us: impl FnMut(u32),
) -> Option<(PcieSpeed, PcieSpeed, PcieSpeed)> {
    let requested = PcieSpeed::from_u32(req_gen)?;
    if requested < PcieSpeed::Gen2 {
        return None;
    }
    let upstream_max = resolve_upstream_max_speed(upstream_raw, device_max);
    let effective = requested.min(device_max).min(upstream_max);
    if effective < PcieSpeed::Gen2 {
        return None;
    }
    let bif = PcieBifState::new(device_max);
    let before = bif.read_link_status(io).ok()?.speed;
    if before >= effective {
        return Some((before, effective, before));
    }
    let prev_upstream = get_upstream_tls();
    let set_rc = set_upstream_tls(effective as u32);
    match bif.force_link_speed_with_retrain(io, requested, upstream_max, delay_us) {
        Ok((before, after)) => Some((before, effective, after)),
        Err(_) => {
            if set_rc == 0 && (1..=5).contains(&prev_upstream) && prev_upstream != effective as u32
            {
                let _ = set_upstream_tls(prev_upstream);
            }
            None
        }
    }
}

/// PCIe Active State Power Management (ASPM) mode (`LINK_CONTROL[1:0]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AspmMode {
    Disabled = 0,
    L0s = 1,
    L1 = 2,
    L0sL1 = 3,
}

/// Live PCIe link telemetry (`0x208018*` `NV2080_CTRL_CMD_BUS_GET_PCI_INFO`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcieLinkStatus {
    pub speed: PcieSpeed,
    pub width: u8,
    pub aspm: AspmMode,
}

/// Per-GPU `OBJBIF` PCIe link & ASPM state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PcieBifState {
    pub max_speed: PcieSpeed,
    pub aspm_l1_war_3729821: bool,
    pub disable_aspm_flags: u32,
}

impl Default for PcieBifState {
    fn default() -> Self {
        Self::new(PcieSpeed::Gen3)
    }
}

impl PcieBifState {
    pub const fn new(max_speed: PcieSpeed) -> Self {
        Self {
            max_speed,
            aspm_l1_war_3729821: false,
            disable_aspm_flags: 0,
        }
    }

    /// Reads current PCIe link speed, negotiated lane width, and ASPM mode from `NV_XVE_LINK_CONTROL_STATUS`.
    pub fn read_link_status(&self, io: &mut impl RegisterIo) -> Result<PcieLinkStatus, NvStatus> {
        let reg = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
        let raw_speed = ((reg >> 16) & 0xf) as u8;
        let width = ((reg >> 20) & 0x3f) as u8;
        let aspm = match (reg & LINK_CTRL_ASPM_MASK) as u8 {
            1 => AspmMode::L0s,
            2 => AspmMode::L1,
            3 => AspmMode::L0sL1,
            _ => AspmMode::Disabled,
        };
        let speed = PcieSpeed::from_raw(raw_speed).unwrap_or(PcieSpeed::Gen1);
        Ok(PcieLinkStatus { speed, width, aspm })
    }

    /// Programs target PCIe generation in `NV_XVE_LINK_CONTROL_STATUS_2` and triggers link retrain.
    pub fn set_target_speed(
        &self,
        io: &mut impl RegisterIo,
        target: PcieSpeed,
    ) -> Result<(), NvStatus> {
        if target > self.max_speed {
            return Err(NvStatus(0x1f)); // NV_ERR_INVALID_ARGUMENT
        }
        let cur2 = io.read32(NV_XVE_LINK_CONTROL_STATUS_2)?;
        let next2 = (cur2 & !0xf) | (target as u32);
        io.write32(NV_XVE_LINK_CONTROL_STATUS_2, next2)?;
        let cur1 = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
        io.write32(NV_XVE_LINK_CONTROL_STATUS, cur1 | LINK_CTRL_RETRAIN_BIT)
    }

    fn wait_for_link_training_clear(
        io: &mut impl RegisterIo,
        delay_us: &mut impl FnMut(u32),
    ) -> Result<(), NvStatus> {
        for _ in 0..200 {
            let st = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
            if (st & LINK_STATUS_TRAINING_BIT) == 0 {
                return Ok(());
            }
            delay_us(500);
        }
        Err(NvStatus(0x65)) // NV_ERR_TIMEOUT
    }

    fn retrain_to_effective_speed(
        &self,
        io: &mut impl RegisterIo,
        before: PcieSpeed,
        effective: PcieSpeed,
        mut delay_us: impl FnMut(u32),
    ) -> Result<(PcieSpeed, PcieSpeed), NvStatus> {
        let orig_lcs2 = io.read32(NV_XVE_LINK_CONTROL_STATUS_2)?;
        io.write32(
            NV_XVE_LINK_CONTROL_STATUS_2,
            (orig_lcs2 & !0xf) | (effective as u32),
        )?;
        let mut retrain_triggered = false;
        let result = (|| {
            let cur1 = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
            io.write32(NV_XVE_LINK_CONTROL_STATUS, cur1 | LINK_CTRL_RETRAIN_BIT)?;
            retrain_triggered = true;
            Self::wait_for_link_training_clear(io, &mut delay_us)?;
            let after = self.read_link_status(io)?.speed;
            Ok((before, after))
        })();
        if result.is_err() {
            // Once the target write succeeds, restore the original target on
            // any subsequent error; issue a rollback retrain strobe only if
            // restoring `orig_lcs2` succeeded and a retrain was already kicked off.
            if io.write32(NV_XVE_LINK_CONTROL_STATUS_2, orig_lcs2).is_ok() && retrain_triggered {
                if let Ok(cur1) = io.read32(NV_XVE_LINK_CONTROL_STATUS) {
                    let _ = io.write32(NV_XVE_LINK_CONTROL_STATUS, cur1 | LINK_CTRL_RETRAIN_BIT);
                }
            }
        }
        result
    }

    /// Forces a target PCIe generation (`#168`: mining card Gen1->Gen2 / legacy host Gen3),
    /// clamping to `min(self.max_speed, upstream_max)`, polling `LINK_STATUS_TRAINING_BIT` to
    /// completion, and attempting to restore the original target on subsequent failure.
    pub fn force_link_speed_with_retrain(
        &self,
        io: &mut impl RegisterIo,
        requested: PcieSpeed,
        upstream_max: PcieSpeed,
        delay_us: impl FnMut(u32),
    ) -> Result<(PcieSpeed, PcieSpeed), NvStatus> {
        let before = self.read_link_status(io)?.speed;
        let effective = requested.min(self.max_speed).min(upstream_max);
        if before >= effective {
            return Ok((before, before));
        }
        self.retrain_to_effective_speed(io, before, effective, delay_us)
    }

    /// Transitions the PCIe link in EITHER direction (`Gen3 -> Gen1` on P8 idle or
    /// `Gen1 -> Gen3` on wake, `#397`), clamping to `min(self.max_speed, upstream_max)`.
    /// Also returns the single baseline speed read on entry (`Some(before)`) when a
    /// subsequent step fails so callers never lose the restoration baseline.
    pub fn transition_link_speed_with_retrain_tracked(
        &self,
        io: &mut impl RegisterIo,
        requested: PcieSpeed,
        upstream_max: PcieSpeed,
        mut delay_us: impl FnMut(u32),
    ) -> Result<(PcieSpeed, PcieSpeed), (NvStatus, Option<PcieSpeed>)> {
        let lcs0 = io
            .read32(NV_XVE_LINK_CONTROL_STATUS)
            .map_err(|st| (st, None))?;
        let entry_speed =
            PcieSpeed::from_raw(((lcs0 >> 16) & 0xf) as u8).unwrap_or(PcieSpeed::Gen1);
        let effective = requested.min(self.max_speed).min(upstream_max);
        let before = if (lcs0 & LINK_STATUS_TRAINING_BIT) != 0 {
            // Never report a no-op match or mid-training baseline while an earlier
            // (e.g. rollback) retrain is still in flight: wait for training to settle
            // and use the settled pre-change speed as `before`.
            Self::wait_for_link_training_clear(io, &mut delay_us)
                .map_err(|st| (st, Some(entry_speed)))?;
            self.read_link_status(io)
                .map_err(|st| (st, Some(entry_speed)))?
                .speed
        } else {
            entry_speed
        };
        if before == effective {
            return Ok((before, before));
        }
        self.retrain_to_effective_speed(io, before, effective, delay_us)
            .map(|(_, after)| (before, after))
            .map_err(|st| (st, Some(before)))
    }

    /// Transitions the PCIe link in EITHER direction (`Gen3 -> Gen1` on P8 idle or
    /// `Gen1 -> Gen3` on wake, `#397`), clamping to `min(self.max_speed, upstream_max)`.
    pub fn transition_link_speed_with_retrain(
        &self,
        io: &mut impl RegisterIo,
        requested: PcieSpeed,
        upstream_max: PcieSpeed,
        delay_us: impl FnMut(u32),
    ) -> Result<(PcieSpeed, PcieSpeed), NvStatus> {
        self.transition_link_speed_with_retrain_tracked(io, requested, upstream_max, delay_us)
            .map_err(|(st, _)| st)
    }

    /// Configures PCIe ASPM mode while respecting `RMDisableGpuASPMFlags` and `RMAspmL1War3729821`.
    pub fn configure_aspm(
        &self,
        io: &mut impl RegisterIo,
        requested: AspmMode,
    ) -> Result<AspmMode, NvStatus> {
        let mut bits = requested as u32;
        if self.aspm_l1_war_3729821 || (self.disable_aspm_flags & 0x2) != 0 {
            bits &= !0x2; // mask L1
        }
        if (self.disable_aspm_flags & 0x1) != 0 {
            bits &= !0x1; // mask L0s
        }
        let cur = io.read32(NV_XVE_LINK_CONTROL_STATUS)?;
        io.write32(
            NV_XVE_LINK_CONTROL_STATUS,
            (cur & !LINK_CTRL_ASPM_MASK) | bits,
        )?;
        Ok(match bits {
            1 => AspmMode::L0s,
            2 => AspmMode::L1,
            3 => AspmMode::L0sL1,
            _ => AspmMode::Disabled,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBifRegs {
        lcs: u32,
        lcs2: u32,
    }

    impl RegisterIo for MockBifRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            match offset {
                NV_XVE_LINK_CONTROL_STATUS => Ok(self.lcs),
                NV_XVE_LINK_CONTROL_STATUS_2 => Ok(self.lcs2),
                _ => Ok(0),
            }
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            match offset {
                NV_XVE_LINK_CONTROL_STATUS => self.lcs = value,
                NV_XVE_LINK_CONTROL_STATUS_2 => self.lcs2 = value,
                _ => {}
            }
            Ok(())
        }
    }

    struct FaultBifRegs {
        inner: MockBifRegs,
        fail_at: usize,
        calls: usize,
        rollback_writes: usize,
        fail_rollback: bool,
    }

    impl FaultBifRegs {
        fn new(fail_at: usize) -> Self {
            Self {
                inner: MockBifRegs {
                    lcs: (16 << 20) | (1 << 16),
                    lcs2: 0xa1,
                },
                fail_at,
                calls: 0,
                rollback_writes: 0,
                fail_rollback: false,
            }
        }
        fn check(&mut self) -> Result<(), NvStatus> {
            self.calls += 1;
            if self.calls == self.fail_at {
                Err(NvStatus(0x56))
            } else {
                Ok(())
            }
        }
    }

    impl RegisterIo for FaultBifRegs {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.check()?;
            self.inner.read32(offset)
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.check()?;
            if offset == NV_XVE_LINK_CONTROL_STATUS_2 && value == 0xa1 {
                self.rollback_writes += 1;
                if self.fail_rollback {
                    return Err(NvStatus(0x1f));
                }
            }
            self.inner.write32(offset, value)
        }
    }

    #[test]
    fn retrain_restores_endpoint_target_after_register_errors() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        // LCS read, retrain write, first poll read, final status read.
        for fail_at in 4..=7 {
            let mut regs = FaultBifRegs::new(fail_at);
            assert_eq!(
                bif.force_link_speed_with_retrain(
                    &mut regs,
                    PcieSpeed::Gen3,
                    PcieSpeed::Gen3,
                    |_| {},
                ),
                Err(NvStatus(0x56)),
            );
            assert_eq!(regs.inner.lcs2, 0xa1, "failure at operation {fail_at}");
            assert_eq!(regs.rollback_writes, 1);
        }
    }

    #[test]
    fn retrain_preserves_original_error_if_rollback_also_fails() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        let mut regs = FaultBifRegs::new(6);
        regs.fail_rollback = true;
        assert_eq!(
            bif.force_link_speed_with_retrain(&mut regs, PcieSpeed::Gen3, PcieSpeed::Gen3, |_| {},),
            Err(NvStatus(0x56)),
        );
        assert_eq!(regs.rollback_writes, 1);
    }

    #[test]
    fn retrain_does_not_rollback_before_target_write_succeeds() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        for fail_at in 1..=3 {
            let mut regs = FaultBifRegs::new(fail_at);
            assert_eq!(
                bif.force_link_speed_with_retrain(
                    &mut regs,
                    PcieSpeed::Gen3,
                    PcieSpeed::Gen3,
                    |_| {},
                ),
                Err(NvStatus(0x56)),
            );
            assert_eq!(regs.inner.lcs2, 0xa1);
            assert_eq!(regs.rollback_writes, 0);
        }
    }

    #[test]
    fn retrain_register_failure_restores_endpoint_and_bridge_targets() {
        let mut regs = FaultBifRegs::new(7);
        let mut bridge_tls = 1u32;
        let res = apply_pcie_gen_override_with_upstream(
            3,
            PcieSpeed::Gen3,
            3,
            || 1,
            |v| {
                bridge_tls = v;
                0
            },
            &mut regs,
            |_| {},
        );
        assert_eq!(res, None);
        assert_eq!(bridge_tls, 1);
        assert_eq!(regs.inner.lcs2, 0xa1);
        assert_eq!(regs.rollback_writes, 1);
    }

    #[test]
    fn bif_reads_gen3_x16_switches_speed_and_applies_aspm_war() {
        let mut regs = MockBifRegs {
            lcs: (16 << 20) | (3 << 16), // Gen3 x16
            lcs2: 3,
        };
        let mut bif = PcieBifState::new(PcieSpeed::Gen3);
        let st = bif.read_link_status(&mut regs).unwrap();
        assert_eq!(st.speed, PcieSpeed::Gen3);
        assert_eq!(st.width, 16);

        assert_eq!(
            bif.set_target_speed(&mut regs, PcieSpeed::Gen4),
            Err(NvStatus(0x1f))
        );
        bif.set_target_speed(&mut regs, PcieSpeed::Gen1).unwrap();
        assert_eq!(regs.lcs2 & 0xf, 1);
        assert_ne!(regs.lcs & LINK_CTRL_RETRAIN_BIT, 0);

        bif.aspm_l1_war_3729821 = true;
        let eff = bif.configure_aspm(&mut regs, AspmMode::L0sL1).unwrap();
        assert_eq!(eff, AspmMode::L0s); // L1 masked by WAR 3729821
    }

    #[test]
    fn force_link_speed_upgrades_gen1_to_gen2_and_rolls_back_on_timeout() {
        let mut regs = MockBifRegs {
            lcs: (16 << 20) | (1 << 16), // Gen1 x16
            lcs2: 1,
        };
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        let (before, _after) = bif
            .force_link_speed_with_retrain(&mut regs, PcieSpeed::Gen2, PcieSpeed::Gen2, |_| {})
            .unwrap();
        assert_eq!(before, PcieSpeed::Gen1);
        assert_eq!(regs.lcs2 & 0xf, 2);

        // Stuck LINK_STATUS_TRAINING_BIT must time out and roll back lcs2.
        let mut stuck = MockBifRegs {
            lcs: LINK_STATUS_TRAINING_BIT | (1 << 16),
            lcs2: 1,
        };
        assert_eq!(
            bif.force_link_speed_with_retrain(&mut stuck, PcieSpeed::Gen3, PcieSpeed::Gen3, |_| {}),
            Err(NvStatus(0x65))
        );
        assert_eq!(stuck.lcs2 & 0xf, 1);
    }

    #[test]
    fn upstream_cap_clamps_target_and_per_bdf_map_overrides_global() {
        // Upstream root port advertising Gen2 clamps a Gen4 request safely to Gen2 (#168).
        let upstream = resolve_upstream_max_speed(2, PcieSpeed::Gen4);
        assert_eq!(upstream, PcieSpeed::Gen2);
        assert_eq!(
            resolve_upstream_max_speed(0, PcieSpeed::Gen3),
            PcieSpeed::Gen3
        );
        assert_eq!(
            resolve_upstream_max_speed(99, PcieSpeed::Gen3),
            PcieSpeed::Gen3
        );

        let mut regs = MockBifRegs {
            lcs: (4 << 20) | (1 << 16), // Gen1 x4 mining card
            lcs2: 1,
        };
        let bif = PcieBifState::new(PcieSpeed::Gen4);
        let (before, _) = bif
            .force_link_speed_with_retrain(&mut regs, PcieSpeed::Gen4, upstream, |_| {})
            .unwrap();
        assert_eq!(before, PcieSpeed::Gen1);
        assert_eq!(regs.lcs2 & 0xf, 2);

        // Per-BDF force_pcie_gen_map overrides global setting, including explicit '=0' opt-out.
        let map = b"0000:01:00.0=2, 02:00.0=0, 0001:81:00.0=3";
        assert_eq!(effective_pcie_gen_for_bdf(3, map, 0, 0x01, 0, 0), 2);
        assert_eq!(effective_pcie_gen_for_bdf(3, map, 0, 0x02, 0, 0), 0);
        assert_eq!(effective_pcie_gen_for_bdf(0, map, 1, 0x81, 0, 0), 3);
        assert_eq!(effective_pcie_gen_for_bdf(2, map, 0, 0x03, 0, 0), 2);
    }

    #[test]
    fn override_rejects_u32_overflow_and_restores_upstream_tls_on_retrain_timeout() {
        // Out-of-range u32 (258 -> 2 if truncated to u8) must be rejected without touching regs.
        let mut regs = MockBifRegs {
            lcs: (16 << 20) | (1 << 16),
            lcs2: 1,
        };
        let mut upstream_tls = 1u32;
        let mut writes = 0u32;
        let init_tls = upstream_tls;
        let res = apply_pcie_gen_override_with_upstream(
            258,
            PcieSpeed::Gen3,
            3,
            || init_tls,
            |v| {
                upstream_tls = v;
                writes += 1;
                0
            },
            &mut regs,
            |_| {},
        );
        assert_eq!(res, None);
        assert_eq!(writes, 0);
        assert_eq!(upstream_tls, 1);
        assert_eq!(regs.lcs2, 1);

        // Link already running faster than effective target (e.g. Gen5 with Gen4 device_max)
        // must not lower the upstream bridge target speed.
        let mut gen5_regs = MockBifRegs {
            lcs: (16 << 20) | (5 << 16), // Gen5 x16
            lcs2: 5,
        };
        let mut gen5_upstream_tls = 5u32;
        let mut gen5_writes = 0u32;
        let gen5_res = apply_pcie_gen_override_with_upstream(
            5,
            PcieSpeed::Gen4,
            5,
            || 5,
            |v| {
                gen5_upstream_tls = v;
                gen5_writes += 1;
                0
            },
            &mut gen5_regs,
            |_| {},
        );
        assert_eq!(
            gen5_res,
            Some((PcieSpeed::Gen5, PcieSpeed::Gen4, PcieSpeed::Gen5))
        );
        assert_eq!(gen5_writes, 0);
        assert_eq!(gen5_upstream_tls, 5);
        assert_eq!(gen5_regs.lcs2, 5);

        // Timed-out retrain must roll back both GPU lcs2 and upstream bridge TLS to Gen1.
        let mut stuck = MockBifRegs {
            lcs: LINK_STATUS_TRAINING_BIT | (1 << 16),
            lcs2: 1,
        };
        let mut bridge_tls = 1u32;
        let init_bridge = bridge_tls;
        let res = apply_pcie_gen_override_with_upstream(
            3,
            PcieSpeed::Gen3,
            3,
            || init_bridge,
            |v| {
                bridge_tls = v;
                0
            },
            &mut stuck,
            |_| {},
        );
        assert_eq!(res, None);
        assert_eq!(stuck.lcs2 & 0xf, 1);
        assert_eq!(bridge_tls, 1);

        // Successful retrain retains the new upstream bridge TLS.
        let mut ok_regs = MockBifRegs {
            lcs: (16 << 20) | (1 << 16),
            lcs2: 1,
        };
        let mut ok_bridge_tls = 1u32;
        let init_ok_bridge = ok_bridge_tls;
        let res = apply_pcie_gen_override_with_upstream(
            3,
            PcieSpeed::Gen3,
            3,
            || init_ok_bridge,
            |v| {
                ok_bridge_tls = v;
                0
            },
            &mut ok_regs,
            |_| {},
        );
        assert!(res.is_some());
        assert_eq!(ok_bridge_tls, 3);
        assert_eq!(ok_regs.lcs2 & 0xf, 3);
    }

    #[test]
    fn transition_checks_training_bit_and_skips_rollback_strobe_on_restore_error() {
        let bif = PcieBifState::new(PcieSpeed::Gen3);
        // 1. Even when speed transiently reports Gen3, active training must fail closed
        //    on timeout and preserve `Some(Gen3)` as the recorded baseline.
        let mut training_stuck = MockBifRegs {
            lcs: LINK_STATUS_TRAINING_BIT | (3 << 16),
            lcs2: 3,
        };
        let res = bif.transition_link_speed_with_retrain_tracked(
            &mut training_stuck,
            PcieSpeed::Gen3,
            PcieSpeed::Gen3,
            |_| {},
        );
        assert_eq!(res, Err((NvStatus(0x65), Some(PcieSpeed::Gen3))));

        // 2. If LCS2 restore write fails during rollback, do NOT issue a second retrain strobe.
        struct RestoreFailRegs {
            lcs: u32,
            lcs2: u32,
            lcs2_writes: u32,
            retrain_strobes: u32,
            post_strobe_lcs_reads: u32,
        }
        impl RegisterIo for RestoreFailRegs {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    NV_XVE_LINK_CONTROL_STATUS => {
                        if self.retrain_strobes > 0 {
                            self.post_strobe_lcs_reads += 1;
                            if self.post_strobe_lcs_reads == 1 {
                                return Err(NvStatus(0x20));
                            }
                        }
                        Ok(self.lcs)
                    }
                    NV_XVE_LINK_CONTROL_STATUS_2 => Ok(self.lcs2),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                match offset {
                    NV_XVE_LINK_CONTROL_STATUS_2 => {
                        self.lcs2_writes += 1;
                        if self.lcs2_writes >= 2 {
                            return Err(NvStatus(0x20));
                        }
                        self.lcs2 = value;
                        Ok(())
                    }
                    NV_XVE_LINK_CONTROL_STATUS => {
                        if (value & LINK_CTRL_RETRAIN_BIT) != 0 {
                            self.retrain_strobes += 1;
                        }
                        Ok(())
                    }
                    _ => Ok(()),
                }
            }
        }
        let mut rf = RestoreFailRegs {
            lcs: 3 << 16,
            lcs2: 3,
            lcs2_writes: 0,
            retrain_strobes: 0,
            post_strobe_lcs_reads: 0,
        };
        let err = bif.transition_link_speed_with_retrain_tracked(
            &mut rf,
            PcieSpeed::Gen1,
            PcieSpeed::Gen3,
            |_| {},
        );
        assert_eq!(err, Err((NvStatus(0x20), Some(PcieSpeed::Gen3))));
        assert_eq!(rf.lcs2_writes, 2);
        assert_eq!(rf.retrain_strobes, 1);
    }
}
