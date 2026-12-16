//! Thermal & Power telemetry helpers for NVIDIA 580.178.04 (Maxwell–Blackwell).
//!
//! Includes:
//! - Fixed-point `NvTemp` (`SFXP24_8` signed 24.8 °C) conversion used by
//!   `NV2080_CTRL_CMD_THERMAL_*` (`0x208005xx`) and `NV_THERM_I2CS_SENSOR_00`.
//! - Exact `_nv058425rm` (`0x20802069` utilization query) domain mapping and
//!   `0..=100%` clamping.

use crate::gpu::gr_golden::is_pri_error;

/// Base BAR0 register for `NV_THERM_TEMP1_SENSOR_TSENSE(i)` (`0x20460 + i * 4`,
/// verified in `_nv059300rm`, `_nv059302rm`, `_nv059303rm`).
pub const NV_THERM_TEMP1_SENSOR_TSENSE_BASE: u32 = 0x0002_0460;

/// Single-sensor BAR0 register `NV_THERM_TEMP1_SENSOR_TSENSE_0` (`0x200f8`,
/// verified in `_nv059301rm`).
pub const NV_THERM_TEMP1_SENSOR_TSENSE_0: u32 = 0x0002_00f8;

/// Fixed-point 24.8 signed Celsius (`NvTemp`, 1/256 °C per LSB).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct NvTemp(pub i32);

impl NvTemp {
    pub const fn from_celsius(c: i32) -> Self {
        Self(c << 8)
    }

    pub const fn whole_celsius(self) -> i32 {
        self.0 >> 8
    }

    /// Decodes a raw `NV_THERM_TEMP1_SENSOR_TSENSE` (`0x20460 + idx*4`) register word matching
    /// 580.178.04 `_nv059300rm` / `_nv059302rm` / `_nv059303rm`:
    /// bits `[16:3]` hold signed 14-bit fixed-point (9.5 °C), sign-extended and scaled to 24.8 (`<< 3`).
    pub const fn from_tsense_raw(raw: u32) -> Self {
        Self((((raw << 15) as i32) >> 18) << 3)
    }

    /// Decodes a Turing/Ampere `0x20460` TSENSE reading matching `_nv059300rm`:
    /// bit 30 (`0x4000_0000`) must be set or the sensor is in `NV_ERR_INVALID_STATE` (`0x40`).
    pub const fn decode_tsense_turing(raw: u32) -> Option<Self> {
        if (raw & 0x4000_0000) == 0 {
            None
        } else {
            Some(Self::from_tsense_raw(raw))
        }
    }

    /// Decodes a `0x20460` TSENSE reading matching `_nv059302rm`/`_nv059303rm` (Pascal, GV100):
    /// bits `[30:29]` (`(raw >> 29) & 3`) must be non-zero or the sensor is invalid (`0x40`).
    pub const fn decode_tsense_ada(raw: u32) -> Option<Self> {
        if ((raw >> 29) & 3) == 0 {
            None
        } else {
            Some(Self::from_tsense_raw(raw))
        }
    }

    /// Decodes a `0x200f8` single-sensor TSENSE reading matching `_nv059301rm`:
    /// `sensor_idx != 0` returns `Err(0x56)` (`NV_ERR_NOT_SUPPORTED`),
    /// `(raw >> 29) & 3 == 0` returns `Err(0x40)` (`NV_ERR_INVALID_STATE`),
    /// otherwise returns `Ok(Self::from_tsense_raw(raw))`.
    pub const fn decode_tsense_0x200f8(sensor_idx: u8, raw: u32) -> Result<Self, u32> {
        if sensor_idx != 0 {
            return Err(0x56);
        }
        if ((raw >> 29) & 3) == 0 {
            return Err(0x40);
        }
        Ok(Self::from_tsense_raw(raw))
    }

    /// Temperature for the thermal control tick from the live `0x20460` and `0x20400` words.
    ///
    /// A PRI error or bus-loss word is not a reading. GM107 has no `0x20460` and returns
    /// `0xbadf5040`, which has bit 29 set and would decode to -175.75 °C. Falls back to the
    /// integer `0x20400` sensor; `None` when neither word is usable.
    pub const fn from_control_sensors(tsense: u32, i2cs: u32) -> Option<Self> {
        if let Some(temp) = DieSensor::Indexed.decode(tsense) {
            return Some(temp);
        }
        match i2cs_celsius(i2cs) {
            Some(celsius) => Some(Self::from_celsius(celsius)),
            None => None,
        }
    }
}

/// `0x20400`, read as whole degrees in bits 8:0. nvidia_rs's sensor for chips whose stock
/// sensor is not modelled here ([`DieSensor::for_chip_index`] gives `None`). Stock 580.178.04
/// reads no such register on the chips it is modelled for (`therm_sensor_vectors.rs`).
pub const I2CS_SENSOR: u32 = 0x0002_0400;

/// The whole degrees of a `0x20400` word, `None` for a PRI error, all ones, 0 or above 125.
const fn i2cs_celsius(raw: u32) -> Option<i32> {
    let celsius = raw & 0x1ff;
    if is_pri_error(raw) || celsius == 0 || celsius > 125 {
        None
    } else {
        Some(celsius as i32)
    }
}

/// The internal temperature sensor that 580.178.04 reads for a chip: the function the thermal
/// HAL constructor `_nv006048rm` stores at slot `+0x1b0` for the chip index
/// (`therm_sensor_vectors.rs`, from `tools/generate_therm_sensor_oracle.py`). The temperature
/// path (`_nv059099rm`) asks it for sensor 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DieSensor {
    /// `_nv059301rm`: one sensor at `0x200f8` (chip indices `0x18..=0x1c`, GM107 to GM206).
    Single,
    /// `_nv059302rm` / `_nv059303rm`: sensor 0 at `0x20460` (chip indices `0x1d..=0x22`, GP100
    /// to GP108, then `0x23` (GV100) and the other indices of their masks).
    Indexed,
}

impl DieSensor {
    /// `None` where stock stores `_nv059299rm` (no sensor, `NOT_SUPPORTED`) or `_nv059300rm`
    /// (`0x20460` with a different validity rule; GSP-RM chips, not modelled here).
    pub const fn for_chip_index(index: u32) -> Option<Self> {
        let bit = 1u32 << (index & 0x1f);
        match index >> 5 {
            0 if 0x1f00_0000 & bit != 0 => Some(Self::Single),
            0 if 0xe000_0000 & bit != 0 => Some(Self::Indexed),
            1 if 0x0000_07ef & bit != 0 => Some(Self::Indexed),
            _ => None,
        }
    }

    /// The sensor of a Maxwell or Pascal chip, by its chip index in the legacy chip profiles.
    /// `None` for every other chip: those keep [`I2CS_SENSOR`] (GV100 is not in the profiles;
    /// its own control tick already reads `0x20460`).
    pub fn for_pmc_boot0(boot0: u32) -> Option<Self> {
        crate::gpu::legacy_hal::chip::profile_for_pmc_boot(boot0, 0)
            .and_then(|profile| Self::for_chip_index(profile.hal_index))
    }

    /// The register stock reads for sensor 0.
    pub const fn register(self) -> u32 {
        match self {
            Self::Single => NV_THERM_TEMP1_SENSOR_TSENSE_0,
            Self::Indexed => NV_THERM_TEMP1_SENSOR_TSENSE_BASE,
        }
    }

    /// The reading of a sensor 0 word, as stock decodes it: `None` when bits 30:29 are 0
    /// (stock's `INVALID_STATE`). Also `None` for a PRI error or all-ones word, which stock
    /// does not test: it reads only a register the chip has, so such a word is a lost bus.
    pub const fn decode(self, raw: u32) -> Option<NvTemp> {
        if is_pri_error(raw) {
            return None;
        }
        match self {
            Self::Single => match NvTemp::decode_tsense_0x200f8(0, raw) {
                Ok(temp) => Some(temp),
                Err(_) => None,
            },
            Self::Indexed => NvTemp::decode_tsense_ada(raw),
        }
    }
}

/// The one register [`die_temperature_celsius`] reads for `sensor`: sensor 0 of the chip's die
/// sensor, or [`I2CS_SENSOR`] when the chip's sensor is not modelled.
pub const fn temperature_register(sensor: Option<DieSensor>) -> u32 {
    match sensor {
        Some(sensor) => sensor.register(),
        None => I2CS_SENSOR,
    }
}

/// The GPU temperature in whole degrees (`GpuFacts::temp_celsius`) from the word of
/// [`temperature_register`]. `read` is called once, with that register. `None` when the word
/// is no reading or the degrees are outside 1..=125. Degrees are rounded down, as
/// `NvTemp::whole_celsius` does, so the 1/32 °C fraction is not kept. One read, no retry:
/// stock's `_nv059099rm` spins on an invalid word until the GPU timeout, which the callers
/// (holding the RM API lock) do not (`reports/therm-sensor-rea/README.md`).
pub fn die_temperature_celsius(
    sensor: Option<DieSensor>,
    read: impl FnOnce(u32) -> u32,
) -> Option<i32> {
    let raw = read(temperature_register(sensor));
    let Some(sensor) = sensor else {
        return i2cs_celsius(raw);
    };
    let celsius = sensor.decode(raw)?.whole_celsius();
    (1..=125).contains(&celsius).then_some(celsius)
}

/// Maps `0x20802069` (`_nv058425rm`) public utilization domain (`1` = GPU/GPC, `2` = FB/MCLK)
/// to the internal clock domain bit (`1` or `0x100000`).
pub const fn utilization_internal_domain(public_domain: u32) -> Option<u32> {
    match public_domain {
        1 => Some(0x0000_0001),
        2 => Some(0x0010_0000),
        _ => None,
    }
}

/// Clamps raw utilization percentage to `0..=100` matching `_nv058425rm` (`< 0x65`).
pub const fn clamp_utilization_pct(raw_pct: u32) -> u32 {
    if raw_pct < 0x65 {
        raw_pct
    } else {
        100
    }
}

/// RM status codes used by PMGR/Thermal/Perf/Fan control handlers in 580.178.04.
pub mod pmgr_status {
    pub const NV_OK: u32 = 0x00;
    pub const NV_ERR_INVALID_ARGUMENT: u32 = 0x1f;
    pub const NV_ERR_INVALID_STATE: u32 = 0x40;
    pub const NV_ERR_NOT_SUPPORTED: u32 = 0x56;
}

/// Public clock domains (`NV2080_CTRL_CLK_DOMAIN_*`) across Maxwell–Blackwell.
pub mod clk_domain {
    pub const GPC2CLK: u32 = 0x0000_0001;
    pub const XBAR2CLK: u32 = 0x0000_0002;
    pub const LTC2CLK: u32 = 0x0000_0004;
    pub const MCLK: u32 = 0x0000_0010;
    pub const HOSTCLK: u32 = 0x0000_0020;
    pub const SYS2CLK: u32 = 0x0000_0080;
    pub const HUB2CLK: u32 = 0x0000_0100;
    pub const PWRCLK: u32 = 0x0000_0200;
    pub const UTILSCLK: u32 = 0x0000_0400;
    pub const PCIEGENCLK: u32 = 0x0000_0800;
    pub const GPCCLK: u32 = 0x0010_0000;
}

/// Perf P-state entry describing target clock frequencies (kHz) and voltage (uV).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PStateEntry {
    /// P-state number (`0` = P0 max perf, `8` = P8 idle, `12` = P12).
    pub pstate_id: u8,
    pub gpc_khz: u32,
    pub mclk_khz: u32,
    pub sys_khz: u32,
    pub xbar_khz: u32,
    pub voltage_uv: u32,
    pub pcie_gen: u8,
}

/// Clock & P-state domain table for a GPU (no-std fixed capacity).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClockPerfTable {
    pub supported_domains: u32,
    pub current_pstate: u8,
    pub perf_counters: [u32; 5],
    pub pstates: [PStateEntry; 4],
    pub pstate_count: u8,
}

impl ClockPerfTable {
    /// Hardware-faithful Tesla V100 (GV100) SXM2-32GB P-state & clock domain defaults.
    pub const fn gv100_default() -> Self {
        Self {
            supported_domains: clk_domain::GPC2CLK
                | clk_domain::XBAR2CLK
                | clk_domain::MCLK
                | clk_domain::SYS2CLK
                | clk_domain::HUB2CLK
                | clk_domain::PWRCLK
                | clk_domain::UTILSCLK
                | clk_domain::PCIEGENCLK
                | clk_domain::GPCCLK,
            current_pstate: 0,
            perf_counters: [0; 5],
            pstates: [
                PStateEntry {
                    pstate_id: 0,
                    gpc_khz: 1_530_000,
                    mclk_khz: 877_000,
                    sys_khz: 1_380_000,
                    xbar_khz: 1_380_000,
                    voltage_uv: 850_000,
                    pcie_gen: 3,
                },
                PStateEntry {
                    pstate_id: 2,
                    gpc_khz: 1_200_000,
                    mclk_khz: 877_000,
                    sys_khz: 1_100_000,
                    xbar_khz: 1_100_000,
                    voltage_uv: 780_000,
                    pcie_gen: 3,
                },
                PStateEntry {
                    pstate_id: 8,
                    gpc_khz: 135_000,
                    mclk_khz: 405_000,
                    sys_khz: 135_000,
                    xbar_khz: 135_000,
                    voltage_uv: 650_000,
                    pcie_gen: 1,
                },
                PStateEntry {
                    pstate_id: 0,
                    gpc_khz: 0,
                    mclk_khz: 0,
                    sys_khz: 0,
                    xbar_khz: 0,
                    voltage_uv: 0,
                    pcie_gen: 0,
                },
            ],
            pstate_count: 3,
        }
    }

    /// Validates a single requested domain bit matching `_nv058684rm` (`0x20802607`):
    /// must be non-zero, a single power-of-two bit (`(dom & (dom - 1)) == 0`), and
    /// present in `supported_domains`. Returns `Ok(())` or `Err(NV_ERR_INVALID_ARGUMENT)`.
    pub const fn validate_single_domain(&self, domain_bit: u32) -> Result<(), u32> {
        if domain_bit == 0 {
            return Ok(());
        }
        if (domain_bit & domain_bit.wrapping_sub(1)) != 0
            || (domain_bit & self.supported_domains) == 0
        {
            return Err(pmgr_status::NV_ERR_INVALID_ARGUMENT);
        }
        Ok(())
    }

    /// Exact `_nv058506rm` (`0x20802069` perf counter lookup):
    /// `index < 5` returns `Ok(perf_counters[index])`, otherwise `Err(0x1f)`.
    pub const fn get_perf_counter(&self, index: u32) -> Result<u32, u32> {
        if index < 5 {
            Ok(self.perf_counters[index as usize])
        } else {
            Err(pmgr_status::NV_ERR_INVALID_ARGUMENT)
        }
    }

    /// Looks up a P-state entry by `pstate_id` (`0`, `2`, `8`, ...).
    pub const fn pstate(&self, pstate_id: u8) -> Option<PStateEntry> {
        let mut i = 0usize;
        let count = self.pstate_count as usize;
        while i < count && i < self.pstates.len() {
            if self.pstates[i].pstate_id == pstate_id {
                return Some(self.pstates[i]);
            }
            i += 1;
        }
        None
    }

    /// Transitions to a supported P-state, returning the active entry.
    pub fn set_pstate(&mut self, pstate_id: u8) -> Result<PStateEntry, u32> {
        if let Some(entry) = self.pstate(pstate_id) {
            self.current_pstate = pstate_id;
            Ok(entry)
        } else {
            Err(pmgr_status::NV_ERR_INVALID_ARGUMENT)
        }
    }
}

/// PMU RPC message header/payload matching `_nv058606rm` (`0x20802620` -> `_nv060790rm`).
///
/// In 580.178.04 `_nv058606rm`, the 16-byte PMU RPC packet is laid out as:
/// - `bytes[0..2]` (`u16` LE): `0x0009` for policy type `0`, `0x0109` for policy types `1` / `2`.
/// - `bytes[8]`: policy type (`0`, `1`, or `2`).
/// - `bytes[9]`: target flag (for policy type `2`).
/// - `bytes[12..16]` (`u32` LE): limit value in mW (for policy type `1`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PmuRpcPacket {
    pub unit_id: u8,
    pub flags: u8,
    pub policy_type: u8,
    pub target_flag: u8,
    pub limit_value: u32,
}

impl PmuRpcPacket {
    /// Encodes a 16-byte PMU RPC buffer matching `_nv058606rm` bit-for-bit.
    pub const fn encode_pwr_policy(
        policy_type: u8,
        target_flag: u8,
        limit_mw: u32,
    ) -> Result<[u8; 16], u32> {
        let mut buf = [0u8; 16];
        match policy_type {
            0 => {
                buf[0] = 0x09;
            }
            1 => {
                buf[0] = 0x09;
                buf[1] = 0x01;
                buf[8] = 1;
                let le = limit_mw.to_le_bytes();
                buf[12] = le[0];
                buf[13] = le[1];
                buf[14] = le[2];
                buf[15] = le[3];
            }
            2 => {
                buf[0] = 0x09;
                buf[1] = 0x01;
                buf[8] = 2;
                buf[9] = target_flag;
            }
            _ => return Err(pmgr_status::NV_ERR_NOT_SUPPORTED),
        }
        Ok(buf)
    }

    /// Decodes a 16-byte PMU RPC buffer back into structured fields.
    pub const fn decode_pwr_policy(buf: &[u8; 16]) -> Result<Self, u32> {
        if buf[0] != 0x09 {
            return Err(pmgr_status::NV_ERR_INVALID_ARGUMENT);
        }
        let policy_type = buf[8];
        if policy_type > 2 {
            return Err(pmgr_status::NV_ERR_NOT_SUPPORTED);
        }
        let limit_value = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]);
        Ok(Self {
            unit_id: buf[0],
            flags: buf[1],
            policy_type,
            target_flag: buf[9],
            limit_value,
        })
    }
}

/// Power policy state matching `_nv058605rm` (`0x20802609`) and `_nv058606rm` (`0x20802620`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerPolicyState {
    /// Disabled flag (`pmgr + 0x152`): when `true`, handlers return `NV_ERR_NOT_SUPPORTED`.
    pub disabled: bool,
    /// `pmgr + 0xaec`: policy mask / header word.
    pub policy_mask: u32,
    /// `pmgr + 0xaf0..0xb18`: 10 policy limit/status words (mW).
    pub limit_words: [u32; 10],
    /// `pmgr + 0xbb0`: active policy type (`0` = default, `1` = mW cap, `2` = target flag).
    pub policy_type: u8,
    /// `pmgr + 0xbb1`: target flag for type 2.
    pub target_flag: u8,
    /// `pmgr + 0xbb4`: active power cap in milliwatts.
    pub limit_mw: u32,
    /// Hardware minimum/default/maximum power limits in milliwatts.
    pub min_limit_mw: u32,
    pub default_limit_mw: u32,
    pub max_limit_mw: u32,
}

impl PowerPolicyState {
    /// Tesla V100 SXM2-32GB (300W TDP, 100W..300W cap range).
    pub const fn gv100_default() -> Self {
        Self {
            disabled: false,
            policy_mask: 0x0000_0001,
            limit_words: [300_000, 300_000, 100_000, 300_000, 0, 0, 0, 0, 0, 0],
            policy_type: 1,
            target_flag: 0,
            limit_mw: 300_000,
            min_limit_mw: 100_000,
            default_limit_mw: 300_000,
            max_limit_mw: 300_000,
        }
    }

    /// Serializes the exact 0x38-byte `NV2080_CTRL_PMGR_PWR_POLICY_STATUS` payload
    /// matching `_nv058605rm` (`0x20802609`).
    pub fn serialize_status_0x38(&self, out: &mut [u8; 0x38]) -> Result<(), u32> {
        if self.disabled {
            return Err(pmgr_status::NV_ERR_NOT_SUPPORTED);
        }
        *out = [0u8; 0x38];
        out[0..4].copy_from_slice(&self.policy_mask.to_le_bytes());
        let mut i = 0usize;
        while i < 10 {
            let off = 4 + i * 4;
            out[off..off + 4].copy_from_slice(&self.limit_words[i].to_le_bytes());
            i += 1;
        }
        out[0x2c] = self.policy_type;
        out[0x31] = self.target_flag;
        out[0x34..0x38].copy_from_slice(&self.limit_mw.to_le_bytes());
        Ok(())
    }

    /// Applies a `0x20802620` (`_nv058606rm`) update and returns the exact 16-byte PMU RPC payload.
    pub fn apply_control_0x38(&mut self, inp: &[u8; 0x38]) -> Result<[u8; 16], u32> {
        if self.disabled {
            return Err(pmgr_status::NV_ERR_NOT_SUPPORTED);
        }
        let policy_type = inp[0x2c];
        let target_flag = inp[0x31];
        let limit_mw = u32::from_le_bytes([inp[0x34], inp[0x35], inp[0x36], inp[0x37]]);
        let rpc = PmuRpcPacket::encode_pwr_policy(policy_type, target_flag, limit_mw)?;

        self.policy_mask = u32::from_le_bytes([inp[0], inp[1], inp[2], inp[3]]);
        let mut i = 0usize;
        while i < 10 {
            let off = 4 + i * 4;
            self.limit_words[i] =
                u32::from_le_bytes([inp[off], inp[off + 1], inp[off + 2], inp[off + 3]]);
            i += 1;
        }
        self.policy_type = policy_type;
        self.target_flag = target_flag;
        if policy_type == 1 {
            let lo = self.min_limit_mw.min(self.max_limit_mw);
            let hi = self.min_limit_mw.max(self.max_limit_mw);
            self.limit_mw = limit_mw.clamp(lo, hi);
        }
        Ok(rpc)
    }

    /// Sets the enforced power cap in milliwatts, clamping/validating against `[min, max]`.
    pub fn set_power_limit_mw(&mut self, limit_mw: u32) -> Result<[u8; 16], u32> {
        if self.disabled {
            return Err(pmgr_status::NV_ERR_NOT_SUPPORTED);
        }
        if limit_mw < self.min_limit_mw || limit_mw > self.max_limit_mw {
            return Err(pmgr_status::NV_ERR_INVALID_ARGUMENT);
        }
        self.policy_type = 1;
        self.limit_mw = limit_mw;
        self.limit_words[0] = limit_mw;
        PmuRpcPacket::encode_pwr_policy(1, self.target_flag, limit_mw)
    }
}

/// Closed-loop & open-loop GPC NAFLL power-cap governor (`#136`, `#853`).
///
/// Enforces `nvidia-smi -pl <watts>` (`gpu.power_limit_mw`) live inside the 5 Hz (`200 ms`)
/// power-cap loop:
/// - When live board power (`hw_power_mw: Some(mw)`) is available, steps GPC NAFLL down
///   proportionally to overshoot (`((mw - limit_mw) / 4_000).clamp(2, 24)` NDIV per 200 ms tick)
///   so a 95 W overshoot (`280 W -> 185 W`) converges within `<= 2 s`, and steps back up smoothly
///   (`((limit_mw - mw) / 15_000).clamp(2, 6)` NDIV) once power sits >= 10 W below the limit.
/// - When no live power sensor is present (`hw_power_mw: None`, e.g., third-party SXM2-to-PCIe
///   adapters), proportionally caps GPC NAFLL between boot floor (`74` = 555 MHz) and `target_ndiv`
///   according to `limit_mw / max_tdp_mw`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerCapGovernor {
    max_tdp_mw: u32,
    floor_ndiv: u16,
    closed_loop_cap: u16,
}

impl PowerCapGovernor {
    pub const fn new(max_tdp_mw: u32, floor_ndiv: u16, initial_ndiv: u16) -> Self {
        Self {
            max_tdp_mw,
            floor_ndiv,
            closed_loop_cap: initial_ndiv,
        }
    }

    /// Computes the effective GPC NAFLL NDIV cap for this tick (200 ms at 5 Hz).
    pub fn tick(&mut self, limit_mw: u32, target_ndiv: u16, hw_power_mw: Option<u32>) -> u16 {
        if target_ndiv <= self.floor_ndiv || limit_mw == 0 {
            self.closed_loop_cap = target_ndiv;
            return target_ndiv;
        }
        if let Some(mw) = hw_power_mw {
            if self.closed_loop_cap == 0 || self.closed_loop_cap > target_ndiv {
                self.closed_loop_cap = target_ndiv;
            }
            if mw > limit_mw {
                let overshoot_mw = mw - limit_mw;
                let step = (overshoot_mw / 4_000).clamp(2, 24) as u16;
                self.closed_loop_cap = self
                    .closed_loop_cap
                    .saturating_sub(step)
                    .max(self.floor_ndiv);
            } else if mw.saturating_add(10_000) < limit_mw {
                let headroom_mw = limit_mw - mw;
                let step = (headroom_mw / 15_000).clamp(2, 6) as u16;
                self.closed_loop_cap = self.closed_loop_cap.saturating_add(step).min(target_ndiv);
            }
            return self.closed_loop_cap;
        }
        // Open-loop fallback when no live I2C/PMU power sensor is present.
        if limit_mw >= self.max_tdp_mw {
            self.closed_loop_cap = target_ndiv;
            return target_ndiv;
        }
        const IDLE_BASE_MW: u32 = 100_000;
        let span_mw = u64::from(self.max_tdp_mw.saturating_sub(IDLE_BASE_MW).max(1));
        let avail_mw = u64::from(limit_mw.saturating_sub(IDLE_BASE_MW)).min(span_mw);
        let ndiv_span = u64::from(target_ndiv.saturating_sub(self.floor_ndiv));
        let cap = self
            .floor_ndiv
            .saturating_add(((ndiv_span * avail_mw) / span_mw) as u16);
        self.closed_loop_cap = cap.clamp(self.floor_ndiv, target_ndiv);
        self.closed_loop_cap
    }

    /// Returns the current closed-loop GPC NDIV ceiling enforced by the board-power governor.
    #[inline]
    pub const fn closed_loop_cap(&self) -> u16 {
        self.closed_loop_cap
    }

    /// Synchronizes `closed_loop_cap` down to an externally applied clock cap (such as a thermal
    /// clamp) so releasing that clamp resumes ramping by at most one governor up-step from the
    /// applied NDIV.
    pub fn clamp_closed_loop_cap(&mut self, max_ndiv: u16) {
        if self.closed_loop_cap > max_ndiv {
            self.closed_loop_cap = max_ndiv;
        }
    }
}

/// Thermal policy thresholds (`SFXP24_8` `NvTemp`) and throttle evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalPolicyState {
    pub target_temp: NvTemp,
    pub slowdown_temp: NvTemp,
    pub shutdown_temp: NvTemp,
    pub acoustic_limit_temp: NvTemp,
}

/// Thermal throttle level derived from current sensor temperature vs policy thresholds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThermalThrottleLevel {
    Nominal,
    AcousticCap,
    HardwareSlowdown,
    EmergencyShutdown,
}

impl ThermalPolicyState {
    /// Standard Tesla V100 thermal policy (83°C target, 87°C slowdown, 90°C shutdown).
    pub const fn gv100_default() -> Self {
        Self {
            target_temp: NvTemp::from_celsius(83),
            slowdown_temp: NvTemp::from_celsius(87),
            shutdown_temp: NvTemp::from_celsius(90),
            acoustic_limit_temp: NvTemp::from_celsius(80),
        }
    }

    pub const fn evaluate(&self, current: NvTemp) -> ThermalThrottleLevel {
        if current.0 >= self.shutdown_temp.0 {
            ThermalThrottleLevel::EmergencyShutdown
        } else if current.0 >= self.slowdown_temp.0 {
            ThermalThrottleLevel::HardwareSlowdown
        } else if current.0 >= self.acoustic_limit_temp.0 {
            ThermalThrottleLevel::AcousticCap
        } else {
            ThermalThrottleLevel::Nominal
        }
    }
}

/// Fan control mode matching `_nv058570rm` (`0x20802608` mode byte at `+0x2a08`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FanControlMode {
    /// Automatic PMU thermal curve (`0`).
    Auto = 0,
    /// Forced/manual PWM override (`1`).
    Manual = 1,
    /// Passive / unsupported (`2`, e.g. SXM2 datacenter board without local fan).
    Unsupported = 2,
}

/// Fan cooler & PWM duty-cycle controller state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FanPolicyState {
    pub mode: FanControlMode,
    pub min_pct: u8,
    pub max_pct: u8,
    pub current_pct: u8,
    /// PWM period in raw ticks (`NV_THERM_PWM0_PERIOD`).
    pub pwm_period: u32,
    pub tach_rpm: u32,
}

impl FanPolicyState {
    /// Passive datacenter card (Tesla V100 SXM2: no local fan).
    pub const fn passive_board() -> Self {
        Self {
            mode: FanControlMode::Unsupported,
            min_pct: 0,
            max_pct: 100,
            current_pct: 0,
            pwm_period: 0,
            tach_rpm: 0,
        }
    }

    /// Active air-cooled board with standard 25 kHz PWM (`pwm_period = 1080` at 27 MHz XTAL).
    pub const fn active_default() -> Self {
        Self {
            mode: FanControlMode::Auto,
            min_pct: 30,
            max_pct: 100,
            current_pct: 35,
            pwm_period: 1080,
            tach_rpm: 1500,
        }
    }

    /// Decodes `_nv058570rm` (`0x20802608`) override flag byte (`+0x2a08`) and HAL probe result.
    pub const fn decode_mode_0x20802608(
        override_byte: u8,
        hal_status: u32,
        hal_enabled: u8,
    ) -> Result<u8, u32> {
        match override_byte {
            1 => Ok(1),
            2 => Ok(0),
            _ => {
                if hal_status == 0 {
                    Ok(if hal_enabled != 0 { 1 } else { 0 })
                } else if hal_status == pmgr_status::NV_ERR_NOT_SUPPORTED {
                    Ok(2)
                } else {
                    Err(hal_status)
                }
            }
        }
    }

    /// Computes raw PWM high-time ticks (`NV_THERM_PWM1_HI`) from percentage `pct`,
    /// clamped to `[min_pct, max_pct]` and rounded to nearest tick.
    pub const fn compute_pwm_hi(&self, pct: u8) -> u32 {
        let lo = if self.min_pct <= self.max_pct {
            self.min_pct
        } else {
            self.max_pct
        };
        let hi = if self.max_pct >= self.min_pct {
            self.max_pct
        } else {
            self.min_pct
        };
        let clamped = if pct < lo {
            lo
        } else if pct > hi {
            hi
        } else {
            pct
        };
        ((self.pwm_period as u64 * clamped as u64 + 50) / 100) as u32
    }

    /// Computes linear fan curve percentage from `temp` between `temp_min` and `temp_max`.
    pub const fn curve_pct(&self, temp: NvTemp, temp_min: NvTemp, temp_max: NvTemp) -> u8 {
        if self.max_pct <= self.min_pct || temp.0 <= temp_min.0 || temp_max.0 <= temp_min.0 {
            return self.min_pct;
        }
        if temp.0 >= temp_max.0 {
            return self.max_pct;
        }
        let span_t = (temp_max.0 as i64 - temp_min.0 as i64) as u64;
        let cur_t = (temp.0 as i64 - temp_min.0 as i64) as u64;
        let span_p = (self.max_pct - self.min_pct) as u64;
        self.min_pct + ((cur_t * span_p) / span_t) as u8
    }
}

/// Evaluates whether the GR engine is busy for the BAR0 fallback utilization
/// sampler when hardware PMU/PERF utilization counters are unavailable.
///
/// Mirrors the `_nv033729rm` (`gr_golden::wait_gr_idle`) idle gate: if `PMC_ENABLE`
/// (`0x200`) has `PGRAPH` (bit 12) disabled or `NV_PGRAPH_PRI_FECS_CURRENT_CTX`
/// (`0x409b00`) has bit 31 (`VALID`) clear, no GR context is resident and stale
/// uninitialized status bits (e.g., `0x400700 = 0x00400081` and `0x2640 = 0x80000000`
/// observed on idle GM200 before GR bring-up) are treated as idle (`false`).
pub const fn gr_fallback_busy(
    pmc_enable: u32,
    gr_cur_ctx: u32,
    gr_status: u32,
    eng_status: u32,
) -> bool {
    if is_pri_error(pmc_enable) || is_pri_error(gr_cur_ctx) {
        return false;
    }
    if (pmc_enable & (1 << 12)) == 0 || (gr_cur_ctx & 0x8000_0000) == 0 {
        return false;
    }
    let gr_busy = !is_pri_error(gr_status) && (gr_status & 1) != 0;
    let eng_busy = !is_pri_error(eng_status) && (eng_status & 0x8000_0000) != 0;
    gr_busy || eng_busy
}

#[cfg(test)]
#[path = "therm_sensor_vectors.rs"]
mod therm_sensor_vectors;

#[cfg(test)]
mod tests {
    use super::*;

    /// The sensor the vectors' reader stands for.
    fn sensor_of(reader: &str) -> Option<DieSensor> {
        match reader {
            "_nv059301rm" => Some(DieSensor::Single),
            "_nv059302rm" | "_nv059303rm" => Some(DieSensor::Indexed),
            _ => None,
        }
    }

    #[test]
    fn die_sensor_per_chip_index_matches_nv006048rm() {
        let vectors = super::therm_sensor_vectors::PROVIDER_VECTORS;
        assert_eq!(vectors.len(), 0x80);
        for &(index, reader) in vectors {
            assert_eq!(
                DieSensor::for_chip_index(index),
                sensor_of(reader),
                "chip index {index:#x} ({reader})"
            );
        }
        // GM107 (0x18) to GM206 (0x1c) read 0x200f8; GP100 (0x1d) to GP108 (0x22) and GV100
        // (0x23) read 0x20460.
        assert_eq!(DieSensor::for_chip_index(0x18), Some(DieSensor::Single));
        assert_eq!(DieSensor::for_chip_index(0x22), Some(DieSensor::Indexed));
        assert_eq!(DieSensor::for_chip_index(0x23), Some(DieSensor::Indexed));
    }

    #[test]
    fn die_sensor_decode_matches_the_stock_readers() {
        for &(reader, sensor, raw, register, status, value) in
            super::therm_sensor_vectors::READ_VECTORS
        {
            let die = sensor_of(reader).unwrap();
            if sensor != 0 {
                // The temperature path asks for sensor 0 only; stock refuses sensor 1 here.
                assert_ne!(status, 0, "{reader} sensor {sensor} {raw:#x}");
                continue;
            }
            assert_eq!(register, die.register(), "{reader}");
            let stock = (status == 0).then_some(NvTemp(value));
            // nvidia_rs's own rule: a PRI error or all-ones word is no reading.
            let expected = if is_pri_error(raw) { None } else { stock };
            assert_eq!(die.decode(raw), expected, "{reader} {raw:#x}");
        }
    }

    #[test]
    fn die_temperature_reads_one_register_of_the_chip() {
        const GM107: u32 = 0x1170_00a2;
        const GP104: u32 = 0x1340_00a1;
        const GV100: u32 = 0x1400_00a1;
        let read = |boot0: u32, word: u32| {
            let mut seen = 0;
            let celsius = die_temperature_celsius(DieSensor::for_pmc_boot0(boot0), |reg| {
                seen = reg;
                word
            });
            (seen, celsius)
        };
        // [O] stock-clock.HCQg1REx (GTX 750 Ti): the lowest and highest 0x200f8 words,
        // 27.94 and 31.03 C.
        assert_eq!(read(GM107, 0x2000_1bf0), (0x2_00f8, Some(27)));
        assert_eq!(read(GM107, 0x2000_1f08), (0x2_00f8, Some(31)));
        assert_eq!(read(GP104, 0x2000_1f08), (0x2_0460, Some(31)));
        // Chips outside the Maxwell/Pascal profiles keep the integer 0x20400 sensor.
        assert_eq!(read(GV100, 0x1f), (I2CS_SENSOR, Some(31)));
        // No reading: bits 30:29 clear, a PRI error, all ones, or outside 1..=125 degrees.
        assert_eq!(read(GM107, 0x0000_1f08).1, None);
        assert_eq!(read(GM107, 0xbadf_1100).1, None);
        assert_eq!(read(GP104, 0xbadf_5040).1, None);
        assert_eq!(read(GM107, u32::MAX).1, None);
        assert_eq!(read(GM107, 0x2000_0000 | (126 << 8)).1, None);
        assert_eq!(read(GM107, 0x2000_0000 | (125 << 8)).1, Some(125));
        assert_eq!(read(GM107, 0x2000_0000 | (1 << 8)).1, Some(1));
        assert_eq!(read(GM107, 0x2000_0000 | 0xf8).1, None);
        assert_eq!(read(GV100, 0).1, None);
        assert_eq!(read(GV100, 0xbadf_5040).1, None);
    }

    #[test]
    fn nvtemp_fixed_point_and_tsense_decode() {
        let t = NvTemp::from_celsius(42);
        assert_eq!(t.0, 42 * 256);
        assert_eq!(t.whole_celsius(), 42);
        // 35.5 C in 9.5 fixed point at bits [16:3] = (((35 << 5) | 16) << 3) = 0x2380
        let raw_35_5 = 0x4000_0000 | (((35u32 << 5) | 16) << 3);
        let ts = NvTemp::decode_tsense_turing(raw_35_5).unwrap();
        assert_eq!(ts.0, 35 * 256 + 128);
        assert_eq!(ts.whole_celsius(), 35);
        assert_eq!(NvTemp::decode_tsense_ada(raw_35_5), Some(ts));
        // Negative temperature: -10.25 C = -328 in 9.5 -> 0x3eb8 << 3 = 0x1f5c0
        let raw_neg = 0x2000_0000 | ((0x3eb8u32) << 3);
        assert_eq!(NvTemp::decode_tsense_turing(raw_neg), None);
        assert_eq!(NvTemp::decode_tsense_ada(raw_neg), Some(NvTemp(-2624)));
        assert_eq!(NvTemp::decode_tsense_ada(0x0000_2380), None);
        assert_eq!(NvTemp::decode_tsense_0x200f8(0, raw_35_5), Ok(ts));
        assert_eq!(NvTemp::decode_tsense_0x200f8(0, raw_neg), Ok(NvTemp(-2624)));
        assert_eq!(NvTemp::decode_tsense_0x200f8(0, 0x0000_2380), Err(0x40));
        assert_eq!(NvTemp::decode_tsense_0x200f8(1, raw_35_5), Err(0x56));
    }

    #[test]
    fn control_temperature_ignores_pri_errors_gtx_850m() {
        // [O] GTX 850M (GM107, 10de:1391), stock 580.178.04, read-only, three samples:
        // (0x200f8, 0x20400, nvidia-smi degrees C). 0x20460 read 0xbadf5040 throughout.
        assert_eq!(
            NvTemp::decode_tsense_ada(0xbadf_5040),
            Some(NvTemp(-44_992))
        );
        for (tsense_0, i2cs, smi) in [
            (0x2000_3498, 0x34, 52),
            (0x2000_3a48, 0x3a, 58),
            (0x2000_38c0, 0x38, 56),
        ] {
            let single = NvTemp::decode_tsense_0x200f8(0, tsense_0).unwrap();
            assert_eq!(single.whole_celsius(), smi);
            assert_eq!(
                NvTemp::from_control_sensors(0xbadf_5040, i2cs),
                Some(NvTemp::from_celsius(smi))
            );
        }
        // A valid TSENSE word wins over the integer sensor.
        let raw_35 = 0x4000_0000 | ((35u32 << 5) << 3);
        assert_eq!(
            NvTemp::from_control_sensors(raw_35, 52),
            Some(NvTemp::from_celsius(35))
        );
        assert_eq!(NvTemp::from_control_sensors(u32::MAX, u32::MAX), None);
        assert_eq!(NvTemp::from_control_sensors(0, 0), None);
        assert_eq!(NvTemp::from_control_sensors(0xbadf_5040, 0xbadf_5040), None);
    }

    #[test]
    fn utilization_domain_and_clamp_match_nv058425rm() {
        assert_eq!(utilization_internal_domain(1), Some(1));
        assert_eq!(utilization_internal_domain(2), Some(0x10_0000));
        assert_eq!(utilization_internal_domain(3), None);
        assert_eq!(clamp_utilization_pct(0), 0);
        assert_eq!(clamp_utilization_pct(100), 100);
        assert_eq!(clamp_utilization_pct(101), 100);
    }

    #[test]
    fn pmu_clocks_power_thermal_fan_roundtrip() {
        let mut clk = ClockPerfTable::gv100_default();
        assert_eq!(clk.validate_single_domain(clk_domain::GPC2CLK), Ok(()));
        assert_eq!(clk.validate_single_domain(0x3), Err(0x1f)); // non-power-of-2
        assert_eq!(clk.validate_single_domain(0x0000_0008), Err(0x1f)); // unsupported
        clk.perf_counters[3] = 0x1234_5678;
        assert_eq!(clk.get_perf_counter(3), Ok(0x1234_5678));
        assert_eq!(clk.get_perf_counter(5), Err(0x1f));
        assert_eq!(clk.set_pstate(8).unwrap().gpc_khz, 135_000);
        assert_eq!(clk.set_pstate(15), Err(0x1f));

        let mut pwr = PowerPolicyState::gv100_default();
        let rpc = pwr.set_power_limit_mw(250_000).unwrap();
        assert_eq!(&rpc[0..2], &[0x09, 0x01]);
        assert_eq!(rpc[8], 1);
        assert_eq!(
            u32::from_le_bytes([rpc[12], rpc[13], rpc[14], rpc[15]]),
            250_000
        );
        let dec = PmuRpcPacket::decode_pwr_policy(&rpc).unwrap();
        assert_eq!(dec.policy_type, 1);
        assert_eq!(dec.limit_value, 250_000);
        assert_eq!(pwr.set_power_limit_mw(50_000), Err(0x1f));
        assert_eq!(PmuRpcPacket::encode_pwr_policy(3, 0, 0), Err(0x56));

        let mut status_buf = [0u8; 0x38];
        pwr.serialize_status_0x38(&mut status_buf).unwrap();
        assert_eq!(status_buf[0x2c], 1);
        assert_eq!(
            u32::from_le_bytes([
                status_buf[0x34],
                status_buf[0x35],
                status_buf[0x36],
                status_buf[0x37]
            ]),
            250_000
        );

        let therm = ThermalPolicyState::gv100_default();
        assert_eq!(
            therm.evaluate(NvTemp::from_celsius(70)),
            ThermalThrottleLevel::Nominal
        );
        assert_eq!(
            therm.evaluate(NvTemp::from_celsius(82)),
            ThermalThrottleLevel::AcousticCap
        );
        assert_eq!(
            therm.evaluate(NvTemp::from_celsius(87)),
            ThermalThrottleLevel::HardwareSlowdown
        );
        assert_eq!(
            therm.evaluate(NvTemp::from_celsius(91)),
            ThermalThrottleLevel::EmergencyShutdown
        );

        let fan = FanPolicyState::active_default();
        assert_eq!(fan.compute_pwm_hi(0), 324); // clamped to 30% of 1080
        assert_eq!(fan.compute_pwm_hi(50), 540);
        assert_eq!(fan.compute_pwm_hi(100), 1080);
        assert_eq!(
            fan.curve_pct(
                NvTemp::from_celsius(60),
                NvTemp::from_celsius(40),
                NvTemp::from_celsius(80)
            ),
            65
        );
        assert_eq!(FanPolicyState::decode_mode_0x20802608(1, 0, 0), Ok(1));
        assert_eq!(FanPolicyState::decode_mode_0x20802608(2, 0, 1), Ok(0));
        assert_eq!(FanPolicyState::decode_mode_0x20802608(0, 0x56, 0), Ok(2));
    }

    #[test]
    fn power_cap_governor_enforces_closed_loop_and_open_loop_limits() {
        let mut gov = PowerCapGovernor::new(300_000, 74, 172);
        // Closed-loop: 20 W overshoot steps down proportionally by 5 NDIV; 5 W overshoot by 2 NDIV.
        assert_eq!(gov.tick(200_000, 172, Some(220_000)), 167);
        assert_eq!(gov.tick(200_000, 172, Some(205_000)), 165);
        // Within 10 W hysteresis band holds steady.
        assert_eq!(gov.tick(200_000, 172, Some(195_000)), 165);
        // Below hysteresis band steps back up smoothly.
        assert_eq!(gov.tick(200_000, 172, Some(180_000)), 167);

        // Open-loop (no INA3221 sensor): 200 W cap lowers 172 NDIV proportionally.
        let cap_200 = gov.tick(200_000, 172, None);
        assert!(cap_200 > 74 && cap_200 < 172);
        // Full 300 W TDP restores unthrottled target NDIV.
        assert_eq!(gov.tick(300_000, 172, None), 172);

        // High-TDP open-loop calculation must not overflow u32.
        let mut big_gov = PowerCapGovernor::new(1_200_000, 100, 5000);
        let cap = big_gov.tick(900_000, 5000, None);
        assert!(cap > 100 && cap < 5000);

        // Inverted fan min/max or wide negative-to-positive temperature range must not panic.
        let mut inverted = FanPolicyState::active_default();
        inverted.min_pct = 80;
        inverted.max_pct = 40;
        assert_eq!(
            inverted.curve_pct(
                NvTemp::from_celsius(60),
                NvTemp::from_celsius(-40),
                NvTemp::from_celsius(90)
            ),
            80
        );
        assert_eq!(inverted.compute_pwm_hi(50), 540);
    }

    #[test]
    fn power_cap_governor_multi_gpu_4x_convergence_and_floor_clamping() {
        // Simulate 4 independent V100 SXM2 GPUs under sustained GEMM load with distinct
        // power caps (150 W, 200 W, 250 W, 300 W) and linear power-vs-NDIV plant model.
        let caps_mw = [150_000u32, 200_000, 250_000, 300_000];
        let mut govs = [
            PowerCapGovernor::new(300_000, 74, 172),
            PowerCapGovernor::new(300_000, 74, 172),
            PowerCapGovernor::new(300_000, 74, 172),
            PowerCapGovernor::new(300_000, 74, 172),
        ];
        let mut ndivs = [172u16; 4];

        for _tick in 0..80 {
            for i in 0..4 {
                // Synthetic load power: 80 W base + 2.24 W per NDIV above 74 (299.52 W at 172).
                let simulated_mw = 80_000u32 + u32::from(ndivs[i].saturating_sub(74)) * 2_240;
                ndivs[i] = govs[i].tick(caps_mw[i], 172, Some(simulated_mw));
                assert!(ndivs[i] >= 74 && ndivs[i] <= 172);
            }
        }
        // Strict monotonic ordering across independent GPUs and steady-state within cap.
        assert!(ndivs[0] < ndivs[1] && ndivs[1] < ndivs[2] && ndivs[2] < ndivs[3]);
        assert_eq!(ndivs[3], 172);
        for i in 0..4 {
            let steady_mw = 80_000u32 + u32::from(ndivs[i].saturating_sub(74)) * 2_240;
            assert!(
                steady_mw <= caps_mw[i] + 5_000,
                "gpu {i} steady power {steady_mw} mW exceeded cap {} mW",
                caps_mw[i]
            );
        }

        // Removing power cap (limit_mw = 0) restores full target NDIV immediately.
        for gov in &mut govs {
            assert_eq!(gov.tick(0, 172, Some(280_000)), 172);
        }
    }

    #[test]
    fn power_cap_governor_fast_convergence_within_2s_at_5hz() {
        // #853: Starting from 280 W under sustained FP16 GEMM (NDIV 172), applying -pl 185 W
        // must converge to <= 185 W within <= 10 ticks (<= 2.0 s at 5 Hz) and hold stably.
        let mut gov = PowerCapGovernor::new(300_000, 74, 172);
        let mut ndiv = 172u16;
        let mut converged_tick = None;
        for tick in 1..=25u32 {
            let sim_mw = 80_000u32 + u32::from(ndiv.saturating_sub(74)) * 2_040;
            ndiv = gov.tick(185_000, 172, Some(sim_mw));
            let next_mw = 80_000u32 + u32::from(ndiv.saturating_sub(74)) * 2_040;
            if converged_tick.is_none() && next_mw <= 185_000 {
                converged_tick = Some(tick);
            }
        }
        let t = converged_tick.expect("governor must converge <= 185 W");
        assert!(
            t <= 10,
            "expected convergence within <= 10 ticks (2 s), took {t}"
        );
        let steady_mw = 80_000u32 + u32::from(ndiv.saturating_sub(74)) * 2_040;
        assert!(
            (175_000..=185_000).contains(&steady_mw),
            "expected steady power in [175, 185] W, got {steady_mw} mW"
        );
    }

    #[test]
    fn gr_fallback_busy_treats_no_resident_context_as_idle() {
        // Physical idle GM200 (MSI GTX 980 Ti) before GR context load:
        // 0x200 = 0xdc2df1e1, 0x409b00 = 0, 0x400700 = 0x00400081, 0x2640 = 0x80000000.
        assert!(!gr_fallback_busy(
            0xdc2d_f1e1,
            0x0000_0000,
            0x0040_0081,
            0x8000_0000
        ));
        // GR disabled in PMC_ENABLE (bit 12 clear) -> idle.
        assert!(!gr_fallback_busy(
            0xdc2d_e1e1,
            0x8000_1234,
            0x0000_0001,
            0x8000_0000
        ));
        // Resident context + non-STATE_BUSY bit 22 only -> idle.
        assert!(!gr_fallback_busy(
            0xdc2d_f1e1,
            0x8000_1234,
            0x0040_0000,
            0x0000_0000
        ));
        // Resident context + STATE_BUSY bit 0 or ENGINE_STATUS bit 31 -> busy.
        assert!(gr_fallback_busy(
            0xdc2d_f1e1,
            0x8000_1234,
            0x0000_0001,
            0x0000_0000
        ));
        assert!(gr_fallback_busy(
            0xdc2d_f1e1,
            0x8000_1234,
            0x0000_0000,
            0x8000_0000
        ));
        // PRI errors -> idle.
        assert!(!gr_fallback_busy(
            0xbadf_5000,
            0x8000_1234,
            0x0000_0001,
            0x8000_0000
        ));
        assert!(!gr_fallback_busy(
            0xdc2d_f1e1,
            0x8000_1234,
            0xbadf_1100,
            u32::MAX
        ));
    }
}
