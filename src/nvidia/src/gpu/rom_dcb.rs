//! Original DCB header decoder `_nv000066rm` and signature gate `_nv000071rm`.
use super::rom_validate::SafetyError;
use nv_rs_abi::NvStatus;
fn put(output: &mut [u8; 60], index: usize, value: u32) {
    output[index..index + 4].copy_from_slice(&value.to_le_bytes());
}
/// CPU-image subset. The original initial raw version-byte read is unchecked;
/// an out-of-backing pointer is an explicit safety error here.
pub fn parse_header(
    data: &[u8],
    offset: u32,
    output: &mut [u8; 60],
) -> Result<NvStatus, SafetyError> {
    let offset = offset as usize;
    let version = *data.get(offset).ok_or(SafetyError::Bounds)?;
    if !(0x40..=0x43).contains(&version) {
        return Ok(NvStatus(0x40));
    }
    output.fill(0);
    let base_bytes = if version == 0x43 { 53 } else { 23 };
    let Some(base) = data.get(offset..offset.saturating_add(base_bytes)) else {
        return Ok(NvStatus(0x37));
    };
    let length = base[1] as usize;
    if (version == 0x43 && length < 53) || (version != 0x43 && length < 23) {
        return Ok(NvStatus(0x40));
    }
    let needed = if version == 0x43 {
        53
    } else if length >= 35 {
        35
    } else if length >= 27 {
        27
    } else if length >= 25 {
        25
    } else {
        23
    };
    let Some(input) = data.get(offset..offset.saturating_add(needed)) else {
        return Ok(NvStatus(0x37));
    };
    let mut values = [0u32; 17];
    for index in 0..4 {
        values[index] = u32::from(input[index]);
    }
    let mut position = 4;
    for (index, value) in values.iter_mut().enumerate().skip(4) {
        let bytes = if version == 0x43 {
            if index == 12 {
                1
            } else {
                4
            }
        } else if index == 5 || index >= 15 {
            4
        } else if index == 12 {
            1
        } else {
            2
        };
        if position + bytes > needed {
            break;
        }
        // Fixed-width loads keep this ROM parser free of memcpy in the kernel object.
        *value = match bytes {
            1 => u32::from(input[position]),
            2 => u32::from(crate::le::idx::u16(input, position)),
            _ => crate::le::idx::u32(input, position),
        };
        position += bytes;
    }
    put(output, 0, values[1]);
    output[4] = values[2] as u8;
    output[5] = values[3] as u8;
    for (index, value) in values.iter().enumerate().take(12).skip(4) {
        put(output, 8 + (index - 4) * 4, *value);
    }
    output[40] = ((values[12] >> 6) & 1) as u8;
    output[41] = (values[12] >> 7) as u8;
    if version == 0x43 || length >= 25 {
        put(output, 44, values[13]);
    }
    if version == 0x43 || length >= 27 {
        put(output, 48, values[14]);
    }
    if version == 0x43 || length >= 35 {
        put(output, 52, values[15]);
        put(output, 56, values[16]);
    }
    Ok(NvStatus::OK)
}
/// Both owned image/DCB metadata objects are present in this subset. On parser
/// failure clear their respective +510/+17c fields; a parsed wrong signature
/// fails without those mutations. Caller retains the actual image owner.
pub fn check_signature(
    data: &[u8],
    offset: u32,
    primary_510: &mut u32,
    dcb_17c: &mut u32,
) -> Result<NvStatus, SafetyError> {
    let mut header = [0; 60];
    let status = parse_header(data, offset, &mut header)?;
    if status != NvStatus::OK {
        *primary_510 = 0;
        *dcb_17c = 0;
        return Ok(NvStatus(0xffff));
    }
    Ok(
        if u32::from_le_bytes(header[12..16].try_into().unwrap()) == 0x4edcbdcb {
            NvStatus::OK
        } else {
            NvStatus(0xffff)
        },
    )
}

/// DCB 4.x display device type (`word0 & 0xf`) matching `_nv021849rm` / `_nv060138rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DcbDeviceType {
    Crt = 0,
    Tv = 1,
    Tmds = 2,
    Lvds = 3,
    Sdi = 5,
    Dp = 6,
    Wfd = 8,
    Eol = 0xe,
    Skip = 0xf,
}

impl DcbDeviceType {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v & 0xf {
            0 => Some(Self::Crt),
            1 => Some(Self::Tv),
            2 => Some(Self::Tmds),
            3 => Some(Self::Lvds),
            5 => Some(Self::Sdi),
            6 => Some(Self::Dp),
            8 => Some(Self::Wfd),
            0xe => Some(Self::Eol),
            0xf => Some(Self::Skip),
            _ => None,
        }
    }
}

/// Unpacked DCB 4.x display device entry (8 bytes: `path_word`, `caps_word`)
/// matching `_nv021849rm` and `_nv060138rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dcb4xDeviceEntry {
    pub dev_type: u8,
    pub i2c_port: u8,
    pub head_mask: u8,
    pub connector_index: u8,
    pub bus: u8,
    pub location: u8,
    pub boot_device: bool,
    pub or_mask: u8,
    pub sor_link_mask: u8,
    pub raw_path: u32,
    pub raw_caps: u32,
}

impl Dcb4xDeviceEntry {
    /// Decodes an 8-byte DCB 4.x device entry `(path_word, caps_word)`.
    pub const fn decode(raw_path: u32, raw_caps: u32) -> Self {
        Self {
            dev_type: (raw_path & 0xf) as u8,
            i2c_port: ((raw_path >> 4) & 0xf) as u8,
            head_mask: ((raw_path >> 8) & 0xf) as u8,
            connector_index: ((raw_path >> 12) & 0xf) as u8,
            bus: ((raw_path >> 16) & 0xf) as u8,
            location: ((raw_path >> 20) & 0x3) as u8,
            boot_device: ((raw_path >> 22) & 0x1) != 0,
            or_mask: ((raw_path >> 24) & 0xf) as u8,
            sor_link_mask: ((raw_caps >> 4) & 0x3) as u8,
            raw_path,
            raw_caps,
        }
    }

    /// DCB 4.x type `0xe` terminates the display device table.
    pub const fn is_eol(&self) -> bool {
        self.dev_type == 0xe
    }

    /// DCB 4.x type `0xf` marks a skipped display device entry.
    pub const fn is_skip(&self) -> bool {
        self.dev_type == 0xf
    }

    pub const fn device_type(&self) -> Option<DcbDeviceType> {
        DcbDeviceType::from_u8(self.dev_type)
    }
}

/// Unpacked DCB 4.x connector table entry (4 bytes) per the NVIDIA DCB 4.x specification:
/// - bits `7:0`: `connector_type` (`0xff` = skip)
/// - bits `11:8`: `location`
/// - bits `12..=13` (A/B), `16..=17` (C/D), `24..=26` (E/F/G): `hotplug_mask` (bits `0..=6`)
/// - bits `14..=15` (DPA/DPB), `18..=19` (DPC/DPD): `dp2tmds_dongle`
/// - bits `30:28`: `lcd_id`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DcbConnectorEntry {
    pub connector_type: u8,
    pub location: u8,
    pub hotplug_mask: u8,
    pub dp2tmds_dongle: bool,
    pub lcd_id: u8,
    pub raw: u32,
}

impl DcbConnectorEntry {
    pub const fn decode(raw: u32) -> Self {
        let hotplug_mask =
            (((raw >> 12) & 0x3) | (((raw >> 16) & 0x3) << 2) | (((raw >> 24) & 0x7) << 4)) as u8;
        let dp2tmds_dongle = (((raw >> 14) & 0x3) | ((raw >> 18) & 0x3)) != 0;
        Self {
            connector_type: (raw & 0xff) as u8,
            location: ((raw >> 8) & 0xf) as u8,
            hotplug_mask,
            dp2tmds_dongle,
            lcd_id: ((raw >> 28) & 0x7) as u8,
            raw,
        }
    }

    /// `0xff` terminates the DCB connector table.
    pub const fn is_skip(&self) -> bool {
        self.connector_type == 0xff
    }
}

/// Sentinel value in CCB 4.1 (`0x1f`) indicating no physical I2C or AUX port is assigned. The
/// decoder also uses it for a port that stock does not assign (see [`DcbI2cEntry`]).
pub const CCB_PORT_NONE: u8 = 0x1f;

/// CCB 4.0 access method (entry bits `31:24`) that stock assigns an I2C port for.
pub const CCB_ACCESS_I2C: u8 = 0x05;
/// CCB 4.0 access method (entry bits `31:24`) that stock assigns a DP AUX port for.
pub const CCB_ACCESS_DP_AUX: u8 = 0x06;
/// CCB 4.0 access method of an unused entry (stock skips it without a log call).
pub const CCB_ACCESS_UNUSED: u8 = 0xff;

/// One DCB Communications Control Block (CCB) entry (4 bytes) as stock 580.178.04 assigns it.
///
/// Stock `_nv021796rm` takes each raw entry word and the CCB version byte (`_nv021802rm` stores
/// it at display +0x208) and, per CCB index, calls the OBJI2C port setter (slot +0x240,
/// `_nv036790rm`) with a physical I2C port and a speed, the DP AUX port setter (`_nv026419rm`)
/// with a physical AUX port, or neither:
///
/// - CCB version `<= 0x40` (CCB 4.0): the access method is bits `31:24`.
///   - [`CCB_ACCESS_I2C`]: I2C port bits `3:0`, speed code bits `7:4`. No AUX port.
///   - [`CCB_ACCESS_DP_AUX`]: AUX port bits `3:0`. No I2C port.
///   - [`CCB_ACCESS_UNUSED`]: nothing. Any other method (the reserved NV04/NV4E/PMGR values):
///     a log call and nothing.
///   - The hybrid-pad bit 8 and the partner port in bits `12:9` do not change either port.
/// - CCB version `> 0x40` (CCB 4.1): I2C port bits `4:0` and AUX port bits `9:5`, each assigned
///   unless it is [`CCB_PORT_NONE`]; speed code bits `31:28`.
///
/// `write_port`/`read_port` hold the I2C port and `aux_channel` the AUX port stock assigns, or
/// [`CCB_PORT_NONE`] when it assigns none. `speed_khz` is the speed of the assigned I2C port with
/// both OBJI2C speed flags set (see [`DcbI2cEntry::bus_speed_khz`]), or 0 without an I2C port.
/// `access_type` is bits `31:24` for CCB 4.0; for CCB 4.1 it is `0xff` when neither port is
/// assigned, else `0x06` with an AUX port and `0x05` without. Vectors:
/// `tools/generate_ccb_entry_oracle.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DcbI2cEntry {
    pub write_port: u8,
    pub read_port: u8,
    pub access_type: u8,
    pub aux_channel: u8,
    pub speed_khz: u16,
    pub ccb_v41: bool,
    pub raw: u32,
}

impl DcbI2cEntry {
    const fn new(i2c_port: u8, aux_port: u8, access_type: u8, ccb_v41: bool, raw: u32) -> Self {
        let entry = Self {
            write_port: i2c_port,
            read_port: i2c_port,
            access_type,
            aux_channel: aux_port,
            speed_khz: 0,
            ccb_v41,
            raw,
        };
        Self {
            speed_khz: entry.bus_speed_khz(true, true),
            ..entry
        }
    }

    /// Decodes a CCB 4.0 (`version <= 0x40`) entry.
    pub const fn decode(raw: u32) -> Self {
        let access_type = (raw >> 24) as u8;
        let port = (raw & 0xf) as u8;
        let (i2c_port, aux_port) = match access_type {
            CCB_ACCESS_I2C => (port, CCB_PORT_NONE),
            CCB_ACCESS_DP_AUX => (CCB_PORT_NONE, port),
            _ => (CCB_PORT_NONE, CCB_PORT_NONE),
        };
        Self::new(i2c_port, aux_port, access_type, false, raw)
    }

    /// Decodes a CCB 4.1 (`version > 0x40`) entry.
    pub const fn decode_v41(raw: u32) -> Self {
        let i2c_port = (raw & 0x1f) as u8;
        let aux_port = ((raw >> 5) & 0x1f) as u8;
        let access_type = if i2c_port == CCB_PORT_NONE && aux_port == CCB_PORT_NONE {
            CCB_ACCESS_UNUSED
        } else if aux_port != CCB_PORT_NONE {
            CCB_ACCESS_DP_AUX
        } else {
            CCB_ACCESS_I2C
        };
        Self::new(i2c_port, aux_port, access_type, true, raw)
    }

    /// Decodes an entry of a CCB table with version byte `version`: stock uses the CCB 4.1
    /// layout above 0x40 (`cmpl $0x40, 0x208(%rbx); jbe`) and the CCB 4.0 layout otherwise.
    pub const fn decode_for_version(version: u8, raw: u32) -> Self {
        if version > 0x40 {
            Self::decode_v41(raw)
        } else {
            Self::decode(raw)
        }
    }

    pub const fn is_unused(&self) -> bool {
        self.access_type == CCB_ACCESS_UNUSED
    }

    /// Physical DP AUX port index if stock assigns one for this entry.
    pub const fn aux_port(&self) -> Option<u8> {
        if self.aux_channel != CCB_PORT_NONE {
            Some(self.aux_channel)
        } else {
            None
        }
    }

    /// Physical PMGR I2C bus index if stock assigns one for this entry and it is below 10.
    pub const fn pmgr_i2c_port(&self) -> Option<u8> {
        if self.write_port < 10 {
            Some(self.write_port)
        } else {
            None
        }
    }

    /// I2C speed code: bits `7:4` (CCB 4.0) or `31:28` (CCB 4.1).
    pub const fn speed_code(&self) -> u8 {
        if self.ccb_v41 {
            (self.raw >> 28) as u8
        } else {
            ((self.raw >> 4) & 0xf) as u8
        }
    }

    /// The I2C speed in kHz stock passes with the I2C port, or 0 when it assigns no I2C port.
    /// Code 3 gives 400 kHz only when OBJI2C+0x24a is set (`fast_400`; the registry key
    /// `RMI2cSpeed = 100` clears it) and code 8 gives 300 kHz only when OBJI2C+0x24b is set
    /// (`rate_300`); otherwise, and for codes 0, 1 and 9..=15, stock uses 100 kHz.
    pub const fn bus_speed_khz(&self, fast_400: bool, rate_300: bool) -> u16 {
        if self.write_port == CCB_PORT_NONE {
            return 0;
        }
        match self.speed_code() {
            2 => 200,
            3 if fast_400 => 400,
            4 => 800,
            5 => 1600,
            6 => 3400,
            7 => 60,
            8 if rate_300 => 300,
            _ => 100,
        }
    }
}

/// Unpacked DCB 4.0 (`"1d"`) and DCB 4.1 (`"1d1w"`) GPIO table entry
/// matching `_nv059910rm` (`0x64262c0`) bit-for-bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DcbGpioEntry {
    pub pin: u8,
    pub function: u8,
    pub off_data: u8,
    pub off_enable: u8,
    pub on_data: u8,
    pub on_enable: u8,
    pub pwm: u8,
    pub mode: u8,
    pub input_hw_enum: u8,
    pub output_hw_enum: u8,
    pub init_state: u8,
}

impl DcbGpioEntry {
    /// Decodes a DCB 4.0 32-bit GPIO entry (`_nv059910rm` `version == 0x40`).
    /// Returns `None` if the entry is marked unused (`function == 0xff`).
    pub const fn decode_v40(word: u32) -> Option<Self> {
        let function = ((word >> 8) & 0xff) as u8;
        if function == 0xff {
            return None;
        }
        let output_hw_enum = ((word >> 16) & 0x7) as u8;
        let pin = if output_hw_enum == 1 {
            0xff
        } else {
            (word & 0x1f) as u8
        };
        Some(Self {
            pin,
            function,
            off_data: ((word >> 27) & 1) as u8,
            off_enable: ((word >> 28) & 1) as u8,
            on_data: ((word >> 29) & 1) as u8,
            on_enable: ((word >> 30) & 1) as u8,
            pwm: ((word >> 31) & 1) as u8,
            mode: ((word >> 25) & 3) as u8,
            input_hw_enum: ((word >> 5) & 7) as u8,
            output_hw_enum,
            init_state: ((word >> 24) & 1) as u8,
        })
    }

    /// Decodes a DCB 4.1 48-bit (`u32`, `u16`) GPIO entry (`_nv059910rm` `version == 0x41`).
    /// Returns `None` if the entry is marked unused (`function == 0xff`).
    pub const fn decode_v41(word0: u32, word1: u16) -> Option<Self> {
        let function = ((word0 >> 8) & 0xff) as u8;
        if function == 0xff {
            return None;
        }
        let disabled = (word0 & 0x40) != 0;
        let pin = if disabled { 0xff } else { (word0 & 0x3f) as u8 };
        Some(Self {
            pin,
            function,
            off_data: ((word1 >> 4) & 1) as u8,
            off_enable: ((word1 >> 5) & 1) as u8,
            on_data: ((word1 >> 6) & 1) as u8,
            on_enable: ((word1 >> 7) & 1) as u8,
            pwm: ((word0 >> 31) & 1) as u8,
            mode: ((word0 >> 16) & 0xff) as u8,
            input_hw_enum: (word1 & 0xf) as u8,
            output_hw_enum: ((word0 >> 29) & 1) as u8,
            init_state: ((word0 >> 7) & 1) as u8,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    struct Case {
        spec: [u32; 6],
        status: u32,
        output: [u8; 60],
        gate: u32,
        primary: u32,
        dcb: u32,
    }
    include!("rom_dcb_vectors.rs");
    #[test]
    fn original_header_bytes_status_and_gate_mutations_match() {
        for (index, case) in DCB_CASES.iter().enumerate() {
            let [declared, offset, version, length, flags, magic] = case.spec;
            let mut data = [0u8; 256];
            for (i, value) in data.iter_mut().enumerate() {
                *value = (i * 7 + 3) as u8;
            }
            let off = offset as usize;
            data[off..off + 4].copy_from_slice(&[version as u8, length as u8, 5, 8]);
            let magic_offset = off + if version == 0x43 { 8 } else { 6 };
            data[magic_offset..magic_offset + 4].copy_from_slice(&magic.to_le_bytes());
            data[off + if version == 0x43 { 36 } else { 22 }] = flags as u8;
            let data = &data[..declared as usize];
            let mut output = [0xa5; 60];
            assert_eq!(
                parse_header(data, offset, &mut output).unwrap().0,
                case.status,
                "case {index}"
            );
            assert_eq!(output, case.output, "case {index}");
            let mut primary = 0xaabbccdd;
            let mut dcb = 0x11223344;
            assert_eq!(
                check_signature(data, offset, &mut primary, &mut dcb)
                    .unwrap()
                    .0,
                case.gate,
                "case {index}"
            );
            assert_eq!((primary, dcb), (case.primary, case.dcb), "case {index}");
        }
    }
    #[test]
    fn unchecked_original_pointer_does_not_escape_backing() {
        let mut out = [0xa5; 60];
        assert_eq!(parse_header(&[], 0, &mut out), Err(SafetyError::Bounds));
        assert_eq!(out, [0xa5; 60]);
    }

    #[test]
    fn dcb4x_device_connector_i2c_and_gpio_unpack_match_580() {
        // DP device on SOR2 (or_mask=4), head_mask=0xf, connector=2, i2c=3, link_mask=1
        let dev = Dcb4xDeviceEntry::decode(0x0441_2f36, 0x0000_0010);
        assert_eq!(dev.device_type(), Some(DcbDeviceType::Dp));
        assert_eq!(dev.i2c_port, 3);
        assert_eq!(dev.head_mask, 0xf);
        assert_eq!(dev.connector_index, 2);
        assert_eq!(dev.or_mask, 4);
        assert_eq!(dev.sor_link_mask, 1);
        assert!(dev.boot_device);
        assert!(!dev.is_eol());

        // DCB 4.x connector entry: type=0x46 (DP), location=3 (bits 11:8), Hotplug C (bit 16)
        let conn = DcbConnectorEntry::decode(0x0001_0346);
        assert_eq!(conn.connector_type, 0x46);
        assert_eq!(conn.location, 3);
        assert_eq!(conn.hotplug_mask, 0x04);
        assert!(!conn.dp2tmds_dongle);
        assert_eq!(conn.lcd_id, 0);

        // Hotplug A (bit 12), DP2DVI A (bit 14), Hotplug E (bit 24), LCDID=2 (bits 30:28)
        let conn2 = DcbConnectorEntry::decode(0x2100_5161);
        assert_eq!(conn2.connector_type, 0x61);
        assert_eq!(conn2.location, 1);
        assert_eq!(conn2.hotplug_mask, 0x11);
        assert!(conn2.dp2tmds_dongle);
        assert_eq!(conn2.lcd_id, 2);

        // CCB 4.0 I2C access: port 3:0, speed 7:4 (0: 100 kHz); bits 23:8 select nothing.
        let i2c = DcbI2cEntry::decode(0x0505_0102);
        assert_eq!(i2c.write_port, 2);
        assert_eq!(i2c.read_port, 2);
        assert_eq!(i2c.speed_khz, 100);
        assert_eq!(i2c.access_type, 5);
        assert_eq!(i2c.aux_port(), None);
        assert_eq!(i2c.pmgr_i2c_port(), Some(2));
        assert!(!i2c.is_unused());

        // CCB 4.1 hybrid, I2C-only, AUX-only, and unused (0x3ff) entries
        let ccb_hybrid = DcbI2cEntry::decode_for_version(0x41, 0x1000_0066);
        assert_eq!(ccb_hybrid.pmgr_i2c_port(), Some(6));
        assert_eq!(ccb_hybrid.aux_port(), Some(3));
        assert!(!ccb_hybrid.is_unused());
        let ccb_aux4 = DcbI2cEntry::decode_for_version(0x41, 0x1000_0087);
        assert_eq!(ccb_aux4.pmgr_i2c_port(), Some(7));
        assert_eq!(ccb_aux4.aux_port(), Some(4));
        let ccb_i2c_only = DcbI2cEntry::decode_for_version(0x41, 0x1000_03e0);
        assert_eq!(ccb_i2c_only.pmgr_i2c_port(), Some(0));
        assert_eq!(ccb_i2c_only.aux_port(), None);
        let ccb_unused = DcbI2cEntry::decode_for_version(0x41, 0x0000_03ff);
        assert!(ccb_unused.is_unused());
        assert_eq!(ccb_unused.pmgr_i2c_port(), None);
        assert_eq!(ccb_unused.aux_port(), None);

        // DCB 4.0 GPIO entry (_nv059910rm)
        let g40 = DcbGpioEntry::decode_v40(0xaa02_1405).unwrap();
        assert_eq!(g40.pin, 5);
        assert_eq!(g40.function, 0x14);
        assert_eq!(g40.output_hw_enum, 2);
        assert_eq!(g40.off_data, 1);
        assert_eq!(g40.on_data, 1);
        assert_eq!(g40.pwm, 1);
        assert!(DcbGpioEntry::decode_v40(0x0000_ff00).is_none());

        // DCB 4.1 GPIO entry (_nv059910rm)
        let g41 = DcbGpioEntry::decode_v41(0xa003_2209, 0x00a5).unwrap();
        assert_eq!(g41.pin, 9);
        assert_eq!(g41.function, 0x22);
        assert_eq!(g41.mode, 3);
        assert_eq!(g41.pwm, 1);
        assert_eq!(g41.output_hw_enum, 1);
        assert_eq!(g41.input_hw_enum, 5);
        assert_eq!(g41.off_enable, 1);
        assert_eq!(g41.on_enable, 1);
    }

    include!("rom_dcb_ccb_vectors.rs");

    /// Whether stock `_nv021796rm` makes a log call for `e` (flags bit 0: OBJI2C+0x24a, bit 1:
    /// OBJI2C+0x24b): a CCB 4.0 access method it does not accept, or an assigned I2C port whose
    /// speed code it does not accept (9..=15, or 8 without +0x24b).
    fn stock_logs(e: &DcbI2cEntry, flags: u8) -> bool {
        let bad_access = !e.ccb_v41
            && !matches!(
                e.access_type,
                CCB_ACCESS_I2C | CCB_ACCESS_DP_AUX | CCB_ACCESS_UNUSED
            );
        let bad_speed = e.write_port != CCB_PORT_NONE
            && (e.speed_code() >= 9 || (e.speed_code() == 8 && flags & 2 == 0));
        bad_access || bad_speed
    }

    #[test]
    fn ccb_entry_decode_matches_580_vectors() {
        let none = |p: u8| if p == 0xff { CCB_PORT_NONE } else { p };
        for &(version, raw, port, speeds, aux, logged) in CCB_ENTRY_VECTORS {
            let e = DcbI2cEntry::decode_for_version(version, raw);
            let unused = if version > 0x40 {
                port == 0xff && aux == 0xff
            } else {
                (raw >> 24) == 0xff
            };
            let got = (
                (e.ccb_v41, e.raw, e.write_port, e.read_port, e.aux_channel),
                (e.aux_port(), e.pmgr_i2c_port(), e.speed_khz, e.is_unused()),
            );
            let want = (
                (version > 0x40, raw, none(port), none(port), none(aux)),
                (
                    (aux != 0xff).then_some(aux),
                    (port < 10).then_some(port),
                    speeds[3],
                    unused,
                ),
            );
            assert_eq!(got, want, "version {version:#x} raw {raw:#010x}");
            for flags in 0..4u8 {
                let speed = e.bus_speed_khz(flags & 1 != 0, flags & 2 != 0);
                let log = logged & (1 << flags) != 0;
                assert_eq!(
                    (speed, stock_logs(&e, flags)),
                    (speeds[usize::from(flags)], log),
                    "version {version:#x} raw {raw:#010x} flags {flags}"
                );
            }
        }
    }

    #[test]
    fn ccb40_field_combinations() {
        // Port, speed, hybrid pad and partner port fields of each access method.
        // (raw, i2c, aux, speed code, speed_khz)
        let cases: [(u32, Option<u8>, Option<u8>, u8, u16); 12] = [
            (0x0500_0003, Some(3), None, 0, 100),
            (0x0500_0013, Some(3), None, 1, 100),
            (0x0500_0023, Some(3), None, 2, 200),
            (0x0500_0033, Some(3), None, 3, 400),
            (0x0500_0043, Some(3), None, 4, 800),
            (0x0500_0053, Some(3), None, 5, 1600),
            (0x0500_0063, Some(3), None, 6, 3400),
            (0x0500_0073, Some(3), None, 7, 60),
            // Hybrid pad bit 8 with partner AUX 0xf in bits 12:9: still no AUX port.
            (0x0500_1F83, Some(3), None, 8, 300),
            // DP AUX access: AUX 3:0; hybrid bit 8 and partner I2C 12:9 give no I2C port.
            (0x0600_1F05, None, Some(5), 0, 0),
            (0x0600_000F, None, Some(15), 0, 0),
            // Port 0xf is a real port index (stock passes it); pmgr_i2c_port keeps its < 10 limit.
            (0x0500_000F, None, None, 0, 100),
        ];
        for (raw, i2c, aux, code, khz) in cases {
            let e = DcbI2cEntry::decode_for_version(0x40, raw);
            assert_eq!(e.pmgr_i2c_port(), i2c, "{raw:#010x}");
            assert_eq!(e.aux_port(), aux, "{raw:#010x}");
            assert_eq!(e.speed_code(), code, "{raw:#010x}");
            assert_eq!(e.speed_khz, khz, "{raw:#010x}");
            assert!(!e.is_unused(), "{raw:#010x}");
        }
        assert_eq!(DcbI2cEntry::decode(0x0500_000F).write_port, 0xf);

        // Unused, and every access method stock does not accept (NV04 0, NV4E 4, PMGR 0x80, ...):
        // no port, whatever the low bits hold.
        for access in [0x00u32, 0x01, 0x02, 0x03, 0x04, 0x07, 0x80, 0xfe, 0xff] {
            for low in [0x0000_0000u32, 0x0000_0002, 0x0000_03e2, 0x00ff_ffff] {
                let e = DcbI2cEntry::decode(access << 24 | low);
                assert_eq!(e.pmgr_i2c_port(), None, "{access:#x} {low:#x}");
                assert_eq!(e.aux_port(), None, "{access:#x} {low:#x}");
                assert_eq!(e.speed_khz, 0, "{access:#x} {low:#x}");
                assert_eq!(e.is_unused(), access == 0xff, "{access:#x} {low:#x}");
            }
        }
        // Versions up to 0x40 share the CCB 4.0 layout.
        for version in [0x00u8, 0x30, 0x3f, 0x40] {
            assert_eq!(
                DcbI2cEntry::decode_for_version(version, 0x0500_0588),
                DcbI2cEntry::decode(0x0500_0588)
            );
        }
    }

    #[test]
    fn ccb40_evga_gtx_750_ti_entries() {
        // EVGA GTX 750 Ti (3842:3751) CCB 4.0 entries, public in #693: I2C ports 0, 8 and 6 at
        // speed code 8 (300 kHz, or 100 kHz without OBJI2C+0x24b). Entries 1 and 2 are hybrid
        // pads (partner AUX 2 and 0) and still give no AUX port.
        for (raw, port) in [(0x0500_0080u32, 0u8), (0x0500_0588, 8), (0x0500_0186, 6)] {
            let e = DcbI2cEntry::decode_for_version(0x40, raw);
            assert_eq!(e.pmgr_i2c_port(), Some(port), "{raw:#010x}");
            assert_eq!(e.aux_port(), None, "{raw:#010x}");
            assert_eq!(e.speed_khz, 300, "{raw:#010x}");
            assert_eq!(e.bus_speed_khz(true, false), 100, "{raw:#010x}");
        }
    }

    #[test]
    fn ccb41_field_combinations() {
        // (raw, i2c, aux, speed_khz)
        let cases: [(u32, Option<u8>, Option<u8>, u16); 8] = [
            (0x0000_0000, Some(0), Some(0), 100),
            (0x3000_03e9, Some(9), None, 400),
            (0x8000_03ea, None, None, 300), // I2C port 10: assigned by stock, above the < 10 limit
            (0x2000_00bf, None, Some(5), 0),
            (0x7fff_fc1e, None, None, 60), // reserved bits 27:10 set; I2C 0x1e, AUX 0
            (0xf000_03e4, Some(4), None, 100),
            (0x0000_03ff, None, None, 0),
            (0xffff_ffff, None, None, 0),
        ];
        for (raw, i2c, aux, khz) in cases {
            let e = DcbI2cEntry::decode_for_version(0x41, raw);
            assert_eq!(e.pmgr_i2c_port(), i2c, "{raw:#010x}");
            assert_eq!(e.speed_khz, khz, "{raw:#010x}");
            if raw != 0x7fff_fc1e {
                assert_eq!(e.aux_port(), aux, "{raw:#010x}");
            }
        }
        let e = DcbI2cEntry::decode_v41(0x7fff_fc1e);
        assert_eq!((e.write_port, e.aux_port()), (0x1e, Some(0)));
        assert!(DcbI2cEntry::decode_v41(0x0000_03ff).is_unused());
        assert!(DcbI2cEntry::decode_v41(0xffff_ffff).is_unused());
        assert!(!DcbI2cEntry::decode_v41(0x0000_03e0).is_unused());
        for version in [0x41u8, 0x42, 0xff] {
            assert_eq!(
                DcbI2cEntry::decode_for_version(version, 0x1000_0066),
                DcbI2cEntry::decode_v41(0x1000_0066)
            );
        }
    }
}
