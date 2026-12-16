//! VBIOS DCB 4.x board display-output and connector enumeration (Issue #189).
//!
//! Walks the VBIOS DCB header and 8-byte device entry table using the 580-parity
//! decoders in [`super::rom_dcb`] (`_nv000066rm`, `_nv021849rm`, `_nv060138rm`),
//! optionally pairing each display output with its physical connector entry from
//! the DCB connector table.

use super::display::nvdisp_pushbuf::{
    SOR_PROTOCOL_DP_A, SOR_PROTOCOL_DP_B, SOR_PROTOCOL_DUAL_TMDS, SOR_PROTOCOL_LVDS,
    SOR_PROTOCOL_SINGLE_TMDS_A, SOR_PROTOCOL_SINGLE_TMDS_B,
};
use super::display::DisplayProfile;
use super::rom;
use super::rom_bit;
use super::rom_dcb::{
    self, Dcb4xDeviceEntry, DcbConnectorEntry, DcbDeviceType, DcbGpioEntry, DcbI2cEntry,
};
use crate::le;
use nv_rs_abi::NvStatus;

/// Maximum outputs tracked per display head group (matches `NVKMS_MAX_CONNECTORS_PER_DISP`).
pub const MAX_BOARD_OUTPUTS: usize = 16;

/// `NV_ERR_BUFFER_TOO_SMALL` (0x03) — DCB contains more outputs than `MAX_BOARD_OUTPUTS`.
pub const NV_ERR_BUFFER_TOO_SMALL: NvStatus = NvStatus(0x03);
/// `NV_ERR_INVALID_DATA` (0x25) — malformed DCB header, signature, or entry size.
pub const NV_ERR_INVALID_DATA: NvStatus = NvStatus(0x25);
/// `NV_ERR_INVALID_OFFSET` (0x37) — DCB offset or table extends past the VBIOS image.
pub const NV_ERR_INVALID_OFFSET: NvStatus = NvStatus(0x37);
/// `NV_ERR_INVALID_STATE` (0x40) — DCB claims a display head beyond the silicon profile.
pub const NV_ERR_INVALID_STATE: NvStatus = NvStatus(0x40);

/// DCB 4.x signature (`"DCBN"` / `0x4edcbdcb`).
const DCB_SIGNATURE: u32 = 0x4edc_bdcb;

/// One enumerated physical display output on a board.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayOutput {
    pub entry: Dcb4xDeviceEntry,
    pub connector: Option<DcbConnectorEntry>,
}

impl DisplayOutput {
    pub const fn device_type(&self) -> Option<DcbDeviceType> {
        self.entry.device_type()
    }

    pub const fn is_dp(&self) -> bool {
        matches!(self.entry.device_type(), Some(DcbDeviceType::Dp))
    }

    pub const fn is_tmds(&self) -> bool {
        matches!(self.entry.device_type(), Some(DcbDeviceType::Tmds))
    }

    pub const fn is_lvds(&self) -> bool {
        matches!(self.entry.device_type(), Some(DcbDeviceType::Lvds))
    }

    pub const fn is_wfd(&self) -> bool {
        matches!(self.entry.device_type(), Some(DcbDeviceType::Wfd))
    }
}

/// Complete set of physical display outputs enumerated from a board's VBIOS DCB table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoardOutputs {
    outputs: [Option<DisplayOutput>; MAX_BOARD_OUTPUTS],
    count: usize,
    distinct_connectors: usize,
}

impl BoardOutputs {
    /// Empty (headless) board output set.
    pub const fn headless() -> Self {
        Self {
            outputs: [None; MAX_BOARD_OUTPUTS],
            count: 0,
            distinct_connectors: 0,
        }
    }

    /// Returns `true` when the board has zero physical display outputs (e.g. datacenter SKU).
    pub const fn is_headless(&self) -> bool {
        self.count == 0
    }

    /// Number of enumerated DCB display device entries.
    pub const fn output_count(&self) -> usize {
        self.count
    }

    /// Number of distinct physical connector indices referenced by the board's outputs.
    pub const fn connector_count(&self) -> usize {
        self.distinct_connectors
    }

    /// Returns the `index`-th enumerated output, if present.
    pub const fn get(&self, index: usize) -> Option<DisplayOutput> {
        if index < self.count {
            self.outputs[index]
        } else {
            None
        }
    }

    /// Enumerates all display outputs from `image` starting at `dcb_offset`.
    ///
    /// Matches stock 580.178.04 DCB 4.x parsing (`_nv000066rm` + `_nv021849rm`):
    /// - Rejects out-of-bounds offsets with [`NV_ERR_INVALID_OFFSET`].
    /// - Rejects invalid DCB versions, signatures (`!= 0x4edcbdcb`), or non-8-byte
    ///   device entries with [`NV_ERR_INVALID_DATA`].
    /// - Skips `Dcb4xDeviceEntry::is_skip()` (`dev_type == 0xf`) entries and
    ///   terminates cleanly on `Dcb4xDeviceEntry::is_eol()` (`dev_type == 0xe`) or
    ///   an all-zero path word (`raw_path == 0`).
    /// - Optionally decodes the DCB connector table when present and pairs each
    ///   output's `connector_index` with its [`DcbConnectorEntry`].
    pub fn enumerate(image: &[u8], dcb_offset: u32) -> Result<Self, NvStatus> {
        if (dcb_offset as usize) >= image.len() {
            return Err(NV_ERR_INVALID_OFFSET);
        }
        let mut hdr = [0u8; 60];
        let st = rom_dcb::parse_header(image, dcb_offset, &mut hdr)
            .map_err(|_| NV_ERR_INVALID_OFFSET)?;
        if st == NV_ERR_INVALID_OFFSET {
            return Err(NV_ERR_INVALID_OFFSET);
        }
        if st != NvStatus::OK {
            return Err(NV_ERR_INVALID_DATA);
        }
        let sig = le::idx::u32(&hdr, 12);
        if sig != DCB_SIGNATURE {
            return Err(NV_ERR_INVALID_DATA);
        }
        let hdr_len = le::idx::u32(&hdr, 0) as usize;
        let entry_count = usize::from(hdr[4]);
        let entry_size = usize::from(hdr[5]);
        if entry_count > 0 && entry_size != 8 {
            return Err(NV_ERR_INVALID_DATA);
        }

        // Optional DCB 4.x connector table pointer (DCB header bytes 20..22 -> values[11] -> hdr[36..40]).
        let conn_ptr = le::idx::u32(&hdr, 36) as usize;
        let connectors = parse_connector_table(image, conn_ptr);

        // Validate the DCB header extent first, then validate each device entry incrementally so
        // an EOL or zero-path terminator stops parsing without requiring a truncated tail after it.
        rom_bit::table_slice(image, dcb_offset as usize, hdr_len, 0, 0)
            .ok_or(NV_ERR_INVALID_OFFSET)?;
        let entries_start = (dcb_offset as usize)
            .checked_add(hdr_len)
            .ok_or(NV_ERR_INVALID_OFFSET)?;

        let mut out = Self::headless();
        let mut seen_conn_mask: u16 = 0;

        for i in 0..entry_count {
            let off = entries_start
                .checked_add(i.checked_mul(8).ok_or(NV_ERR_INVALID_OFFSET)?)
                .ok_or(NV_ERR_INVALID_OFFSET)?;
            let slice = rom_bit::table_slice(image, off, 8, 0, 0).ok_or(NV_ERR_INVALID_OFFSET)?;
            let raw_path = le::idx::u32(slice, 0);
            let raw_caps = le::idx::u32(slice, 4);
            if raw_path == 0 {
                break;
            }
            let entry = Dcb4xDeviceEntry::decode(raw_path, raw_caps);
            if entry.is_eol() {
                break;
            }
            if entry.is_skip() {
                continue;
            }
            if out.count >= MAX_BOARD_OUTPUTS {
                return Err(NV_ERR_BUFFER_TOO_SMALL);
            }
            let conn = connectors
                .get(usize::from(entry.connector_index))
                .copied()
                .flatten();
            out.outputs[out.count] = Some(DisplayOutput {
                entry,
                connector: conn,
            });
            out.count += 1;
            if entry.connector_index < 16 {
                seen_conn_mask |= 1u16 << entry.connector_index;
            }
        }
        out.distinct_connectors = seen_conn_mask.count_ones() as usize;
        Ok(out)
    }

    /// Verifies that no enumerated output claims a head index `>= profile.max_heads`.
    pub fn validate_heads(&self, profile: &DisplayProfile) -> Result<(), NvStatus> {
        let allowed_mask: u8 = if profile.max_heads >= 8 {
            0xff
        } else {
            (1u8 << profile.max_heads).wrapping_sub(1)
        };
        for output in self.outputs.iter().take(self.count).flatten() {
            if (output.entry.head_mask & !allowed_mask) != 0 {
                return Err(NV_ERR_INVALID_STATE);
            }
        }
        Ok(())
    }
}

/// Hotplug GPIO routing decoded from the DCB GPIO table (`HOTPLUG_A..G`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HpdGpioPin {
    pub valid: bool,
    pub pin: u8,
    pub active_low: bool,
}

/// Complete board display topology parsed from VBIOS DCB 4.x: outputs, connectors,
/// CCB/I2C/AUX port descriptors, and HPD GPIO pins.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoardDisplayInfo {
    pub outputs: BoardOutputs,
    /// True when an enabled (`ver != 0`) DCB I2C/CCB table was present in VBIOS, even if
    /// all of its entries were unused (`0x3ff` in CCB 4.1 or `access_type == 0xff`).
    pub ccb_present: bool,
    pub i2c_ports: [Option<DcbI2cEntry>; MAX_BOARD_OUTPUTS],
    /// Indexed by connector hotplug bit `0..7` (`HOTPLUG_A..G`).
    pub hpd_gpios: [HpdGpioPin; 7],
}

impl BoardDisplayInfo {
    pub const fn empty() -> Self {
        Self {
            outputs: BoardOutputs::headless(),
            ccb_present: false,
            i2c_ports: [None; MAX_BOARD_OUTPUTS],
            hpd_gpios: [HpdGpioPin {
                valid: false,
                pin: 0,
                active_low: false,
            }; 7],
        }
    }

    /// Resets all fields in place without placing a `BoardDisplayInfo` temporary on the stack.
    #[inline(never)]
    pub fn reset_empty(&mut self) {
        self.outputs.count = 0;
        self.outputs.distinct_connectors = 0;
        self.ccb_present = false;
        let mut i = 0usize;
        while i < MAX_BOARD_OUTPUTS {
            self.outputs.outputs[i] = None;
            self.i2c_ports[i] = None;
            i += 1;
        }
        let mut g = 0usize;
        while g < self.hpd_gpios.len() {
            self.hpd_gpios[g] = HpdGpioPin {
                valid: false,
                pin: 0,
                active_low: false,
            };
            g += 1;
        }
    }

    /// Bitmask of all enumerated display IDs (`1 << i` for `i in 0..output_count()`).
    pub const fn supported_display_mask(&self) -> u32 {
        let count = self.outputs.output_count();
        if count == 0 {
            0
        } else if count >= 32 {
            u32::MAX
        } else {
            (1u32 << count) - 1
        }
    }

    /// Bitmask of enumerated displays with a valid DDC/AUX port in DCB.
    pub fn ddc_display_mask(&self) -> u32 {
        let mut mask = 0u32;
        let mut i = 0usize;
        while i < self.outputs.output_count() {
            if self.aux_port_for_output(i).is_some() || self.pmgr_i2c_port_for_output(i).is_some() {
                mask |= 1u32 << i;
            }
            i += 1;
        }
        mask
    }

    /// Resolves a single-bit `display_id` to `(output_index, DisplayOutput)`.
    pub const fn output_for_dpy_id(&self, display_id: u32) -> Option<(usize, DisplayOutput)> {
        if display_id == 0 || (display_id & (display_id - 1)) != 0 {
            return None;
        }
        let idx = display_id.trailing_zeros() as usize;
        match self.outputs.get(idx) {
            Some(out) => Some((idx, out)),
            None => None,
        }
    }

    fn has_ccb_table(&self) -> bool {
        self.ccb_present || self.i2c_ports.iter().any(Option::is_some)
    }

    /// Returns the physical DP AUX port index for output `idx` (preserving ports > 3 such as
    /// AUX 4/5 from CCB 4.1), if it is a DP output or uses an AUX-backed hybrid pad.
    pub fn aux_port_for_output(&self, idx: usize) -> Option<u8> {
        let out = self.outputs.get(idx)?;
        let port_idx = usize::from(out.entry.i2c_port);
        if self.has_ccb_table() {
            return self
                .i2c_ports
                .get(port_idx)
                .copied()
                .flatten()
                .and_then(|i2c| i2c.aux_port());
        }
        if out.is_dp() && out.entry.i2c_port < 8 {
            Some(out.entry.i2c_port)
        } else {
            None
        }
    }

    /// Returns the physical PMGR HW I2C bus index (`0..10`) for output `idx`.
    pub fn pmgr_i2c_port_for_output(&self, idx: usize) -> Option<u8> {
        let out = self.outputs.get(idx)?;
        let port_idx = usize::from(out.entry.i2c_port);
        if self.has_ccb_table() {
            return self
                .i2c_ports
                .get(port_idx)
                .copied()
                .flatten()
                .and_then(|i2c| i2c.pmgr_i2c_port());
        }
        if out.entry.i2c_port < 10 {
            Some(out.entry.i2c_port)
        } else {
            None
        }
    }

    /// Returns the HPD GPIO pin and active-low polarity for output `idx`, if present.
    pub fn hpd_gpio_for_output(&self, idx: usize) -> Option<HpdGpioPin> {
        let out = self.outputs.get(idx)?;
        let conn = out.connector?;
        let hp_mask = conn.hotplug_mask;
        let mut bit = 0usize;
        while bit < self.hpd_gpios.len() {
            if ((hp_mask >> bit) & 1) != 0 && self.hpd_gpios[bit].valid {
                return Some(self.hpd_gpios[bit]);
            }
            bit += 1;
        }
        None
    }

    /// Bitmask of all physical DP AUX ports (`0..8`) used by outputs on this board.
    pub fn aux_port_mask(&self) -> u8 {
        let mut mask = 0u8;
        let mut i = 0usize;
        while i < self.outputs.output_count() {
            if let Some(p) = self.aux_port_for_output(i) {
                if p < 8 {
                    mask |= 1u8 << p;
                }
            }
            i += 1;
        }
        mask
    }

    /// Bitmask of display IDs mapped to physical DP AUX `port`.
    pub fn dpy_mask_for_aux_port(&self, port: u8) -> u32 {
        let mut mask = 0u32;
        let mut i = 0usize;
        while i < self.outputs.output_count() {
            if self.aux_port_for_output(i) == Some(port) {
                mask |= 1u32 << i;
            }
            i += 1;
        }
        mask
    }

    /// Returns the SOR protocol code (`SOR_PROTOCOL_*`) for output `idx`.
    pub fn or_protocol_for_output(&self, idx: usize) -> u32 {
        let Some(out) = self.outputs.get(idx) else {
            return SOR_PROTOCOL_SINGLE_TMDS_A;
        };
        if out.is_dp() {
            if out.entry.sor_link_mask == 2 {
                SOR_PROTOCOL_DP_B
            } else {
                SOR_PROTOCOL_DP_A
            }
        } else if out.is_tmds() {
            match out.entry.sor_link_mask {
                2 => SOR_PROTOCOL_SINGLE_TMDS_B,
                3 => SOR_PROTOCOL_DUAL_TMDS,
                _ => SOR_PROTOCOL_SINGLE_TMDS_A,
            }
        } else if out.is_lvds() {
            SOR_PROTOCOL_LVDS
        } else {
            SOR_PROTOCOL_SINGLE_TMDS_A
        }
    }

    /// Returns the physical pad link index (`0..6`) for output `idx` for `FE_CMGR_CLK_LINK_CTRL`.
    pub fn pad_link_for_output(&self, idx: usize) -> u8 {
        if let Some(aux) = self.aux_port_for_output(idx) {
            return aux.min(5);
        }
        if let Some(out) = self.outputs.get(idx) {
            if out.entry.connector_index < 6 {
                return out.entry.connector_index;
            }
        }
        (idx as u8).min(5)
    }

    /// Returns the bitmask of outputs flagged as boot devices in DCB 4.x.
    pub fn boot_display_mask(&self) -> u32 {
        let mut mask = 0u32;
        let mut i = 0usize;
        while i < self.outputs.output_count() {
            if let Some(out) = self.outputs.get(i) {
                if out.entry.boot_device {
                    mask |= 1u32 << i;
                }
            }
            i += 1;
        }
        mask
    }
}

/// BAR0 PROM base (`NV_PROM_DATA`, shared with [`super::rom::PROM_BASE`]).
const PROM_BASE: u64 = rom::PROM_BASE as u64;
/// 16-bit PCI option-ROM address space enclosing DCB 4.x headers and subtables (64 KiB).
const DCB_ROM_LIMIT: usize = 0x1_0000;

#[inline]
fn prom_u8_checked<E, F: FnMut(u32) -> Result<u32, E>>(
    read_word: &mut F,
    off: usize,
) -> Option<u8> {
    let off32 = u32::try_from(off).ok()?;
    let w = rom_bit::prom_read32_checked(read_word, off32 & !3)?;
    Some(((w >> ((off32 & 3) * 8)) & 0xff) as u8)
}

#[inline]
fn prom_u16_checked<E, F: FnMut(u32) -> Result<u32, E>>(
    read_word: &mut F,
    off: usize,
) -> Option<u16> {
    let b0 = prom_u8_checked(read_word, off)?;
    let b1 = prom_u8_checked(read_word, off.checked_add(1)?)?;
    Some(u16::from(b0) | (u16::from(b1) << 8))
}

#[inline]
fn prom_u32_checked<E, F: FnMut(u32) -> Result<u32, E>>(
    read_word: &mut F,
    off: usize,
) -> Option<u32> {
    let lo = prom_u16_checked(read_word, off)?;
    let hi = prom_u16_checked(read_word, off.checked_add(2)?)?;
    Some(u32::from(lo) | (u32::from(hi) << 16))
}

const fn hpd_slot_for_gpio_func(func: u8) -> Option<usize> {
    match func {
        0x07 => Some(0), // HOTPLUG_A
        0x08 => Some(1), // HOTPLUG_B
        0x51 => Some(2), // HOTPLUG_C
        0x52 => Some(3), // HOTPLUG_D
        0x5e => Some(4), // HOTPLUG_E
        0x5f => Some(5), // HOTPLUG_F
        0x60 => Some(6), // HOTPLUG_G
        _ => None,
    }
}

fn parse_prom_dcb_checked_inner<E, F>(info: &mut BoardDisplayInfo, read_word: &mut F) -> Option<()>
where
    F: FnMut(u32) -> Result<u32, E>,
{
    // Standard PCI option ROM signature `0x55, 0xAA`.
    if prom_u8_checked(read_word, 0)? != 0x55 || prom_u8_checked(read_word, 1)? != 0xaa {
        return None;
    }
    let dcb_off = usize::from(prom_u16_checked(read_word, 0x36)?);
    if dcb_off < 0x40 || !rom_bit::table_extent_fits(DCB_ROM_LIMIT, dcb_off, 23, 0, 0) {
        return None;
    }
    let raw_hdr_len = usize::from(prom_u8_checked(read_word, dcb_off + 1)?);
    if raw_hdr_len < 23 || !rom_bit::table_extent_fits(DCB_ROM_LIMIT, dcb_off, raw_hdr_len, 0, 0) {
        return None;
    }

    // Read up to 64 bytes of DCB header and reuse `rom_dcb::parse_header`.
    let mut raw_hdr = [0u8; 64];
    let read_len = raw_hdr_len.min(raw_hdr.len());
    let mut k = 0usize;
    while k < read_len {
        raw_hdr[k] = prom_u8_checked(read_word, dcb_off + k)?;
        k += 1;
    }
    let mut hdr = [0u8; 60];
    if rom_dcb::parse_header(&raw_hdr[..read_len], 0, &mut hdr) != Ok(NvStatus::OK) {
        return None;
    }
    if le::idx::u32(&hdr, 12) != DCB_SIGNATURE {
        return None;
    }
    let hdr_len = le::idx::u32(&hdr, 0) as usize;
    let entry_count = usize::from(hdr[4]);
    let entry_size = usize::from(hdr[5]);
    if entry_count > 0 && entry_size != 8 {
        return None;
    }
    let i2c_ptr = le::idx::u32(&hdr, 8) as usize;
    let gpio_ptr = le::idx::u32(&hdr, 16) as usize;
    let conn_ptr = le::idx::u32(&hdr, 36) as usize;

    // Parse connector table (`conn_ptr`): absent (`0`) or disabled (`ver == 0`) is valid;
    // any present table whose header or advertised extent does not fit fails cleanly (`None`).
    let mut connectors = [None; MAX_BOARD_OUTPUTS];
    if conn_ptr != 0 {
        if conn_ptr < 0x40 || !rom_bit::table_extent_fits(DCB_ROM_LIMIT, conn_ptr, 4, 0, 0) {
            return None;
        }
        let ver = prom_u8_checked(read_word, conn_ptr)?;
        if ver != 0 {
            let chdr = usize::from(prom_u8_checked(read_word, conn_ptr + 1)?);
            let ccnt = usize::from(prom_u8_checked(read_word, conn_ptr + 2)?);
            let csz = usize::from(prom_u8_checked(read_word, conn_ptr + 3)?);
            if chdr < 4
                || csz != 4
                || !rom_bit::table_extent_fits(DCB_ROM_LIMIT, conn_ptr, chdr, 4, ccnt)
            {
                return None;
            }
            let limit = ccnt.min(MAX_BOARD_OUTPUTS);
            let mut i = 0usize;
            while i < limit {
                let off = rom_bit::table_entry_offset(DCB_ROM_LIMIT, conn_ptr, chdr, 4, ccnt, i)?;
                let raw = prom_u32_checked(read_word, off)?;
                let entry = DcbConnectorEntry::decode(raw);
                if !entry.is_skip() {
                    connectors[i] = Some(entry);
                }
                i += 1;
            }
        }
    }

    // Parse I2C / CCB table (`i2c_ptr`), dispatching on CCB version (4.0 legacy vs 4.1).
    if i2c_ptr != 0 {
        if i2c_ptr < 0x40 || !rom_bit::table_extent_fits(DCB_ROM_LIMIT, i2c_ptr, 4, 0, 0) {
            return None;
        }
        let ver = prom_u8_checked(read_word, i2c_ptr)?;
        if ver != 0 {
            let ihdr = usize::from(prom_u8_checked(read_word, i2c_ptr + 1)?);
            let icnt = usize::from(prom_u8_checked(read_word, i2c_ptr + 2)?);
            let isz = usize::from(prom_u8_checked(read_word, i2c_ptr + 3)?);
            if ihdr < 4
                || isz != 4
                || !rom_bit::table_extent_fits(DCB_ROM_LIMIT, i2c_ptr, ihdr, 4, icnt)
            {
                return None;
            }
            info.ccb_present = true;
            let limit = icnt.min(MAX_BOARD_OUTPUTS);
            let mut i = 0usize;
            while i < limit {
                let off = rom_bit::table_entry_offset(DCB_ROM_LIMIT, i2c_ptr, ihdr, 4, icnt, i)?;
                let raw = prom_u32_checked(read_word, off)?;
                let entry = DcbI2cEntry::decode_for_version(ver, raw);
                if !entry.is_unused() {
                    info.i2c_ports[i] = Some(entry);
                }
                i += 1;
            }
        }
    }

    // Parse GPIO table (`gpio_ptr`) for HOTPLUG_A..G pin assignments.
    if gpio_ptr != 0 {
        if gpio_ptr < 0x40 || !rom_bit::table_extent_fits(DCB_ROM_LIMIT, gpio_ptr, 4, 0, 0) {
            return None;
        }
        let ver = prom_u8_checked(read_word, gpio_ptr)?;
        if ver != 0 {
            let ghdr = usize::from(prom_u8_checked(read_word, gpio_ptr + 1)?);
            let gcnt = usize::from(prom_u8_checked(read_word, gpio_ptr + 2)?);
            let gsz = usize::from(prom_u8_checked(read_word, gpio_ptr + 3)?);
            if ghdr < 4
                || !matches!((ver, gsz), (0x40, 4) | (0x41, 5..=6))
                || !rom_bit::table_extent_fits(DCB_ROM_LIMIT, gpio_ptr, ghdr, gsz, gcnt)
            {
                return None;
            }
            let limit = gcnt.min(64);
            let mut i = 0usize;
            while i < limit {
                let off = rom_bit::table_entry_offset(DCB_ROM_LIMIT, gpio_ptr, ghdr, gsz, gcnt, i)?;
                let parsed = if ver == 0x40 && gsz == 4 {
                    DcbGpioEntry::decode_v40(prom_u32_checked(read_word, off)?)
                } else if ver == 0x41 && gsz >= 5 {
                    let w0 = prom_u32_checked(read_word, off)?;
                    let w1 = if gsz >= 6 {
                        prom_u16_checked(read_word, off + 4)?
                    } else {
                        u16::from(prom_u8_checked(read_word, off + 4)?)
                    };
                    DcbGpioEntry::decode_v41(w0, w1)
                } else {
                    None
                };
                if let Some(g) = parsed {
                    if g.pin < 32 {
                        if let Some(slot) = hpd_slot_for_gpio_func(g.function) {
                            info.hpd_gpios[slot] = HpdGpioPin {
                                valid: true,
                                pin: g.pin,
                                active_low: g.on_data == 0,
                            };
                        }
                    }
                }
                i += 1;
            }
        }
    }

    // Enumerate DCB 4.x display device entries incrementally, stopping at zero path or EOL.
    let entries_start = dcb_off.checked_add(hdr_len)?;
    let mut seen_conn_mask: u16 = 0;
    let mut i = 0usize;
    while i < entry_count {
        let off = entries_start.checked_add(i.checked_mul(8)?)?;
        if !rom_bit::table_extent_fits(DCB_ROM_LIMIT, off, 8, 0, 0) {
            return None;
        }
        let raw_path = prom_u32_checked(read_word, off)?;
        let raw_caps = prom_u32_checked(read_word, off + 4)?;
        if raw_path == 0 {
            break;
        }
        let entry = Dcb4xDeviceEntry::decode(raw_path, raw_caps);
        if entry.is_eol() {
            break;
        }
        if entry.is_skip() {
            i += 1;
            continue;
        }
        if info.outputs.count >= MAX_BOARD_OUTPUTS {
            return None;
        }
        let conn = connectors
            .get(usize::from(entry.connector_index))
            .copied()
            .flatten();
        info.outputs.outputs[info.outputs.count] = Some(DisplayOutput {
            entry,
            connector: conn,
        });
        info.outputs.count += 1;
        if entry.connector_index < 16 {
            seen_conn_mask |= 1u16 << entry.connector_index;
        }
        i += 1;
    }
    info.outputs.distinct_connectors = seen_conn_mask.count_ones() as usize;
    Some(())
}

/// Parses VBIOS DCB 4.x outputs, connectors, I2C/AUX ports, and HPD GPIOs directly into `info`
/// through a fallible 4-byte aligned PROM offset reader `read_word(offset) -> Result<u32, E>`
/// (relative to `rom::PROM_BASE = 0x30_0000`), delegating word reads to
/// [`rom_bit::prom_read32_checked`] and table bounds to [`rom_bit::table_extent_fits`] /
/// [`rom_bit::table_entry_offset`]. Resets `info` cleanly on any parse or transport error.
#[inline(never)]
pub fn read_prom_dcb_board_info_checked_into<E, F>(
    info: &mut BoardDisplayInfo,
    mut read_word: F,
) -> bool
where
    F: FnMut(u32) -> Result<u32, E>,
{
    info.reset_empty();
    if parse_prom_dcb_checked_inner(info, &mut read_word).is_some() {
        true
    } else {
        info.reset_empty();
        false
    }
}

/// Parses VBIOS DCB 4.x outputs, connectors, I2C/AUX ports, and HPD GPIOs directly into `info`
/// through a `PROM_BASE = 0x30_0000` 32-bit reader (BAR0 PROM or `CachedPromPage` ACPI `_ROM`)
/// without allocating `BoardDisplayInfo` on the kernel stack.
#[inline(never)]
pub fn read_prom_dcb_board_info_into(
    info: &mut BoardDisplayInfo,
    mut rd32: impl FnMut(u64) -> u32,
) -> bool {
    read_prom_dcb_board_info_checked_into(info, |off| {
        Ok::<u32, ()>(rd32(PROM_BASE + u64::from(off)))
    })
}

/// Convenience wrapper for host tests returning an owned [`BoardDisplayInfo`].
#[cfg(test)]
pub fn read_prom_dcb_board_info(rd32: impl FnMut(u64) -> u32) -> Option<BoardDisplayInfo> {
    let mut info = BoardDisplayInfo::empty();
    if read_prom_dcb_board_info_into(&mut info, rd32) {
        Some(info)
    } else {
        None
    }
}

/// Decodes the optional DCB 4.x connector table (`version`, `hdr_size`, `entry_count`, `entry_size`).
fn parse_connector_table(
    image: &[u8],
    conn_ptr: usize,
) -> [Option<DcbConnectorEntry>; MAX_BOARD_OUTPUTS] {
    let mut table = [None; MAX_BOARD_OUTPUTS];
    if conn_ptr == 0 {
        return table;
    }
    let Some(hdr) = rom_bit::table_slice(image, conn_ptr, 4, 0, 0) else {
        return table;
    };
    if hdr[0] == 0 {
        return table;
    }
    let hdr_size = usize::from(hdr[1]);
    let count = usize::from(hdr[2]);
    let entry_size = usize::from(hdr[3]);
    if hdr_size < 4 || entry_size != 4 {
        return table;
    }
    let Some(tbl) = rom_bit::table_slice(image, conn_ptr, hdr_size, 4, count) else {
        return table;
    };
    for (i, slot) in table.iter_mut().enumerate().take(count) {
        let entry = DcbConnectorEntry::decode(le::idx::u32(tbl, hdr_size + i * 4));
        if !entry.is_skip() {
            *slot = Some(entry);
        }
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::chip_arch::ArchFamily;
    use crate::gpu::display::DisplayProfile;

    fn make_dcb41_image(entries: &[(u32, u32)], conn_entries: &[u32]) -> [u8; 512] {
        let mut img = [0u8; 512];
        let dcb_off = 64usize;
        let hdr_len = 25u8;
        let conn_off = 320usize;
        // DCB 4.1 header
        img[dcb_off] = 0x41; // version
        img[dcb_off + 1] = hdr_len; // header size
        img[dcb_off + 2] = entries.len() as u8; // entry count
        img[dcb_off + 3] = 8; // entry size
                              // offset 4..6: I2C table ptr (0)
                              // offset 6..10: signature 0x4edcbdcb
        img[dcb_off + 6..dcb_off + 10].copy_from_slice(&DCB_SIGNATURE.to_le_bytes());
        // offset 20..22: connector table ptr (values[9] in parse_header)
        if !conn_entries.is_empty() {
            img[dcb_off + 20..dcb_off + 22].copy_from_slice(&(conn_off as u16).to_le_bytes());
            img[conn_off] = 0x40;
            img[conn_off + 1] = 4;
            img[conn_off + 2] = conn_entries.len() as u8;
            img[conn_off + 3] = 4;
            for (i, &w) in conn_entries.iter().enumerate() {
                let p = conn_off + 4 + i * 4;
                img[p..p + 4].copy_from_slice(&w.to_le_bytes());
            }
        }
        let start = dcb_off + usize::from(hdr_len);
        for (i, &(path, caps)) in entries.iter().enumerate() {
            let p = start + i * 8;
            img[p..p + 4].copy_from_slice(&path.to_le_bytes());
            img[p + 4..p + 8].copy_from_slice(&caps.to_le_bytes());
        }
        img
    }

    fn dcb_path(dev_type: u32, i2c: u32, head_mask: u32, conn_idx: u32, or_mask: u32) -> u32 {
        (dev_type & 0xf)
            | ((i2c & 0xf) << 4)
            | ((head_mask & 0xf) << 8)
            | ((conn_idx & 0xf) << 12)
            | ((or_mask & 0xf) << 24)
    }

    #[test]
    fn enumerates_four_connector_consumer_card() {
        let entries = [
            (dcb_path(6, 0, 0xf, 0, 0x1), 0x10), // DP on conn 0
            (dcb_path(6, 1, 0xf, 1, 0x2), 0x10), // DP on conn 1
            (dcb_path(6, 2, 0xf, 2, 0x4), 0x10), // DP on conn 2
            (dcb_path(2, 3, 0xf, 3, 0x8), 0x10), // HDMI/TMDS on conn 3
            (0x0000_000e, 0),                    // EOL
        ];
        // Connector types: 0x46 = DP (loc 3, Hotplug C = bit 16), 0x61 = HDMI-A (loc 0, Hotplug A = bit 12)
        let conns = [0x0001_0346, 0x0000_1146, 0x0000_2246, 0x0000_1061];
        let img = make_dcb41_image(&entries, &conns);
        let board = BoardOutputs::enumerate(&img, 64).expect("valid consumer DCB");
        assert!(!board.is_headless());
        assert_eq!(board.output_count(), 4);
        assert_eq!(board.connector_count(), 4);
        let conn0 = board.get(0).unwrap().connector.unwrap();
        assert!(board.get(0).unwrap().is_dp());
        assert_eq!(conn0.connector_type, 0x46);
        assert_eq!(conn0.location, 3);
        assert_eq!(conn0.hotplug_mask, 0x04);
        let conn3 = board.get(3).unwrap().connector.unwrap();
        assert!(board.get(3).unwrap().is_tmds());
        assert_eq!(conn3.connector_type, 0x61);
        assert_eq!(conn3.location, 0);
        assert_eq!(conn3.hotplug_mask, 0x01);
        assert_eq!(
            board.validate_heads(&DisplayProfile::for_family(ArchFamily::Ampere)),
            Ok(())
        );
    }

    #[test]
    fn skips_type_f_and_stops_on_type_e() {
        let entries = [
            (dcb_path(6, 0, 0x1, 0, 0x1), 0x10), // DP
            (0x0000_000f, 0),                    // Skip (0xf)
            (dcb_path(2, 1, 0x2, 1, 0x2), 0x10), // TMDS
            (0x0000_000e, 0),                    // EOL (0xe)
            (dcb_path(6, 2, 0x4, 2, 0x4), 0x10), // After EOL — must not be read
        ];
        let img = make_dcb41_image(&entries, &[]);
        let board = BoardOutputs::enumerate(&img, 64).expect("valid DCB");
        assert_eq!(board.output_count(), 2);
        assert!(board.get(0).unwrap().is_dp());
        assert!(board.get(1).unwrap().is_tmds());
    }

    #[test]
    fn enumerates_headless_datacenter_sku() {
        let entries = [(0x0000_000e, 0)];
        let img = make_dcb41_image(&entries, &[]);
        let board = BoardOutputs::enumerate(&img, 64).expect("valid headless DCB");
        assert!(board.is_headless());
        assert_eq!(board.output_count(), 0);
        assert_eq!(board.connector_count(), 0);
    }

    #[test]
    fn rejects_invalid_offsets_signatures_and_excess_heads() {
        let img = [0u8; 64];
        assert_eq!(
            BoardOutputs::enumerate(&img, 64),
            Err(NV_ERR_INVALID_OFFSET)
        );
        assert_eq!(BoardOutputs::enumerate(&img, 0), Err(NV_ERR_INVALID_DATA));

        // Claim head 3 (bit 3 = 0x8) on a 2-head profile
        let entries = [(dcb_path(6, 0, 0x8, 0, 0x1), 0x10)];
        let img2 = make_dcb41_image(&entries, &[]);
        let board = BoardOutputs::enumerate(&img2, 64).expect("valid DCB");
        let mut two_head = DisplayProfile::for_family(ArchFamily::Volta);
        two_head.max_heads = 2;
        assert_eq!(board.validate_heads(&two_head), Err(NV_ERR_INVALID_STATE));
    }

    #[test]
    fn rejects_output_table_overflow() {
        let mut entries = [(0u32, 0u32); MAX_BOARD_OUTPUTS + 1];
        for (i, slot) in entries.iter_mut().enumerate() {
            *slot = (dcb_path(6, (i & 0xf) as u32, 0x1, 0, 0x1), 0x10);
        }
        let img = make_dcb41_image(&entries, &[]);
        assert_eq!(
            BoardOutputs::enumerate(&img, 64),
            Err(NV_ERR_BUFFER_TOO_SMALL)
        );
    }

    #[test]
    fn ignores_disabled_connector_table_version_zero() {
        let entries = [(dcb_path(6, 0, 0x1, 0, 0x1), 0x10), (0x0000_000e, 0)];
        let conns = [0x0010_0046];
        let mut img = make_dcb41_image(&entries, &conns);
        // DCB 4.x spec: connector table version 0 disables the table.
        img[320] = 0;
        let board = BoardOutputs::enumerate(&img, 64).expect("valid DCB");
        assert_eq!(board.output_count(), 1);
        assert_eq!(board.get(0).unwrap().connector, None);
    }

    /// Real VBIOS from a TU106 AORUS RTX 2060 SUPER 8G (VBIOS 90.06.44.40.9F).
    /// The DCB advertises eight device entries over five physical connectors:
    /// DP, HDMI-A, DP, USB-C and DP. This pins the parser to an image produced
    /// by real hardware rather than a synthetic DCB.
    #[test]
    fn enumerates_real_tu106_aorus_2060s_vbios() {
        const ROM: &[u8] = include_bytes!("../../tests/fixtures/tu106-aorus-2060s.rom");
        const DCB_OFFSET: u32 = 0x52f6;

        let board = BoardOutputs::enumerate(ROM, DCB_OFFSET).expect("valid TU106 DCB");
        assert!(!board.is_headless());
        assert_eq!(board.output_count(), 8);
        assert_eq!(board.connector_count(), 5);

        // (is_dp, connector_index, connector_type, location, hotplug_mask)
        let expected: [(bool, u8, u8, u8, u8); 8] = [
            (true, 0, 0x46, 0, 0x08),
            (false, 0, 0x46, 0, 0x08),
            (false, 1, 0x61, 1, 0x04),
            (true, 2, 0x46, 2, 0x10),
            (false, 2, 0x46, 2, 0x10),
            (true, 3, 0x71, 3, 0x20),
            (true, 4, 0x46, 4, 0x01),
            (false, 4, 0x46, 4, 0x01),
        ];
        for (i, &(dp, conn_idx, conn_type, loc, hp)) in expected.iter().enumerate() {
            let out = board.get(i).unwrap_or_else(|| panic!("missing output {i}"));
            assert_eq!(out.is_dp(), dp, "output {i} DP flag");
            assert_eq!(out.entry.connector_index, conn_idx, "output {i} connector");
            let conn = out
                .connector
                .unwrap_or_else(|| panic!("output {i} has no connector"));
            assert_eq!(conn.connector_type, conn_type, "output {i} connector type");
            assert_eq!(conn.location, loc, "output {i} location");
            assert_eq!(conn.hotplug_mask, hp, "output {i} hotplug");
        }

        assert_eq!(
            board.validate_heads(&DisplayProfile::for_family(ArchFamily::Turing)),
            Ok(())
        );
    }

    /// BAR0 PROM word reader over a ROM image: the word at `addr - PROM_BASE`, or zero when the
    /// address is below the PROM window or the word does not fit in the image.
    fn prom_rd32(rom: &[u8]) -> impl FnMut(u64) -> u32 + '_ {
        move |addr| {
            addr.checked_sub(PROM_BASE)
                .and_then(|off| usize::try_from(off).ok())
                .and_then(|off| rom.get(off..)?.first_chunk::<4>())
                .map_or(0, |word| u32::from_le_bytes(*word))
        }
    }

    #[test]
    fn read_prom_dcb_board_info_parses_real_tu106_rom() {
        const ROM: &[u8] = include_bytes!("../../tests/fixtures/tu106-aorus-2060s.rom");
        let info =
            read_prom_dcb_board_info(prom_rd32(ROM)).expect("valid TU106 DCB from PROM reader");
        assert_eq!(info.outputs.output_count(), 8);
        assert_eq!(info.outputs.connector_count(), 5);
        assert_eq!(info.supported_display_mask(), 0xff);
        assert_eq!(info.ddc_display_mask(), 0xff);
        // Exact CCB 4.1 per-output (aux_port, pmgr_i2c_port) routes in tu106-aorus-2060s.rom:
        // CCB slots: 3=(i2c=3,aux=0), 5=(i2c=5,aux=2), 6=(i2c=6,aux=3), 7=(i2c=7,aux=4), 8=(i2c=8,aux=5).
        let expected_routes: [(Option<u8>, Option<u8>); 8] = [
            (Some(3), Some(6)), // out 0: DP conn 0 -> slot 6
            (Some(3), Some(6)), // out 1: TMDS conn 0 -> slot 6
            (Some(2), Some(5)), // out 2: TMDS conn 1 -> slot 5
            (Some(4), Some(7)), // out 3: DP conn 2 -> slot 7 (AUX 4 preserved!)
            (Some(4), Some(7)), // out 4: TMDS conn 2 -> slot 7
            (Some(5), Some(8)), // out 5: DP conn 3 -> slot 8 (AUX 5 preserved!)
            (Some(0), Some(3)), // out 6: DP conn 4 -> slot 3
            (Some(0), Some(3)), // out 7: TMDS conn 4 -> slot 3
        ];
        for (i, &(exp_aux, exp_i2c)) in expected_routes.iter().enumerate() {
            assert_eq!(info.aux_port_for_output(i), exp_aux, "output {i} aux port");
            assert_eq!(
                info.pmgr_i2c_port_for_output(i),
                exp_i2c,
                "output {i} PMGR I2C port"
            );
        }
        // AUX 0, 2, 3, 4, 5 -> 0b0011_1101 = 0x3d
        assert_eq!(info.aux_port_mask(), 0x3d);
        assert_eq!(info.or_protocol_for_output(0), SOR_PROTOCOL_DP_B);
        assert_eq!(info.or_protocol_for_output(2), SOR_PROTOCOL_SINGLE_TMDS_A);
    }

    #[test]
    fn enumerate_stops_at_eol_before_truncated_tail_and_handles_lvds_protocol() {
        // Advertises entry_count=2 at dcb_off=0x40 (hdr_len=25), image ends at byte 97
        // right after a complete EOL entry (8 bytes at 89..97) with second entry truncated.
        let mut img = make_dcb41_image(&[(0x0000_000e, 0)], &[]);
        img[64 + 2] = 2; // advertised entry_count = 2
        let trunc = &img[..97];
        let board = BoardOutputs::enumerate(trunc, 64).expect("EOL before truncated tail is valid");
        assert!(board.is_headless());

        // Without EOL in entry 0, truncated entry 1 MUST return NV_ERR_INVALID_OFFSET.
        let mut img_no_eol = make_dcb41_image(&[(dcb_path(6, 0, 0x1, 0, 0x1), 0x10)], &[]);
        img_no_eol[64 + 2] = 2;
        assert_eq!(
            BoardOutputs::enumerate(&img_no_eol[..97], 64),
            Err(NV_ERR_INVALID_OFFSET)
        );

        // LVDS (dev_type == 3) returns SOR_PROTOCOL_LVDS (0x0).
        let lvds_img = make_dcb41_image(
            &[(dcb_path(3, 0, 0x1, 0, 0x1), 0x10), (0x0000_000e, 0)],
            &[],
        );
        let mut info = BoardDisplayInfo::empty();
        info.outputs = BoardOutputs::enumerate(&lvds_img, 64).unwrap();
        assert!(info.outputs.get(0).unwrap().is_lvds());
        assert_eq!(info.or_protocol_for_output(0), SOR_PROTOCOL_LVDS);
    }

    #[test]
    fn read_prom_dcb_board_info_rejects_malformed_subtables_and_excess_outputs() {
        fn slice_rd32(img: &[u8]) -> impl FnMut(u32) -> Result<u32, ()> + '_ {
            move |off: u32| {
                let o = off as usize;
                if o + 4 <= img.len() {
                    Ok(u32::from_le_bytes([
                        img[o],
                        img[o + 1],
                        img[o + 2],
                        img[o + 3],
                    ]))
                } else {
                    Ok(0)
                }
            }
        }

        // 1. Present connector table pointing to 0xffff (4-byte header cannot fit) -> false + cleared.
        let mut img = make_dcb41_image(
            &[(dcb_path(6, 0, 0x1, 0, 0x1), 0x10), (0x0000_000e, 0)],
            &[],
        );
        img[0] = 0x55;
        img[1] = 0xaa;
        img[0x36..0x38].copy_from_slice(&64u16.to_le_bytes());
        img[64 + 20..64 + 22].copy_from_slice(&0xffffu16.to_le_bytes());
        let mut info = BoardDisplayInfo::empty();
        assert!(!read_prom_dcb_board_info_checked_into(
            &mut info,
            slice_rd32(&img)
        ));
        assert_eq!(info, BoardDisplayInfo::empty());

        // 2. 16 usable entries followed by EOL -> accepted.
        let mut entries16 = [(0u32, 0u32); MAX_BOARD_OUTPUTS + 1];
        for (i, slot) in entries16[..MAX_BOARD_OUTPUTS].iter_mut().enumerate() {
            *slot = (dcb_path(6, (i & 0xf) as u32, 0x1, 0, 0x1), 0x10);
        }
        entries16[MAX_BOARD_OUTPUTS] = (0x0000_000e, 0);
        let mut img16 = make_dcb41_image(&entries16, &[]);
        img16[0] = 0x55;
        img16[1] = 0xaa;
        img16[0x36..0x38].copy_from_slice(&64u16.to_le_bytes());
        assert!(read_prom_dcb_board_info_checked_into(
            &mut info,
            slice_rd32(&img16)
        ));
        assert_eq!(info.outputs.output_count(), MAX_BOARD_OUTPUTS);

        // 3. 17 usable entries (exceeding MAX_BOARD_OUTPUTS) -> rejected + cleared.
        let mut entries17 = [(0u32, 0u32); MAX_BOARD_OUTPUTS + 1];
        for (i, slot) in entries17.iter_mut().enumerate() {
            *slot = (dcb_path(6, (i & 0xf) as u32, 0x1, 0, 0x1), 0x10);
        }
        let mut img17 = make_dcb41_image(&entries17, &[]);
        img17[0] = 0x55;
        img17[1] = 0xaa;
        img17[0x36..0x38].copy_from_slice(&64u16.to_le_bytes());
        assert!(!read_prom_dcb_board_info_checked_into(
            &mut info,
            slice_rd32(&img17)
        ));
        assert_eq!(info, BoardDisplayInfo::empty());
    }

    #[test]
    fn read_prom_dcb_board_info_checked_aborts_and_resets_on_transport_error() {
        const ROM: &[u8] = include_bytes!("../../tests/fixtures/tu106-aorus-2060s.rom");
        let mut info = BoardDisplayInfo::empty();
        // Inject a read failure partway through the DCB device table (after subtables have loaded).
        let ok = read_prom_dcb_board_info_checked_into(&mut info, |off| -> Result<u32, NvStatus> {
            let off = off as usize;
            if (0x5320..0x5340).contains(&off) {
                return Err(NvStatus(0x55));
            }
            if off + 4 <= ROM.len() {
                Ok(u32::from_le_bytes([
                    ROM[off],
                    ROM[off + 1],
                    ROM[off + 2],
                    ROM[off + 3],
                ]))
            } else {
                Err(NvStatus(0x37))
            }
        });
        assert!(!ok);
        assert_eq!(info, BoardDisplayInfo::empty());
    }

    #[test]
    fn read_prom_dcb_board_info_rejects_out_of_bounds_table_extents() {
        let mut img = make_dcb41_image(
            &[(dcb_path(6, 0, 0x1, 0, 0x1), 0x10), (0x0000_000e, 0)],
            &[],
        );
        // Option ROM signature + DCB pointer at 0x36 pointing at 0xffd8:
        // hdr_len (25) fits in 64 KiB (0xffd8 + 25 = 0xfff1), but the 2 * 8-byte device
        // entries overflow DCB_ROM_LIMIT (0x1_0000) by 1 byte (0x1_0001).
        img[0] = 0x55;
        img[1] = 0xaa;
        let bad_dcb = 0xffd8u16;
        img[0x36..0x38].copy_from_slice(&bad_dcb.to_le_bytes());

        let mut info = BoardDisplayInfo::empty();
        let ok = read_prom_dcb_board_info_checked_into(&mut info, |off| -> Result<u32, ()> {
            let o = off as usize;
            if o >= usize::from(bad_dcb) {
                let rel = o - usize::from(bad_dcb);
                if rel + 4 <= 64 {
                    let src = 64 + rel;
                    return Ok(u32::from_le_bytes([
                        img[src],
                        img[src + 1],
                        img[src + 2],
                        img[src + 3],
                    ]));
                }
            }
            if o + 4 <= img.len() {
                Ok(u32::from_le_bytes([
                    img[o],
                    img[o + 1],
                    img[o + 2],
                    img[o + 3],
                ]))
            } else {
                Ok(0)
            }
        });
        assert!(!ok);
        assert_eq!(info, BoardDisplayInfo::empty());
    }

    #[test]
    fn ccb_present_distinguishes_all_unused_ccb_from_absent_and_validates_gpio_ver_size() {
        // Helper to build a minimal DCB 4.1 ROM image with 1 DP output referencing CCB slot 0
        // and configurable I2C/CCB + GPIO subtables.
        let build_rom = |i2c_tbl: Option<(u16, &[u8])>, gpio_tbl: Option<(u16, &[u8])>| {
            let mut img = [0u8; 512];
            img[0] = 0x55;
            img[1] = 0xaa;
            img[0x36..0x38].copy_from_slice(&64u16.to_le_bytes());
            // DCB 4.1 header at offset 64 (len = 25 bytes, 2 entries of 8 bytes).
            let d = 64usize;
            img[d] = 0x41;
            img[d + 1] = 25;
            img[d + 2] = 2;
            img[d + 3] = 8;
            if let Some((ptr, bytes)) = i2c_tbl {
                img[d + 4..d + 6].copy_from_slice(&ptr.to_le_bytes());
                let off = usize::from(ptr);
                img[off..off + bytes.len()].copy_from_slice(bytes);
            }
            img[d + 6..d + 10].copy_from_slice(&DCB_SIGNATURE.to_le_bytes());
            if let Some((ptr, bytes)) = gpio_tbl {
                img[d + 10..d + 12].copy_from_slice(&ptr.to_le_bytes());
                let off = usize::from(ptr);
                img[off..off + bytes.len()].copy_from_slice(bytes);
            }
            // Output 0: DP (type 6), i2c_port = 0, head_mask = 1, conn = 0, or_mask = 1.
            let e0 = d + 25;
            img[e0..e0 + 4].copy_from_slice(&dcb_path(6, 0, 1, 0, 1).to_le_bytes());
            img[e0 + 4..e0 + 8].copy_from_slice(&0x10u32.to_le_bytes());
            // Entry 1: EOL.
            img[e0 + 8..e0 + 12].copy_from_slice(&0x0000_000eu32.to_le_bytes());
            img
        };
        fn rd(img: &[u8]) -> impl FnMut(u32) -> Result<u32, ()> + '_ {
            move |off: u32| -> Result<u32, ()> {
                let o = off as usize;
                if o + 4 <= img.len() {
                    Ok(u32::from_le_bytes([
                        img[o],
                        img[o + 1],
                        img[o + 2],
                        img[o + 3],
                    ]))
                } else {
                    Ok(0)
                }
            }
        }

        // 1. Present CCB 4.1 table whose only entry is `0x0000_03ff` (unused I2C=0x1f, AUX=0x1f):
        //    `ccb_present` must be true so both routing accessors return None and `ddc_display_mask()` is 0.
        let ccb_all_unused: [u8; 10] = [
            0x41, 6, 1, 4, 0, 0, // ver 4.1, hdr 6, cnt 1, sz 4
            0xff, 0x03, 0x00, 0x00, // slot 0: 0x0000_03ff (unused)
        ];
        let img_ccb = build_rom(Some((160, &ccb_all_unused)), None);
        let mut info = BoardDisplayInfo::empty();
        assert!(read_prom_dcb_board_info_checked_into(
            &mut info,
            rd(&img_ccb)
        ));
        assert!(info.ccb_present);
        assert_eq!(info.aux_port_for_output(0), None);
        assert_eq!(info.pmgr_i2c_port_for_output(0), None);
        assert_eq!(info.ddc_display_mask(), 0);
        info.reset_empty();
        assert!(!info.ccb_present);

        // 2. Absent CCB (`i2c_ptr == 0`) or disabled CCB (`ver == 0`): fallback routing preserved.
        let img_no_ccb = build_rom(None, None);
        assert!(read_prom_dcb_board_info_checked_into(
            &mut info,
            rd(&img_no_ccb)
        ));
        assert!(!info.ccb_present);
        assert_eq!(info.aux_port_for_output(0), Some(0));
        assert_eq!(info.pmgr_i2c_port_for_output(0), Some(0));
        assert_eq!(info.ddc_display_mask(), 1);

        let ccb_disabled: [u8; 4] = [0x00, 4, 0, 4];
        let img_dis_ccb = build_rom(Some((160, &ccb_disabled)), None);
        assert!(read_prom_dcb_board_info_checked_into(
            &mut info,
            rd(&img_dis_ccb)
        ));
        assert!(!info.ccb_present);
        assert_eq!(info.aux_port_for_output(0), Some(0));
        assert_eq!(info.pmgr_i2c_port_for_output(0), Some(0));
        assert_eq!(info.ddc_display_mask(), 1);

        // 3. GPIO table header guard: reject unsupported `(ver, gsz)` pairs (`0x41/4`, `0x40/5`,
        //    `0x40/6`, `0x42/6`) and accept valid `(0x40, 4)` and `(0x41, 5..=6)`.
        for (ver, gsz) in [(0x41u8, 4u8), (0x40, 5), (0x40, 6), (0x42, 6)] {
            let mut gpio = [0u8; 16];
            gpio[0] = ver;
            gpio[1] = 4;
            gpio[2] = 1;
            gpio[3] = gsz;
            let img_bad_gpio = build_rom(None, Some((200, &gpio)));
            assert!(
                !read_prom_dcb_board_info_checked_into(&mut info, rd(&img_bad_gpio)),
                "GPIO ver=0x{ver:02x} sz={gsz} must be rejected"
            );
            assert_eq!(info, BoardDisplayInfo::empty());
        }
        for (ver, gsz) in [(0x40u8, 4u8), (0x41, 5), (0x41, 6)] {
            let mut gpio = [0u8; 16];
            gpio[0] = ver;
            gpio[1] = 4;
            gpio[2] = 1;
            gpio[3] = gsz;
            let img_ok_gpio = build_rom(None, Some((200, &gpio)));
            assert!(
                read_prom_dcb_board_info_checked_into(&mut info, rd(&img_ok_gpio)),
                "GPIO ver=0x{ver:02x} sz={gsz} must be accepted"
            );
            assert_eq!(info.outputs.output_count(), 1);
        }
    }

    /// The 750 Ti slice of `enumerates_real_gm107_750ti_desktop_dcb` through the PROM reader: its CCB 4.0 table (version 0x40, 15
    /// entries) routes each output to the port stock `_nv021796rm` assigns. CCB 0/8/6 are I2C
    /// access entries `0x05000080`/`0x05000588`/`0x05000186` (port 3:0, speed code 8 in 7:4);
    /// the DP output's CCB 10 is the DP AUX access entry `0x06000d00` (AUX 0).
    #[test]
    fn read_prom_gm107_750ti_ccb40_routes_ddc_and_aux_ports() {
        const SLICE: &[u8] = include_bytes!("../../tests/fixtures/gm107-750ti-dcb.bin");
        const DCB_OFFSET: usize = 0x5480;
        const CCB_OFFSET: usize = 0x551b;
        // Rounded up so the reader's aligned 32-bit reads of the last table bytes stay inside.
        let mut rom = [0u8; (DCB_OFFSET + SLICE.len() + 3) & !3];
        rom[DCB_OFFSET..DCB_OFFSET + SLICE.len()].copy_from_slice(SLICE);
        rom[0] = 0x55;
        rom[1] = 0xaa;
        rom[0x36..0x38].copy_from_slice(&(DCB_OFFSET as u16).to_le_bytes());
        fn rd(img: &[u8], limit: usize) -> impl FnMut(u32) -> Result<u32, ()> + '_ {
            move |off: u32| {
                let o = off as usize;
                if o + 4 <= limit.min(img.len()) {
                    Ok(u32::from_le_bytes([
                        img[o],
                        img[o + 1],
                        img[o + 2],
                        img[o + 3],
                    ]))
                } else {
                    Err(())
                }
            }
        }

        let mut info = BoardDisplayInfo::empty();
        assert!(read_prom_dcb_board_info_checked_into(
            &mut info,
            rd(&rom, rom.len())
        ));
        assert!(info.ccb_present);
        // (DDC port, AUX port) per output: DVI-I TMDS, DVI-I CRT, HDMI, DP, DP-partnered TMDS.
        let expected = [
            (Some(0), None),
            (Some(0), None),
            (Some(8), None),
            (None, Some(0)),
            (Some(6), None),
        ];
        for (i, &(ddc, aux)) in expected.iter().enumerate() {
            assert_eq!(info.pmgr_i2c_port_for_output(i), ddc, "output {i} DDC port");
            assert_eq!(info.aux_port_for_output(i), aux, "output {i} AUX port");
        }
        assert_eq!(info.ddc_display_mask(), 0x1f);
        let hybrid = info.i2c_ports[8].expect("CCB 8");
        assert_eq!((hybrid.raw, hybrid.speed_khz), (0x0500_0588, 300));

        // A failed CCB read fails cleanly and leaves the info empty. Only the first read of the
        // selected aligned word fails: the CCB header word (version 0x40 at 0x551b) or the word
        // of CCB entry 8 (0x5540). Every earlier read succeeds, including the connector table at
        // 0x5631, which the reader parses before the CCB. The reader must stop at that read.
        // Later reads of the word succeed (0x5518 also holds the last DCB device entry), so a
        // reader that ignores the CCB error parses on and returns true.
        const CONN_WORD: usize = 0x5630;
        let mut whole = rd(&rom, rom.len());
        for fault in [CCB_OFFSET & !3, CCB_OFFSET + 5 + 4 * 8] {
            let mut conn_read = false;
            let mut fault_after_conn = false;
            let mut faulted = false;
            let mut last = None;
            assert!(!read_prom_dcb_board_info_checked_into(
                &mut info,
                |off: u32| {
                    let o = off as usize;
                    last = Some(o);
                    conn_read |= o == CONN_WORD;
                    if o == fault && !faulted {
                        faulted = true;
                        fault_after_conn = conn_read;
                        Err(())
                    } else {
                        whole(off)
                    }
                }
            ));
            assert!(
                fault_after_conn,
                "fault {fault:#x}: connector table not read first"
            );
            assert_eq!(
                last,
                Some(fault),
                "fault {fault:#x}: reader went on past the CCB read"
            );
            assert_eq!(info, BoardDisplayInfo::empty());
        }
    }

    /// Real VBIOS DCB slice from an EVGA GeForce GTX 750 Ti (GM107, `10de:1380`, subsystem
    /// `3842:3751`, VBIOS 82.07.32.00.50), a desktop board with DVI-I, HDMI and DisplayPort.
    /// The slice is bytes `0x5480..0x5676` of the 166,912-byte ROM and keeps its absolute
    /// offsets: DCB 4.0 header (27 bytes, 16 entries of 8 bytes), five device entries and
    /// eleven `0x0f` unused entries, then the CCB, spread-spectrum, I2C-device and connector
    /// tables. Unlike the TU106 fixture, one connector also carries an analog (CRT) entry.
    #[test]
    fn enumerates_real_gm107_750ti_desktop_dcb() {
        const SLICE: &[u8] = include_bytes!("../../tests/fixtures/gm107-750ti-dcb.bin");
        const DCB_OFFSET: usize = 0x5480;
        let mut rom = [0u8; DCB_OFFSET + SLICE.len()];
        rom[DCB_OFFSET..].copy_from_slice(SLICE);

        let board = BoardOutputs::enumerate(&rom, DCB_OFFSET as u32).expect("valid GM107 DCB");
        assert!(!board.is_headless());
        assert_eq!(board.output_count(), 5);
        assert_eq!(board.connector_count(), 3);

        // (dev_type, connector_index, connector_type, location, hotplug_mask, i2c_port, or_mask)
        // Device types: 0 = CRT, 2 = TMDS, 6 = DP. Connector types: 0x30 = DVI-I,
        // 0x61 = HDMI-A, 0x46 = DisplayPort.
        let expected: [(u8, u8, u8, u8, u8, u8, u8); 5] = [
            (2, 0, 0x30, 0, 0x01, 0, 0x1),
            (0, 0, 0x30, 0, 0x01, 0, 0x2),
            (2, 1, 0x61, 1, 0x04, 8, 0x8),
            (6, 2, 0x46, 2, 0x02, 10, 0x2),
            (2, 2, 0x46, 2, 0x02, 6, 0x2),
        ];
        for (i, &(dev, conn_idx, conn_type, loc, hp, i2c, or_mask)) in expected.iter().enumerate() {
            let out = board.get(i).unwrap_or_else(|| panic!("missing output {i}"));
            assert_eq!(out.entry.dev_type, dev, "output {i} device type");
            assert_eq!(out.is_dp(), dev == 6, "output {i} DP flag");
            assert_eq!(out.is_tmds(), dev == 2, "output {i} TMDS flag");
            assert_eq!(out.entry.connector_index, conn_idx, "output {i} connector");
            assert_eq!(out.entry.i2c_port, i2c, "output {i} I2C port");
            assert_eq!(out.entry.or_mask, or_mask, "output {i} OR mask");
            assert_eq!(out.entry.head_mask, 0xf, "output {i} head mask");
            let conn = out
                .connector
                .unwrap_or_else(|| panic!("output {i} has no connector"));
            assert_eq!(conn.connector_type, conn_type, "output {i} connector type");
            assert_eq!(conn.location, loc, "output {i} location");
            assert_eq!(conn.hotplug_mask, hp, "output {i} hotplug");
        }
        assert!(board.get(5).is_none());

        assert_eq!(
            board.validate_heads(&DisplayProfile::for_family(ArchFamily::Maxwell1)),
            Ok(())
        );
    }

    /// Real VBIOS DCB and GPIO slices from an MSI GeForce RTX 5080 (GB203, `10de:2c02`,
    /// subsystem `1462:5310`, VBIOS 98.03.6C.00.28), a desktop board with three DisplayPort
    /// connectors and one HDMI connector. Both slices keep their absolute offsets in the
    /// 162,304-byte ROM: the GPIO 4.1 table (6-byte header, 36 entries of 6 bytes) is bytes
    /// `0x4835..0x4913`, and bytes `0x53cf..0x557e` hold the DCB 4.1 header (35 bytes, 16
    /// entries of 8 bytes), the CCB 4.1 table, the I2C-device table and the connector table.
    /// The image starts with `55 AA` and its legacy word at `0x36` is `0x53cf`; those four
    /// bytes are written here, the rest of the ROM is left zero.
    const GB203_RTX5080_DCB_OFFSET: usize = 0x53cf;
    const GB203_RTX5080_DCB: &[u8] = include_bytes!("../../tests/fixtures/gb203-rtx5080-dcb.bin");

    fn gb203_rtx5080_rom() -> [u8; GB203_RTX5080_DCB_OFFSET + GB203_RTX5080_DCB.len()] {
        const GPIO: &[u8] = include_bytes!("../../tests/fixtures/gb203-rtx5080-gpio.bin");
        const GPIO_OFFSET: usize = 0x4835;
        let mut rom = [0u8; GB203_RTX5080_DCB_OFFSET + GB203_RTX5080_DCB.len()];
        rom[..2].copy_from_slice(&[0x55, 0xaa]);
        rom[0x36..0x38].copy_from_slice(&(GB203_RTX5080_DCB_OFFSET as u16).to_le_bytes());
        rom[GPIO_OFFSET..GPIO_OFFSET + GPIO.len()].copy_from_slice(GPIO);
        rom[GB203_RTX5080_DCB_OFFSET..].copy_from_slice(GB203_RTX5080_DCB);
        rom
    }

    /// (dev_type, connector_index, connector_type, location, hotplug_mask, ccb_index, or_mask,
    /// sor_link_mask). Device types: 2 = TMDS, 6 = DP. Connector types: 0x46 = DisplayPort,
    /// 0x61 = HDMI-A. Each DisplayPort connector carries a DP entry and a TMDS entry.
    const GB203_RTX5080_OUTPUTS: [(u8, u8, u8, u8, u8, u8, u8, u8); 7] = [
        (6, 0, 0x46, 0, 0x08, 6, 0x2, 2),
        (2, 0, 0x46, 0, 0x08, 6, 0x2, 2),
        (6, 1, 0x46, 1, 0x04, 5, 0x2, 1),
        (2, 1, 0x46, 1, 0x04, 5, 0x2, 1),
        (6, 2, 0x46, 2, 0x02, 4, 0x1, 2),
        (2, 2, 0x46, 2, 0x02, 4, 0x1, 2),
        (2, 3, 0x61, 3, 0x01, 3, 0x1, 1),
    ];

    #[test]
    fn enumerates_real_gb203_rtx5080_desktop_dcb() {
        let rom = gb203_rtx5080_rom();
        let board = BoardOutputs::enumerate(&rom, GB203_RTX5080_DCB_OFFSET as u32)
            .expect("valid GB203 DCB");
        assert!(!board.is_headless());
        assert_eq!(board.output_count(), 7);
        assert_eq!(board.connector_count(), 4);

        for (i, &(dev, conn_idx, conn_type, loc, hp, ccb, or_mask, link)) in
            GB203_RTX5080_OUTPUTS.iter().enumerate()
        {
            let out = board.get(i).unwrap_or_else(|| panic!("missing output {i}"));
            assert_eq!(out.entry.dev_type, dev, "output {i} device type");
            assert_eq!(out.is_dp(), dev == 6, "output {i} DP flag");
            assert_eq!(out.is_tmds(), dev == 2, "output {i} TMDS flag");
            assert_eq!(out.entry.connector_index, conn_idx, "output {i} connector");
            assert_eq!(out.entry.i2c_port, ccb, "output {i} CCB index");
            assert_eq!(out.entry.or_mask, or_mask, "output {i} OR mask");
            assert_eq!(out.entry.sor_link_mask, link, "output {i} SOR link mask");
            assert_eq!(out.entry.head_mask, 0xf, "output {i} head mask");
            assert!(!out.entry.boot_device, "output {i} boot flag");
            let conn = out
                .connector
                .unwrap_or_else(|| panic!("output {i} has no connector"));
            assert_eq!(conn.connector_type, conn_type, "output {i} connector type");
            assert_eq!(conn.location, loc, "output {i} location");
            assert_eq!(conn.hotplug_mask, hp, "output {i} hotplug");
        }
        assert!(board.get(7).is_none());

        assert_eq!(
            board.validate_heads(&DisplayProfile::for_family(ArchFamily::Blackwell2)),
            Ok(())
        );
    }

    /// The same board through the PROM reader, which starts from the legacy word at `0x36`.
    /// CCB 4.1 entries 3..=6 are (I2C 3, AUX 0), (I2C 4, AUX 1), (I2C 5, AUX 2) and
    /// (I2C 6, AUX 3). The GPIO table gives HOTPLUG_A..D on pins 27, 17, 18 and 24, all
    /// active low.
    #[test]
    fn read_prom_dcb_board_info_parses_real_gb203_rtx5080_rom() {
        let rom = gb203_rtx5080_rom();
        let info =
            read_prom_dcb_board_info(prom_rd32(&rom)).expect("valid GB203 DCB from PROM reader");
        assert_eq!(
            Ok(info.outputs),
            BoardOutputs::enumerate(&rom, GB203_RTX5080_DCB_OFFSET as u32)
        );
        assert!(info.ccb_present);
        assert_eq!(info.supported_display_mask(), 0x7f);
        assert_eq!(info.ddc_display_mask(), 0x7f);
        assert_eq!(info.boot_display_mask(), 0);

        // (aux_port, pmgr_i2c_port, hpd_pin, sor_protocol) per output.
        let expected: [(u8, u8, u8, u32); 7] = [
            (3, 6, 24, SOR_PROTOCOL_DP_B),
            (3, 6, 24, SOR_PROTOCOL_SINGLE_TMDS_B),
            (2, 5, 18, SOR_PROTOCOL_DP_A),
            (2, 5, 18, SOR_PROTOCOL_SINGLE_TMDS_A),
            (1, 4, 17, SOR_PROTOCOL_DP_B),
            (1, 4, 17, SOR_PROTOCOL_SINGLE_TMDS_B),
            (0, 3, 27, SOR_PROTOCOL_SINGLE_TMDS_A),
        ];
        for (i, &(aux, i2c, pin, protocol)) in expected.iter().enumerate() {
            assert_eq!(
                info.aux_port_for_output(i),
                Some(aux),
                "output {i} aux port"
            );
            assert_eq!(
                info.pmgr_i2c_port_for_output(i),
                Some(i2c),
                "output {i} PMGR I2C port"
            );
            assert_eq!(
                info.hpd_gpio_for_output(i),
                Some(HpdGpioPin {
                    valid: true,
                    pin,
                    active_low: true
                }),
                "output {i} HPD GPIO"
            );
            assert_eq!(
                info.or_protocol_for_output(i),
                protocol,
                "output {i} protocol"
            );
        }
        assert_eq!(info.aux_port_mask(), 0x0f);
        assert!(info.hpd_gpios[4..].iter().all(|pin| !pin.valid));
    }

    /// Real VBIOS DCB slice from a GeForce GTX 1080 Founders Edition (GP104, `10de:1b80`,
    /// subsystem `10de:119e`, VBIOS 86.04.17.00.01), a desktop board with DVI-D, HDMI and
    /// three DisplayPort outputs. The slice is bytes `0x546d..0x568d` of a 131,584-byte ROM
    /// and keeps its absolute offsets: DCB 4.1 header (35 bytes, 16 entries of 8 bytes),
    /// eight device entries and eight `0x0f` unused entries, then the CCB, spread-spectrum,
    /// I2C-device and connector tables. It is the first desktop DCB 4.1 fixture here, and the
    /// first with a DVI-D (`0x31`) connector; each DisplayPort connector exposes both a DP
    /// and a TMDS (DP++) device entry.
    #[test]
    fn enumerates_real_gp104_1080fe_desktop_dcb() {
        const SLICE: &[u8] = include_bytes!("../../tests/fixtures/gp104-1080fe-dcb.bin");
        const DCB_OFFSET: usize = 0x546d;
        let mut rom = [0u8; DCB_OFFSET + SLICE.len()];
        rom[DCB_OFFSET..].copy_from_slice(SLICE);

        let board = BoardOutputs::enumerate(&rom, DCB_OFFSET as u32).expect("valid GP104 DCB");
        assert!(!board.is_headless());
        assert_eq!(board.output_count(), 8);
        assert_eq!(board.connector_count(), 5);

        // (dev_type, connector_index, connector_type, location, hotplug_mask, i2c_port, or_mask)
        // Device types: 2 = TMDS, 6 = DP. Connector types: 0x31 = DVI-D, 0x61 = HDMI-A,
        // 0x46 = DisplayPort.
        let expected: [(u8, u8, u8, u8, u8, u8, u8); 8] = [
            (2, 0, 0x31, 0, 0x01, 4, 0x1),
            (6, 1, 0x46, 1, 0x20, 9, 0x4),
            (2, 1, 0x46, 1, 0x20, 9, 0x4),
            (6, 2, 0x46, 2, 0x10, 8, 0x4),
            (2, 2, 0x46, 2, 0x10, 8, 0x4),
            (2, 3, 0x61, 3, 0x04, 6, 0x2),
            (6, 4, 0x46, 4, 0x08, 7, 0x2),
            (2, 4, 0x46, 4, 0x08, 7, 0x2),
        ];
        for (i, &(dev, conn_idx, conn_type, loc, hp, i2c, or_mask)) in expected.iter().enumerate() {
            let out = board.get(i).unwrap_or_else(|| panic!("missing output {i}"));
            assert_eq!(out.entry.dev_type, dev, "output {i} device type");
            assert_eq!(out.is_dp(), dev == 6, "output {i} DP flag");
            assert_eq!(out.is_tmds(), dev == 2, "output {i} TMDS flag");
            assert_eq!(out.entry.connector_index, conn_idx, "output {i} connector");
            assert_eq!(out.entry.i2c_port, i2c, "output {i} I2C port");
            assert_eq!(out.entry.or_mask, or_mask, "output {i} OR mask");
            assert_eq!(out.entry.head_mask, 0xf, "output {i} head mask");
            let conn = out
                .connector
                .unwrap_or_else(|| panic!("output {i} has no connector"));
            assert_eq!(conn.connector_type, conn_type, "output {i} connector type");
            assert_eq!(conn.location, loc, "output {i} location");
            assert_eq!(conn.hotplug_mask, hp, "output {i} hotplug");
        }
        assert!(board.get(8).is_none());

        assert_eq!(
            board.validate_heads(&DisplayProfile::for_family(ArchFamily::Pascal)),
            Ok(())
        );
    }

    /// Real VBIOS display-table slice from a Zotac GeForce GTX 1070 AMP Extreme (GP104,
    /// `10de:1b81`, subsystem `19da:1435`, VBIOS `86.04.50.00.98`), a Pascal desktop board
    /// with DVI-D, 3x DisplayPort, and HDMI-A.
    ///
    /// The 2,562-byte slice covers bytes `0x4c46..0x5648` of the logical VBIOS image at its
    /// native offsets: GPIO 4.1 (`0x4c46`, 32 x 5 B entries), DCB 4.1 (`0x5446`, 35-byte
    /// header + 16 x 8 B entries with a mid-table `0x0003000f` skip at slot 5 and trailing
    /// `0x0f` entries with no `0x0e` EOL), CCB 4.1 (`0x54e9`, 15 x 4 B entries), and the
    /// connector table (`0x5603`, 16 x 4 B entries). Exercises all five SOR protocols
    /// (dual/single TMDS A/B, DP A/B), CCB 4.1 AUX ports `0..=3` + `5`, and GPIO 4.1 HPD pins.
    #[test]
    fn enumerates_real_gp104_zotac_1070_dcb() {
        const SLICE: &[u8] = include_bytes!("../../tests/fixtures/gp104-zotac-1070-dcb.bin");
        const SLICE_OFFSET: usize = 0x4c46;
        const DCB_OFFSET: usize = 0x5446;

        let mut rom = [0u8; SLICE_OFFSET + SLICE.len()];
        rom[0] = 0x55;
        rom[1] = 0xaa;
        rom[0x36..0x38].copy_from_slice(&(DCB_OFFSET as u16).to_le_bytes());
        rom[SLICE_OFFSET..].copy_from_slice(SLICE);

        let board = BoardOutputs::enumerate(&rom, DCB_OFFSET as u32).expect("valid GP104 DCB");
        assert!(!board.is_headless());
        assert_eq!(board.output_count(), 8);
        assert_eq!(board.connector_count(), 5);

        // (dev_type, conn_idx, conn_type, loc, hpd_mask, dcb_i2c, or_mask, aux, pmgr_i2c, hpd_pin, sor_proto)
        let expected: [(u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u32); 8] = [
            (
                2,
                0,
                0x31,
                0,
                0x01,
                4,
                0x1,
                5,
                4,
                14,
                SOR_PROTOCOL_DUAL_TMDS,
            ),
            (6, 1, 0x46, 1, 0x20, 9, 0x4, 3, 9, 24, SOR_PROTOCOL_DP_B),
            (
                2,
                1,
                0x46,
                1,
                0x20,
                9,
                0x4,
                3,
                9,
                24,
                SOR_PROTOCOL_SINGLE_TMDS_B,
            ),
            (6, 2, 0x46, 2, 0x10, 8, 0x4, 2, 8, 18, SOR_PROTOCOL_DP_A),
            (
                2,
                2,
                0x46,
                2,
                0x10,
                8,
                0x4,
                2,
                8,
                18,
                SOR_PROTOCOL_SINGLE_TMDS_A,
            ),
            (
                2,
                3,
                0x61,
                3,
                0x04,
                6,
                0x2,
                0,
                6,
                27,
                SOR_PROTOCOL_SINGLE_TMDS_A,
            ),
            (6, 4, 0x46, 4, 0x08, 7, 0x2, 1, 7, 17, SOR_PROTOCOL_DP_B),
            (
                2,
                4,
                0x46,
                4,
                0x08,
                7,
                0x2,
                1,
                7,
                17,
                SOR_PROTOCOL_SINGLE_TMDS_B,
            ),
        ];

        for (i, &(dev, conn_idx, conn_type, loc, hp, i2c, or_mask, ..)) in
            expected.iter().enumerate()
        {
            let out = board.get(i).unwrap_or_else(|| panic!("missing output {i}"));
            assert_eq!(out.entry.dev_type, dev, "output {i} device type");
            assert_eq!(out.is_dp(), dev == 6, "output {i} DP flag");
            assert_eq!(out.is_tmds(), dev == 2, "output {i} TMDS flag");
            assert_eq!(out.entry.connector_index, conn_idx, "output {i} connector");
            assert_eq!(out.entry.i2c_port, i2c, "output {i} DCB I2C slot");
            assert_eq!(out.entry.or_mask, or_mask, "output {i} OR mask");
            assert_eq!(out.entry.head_mask, 0xf, "output {i} head mask");
            let conn = out
                .connector
                .unwrap_or_else(|| panic!("output {i} has no connector"));
            assert_eq!(conn.connector_type, conn_type, "output {i} connector type");
            assert_eq!(conn.location, loc, "output {i} location");
            assert_eq!(conn.hotplug_mask, hp, "output {i} hotplug");
        }
        assert!(board.get(8).is_none());
        assert_eq!(
            board.validate_heads(&DisplayProfile::for_family(ArchFamily::Pascal)),
            Ok(())
        );

        let info = read_prom_dcb_board_info(|addr| {
            let Some(off) = addr.checked_sub(PROM_BASE) else {
                return 0;
            };
            let off = off as usize;
            if off + 4 <= rom.len() {
                u32::from_le_bytes([rom[off], rom[off + 1], rom[off + 2], rom[off + 3]])
            } else {
                0
            }
        })
        .expect("valid GP104 DCB/CCB/GPIO from PROM reader");

        assert_eq!(info.outputs, board);
        assert!(info.ccb_present);
        assert_eq!(info.supported_display_mask(), 0xff);
        assert_eq!(info.ddc_display_mask(), 0xff);
        // Physical AUX ports 0, 1, 2, 3, 5 -> 0b0010_1111 = 0x2f.
        assert_eq!(info.aux_port_mask(), 0x2f);
        for (i, &(_, _, _, _, _, _, _, aux, pmgr_i2c, hpd_pin, proto)) in
            expected.iter().enumerate()
        {
            assert_eq!(info.aux_port_for_output(i), Some(aux), "output {i} AUX");
            assert_eq!(
                info.pmgr_i2c_port_for_output(i),
                Some(pmgr_i2c),
                "output {i} PMGR I2C"
            );
            let hpd = info
                .hpd_gpio_for_output(i)
                .unwrap_or_else(|| panic!("output {i} missing HPD GPIO"));
            assert_eq!(hpd.pin, hpd_pin, "output {i} HPD GPIO pin");
            assert_eq!(
                info.or_protocol_for_output(i),
                proto,
                "output {i} SOR proto"
            );
        }
    }

    /// Real VBIOS DCB 4.1 slice from an MSI GeForce GTX 980 Ti (GM200, `10de:17c8`, subsystem
    /// `1462:3232`, VBIOS 84.00.36.00.07), a desktop board with DVI-I (TMDS + CRT), three
    /// DisplayPort (DP + TMDS), HDMI-A, and a WFD (`dev_type = 8`, connector `0x70`) writeback
    /// entry, with a mid-table `0x0f` skip at entry 6. The slice is bytes `0x5075..0x526c`
    /// (503 bytes) of the 208,384-byte ROM and keeps its absolute offsets: DCB 4.1 header
    /// (27 bytes, 16 entries of 8 bytes), CCB 4.1 table at `0x5110`, and connector table at
    /// `0x5227`.
    #[test]
    fn enumerates_real_gm200_980ti_desktop_dcb() {
        const SLICE: &[u8] = include_bytes!("../../tests/fixtures/gm200-980ti-dcb.bin");
        const DCB_OFFSET: usize = 0x5075;
        let mut rom = [0u8; DCB_OFFSET + SLICE.len()];
        rom[DCB_OFFSET..].copy_from_slice(SLICE);

        let board = BoardOutputs::enumerate(&rom, DCB_OFFSET as u32).expect("valid GM200 DCB");
        assert!(!board.is_headless());
        assert_eq!(board.output_count(), 10);
        assert_eq!(board.connector_count(), 6);

        // (dev_type, connector_index, connector_type, location, hotplug_mask, i2c_port, or_mask)
        // Device types: 0 = CRT, 2 = TMDS, 6 = DP, 8 = WFD. Connector types: 0x30 = DVI-I,
        // 0x46 = DisplayPort, 0x61 = HDMI-A, 0x70 = WFD.
        let expected: [(u8, u8, u8, u8, u8, u8, u8); 10] = [
            (2, 0, 0x30, 0, 0x01, 0, 0x1),
            (0, 0, 0x30, 0, 0x01, 0, 0x2),
            (6, 2, 0x46, 2, 0x20, 9, 0x4),
            (2, 2, 0x46, 2, 0x20, 9, 0x4),
            (6, 1, 0x46, 1, 0x10, 8, 0x4),
            (2, 1, 0x46, 1, 0x10, 8, 0x4),
            (2, 3, 0x61, 3, 0x04, 6, 0x2),
            (6, 4, 0x46, 4, 0x08, 7, 0x2),
            (2, 4, 0x46, 4, 0x08, 7, 0x2),
            (8, 5, 0x70, 5, 0x00, 15, 0x1),
        ];
        for (i, &(dev, conn_idx, conn_type, loc, hp, i2c, or_mask)) in expected.iter().enumerate() {
            let out = board.get(i).unwrap_or_else(|| panic!("missing output {i}"));
            assert_eq!(out.entry.dev_type, dev, "output {i} device type");
            assert_eq!(out.is_dp(), dev == 6, "output {i} DP flag");
            assert_eq!(out.is_tmds(), dev == 2, "output {i} TMDS flag");
            assert_eq!(out.is_wfd(), dev == 8, "output {i} WFD flag");
            assert_eq!(out.entry.connector_index, conn_idx, "output {i} connector");
            assert_eq!(out.entry.i2c_port, i2c, "output {i} I2C port");
            assert_eq!(out.entry.or_mask, or_mask, "output {i} OR mask");
            assert_eq!(out.entry.head_mask, 0xf, "output {i} head mask");
            let conn = out
                .connector
                .unwrap_or_else(|| panic!("output {i} has no connector"));
            assert_eq!(conn.connector_type, conn_type, "output {i} connector type");
            assert_eq!(conn.location, loc, "output {i} location");
            assert_eq!(conn.hotplug_mask, hp, "output {i} hotplug");
        }
        assert!(board.get(10).is_none());
        assert_eq!(
            board.get(9).unwrap().device_type(),
            Some(DcbDeviceType::Wfd)
        );

        assert_eq!(
            board.validate_heads(&DisplayProfile::for_family(ArchFamily::Maxwell2)),
            Ok(())
        );
    }

    /// Real VBIOS DCB slice from a GeForce GTX 850M (GM107M, `10de:1391`, VBIOS
    /// 82.07.47.00.05), a muxless Optimus laptop part whose panel is driven by the iGPU.
    /// The slice is bytes `0x5782..0x5940` of the 102,912-byte ROM and keeps its absolute
    /// offsets: DCB 4.0 header (27 bytes, device entry count 0, entry size 8), sixteen
    /// `0x0e` terminator entries, then the CCB and connector tables. No device entry
    /// describes an output, so the board enumerates as headless.
    #[test]
    fn enumerates_real_gm107m_850m_muxless_dcb_as_headless() {
        const SLICE: &[u8] = include_bytes!("../../tests/fixtures/gm107m-850m-dcb.bin");
        const DCB_OFFSET: usize = 0x5782;
        let mut rom = [0u8; DCB_OFFSET + SLICE.len()];
        rom[DCB_OFFSET..].copy_from_slice(SLICE);

        let board = BoardOutputs::enumerate(&rom, DCB_OFFSET as u32).expect("valid GM107M DCB");
        assert!(board.is_headless());
        assert_eq!(board.output_count(), 0);
        assert_eq!(board.connector_count(), 0);
        assert!(board.get(0).is_none());
        assert_eq!(
            board.validate_heads(&DisplayProfile::for_family(ArchFamily::Maxwell1)),
            Ok(())
        );
    }
}
