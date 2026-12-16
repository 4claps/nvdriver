//! Read-only parser of the VBIOS table that BIT `'P'` version 2 data dword 8 points at (public
//! name: voltage map table), version `0x20`.
//!
//! The layout rules are those of the 580.178.04 parser `_nv000274rm`
//! (`reports/vbios-voltage-map-rea/parser.md`): which header fields exist for which header
//! size, which entry sizes are accepted, the 5-bit mode, the 22-bit signed limits, and which
//! coefficients each mode takes. A table that fails one of those checks is rejected here.
//!
//! Bounds are this module's own: a read that is not inside the given image fails, and only the
//! bytes that are read are checked, not the whole span the header declares. The rule by
//! which stock's format reader refuses a read is not derived, so no equality with stock is
//! claimed for a table that runs past the end of an image.
//!
//! This module does not evaluate an entry; [`super::vbios_voltage_map_eval`] does, with stock's
//! arithmetic. The fields keep positional names. Version `0x10` tables are not decoded.

use crate::le::get;

/// The header byte stock requires for this layout.
const VERSION: u8 = 0x20;
/// Stock rejects a smaller header or entry.
const MIN_HEADER_SIZE: u8 = 9;
const MIN_ENTRY_SIZE: u8 = 0x22;

/// Header of a version `0x20` table. A field that the header is too small to hold is `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoltageMapHeader {
    pub header_size: u8,
    pub entry_size: u8,
    pub entry_count: u8,
    /// Byte 4. Stock keeps bits 2:0 only.
    pub byte4: u8,
    /// Bytes 5 and 6.
    pub word5: u16,
    pub byte7: u8,
    pub byte8: u8,
    /// Byte 9, in a header of 10 bytes or more.
    pub byte9: Option<u8>,
    /// Bytes 10 and 11, in a header of 12 bytes or more.
    pub word10: Option<u16>,
    /// Byte 12, in a header of 13 bytes or more.
    pub byte12: Option<u8>,
    /// Bytes 13 and 14, in a header of 15 bytes or more.
    pub word13: Option<u16>,
}

/// The coefficients of one entry, by mode (entry byte 0, bits 4:0). Table order: the first
/// coefficient is the dword that follows the two limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoltageMapMode {
    Mode0([i32; 3]),
    Mode1([i32; 6]),
    Mode2([i32; 3]),
    /// The low 16 bits of the first coefficient dword.
    Mode3(u16),
}

/// One entry. `min` and `max` are the first two dwords, each sign-extended from 22 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoltageMapEntry {
    pub mode: VoltageMapMode,
    /// Entry byte 1; stock passes it on unchanged.
    pub byte1: u8,
    pub min: i32,
    pub max: i32,
}

/// Bits 21:0 of `raw` as a signed value (`and 0x3fffff`, then the sign from bit 21).
const fn limit(raw: u32) -> i32 {
    let low = raw & 0x3f_ffff;
    if low & 0x20_0000 != 0 {
        (low | 0xffc0_0000) as i32
    } else {
        low as i32
    }
}

fn header_fields(rom: &[u8], table: usize) -> Option<VoltageMapHeader> {
    let [version, header_size] = get::array(rom, table)?;
    if version != VERSION || header_size < MIN_HEADER_SIZE {
        return None;
    }
    // Stock reads one of five formats, chosen by the header size: 9, 10, 12, 13 or 15 bytes.
    let [_, _, entry_size, entry_count, byte4, _, _, byte7, byte8] = get::array(rom, table)?;
    let at = |offset: usize| table.checked_add(offset);
    let word5 = get::u16(rom, at(5)?)?;
    let byte9 = if header_size >= 10 {
        Some(get::array::<1>(rom, at(9)?)?[0])
    } else {
        None
    };
    let word10 = if header_size >= 12 {
        Some(get::u16(rom, at(10)?)?)
    } else {
        None
    };
    let byte12 = if header_size >= 13 {
        Some(get::array::<1>(rom, at(12)?)?[0])
    } else {
        None
    };
    let word13 = if header_size >= 15 {
        Some(get::u16(rom, at(13)?)?)
    } else {
        None
    };
    if entry_size < MIN_ENTRY_SIZE {
        return None;
    }
    Some(VoltageMapHeader {
        header_size,
        entry_size,
        entry_count,
        byte4,
        word5,
        byte7,
        byte8,
        byte9,
        word10,
        byte12,
        word13,
    })
}

fn entry_at(
    rom: &[u8],
    table: usize,
    header: &VoltageMapHeader,
    index: u8,
) -> Option<VoltageMapEntry> {
    let entry = table
        .checked_add(usize::from(header.header_size))?
        .checked_add(usize::from(header.entry_size) * usize::from(index))?;
    // Stock reads two bytes and eight dwords, or nine dwords when the entry has room for
    // them. It uses none of the ninth, but the read has to be inside the image.
    let read = if header.entry_size >= 0x26 { 38 } else { 34 };
    if entry.checked_add(read)? > rom.len() {
        return None;
    }
    let [mode, byte1] = get::array(rom, entry)?;
    let dword = |n: usize| get::u32(rom, entry + 2 + 4 * n);
    let signed = |n: usize| dword(n).map(|value| value as i32);
    let mode = match mode & 0x1f {
        0 => VoltageMapMode::Mode0([signed(2)?, signed(3)?, signed(4)?]),
        1 => VoltageMapMode::Mode1([
            signed(2)?,
            signed(3)?,
            signed(4)?,
            signed(5)?,
            signed(6)?,
            signed(7)?,
        ]),
        2 => VoltageMapMode::Mode2([signed(2)?, signed(3)?, signed(4)?]),
        3 => VoltageMapMode::Mode3(dword(2)? as u16),
        _ => return None,
    };
    Some(VoltageMapEntry {
        mode,
        byte1,
        min: limit(dword(0)?),
        max: limit(dword(1)?),
    })
}

/// The header of the version `0x20` table at `table` in `rom`.
///
/// `None` for a table that fails one of the stock parser's layout checks: a pointer of 0 or
/// `0xffff_ffff`, a first byte other than `0x20`, a header smaller than 9 bytes, an entry
/// smaller than `0x22` bytes, or any of the `entry_count` entries with a mode above 3.
///
/// Also `None` when a byte this function reads is not inside `rom`. It reads the bytes of the
/// header format for the header size (9, 10, 12, 13 or 15) and, for each entry, the 34 or 38
/// bytes of the entry format. It does **not** check the rest of a larger header or entry: a
/// `Some` result does not mean that the whole declared table lies inside `rom`. That bound is
/// this function's own (see the module text).
pub fn voltage_map20_header(rom: &[u8], table: u32) -> Option<VoltageMapHeader> {
    if table == 0 || table == u32::MAX {
        return None;
    }
    let table = usize::try_from(table).ok()?;
    let header = header_fields(rom, table)?;
    let mut index = 0;
    while index < header.entry_count {
        entry_at(rom, table, &header, index)?;
        index += 1;
    }
    Some(header)
}

/// Entry `index` of the table; `None` for an index at or above the entry count.
///
/// `header` must be the value [`voltage_map20_header`] returned for the same `rom` contents and
/// the same `table` offset. The function does not check that, and with another header it reads
/// at positions that belong to no entry. Like the header function it checks only the 34 or 38
/// bytes it reads.
pub fn voltage_map20_entry(
    rom: &[u8],
    table: u32,
    header: &VoltageMapHeader,
    index: u8,
) -> Option<VoltageMapEntry> {
    if index >= header.entry_count {
        return None;
    }
    entry_at(rom, usize::try_from(table).ok()?, header, index)
}

#[cfg(test)]
#[path = "vbios_voltage_map_tests.rs"]
mod tests;
