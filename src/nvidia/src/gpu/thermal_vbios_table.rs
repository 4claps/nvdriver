//! Read-only reader of the VBIOS table that BIT `'P'` version 2 data dword 4 points at (public
//! name: thermal table): a list of records, each an id byte and a 16-bit value.
//!
//! The rules are those of the 580.178.04 reader `_nv059504rm`
//! (`reports/vbios-thermal-table-rea/reader.md`): the accepted versions, the header, the record
//! limit, where the list ends, and when the table is refused.
//!
//! This module returns the records as stock packs them. What each id means, and what uses a
//! value, are not derived; nothing here reads a sensor or sets a limit.

use crate::le::get;

/// Stock holds at most this many records (`count * 3 + 1 <= 0xf1`).
pub const THERMAL_TABLE_MAX_RECORDS: usize = 80;
/// A record with this id ends the list.
const END_ID: u8 = 0xfe;

/// Why the record list ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThermalListEnd {
    /// Every record the header declares was read.
    Declared,
    /// A record with id `0xfe` ended the list before the declared count.
    EndId,
    /// A record could not be read: the table is cut short by the end of the image. Stock keeps
    /// the records before it and reports success, so this reader does too, but the list is
    /// **incomplete**. A consumer that needs the whole table must treat this as a failure.
    Truncated,
}

/// What [`thermal_table_records`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalTable {
    /// The table's first byte (`0x20` or above).
    pub version: u8,
    /// Records stored in `words`, 1 to [`THERMAL_TABLE_MAX_RECORDS`].
    pub count: u8,
    /// The record count the header declares.
    pub declared: u8,
    /// Why the list ended; [`ThermalListEnd::Truncated`] marks an incomplete table.
    pub end: ThermalListEnd,
}

impl ThermalTable {
    /// True unless the list was cut short by the end of the image.
    pub const fn is_complete(&self) -> bool {
        !matches!(self.end, ThermalListEnd::Truncated)
    }
}

/// Reads the table at `table` in `rom`. Record `n` is stored in `words[n]` as
/// `id | value << 8`, the packing stock uses.
///
/// `None` for a table that fails one of the stock reader's checks: a pointer of 0, a first
/// byte below `0x20`, a header size below 4, more than 80 records, or no record at all. Also
/// `None` when the header is not wholly inside `rom`; that bound is this function's own.
/// As in stock, a record that cannot be read ends the list at the records before it, and a
/// record with id `0xfe` ends the list; a list that ends before its first record is refused.
/// The first case is reported as [`ThermalListEnd::Truncated`]: check
/// [`ThermalTable::is_complete`] before relying on the list being the whole table.
///
/// "Cannot be read" here means the three bytes are not inside `rom`. The bounds rule of
/// stock's own reader (`_nv060179rm`) is not derived; see the report.
pub fn thermal_table_records(
    rom: &[u8],
    table: u32,
    words: &mut [u32; THERMAL_TABLE_MAX_RECORDS],
) -> Option<ThermalTable> {
    if table == 0 {
        return None;
    }
    let table = usize::try_from(table).ok()?;
    let [version, header_size, record_size, records] = get::array(rom, table)?;
    if version < 0x20 || header_size < 4 || usize::from(records) > THERMAL_TABLE_MAX_RECORDS {
        return None;
    }
    let mut count = 0u8;
    let mut end = ThermalListEnd::Declared;
    while count < records {
        let record = table
            .checked_add(usize::from(header_size))
            .and_then(|first| first.checked_add(usize::from(record_size) * usize::from(count)));
        // Stock reads every record first and looks for the end id afterwards. A record after
        // the end id is never used, so stopping at the end id gives the same list.
        let Some([id, low, high]) = record.and_then(|at| get::array(rom, at)) else {
            end = ThermalListEnd::Truncated;
            break;
        };
        if id == END_ID {
            end = ThermalListEnd::EndId;
            break;
        }
        words[usize::from(count)] = u32::from(id) | u32::from(low) << 8 | u32::from(high) << 16;
        count += 1;
    }
    (count != 0).then_some(ThermalTable {
        version,
        count,
        declared: records,
        end,
    })
}

#[cfg(test)]
#[path = "thermal_vbios_table_tests.rs"]
mod tests;
