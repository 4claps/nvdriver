//! BIT discovery `_nv000892rm` and header checksum `_nv000890rm`.
use super::rom_validate::SafetyError;
use nv_rs_abi::NvStatus;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitLocation {
    pub status: NvStatus,
    pub offset: u32,
}
fn read<const N: usize>(data: &[u8], offset: usize) -> [u8; N] {
    // Original formatted reader zeros an entire scalar on an out-of-image read.
    data.get(offset..offset + N)
        .and_then(|s| s.try_into().ok())
        .unwrap_or([0; N])
}
/// Preserve original preexisting offset behavior, including offset0 as the
/// sentinel. Bounds failed scalar reads return0 exactly as the original reader.
/// Lengths below3 would underflow the original loop bound and are rejected.
pub fn locate(data: &[u8], existing: u32) -> Result<BitLocation, SafetyError> {
    if data.len() < 3 || data.len() > u32::MAX as usize {
        return Err(SafetyError::Bounds);
    }
    let mut offset = existing;
    if data.len() != 3 {
        for index in 0..data.len() - 3 {
            if u16::from_le_bytes(read(data, index)) == 0xb8ff
                && u32::from_le_bytes(read(data, index + 2)) == 0x00544942
            {
                offset = index as u32;
                let bytes = read::<1>(data, index + 8)[0] as usize;
                let checksum = (0..bytes).fold(0u8, |sum, n| {
                    sum.wrapping_add(read::<1>(data, index + n)[0])
                });
                if checksum != 0 {
                    offset = 0;
                }
            }
            if offset != 0 {
                break;
            }
        }
    }
    Ok(BitLocation {
        status: if offset != 0 {
            NvStatus::OK
        } else {
            NvStatus(0xffff)
        },
        offset,
    })
}

/// `_nv000891rm`: BIT B/i version cross-check before the DCB patch decision.
/// The caller supplies the actual current image offset and object+50 gate.
/// Initial formatted-read failure propagates; later record failures become
/// NV_ERR_GENERIC just as the original wrapper specifies.
pub fn check_versions(data: &[u8], offset: u32, read_disabled: bool) -> NvStatus {
    if read_disabled {
        return NvStatus(0x6d);
    }
    let offset = offset as usize;
    let Some(header) = data.get(offset..offset.saturating_add(12)) else {
        return NvStatus(0x37);
    };
    let header_bytes = header[8] as usize;
    let entry_bytes = header[9] as usize;
    let entries = header[10] as usize;
    if entry_bytes < 6 {
        return NvStatus(0x40);
    }
    let format_bytes = if entry_bytes < 8 { 6 } else { 8 };
    let mut bios = None;
    let mut info = None;
    for index in 0..entries {
        let position = offset
            .saturating_add(header_bytes)
            .saturating_add(entry_bytes * index);
        let Some(entry) = data.get(position..position.saturating_add(format_bytes)) else {
            return NvStatus(0xffff);
        };
        if entry[1] < 3 {
            let record_offset = if format_bytes == 6 {
                u16::from_le_bytes([entry[4], entry[5]]) as usize
            } else {
                u32::from_le_bytes(entry[4..8].try_into().unwrap()) as usize
            };
            let needed = match entry[0] {
                b'B' => 22,
                b'i' => 11,
                _ => 0,
            };
            if needed != 0 {
                let Some(record) = data.get(record_offset..record_offset.saturating_add(needed))
                else {
                    return NvStatus(0xffff);
                };
                let version = u32::from_le_bytes(record[..4].try_into().unwrap());
                if entry[0] == b'B' {
                    bios = Some(version);
                } else {
                    info = Some(version);
                }
            }
        }
        if let (Some(bios), Some(info)) = (bios, info) {
            return if (bios ^ info) & 0xffff0000 == 0 {
                NvStatus::OK
            } else {
                NvStatus(0xffff)
            };
        }
    }
    NvStatus(0xffff)
}

/// Exact `_nv000069rm` (`biosCalculateSizes`): computes `(packed_bytes, unpacked_bytes)`
/// for a VBIOS structure format string (`'b'`, `'s'`, `'w'`, `'d'`, optional decimal count).
pub fn bios_calc_sizes(fmt: &[u8]) -> (u32, u32) {
    let mut i = 0usize;
    let mut packed = 0u32;
    let mut unpacked = 0u32;
    while i < fmt.len() && fmt[i] != 0 {
        let mut count = 0u32;
        if fmt[i].is_ascii_digit() {
            while i < fmt.len() && fmt[i].is_ascii_digit() {
                count = count
                    .wrapping_mul(10)
                    .wrapping_add(u32::from(fmt[i] - b'0'));
                i += 1;
            }
            if count == 0 {
                count = 1;
            }
        } else {
            count = 1;
        }
        if i >= fmt.len() || fmt[i] == 0 {
            break;
        }
        let ch = fmt[i];
        i += 1;
        match ch {
            b'b' | b's' => {
                packed = packed.wrapping_add(count);
                unpacked = unpacked.wrapping_add(count.wrapping_mul(4));
            }
            b'w' => {
                packed = packed.wrapping_add(count.wrapping_mul(2));
                unpacked = unpacked.wrapping_add(count.wrapping_mul(4));
            }
            b'd' => {
                packed = packed.wrapping_add(count.wrapping_mul(4));
                unpacked = unpacked.wrapping_add(count.wrapping_mul(4));
            }
            _ => {}
        }
    }
    (packed, unpacked)
}

/// Exact `_nv000070rm` (`biosUnpackData`): unpacks VBIOS bytes into `u32` fields according to `fmt`.
/// Returns `Ok((unpacked_bytes, field_count))` on success or `Err(NvStatus(0xffff))` on unknown
/// format specifier or truncated input/output buffer.
pub fn bios_unpack_data(fmt: &[u8], src: &[u8], dst: &mut [u32]) -> Result<(u32, u32), NvStatus> {
    let mut fi = 0usize;
    let mut si = 0usize;
    let mut di = 0usize;
    while fi < fmt.len() && fmt[fi] != 0 {
        let mut count = 0u32;
        if fmt[fi].is_ascii_digit() {
            while fi < fmt.len() && fmt[fi].is_ascii_digit() {
                count = count
                    .wrapping_mul(10)
                    .wrapping_add(u32::from(fmt[fi] - b'0'));
                fi += 1;
            }
            if count == 0 {
                count = 1;
            }
        } else {
            count = 1;
        }
        if fi >= fmt.len() || fmt[fi] == 0 {
            return Err(NvStatus(0xffff));
        }
        let ch = fmt[fi];
        fi += 1;
        for _ in 0..count {
            if di >= dst.len() {
                return Err(NvStatus(0xffff));
            }
            let val = match ch {
                b'b' => {
                    let b = *src.get(si).ok_or(NvStatus(0xffff))?;
                    si += 1;
                    u32::from(b)
                }
                b's' => {
                    let b = *src.get(si).ok_or(NvStatus(0xffff))?;
                    si += 1;
                    (b as i8) as i32 as u32
                }
                b'w' => {
                    let s = src.get(si..si + 2).ok_or(NvStatus(0xffff))?;
                    si += 2;
                    u32::from(u16::from_le_bytes([s[0], s[1]]))
                }
                b'd' => {
                    let s = src.get(si..si + 4).ok_or(NvStatus(0xffff))?;
                    si += 4;
                    u32::from_le_bytes([s[0], s[1], s[2], s[3]])
                }
                _ => return Err(NvStatus(0xffff)),
            };
            dst[di] = val;
            di += 1;
        }
    }
    Ok(((di as u32).wrapping_mul(4), di as u32))
}

/// Standard VBIOS BIT token identifiers parsed by `_nv037435rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BitTokenId {
    /// `0x42` (`'B'`): BIOSDATA (version, OEM version, checksum, build date).
    BiosData = 0x42,
    /// `0x43` (`'C'`): CLOCK pointers (PLL info, VBE mode, clock tables).
    Clock = 0x43,
    /// `0x44` (`'D'`): DFP / Panel pointers.
    Dfp = 0x44,
    /// `0x49` (`'I'`): INIT scripts / devinit pointers.
    Init = 0x49,
    /// `0x4d` (`'M'`): MEMORY pointers (FB strap, memory info/training tables).
    Memory = 0x4d,
    /// `0x50` (`'P'`): PERF pointers (P-state, voltage, power, thermal tables).
    Perf = 0x50,
    /// `0x55` (`'U'`): DISPLAY / TMDS / DP info pointers.
    Display = 0x55,
    /// `0x56` (`'V'`): VIRTUAL_PSTATES / VField pointers.
    Virtual = 0x56,
    /// `0x69` (`'i'`): INTERNAL_USE (board ID, SKU, chip ID, feature flags).
    InternalUse = 0x69,
    /// `0x6d` (`'m'`): MXM_DATA pointers.
    MxmData = 0x6d,
    /// `0x70` (`'p'`): FALCON_DATA (PMU / Devinit / SEC2 ucode lookup table).
    FalconData = 0x70,
}

impl BitTokenId {
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x42 => Some(Self::BiosData),
            0x43 => Some(Self::Clock),
            0x44 => Some(Self::Dfp),
            0x49 => Some(Self::Init),
            0x4d => Some(Self::Memory),
            0x50 => Some(Self::Perf),
            0x55 => Some(Self::Display),
            0x56 => Some(Self::Virtual),
            0x69 => Some(Self::InternalUse),
            0x6d => Some(Self::MxmData),
            0x70 => Some(Self::FalconData),
            _ => None,
        }
    }
}

/// Decoded BIT header (`"1w1d1w4b"`, 12 bytes) matching `_nv037435rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitHeader {
    pub id: u16,
    pub signature: u32,
    pub bcd_version: u16,
    pub header_size: u8,
    pub token_size: u8,
    pub token_entries: u8,
    pub checksum: u8,
}

/// Decoded BIT token directory entry (`"2b2w"` or `"2b1w1d"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitTokenEntry {
    pub id: u8,
    pub data_version: u8,
    pub data_size: u16,
    pub data_ptr: u32,
}

/// Decoded BIT `'B'` (`0x42`) BIOSDATA record, data version 0, 1 or 2
/// (`reports/bit-biosdata-token-rea/versions.md`). The first five fields are at the same
/// place in both layouts; the frame count moves, and the board id and date exist in the
/// version 0/1 layout only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitBiosData {
    /// The token's data version.
    pub data_version: u8,
    pub bios_version: u32,
    pub oem_version: u8,
    pub bios_checksum: u8,
    pub int15_callbacks_post: u16,
    pub int15_callbacks_system: u16,
    /// Bytes 12-13 in version 0/1, bytes 10-11 in version 2.
    pub frame_count: u16,
    /// Bytes 10-11, version 0/1 only.
    pub board_id: Option<u16>,
    /// Bytes 14-21, version 0/1 only.
    pub build_date: Option<[u8; 8]>,
}

/// Decoded BIT `'P'` (`0x50`) PERF / THERM / POWER table pointers (v1/v2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitPerfPtrs {
    pub perf_table_ptr: u32,
    pub memory_clock_table_ptr: u32,
    pub voltage_table_ptr: u32,
    pub thermal_table_ptr: u32,
    /// Version 2 data dword 10 (token offset `0x28`): stock's object word `+0x3fc`, read by
    /// `_nv060083rm` for the power sensor table parser `_nv000252rm`. 0 in version 1.
    pub power_sensors_ptr: u32,
    /// Version 2 data dword 11 (token offset `0x2c`): stock's object word `+0x400`, read by
    /// `_nv060081rm` for the Pmgr (GPU+`0x22e8`) table parser `_nv000255rm`. 0 in version 1.
    pub power_capping_ptr: u32,
}

/// Decoded BIT `'C'` (`0x43`) CLOCK token. The layout depends on the data version
/// (`reports/bit-clock-token-rea/versions.md`). Field names are those of NVIDIA's public
/// BIOS Information Table document; which fields exist, and where, is what stock 580.178.04
/// (`_nv037435rm`) reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitClockPtrs {
    /// Data version 1, 14 or 16 bytes: two dwords, then 16-bit fields. Used up to Maxwell.
    V1 {
        /// Bytes 0-3.
        pll_register_table_ptr: u32,
        /// Bytes 4-7.
        clock_script_ptr: u32,
        /// Bytes 8-9.
        pll_info_ptr: u16,
        /// Bytes 14-15, in a 16-byte token.
        fifo_table_ptr: Option<u16>,
    },
    /// Data version 2, 24 bytes or more, all fields 32 bits wide.
    V2 {
        pll_info_ptr: u32,
        vbe_mode_pclk_ptr: u32,
        clocks_table_ptr: u32,
        clock_programming_ptr: u32,
    },
}

impl BitClockPtrs {
    /// The PLL information table pointer of either version. Stock stores version 1 bytes 8-9 and
    /// version 2 bytes 0-3 in the same VBIOS object word (`+0x36c`).
    pub const fn pll_info_ptr(&self) -> u32 {
        match *self {
            Self::V1 { pll_info_ptr, .. } => pll_info_ptr as u32,
            Self::V2 { pll_info_ptr, .. } => pll_info_ptr,
        }
    }
}

/// Decoded BIT `'M'` (`0x4d`) MEMORY token, data version 2.
///
/// The fields are the ones stock 580.178.04 (`_nv037435rm`) reads and keeps
/// (`reports/bit-memory-display-tokens-rea/tokens.md`). The first three names are those of
/// NVIDIA's public BIOS Information Table document; the others are positional, because that
/// document calls bytes 5 to 12 reserved while stock keeps them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitMemoryPtrs {
    /// Byte 0 (public name: memory strap data count).
    pub strap_data_count: u8,
    /// Bytes 1-2 (public name: memory strap translation table pointer).
    pub strap_xlat_table_ptr: u16,
    /// Bytes 3-4 (public name: memory information table pointer).
    pub mem_info_table_ptr: u16,
    /// Bytes 5-8.
    pub dword5: u32,
    /// Bytes 9-12.
    pub dword9: u32,
    /// The field at byte 13: absent in a token of 13 or 14 bytes, 16 bits wide in a token of
    /// 15 to 28 bytes, 32 bits wide in a token of 29 bytes or more.
    pub field13: Option<u32>,
    /// Bytes 25-28, in a token of 29 bytes or more.
    pub dword25: Option<u32>,
}

/// Decoded BIT `'U'` (`0x55`) DISPLAY token, as NVIDIA's public BIOS Information Table
/// document describes it. Stock's BIT parser `_nv037435rm` has no case for this token, so
/// this layout is public-document evidence and not a stock derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitDisplayPtrs {
    /// Bytes 0-1: display scripting table pointer.
    pub display_scripting_table_ptr: u16,
    /// Byte 2: display control flags.
    pub display_control_flags: u8,
    /// Bytes 3-4: SLI table header pointer, in a token of 5 bytes or more.
    pub sli_table_header_ptr: Option<u16>,
}

/// Parses the 12-byte BIT header at `offset` (`_nv037435rm`).
pub fn parse_bit_header(data: &[u8], offset: u32) -> Result<BitHeader, NvStatus> {
    let off = offset as usize;
    let hdr = data
        .get(off..off.saturating_add(12))
        .ok_or(NvStatus(0x37))?;
    let id = u16::from_le_bytes([hdr[0], hdr[1]]);
    let signature = u32::from_le_bytes([hdr[2], hdr[3], hdr[4], hdr[5]]);
    if id != 0xb8ff || signature != 0x0054_4942 {
        return Err(NvStatus(0x40));
    }
    if hdr[9] < 6 {
        return Err(NvStatus(0x40));
    }
    Ok(BitHeader {
        id,
        signature,
        bcd_version: u16::from_le_bytes([hdr[6], hdr[7]]),
        header_size: hdr[8],
        token_size: hdr[9],
        token_entries: hdr[10],
        checksum: hdr[11],
    })
}

/// Reads the `index`-th BIT token entry (`"2b2w"` when `token_size < 8`, `"2b1w1d"` otherwise).
pub fn read_bit_token(
    data: &[u8],
    bit_offset: u32,
    hdr: &BitHeader,
    index: usize,
) -> Result<BitTokenEntry, NvStatus> {
    if index >= hdr.token_entries as usize {
        return Err(NvStatus(0x37));
    }
    let pos = (bit_offset as usize)
        .saturating_add(hdr.header_size as usize)
        .saturating_add((hdr.token_size as usize).saturating_mul(index));
    let wide = hdr.token_size >= 8;
    let need = if wide { 8 } else { 6 };
    let entry = data
        .get(pos..pos.saturating_add(need))
        .ok_or(NvStatus(0x37))?;
    let data_ptr = if wide {
        u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]])
    } else {
        u32::from(u16::from_le_bytes([entry[4], entry[5]]))
    };
    Ok(BitTokenEntry {
        id: entry[0],
        data_version: entry[1],
        data_size: u16::from_le_bytes([entry[2], entry[3]]),
        data_ptr,
    })
}

/// Finds the first BIT token with `token_id` in the BIT directory at `bit_offset`.
pub fn find_bit_token(
    data: &[u8],
    bit_offset: u32,
    token_id: BitTokenId,
) -> Result<Option<BitTokenEntry>, NvStatus> {
    let hdr = parse_bit_header(data, bit_offset)?;
    for idx in 0..hdr.token_entries as usize {
        let tok = read_bit_token(data, bit_offset, &hdr, idx)?;
        if tok.id == token_id as u8 {
            return Ok(Some(tok));
        }
    }
    Ok(None)
}

/// Decodes a BIT `'B'` (`0x42`) BIOSDATA record at `tok.data_ptr`.
pub fn parse_bit_bios_data(data: &[u8], tok: &BitTokenEntry) -> Result<BitBiosData, NvStatus> {
    if tok.id != BitTokenId::BiosData as u8 {
        return Err(NvStatus(0x40));
    }
    // Stock reads version 0 and 1 as `1d2b4w8b` (22 bytes) and version 2 as
    // `1d2b3w1d4b...` (21 bytes or more, by the token size). A shorter token, which stock's
    // reader would refuse or read past, is refused here.
    let (v1, min_size) = match tok.data_version {
        0 | 1 => (true, 22),
        2 => (false, 21),
        _ => return Err(NvStatus(0x56)),
    };
    if usize::from(tok.data_size) < min_size {
        return Err(NvStatus(0x56));
    }
    let off = tok.data_ptr as usize;
    let rec = data
        .get(off..off.saturating_add(usize::from(tok.data_size)))
        .ok_or(NvStatus(0x37))?;
    let word = |pos: usize| crate::le::idx::u16(rec, pos);
    Ok(BitBiosData {
        data_version: tok.data_version,
        bios_version: crate::le::idx::u32(rec, 0),
        oem_version: rec[4],
        bios_checksum: rec[5],
        int15_callbacks_post: word(6),
        int15_callbacks_system: word(8),
        frame_count: if v1 { word(12) } else { word(10) },
        board_id: v1.then(|| word(10)),
        build_date: if v1 {
            crate::le::get::array(rec, 14)
        } else {
            None
        },
    })
}

/// Decodes BIT `'P'` (`0x50`) PERF/THERM/POWER table pointers (`_nv037435rm`).
///
/// The voltage and thermal pointers change places between the two data versions. Stock
/// 580.178.04 stores version 1 dword 3 and version 2 dword 4 in one object word (`+0x3b0`),
/// and version 1 dword 4 and version 2 dword 3 in another (`+0x3b8`)
/// (`reports/bit-perf-token-rea/voltage-thermal-pointers.md`). On a real version 2 ROM
/// (GTX 750 Ti) dword 3 points at the voltage table and dword 4 at the thermal table.
///
/// Stock copies version 2 dwords 10 and 11 together into `+0x3fc`/`+0x400` and loads no
/// dword 9 (`reports/bit-perf-token-rea/power-pointers.md`), so the two power pointers are
/// dwords 10 and 11. A pointer whose dword lies past the end of the token reads as 0.
pub fn parse_bit_perf_ptrs(data: &[u8], tok: &BitTokenEntry) -> Result<BitPerfPtrs, NvStatus> {
    if tok.id != BitTokenId::Perf as u8 {
        return Err(NvStatus(0x40));
    }
    let off = tok.data_ptr as usize;
    let sz = tok.data_size as usize;
    let rec = data
        .get(off..off.saturating_add(sz))
        .ok_or(NvStatus(0x37))?;
    let rd_u32 = |pos: usize| -> u32 {
        rec.get(pos..pos + 4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            .unwrap_or(0)
    };
    if tok.data_version >= 2 {
        Ok(BitPerfPtrs {
            perf_table_ptr: rd_u32(0),
            memory_clock_table_ptr: rd_u32(4),
            voltage_table_ptr: rd_u32(12),
            thermal_table_ptr: rd_u32(16),
            power_sensors_ptr: rd_u32(40),
            power_capping_ptr: rd_u32(44),
        })
    } else {
        Ok(BitPerfPtrs {
            perf_table_ptr: rd_u32(0),
            memory_clock_table_ptr: rd_u32(4),
            voltage_table_ptr: rd_u32(16),
            thermal_table_ptr: rd_u32(12),
            power_sensors_ptr: 0,
            power_capping_ptr: 0,
        })
    }
}

/// Decodes a BIT `'C'` (`0x43`) CLOCK token of data version 1 or 2.
///
/// Stock reads version 1 as `2d3w` (14 bytes) or `2d4w` (16 bytes or more), and version 2 as
/// six to twelve dwords by the token size, refusing a version 2 token of fewer than 24 bytes.
///
/// Errors: `0x40` for another token, `0x37` when the token is not inside `data`, `0x56` for
/// another data version, a version 1 token of fewer than 14 bytes (this function's own bound:
/// stock's rule for it is not derived) and a version 2 token of fewer than 24 bytes.
pub fn parse_bit_clock_ptrs(data: &[u8], tok: &BitTokenEntry) -> Result<BitClockPtrs, NvStatus> {
    let [d0, d4, d8, d12] = bit_four_ptrs(data, tok, BitTokenId::Clock)?;
    match (tok.data_version, tok.data_size) {
        (1, 14..) => Ok(BitClockPtrs::V1 {
            pll_register_table_ptr: d0,
            clock_script_ptr: d4,
            pll_info_ptr: d8 as u16,
            fifo_table_ptr: (tok.data_size >= 16).then_some((d12 >> 16) as u16),
        }),
        (2, 24..) => Ok(BitClockPtrs::V2 {
            pll_info_ptr: d0,
            vbe_mode_pclk_ptr: d4,
            clocks_table_ptr: d8,
            clock_programming_ptr: d12,
        }),
        _ => Err(NvStatus(0x56)),
    }
}

fn bit_four_ptrs(data: &[u8], tok: &BitTokenEntry, id: BitTokenId) -> Result<[u32; 4], NvStatus> {
    let rec = bit_token_data(data, tok, id)?;
    let rd_u32 = |pos: usize| -> u32 {
        rec.get(pos..pos + 4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            .unwrap_or(0)
    };
    Ok([rd_u32(0), rd_u32(4), rd_u32(8), rd_u32(12)])
}

/// The data bytes of `tok`, when the token has the expected id and lies inside `data`.
fn bit_token_data<'a>(
    data: &'a [u8],
    tok: &BitTokenEntry,
    id: BitTokenId,
) -> Result<&'a [u8], NvStatus> {
    if tok.id != id as u8 {
        return Err(NvStatus(0x40));
    }
    let off = tok.data_ptr as usize;
    data.get(off..off.saturating_add(tok.data_size as usize))
        .ok_or(NvStatus(0x37))
}

/// Decodes a BIT `'M'` (`0x4d`) MEMORY token of data version 2.
///
/// Stock reads one of three formats, chosen by the token size: 13 or 14 bytes (a byte, two
/// words, two dwords), 15 to 28 bytes (the same and one word), 29 bytes or more (a byte, two
/// words, six dwords, of which it keeps the first three and the last).
///
/// Errors: `0x40` for another token, `0x37` when the token is not inside `data`, `0x56` for a
/// data version other than 2 (versions 1 and 3 have other layouts and are not decoded here)
/// and for a version 2 token of fewer than 13 bytes, which stock does not read either.
pub fn parse_bit_memory_ptrs(data: &[u8], tok: &BitTokenEntry) -> Result<BitMemoryPtrs, NvStatus> {
    let rec = bit_token_data(data, tok, BitTokenId::Memory)?;
    if tok.data_version != 2 || rec.len() < 13 {
        return Err(NvStatus(0x56));
    }
    let word = |pos: usize| crate::le::idx::u16(rec, pos);
    let dword = |pos: usize| crate::le::idx::u32(rec, pos);
    let (field13, dword25) = if rec.len() >= 29 {
        (Some(dword(13)), Some(dword(25)))
    } else if rec.len() >= 15 {
        (Some(u32::from(word(13))), None)
    } else {
        (None, None)
    };
    Ok(BitMemoryPtrs {
        strap_data_count: rec[0],
        strap_xlat_table_ptr: word(1),
        mem_info_table_ptr: word(3),
        dword5: dword(5),
        dword9: dword(9),
        field13,
        dword25,
    })
}

/// Decodes a BIT `'U'` (`0x55`) DISPLAY token of data version 1 by the public layout (see
/// [`BitDisplayPtrs`]).
///
/// Errors: `0x40` for another token, `0x37` when the token is not inside `data`, `0x56` for
/// another data version or a token of fewer than 3 bytes.
pub fn parse_bit_display_ptrs(
    data: &[u8],
    tok: &BitTokenEntry,
) -> Result<BitDisplayPtrs, NvStatus> {
    let rec = bit_token_data(data, tok, BitTokenId::Display)?;
    if tok.data_version != 1 || rec.len() < 3 {
        return Err(NvStatus(0x56));
    }
    Ok(BitDisplayPtrs {
        display_scripting_table_ptr: crate::le::idx::u16(rec, 0),
        display_control_flags: rec[2],
        sli_table_header_ptr: (rec.len() >= 5).then(|| crate::le::idx::u16(rec, 3)),
    })
}

/// Computes `offset + header_size + entry_size * entry_count` when all arithmetic
/// is overflow-free and the resulting exclusive end fits within `rom_len`.
#[inline]
fn table_extent_end(
    rom_len: usize,
    offset: usize,
    header_size: usize,
    entry_size: usize,
    entry_count: usize,
) -> Option<usize> {
    let entries_bytes = entry_size.checked_mul(entry_count)?;
    let total_bytes = header_size.checked_add(entries_bytes)?;
    let end = offset.checked_add(total_bytes)?;
    (end <= rom_len).then_some(end)
}

/// Returns `true` iff a VBIOS table at `offset` (`header_size` bytes followed by
/// `entry_count` entries of `entry_size` bytes) fits inside `rom_len` without overflow.
#[inline]
pub fn table_extent_fits(
    rom_len: usize,
    offset: usize,
    header_size: usize,
    entry_size: usize,
    entry_count: usize,
) -> bool {
    table_extent_end(rom_len, offset, header_size, entry_size, entry_count).is_some()
}

/// Returns `&rom[offset..end]` iff the full VBIOS table fits inside `rom` without overflow.
#[inline]
pub fn table_slice(
    rom: &[u8],
    offset: usize,
    header_size: usize,
    entry_size: usize,
    entry_count: usize,
) -> Option<&[u8]> {
    let end = table_extent_end(rom.len(), offset, header_size, entry_size, entry_count)?;
    rom.get(offset..end)
}

/// Validates that the full VBIOS table fits inside `rom_len` and `index < entry_count`,
/// returning the byte offset `offset + header_size + index * entry_size` of entry `index`.
#[inline]
pub fn table_entry_offset(
    rom_len: usize,
    offset: usize,
    header_size: usize,
    entry_size: usize,
    entry_count: usize,
    index: usize,
) -> Option<usize> {
    if index >= entry_count {
        return None;
    }
    table_extent_end(rom_len, offset, header_size, entry_size, entry_count)?;
    offset
        .checked_add(header_size)?
        .checked_add(entry_size.checked_mul(index)?)
}

/// Returns `true` iff `rom` contains a structurally valid, checksum-verified BIT header
/// at `offset`.
///
/// Requires:
/// - signature `0xff, 0xb8, b'B', b'I', b'T', 0x00`;
/// - `header_size >= 12` and `token_size >= 6`;
/// - the entire header plus token directory (`header_size + token_size * token_entries`)
///   fits inside `rom` without overflow;
/// - the 8-bit wrapping sum of `rom[offset..offset + header_size]` equals `0`.
pub fn is_valid_bit_header_at(rom: &[u8], offset: usize) -> bool {
    let Some(end12) = offset.checked_add(12) else {
        return false;
    };
    let Some(hdr) = rom.get(offset..end12) else {
        return false;
    };
    if crate::le::idx::u16(hdr, 0) != 0xb8ff || crate::le::idx::u32(hdr, 2) != 0x0054_4942 {
        return false;
    }
    let header_size = usize::from(hdr[8]);
    let token_size = usize::from(hdr[9]);
    let token_entries = usize::from(hdr[10]);
    if header_size < 12 || token_size < 6 {
        return false;
    }
    let Some(table) = table_slice(rom, offset, header_size, token_size, token_entries) else {
        return false;
    };
    let Some(full_hdr) = table.get(..header_size) else {
        return false;
    };
    let mut sum = 0u8;
    for &b in full_hdr {
        sum = sum.wrapping_add(b);
    }
    sum == 0
}

/// Scans `rom` (including offsets beyond 4 KiB) for the first offset satisfying
/// [`is_valid_bit_header_at`], continuing past malformed or bad-checksum decoy headers.
pub fn locate_validated(rom: &[u8]) -> Option<usize> {
    if rom.len() < 12 {
        return None;
    }
    let last = rom.len() - 12;
    let mut offset = 0usize;
    while offset <= last {
        if rom[offset] == 0xff && is_valid_bit_header_at(rom, offset) {
            return Some(offset);
        }
        offset += 1;
    }
    None
}

/// Reads one 32-bit word from PROM at `offset`, enforcing 4-byte alignment and rejecting
/// `Err` as `None` (never substituting a silent `0`).
///
/// Intentionally does **not** filter out `0xffff_ffff` or `0xbad?_????` words: erased SPI
/// NOR flash and unused VBIOS ROM padding legitimately contain `0xffff_ffff`, and arbitrary
/// ROM payload bytes can match any 32-bit pattern. Bus or transport failures must be
/// surfaced via `Err` by `read_word`, and corrupt ROM images are rejected by higher-level
/// structure/checksum validation (such as [`is_valid_bit_header_at`]).
#[inline]
pub fn prom_read32_checked<E, F: FnMut(u32) -> Result<u32, E>>(
    read_word: &mut F,
    offset: u32,
) -> Option<u32> {
    if (offset & 3) != 0 {
        return None;
    }
    read_word(offset).ok()
}
#[cfg(test)]
mod tests {
    use super::*;
    struct Case {
        spec: [u32; 6],
        status: u32,
        offset: u32,
    }
    include!("rom_bit_vectors.rs");
    struct VersionCase {
        spec: [u32; 13],
        status: u32,
    }
    include!("rom_bit_version_vectors.rs");
    #[test]
    fn original_scan_checksum_and_existing_offset_match() {
        for (index, case) in BIT_CASES.iter().enumerate() {
            let [size, pos, good, length, existing, second] = case.spec;
            let mut data = [0x11u8; 512];
            for (position, valid) in [(pos, good), (second, 1)] {
                if position == u32::MAX {
                    continue;
                }
                let p = position as usize;
                data[p..p + 6].copy_from_slice(&[0xff, 0xb8, 0x42, 0x49, 0x54, 0]);
                data[p + 8] = length as u8;
                if length >= 7 {
                    data[p + 6] = 0;
                    let sum = data[p..p + length as usize]
                        .iter()
                        .fold(0u8, |sum, b| sum.wrapping_add(*b));
                    data[p + 6] = 0u8.wrapping_sub(sum).wrapping_add(u8::from(valid == 0));
                }
            }
            let actual = locate(&data[..size as usize], existing).unwrap();
            assert_eq!(
                actual,
                BitLocation {
                    status: NvStatus(case.status),
                    offset: case.offset
                },
                "case {index} {:?}",
                case.spec
            );
        }
    }
    #[test]
    fn original_underflow_lengths_are_explicitly_rejected() {
        for bytes in 0..3 {
            assert_eq!(locate(&[0; 3][..bytes], 1), Err(SafetyError::Bounds));
        }
    }
    #[test]
    fn original_b_and_i_gate_statuses_match() {
        for (index, case) in VERSION_CASES.iter().enumerate() {
            let [declared, table, header_bytes, entry_bytes, count, order, bversion, iversion, btoken, itoken, boff, ioff, disabled] =
                case.spec;
            let mut data = [0u8; 1024];
            let table = table as usize;
            data[table + 8..table + 11].copy_from_slice(&[
                header_bytes as u8,
                entry_bytes as u8,
                count as u8,
            ]);
            let ids = match order {
                0 => *b"BiB",
                1 => *b"iBi",
                2 => *b"xyB",
                3 => [b'B'; 3],
                _ => *b"BiB",
            };
            for (entry, id) in ids.iter().copied().enumerate().take(count as usize) {
                let position = table + header_bytes as usize + entry_bytes as usize * entry;
                let version = if id == b'B' { btoken } else { itoken };
                let pointer = if id == b'B' { boff } else { ioff };
                data[position..position + 4].copy_from_slice(&[
                    id,
                    version as u8,
                    if id == b'B' { 22 } else { 11 },
                    0,
                ]);
                if entry_bytes < 8 {
                    data[position + 4..position + 6]
                        .copy_from_slice(&(pointer as u16).to_le_bytes());
                } else {
                    data[position + 4..position + 8].copy_from_slice(&pointer.to_le_bytes());
                }
            }
            if boff as usize + 22 <= data.len() {
                data[boff as usize..boff as usize + 4].copy_from_slice(&bversion.to_le_bytes());
            }
            if ioff as usize + 11 <= data.len() {
                data[ioff as usize..ioff as usize + 4].copy_from_slice(&iversion.to_le_bytes());
            }
            assert_eq!(
                check_versions(&data[..declared as usize], table as u32, disabled != 0).0,
                case.status,
                "case {index} {:?}",
                case.spec
            );
        }
    }

    #[test]
    fn bios_calc_sizes_and_unpack_match_nv000069rm_and_nv000070rm() {
        assert_eq!(bios_calc_sizes(b"1w1d1w4b"), (12, 28));
        assert_eq!(bios_calc_sizes(b"2b2w"), (6, 16));
        assert_eq!(bios_calc_sizes(b"2b1w1d"), (8, 16));
        assert_eq!(bios_calc_sizes(b"4b1w"), (6, 20));
        assert_eq!(bios_calc_sizes(b"1d1w"), (6, 8));
        assert_eq!(bios_calc_sizes(b"2s"), (2, 8));

        let raw = [0x80u8, 0x7f, 0x34, 0x12, 0x78, 0x56, 0x34, 0x12];
        let mut out = [0u32; 4];
        let (bytes, count) = bios_unpack_data(b"1s1b1w1d", &raw, &mut out).unwrap();
        assert_eq!((bytes, count), (16, 4));
        assert_eq!(out, [0xffff_ff80, 0x7f, 0x1234, 0x1234_5678]);
        assert_eq!(
            bios_unpack_data(b"1q", &raw, &mut out),
            Err(NvStatus(0xffff))
        );
    }

    #[test]
    fn bit_tokens_and_table_ptrs_decode_cleanly() {
        let mut rom = [0u8; 512];
        // BIT header at 0x20: 12B header, 6B token entries, 5 entries
        rom[0x20..0x2c].copy_from_slice(&[
            0xff, 0xb8, b'B', b'I', b'T', 0x00, 0x00, 0x01, 12, 6, 5, 0x00,
        ]);
        // Tokens: 'B' (0x42), 'C' (0x43), 'M' (0x4d), 'P' (0x50), 'U' (0x55)
        let tokens: [(u8, u8, u16, u16); 5] = [
            (0x42, 1, 22, 0x80),
            (0x43, 2, 28, 0xa0),
            (0x4d, 2, 16, 0xc0),
            (0x50, 2, 48, 0xe0),
            (0x55, 1, 8, 0x120),
        ];
        for (i, (id, ver, sz, ptr)) in tokens.iter().enumerate() {
            let p = 0x2c + i * 6;
            rom[p] = *id;
            rom[p + 1] = *ver;
            rom[p + 2..p + 4].copy_from_slice(&sz.to_le_bytes());
            rom[p + 4..p + 6].copy_from_slice(&ptr.to_le_bytes());
        }
        // 'B' BIOSDATA at 0x80
        rom[0x80..0x84].copy_from_slice(&0x8800_1234u32.to_le_bytes());
        rom[0x84] = 0x02;
        rom[0x8a..0x8c].copy_from_slice(&0x0503u16.to_le_bytes());
        rom[0x8e..0x96].copy_from_slice(b"04/12/18");
        // 'C' CLOCK at 0xa0
        rom[0xa0..0xa4].copy_from_slice(&0x1000u32.to_le_bytes());
        rom[0xa8..0xac].copy_from_slice(&0x2000u32.to_le_bytes());
        // 'M' MEMORY at 0xc0
        rom[0xc3..0xc5].copy_from_slice(&0x3000u16.to_le_bytes());
        // 'P' PERF v2 at 0xe0
        rom[0xe0..0xe4].copy_from_slice(&0x4000u32.to_le_bytes());
        rom[0xf0..0xf4].copy_from_slice(&0x5000u32.to_le_bytes());
        rom[0x108..0x10c].copy_from_slice(&0x6000u32.to_le_bytes());
        rom[0x10c..0x110].copy_from_slice(&0x6800u32.to_le_bytes());
        // 'U' DISPLAY at 0x120
        rom[0x120..0x122].copy_from_slice(&0x7000u16.to_le_bytes());

        let tok_b = find_bit_token(&rom, 0x20, BitTokenId::BiosData)
            .unwrap()
            .unwrap();
        let b = parse_bit_bios_data(&rom, &tok_b).unwrap();
        assert_eq!(b.bios_version, 0x8800_1234);
        assert_eq!(b.board_id, Some(0x0503));
        assert_eq!(b.build_date, Some(*b"04/12/18"));

        let tok_c = find_bit_token(&rom, 0x20, BitTokenId::Clock)
            .unwrap()
            .unwrap();
        let c = parse_bit_clock_ptrs(&rom, &tok_c).unwrap();
        assert!(matches!(
            c,
            BitClockPtrs::V2 {
                pll_info_ptr: 0x1000,
                clocks_table_ptr: 0x2000,
                ..
            }
        ));

        let tok_m = find_bit_token(&rom, 0x20, BitTokenId::Memory)
            .unwrap()
            .unwrap();
        assert_eq!(
            parse_bit_memory_ptrs(&rom, &tok_m)
                .unwrap()
                .mem_info_table_ptr,
            0x3000
        );

        let tok_p = find_bit_token(&rom, 0x20, BitTokenId::Perf)
            .unwrap()
            .unwrap();
        let p = parse_bit_perf_ptrs(&rom, &tok_p).unwrap();
        assert_eq!(p.perf_table_ptr, 0x4000);
        assert_eq!(p.thermal_table_ptr, 0x5000);
        assert_eq!(p.power_sensors_ptr, 0x6000);
        assert_eq!(p.power_capping_ptr, 0x6800);

        let tok_u = find_bit_token(&rom, 0x20, BitTokenId::Display)
            .unwrap()
            .unwrap();
        assert_eq!(
            parse_bit_display_ptrs(&rom, &tok_u)
                .unwrap()
                .display_scripting_table_ptr,
            0x7000
        );
    }

    fn token(id: BitTokenId, version: u8, size: u16) -> BitTokenEntry {
        BitTokenEntry {
            id: id as u8,
            data_version: version,
            data_size: size,
            data_ptr: 0,
        }
    }

    /// The 'M' and 'U' tokens of two real ROMs. The 17- and 3-byte tokens are those of an
    /// EVGA GTX 750 Ti (GM107, VBIOS `82.07.32.00.50`, image SHA-256 `6c967247...e1733`, token
    /// data at `0x2b0` and `0x343`). The 29- and 5-byte tokens are read from the TU106 fixture
    /// through its own BIT header.
    #[test]
    fn memory_and_display_tokens_of_real_roms() {
        let gm107_m = [
            0x10, 0xf3, 0x4e, 0xa9, 0x4f, 0x99, 0x8d, 0x00, 0x00, 0x18, 0x8e, 0x00, 0x00, 0x5e,
            0x52, 0x00, 0x00,
        ];
        assert_eq!(
            parse_bit_memory_ptrs(&gm107_m, &token(BitTokenId::Memory, 2, 17)),
            Ok(BitMemoryPtrs {
                strap_data_count: 0x10,
                strap_xlat_table_ptr: 0x4ef3,
                mem_info_table_ptr: 0x4fa9,
                dword5: 0x8d99,
                dword9: 0x8e18,
                field13: Some(0x525e),
                dword25: None,
            })
        );
        assert_eq!(
            parse_bit_display_ptrs(&[0x9f, 0x50, 0x00], &token(BitTokenId::Display, 1, 3)),
            Ok(BitDisplayPtrs {
                display_scripting_table_ptr: 0x509f,
                display_control_flags: 0,
                sli_table_header_ptr: None,
            })
        );

        const TU106: &[u8] = include_bytes!("../../tests/fixtures/tu106-aorus-2060s.rom");
        let bit = 0x1b0; // the fixture's BIT header
        parse_bit_header(TU106, bit).unwrap();
        let m = find_bit_token(TU106, bit, BitTokenId::Memory)
            .unwrap()
            .unwrap();
        assert_eq!((m.data_version, m.data_size), (2, 29));
        assert_eq!(
            parse_bit_memory_ptrs(TU106, &m),
            Ok(BitMemoryPtrs {
                strap_data_count: 0x0a,
                strap_xlat_table_ptr: 0x4af4,
                mem_info_table_ptr: 0x4bca,
                dword5: 0xedb2,
                dword9: 0xee07,
                field13: Some(0x50b7),
                dword25: Some(0x0001_ebec),
            })
        );
        let u = find_bit_token(TU106, bit, BitTokenId::Display)
            .unwrap()
            .unwrap();
        assert_eq!((u.data_version, u.data_size), (1, 5));
        assert_eq!(
            parse_bit_display_ptrs(TU106, &u),
            Ok(BitDisplayPtrs {
                display_scripting_table_ptr: 0x4e8f,
                display_control_flags: 0,
                sli_table_header_ptr: Some(0),
            })
        );
    }

    /// Invented values. The token size selects what a version 2 'M' token holds at byte 13,
    /// and other versions and short tokens are refused instead of being read as something else.
    #[test]
    fn memory_and_display_token_sizes_and_versions() {
        let mut data = [0u8; 32];
        for (index, byte) in data.iter_mut().enumerate() {
            *byte = 0x40 + index as u8;
        }
        let m = |size| parse_bit_memory_ptrs(&data, &token(BitTokenId::Memory, 2, size));
        for size in [13, 14] {
            let p = m(size).unwrap();
            assert_eq!(
                (
                    p.strap_data_count,
                    p.strap_xlat_table_ptr,
                    p.mem_info_table_ptr
                ),
                (0x40, 0x4241, 0x4443)
            );
            assert_eq!(
                (p.dword5, p.dword9, p.field13, p.dword25),
                (0x4847_4645, 0x4c4b_4a49, None, None)
            );
        }
        for size in [15, 17, 21, 28] {
            assert_eq!(
                (m(size).unwrap().field13, m(size).unwrap().dword25),
                (Some(0x4e4d), None)
            );
        }
        for size in [29, 32] {
            let p = m(size).unwrap();
            assert_eq!(
                (p.field13, p.dword25),
                (Some(0x504f_4e4d), Some(0x5c5b_5a59))
            );
        }
        assert_eq!(m(12), Err(NvStatus(0x56)));
        assert_eq!(m(0), Err(NvStatus(0x56)));
        assert_eq!(m(33), Err(NvStatus(0x37)));
        for version in [0, 1, 3] {
            assert_eq!(
                parse_bit_memory_ptrs(&data, &token(BitTokenId::Memory, version, 17)),
                Err(NvStatus(0x56))
            );
        }
        assert_eq!(
            parse_bit_memory_ptrs(&data, &token(BitTokenId::Display, 2, 17)),
            Err(NvStatus(0x40))
        );

        let u = |version, size| {
            parse_bit_display_ptrs(&data, &token(BitTokenId::Display, version, size))
        };
        assert_eq!(
            u(1, 3),
            Ok(BitDisplayPtrs {
                display_scripting_table_ptr: 0x4140,
                display_control_flags: 0x42,
                sli_table_header_ptr: None,
            })
        );
        assert_eq!(u(1, 4).unwrap().sli_table_header_ptr, None);
        assert_eq!(u(1, 5).unwrap().sli_table_header_ptr, Some(0x4443));
        assert_eq!(u(1, 2), Err(NvStatus(0x56)));
        assert_eq!(u(2, 3), Err(NvStatus(0x56)));
        assert_eq!(u(1, 33), Err(NvStatus(0x37)));
        assert_eq!(
            parse_bit_display_ptrs(&data, &token(BitTokenId::Memory, 1, 3)),
            Err(NvStatus(0x40))
        );
    }

    fn write_bit_header(
        rom: &mut [u8],
        offset: usize,
        header_size: u8,
        token_size: u8,
        token_entries: u8,
        checksum_delta: u8,
    ) {
        rom[offset] = 0xff;
        rom[offset + 1] = 0xb8;
        rom[offset + 2] = b'B';
        rom[offset + 3] = b'I';
        rom[offset + 4] = b'T';
        rom[offset + 5] = 0x00;
        rom[offset + 6] = 0x00;
        rom[offset + 7] = 0x01;
        rom[offset + 8] = header_size;
        rom[offset + 9] = token_size;
        rom[offset + 10] = token_entries;
        rom[offset + 11] = 0x00;
        let len = usize::from(header_size).min(rom.len() - offset);
        let mut sum = 0u8;
        for &b in &rom[offset..offset + len] {
            sum = sum.wrapping_add(b);
        }
        if len >= 12 {
            rom[offset + 11] = 0u8.wrapping_sub(sum).wrapping_add(checksum_delta);
        } else if len >= 8 {
            rom[offset + 7] = rom[offset + 7]
                .wrapping_sub(sum)
                .wrapping_add(checksum_delta);
        }
    }

    #[test]
    fn table_extent_helpers_check_bounds_and_overflow() {
        // Exact-fit boundary: 16 + 12 + 4 * 8 = 60.
        assert!(table_extent_fits(60, 16, 12, 8, 4));
        assert!(!table_extent_fits(59, 16, 12, 8, 4));

        // Zero entries fits header-only, but entry offset has no valid index.
        assert!(table_extent_fits(28, 16, 12, 8, 0));
        assert_eq!(table_entry_offset(28, 16, 12, 8, 0, 0), None);

        // Zero-sized entries with valid index yield offset + header_size.
        assert_eq!(table_entry_offset(28, 16, 12, 0, 3, 2), Some(28));
        assert_eq!(table_entry_offset(28, 16, 12, 0, 3, 3), None);

        // Valid entry offsets within a fitting table.
        assert_eq!(table_entry_offset(60, 16, 12, 8, 4, 0), Some(28));
        assert_eq!(table_entry_offset(60, 16, 12, 8, 4, 3), Some(52));
        assert_eq!(table_entry_offset(60, 16, 12, 8, 4, 4), None);

        // Truncated table rejects even index 0 because the full table must fit.
        assert_eq!(table_entry_offset(59, 16, 12, 8, 4, 0), None);

        // Arithmetic overflow guards in every term.
        assert!(!table_extent_fits(usize::MAX, 0, 0, usize::MAX, 2));
        assert!(!table_extent_fits(usize::MAX, 0, usize::MAX, 1, 1));
        assert!(!table_extent_fits(usize::MAX, usize::MAX, 1, 0, 0));
        assert_eq!(table_entry_offset(usize::MAX, 0, 0, usize::MAX, 2, 0), None);
        assert_eq!(table_entry_offset(usize::MAX, usize::MAX, 1, 4, 1, 0), None);

        // table_slice returns the exact subslice iff the table fits.
        let mut rom = [0u8; 64];
        for (i, b) in rom.iter_mut().enumerate() {
            *b = i as u8;
        }
        let s = table_slice(&rom, 16, 12, 8, 4).unwrap();
        assert_eq!(s.len(), 44);
        assert_eq!(s[0], 16);
        assert_eq!(s[43], 59);
        assert!(table_slice(&rom[..59], 16, 12, 8, 4).is_none());
        assert!(table_slice(&rom, usize::MAX, 12, 8, 1).is_none());
    }

    fn clock_token(version: u8, size: u16) -> BitTokenEntry {
        BitTokenEntry {
            id: BitTokenId::Clock as u8,
            data_version: version,
            data_size: size,
            data_ptr: 0,
        }
    }

    /// The 16-byte version 1 token of an EVGA GTX 750 Ti (GM107, VBIOS `82.07.32.00.50`, image
    /// SHA-256 `6c967247...e1733`, token data at `0x27b`) and the 28-byte version 2 token of the
    /// TU106 fixture.
    #[test]
    fn clock_tokens_of_real_roms() {
        let gm107 = [
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x39, 0x51, 0x4e, 0x9c, 0x00, 0x00,
            0x3d, 0x91,
        ];
        let c = parse_bit_clock_ptrs(&gm107, &clock_token(1, 16)).unwrap();
        assert_eq!(
            c,
            BitClockPtrs::V1 {
                pll_register_table_ptr: 0,
                clock_script_ptr: 0,
                pll_info_ptr: 0x5139,
                fifo_table_ptr: Some(0x913d),
            }
        );
        assert_eq!(c.pll_info_ptr(), 0x5139);

        const TU106: &[u8] = include_bytes!("../../tests/fixtures/tu106-aorus-2060s.rom");
        let tok = find_bit_token(TU106, 0x1b0, BitTokenId::Clock)
            .unwrap()
            .unwrap();
        assert_eq!((tok.data_version, tok.data_size), (2, 28));
        let c = parse_bit_clock_ptrs(TU106, &tok).unwrap();
        assert_eq!(
            c,
            BitClockPtrs::V2 {
                pll_info_ptr: 0x4fa9,
                vbe_mode_pclk_ptr: 0,
                clocks_table_ptr: 0x7490,
                clock_programming_ptr: 0xf12c,
            }
        );
        assert_eq!(c.pll_info_ptr(), 0x4fa9);
    }

    /// Invented values: the size limits of each version, and refusal of the rest.
    #[test]
    fn clock_token_versions_and_sizes() {
        let mut data = [0u8; 48];
        for (index, byte) in data.iter_mut().enumerate() {
            *byte = 0x10 + index as u8;
        }
        let parse = |version, size| parse_bit_clock_ptrs(&data, &clock_token(version, size));
        assert_eq!(
            parse(1, 14),
            Ok(BitClockPtrs::V1 {
                pll_register_table_ptr: 0x1312_1110,
                clock_script_ptr: 0x1716_1514,
                pll_info_ptr: 0x1918,
                fifo_table_ptr: None,
            })
        );
        assert_eq!(
            parse(1, 16).map(|c| match c {
                BitClockPtrs::V1 { fifo_table_ptr, .. } => fifo_table_ptr,
                BitClockPtrs::V2 { .. } => None,
            }),
            Ok(Some(0x1f1e))
        );
        for size in [24, 28, 44, 48] {
            assert_eq!(
                parse(2, size),
                Ok(BitClockPtrs::V2 {
                    pll_info_ptr: 0x1312_1110,
                    vbe_mode_pclk_ptr: 0x1716_1514,
                    clocks_table_ptr: 0x1b1a_1918,
                    clock_programming_ptr: 0x1f1e_1d1c,
                })
            );
        }
        for (version, size) in [(1, 13), (1, 0), (2, 23), (2, 16), (0, 16), (3, 28)] {
            assert_eq!(
                parse(version, size),
                Err(NvStatus(0x56)),
                "v{version} {size}"
            );
        }
        assert_eq!(parse(2, 49), Err(NvStatus(0x37)));
        let other = BitTokenEntry {
            id: BitTokenId::Memory as u8,
            ..clock_token(2, 28)
        };
        assert_eq!(parse_bit_clock_ptrs(&data, &other), Err(NvStatus(0x40)));
    }

    #[test]
    fn locate_validated_skips_decoys_and_finds_header_beyond_4k() {
        extern crate std;
        // Short ROMs (< 12 bytes) never match.
        for len in 0..12 {
            let short = [0u8; 12];
            assert_eq!(locate_validated(&short[..len]), None);
            assert!(!is_valid_bit_header_at(&short[..len], 0));
        }

        // Exact 12-byte ROM with valid 0-token BIT header at offset 0.
        let mut minimal = [0u8; 12];
        write_bit_header(&mut minimal, 0, 12, 6, 0, 0);
        assert!(is_valid_bit_header_at(&minimal, 0));
        assert_eq!(locate_validated(&minimal), Some(0));
        assert!(!is_valid_bit_header_at(&minimal, usize::MAX - 4));

        // Build an 8 KiB ROM with four distinct malformed decoy headers before a valid
        // 16-byte BIT header at 0x1420 (past 4 KiB).
        let mut rom = std::vec![0u8; 8192];
        // Decoy 1: header_size < 12.
        write_bit_header(&mut rom, 0x0040, 8, 6, 1, 0);
        assert!(!is_valid_bit_header_at(&rom, 0x0040));

        // Decoy 2: token_size < 6.
        write_bit_header(&mut rom, 0x0080, 12, 4, 1, 0);
        assert!(!is_valid_bit_header_at(&rom, 0x0080));

        // Decoy 3: valid sizes + checksum == 0, but token array runs past end of ROM.
        // At 0x1f80 (128 bytes from end), 12 + 8 * 20 = 172 > 128.
        write_bit_header(&mut rom, 0x1f80, 12, 8, 20, 0);
        assert!(!is_valid_bit_header_at(&rom, 0x1f80));

        // Decoy 3b: header itself extends past end of ROM (header_size = 64 at 0x1fe0).
        write_bit_header(&mut rom, 0x1fe0, 64, 6, 0, 0);
        assert!(!is_valid_bit_header_at(&rom, 0x1fe0));

        // Decoy 4: structurally valid & fits, but bad checksum (+1).
        write_bit_header(&mut rom, 0x0200, 12, 6, 2, 1);
        assert!(!is_valid_bit_header_at(&rom, 0x0200));

        // Only decoys present so far -> None.
        assert_eq!(locate_validated(&rom), None);

        // Install valid 16-byte BIT header beyond 4 KiB (0x1420) with non-zero extension byte.
        rom[0x1420 + 14] = 0x5a;
        write_bit_header(&mut rom, 0x1420, 16, 8, 3, 0);
        assert!(is_valid_bit_header_at(&rom, 0x1420));
        assert_eq!(locate_validated(&rom), Some(0x1420));

        // Corrupting a byte inside the extended header (12..16) invalidates the checksum.
        rom[0x1420 + 14] ^= 0x01;
        assert!(!is_valid_bit_header_at(&rom, 0x1420));
        assert_eq!(locate_validated(&rom), None);
    }

    fn bios_token(version: u8, size: u16) -> BitTokenEntry {
        BitTokenEntry {
            id: BitTokenId::BiosData as u8,
            data_version: version,
            data_size: size,
            data_ptr: 0,
        }
    }

    /// The 33-byte version 2 BIOSDATA token of an EVGA GTX 750 Ti (GM107, VBIOS
    /// `82.07.32.00.50`, image SHA-256 `6c967247...e1733`, token data at `0x25a`), and the
    /// 37-byte one of the TU106 fixture.
    #[test]
    fn biosdata_version_2_of_real_roms() {
        let gm107 = [
            0x00, 0x32, 0x07, 0x82, 0x50, 0x00, 0x00, 0x00, 0x00, 0x00, 0xa8, 0x07, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x0a, 0x5c, 0x5c, 0x3e, 0x02, 0x00, 0x00,
            0x52, 0x02, 0x04, 0x00, 0x00,
        ];
        let b = parse_bit_bios_data(&gm107, &bios_token(2, 33)).unwrap();
        assert_eq!(
            (b.data_version, b.bios_version, b.oem_version, b.frame_count),
            (2, 0x8207_3200, 0x50, 0x07a8)
        );
        assert_eq!((b.board_id, b.build_date), (None, None));

        const TU106: &[u8] = include_bytes!("../../tests/fixtures/tu106-aorus-2060s.rom");
        let tok = find_bit_token(TU106, 0x1b0, BitTokenId::BiosData)
            .unwrap()
            .unwrap();
        assert_eq!((tok.data_version, tok.data_size), (2, 37));
        let b = parse_bit_bios_data(TU106, &tok).unwrap();
        assert_eq!((b.bios_version, b.oem_version), (0x9006_4440, 0x9f));
        assert_eq!((b.board_id, b.build_date), (None, None));
    }

    /// Invented values: where each version puts its fields, and the refused cases.
    #[test]
    fn biosdata_versions_and_sizes() {
        let mut data = [0u8; 40];
        for (index, byte) in data.iter_mut().enumerate() {
            *byte = 0x20 + index as u8;
        }
        for version in [0, 1] {
            let b = parse_bit_bios_data(&data, &bios_token(version, 22)).unwrap();
            assert_eq!(
                (
                    b.int15_callbacks_post,
                    b.int15_callbacks_system,
                    b.board_id,
                    b.frame_count
                ),
                (0x2726, 0x2928, Some(0x2b2a), 0x2d2c)
            );
            assert_eq!(
                b.build_date,
                Some([0x2e, 0x2f, 0x30, 0x31, 0x32, 0x33, 0x34, 0x35])
            );
        }
        for size in [21, 28, 33, 37] {
            let b = parse_bit_bios_data(&data, &bios_token(2, size)).unwrap();
            assert_eq!(
                (
                    b.bios_version,
                    b.oem_version,
                    b.bios_checksum,
                    b.frame_count,
                    b.board_id
                ),
                (0x2322_2120, 0x24, 0x25, 0x2b2a, None)
            );
        }
        for (version, size) in [(0, 21), (1, 0), (2, 20), (3, 33)] {
            assert_eq!(
                parse_bit_bios_data(&data, &bios_token(version, size)),
                Err(NvStatus(0x56)),
                "v{version} {size}"
            );
        }
        assert_eq!(
            parse_bit_bios_data(&data, &bios_token(2, 41)),
            Err(NvStatus(0x37))
        );
    }

    #[test]
    fn prom_read32_checked_enforces_alignment_and_preserves_valid_rom_words() {
        let calls = core::cell::Cell::new(0u32);
        let mut reader = |off: u32| -> Result<u32, NvStatus> {
            calls.set(calls.get() + 1);
            match off {
                0x00 => Ok(0x0000_0000),
                0x04 => Ok(u32::MAX),    // erased NOR flash / ROM padding
                0x08 => Ok(0xbadf_5040), // arbitrary payload bytes
                0x0c => Ok(0x1234_5678),
                _ => Err(NvStatus(0x0f)),
            }
        };

        // Misaligned offsets fail before invoking the callback.
        for bad_off in [1u32, 2, 3, 5, 0x102, u32::MAX] {
            assert_eq!(prom_read32_checked(&mut reader, bad_off), None);
        }
        assert_eq!(calls.get(), 0);

        // Aligned valid reads return exact words, including 0x0, 0xffff_ffff, and 0xbadf_xxxx.
        assert_eq!(prom_read32_checked(&mut reader, 0x00), Some(0x0000_0000));
        assert_eq!(prom_read32_checked(&mut reader, 0x04), Some(u32::MAX));
        assert_eq!(prom_read32_checked(&mut reader, 0x08), Some(0xbadf_5040));
        assert_eq!(prom_read32_checked(&mut reader, 0x0c), Some(0x1234_5678));

        // Aligned Err propagates as None (never silent 0).
        assert_eq!(prom_read32_checked(&mut reader, 0x10), None);
        assert_eq!(calls.get(), 5);
    }

    /// The BIT 'P' version 2 token data of a real ROM: EVGA GTX 750 Ti (GM107, `10de:1380`,
    /// `3842:3751`), VBIOS `82.07.32.00.50`, image SHA-256 `6c967247...e1733`, token data at
    /// ROM `0x2c1`, `0x68` bytes. In that image dword 3 points at a table whose first byte is
    /// `0x50` (Voltage Table 5.0) and dword 4 at one whose first byte is `0x24` (thermal).
    /// Dword 7, which this decoder read as the thermal pointer before, is zero.
    #[test]
    fn perf_ptrs_real_gm107_750ti_v2_token() {
        const DWORDS: [u32; 26] = [
            0x00006d7d, 0x0000722c, 0x00007581, 0x000077eb, 0x00008c5a, 0x00008cfe, 0x00000000,
            0x00000000, 0x00007828, 0x00007211, 0x00008429, 0x000085fc, 0x00006ec6, 0x00006fbc,
            0x00007128, 0x000084c4, 0x00008864, 0x0000721e, 0x00008d0e, 0x00008d3f, 0x00008c88,
            0x00007559, 0x00008d4d, 0x00008d6b, 0x0000915d, 0x00008d90,
        ];
        let mut data = [0u8; 0x68];
        for (index, word) in DWORDS.iter().enumerate() {
            data[index * 4..index * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
        let tok = BitTokenEntry {
            id: BitTokenId::Perf as u8,
            data_version: 2,
            data_size: 0x68,
            data_ptr: 0,
        };
        let p = parse_bit_perf_ptrs(&data, &tok).unwrap();
        assert_eq!(p.perf_table_ptr, 0x6d7d);
        assert_eq!(p.voltage_table_ptr, 0x77eb);
        assert_eq!(p.thermal_table_ptr, 0x8c5a);
        // Dwords 10 and 11: on this ROM both tables are version 0x20.
        assert_eq!(p.power_sensors_ptr, 0x8429);
        assert_eq!(p.power_capping_ptr, 0x85fc);
    }

    /// A version 2 token too short for dword 11 gives 0 for that pointer, not a neighbour.
    #[test]
    fn perf_ptrs_v2_power_pointers_past_the_token_read_zero() {
        let mut data = [0u8; 44];
        data[36..40].copy_from_slice(&0x1111u32.to_le_bytes());
        data[40..44].copy_from_slice(&0x2222u32.to_le_bytes());
        let tok = BitTokenEntry {
            id: BitTokenId::Perf as u8,
            data_version: 2,
            data_size: 44,
            data_ptr: 0,
        };
        let p = parse_bit_perf_ptrs(&data, &tok).unwrap();
        assert_eq!(p.power_sensors_ptr, 0x2222);
        assert_eq!(p.power_capping_ptr, 0);
    }

    /// The token ends at its declared `data_size`, not at the end of the ROM behind it: with
    /// dwords 10 and 11 present in a longer ROM, each pointer appears only once the declared
    /// size covers its dword (case from Solarboaters, #1414).
    #[test]
    fn perf_ptrs_v2_power_pointers_bounded_by_declared_size_not_rom() {
        let mut rom = [0u8; 64];
        rom[47..51].copy_from_slice(&0x2222u32.to_le_bytes());
        rom[51..55].copy_from_slice(&0x3333u32.to_le_bytes());
        for data_size in 39..=48u16 {
            let tok = BitTokenEntry {
                id: BitTokenId::Perf as u8,
                data_version: 2,
                data_size,
                data_ptr: 7,
            };
            let p = parse_bit_perf_ptrs(&rom, &tok).unwrap();
            let sensors = if data_size >= 44 { 0x2222 } else { 0 };
            let capping = if data_size >= 48 { 0x3333 } else { 0 };
            assert_eq!(
                (p.power_sensors_ptr, p.power_capping_ptr),
                (sensors, capping),
                "data_size {data_size}"
            );
        }
    }

    /// Version 1 has the two pointers the other way round: stock stores dword 3 where it
    /// stores version 2 dword 4, and dword 4 where it stores version 2 dword 3.
    #[test]
    fn perf_ptrs_v1_voltage_and_thermal_are_exchanged() {
        let mut data = [0u8; 20];
        data[12..16].copy_from_slice(&0x5000u32.to_le_bytes());
        data[16..20].copy_from_slice(&0x4000u32.to_le_bytes());
        let tok = BitTokenEntry {
            id: BitTokenId::Perf as u8,
            data_version: 1,
            data_size: 20,
            data_ptr: 0,
        };
        let p = parse_bit_perf_ptrs(&data, &tok).unwrap();
        assert_eq!(p.thermal_table_ptr, 0x5000);
        assert_eq!(p.voltage_table_ptr, 0x4000);
    }
}
