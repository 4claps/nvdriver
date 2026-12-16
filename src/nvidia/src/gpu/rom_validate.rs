//! Original `_nv059839rm` / `_nv000307rm` image acceptance and metadata.
//! Unchecked original reads and nonprogressing chains are explicit safety errors.
use nv_rs_abi::NvStatus;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SafetyError {
    Bounds,
    NonProgressing,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Validation {
    pub status: NvStatus,
    pub consumed: u32,
    pub image_types: u32,
    /// Caller-initialized original 0x58-byte source diagnostic record.
    pub diagnostics: [u8; 0x58],
}
pub(super) fn read<const N: usize>(data: &[u8], offset: u32) -> Result<[u8; N], SafetyError> {
    let start = offset as usize;
    let end = start.checked_add(N).ok_or(SafetyError::Bounds)?;
    data.get(start..end)
        .ok_or(SafetyError::Bounds)?
        .try_into()
        .map_err(|_| SafetyError::Bounds)
}
pub(super) fn byte(data: &[u8], offset: u32) -> Result<u8, SafetyError> {
    Ok(read::<1>(data, offset)?[0])
}
pub(super) fn word(data: &[u8], offset: u32) -> Result<u16, SafetyError> {
    Ok(u16::from_le_bytes(read(data, offset)?))
}
pub(super) fn dword(data: &[u8], offset: u32) -> Result<u32, SafetyError> {
    Ok(u32::from_le_bytes(read(data, offset)?))
}
/// An expansion-image signature stock accepts: `55 AA`, `56 4E`, `77 BB`.
pub(super) fn is_image_signature(word: u32) -> bool {
    [0xaa55, 0x4e56, 0xbb77].contains(&word)
}
fn put(record: &mut [u8; 0x58], offset: usize, value: u32) {
    record[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}
/// Exact optional NPDE override in `_nv000307rm`.
pub(super) fn npde(
    data: &[u8],
    header: u32,
    blocks: u32,
    mut last: u8,
) -> Result<(u32, u8, u8), SafetyError> {
    let extension = header
        .checked_add(u32::from(word(data, header + 0xa)?))
        .and_then(|n| n.checked_add(0xf))
        .ok_or(SafetyError::Bounds)?
        & !0xf;
    if dword(data, extension)? != 0x4544504e
        || ![0x100, 0x101].contains(&word(data, extension + 4)?)
    {
        return Ok((blocks, last, 0));
    }
    let length = word(data, extension + 6)?;
    let next_blocks = u32::from(word(data, extension + 8)?);
    let mut flags = 0;
    if length < 0xb {
        if next_blocks < blocks {
            last = 0;
        }
    } else {
        last = byte(data, extension + 0xa)? >> 7;
        if length != 0xb {
            flags = byte(data, extension + 0xb)?;
        }
    }
    Ok((next_blocks, last, flags))
}

/// Parse a CPU-owned image. `flags` and `platform_92b` must come from the
/// selected constructor source policy; they are not universal defaults.
/// `data.len()` is the declared available image length. No mutation to image
/// bytes occurs here: normalization is a separate constructor operation.
pub fn validate(
    data: &[u8],
    packed_pci: u32,
    flags: u32,
    platform_92b: bool,
    diagnostics: [u8; 0x58],
) -> Result<Validation, SafetyError> {
    if data.len() > u32::MAX as usize {
        return Err(SafetyError::Bounds);
    }
    let mut result = Validation {
        status: NvStatus(0xffff),
        consumed: 0,
        image_types: 0,
        diagnostics,
    };
    if data.is_empty() {
        return Ok(result);
    }
    let mut offset = 0u32;
    let mut suitable = false;
    let mut checksummed_end = 0;
    loop {
        result.consumed = offset;
        let signature = word(data, offset)?;
        if !is_image_signature(signature.into()) {
            result.diagnostics[0] = 0x24;
            put(&mut result.diagnostics, 0x50, u32::from(signature));
            break;
        }
        if data.len() < offset as usize + 0x200 {
            result.diagnostics[0] = 0x2a;
            break;
        }
        let header = offset
            .checked_add(u32::from(word(data, offset + 0x18)?))
            .ok_or(SafetyError::Bounds)?;
        let signature = dword(data, header)?;
        if ![0x52494350, 0x5344504e, 0x53494752].contains(&signature) {
            result.diagnostics[0] = 0x25;
            put(&mut result.diagnostics, 0x54, signature);
            break;
        }
        let code = byte(data, header + 0x14)?;
        if code == 3 {
            result.status = NvStatus::OK;
            break;
        }
        let matching_pci = flags & 0x20 == 0 || dword(data, header + 4)? == packed_pci;
        let class = (u32::from(byte(data, header + 0xd)?) << 16)
            | (u32::from(byte(data, header + 0xe)?) << 8)
            | u32::from(byte(data, header + 0xf)?);
        if class & 0xfffdff == 3 && code < 4 && matching_pci {
            suitable = true;
            result.image_types |= 1;
        } else if code == 0x70 {
            result.image_types |= 2;
        }
        if flags & 2 != 0 && word(data, header + 4)? != 0x10de {
            result.diagnostics[0] = 0x2b;
            break;
        }
        let last = byte(data, header + 0x15)? >> 7;
        let blocks = u32::from(word(data, header + 0x10)?);
        let original_bytes = blocks * 0x200;
        let original_end = offset
            .checked_add(original_bytes)
            .ok_or(SafetyError::Bounds)?;
        if data.len() < original_end as usize {
            result.diagnostics[0] = 0x2c;
            break;
        }
        result.consumed = original_end;
        let (next_blocks, last, npde_flags) = npde(data, header, blocks, last)?;
        let count = result.diagnostics[1] as usize;
        if count < 8 {
            if dword(&result.diagnostics, 0x4c)? == 0 {
                put(&mut result.diagnostics, 0x4c, blocks);
            }
            result.diagnostics[2 + count] = last;
            put(&mut result.diagnostics, 0xc + 4 * count, offset);
            put(&mut result.diagnostics, 0x2c + 4 * count, next_blocks);
            result.diagnostics[1] += 1;
        }
        let next = offset
            .checked_add(next_blocks * 0x200)
            .ok_or(SafetyError::Bounds)?;
        let mut bad_checksum = false;
        if flags & 0x11 != 0 && checksummed_end <= offset && npde_flags & 4 == 0 {
            let bytes = data
                .get(offset as usize..original_end as usize)
                .ok_or(SafetyError::Bounds)?;
            bad_checksum = bytes.iter().fold(0u8, |sum, b| sum.wrapping_add(*b)) != 0
                && flags & 1 != 0
                && !platform_92b;
            checksummed_end = original_end;
        }
        if bad_checksum {
            result.diagnostics[0] = 0x27;
            if flags & 4 == 0 {
                result.consumed = next;
            }
            break;
        }
        if flags & 4 != 0 {
            result.status = NvStatus::OK;
            break;
        }
        if next <= offset && last == 0 {
            return Err(SafetyError::NonProgressing);
        }
        offset = next;
        result.consumed = offset;
        if last != 0 {
            result.status = NvStatus::OK;
            break;
        }
    }
    if flags & 8 != 0 && !suitable {
        result.status = NvStatus(0xffff);
    }
    Ok(result)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    struct Case {
        spec: [u32; 18],
        status: u32,
        consumed: u32,
        types: u32,
        diagnostics: [u8; 88],
    }
    include!("rom_validate_vectors.rs");
    fn put16(data: &mut [u8], offset: usize, value: u32) {
        data[offset..offset + 2].copy_from_slice(&(value as u16).to_le_bytes());
    }
    fn put32(data: &mut [u8], offset: usize, value: u32) {
        data[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    pub(in crate::gpu) fn fixture(s: &[u32; 18]) -> [u8; 2048] {
        let mut data = [0u8; 2048];
        for index in 0..s[15] as usize {
            let off = index * 512;
            put16(&mut data, off, s[2]);
            put16(&mut data, off + 0x18, 0x40);
            put32(&mut data, off + 0x40, s[3]);
            put32(&mut data, off + 0x44, 0x1db5_0000 | s[4]);
            data[off + 0x4d] = (s[6] >> 16) as u8;
            data[off + 0x4e] = (s[6] >> 8) as u8;
            data[off + 0x4f] = s[6] as u8;
            put16(&mut data, off + 0x50, s[7]);
            data[off + 0x54] = s[5] as u8;
            data[off + 0x55] = if index == s[15] as usize - 1 {
                (s[8] << 7) as u8
            } else {
                0
            };
            if s[10] != 0 {
                put16(&mut data, off + 0x4a, 0x20);
                put32(&mut data, off + 0x60, 0x4544504e);
                put16(&mut data, off + 0x64, s[10]);
                put16(&mut data, off + 0x66, s[11]);
                put16(&mut data, off + 0x68, s[12]);
                data[off + 0x6a] = (s[13] << 7) as u8;
                data[off + 0x6b] = s[14] as u8;
            }
            let sum = data[off..off + 511]
                .iter()
                .fold(0u8, |sum, b| sum.wrapping_add(*b));
            data[off + 511] = 0u8.wrapping_sub(sum).wrapping_add(u8::from(s[9] == 0));
        }
        data
    }
    fn diagnostics(count: u8) -> [u8; 88] {
        let mut data = [0; 88];
        data[0] = 0x34;
        data[1] = count;
        put32(&mut data, 0x50, 0xaabbccdd);
        put32(&mut data, 0x54, 0x11223344);
        data
    }
    /// The original validator's outputs for a physical PROM capture
    /// (reports/physical-prom-b3.json), including the diagnostic record.
    #[test]
    #[ignore = "requires a physical PROM capture"]
    fn physical_prom_image_matches_original_validator() {
        extern crate std;
        let path = std::env::var_os("NV_RS_PHYSICAL_PROM").expect("capture the PROM first");
        let data = std::fs::read(path).unwrap();
        assert!(!PHYSICAL_CASES.is_empty());
        for (flags, platform, status, consumed, types, expected) in PHYSICAL_CASES {
            let actual = validate(&data, 0x1db510de, *flags, *platform, diagnostics(0)).unwrap();
            assert_eq!(
                (actual.status.0, actual.consumed, actual.image_types),
                (*status, *consumed, *types),
                "flags={flags:#x} platform={platform}"
            );
            assert_eq!(&actual.diagnostics, expected, "flags={flags:#x}");
        }
    }
    #[test]
    fn original_instruction_cases_match_all_output_bytes() {
        for (index, case) in CASES.iter().enumerate() {
            let data = fixture(&case.spec);
            let actual = validate(
                &data[..case.spec[1] as usize],
                0x1db510de,
                case.spec[0],
                case.spec[16] != 0,
                diagnostics(case.spec[17] as u8),
            )
            .unwrap_or_else(|err| panic!("case {index} {:?}: {err:?}", case.spec));
            assert_eq!(actual.status.0, case.status, "case {index} {:?}", case.spec);
            assert_eq!(
                actual.consumed, case.consumed,
                "case {index} {:?}",
                case.spec
            );
            assert_eq!(
                actual.image_types, case.types,
                "case {index} {:?}",
                case.spec
            );
            assert_eq!(
                actual.diagnostics, case.diagnostics,
                "case {index} {:?}",
                case.spec
            );
        }
    }
    #[test]
    fn untrusted_offsets_and_zero_length_chains_fail_safely() {
        assert_eq!(
            validate(&[0x55], 0, 0, false, [0; 88]),
            Err(SafetyError::Bounds)
        );
        let mut data = fixture(&CASES[0].spec);
        put16(&mut data, 0x18, 0xffff);
        assert_eq!(
            validate(&data[..512], 0, 0, false, [0; 88]),
            Err(SafetyError::Bounds)
        );
        put16(&mut data, 0x18, 0x40);
        put16(&mut data, 0x50, 0);
        data[0x55] = 0;
        assert_eq!(
            validate(&data[..512], 0, 0, false, [0; 88]),
            Err(SafetyError::NonProgressing)
        );
    }
}
