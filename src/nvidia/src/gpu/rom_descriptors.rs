//! Owned CPU-image subset of `_nv060125rm`, and the `_nv059939rm` IFR decode
//! that the CPU image and the PROM reader (`rom_prom`) share.
//! Creates immutable metadata; it neither selects a winning source nor patches ROM.
use super::rom_validate::{byte, dword, is_image_signature, npde, word, SafetyError};
use nv_rs_abi::NvStatus;
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Descriptor {
    pub relative_offset: u32,
    pub bytes: u32,
    pub extension_offset: u32,
    pub code_type: u8,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Descriptors<const N: usize> {
    pub image_base: u32,
    pub(super) entries: [Descriptor; N],
    pub(super) count: usize,
}
impl<const N: usize> Descriptors<N> {
    pub fn entries(&self) -> &[Descriptor] {
        &self.entries[..self.count]
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// Original NV_ERR_INVALID_DATA 0x25 and VBIOS+1248 source diagnostic byte.
    InvalidData(u8),
    Safety(SafetyError),
    /// Bounded Rust storage is not the original dynamic allocation behavior.
    Capacity,
}
impl From<SafetyError> for Error {
    fn from(value: SafetyError) -> Self {
        Self::Safety(value)
    }
}
/// `_nv059939rm` (VBIOS+0x118), the one IFR decode for both sources: the
/// image base behind an `NVGI` prefix, 0 without one, or stock's status (0x56
/// unknown version, 0x25 no `RFRD` in the version-3 directory, 0x1e misaligned
/// base). Each caller maps the status: `_nv060125rm` records diagnostic 0x24
/// and `_nv016399rm` returns 0x1f.
///
/// `read(offset, width)` is the source's little-endian accessor
/// (`_nv054392rm`). Stock reads 0, 4 and 8 before it tests the magic.
/// `prefetch` keeps those reads for the PROM, where each one is an MMIO access
/// that can fail. The CPU image reads 4 and 8 only when the format uses them:
/// stock's buffer reads are unchecked and cannot fail, so a bounded read past a
/// short image must not fail where stock would not. An offset that overflows
/// is `SafetyError::Bounds`.
pub(super) fn lookup_base<E: From<SafetyError>>(
    prefetch: bool,
    read: &mut impl FnMut(u32, u32) -> Result<u32, E>,
) -> Result<Result<u32, NvStatus>, E> {
    let magic = read(0, 4)?;
    let early = if prefetch {
        Some((read(4, 4)?, read(8, 4)?))
    } else {
        None
    };
    if magic != 0x4947564e {
        return Ok(Ok(0));
    }
    let header = match early {
        Some((header, _)) => header,
        None => read(4, 4)?,
    };
    let base = match (header >> 8) as u8 {
        1 | 2 => read(((header >> 16) & 0x7fff) + 4, 4)?,
        3 => {
            let pointer = match early {
                Some((_, pointer)) => pointer,
                None => read(8, 4)?,
            };
            let directory = read(pointer & 0xfffff, 4)?;
            let at = |n: u32| directory.checked_add(n).ok_or(SafetyError::Bounds);
            if read(at(0x1000)?, 4)? != 0x44524652 {
                return Ok(Err(NvStatus(0x25)));
            }
            read(at(0x1008)?, 4)?
        }
        _ => return Ok(Err(NvStatus::NOT_SUPPORTED)),
    };
    if base & 3 != 0 {
        return Ok(Err(NvStatus(0x1e)));
    }
    Ok(Ok(base))
}
/// The image base `_nv060125rm` parses from: 0 when offset 0 carries an image
/// signature, else the `lookup_base` base when that base carries one. `Err`
/// holds the base stock's failure path reads from: 0 when the lookup failed
/// (stock writes its base only on success), else the looked-up base.
pub(super) fn signed_base<E: From<SafetyError>>(
    prefetch: bool,
    read: &mut impl FnMut(u32, u32) -> Result<u32, E>,
) -> Result<Result<u32, u32>, E> {
    if is_image_signature(read(0, 2)?) {
        return Ok(Ok(0));
    }
    Ok(match lookup_base(prefetch, read)? {
        Ok(base) if is_image_signature(read(base, 2)?) => Ok(base),
        Ok(base) => Err(base),
        Err(_) => Err(0),
    })
}
/// `_nv054392rm` over a CPU image (source 1): `width` 2 or 4, bounded by the
/// slice where stock's raw reads are not.
fn image_read(data: &[u8]) -> impl FnMut(u32, u32) -> Result<u32, SafetyError> + '_ {
    move |offset, width| {
        if width == 2 {
            word(data, offset).map(u32::from)
        } else {
            dword(data, offset)
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Normalized {
    pub status: NvStatus,
    pub bytes: usize,
}
/// Original `_nv016399rm`: strip a selected NVGI/RFRD prefix in place and
/// zero the vacated tail. A failed final signature may still have moved bytes.
/// The input slice is the current declared image length, not spare capacity.
pub fn normalize_prefix(data: &mut [u8]) -> Result<Normalized, SafetyError> {
    let original_signature = word(data, 0)?;
    let base = match lookup_base(false, &mut image_read(data))? {
        Ok(value) => value as usize,
        Err(_) => {
            return Ok(Normalized {
                status: NvStatus(0x1f),
                bytes: data.len(),
            })
        }
    };
    let mut bytes = data.len();
    if base != 0 && !is_image_signature(original_signature.into()) {
        if base > bytes {
            return Ok(Normalized {
                status: NvStatus(0x1f),
                bytes,
            });
        }
        data.copy_within(base.., 0);
        bytes -= base;
        data[bytes..].fill(0);
    }
    let status = if is_image_signature(word(data, 0)?.into()) {
        NvStatus::OK
    } else {
        NvStatus(0x25)
    };
    Ok(Normalized { status, bytes })
}
/// Parse a newly owned CPU image under the original force-CPU path. The caller
/// must establish GPU+921 bypass is false and selected VBIOS+168 is false (the
/// recovered GV100 callback `_nv060195rm`). Existing cached lists belong to
/// their owner and must be reused outside this fresh construction function.
/// Any error publishes no list. N is explicit storage capacity, not a parity cap.
pub fn parse_owned_gv100<const N: usize>(data: &[u8]) -> Result<Descriptors<N>, Error> {
    match walk_gv100(data, false)? {
        Walk::Complete(list) => Ok(list),
        Walk::Tail(_) => Err(SafetyError::Bounds.into()),
    }
}

pub(super) enum Walk<const N: usize> {
    Complete(Descriptors<N>),
    Tail(usize),
}

/// During physical acquisition only, stop at a final, identified ISBN image
/// before fetching its extension. Do not publish a partial descriptor list.
#[inline(never)]
pub(super) fn walk_gv100<const N: usize>(data: &[u8], allow_tail: bool) -> Result<Walk<N>, Error> {
    let base = signed_base(false, &mut image_read(data))?.map_err(|_| Error::InvalidData(0x24))?;
    let mut result = Descriptors {
        image_base: base,
        entries: [Descriptor::default(); N],
        count: 0,
    };
    let mut offset = base;
    let mut checksummed_end = 0;
    loop {
        let header_relative = u32::from(word(
            data,
            offset.checked_add(0x18).ok_or(SafetyError::Bounds)?,
        )?);
        let header = offset
            .checked_add(header_relative)
            .ok_or(SafetyError::Bounds)?;
        if ![0x52494350, 0x5344504e, 0x53494752].contains(&dword(data, header)?) {
            return Err(Error::InvalidData(0x26));
        }
        let blocks = u32::from(word(data, header + 0x10)?);
        let last = byte(data, header + 0x15)? >> 7;
        let (next_blocks, last, npde_flags) = npde(data, header, blocks, last)?;
        let code_type = byte(data, header + 0x14)?;
        if allow_tail && last != 0 && code_type == 0x70 && base == 0 {
            let end = offset
                .checked_add(next_blocks * 512)
                .ok_or(SafetyError::Bounds)? as usize;
            if end > data.len() {
                // Only a terminal NPDE with the same declared length in NPDS.
                // The prefix already covers all previous images and this header.
                if result.count == 0
                    || result.count >= N
                    || next_blocks != blocks
                    || npde_flags & 4 == 0
                    || dword(data, header)? != 0x5344504e
                    || !is_image_signature(word(data, offset)?.into())
                {
                    return Err(SafetyError::Bounds.into());
                }
                return Ok(Walk::Tail(end));
            }
        }
        if code_type != 3 && npde_flags & 4 == 0 && checksummed_end <= offset {
            let end = offset
                .checked_add(blocks * 512)
                .ok_or(SafetyError::Bounds)?;
            let bytes = data
                .get(offset as usize..end as usize)
                .ok_or(SafetyError::Bounds)?;
            if bytes.iter().fold(0u8, |sum, b| sum.wrapping_add(*b)) != 0 {
                return Err(Error::InvalidData(0x27));
            }
            checksummed_end = end;
        }
        let mut extension = header_relative
            .checked_add(u32::from(word(data, header + 0xa)?))
            .ok_or(SafetyError::Bounds)?;
        if code_type == 0x70 {
            let candidate = offset.checked_add(extension).ok_or(SafetyError::Bounds)?;
            if dword(data, candidate)? != 0x4e425349 {
                extension = u32::from(word(data, offset + 0x16)?);
                if dword(
                    data,
                    offset.checked_add(extension).ok_or(SafetyError::Bounds)?,
                )? != 0x4e425349
                {
                    return Err(Error::InvalidData(0x28));
                }
            }
        }
        if result.count == N {
            return Err(Error::Capacity);
        }
        result.entries[result.count] = Descriptor {
            relative_offset: offset - base,
            bytes: next_blocks * 512,
            extension_offset: extension,
            code_type,
        };
        result.count += 1;
        if last != 0 {
            return Ok(Walk::Complete(result));
        }
        let next = offset
            .checked_add(next_blocks * 512)
            .ok_or(SafetyError::Bounds)?;
        if next <= offset {
            return Err(SafetyError::NonProgressing.into());
        }
        offset = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::rom_validate::tests::fixture;
    struct DescriptorCase {
        spec: [u32; 18],
        status: u32,
        diagnostic: u8,
        pub(super) count: usize,
        entries: [[u32; 4]; 4],
    }
    include!("rom_descriptor_vectors.rs");
    struct NormalizeCase {
        spec: [u32; 4],
        status: u32,
        bytes: usize,
        digest: u64,
    }
    include!("rom_normalize_vectors.rs");
    #[test]
    fn original_descriptor_cases_and_rollback_match() {
        for (index, case) in DESCRIPTOR_CASES.iter().enumerate() {
            let data = fixture(&case.spec);
            match parse_owned_gv100::<4>(&data) {
                Ok(actual) => {
                    assert_eq!(case.status, 0, "case {index} {:?}", case.spec);
                    assert_eq!(actual.entries().len(), case.count, "case {index}");
                    for (actual, expected) in actual.entries().iter().zip(&case.entries) {
                        assert_eq!(
                            [
                                actual.relative_offset,
                                actual.bytes,
                                actual.extension_offset,
                                u32::from(actual.code_type)
                            ],
                            *expected,
                            "case {index}"
                        );
                    }
                }
                Err(Error::InvalidData(diagnostic)) => {
                    assert_eq!(case.status, 0x25, "case {index} {:?}", case.spec);
                    assert_eq!(diagnostic, case.diagnostic, "case {index}");
                }
                Err(other) => panic!("case {index} {:?}: {other:?}", case.spec),
            }
        }
    }
    #[test]
    fn capacity_and_bounds_cannot_publish_partial_lists() {
        let data = fixture(&DESCRIPTOR_CASES[1].spec);
        assert_eq!(parse_owned_gv100::<0>(&data), Err(Error::Capacity));
        assert_eq!(
            parse_owned_gv100::<4>(&data[..1]),
            Err(Error::Safety(SafetyError::Bounds))
        );
    }
    #[test]
    fn original_normalization_status_length_and_every_byte_match() {
        for (index, case) in NORMALIZE_CASES.iter().enumerate() {
            let [size, version, base, signature] = case.spec;
            let mut data = [0u8; 8192];
            for (i, value) in data.iter_mut().enumerate() {
                *value = (i * 7 + 19) as u8;
            }
            data[0..4].copy_from_slice(&0x4947564eu32.to_le_bytes());
            data[4..8].copy_from_slice(&(0x100000u32 | (version << 8)).to_le_bytes());
            data[0x14..0x18].copy_from_slice(&base.to_le_bytes());
            if version == 3 {
                data[8..12].copy_from_slice(&0x20u32.to_le_bytes());
                data[0x20..0x24].copy_from_slice(&0x100u32.to_le_bytes());
                data[0x1100..0x1104].copy_from_slice(&0x44524652u32.to_le_bytes());
                data[0x1108..0x110c].copy_from_slice(&base.to_le_bytes());
            }
            data[base as usize..base as usize + 2]
                .copy_from_slice(&(signature as u16).to_le_bytes());
            let data = &mut data[..size as usize];
            let actual = normalize_prefix(data).unwrap();
            assert_eq!(
                actual,
                Normalized {
                    status: nv_rs_abi::NvStatus(case.status),
                    bytes: case.bytes
                },
                "case {index} {:?}",
                case.spec
            );
            let digest = data.iter().fold(0xcbf29ce484222325u64, |sum, b| {
                (sum ^ u64::from(*b)).wrapping_mul(0x100000001b3)
            });
            assert_eq!(digest, case.digest, "case {index} {:?}", case.spec);
        }
    }

    /// Run the image decoders on a physical PROM capture
    /// (reports/physical-prom-b3.json describes how it was taken).
    #[test]
    #[ignore = "requires a physical PROM capture"]
    fn physical_prom_image() {
        extern crate std;
        use crate::gpu::{rom_bit, rom_validate};
        let path = std::env::var_os("NV_RS_PHYSICAL_PROM").expect("capture the PROM first");
        let data = std::fs::read(path).unwrap();
        let descriptors = parse_owned_gv100::<8>(&data);
        std::println!("descriptors: {descriptors:x?}");
        // The original constructor's list for the same capture.
        let (status, expected) = PHYSICAL_DESCRIPTORS;
        assert_eq!(status, 0);
        let parsed = descriptors.clone().unwrap();
        assert_eq!(parsed.entries().len(), expected.len());
        for (actual, expected) in parsed.entries().iter().zip(expected) {
            assert_eq!(
                [
                    actual.relative_offset,
                    actual.bytes,
                    actual.extension_offset,
                    u32::from(actual.code_type)
                ],
                *expected
            );
        }
        let bit = rom_bit::locate(&data, 0);
        std::println!("bit: {bit:x?}");
        if let Ok(location) = bit {
            std::println!(
                "bit versions: {:x?}",
                rom_bit::check_versions(&data, location.offset, false)
            );
        }
        for (flags, platform) in [(0, false), (1, false), (0, true)] {
            let validation = rom_validate::validate(&data, 0x10de_1db5, flags, platform, [0; 0x58])
                .map(|v| (v.status, v.consumed, v.image_types));
            std::println!("validate flags={flags} platform={platform}: {validation:x?}");
        }
        assert_eq!(&data[..2], &[0x55, 0xaa]);
    }
}

#[cfg(test)]
#[path = "rom_ifr_tests.rs"]
mod ifr_tests;
