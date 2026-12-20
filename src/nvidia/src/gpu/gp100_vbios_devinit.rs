//! Data-only GP100 BIT `p`/`I` parser matching Nouveau v6.8 `nvbios_pmuRm`.
//! It borrows bytes from a complete PROM and creates no MMIO, DMA or Falcon work.
//!
//! Imported from upstream PR 453 (Selten23). The digest-pinned entry point
//! (`parse_authenticated_into`, `GP100_AUTHENTICATED_BYTES`) is dropped: our two
//! P100s carry different VBIOS versions, so the cold POST validates the image
//! structurally (`parse_into`) and bound-checks it against the PMU instead.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Truncated,
    BadPcir,
    UnsupportedImages,
    BadBit,
    MissingToken,
    BadPmuTable,
    MissingApplication,
    BadApplication,
    BadInitData,
}

impl Error {
    /// Stable number for bring-up notes (1-based, declaration order).
    pub const fn code(self) -> u32 {
        self as u32 + 1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region<'a> {
    pub logical: usize,
    pub physical: usize,
    pub bytes: &'a [u8],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PmuApplication<'a> {
    pub app_type: u8,
    pub target: u8,
    pub descriptor: Region<'a>,
    pub stored_size: u32,
    pub entry: u32,
    pub args: u32,
    pub boot_destination: u32,
    pub code_destination: u32,
    pub data_destination: u32,
    pub boot: Region<'a>,
    pub code: Region<'a>,
    pub data: Region<'a>,
}

/// Complete host-memory view needed by a future, separate GP100 loader.
/// No destination buffer is allocated or populated by this type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadPlan<'a> {
    pub legacy_bytes: usize,
    pub efi_bytes: usize,
    pub declared_end: usize,
    pub bit_offset: usize,
    pub pmu_table: Region<'a>,
    pub pre_os: PmuApplication<'a>,
    pub devinit: PmuApplication<'a>,
    pub tables: Region<'a>,
    /// DWORD-rounded ROM bytes consumed by Nouveau `pmu_data` for `tables`.
    pub tables_upload: Region<'a>,
    pub scripts: Region<'a>,
    /// DWORD-rounded ROM bytes consumed by Nouveau `pmu_data` for `scripts`.
    pub scripts_upload: Region<'a>,
}

impl LoadPlan<'_> {
    pub fn source_end(&self) -> usize {
        // One region at a time: an array of the eleven regions by value is 0x160 bytes, and
        // building its iterator compiled to a `memcpy` call, which the kernel object check
        // forbids.
        let end = |region: &Region<'_>| region.physical + region.bytes.len();
        let mut max = end(&self.pmu_table);
        for app in [&self.pre_os, &self.devinit] {
            max = max.max(end(&app.descriptor));
            max = max.max(end(&app.boot));
            max = max.max(end(&app.code));
            max = max.max(end(&app.data));
        }
        max = max.max(end(&self.tables_upload));
        max.max(end(&self.scripts_upload))
    }
}

fn slice(bytes: &[u8], at: usize, len: usize) -> Result<&[u8], Error> {
    bytes
        .get(at..at.checked_add(len).ok_or(Error::Truncated)?)
        .ok_or(Error::Truncated)
}

fn u16_at(bytes: &[u8], at: usize) -> Result<u16, Error> {
    let b = slice(bytes, at, 2)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32, Error> {
    let b = slice(bytes, at, 4)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[derive(Clone, Copy)]
struct Map<'a> {
    rom: &'a [u8],
    legacy: usize,
    efi: usize,
    end: usize,
}

impl<'a> Map<'a> {
    fn new(rom: &'a [u8]) -> Result<Self, Error> {
        let mut at = 0usize;
        let mut legacy = 0usize;
        let mut efi = 0usize;
        let mut count = 0usize;
        loop {
            if slice(rom, at, 2)? != b"\x55\xaa" {
                return Err(Error::BadPcir);
            }
            let pcir = at
                .checked_add(usize::from(u16_at(rom, at + 0x18)?))
                .ok_or(Error::Truncated)?;
            if slice(rom, pcir, 4)? != b"PCIR" || u16_at(rom, pcir + 4)? != 0x10de {
                return Err(Error::BadPcir);
            }
            let device = u16_at(rom, pcir + 6)?;
            let header = usize::from(u16_at(rom, pcir + 0x0a)?);
            let len = usize::from(u16_at(rom, pcir + 0x10)?)
                .checked_mul(512)
                .ok_or(Error::Truncated)?;
            if header < 0x16 || len == 0 || pcir + header > at + len {
                return Err(Error::BadPcir);
            }
            slice(rom, at, len)?;
            let kind = rom[pcir + 0x14];
            if count == 0 {
                if kind != 0 || device != 0x15f8 {
                    return Err(Error::UnsupportedImages);
                }
                legacy = len;
            } else if kind == 3 {
                efi = efi.checked_add(len).ok_or(Error::Truncated)?;
            } else {
                return Err(Error::UnsupportedImages);
            }
            at = at.checked_add(len).ok_or(Error::Truncated)?;
            count += 1;
            if rom[pcir + 0x15] & 0x80 != 0 {
                break;
            }
            if count >= 8 {
                return Err(Error::UnsupportedImages);
            }
        }
        Ok(Self {
            rom,
            legacy,
            efi,
            end: at,
        })
    }

    fn region(self, logical: usize, len: usize) -> Result<Region<'a>, Error> {
        let physical = if logical < self.legacy {
            if len > self.legacy - logical {
                return Err(Error::Truncated);
            }
            logical
        } else {
            let physical = logical.checked_add(self.efi).ok_or(Error::Truncated)?;
            if physical < self.end {
                return Err(Error::UnsupportedImages);
            }
            physical
        };
        Ok(Region {
            logical,
            physical,
            bytes: slice(self.rom, physical, len)?,
        })
    }
}

#[inline(always)]
fn application<'a>(
    map: Map<'a>,
    app_type: u8,
    target: u8,
    at: usize,
) -> Result<PmuApplication<'a>, Error> {
    let header = map.region(at, 0x30)?;
    let h = header.bytes;
    let stored = u32_at(h, 0)?;
    let boot_offset = u32_at(h, 0x18)?;
    let boot_end = u32_at(h, 0x1c)?;
    let boot_size = boot_end
        .checked_sub(boot_offset)
        .ok_or(Error::BadApplication)?;
    let code_size = u32_at(h, 0x20)?;
    let data_offset = u32_at(h, 0x24)?;
    let data_size = u32_at(h, 0x2c)?;
    let code_end = boot_size
        .checked_add(code_size)
        .ok_or(Error::BadApplication)?;
    let data_end = data_offset
        .checked_add(data_size)
        .ok_or(Error::BadApplication)?;
    if stored == 0
        || boot_size == 0
        || code_size == 0
        || data_size == 0
        || code_end > data_offset
        || code_end > stored
        || data_end > stored
    {
        return Err(Error::BadApplication);
    }
    let descriptor_len = 0x30usize
        .checked_add(stored as usize)
        .ok_or(Error::Truncated)?;
    let descriptor = map.region(at, descriptor_len)?;
    let payload = at.checked_add(0x30).ok_or(Error::Truncated)?;
    let boot = map.region(payload, boot_size as usize)?;
    let code = map.region(
        payload
            .checked_add(boot_size as usize)
            .ok_or(Error::Truncated)?,
        code_size as usize,
    )?;
    let data = map.region(
        payload
            .checked_add(data_offset as usize)
            .ok_or(Error::Truncated)?,
        data_size as usize,
    )?;
    let base = u32_at(h, 0x10)?;
    Ok(PmuApplication {
        app_type,
        target,
        descriptor,
        stored_size: stored,
        entry: u32_at(h, 8)?,
        args: u32_at(h, 0x0c)?,
        boot_destination: base.checked_add(boot_offset).ok_or(Error::BadApplication)?,
        code_destination: base.checked_add(boot_end).ok_or(Error::BadApplication)?,
        data_destination: u32_at(h, 0x28)?,
        boot,
        code,
        data,
    })
}

pub fn empty_plan(rom: &[u8]) -> LoadPlan<'_> {
    let region = Region {
        logical: 0,
        physical: 0,
        bytes: &rom[..0],
    };
    let app = PmuApplication {
        app_type: 0,
        target: 0,
        descriptor: region,
        stored_size: 0,
        entry: 0,
        args: 0,
        boot_destination: 0,
        code_destination: 0,
        data_destination: 0,
        boot: region,
        code: region,
        data: region,
    };
    LoadPlan {
        legacy_bytes: 0,
        efi_bytes: 0,
        declared_end: 0,
        bit_offset: 0,
        pmu_table: region,
        pre_os: app,
        devinit: app,
        tables: region,
        tables_upload: region,
        scripts: region,
        scripts_upload: region,
    }
}

#[inline(never)]
pub fn parse_into<'a>(rom: &'a [u8], out: &mut LoadPlan<'a>) -> Result<(), Error> {
    let map = Map::new(rom)?;
    let legacy = slice(rom, 0, map.legacy)?;
    let mut bit = None;
    for at in 0..legacy.len().saturating_sub(5) {
        if &legacy[at..at + 6] == b"\xff\xb8BIT\x00" {
            if bit.replace(at).is_some() {
                return Err(Error::BadBit);
            }
        }
    }
    let bit = bit.ok_or(Error::BadBit)?;
    let header = usize::from(*legacy.get(bit + 8).ok_or(Error::BadBit)?);
    let stride = usize::from(*legacy.get(bit + 9).ok_or(Error::BadBit)?);
    let count = usize::from(*legacy.get(bit + 10).ok_or(Error::BadBit)?);
    if header < 12 || stride < 6 || count == 0 {
        return Err(Error::BadBit);
    }
    slice(legacy, bit, header + stride * count)?;
    let mut p = None;
    let mut init = None;
    for index in 0..count {
        let at = bit + header + index * stride;
        let token = legacy[at];
        let version = legacy[at + 1];
        let size = usize::from(u16_at(legacy, at + 2)?);
        let pointer = usize::from(u16_at(legacy, at + 4)?);
        match (token, version) {
            (b'p', 2) if size >= 4 && p.replace(pointer).is_none() => {}
            (b'I', 1) if size >= 0x1c && init.replace(pointer).is_none() => {}
            (b'p' | b'I', _) => return Err(Error::BadBit),
            _ => {}
        }
    }
    let p = p.ok_or(Error::MissingToken)?;
    let init = init.ok_or(Error::MissingToken)?;
    let p = map.region(p, 4)?;
    let table_at = u32_at(p.bytes, 0)? as usize;
    let th = map.region(table_at, 4)?;
    let header = usize::from(th.bytes[1]);
    let stride = usize::from(th.bytes[2]);
    let count = usize::from(th.bytes[3]);
    if th.bytes[0] != 1 || header < 4 || stride < 6 || count == 0 {
        return Err(Error::BadPmuTable);
    }
    let table = map.region(table_at, header + stride * count)?;
    let mut pre_os = None;
    let mut devinit = None;
    for index in 0..count {
        let at = header + index * stride;
        let app_type = table.bytes[at];
        if app_type != 1 && app_type != 4 {
            continue;
        }
        let target = table.bytes[at + 1];
        let logical = u32_at(table.bytes, at + 2)? as usize;
        let app = application(map, app_type, target, logical)?;
        let slot = if app_type == 1 {
            &mut pre_os
        } else {
            &mut devinit
        };
        if slot.replace(app).is_some() {
            return Err(Error::MissingApplication);
        }
    }
    let init = map.region(init, 0x1c)?;
    let tables_at = usize::from(u16_at(init.bytes, 0x14)?);
    let tables_len = usize::from(u16_at(init.bytes, 0x16)?);
    let scripts_at = usize::from(u16_at(init.bytes, 0x18)?);
    let scripts_len = usize::from(u16_at(init.bytes, 0x1a)?);
    if tables_len == 0 || scripts_len == 0 {
        return Err(Error::BadInitData);
    }
    let tables = map.region(tables_at, tables_len)?;
    let scripts = map.region(scripts_at, scripts_len)?;
    let tables_upload = map.region(
        tables_at,
        tables_len.checked_add(3).ok_or(Error::Truncated)? & !3,
    )?;
    let scripts_upload = map.region(
        scripts_at,
        scripts_len.checked_add(3).ok_or(Error::Truncated)? & !3,
    )?;
    out.legacy_bytes = map.legacy;
    out.efi_bytes = map.efi;
    out.declared_end = map.end;
    out.bit_offset = bit;
    out.pmu_table = table;
    out.pre_os = pre_os.ok_or(Error::MissingApplication)?;
    out.devinit = devinit.ok_or(Error::MissingApplication)?;
    out.tables = tables;
    out.tables_upload = tables_upload;
    out.scripts = scripts;
    out.scripts_upload = scripts_upload;
    Ok(())
}

pub fn parse(rom: &[u8]) -> Result<LoadPlan<'_>, Error> {
    let mut out = empty_plan(rom);
    parse_into(rom, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    fn put16(b: &mut [u8], at: usize, v: u16) {
        b[at..at + 2].copy_from_slice(&v.to_le_bytes());
    }
    fn put32(b: &mut [u8], at: usize, v: u32) {
        b[at..at + 4].copy_from_slice(&v.to_le_bytes());
    }
    fn image(b: &mut [u8], at: usize, len: usize, kind: u8, last: bool) {
        b[at..at + 2].copy_from_slice(b"\x55\xaa");
        put16(b, at + 0x18, 0x40);
        b[at + 0x40..at + 0x44].copy_from_slice(b"PCIR");
        put16(b, at + 0x44, 0x10de);
        put16(b, at + 0x46, 0x15f8);
        put16(b, at + 0x4a, 0x16);
        put16(b, at + 0x50, (len / 512) as u16);
        b[at + 0x54] = kind;
        b[at + 0x55] = if last { 0x80 } else { 0 };
    }
    fn fixture() -> [u8; 0x1000] {
        let mut b = [0u8; 0x1000];
        image(&mut b, 0, 0x400, 0, false);
        image(&mut b, 0x400, 0x200, 3, true);
        let bit = 0x100;
        b[bit..bit + 6].copy_from_slice(b"\xff\xb8BIT\x00");
        b[bit + 8..bit + 11].copy_from_slice(&[12, 6, 2]);
        b[bit + 12..bit + 14].copy_from_slice(b"p\x02");
        put16(&mut b, bit + 14, 4);
        put16(&mut b, bit + 16, 0x180);
        b[bit + 18..bit + 20].copy_from_slice(b"I\x01");
        put16(&mut b, bit + 20, 0x1c);
        put16(&mut b, bit + 22, 0x1a0);
        put32(&mut b, 0x180, 0x400);
        put16(&mut b, 0x1b4, 0x700);
        put16(&mut b, 0x1b6, 8);
        put16(&mut b, 0x1b8, 0x708);
        put16(&mut b, 0x1ba, 8);
        b[0x600..0x604].copy_from_slice(&[1, 4, 6, 2]);
        b[0x604..0x606].copy_from_slice(&[1, 1]);
        put32(&mut b, 0x606, 0x480);
        b[0x60a..0x60c].copy_from_slice(&[4, 1]);
        put32(&mut b, 0x60c, 0x580);
        for (logical, fill) in [(0x480usize, 0x11u8), (0x580, 0x22)] {
            let p = logical + 0x200;
            put32(&mut b, p, 0x90);
            put32(&mut b, p + 8, 0x10);
            put32(&mut b, p + 0xc, 0x20);
            put32(&mut b, p + 0x1c, 0x20);
            put32(&mut b, p + 0x20, 0x20);
            put32(&mut b, p + 0x24, 0x40);
            put32(&mut b, p + 0x28, 0x80);
            put32(&mut b, p + 0x2c, 0x20);
            b[p + 0x30..p + 0xb0].fill(fill);
        }
        b[0x900..0x908].copy_from_slice(b"TABLE123");
        b[0x908..0x910].copy_from_slice(b"SCRIPT12");
        b
    }
    #[test]
    fn creates_two_in_memory_apps_across_final_efi() {
        let b = fixture();
        let p = parse(&b).unwrap();
        assert_eq!(
            (p.legacy_bytes, p.efi_bytes, p.declared_end),
            (0x400, 0x200, 0x600)
        );
        assert_eq!(
            (p.pre_os.app_type, p.pre_os.descriptor.physical),
            (1, 0x680)
        );
        assert_eq!(
            (p.devinit.app_type, p.devinit.descriptor.physical),
            (4, 0x780)
        );
        assert_eq!((p.tables.physical, p.scripts.physical), (0x900, 0x908));
    }
    #[test]
    fn rejects_gp104_identity_in_legacy_pcir() {
        let mut b = fixture();
        put16(&mut b, 0x46, 0x1b87);
        assert_eq!(parse(&b), Err(Error::UnsupportedImages));
    }

    #[test]
    fn rejects_truncation_and_segment_escape() {
        let b = fixture();
        assert_eq!(parse(&b[..0x90f]), Err(Error::Truncated));
        let mut b = fixture();
        put32(&mut b, 0x780, 0x50);
        assert_eq!(parse(&b), Err(Error::BadApplication));
    }

    #[test]
    fn rejects_short_or_duplicate_tokens() {
        let mut b = fixture();
        put16(&mut b, 0x114, 0x1b); // 'I' length below Nouveau's 0x1c
        assert_eq!(parse(&b), Err(Error::BadBit));
        let mut b = fixture();
        b[0x200..0x206].copy_from_slice(b"\xff\xb8BIT\x00"); // second BIT header
        assert_eq!(parse(&b), Err(Error::BadBit));
    }

    #[test]
    fn error_codes_are_one_based() {
        assert_eq!(Error::Truncated.code(), 1);
        assert_eq!(Error::BadInitData.code(), 9);
    }
}
