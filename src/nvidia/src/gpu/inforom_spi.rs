//! Real InfoROM SPI/PROM scanner and live parser (`OBJINFOROM` + ECC `PBL`/`RRL`).
//!
//! Locates the InfoROM partition inside a GPU's SPI flash (`NV_PROM_DATA` at BAR0 `0x300000`,
//! or an acquired VBIOS/SPI image) by walking PCI expansion ROM images (`0x55 0xaa` / `PCIR`)
//! and scanning for valid InfoROM object headers (`ROM` directory, `IMG`, `OBD`, `OEM`, `ECC`,
//! `PBL`, `RRL`, `PWR`, `BBX`) verified with `_nv037353rm` two's-complement 8-bit checksums.

use crate::gpu::registers::RegisterIo;
use crate::gpu::vbios_devinit::{
    inforom_validate_object_header, inforom_verify_checksum, parse_inforom_directory,
    parse_inforom_ecc, parse_inforom_header, parse_inforom_img, parse_inforom_obd,
    parse_inforom_oem, parse_inforom_pbl, parse_inforom_pbl_entries, parse_inforom_pwr,
    parse_inforom_rrl, InfoRomEcc, InfoRomImg, InfoRomObd, InfoRomOem, InfoRomPbl, InfoRomPwr,
    InfoRomRrl, INFOROM_PBL_MAX_ENTRIES,
};

/// Base of the BAR0 PROM window (`NV_PROM_DATA`).
pub const NV_PROM_DATA_BASE: usize = 0x0030_0000;
/// Maximum PROM window size exposed at `NV_PROM_DATA` (1 MiB).
pub const NV_PROM_WINDOW_BYTES: usize = 0x0010_0000;
/// `NV_PMGR_ROM_ADDR_OFFSET` (relocates the 1 MiB PROM window in 4 KiB units).
pub const NV_PMGR_ROM_ADDR_OFFSET: usize = 0x0000_1080;

/// Compact per-GPU live InfoROM snapshot populated from SPI/PROM flash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LiveInfoRom {
    pub valid: bool,
    pub rom_offset: u32,
    pub object_count: u8,
    pub img: Option<InfoRomImg>,
    pub obd: Option<InfoRomObd>,
    pub oem: Option<InfoRomOem>,
    pub ecc: Option<InfoRomEcc>,
    pub pbl: Option<InfoRomPbl>,
    pub rrl: Option<InfoRomRrl>,
    pub pwr: Option<InfoRomPwr>,
    pub bbx_present: bool,
    pub bbx_version: u8,
    pub bbx_subversion: u8,
}

impl LiveInfoRom {
    pub const fn empty() -> Self {
        Self {
            valid: false,
            rom_offset: 0,
            object_count: 0,
            img: None,
            obd: None,
            oem: None,
            ecc: None,
            pbl: None,
            rrl: None,
            pwr: None,
            bbx_present: false,
            bbx_version: 0,
            bbx_subversion: 0,
        }
    }

    /// Resets every field in place without triggering bulk `memset`/`memcpy` in `no_std` kernel builds.
    #[inline(never)]
    pub fn clear(&mut self) {
        self.valid = false;
        self.rom_offset = 0;
        self.object_count = 0;
        let _ = self.img.take();
        let _ = self.obd.take();
        let _ = self.oem.take();
        let _ = self.ecc.take();
        let _ = self.pbl.take();
        let _ = self.rrl.take();
        let _ = self.pwr.take();
        self.bbx_present = false;
        self.bbx_version = 0;
        self.bbx_subversion = 0;
    }

    /// Formats `IMG` version into a 16-byte NUL-terminated buffer (`"G503.0203.00.04\0"`).
    pub fn format_image_version(&self, out: &mut [u8; 16]) -> bool {
        let img = match self.img {
            Some(v) => v,
            None => return false,
        };
        let mut i = 0usize;
        while i < 16 {
            out[i] = img.version_str[i];
            i += 1;
        }
        out[15] = 0;
        out[0] != 0
    }

    /// Total retired pages from `PBL` (if present).
    pub const fn retired_page_count(&self) -> u32 {
        match self.pbl {
            Some(p) => p.retired_count as u32,
            None => 0,
        }
    }

    /// Valid row-remapping entries from `RRL` (if present).
    pub const fn remapped_row_count(&self) -> u32 {
        match self.rrl {
            Some(r) => r.valid_entries,
            None => 0,
        }
    }
}

/// Walks chained PCI expansion ROM images (`0x55 0xaa` + `PCIR`) to find the byte offset
/// immediately following the last PCI ROM image (where NVIDIA places the InfoROM / IFR).
pub fn find_post_pci_rom_offset(rom: &[u8]) -> usize {
    let mut off = 0usize;
    let mut images = 0usize;
    while off + 0x20 <= rom.len() && images < 16 {
        if rom[off] != 0x55 || rom[off + 1] != 0xaa {
            break;
        }
        let pcir_rel = u16::from_le_bytes([rom[off + 0x18], rom[off + 0x19]]) as usize;
        let pcir = off.saturating_add(pcir_rel);
        if pcir + 0x18 > rom.len() {
            break;
        }
        if &rom[pcir..pcir + 4] != b"PCIR" {
            break;
        }
        let image_blocks = u16::from_le_bytes([rom[pcir + 0x10], rom[pcir + 0x11]]) as usize;
        let indicator = rom[pcir + 0x15];
        if image_blocks == 0 {
            break;
        }
        off = off.saturating_add(image_blocks.saturating_mul(512));
        images += 1;
        if (indicator & 0x80) != 0 {
            break;
        }
    }
    off
}

/// Parses an InfoROM image from a full ROM/SPI byte slice.
///
/// First locates the `ROM` directory object (starting at the post-PCI-ROM boundary, aligned to
/// 256-byte pages, with a fallback scan across the image), verifies its checksum, then parses
/// every referenced object (`IMG`, `OBD`, `OEM`, `ECC`, `PBL`, `RRL`, `PWR`, `BBX`).
pub fn scan_inforom_from_bytes(rom: &[u8]) -> LiveInfoRom {
    let mut info = LiveInfoRom::empty();
    if rom.len() < 16 {
        return info;
    }

    let start_hint = find_post_pci_rom_offset(rom);
    let mut rom_dir_off: Option<usize> = None;

    // Pass 1: probe starting from post-PCI-ROM boundary in 256-byte steps.
    let mut off = start_hint & !0xffusize;
    while off + 16 <= rom.len() {
        if &rom[off..off + 3] == b"ROM" {
            let sz = u16::from_le_bytes([rom[off + 5], rom[off + 6]]) as usize;
            if sz >= 16 && off + sz <= rom.len() && inforom_verify_checksum(&rom[off..off + sz]) {
                rom_dir_off = Some(off);
                break;
            }
        }
        off += 256;
    }

    // Pass 2: if not found after PCI ROM, scan from offset 0 in 256-byte steps (for raw
    // InfoROM partitions or JFS images).
    if rom_dir_off.is_none() {
        let mut scan = 0usize;
        while scan + 16 <= rom.len() {
            if &rom[scan..scan + 3] == b"ROM" {
                let sz = u16::from_le_bytes([rom[scan + 5], rom[scan + 6]]) as usize;
                if sz >= 16
                    && scan + sz <= rom.len()
                    && inforom_verify_checksum(&rom[scan..scan + sz])
                {
                    rom_dir_off = Some(scan);
                    break;
                }
            }
            scan += 256;
        }
    }

    let dir_base = match rom_dir_off {
        Some(o) => o,
        None => return info,
    };

    let dir = match parse_inforom_directory(&rom[dir_base..]) {
        Ok(d) => d,
        Err(_) => return info,
    };

    info.valid = true;
    info.rom_offset = dir_base as u32;
    info.object_count = dir.count;

    let mut i = 0usize;
    while i < dir.count as usize && i < dir.entries.len() {
        let entry = dir.entries[i];
        let obj_off = dir_base.saturating_add(entry.offset as usize);
        if obj_off + 8 <= rom.len() {
            let slice = &rom[obj_off..];
            match &entry.object_type {
                b"IMG" => {
                    if let Ok(v) = parse_inforom_img(slice) {
                        info.img = Some(v);
                    }
                }
                b"OBD" => {
                    if let Ok(v) = parse_inforom_obd(slice) {
                        info.obd = Some(v);
                    }
                }
                b"OEM" => {
                    if let Ok(v) = parse_inforom_oem(slice) {
                        info.oem = Some(v);
                    }
                }
                b"ECC" => {
                    if let Ok(v) = parse_inforom_ecc(slice) {
                        info.ecc = Some(v);
                    }
                }
                b"PBL" => {
                    if let Ok(v) = parse_inforom_pbl(slice) {
                        info.pbl = Some(v);
                    }
                }
                b"RRL" => {
                    if let Ok(v) = parse_inforom_rrl(slice) {
                        info.rrl = Some(v);
                    }
                }
                b"PWR" => {
                    if let Ok(v) = parse_inforom_pwr(slice) {
                        info.pwr = Some(v);
                    }
                }
                b"BBX" => {
                    let sz = u16::from_le_bytes([slice[5], slice[6]]) as usize;
                    if &slice[0..3] == b"BBX"
                        && sz >= 8
                        && sz <= slice.len()
                        && inforom_verify_checksum(&slice[..sz])
                    {
                        info.bbx_present = true;
                        info.bbx_version = slice[3];
                        info.bbx_subversion = slice[4];
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }

    info
}

/// Reads a bounded InfoROM object directly from BAR0 `NV_PROM_DATA` (`0x300000 + offset`)
/// into a small stack buffer (`<= 512` bytes) to keep kernel stack usage under 1 KiB.
pub fn read_prom_bytes<R: RegisterIo>(regs: &mut R, prom_offset: usize, out: &mut [u8]) -> bool {
    if prom_offset.saturating_add(out.len()) > NV_PROM_WINDOW_BYTES {
        return false;
    }
    let mut i = 0usize;
    while i < out.len() {
        let word_off = (prom_offset + i) & !3usize;
        let word = match regs.read32((NV_PROM_DATA_BASE + word_off) as u32) {
            Ok(w) => w,
            Err(_) => return false,
        };
        let bytes = word.to_le_bytes();
        let lane = (prom_offset + i) & 3usize;
        out[i] = bytes[lane];
        i += 1;
    }
    true
}

/// Reusable caller-owned scratch storage for `scan_inforom_from_prom_with_scratch`.
/// Keeping the 256-byte directory buffer, 1536-byte object buffer (large enough for
/// 1040B `PBL` v2.00 and 1292B `PBL` v3.00 objects), decoded `PBL` page lists, and
/// `LiveInfoRom` output in static/heap scratch eliminates kernel stack usage and
/// avoids compiler `memset` calls on large stack arrays (#1683).
pub struct InfoRomScanScratch {
    pub info: LiveInfoRom,
    pub dir_buf: [u8; 256],
    pub obj_buf: [u8; 1536],
    pub pbl_ecc_on_pages: [u32; INFOROM_PBL_MAX_ENTRIES],
    pub pbl_ecc_off_pages: [u32; INFOROM_PBL_MAX_ENTRIES],
    pub pbl_sources: [u8; INFOROM_PBL_MAX_ENTRIES],
    pub pbl_entry_count: usize,
}

impl InfoRomScanScratch {
    pub const fn new() -> Self {
        Self {
            info: LiveInfoRom::empty(),
            dir_buf: [0u8; 256],
            obj_buf: [0u8; 1536],
            pbl_ecc_on_pages: [0u32; INFOROM_PBL_MAX_ENTRIES],
            pbl_ecc_off_pages: [0u32; INFOROM_PBL_MAX_ENTRIES],
            pbl_sources: [0u8; INFOROM_PBL_MAX_ENTRIES],
            pbl_entry_count: 0,
        }
    }
}

impl Default for InfoRomScanScratch {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(never)]
fn find_prom_dir_base_with_buf<R: RegisterIo>(
    regs: &mut R,
    hdr_buf: &mut [u8; 256],
) -> Option<(usize, usize)> {
    let mut off = 0usize;
    while off + 16 <= NV_PROM_WINDOW_BYTES {
        let w0 = regs.read32((NV_PROM_DATA_BASE + off) as u32).ok()?;
        if (w0 & 0x00ff_ffff) == 0x004d_4f52 {
            let w1 = regs.read32((NV_PROM_DATA_BASE + off + 4) as u32).ok()?;
            let sz = ((w1 >> 8) & 0xffff) as usize;
            if sz >= 16
                && sz <= hdr_buf.len()
                && off + sz <= NV_PROM_WINDOW_BYTES
                && read_prom_bytes(regs, off, &mut hdr_buf[..sz])
                && inforom_verify_checksum(&hdr_buf[..sz])
            {
                return Some((off, sz));
            }
        }
        off += 256;
    }
    None
}

use crate::le::idx::copy as copy_bytes_novecc;

#[inline(never)]
fn parse_prom_object_with_buf<R: RegisterIo>(
    regs: &mut R,
    obj_off: usize,
    tag: &[u8; 3],
    obj_buf: &mut [u8],
    info: &mut LiveInfoRom,
    mut pbl_out: Option<(
        &mut [u32; INFOROM_PBL_MAX_ENTRIES],
        &mut [u32; INFOROM_PBL_MAX_ENTRIES],
        &mut [u8; INFOROM_PBL_MAX_ENTRIES],
        &mut usize,
    )>,
) {
    let mut hdr = [0u8; 8];
    if !read_prom_bytes(regs, obj_off, &mut hdr) || &hdr[0..3] != tag {
        return;
    }
    let obj_sz = u16::from_le_bytes([hdr[5], hdr[6]]) as usize;
    if obj_sz < 8
        || obj_sz > obj_buf.len()
        || !read_prom_bytes(regs, obj_off, &mut obj_buf[..obj_sz])
    {
        return;
    }
    let slice = &obj_buf[..obj_sz];
    match tag {
        b"IMG" => {
            if let Ok(v) = parse_inforom_img(slice) {
                info.img = Some(v);
            }
        }
        b"OBD" => {
            if let Ok(header) = parse_inforom_header(slice) {
                if &header.object_type == b"OBD" && header.size >= 128 && slice.len() >= 72 {
                    let build_date = u32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]);
                    let dst = info.obd.insert(InfoRomObd {
                        header,
                        build_date,
                        marketing_name: [core::hint::black_box(0u8); 24],
                        serial_number: [core::hint::black_box(0u8); 16],
                        part_number: [core::hint::black_box(0u8); 20],
                    });
                    copy_bytes_novecc(&mut dst.marketing_name, &slice[12..36]);
                    copy_bytes_novecc(&mut dst.serial_number, &slice[36..52]);
                    copy_bytes_novecc(&mut dst.part_number, &slice[52..72]);
                }
            }
        }
        b"OEM" => {
            if let Ok(header) = parse_inforom_header(slice) {
                if inforom_validate_object_header(b"OEM", 512, slice) == nv_rs_abi::NvStatus::OK
                    && slice.len() >= 72
                {
                    let dst = info.oem.insert(InfoRomOem {
                        header,
                        oem_info_prefix: [core::hint::black_box(0u8); 64],
                        payload_len: 504,
                    });
                    copy_bytes_novecc(&mut dst.oem_info_prefix, &slice[8..72]);
                }
            }
        }
        b"ECC" => {
            if let Ok(v) = parse_inforom_ecc(slice) {
                info.ecc = Some(v);
            }
        }
        b"PBL" => {
            if let Ok(v) = parse_inforom_pbl(slice) {
                info.pbl = Some(v);
            }
            if let Some((ecc_on, ecc_off, sources, count_out)) = pbl_out.take() {
                if let Ok((_, n)) = parse_inforom_pbl_entries(slice, ecc_on, ecc_off, sources) {
                    *count_out = n;
                }
            }
        }
        b"RRL" => {
            if let Ok(v) = parse_inforom_rrl(slice) {
                info.rrl = Some(v);
            }
        }
        b"PWR" => {
            if let Ok(v) = parse_inforom_pwr(slice) {
                info.pwr = Some(v);
            }
        }
        b"BBX" if inforom_verify_checksum(slice) => {
            info.bbx_present = true;
            info.bbx_version = slice[3];
            info.bbx_subversion = slice[4];
        }
        _ => {}
    }
}

/// Scans live BAR0 `NV_PROM_DATA` (`0x300000..0x3fffff`) for the InfoROM `ROM` directory
/// using caller-owned scratch storage (zero heap, minimal kernel stack, zero `memset`/`memcpy`).
#[inline(never)]
pub fn scan_inforom_from_prom_with_scratch<R: RegisterIo>(
    regs: &mut R,
    scratch: &mut InfoRomScanScratch,
) {
    scratch.info.clear();
    scratch.pbl_entry_count = 0;
    let (base, dir_sz) = match find_prom_dir_base_with_buf(regs, &mut scratch.dir_buf) {
        Some(v) => v,
        None => return,
    };

    if !read_prom_bytes(regs, base, &mut scratch.dir_buf[..dir_sz])
        || !inforom_verify_checksum(&scratch.dir_buf[..dir_sz])
        || dir_sz < 14
        || &scratch.dir_buf[0..3] != b"ROM"
    {
        return;
    }

    scratch.info.valid = true;
    scratch.info.rom_offset = base as u32;
    let mut count = 0u8;
    let mut pos = 14usize;
    while pos + 5 <= dir_sz && (count as usize) < 19 {
        let tag = [
            scratch.dir_buf[pos],
            scratch.dir_buf[pos + 1],
            scratch.dir_buf[pos + 2],
        ];
        if tag == [0, 0, 0] || tag == [0xff, 0xff, 0xff] {
            break;
        }
        let rel_off = u16::from_le_bytes([scratch.dir_buf[pos + 3], scratch.dir_buf[pos + 4]]);
        let obj_off = base.saturating_add(rel_off as usize);
        parse_prom_object_with_buf(
            regs,
            obj_off,
            &tag,
            &mut scratch.obj_buf,
            &mut scratch.info,
            Some((
                &mut scratch.pbl_ecc_on_pages,
                &mut scratch.pbl_ecc_off_pages,
                &mut scratch.pbl_sources,
                &mut scratch.pbl_entry_count,
            )),
        );
        count += 1;
        pos += 5;
    }
    scratch.info.object_count = count;
}

/// Scans live BAR0 `NV_PROM_DATA` (`0x300000..0x3fffff`) for the InfoROM `ROM` directory
/// without allocating heap memory or exceeding the 1,024-byte kernel stack budget.
#[inline(never)]
pub fn scan_inforom_from_prom_into<R: RegisterIo>(regs: &mut R, info: &mut LiveInfoRom) {
    let mut dir_buf = [0u8; 256];
    let mut obj_buf = [0u8; 512];
    info.clear();
    let (base, dir_sz) = match find_prom_dir_base_with_buf(regs, &mut dir_buf) {
        Some(v) => v,
        None => return,
    };
    if !read_prom_bytes(regs, base, &mut dir_buf[..dir_sz])
        || !inforom_verify_checksum(&dir_buf[..dir_sz])
        || dir_sz < 14
        || &dir_buf[0..3] != b"ROM"
    {
        return;
    }
    info.valid = true;
    info.rom_offset = base as u32;
    let mut count = 0u8;
    let mut pos = 14usize;
    while pos + 5 <= dir_sz && (count as usize) < 19 {
        let tag = [dir_buf[pos], dir_buf[pos + 1], dir_buf[pos + 2]];
        if tag == [0, 0, 0] || tag == [0xff, 0xff, 0xff] {
            break;
        }
        let rel_off = u16::from_le_bytes([dir_buf[pos + 3], dir_buf[pos + 4]]);
        let obj_off = base.saturating_add(rel_off as usize);
        parse_prom_object_with_buf(regs, obj_off, &tag, &mut obj_buf, info, None);
        count += 1;
        pos += 5;
    }
    info.object_count = count;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::vbios_devinit::inforom_calculate_checksum;

    fn finish_obj(buf: &mut [u8], tag: &[u8; 3], ver: u8, sub: u8) {
        buf[0..3].copy_from_slice(tag);
        buf[3] = ver;
        buf[4] = sub;
        let sz = buf.len() as u16;
        buf[5..7].copy_from_slice(&sz.to_le_bytes());
        buf[7] = 0;
        buf[7] = inforom_calculate_checksum(buf);
    }

    #[test]
    fn scans_inforom_directory_img_obd_pbl_rrl_bbx() {
        let mut rom = [0u8; 2048];
        // Fake 512-byte PCI ROM image at offset 0.
        rom[0] = 0x55;
        rom[1] = 0xaa;
        rom[0x18] = 0x1c;
        rom[0x1c..0x20].copy_from_slice(b"PCIR");
        rom[0x2c..0x2e].copy_from_slice(&1u16.to_le_bytes()); // 1 * 512B
        rom[0x31] = 0x80; // last image
        assert_eq!(find_post_pci_rom_offset(&rom), 512);

        // Place ROM directory at offset 512 (0x40-byte v1.00 ROM directory; entries start at +0x0e).
        let dir_base = 512;
        let mut dir = [0u8; 0x40];
        dir[0x0e..0x11].copy_from_slice(b"IMG");
        dir[0x11..0x13].copy_from_slice(&64u16.to_le_bytes());
        dir[0x13..0x16].copy_from_slice(b"PBL");
        dir[0x16..0x18].copy_from_slice(&128u16.to_le_bytes());
        dir[0x18..0x1b].copy_from_slice(b"BBX");
        dir[0x1b..0x1d].copy_from_slice(&192u16.to_le_bytes());
        finish_obj(&mut dir, b"ROM", 1, 0);
        rom[dir_base..dir_base + dir.len()].copy_from_slice(&dir);

        let mut img = [0u8; 64];
        img[8..23].copy_from_slice(b"G503.0203.00.04");
        finish_obj(&mut img, b"IMG", 1, 0);
        rom[dir_base + 64..dir_base + 128].copy_from_slice(&img);

        let mut pbl = [0u8; 64];
        pbl[8] = 16; // page_size_log2 = 16 (64 KiB)
        pbl[9] = 2; // 2 retired pages
        finish_obj(&mut pbl, b"PBL", 2, 1);
        rom[dir_base + 128..dir_base + 192].copy_from_slice(&pbl);

        let mut bbx = [0u8; 32];
        finish_obj(&mut bbx, b"BBX", 1, 0);
        rom[dir_base + 192..dir_base + 224].copy_from_slice(&bbx);

        let parsed = scan_inforom_from_bytes(&rom);
        assert!(parsed.valid);
        assert_eq!(parsed.rom_offset, 512);
        assert!(parsed.img.is_some());
        assert!(parsed.pbl.is_some());
        assert!(parsed.bbx_present);
        assert_eq!(parsed.bbx_version, 1);
        let mut ver = [0u8; 16];
        assert!(parsed.format_image_version(&mut ver));
        assert_eq!(&ver[..15], b"G503.0203.00.04");
    }

    #[test]
    fn prom_scan_handles_unaligned_object_offsets_and_rejects_mismatched_bbx_tag() {
        struct AlignedPromIo {
            rom: [u8; 2048],
        }
        impl RegisterIo for AlignedPromIo {
            fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
                assert_eq!(offset & 3, 0, "BAR0 PROM read must be 4-byte aligned");
                let rel = (offset as usize).saturating_sub(NV_PROM_DATA_BASE);
                if rel + 4 > self.rom.len() {
                    return Ok(0);
                }
                Ok(u32::from_le_bytes([
                    self.rom[rel],
                    self.rom[rel + 1],
                    self.rom[rel + 2],
                    self.rom[rel + 3],
                ]))
            }
            fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), nv_rs_abi::NvStatus> {
                Ok(())
            }
        }

        let mut io = AlignedPromIo { rom: [0u8; 2048] };
        let dir_base = 256;
        let mut dir = [0u8; 0x40];
        // Place IMG at an unaligned relative offset (+65) and a mismatched tag at BBX (+160).
        dir[0x0e..0x11].copy_from_slice(b"IMG");
        dir[0x11..0x13].copy_from_slice(&65u16.to_le_bytes());
        dir[0x13..0x16].copy_from_slice(b"BBX");
        dir[0x16..0x18].copy_from_slice(&160u16.to_le_bytes());
        finish_obj(&mut dir, b"ROM", 1, 0);
        io.rom[dir_base..dir_base + dir.len()].copy_from_slice(&dir);

        let mut img = [0u8; 64];
        img[8..23].copy_from_slice(b"G503.0203.00.04");
        finish_obj(&mut img, b"IMG", 1, 0);
        io.rom[dir_base + 65..dir_base + 65 + 64].copy_from_slice(&img);

        let mut wrong = [0u8; 32];
        finish_obj(&mut wrong, b"FOO", 1, 0);
        io.rom[dir_base + 160..dir_base + 192].copy_from_slice(&wrong);

        let mut parsed = LiveInfoRom::empty();
        scan_inforom_from_prom_into(&mut io, &mut parsed);
        assert!(parsed.valid);
        assert!(parsed.img.is_some());
        assert!(!parsed.bbx_present);

        let byte_parsed = scan_inforom_from_bytes(&io.rom);
        assert!(!byte_parsed.bbx_present);
    }

    #[test]
    fn scans_full_size_pbl_v3_from_prom_scratch() {
        struct PromMem {
            rom: [u8; 4096],
        }
        impl RegisterIo for PromMem {
            fn read32(&mut self, offset: u32) -> Result<u32, nv_rs_abi::NvStatus> {
                let rel = (offset as usize).saturating_sub(NV_PROM_DATA_BASE);
                if rel + 4 > self.rom.len() {
                    return Ok(0);
                }
                Ok(u32::from_le_bytes([
                    self.rom[rel],
                    self.rom[rel + 1],
                    self.rom[rel + 2],
                    self.rom[rel + 3],
                ]))
            }
            fn write32(&mut self, _offset: u32, _value: u32) -> Result<(), nv_rs_abi::NvStatus> {
                Ok(())
            }
        }

        let mut io = PromMem { rom: [0u8; 4096] };
        let dir_base = 256;
        let mut dir = [0u8; 0x40];
        dir[0x0e..0x11].copy_from_slice(b"PBL");
        dir[0x11..0x13].copy_from_slice(&0x40u16.to_le_bytes());
        finish_obj(&mut dir, b"ROM", 1, 0);
        io.rom[dir_base..dir_base + dir.len()].copy_from_slice(&dir);

        // Full 1292-byte PBL v3.00 ("3s2bwb3b128q64d1b"), exceeding the old 512B buffer cap (#1683).
        let mut pbl = [0u8; 1292];
        pbl[8] = 12; // 4 KiB
        pbl[9] = 2; // 2 retired pages (1 SBE + 1 DBE)
        pbl[10] = 64; // max entries
                      // ECC-on entries at +11 + 8*i; ECC-off entries at +11 + 512 + 8*i (bits[31:29]=source).
        let on0: u64 = 0x0012_3456;
        let on1: u64 = 0x0023_4567;
        let off0: u64 = (1u64 << 29) | 0x0011_0001; // SBE
        let off1: u64 = (2u64 << 29) | 0x0022_0002; // DBE
        pbl[11..19].copy_from_slice(&on0.to_le_bytes());
        pbl[19..27].copy_from_slice(&on1.to_le_bytes());
        pbl[523..531].copy_from_slice(&off0.to_le_bytes());
        pbl[531..539].copy_from_slice(&off1.to_le_bytes());
        finish_obj(&mut pbl, b"PBL", 3, 0);
        io.rom[dir_base + 0x40..dir_base + 0x40 + pbl.len()].copy_from_slice(&pbl);

        let mut scratch = InfoRomScanScratch::new();
        scan_inforom_from_prom_with_scratch(&mut io, &mut scratch);
        assert!(scratch.info.valid);
        assert_eq!(scratch.pbl_entry_count, 2);
        assert_eq!(scratch.pbl_ecc_on_pages[0], 0x0012_3456);
        assert_eq!(scratch.pbl_ecc_on_pages[1], 0x0023_4567);
        assert_eq!(scratch.pbl_ecc_off_pages[0], 0x0011_0001);
        assert_eq!(scratch.pbl_ecc_off_pages[1], 0x0022_0002);
        assert_eq!(scratch.pbl_sources[0], 1);
        assert_eq!(scratch.pbl_sources[1], 2);
    }
}
