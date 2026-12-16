//! GP100 InfoROM reader: the flash file system behind the PROM window.
//!
//! On the Tesla P100 PCIe 16 GB the InfoROM objects are not stored as flat objects, as
//! the `inforom_spi` scanner expects, but in a small block file system that NVIDIA's
//! driver reads through the PROM window (`NV_PROM_DATA`, BAR0 `0x300000`). The layout
//! below is what a kernel mmiotrace of NVIDIA's driver and the bytes it read show on
//! two such cards: the driver reads the 16-byte header of every block, then the
//! payloads of the blocks it needs. Nothing here writes a register.
//!
//! - The area starts with a 128-byte block holding the magic `"JFFS"`, the dword 2
//!   and the area size in bytes (0x8000 on both cards).
//! - Every further 128-byte block is a 16-byte header plus up to 112 payload bytes:
//!   - byte 0: state. 0xff is free; bit 1 set means the block is current (0x02,
//!     0x06, 0x0e seen); 0x04 and 0x00 are superseded blocks.
//!   - bytes 1..4: the object tag (`IMG`, `OBD`, `ECC`, ...);
//!   - bytes 4..6: the offset of the payload in the object (little endian);
//!   - byte 6: the payload length; byte 7: a sequence number (a newer copy of
//!     the same chunk has a higher one, modulo 256);
//!   - byte 8: a checksum. The 128 bytes of a current block sum to 0 modulo 256.
//! - Joining the current chunks of a tag gives the object as open-gpu-kernel-modules
//!   `ifrstruct.h` describes it (`INFOROM_IMG_OBJECT_V1_00`,
//!   `INFOROM_OBD_OBJECT_V1_XX`), starting with the 8-byte object header (tag,
//!   version, subversion, size). The object checksum byte is not kept up to date in
//!   this format; the block checksums replace it.
//!
//! NVIDIA's driver toggles bit 0 of BAR0 `0xe208` around its reads, which moves the
//! window by 0xa00 bytes; the content is the same, so this reader uses the default
//! view and touches no register. The area sits at a different window offset on each
//! of the two cards, so the reader looks for the magic instead of a fixed offset.

/// BAR0 offset of the PROM window (`NV_PROM_DATA`).
pub const PROM_BASE: u64 = 0x30_0000;
/// Size of the PROM window.
const PROM_WINDOW: u32 = 0x10_0000;
/// File system block size.
const BLOCK: u32 = 0x80;
/// Block header size.
const BLOCK_HEADER: u32 = 16;
/// `"JFFS"` read as a little-endian dword.
const MAGIC: u32 = u32::from_le_bytes(*b"JFFS");
/// Largest area accepted (both P100s use 0x8000).
const MAX_AREA: u32 = 0x1_0000;
/// Object headers kept for `GET_INFOROM_OBJECT_VERSION`.
pub const MAX_OBJECTS: usize = 16;
/// `INFOROM_IMG_OBJECT_V1_00_PACKED_SIZE`.
pub const IMG_SIZE: usize = 64;
/// `INFOROM_OBD_OBJECT_V1_XX_PACKED_SIZE`.
pub const OBD_SIZE: usize = 128;
/// Most chunks one object may have (OBD has two on the P100).
const MAX_CHUNKS: usize = 8;

/// Version of one object, from its 8-byte object header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObjectVersion {
    pub tag: [u8; 3],
    pub version: u8,
    pub subversion: u8,
}

/// What the GP100 InfoROM gives `nvidia-smi`: the IMG and OBD objects and the
/// header versions of every object. `PartialEq` is written out so that comparing two
/// (inside `GpuFacts`) never becomes a `memcmp`/`bcmp` call in the kernel object.
#[derive(Clone, Copy, Debug, Eq)]
pub struct Gp100InfoRom {
    /// The file system was found.
    pub found: bool,
    /// PROM-window offset and size of the area (0 when not found).
    pub area: u32,
    pub area_size: u32,
    /// `INFOROM_IMG_OBJECT_V1_00`; meaningful only when `img_valid`.
    pub img: [u8; IMG_SIZE],
    /// The IMG object was complete, with a matching header.
    pub img_valid: bool,
    /// `INFOROM_OBD_OBJECT_V1_XX`; meaningful only when `obd_valid`.
    pub obd: [u8; OBD_SIZE],
    /// The OBD object was complete, with a matching header.
    pub obd_valid: bool,
    pub versions: [ObjectVersion; MAX_OBJECTS],
    pub version_count: u8,
}

impl Gp100InfoRom {
    pub const EMPTY: Self = Self {
        found: false,
        area: 0,
        area_size: 0,
        img: [0; IMG_SIZE],
        img_valid: false,
        obd: [0; OBD_SIZE],
        obd_valid: false,
        versions: [ObjectVersion {
            tag: [0; 3],
            version: 0,
            subversion: 0,
        }; MAX_OBJECTS],
        version_count: 0,
    };

    /// The IMG object, if it was read intact.
    pub fn img(&self) -> Option<&[u8; IMG_SIZE]> {
        self.img_valid.then_some(&self.img)
    }

    /// The OBD object, if it was read intact.
    pub fn obd(&self) -> Option<&[u8; OBD_SIZE]> {
        self.obd_valid.then_some(&self.obd)
    }

    /// The header version of the object `tag`, if the InfoROM holds it.
    pub fn object_version(&self, tag: &[u8; 3]) -> Option<(u8, u8)> {
        let count = usize::from(self.version_count).min(MAX_OBJECTS);
        let mut i = 0;
        while i < count {
            let v = &self.versions[i];
            if v.tag[0] == tag[0] && v.tag[1] == tag[1] && v.tag[2] == tag[2] {
                return Some((v.version, v.subversion));
            }
            i += 1;
        }
        None
    }

    /// Writes the IMG version string (15 characters, as nvidia-smi prints it as "Image
    /// Version") into `out`, NUL terminated.
    /// Returns false (and leaves `out` zero) without an intact IMG object.
    pub fn image_version_into(&self, out: &mut [u8; 16]) -> bool {
        zero(out);
        let Some(img) = self.img() else {
            return false;
        };
        let mut i = 0;
        while i < 15 {
            out[i] = core::hint::black_box(img[8 + i]);
            i += 1;
        }
        out[0] != 0
    }

    /// Clears every field in place, without a bulk copy.
    #[inline(never)]
    pub fn clear(&mut self) {
        self.found = false;
        self.area = 0;
        self.area_size = 0;
        zero(&mut self.img);
        self.img_valid = false;
        zero(&mut self.obd);
        self.obd_valid = false;
        for v in self.versions.iter_mut() {
            v.tag = [core::hint::black_box(0); 3];
            v.version = 0;
            v.subversion = 0;
        }
        self.version_count = 0;
    }
}

// Byte-wise equality without a `memcmp`/`bcmp` library call.
use crate::le::idx::eq as same_bytes;

impl PartialEq for Gp100InfoRom {
    fn eq(&self, other: &Self) -> bool {
        self.found == other.found
            && self.area == other.area
            && self.area_size == other.area_size
            && self.img_valid == other.img_valid
            && self.obd_valid == other.obd_valid
            && self.version_count == other.version_count
            && self
                .versions
                .iter()
                .zip(other.versions.iter())
                .all(|(a, b)| {
                    same_bytes(&a.tag, &b.tag)
                        && core::hint::black_box(a.version) == b.version
                        && a.subversion == b.subversion
                })
            && same_bytes(&self.img, &other.img)
            && same_bytes(&self.obd, &other.obd)
    }
}

impl Default for Gp100InfoRom {
    fn default() -> Self {
        Self::EMPTY
    }
}

// Zeroes a buffer byte by byte (no `memset` call in the kernel object).
use crate::le::idx::zero;

/// A block header, as read.
#[derive(Clone, Copy)]
struct Header {
    state: u8,
    tag: [u8; 3],
    offset: u16,
    len: u8,
    seq: u8,
}

impl Header {
    fn from_words(w0: u32, w1: u32) -> Self {
        let a = w0.to_le_bytes();
        let b = w1.to_le_bytes();
        Self {
            state: a[0],
            tag: [a[1], a[2], a[3]],
            offset: u16::from_le_bytes([b[0], b[1]]),
            len: b[2],
            seq: b[3],
        }
    }

    fn current(&self) -> bool {
        self.state != 0xff && self.state & 0x02 != 0
    }
}

/// One chunk picked for an object: where it sits in the object and in the area.
#[derive(Clone, Copy)]
struct Chunk {
    offset: u16,
    len: u8,
    seq: u8,
    block: u32,
}

/// `new` is newer than `old` (sequence numbers wrap at 256).
fn newer(new: u8, old: u8) -> bool {
    (new.wrapping_sub(old) as i8) > 0
}

struct Prom<F: FnMut(u64) -> u32> {
    rd32: F,
}

impl<F: FnMut(u64) -> u32> Prom<F> {
    /// One dword of the PROM window; `None` on a priv error or a lost device.
    fn word(&mut self, off: u32) -> Option<u32> {
        if off >= PROM_WINDOW {
            return None;
        }
        let w = (self.rd32)(PROM_BASE + u64::from(off));
        if (w >> 20) == 0xbad {
            return None;
        }
        Some(w)
    }

    fn header(&mut self, block: u32) -> Option<Header> {
        Some(Header::from_words(self.word(block)?, self.word(block + 4)?))
    }

    /// The 128 bytes of the block sum to 0 modulo 256.
    fn block_sum_ok(&mut self, block: u32) -> Option<bool> {
        let mut sum = 0u8;
        let mut i = 0;
        while i < BLOCK {
            for b in self.word(block + i)?.to_le_bytes() {
                sum = sum.wrapping_add(b);
            }
            i += 4;
        }
        Some(sum == 0)
    }

    fn byte(&mut self, off: u32) -> Option<u8> {
        let w = self.word(off & !3)?;
        Some(w.to_le_bytes()[(off & 3) as usize])
    }

    /// Looks for the area header on a block boundary.
    fn find_area(&mut self) -> Option<(u32, u32)> {
        let mut off = 0u32;
        while off + BLOCK <= PROM_WINDOW {
            if self.word(off)? == MAGIC && self.word(off + 4)? == 2 {
                let size = self.word(off + 8)?;
                if size % BLOCK == 0
                    && (2 * BLOCK..=MAX_AREA).contains(&size)
                    && off + size <= PROM_WINDOW
                {
                    return Some((off, size));
                }
            }
            off += BLOCK;
        }
        None
    }
}

/// Picks the newest current chunk per offset for `tag`, keeping only blocks whose
/// checksum holds. `None` on a read error.
fn pick_chunks<F: FnMut(u64) -> u32>(
    prom: &mut Prom<F>,
    base: u32,
    size: u32,
    tag: &[u8; 3],
    out: &mut [Option<Chunk>; MAX_CHUNKS],
) -> Option<()> {
    pick_chunks_in_range(prom, base, size, tag, 0, u16::MAX, out)
}

fn pick_chunks_in_range<F: FnMut(u64) -> u32>(
    prom: &mut Prom<F>,
    base: u32,
    size: u32,
    tag: &[u8; 3],
    min_offset: u16,
    max_offset: u16,
    out: &mut [Option<Chunk>; MAX_CHUNKS],
) -> Option<()> {
    let mut block = base + BLOCK;
    while block < base + size {
        let h = prom.header(block)?;
        if h.current()
            && h.tag[0] == tag[0]
            && h.tag[1] == tag[1]
            && h.tag[2] == tag[2]
            && h.offset >= min_offset
            && h.offset < max_offset
            && u32::from(h.len) <= BLOCK - BLOCK_HEADER
        {
            let chunk = Chunk {
                offset: h.offset,
                len: h.len,
                seq: h.seq,
                block,
            };
            let slot = out
                .iter()
                .position(|c| matches!(c, Some(c) if c.offset == h.offset))
                .or_else(|| out.iter().position(Option::is_none));
            if let Some(slot) = slot {
                let replace = match out[slot] {
                    Some(old) => newer(h.seq, old.seq),
                    None => true,
                };
                if replace && prom.block_sum_ok(block)? {
                    out[slot] = Some(chunk);
                }
            }
        }
        block += BLOCK;
    }
    Some(())
}

/// Joins the chunks of `tag` into `buf`. The object must fill `buf` exactly, with
/// no gap, and its header must name `tag` with the size `buf.len()`.
fn assemble<F: FnMut(u64) -> u32>(
    prom: &mut Prom<F>,
    base: u32,
    size: u32,
    tag: &[u8; 3],
    buf: &mut [u8],
) -> Option<bool> {
    let mut chunks = [None; MAX_CHUNKS];
    pick_chunks(prom, base, size, tag, &mut chunks)?;
    if buf.len() < 8 || buf.len() > 128 {
        return Some(false);
    }
    // One bit per object byte: [0] for bytes 0..64, [1] for 64..128.
    let mut covered = [0u64; 2];
    for chunk in chunks.iter().flatten() {
        let start = usize::from(chunk.offset);
        if start + usize::from(chunk.len) > buf.len() {
            return Some(false);
        }
        let mut i = 0u32;
        while (i as usize) < usize::from(chunk.len) {
            let at = start + i as usize;
            buf[at] = prom.byte(chunk.block + BLOCK_HEADER + i)?;
            covered[at / 64] |= 1u64 << (at % 64);
            i += 1;
        }
    }
    let mut at = 0;
    while at < buf.len() {
        if covered[at / 64] & (1u64 << (at % 64)) == 0 {
            return Some(false);
        }
        at += 1;
    }
    let size_ok = usize::from(u16::from_le_bytes([buf[5], buf[6]])) == buf.len();
    Some(size_ok && buf[0] == tag[0] && buf[1] == tag[1] && buf[2] == tag[2])
}

/// Records the object header of every tag that has a current, intact chunk at
/// offset 0 (the newest one when there are several).
fn collect_versions<F: FnMut(u64) -> u32>(
    prom: &mut Prom<F>,
    base: u32,
    size: u32,
    out: &mut Gp100InfoRom,
) -> Option<()> {
    let mut seqs = [0u8; MAX_OBJECTS];
    let mut block = base + BLOCK;
    while block < base + size {
        let h = prom.header(block)?;
        if h.current() && h.offset == 0 && h.len >= 5 && u32::from(h.len) <= BLOCK - BLOCK_HEADER {
            let count = usize::from(out.version_count);
            let known = out.versions[..count]
                .iter()
                .position(|v| v.tag[0] == h.tag[0] && v.tag[1] == h.tag[1] && v.tag[2] == h.tag[2]);
            let slot = match known {
                Some(i) if newer(h.seq, seqs[i]) => Some(i),
                Some(_) => None,
                None if count < MAX_OBJECTS => Some(count),
                None => None,
            };
            if let Some(i) = slot {
                if prom.block_sum_ok(block)?
                    && prom.byte(block + BLOCK_HEADER)? == h.tag[0]
                    && prom.byte(block + BLOCK_HEADER + 1)? == h.tag[1]
                    && prom.byte(block + BLOCK_HEADER + 2)? == h.tag[2]
                {
                    out.versions[i] = ObjectVersion {
                        tag: h.tag,
                        version: prom.byte(block + BLOCK_HEADER + 3)?,
                        subversion: prom.byte(block + BLOCK_HEADER + 4)?,
                    };
                    seqs[i] = h.seq;
                    if i == count {
                        out.version_count += 1;
                    }
                }
            }
        }
        block += BLOCK;
    }
    Some(())
}

/// Picks the newest checksum-valid current chunk of `tag` covering byte offset `pos`.
/// Returns `None` on PROM read failure, `Some(None)` if no valid chunk covers `pos`.
fn pick_chunk_covering<F: FnMut(u64) -> u32>(
    prom: &mut Prom<F>,
    base: u32,
    size: u32,
    tag: &[u8; 3],
    pos: u16,
) -> Option<Option<Chunk>> {
    let mut best: Option<Chunk> = None;
    let mut block = base + BLOCK;
    while block < base + size {
        let h = prom.header(block)?;
        if h.current()
            && h.tag[0] == tag[0]
            && h.tag[1] == tag[1]
            && h.tag[2] == tag[2]
            && u32::from(h.len) <= BLOCK - BLOCK_HEADER
            && h.len > 0
            && h.offset <= pos
            && pos < h.offset.saturating_add(u16::from(h.len))
        {
            let replace = match best {
                Some(old) => newer(h.seq, old.seq),
                None => true,
            };
            if replace && prom.block_sum_ok(block)? {
                best = Some(Chunk {
                    offset: h.offset,
                    len: h.len,
                    seq: h.seq,
                    block,
                });
            }
        }
        block += BLOCK;
    }
    Some(best)
}

/// Reads the GP100/GV100 block-FS InfoROM `PBL` object into caller-supplied scratch `buf`
/// (up to 1536 bytes, covering v2.01 336B, v2.00 1040B, and v3.00 1292B). Reassembles
/// iteratively by byte offset so any valid chunk length (1..=112 bytes) is supported
/// without fixed-size chunk arrays. Returns `Some(obj_size)` when a complete `PBL` object
/// was reassembled (#1683).
#[inline(never)]
pub fn read_pbl_into(rd32: impl FnMut(u64) -> u32, buf: &mut [u8; 1536]) -> Option<usize> {
    let mut prom = Prom { rd32 };
    let (base, size) = prom.find_area()?;
    let mut fill_up_to = |buf: &mut [u8; 1536], pos: &mut usize, limit: usize| -> Option<()> {
        while *pos < limit {
            let chunk = pick_chunk_covering(&mut prom, base, size, b"PBL", *pos as u16)??;
            let start = usize::from(chunk.offset);
            let end = start.saturating_add(usize::from(chunk.len));
            if end <= *pos || end > buf.len() {
                return None;
            }
            let mut at = *pos;
            while at < end {
                let delta = (at - start) as u32;
                buf[at] = prom.byte(chunk.block + BLOCK_HEADER + delta)?;
                at += 1;
            }
            *pos = end;
        }
        Some(())
    };
    let mut pos = 0usize;
    fill_up_to(buf, &mut pos, 8)?;
    if buf[0] != b'P' || buf[1] != b'B' || buf[2] != b'L' {
        return None;
    }
    let obj_len = usize::from(crate::le::idx::u16(buf, 5));
    if obj_len < 16 || obj_len > buf.len() {
        return None;
    }
    fill_up_to(buf, &mut pos, obj_len)?;
    // GP100/GV100 block-FS protects every 128-byte block with its own checksum
    // (`prom.block_sum_ok` above) and does not maintain the inner InfoROM object
    // checksum byte, so do not reject objects on `inforom_verify_checksum`.
    Some(obj_len)
}

/// Reads the GP100 InfoROM through the PROM window into `out` (cleared first).
/// `rd32` reads one BAR0 dword at an absolute BAR0 offset. Returns whether the
/// file system was found; `out` then holds what could be read intact. A priv error
/// (or a failed read) stops the read at once: no further dword is read, `out` is left
/// cleared and the result is false.
pub fn read_into(rd32: impl FnMut(u64) -> u32, out: &mut Gp100InfoRom) -> bool {
    out.clear();
    let mut prom = Prom { rd32 };
    if read_area(&mut prom, out).is_none() {
        out.clear();
        return false;
    }
    true
}

/// [`read_into`] without the final clear: `None` when the area is not found or a
/// read fails. `Some(false)` from `assemble` is a complete but invalid object, and
/// the read goes on after it.
fn read_area<F: FnMut(u64) -> u32>(prom: &mut Prom<F>, out: &mut Gp100InfoRom) -> Option<()> {
    let (base, size) = prom.find_area()?;
    out.found = true;
    out.area = base;
    out.area_size = size;
    out.img_valid = assemble(prom, base, size, b"IMG", &mut out.img)? && out.img[3] == 1;
    if !out.img_valid {
        zero(&mut out.img);
    }
    out.obd_valid = assemble(prom, base, size, b"OBD", &mut out.obd)? && out.obd[3] == 1;
    if !out.obd_valid {
        zero(&mut out.obd);
    }
    collect_versions(prom, base, size, out)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;

    /// A synthetic PROM window with an area at `base` (no real card data).
    struct Image {
        bytes: Vec<u8>,
        base: usize,
        next: usize,
    }

    impl Image {
        fn new(base: usize) -> Self {
            let mut bytes = std::vec![0xffu8; PROM_WINDOW as usize];
            bytes[base..base + 4].copy_from_slice(b"JFFS");
            bytes[base + 4..base + 8].copy_from_slice(&2u32.to_le_bytes());
            bytes[base + 8..base + 12].copy_from_slice(&0x8000u32.to_le_bytes());
            bytes[base + 12..base + 128].fill(0);
            Self {
                bytes,
                base,
                next: 1,
            }
        }

        /// Writes one block; returns its PROM offset.
        fn block(
            &mut self,
            state: u8,
            tag: &[u8; 3],
            offset: u16,
            seq: u8,
            payload: &[u8],
        ) -> usize {
            let at = self.base + self.next * 0x80;
            self.next += 1;
            let b = &mut self.bytes[at..at + 0x80];
            b.fill(0);
            b[0] = state | 0x02;
            b[1..4].copy_from_slice(tag);
            b[4..6].copy_from_slice(&offset.to_le_bytes());
            b[6] = payload.len() as u8;
            b[7] = seq;
            b[16..16 + payload.len()].copy_from_slice(payload);
            let sum = b.iter().fold(0u8, |a, &x| a.wrapping_add(x));
            b[8] = 0u8.wrapping_sub(sum);
            // A superseded block has bit 1 cleared after the checksum was written.
            b[0] = state;
            at
        }

        fn read(&self) -> Gp100InfoRom {
            let mut out = Gp100InfoRom::EMPTY;
            let bytes = &self.bytes;
            read_into(
                |addr| {
                    let at = (addr - PROM_BASE) as usize;
                    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
                },
                &mut out,
            );
            out
        }
    }

    fn object(tag: &[u8; 3], version: u8, sub: u8, size: usize) -> Vec<u8> {
        let mut o = std::vec![0u8; size];
        o[..3].copy_from_slice(tag);
        o[3] = version;
        o[4] = sub;
        o[5..7].copy_from_slice(&(size as u16).to_le_bytes());
        o
    }

    fn obd() -> Vec<u8> {
        let mut o = object(b"OBD", 1, 1, 128);
        o[12..19].copy_from_slice(b"Product");
        o[36..41].copy_from_slice(b"SN123");
        o[79..86].copy_from_slice(b"900-TST");
        o
    }

    fn img() -> Vec<u8> {
        let mut o = object(b"IMG", 1, 0, 64);
        o[8..23].copy_from_slice(b"T000.0000.00.01");
        o
    }

    /// The layout seen on the P100: static IMG/OBD blocks, versions from headers.
    fn standard(base: usize) -> Image {
        let mut im = Image::new(base);
        let (o, i) = (obd(), img());
        im.block(0x02, b"IMG", 0, 0, &i);
        im.block(0x02, b"OBD", 0, 0, &o[..0x70]);
        im.block(0x02, b"OBD", 0x70, 0, &o[0x70..]);
        im.block(0x00, b"\0\0\0", 0, 0, &[]);
        im.block(0x06, b"ECC", 0, 0x3f, &object(b"ECC", 4, 1, 0x70)[..0x70]);
        im.block(0x0e, b"EEN", 0, 3, &object(b"EEN", 1, 0, 0x70)[..0x70]);
        im
    }

    #[test]
    fn reads_img_obd_and_versions_from_blocks() {
        let ir = standard(0x2_0000).read();
        assert!(ir.found);
        assert_eq!((ir.area, ir.area_size), (0x2_0000, 0x8000));
        let mut version = [0u8; 16];
        assert!(ir.image_version_into(&mut version));
        assert_eq!(&version, b"T000.0000.00.01\0");
        let obd = ir.obd().unwrap();
        assert_eq!(&obd[79..86], b"900-TST");
        assert_eq!(&obd[36..41], b"SN123");
        assert_eq!(ir.object_version(b"OBD"), Some((1, 1)));
        assert_eq!(ir.object_version(b"ECC"), Some((4, 1)));
        assert_eq!(ir.object_version(b"EEN"), Some((1, 0)));
        assert_eq!(ir.object_version(b"IMG"), Some((1, 0)));
        assert_eq!(ir.object_version(b"PWR"), None);
    }

    #[test]
    fn finds_the_area_wherever_it_sits() {
        assert!(standard(0x5_1080).read().obd().is_some());
        let mut none = Image::new(0x1000);
        none.bytes[0x1000..0x1004].copy_from_slice(b"JFFX");
        assert!(!none.read().found);
    }

    #[test]
    fn superseded_and_corrupt_blocks_are_ignored_newest_copy_wins() {
        let mut im = standard(0x2_0000);
        // An older ECC copy marked superseded, and a newer one with a broken checksum.
        im.block(0x04, b"ECC", 0, 0x40, &object(b"ECC", 9, 9, 0x70)[..0x70]);
        let bad = im.block(0x06, b"ECC", 0, 0x41, &object(b"ECC", 8, 8, 0x70)[..0x70]);
        im.bytes[bad + 40] ^= 1;
        assert_eq!(im.read().object_version(b"ECC"), Some((4, 1)));
        // A newer intact copy wins, also across the 255 -> 0 wrap.
        let mut wrap = Image::new(0x2_0000);
        wrap.block(0x06, b"PBL", 0, 0xff, &object(b"PBL", 3, 0, 0x70)[..0x70]);
        wrap.block(0x06, b"PBL", 0, 0x00, &object(b"PBL", 3, 1, 0x70)[..0x70]);
        assert_eq!(wrap.read().object_version(b"PBL"), Some((3, 1)));
    }

    #[test]
    fn incomplete_or_mislabelled_objects_stay_absent() {
        // OBD with its second chunk missing.
        let mut im = Image::new(0x2_0000);
        im.block(0x02, b"OBD", 0, 0, &obd()[..0x70]);
        let ir = im.read();
        assert!(ir.found && ir.obd().is_none() && ir.img().is_none());
        assert_eq!(ir.object_version(b"OBD"), Some((1, 1)));
        // IMG whose object header says another size.
        let mut im = Image::new(0x2_0000);
        let mut i = img();
        i[5] = 0x50;
        im.block(0x02, b"IMG", 0, 0, &i);
        assert!(!im.read().image_version_into(&mut [0u8; 16]));
    }

    #[test]
    fn priv_errors_stop_the_read() {
        let mut out = Gp100InfoRom::EMPTY;
        assert!(!read_into(|_| 0xbadf_1100, &mut out));
        assert_eq!(out, Gp100InfoRom::EMPTY);
        assert_eq!((out.found, out.area, out.area_size), (false, 0, 0));
        assert!(!read_into(|_| 0, &mut out));
    }

    #[test]
    fn a_priv_error_after_the_area_was_found_stops_the_read() {
        // The error hits the second OBD chunk's payload, after the area, IMG and the
        // block headers were read: nothing is kept and no dword is read after it.
        let im = standard(0x2_0000);
        let bad = 0x2_0000 + 3 * 0x80 + 0x40;
        let bytes = &im.bytes;
        let mut errored = false;
        let mut after = 0u32;
        let mut out = Gp100InfoRom::EMPTY;
        let found = read_into(
            |addr| {
                let at = (addr - PROM_BASE) as usize;
                if errored {
                    after += 1;
                }
                if at == bad {
                    errored = true;
                    return 0xbadf_1100;
                }
                u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
            },
            &mut out,
        );
        assert!(!found);
        assert_eq!(after, 0);
        assert_eq!(out, Gp100InfoRom::EMPTY);
        assert!(out.obd().is_none() && out.img().is_none());
        assert_eq!(out.object_version(b"OBD"), None);
    }

    #[test]
    fn a_chunk_longer_than_its_block_gives_no_version() {
        // A current, checksum-valid block whose length byte says more than the 112
        // payload bytes a block holds is malformed: its header gives no version.
        let mut im = standard(0x2_0000);
        let at = im.block(0x06, b"PWR", 0, 0, &object(b"PWR", 2, 0, 0x70)[..0x70]);
        let b = &mut im.bytes[at..at + 0x80];
        b[6] = 0xff;
        b[8] = 0;
        let sum = b.iter().fold(0u8, |a, &x| a.wrapping_add(x));
        b[8] = 0u8.wrapping_sub(sum);
        let ir = im.read();
        assert_eq!(ir.object_version(b"PWR"), None);
        assert_eq!(ir.object_version(b"ECC"), Some((4, 1)));
    }

    #[test]
    fn read_pbl_into_reassembles_multiblock_pbl_with_stale_inner_checksum() {
        // Build a 1292-byte PBL v3.00 object spanning 12 chunks (>8 chunks, so
        // both lo and hi chunk arrays are exercised) with a deliberately stale
        // inner object checksum byte. Per-block checksums are valid, matching
        // real GP100/GV100 block-FS InfoROM images.
        let mut pbl = std::vec![0u8; 1292];
        pbl[0..3].copy_from_slice(b"PBL");
        pbl[3] = 3;
        pbl[4] = 0;
        pbl[5..7].copy_from_slice(&(1292u16).to_le_bytes());
        pbl[7] = 0x5a; // stale inner checksum (sum != 0 mod 256)
        pbl[8] = 12; // 4 KiB page size
        pbl[9] = 2; // 2 retired entries
        pbl[10] = 64; // v3 max cap
                      // Entry 0: ECC-on PFN 0x12345, ECC-off PFN 0x23456, cause=DBE (2 << 29)
        pbl[11..15].copy_from_slice(&0x0001_2345u32.to_le_bytes());
        pbl[523..527].copy_from_slice(&(0x0002_3456u32 | (2u32 << 29)).to_le_bytes());
        // Entry 1: ECC-on PFN 0x34567, ECC-off PFN 0x45678, cause=SBE (1 << 29)
        pbl[19..23].copy_from_slice(&0x0003_4567u32.to_le_bytes());
        pbl[531..535].copy_from_slice(&(0x0004_5678u32 | (1u32 << 29)).to_le_bytes());

        let mut im = Image::new(0x2_0000);
        let mut off = 0usize;
        while off < pbl.len() {
            let chunk_len = (pbl.len() - off).min(0x70);
            im.block(0x06, b"PBL", off as u16, 1, &pbl[off..off + chunk_len]);
            off += chunk_len;
        }

        let bytes = &im.bytes;
        let mut buf = [0u8; 1536];
        let got = read_pbl_into(
            |addr| {
                let at = (addr - PROM_BASE) as usize;
                u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
            },
            &mut buf,
        );
        assert_eq!(got, Some(1292));

        let mut ecc_on = [0u32; 64];
        let mut ecc_off = [0u32; 64];
        let mut sources = [0u8; 64];
        // Strict flat-ROM parser still rejects the stale inner checksum.
        assert!(crate::gpu::vbios_devinit::parse_inforom_pbl_entries(
            &buf[..1292],
            &mut ecc_on,
            &mut ecc_off,
            &mut sources,
        )
        .is_err());
        // Block-FS parser accepts it and decodes both entries.
        let (hdr, count) = crate::gpu::vbios_devinit::parse_inforom_pbl_entries_with_checksum(
            &buf[..1292],
            false,
            &mut ecc_on,
            &mut ecc_off,
            &mut sources,
        )
        .expect("block-FS PBL should parse without inner checksum");
        assert_eq!((hdr.version, hdr.subversion, hdr.size), (3, 0, 1292));
        assert_eq!(count, 2);
        assert_eq!(&ecc_on[..2], &[0x12345, 0x34567]);
        assert_eq!(&ecc_off[..2], &[0x23456, 0x45678]);
        assert_eq!(&sources[..2], &[2, 1]);

        // Also verify short chunks (64 bytes each -> 21 chunks, well beyond 8 per range).
        let mut short_im = Image::new(0x2_0000);
        let mut off = 0usize;
        while off < pbl.len() {
            let chunk_len = (pbl.len() - off).min(64);
            short_im.block(0x06, b"PBL", off as u16, 2, &pbl[off..off + chunk_len]);
            off += chunk_len;
        }
        let sbytes = &short_im.bytes;
        let mut sbuf = [0u8; 1536];
        let sgot = read_pbl_into(
            |addr| {
                let at = (addr - PROM_BASE) as usize;
                u32::from_le_bytes(sbytes[at..at + 4].try_into().unwrap())
            },
            &mut sbuf,
        );
        assert_eq!(sgot, Some(1292));
        assert_eq!(&sbuf[..1292], &pbl[..]);
    }
}
