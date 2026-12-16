//! Physical source3 metadata probe: original054392/059939/060125, PF monolithic
//! GM107..GV100 (the chips `PromSelection::select` admits).
//! Reads retain original alignment/order; bounded failures publish no list.
use super::{
    registers::RegisterIo,
    rom::{PromSelection, PROM_BASE},
    rom_descriptors::{self, Descriptor, Descriptors},
    rom_validate::SafetyError,
};
use nv_rs_abi::NvStatus;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Io(NvStatus),
    Unsupported(NvStatus),
    Bounds,
    NonProgressing,
    Capacity,
    InvalidData(u8),
}
impl From<SafetyError> for Error {
    fn from(value: SafetyError) -> Self {
        match value {
            SafetyError::Bounds => Self::Bounds,
            SafetyError::NonProgressing => Self::NonProgressing,
        }
    }
}
/// The actual selected GPIO+198 must exist; on every admitted chip it is
/// callback057325, which is true.
/// No reader is constructible without an admitted physical PROM selection.
pub struct Reader<'a, I> {
    selection: PromSelection,
    io: &'a mut I,
}
impl<'a, I: RegisterIo> Reader<'a, I> {
    pub fn new(selection: PromSelection, io: &'a mut I) -> Self {
        Self { selection, io }
    }
    /// Exact little-endian formatted accessor, with one/two aligned32 reads.
    pub fn read(&mut self, offset: u32, width: u32) -> Result<u32, Error> {
        if ![1, 2, 4].contains(&width) {
            return Err(Error::Bounds);
        }
        let aligned = offset & !3;
        let extent = (offset & 3) + width;
        let size = if extent > 4 { 8 } else { 4 };
        if (aligned as usize)
            .checked_add(size)
            .is_none_or(|n| n > self.selection.max_bytes())
        {
            return Err(Error::Bounds);
        }
        let low = self.io.read32(PROM_BASE + aligned).map_err(Error::Io)? as u64;
        let high = if extent > 4 {
            self.io.read32(PROM_BASE + aligned + 4).map_err(Error::Io)? as u64
        } else {
            0
        };
        let value = (low | (high << 32)) >> ((offset & 3) * 8);
        Ok((value
            & if width == 4 {
                u32::MAX as u64
            } else {
                (1u64 << (width * 8)) - 1
            }) as u32)
    }
    /// `read` as the shared decoders' accessor.
    fn accessor(&mut self) -> impl FnMut(u32, u32) -> Result<u32, Error> + '_ {
        move |offset, width| self.read(offset, width)
    }
    /// Actual059939 always reads0,4,8, including non-NVGI images.
    /// Returned NVstatus is separate from OS/MMIO/safety errors.
    pub fn lookup_base(&mut self) -> Result<Result<u32, NvStatus>, Error> {
        rom_descriptors::lookup_base(true, &mut self.accessor())
    }
    /// Original constructor's separate header check after the size probe.
    pub fn copy_base(&mut self) -> Result<Option<u32>, Error> {
        Ok(rom_descriptors::signed_base(true, &mut self.accessor())?.ok())
    }
    fn npde(&mut self, header: u32, blocks: u32, mut last: u8) -> Result<(u32, u8, u8), Error> {
        let relative = self.read(add(header, 0xa)?, 2)?;
        let extension = add(add(header, relative)?, 0xf)? & !0xf;
        if self.read(extension, 4)? != 0x4544504e
            || ![0x100, 0x101].contains(&self.read(add(extension, 4)?, 2)?)
        {
            return Ok((blocks, last, 0));
        }
        let length = self.read(add(extension, 6)?, 2)?;
        let next = self.read(add(extension, 8)?, 2)?;
        let mut flags = 0;
        if length < 0xb {
            if next < blocks {
                last = 0
            }
        } else {
            last = (self.read(add(extension, 0xa)?, 1)? >> 7) as u8;
            if length != 0xb {
                flags = self.read(add(extension, 0xb)?, 1)? as u8
            }
        }
        Ok((next, last, flags))
    }
    /// Fresh list only. Caller must implement existing-list/GPU921 bypass
    /// before calling. Selected VBIOS168=060195 is false on this binding.
    pub fn descriptors<const N: usize>(&mut self) -> Result<Descriptors<N>, Error> {
        let signed = rom_descriptors::signed_base(true, &mut self.accessor())?;
        let base = match signed {
            Ok(base) => base,
            Err(base) => {
                // Original error path still performs these metadata reads.
                let relative = self.read(add(base, 0x18)?, 2)?;
                let header = add(base, relative)?;
                self.read(header, 4)?;
                self.read(add(header, 0x10)?, 2)?;
                return Err(Error::InvalidData(0x24));
            }
        };
        let mut result = Descriptors {
            image_base: base,
            entries: [Descriptor::default(); N],
            count: 0,
        };
        let mut offset = base;
        let mut checksummed_end = 0;
        let mut relative = self.read(add(offset, 0x18)?, 2)?;
        let mut header = add(offset, relative)?;
        if ![0x52494350, 0x5344504e, 0x53494752].contains(&self.read(header, 4)?) {
            self.read(add(header, 0x10)?, 2)?;
            return Err(Error::InvalidData(0x26));
        }
        self.read(add(header, 0x10)?, 2)?; // initial image size, even though168=false
        loop {
            let blocks = self.read(add(header, 0x10)?, 2)?;
            let last = (self.read(add(header, 0x15)?, 1)? >> 7) as u8;
            let (next_blocks, last, npde_flags) = self.npde(header, blocks, last)?;
            let code_type = self.read(add(header, 0x14)?, 1)? as u8;
            if code_type != 3 && npde_flags & 4 == 0 && checksummed_end <= offset {
                let end = add(offset, blocks * 512)?;
                let mut at = offset;
                let mut sum = 0u8;
                while at < end {
                    let word = self.read(at, 4)?;
                    for b in word.to_le_bytes() {
                        sum = sum.wrapping_add(b)
                    }
                    at = add(at, 4)?;
                }
                if sum != 0 {
                    return Err(Error::InvalidData(0x27));
                }
                checksummed_end = end;
            }
            if result.count == N {
                return Err(Error::Capacity);
            }
            let mut extension = add(relative, self.read(add(header, 0xa)?, 2)?)?;
            if self.read(add(header, 0x14)?, 1)? == 0x70 {
                let fallback = self.read(add(offset, 0x16)?, 2)?;
                if self.read(add(offset, extension)?, 4)? != 0x4e425349 {
                    extension = fallback;
                    if self.read(add(offset, extension)?, 4)? != 0x4e425349 {
                        return Err(Error::InvalidData(0x28));
                    }
                }
            }
            result.entries[result.count] = Descriptor {
                relative_offset: offset - base,
                bytes: next_blocks * 512,
                extension_offset: extension,
                code_type,
            };
            result.count += 1;
            if last != 0 {
                return Ok(result);
            }
            let next = add(offset, next_blocks * 512)?;
            if next <= offset {
                return Err(Error::NonProgressing);
            }
            offset = next;
            relative = self.read(add(offset, 0x18)?, 2)?;
            header = add(offset, relative)?;
            if ![0x52494350, 0x5344504e, 0x53494752].contains(&self.read(header, 4)?) {
                return Err(Error::InvalidData(0x26));
            }
        }
    }
}
fn add(a: u32, b: u32) -> Result<u32, Error> {
    a.checked_add(b).ok_or(Error::Bounds)
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::vec::Vec;
    struct Io {
        reads: Vec<u32>,
    }
    impl RegisterIo for Io {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.reads.push(offset);
            Ok(if offset == PROM_BASE {
                0x44332211
            } else {
                0x88776655
            })
        }
        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
            panic!("no writes")
        }
    }
    #[test]
    fn formatted_access_crossing_and_bounds_do_not_invent_narrow_mmio() {
        let selection =
            PromSelection::select(0x14, 0, crate::gpu::RuntimeVariant::PfMonolithic).unwrap();
        for width in [1, 2, 4] {
            for offset in 0..4 {
                let mut io = Io { reads: Vec::new() };
                let result = Reader::new(selection, &mut io).read(offset, width).unwrap();
                let bytes = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];
                let expected = bytes[offset as usize..(offset + width) as usize]
                    .iter()
                    .enumerate()
                    .fold(0u32, |sum, (i, b)| sum | (*b as u32) << (8 * i));
                assert_eq!(result, expected);
                assert_eq!(
                    io.reads,
                    if offset + width > 4 {
                        std::vec![PROM_BASE, PROM_BASE + 4]
                    } else {
                        std::vec![PROM_BASE]
                    }
                );
            }
        }
        let mut io = Io { reads: Vec::new() };
        for (offset, width) in [(u32::MAX, 4), (0x7ffff, 2), (0, 3)] {
            assert_eq!(
                Reader::new(selection, &mut io).read(offset, width),
                Err(Error::Bounds)
            );
        }
        assert!(io.reads.is_empty());
    }

    /// PROM window built from `(offset, word)` pairs; every other word reads as erased flash.
    struct View {
        words: &'static [(u32, u32)],
        reads: Vec<u32>,
    }
    impl RegisterIo for View {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            let offset = offset - PROM_BASE;
            self.reads.push(offset);
            Ok(self
                .words
                .iter()
                .find(|(at, _)| *at == offset)
                .map_or(u32::MAX, |(_, word)| *word))
        }
        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
            panic!("no writes")
        }
    }
    fn gm107() -> PromSelection {
        PromSelection::select(0x11, 7, crate::gpu::RuntimeVariant::PfMonolithic).unwrap()
    }
    /// IFR header words of the GTX 750 Ti nvflash file: `NVGI`, fixed1 v1 with data
    /// size 0x10, and the image base 0x600 at data size + 4.
    const IFR: [(u32, u32); 3] = [(0, 0x4947_564e), (4, 0x0010_0192), (0x14, 0x600)];
    const fn at(base: u32, word: (u32, u32)) -> (u32, u32) {
        (base + word.0, word.1)
    }

    #[test]
    fn gm107_window_image_at_zero_resolves_base_zero_with_one_read() {
        // GTX 750 Ti window under stock 580 (mmiotrace 2026-12-06): `55 AA` at 0, and the
        // IFR seen 0x600 below 0x40000. The base is 0 and nothing reads the IFR.
        static WORDS: [(u32, u32); 4] = [
            (0, 0xeb7b_aa55),
            at(0x3fa00, IFR[0]),
            at(0x3fa00, IFR[1]),
            at(0x3fa00, IFR[2]),
        ];
        let mut io = View {
            words: &WORDS,
            reads: Vec::new(),
        };
        assert_eq!(Reader::new(gm107(), &mut io).copy_base(), Ok(Some(0)));
        assert_eq!(io.reads, [0]);
        // The IFR copy is still inside the GM107 read bound, so the reader can see it.
        io.reads.clear();
        let mut reader = Reader::new(gm107(), &mut io);
        assert_eq!(reader.read(0x3fa00, 4), Ok(0x4947_564e));
        assert_eq!(reader.read(0x3fffc, 4), Ok(u32::MAX));
    }

    #[test]
    fn nvgi_first_window_resolves_the_ifr_image_base() {
        // A window that starts at the flash start (the nvflash file layout).
        static WORDS: [(u32, u32); 4] = [IFR[0], IFR[1], IFR[2], (0x600, 0xeb7b_aa55)];
        let mut io = View {
            words: &WORDS,
            reads: Vec::new(),
        };
        assert_eq!(Reader::new(gm107(), &mut io).copy_base(), Ok(Some(0x600)));
        // signature(0), the 0/4/8 header reads, the fixed1 base, then signature(base).
        assert_eq!(io.reads, [0, 0, 4, 8, 0x14, 0x600]);
    }

    #[test]
    fn nvgi_first_window_without_an_image_at_the_base_has_no_copy_base() {
        static WORDS: [(u32, u32); 3] = [IFR[0], IFR[1], IFR[2]];
        let mut io = View {
            words: &WORDS,
            reads: Vec::new(),
        };
        assert_eq!(Reader::new(gm107(), &mut io).copy_base(), Ok(None));
        assert_eq!(io.reads, [0, 0, 4, 8, 0x14, 0x600]);
    }

    #[test]
    fn maxwell_reads_stop_at_the_selected_bound() {
        // The bound is the +0x158 value. Stock itself can read past it (see `MAXWELL_PASCAL_MAX_BYTES`);
        // this checks that our reader refuses rather than reads beyond the selected bound.
        static WORDS: [(u32, u32); 0] = [];
        let mut io = View {
            words: &WORDS,
            reads: Vec::new(),
        };
        let mut reader = Reader::new(gm107(), &mut io);
        assert_eq!(reader.read(0x3fffc, 4), Ok(u32::MAX));
        assert_eq!(reader.read(0x3fffe, 4), Err(Error::Bounds));
        assert_eq!(reader.read(0x40000, 1), Err(Error::Bounds));
        assert_eq!(io.reads, [0x3fffc]);
    }
}
