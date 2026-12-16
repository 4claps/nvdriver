//! The two callers of `_nv059939rm` over the same images: the CPU-image path
//! (`normalize_prefix`, `parse_owned_gv100`) and the PROM path
//! (`rom_prom::Reader`). The sweep covers valid images, every IFR version
//! class, bad RFRD, misaligned and out-of-range bases, overflowing pointers,
//! truncations and an MMIO fault at each PROM read. `SWEEP_DIGEST` was recorded
//! from master c1121e07, before the two decode bodies became one; a change in
//! any status, error, byte, list or PROM read order changes the digest.
extern crate std;
use crate::gpu::{
    registers::RegisterIo,
    rom::{PromSelection, PROM_BASE},
    rom_descriptors::{normalize_prefix, parse_owned_gv100},
    rom_prom::Reader,
    RuntimeVariant,
};
use nv_rs_abi::NvStatus;
use std::{format, string::String, vec, vec::Vec};

const SWEEP_DIGEST: u64 = 0xce31_877b_a828_8660;
const IMAGE: usize = 0x1a00;

/// PROM window over `data`; bytes past it read as erased flash, and read
/// number `fault` fails.
struct Window<'a> {
    data: &'a [u8],
    fault: Option<usize>,
    reads: Vec<u32>,
}
impl RegisterIo for Window<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let at = offset - PROM_BASE;
        if self.fault == Some(self.reads.len()) {
            self.reads.push(at);
            return Err(NvStatus(0x3e));
        }
        self.reads.push(at);
        Ok(u32::from_le_bytes(core::array::from_fn(|i| {
            *self.data.get(at as usize + i).unwrap_or(&0xff)
        })))
    }
    fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        panic!("PROM reads cannot write")
    }
}

fn w32(data: &mut [u8], at: usize, value: u32) {
    if let Some(slot) = data.get_mut(at..at + 4) {
        slot.copy_from_slice(&value.to_le_bytes());
    }
}

/// One checksummed 512-byte PCI expansion image at `at`.
fn option_rom(data: &mut [u8], at: usize) {
    let Some(image) = data.get_mut(at..at + 512) else {
        return;
    };
    image.fill(0);
    image[..2].copy_from_slice(&[0x55, 0xaa]);
    image[0x18] = 0x1c;
    image[0x1c..0x20].copy_from_slice(b"PCIR");
    image[0x2c] = 1;
    image[0x31] = 0x80;
    let sum = image.iter().fold(0u8, |sum, b| sum.wrapping_add(*b));
    image[511] = sum.wrapping_neg();
}

#[derive(Clone, Copy, Debug)]
struct Shape {
    lead: u8,
    version: u32,
    size: u32,
    pointer_field: u32,
    pointer: u32,
    rfrd: bool,
    base: u32,
}

fn image(shape: Shape) -> Vec<u8> {
    let mut data = vec![0u8; IMAGE];
    for (i, b) in data.iter_mut().enumerate() {
        *b = (i * 13 + 7) as u8;
    }
    option_rom(&mut data, 0x1800);
    match shape.lead {
        0 => {
            w32(&mut data, 0, 0x4947564e);
            w32(&mut data, 4, (shape.size << 16) | (shape.version << 8));
            w32(&mut data, 8, shape.pointer_field);
            w32(&mut data, shape.size as usize + 4, shape.base);
            w32(
                &mut data,
                (shape.pointer_field & 0xfffff) as usize,
                shape.pointer,
            );
            let pointer = shape.pointer as usize;
            w32(
                &mut data,
                pointer.wrapping_add(0x1000),
                if shape.rfrd { 0x44524652 } else { 0x5244_4652 },
            );
            w32(&mut data, pointer.wrapping_add(0x1008), shape.base);
        }
        1 => option_rom(&mut data, 0),
        2 => {
            // Signature without a PCI data structure.
            data[..2].copy_from_slice(&[0x55, 0xaa]);
            data[0x18..0x1a].copy_from_slice(&[0x40, 0]);
        }
        _ => {}
    }
    data
}

fn shapes() -> Vec<Shape> {
    let mut all = Vec::new();
    for lead in 0..4 {
        for version in [0, 1, 2, 3, 4, 0xff] {
            for size in [0x10, 0x7fff] {
                for pointer_field in [0x20, 0xfffff] {
                    for pointer in [0x40, 0xffff_f000, 0xffff_fffa] {
                        for rfrd in [true, false] {
                            for base in [0x1800, 0x1801, 0, 0x1000, 0xffff_fff0] {
                                all.push(Shape {
                                    lead,
                                    version,
                                    size,
                                    pointer_field,
                                    pointer,
                                    rfrd,
                                    base,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    all
}

const LENGTHS: [usize; 18] = [
    0, 1, 2, 3, 4, 7, 8, 11, 12, 0x15, 0x18, 0x1003, 0x1047, 0x104b, 0x17ff, 0x1802, 0x19ff, IMAGE,
];

/// Every observable result of both callers for one image prefix.
fn observe(data: &[u8], out: &mut String) {
    let mut copy = data.to_vec();
    let normalized = normalize_prefix(&mut copy);
    let digest = copy.iter().fold(0xcbf29ce484222325u64, |sum, b| {
        (sum ^ u64::from(*b)).wrapping_mul(0x100000001b3)
    });
    out.push_str(&format!("n {normalized:?} {digest:x};"));
    out.push_str(&format!("d {:?};", parse_owned_gv100::<4>(data)));
    let selection = PromSelection::select(0x14, 0, RuntimeVariant::PfMonolithic).unwrap();
    for fault in core::iter::once(None).chain((0..9).map(Some)) {
        let mut io = Window {
            data,
            fault,
            reads: Vec::new(),
        };
        let lookup = Reader::new(selection, &mut io).lookup_base();
        let lookup_reads = core::mem::take(&mut io.reads);
        let copy = Reader::new(selection, &mut io).copy_base();
        let copy_reads = core::mem::take(&mut io.reads);
        let list = Reader::new(selection, &mut io).descriptors::<4>();
        out.push_str(&format!(
            "p {fault:?} {lookup:?} {lookup_reads:x?} {copy:?} {copy_reads:x?} {list:?} {:x?};",
            io.reads
        ));
    }
}

const TAGS: [&str; 16] = [
    "n Ok(Normalized { status: NvStatus(0),",
    "n Ok(Normalized { status: NvStatus(31),",
    "n Ok(Normalized { status: NvStatus(37),",
    "n Err(Bounds)",
    "d Ok(",
    "d Err(InvalidData(36))",
    "d Err(InvalidData(38))",
    "d Err(Safety(Bounds))",
    "Ok(Ok(6144))",
    "Ok(Err(NvStatus(86)))",
    "Ok(Err(NvStatus(37)))",
    "Ok(Err(NvStatus(30)))",
    "Err(Io(NvStatus(62)))",
    "Err(Bounds)",
    "Ok(Some(6144))",
    "Ok(None)",
];

#[test]
fn both_callers_match_the_recorded_sweep() {
    let mut digest = 0xcbf29ce484222325u64;
    let mut cases = 0;
    let mut seen = std::collections::BTreeSet::new();
    for shape in shapes() {
        let data = image(shape);
        for length in LENGTHS {
            let mut out = format!("{shape:?} {length:#x}:");
            observe(&data[..length], &mut out);
            for b in out.bytes() {
                digest = (digest ^ u64::from(b)).wrapping_mul(0x100000001b3);
            }
            for tag in TAGS {
                if out.contains(tag) {
                    seen.insert(tag);
                }
            }
            cases += 1;
        }
    }
    assert_eq!(cases, 4 * 6 * 2 * 2 * 3 * 2 * 5 * LENGTHS.len());
    // The sweep reaches every outcome class of both callers.
    assert_eq!(seen.len(), TAGS.len(), "{seen:?}");
    assert_eq!(digest, SWEEP_DIGEST, "sweep digest {digest:#x}");
}

/// The same image through both sources gives the same base or status, and the
/// CPU image skips only the reads of 4 and 8 that the format does not use.
#[test]
fn both_sources_decode_the_same_base() {
    let selection = PromSelection::select(0x14, 0, RuntimeVariant::PfMonolithic).unwrap();
    let mut compared = 0;
    for shape in shapes() {
        let data = image(shape);
        let mut io = Window {
            data: &data,
            fault: None,
            reads: Vec::new(),
        };
        let prom = Reader::new(selection, &mut io).lookup_base();
        let mut image_reads = Vec::new();
        let mut read = super::image_read(&data);
        let image = super::lookup_base(false, &mut |offset, width| {
            image_reads.push(offset);
            read(offset, width)
        });
        let expected = match (shape.lead, shape.version) {
            (0, 3) => io.reads.clone(),
            (0, 1 | 2) => [&[0, 4][..], &io.reads[3..]].concat(),
            (0, _) => vec![0, 4],
            _ => vec![0],
        };
        match (prom, image) {
            (Ok(prom), Ok(image)) => {
                assert_eq!(prom, image, "{shape:?}");
                assert_eq!(image_reads, expected, "{shape:?}");
                compared += 1;
            }
            // An overflowing or out-of-window offset is a bound error for both.
            // The PROM checks its bound before the MMIO read; the slice
            // accessor here records the access that failed its bound.
            (Err(crate::gpu::rom_prom::Error::Bounds), Err(super::SafetyError::Bounds)) => {
                let checked = &image_reads[..expected.len()];
                assert_eq!(checked, &expected[..], "{shape:?}");
                assert!(image_reads.len() <= expected.len() + 1, "{shape:?}");
            }
            // The PROM window is larger than the image: past the image it
            // reads erased flash where the slice is out of bounds.
            (_, Err(super::SafetyError::Bounds)) => {
                let last = *image_reads.last().unwrap() as usize;
                assert!(last + 4 > data.len() || last < 4, "{shape:?}");
            }
            other => panic!("{shape:?}: {other:?}"),
        }
    }
    assert!(compared > shapes().len() / 2, "{compared}");
}
