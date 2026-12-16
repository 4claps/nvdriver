//! Test the production GR/PMU reader with synthetic PCI/NPDE headers only.
use nv_rs_abi::NvStatus;
extern crate std;
use crate::gpu::{
    registers::RegisterIo,
    rom::{CaptureError, PromSelection, GV100_MAX_BYTES, GV100_VBIOS_CAPACITY, PROM_BASE},
    rom_descriptors::{parse_owned_gv100, Error},
    rom_validate::SafetyError,
    RuntimeVariant,
};
use std::{vec, vec::Vec};

const LAST: usize = 0x7f600;
const END: usize = 0x91000;
const MARKER: usize = 0xfe0; // 0x805e0 - 0x7f600 measured on 10de:1db1

struct Prom {
    bytes: Vec<u8>,
    next: usize,
    fail: Option<usize>,
}
impl RegisterIo for Prom {
    fn read32(&mut self, addr: u32) -> Result<u32, NvStatus> {
        assert_eq!(addr, PROM_BASE + self.next as u32);
        assert!(self.next < GV100_VBIOS_CAPACITY);
        if self.fail == Some(self.next) {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let value = u32::from_le_bytes(self.bytes[self.next..self.next + 4].try_into().unwrap());
        self.next += 4;
        Ok(value)
    }
    fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> {
        panic!("unexpected GPU write")
    }
}
fn word(b: &mut [u8], at: usize, value: usize) {
    b[at..at + 2].copy_from_slice(&(value as u16).to_le_bytes());
}
fn fixture(extension: usize) -> Prom {
    // Segment sizes from the observed GV100 layout. Use synthetic headers
    // and allow the ISBN offset to vary independently of the image length.
    let mut b = vec![0; END];
    let mut base = 0;
    for (n, kind) in [
        (0x72, 0),
        (0x8e, 3),
        (0x96, 0xe0),
        (0x85, 0xe0),
        (0x1e0, 0x70),
        (0x8d, 0x70),
    ] {
        let h = base + 0x20;
        word(&mut b, base, if kind < 4 { 0xaa55 } else { 0x4e56 });
        word(&mut b, base + 0x18, 0x20);
        b[h..h + 4].copy_from_slice(if kind < 4 { b"PCIR" } else { b"NPDS" });
        word(&mut b, h + 10, 24);
        word(&mut b, h + 16, n);
        b[h + 20] = kind;
        if base == LAST {
            b[h + 21] = 0x80;
            let e = h + 32;
            b[e..e + 4].copy_from_slice(b"NPDE");
            word(&mut b, e + 4, 0x100);
            word(&mut b, e + 6, 12);
            word(&mut b, e + 8, n);
            b[e + 10] = 0x80;
            b[e + 11] = 4;
            word(&mut b, base + 0x16, extension);
            b[base + extension..base + extension + 4].copy_from_slice(b"ISBN");
        } else if kind == 0x70 {
            b[h + 24..h + 28].copy_from_slice(b"ISBN");
        }
        let end = base + n * 512;
        b[end - 1] = b[base..end - 1].iter().fold(0u8, |s, v| s.wrapping_sub(*v));
        base = end;
    }
    assert_eq!(base, END);
    Prom {
        bytes: b,
        next: 0,
        fail: None,
    }
}
fn source() -> PromSelection {
    PromSelection::select(0x14, 0, RuntimeVariant::PfMonolithic).unwrap()
}
#[test]
fn extended_image_needs_its_own_bytes_even_if_marker_fits() {
    let mut buf = vec![0xcc; GV100_VBIOS_CAPACITY];
    for offset in [0x100, MARKER, 0x9fd, 0xde2] {
        let mut prom = fixture(offset);
        if offset == MARKER {
            assert_eq!(
                parse_owned_gv100::<7>(&prom.bytes[..GV100_MAX_BYTES]),
                Err(Error::Safety(SafetyError::Bounds))
            );
        }
        let (snapshot, list) = source()
            .capture_gv100_vbios::<7>(&mut prom, &mut buf)
            .unwrap();
        assert_eq!(prom.next, END);
        assert_eq!(snapshot, prom.bytes.as_slice());
        assert_eq!(list.count, 6);
        assert_eq!(list.last_extension as usize, LAST + offset);
        assert_eq!(list.end as usize, snapshot.len());
        assert_eq!((list.base, list.expansion), (0xe400, 0x11c00));
        assert!(buf[END..].iter().all(|v| *v == 0xcc));
    }
}
#[test]
fn normal_image_keeps_original_capture_limit() {
    let mut p = fixture(MARKER);
    p.bytes[0x35] = 0x80;
    p.bytes[0x72 * 512 - 1] = p.bytes[0x72 * 512 - 1].wrapping_sub(0x80);
    let mut buf = vec![0; GV100_MAX_BYTES];
    let (snapshot, list) = source().capture_gv100_vbios::<7>(&mut p, &mut buf).unwrap();
    assert_eq!(list.count, 1);
    assert_eq!(snapshot.len(), GV100_MAX_BYTES);
    assert_eq!(p.next, GV100_MAX_BYTES);
    assert!(source().validate_length(END).is_err());
}
#[test]
fn invalid_or_oversize_headers_do_not_trigger_extra_reads() {
    let mut buf = vec![0; GV100_VBIOS_CAPACITY];
    for (at, bad) in [
        (LAST + 0x31, 0x10),
        (LAST + 0x4b, 0),
        (LAST + 0x48, 1),
        (LAST, 0),
        (LAST + 0x20, 0),
        (0x200, 1),
    ] {
        let mut p = fixture(MARKER);
        p.bytes[at] = bad;
        assert!(source().capture_gv100_vbios::<7>(&mut p, &mut buf).is_err());
        assert_eq!(p.next, GV100_MAX_BYTES);
    }
    let mut p = fixture(MARKER);
    word(&mut p.bytes, LAST + 0x30, 0xfffe);
    word(&mut p.bytes, LAST + 0x48, 0xfffe);
    assert_eq!(
        source().capture_gv100_vbios::<7>(&mut p, &mut buf),
        Err(CaptureError::Bounds)
    );
    assert_eq!(p.next, GV100_MAX_BYTES);
}
#[test]
fn no_publication_after_short_buffer_or_io_or_signature_failure() {
    let mut buf = vec![0; GV100_VBIOS_CAPACITY];
    let mut p = fixture(MARKER);
    assert_eq!(
        source().capture_gv100_vbios::<7>(&mut p, &mut buf[..END - 1]),
        Err(CaptureError::Bounds)
    );
    assert_eq!(p.next, GV100_MAX_BYTES);
    p.next = 0;
    p.fail = Some(END - 4);
    assert_eq!(
        source().capture_gv100_vbios::<7>(&mut p, &mut buf),
        Err(CaptureError::Read(NvStatus::NOT_SUPPORTED))
    );
    p.next = 0;
    p.fail = None;
    p.bytes[LAST + MARKER] = 0;
    assert_eq!(
        source().capture_gv100_vbios::<7>(&mut p, &mut buf),
        Err(CaptureError::Layout(Error::InvalidData(0x28)))
    );
}
