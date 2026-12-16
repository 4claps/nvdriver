use super::*;

/// The table of an EVGA GTX 750 Ti (GM107, `10de:1380`, `3842:3751`, VBIOS `82.07.32.00.50`,
/// image SHA-256 `6c967247...e1733`): image offset `0x7828`, 3,073 bytes (13 + 90 * 34).
const GM107_750TI: &[u8] = include_bytes!("../../tests/fixtures/gm107-750ti-voltage-map.bin");

/// A table of `entries` zero entries with the given header and entry size, at offset 4.
fn table(header_size: u8, entry_size: u8, entries: u8) -> ([u8; 512], u32) {
    let mut rom = [0u8; 512];
    rom[4] = 0x20;
    rom[5] = header_size;
    rom[6] = entry_size;
    rom[7] = entries;
    (rom, 4)
}

#[test]
fn real_gm107_750ti_table() {
    let header = voltage_map20_header(GM107_750TI, 0);
    // Offset 0 is stock's "no table" value, so the fixture is read behind one pad byte.
    assert_eq!(header, None);
    let mut rom = [0u8; 3074];
    rom[1..].copy_from_slice(GM107_750TI);
    let header = voltage_map20_header(&rom, 1).unwrap();
    assert_eq!(
        header,
        VoltageMapHeader {
            header_size: 13,
            entry_size: 0x22,
            entry_count: 90,
            byte4: 1,
            word5: 200,
            byte7: 1,
            byte8: 0,
            byte9: Some(3),
            word10: Some(0),
            byte12: Some(2),
            word13: None,
        }
    );
    let entry = |index| voltage_map20_entry(&rom, 1, &header, index).unwrap();
    assert_eq!(
        entry(0),
        VoltageMapEntry {
            mode: VoltageMapMode::Mode0([61_560_327, -55_017, 150_763]),
            byte1: 0xff,
            min: 1_137_500,
            max: 1_300_000,
        }
    );
    assert_eq!(
        entry(1),
        VoltageMapEntry {
            mode: VoltageMapMode::Mode1([22_208_000, 0, -97, 0, 0, 0]),
            byte1: 0xff,
            min: 1_168_750,
            max: 1_225_000,
        }
    );
    assert_eq!(
        entry(7),
        VoltageMapEntry {
            mode: VoltageMapMode::Mode3(2058),
            byte1: 0xff,
            min: 600_000,
            max: 1_500_000,
        }
    );
    assert_eq!(entry(16).byte1, 0x11);
    assert_eq!(
        entry(24).mode,
        VoltageMapMode::Mode0([14_232_784, -4636, 6355])
    );
    let (mut mode0, mut mode1, mut mode3) = (0, 0, 0);
    for index in 0..90 {
        match entry(index).mode {
            VoltageMapMode::Mode0(_) => mode0 += 1,
            VoltageMapMode::Mode1(_) => mode1 += 1,
            VoltageMapMode::Mode2(_) => panic!("no mode 2 entry in this ROM"),
            VoltageMapMode::Mode3(_) => mode3 += 1,
        }
    }
    assert_eq!((mode0, mode1, mode3), (77, 10, 3));
    assert_eq!(voltage_map20_entry(&rom, 1, &header, 90), None);
    // One byte short of the last entry: stock's read of that entry fails, so the table fails.
    assert_eq!(voltage_map20_header(&rom[..3073], 1), None);
}

#[test]
fn header_fields_follow_the_header_size() {
    for (size, byte9, word10, byte12, word13) in [
        (9u8, false, false, false, false),
        (10, true, false, false, false),
        (11, true, false, false, false),
        (12, true, true, false, false),
        (13, true, true, true, false),
        (14, true, true, true, false),
        (15, true, true, true, true),
        (40, true, true, true, true),
    ] {
        let (mut rom, at) = table(size, 0x22, 0);
        rom[4 + 4] = 0xfd;
        rom[4 + 5..4 + 15].copy_from_slice(&[0x34, 0x12, 7, 8, 9, 0x0b, 0x0a, 12, 0x0e, 0x0d]);
        let header = voltage_map20_header(&rom, at).unwrap();
        assert_eq!(
            (header.byte4, header.word5, header.byte7, header.byte8),
            (0xfd, 0x1234, 7, 8)
        );
        assert_eq!(header.byte9, byte9.then_some(9), "size {size}");
        assert_eq!(header.word10, word10.then_some(0x0a0b), "size {size}");
        assert_eq!(header.byte12, byte12.then_some(12), "size {size}");
        assert_eq!(header.word13, word13.then_some(0x0d0e), "size {size}");
    }
}

#[test]
fn tables_stock_rejects() {
    let (rom, at) = table(13, 0x22, 2);
    assert!(voltage_map20_header(&rom, at).is_some());
    assert_eq!(voltage_map20_header(&rom, 0), None);
    assert_eq!(voltage_map20_header(&rom, u32::MAX), None);
    for version in [0x10u8, 0x21, 0x2f, 0x30] {
        let mut other = rom;
        other[4] = version;
        assert_eq!(
            voltage_map20_header(&other, at),
            None,
            "version {version:#x}"
        );
    }
    assert_eq!(voltage_map20_header(&table(8, 0x22, 0).0, 4), None);
    assert_eq!(voltage_map20_header(&table(13, 0x21, 0).0, 4), None);
    // A mode above 3 in any entry fails the table; bits 7:5 of the mode byte are not the mode.
    let mut bad = rom;
    bad[4 + 13 + 0x22] = 4;
    assert_eq!(voltage_map20_header(&bad, at), None);
    bad[4 + 13 + 0x22] = 0xe3;
    assert!(voltage_map20_header(&bad, at).is_some());
    // The header and each entry must be inside the image.
    assert_eq!(voltage_map20_header(&rom[..4 + 12], at), None);
    assert_eq!(
        voltage_map20_header(&rom[..4 + 13 + 2 * 0x22 - 1], at),
        None
    );
    assert!(voltage_map20_header(&rom[..4 + 13 + 2 * 0x22], at).is_some());
}

#[test]
fn entry_size_selects_the_read_and_the_step() {
    // 0x22 to 0x25: two bytes and eight dwords. 0x26 and above: nine dwords.
    for (size, read) in [(0x22u8, 34usize), (0x25, 34), (0x26, 38), (0x30, 38)] {
        let (mut rom, at) = table(9, size, 2);
        let second = 4 + 9 + usize::from(size);
        rom[second] = 1;
        rom[second + 1] = 0x5a;
        for n in 0..8 {
            rom[second + 2 + 4 * n..second + 6 + 4 * n]
                .copy_from_slice(&(n as u32 + 1).to_le_bytes());
        }
        let header = voltage_map20_header(&rom[..second + read], at).unwrap();
        assert_eq!(
            voltage_map20_header(&rom[..second + read - 1], at),
            None,
            "size {size:#x}"
        );
        assert_eq!(
            voltage_map20_entry(&rom, at, &header, 1),
            Some(VoltageMapEntry {
                mode: VoltageMapMode::Mode1([3, 4, 5, 6, 7, 8]),
                byte1: 0x5a,
                min: 1,
                max: 2,
            })
        );
    }
}

#[test]
fn limits_are_22_bit_signed_and_coefficients_are_32_bit_signed() {
    let (mut rom, at) = table(9, 0x22, 4);
    let entry = |index: usize| 4 + 9 + 0x22 * index;
    let put = |rom: &mut [u8; 512], index: usize, n: usize, value: u32| {
        rom[entry(index) + 2 + 4 * n..entry(index) + 6 + 4 * n]
            .copy_from_slice(&value.to_le_bytes());
    };
    put(&mut rom, 0, 0, 0x001f_ffff); // largest positive limit
    put(&mut rom, 0, 1, 0x0020_0000); // bit 21 is the sign
    put(&mut rom, 1, 0, 0xffc0_0001); // bits 31:22 are not part of the limit
    put(&mut rom, 1, 1, 0x003f_ffff);
    rom[entry(2)] = 2;
    put(&mut rom, 2, 2, 0xffff_ffff);
    put(&mut rom, 2, 4, 0x8000_0000);
    rom[entry(3)] = 3;
    put(&mut rom, 3, 2, 0xabcd_1234);
    let header = voltage_map20_header(&rom, at).unwrap();
    let read = |index| voltage_map20_entry(&rom, at, &header, index).unwrap();
    assert_eq!((read(0).min, read(0).max), (0x1f_ffff, -0x20_0000));
    assert_eq!((read(1).min, read(1).max), (1, -1));
    assert_eq!(read(2).mode, VoltageMapMode::Mode2([-1, 0, i32::MIN]));
    assert_eq!(read(3).mode, VoltageMapMode::Mode3(0x1234));
}
