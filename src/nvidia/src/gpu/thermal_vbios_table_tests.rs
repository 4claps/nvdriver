use super::*;

/// The table of an EVGA GTX 750 Ti (GM107, `10de:1380`, `3842:3751`, VBIOS `82.07.32.00.50`,
/// image SHA-256 `6c967247...e1733`) at image offset `0x8c5a`: 4 + 14 * 3 bytes.
const GM107_750TI: [u8; 46] = [
    0x24, 0x04, 0x03, 0x0e, 0x01, 0xe0, 0x00, 0x49, 0x00, 0x00, 0x01, 0x00, 0x00, 0x49, 0x12, 0x00,
    0x00, 0x00, 0x00, 0x47, 0x04, 0x01, 0xff, 0x00, 0x00, 0xff, 0x00, 0x00, 0xff, 0x00, 0x00, 0xff,
    0x00, 0x00, 0xff, 0x00, 0x00, 0xff, 0x00, 0x00, 0xff, 0x00, 0x00, 0xff, 0x00, 0x00,
];

/// `table` behind one pad byte (offset 0 is "no table"), and the result with its words.
fn read(table: &[u8]) -> Option<(ThermalTable, [u32; THERMAL_TABLE_MAX_RECORDS])> {
    let mut rom = [0u8; 400];
    rom[1..1 + table.len()].copy_from_slice(table);
    let mut words = [0u32; THERMAL_TABLE_MAX_RECORDS];
    thermal_table_records(&rom[..1 + table.len()], 1, &mut words).map(|found| (found, words))
}

/// A version `0x24` table with a 4-byte header and 3-byte records.
fn table(records: &[(u8, u16)], declared: u8) -> ([u8; 300], usize) {
    let mut bytes = [0u8; 300];
    bytes[..4].copy_from_slice(&[0x24, 4, 3, declared]);
    for (n, (id, value)) in records.iter().enumerate() {
        bytes[4 + 3 * n] = *id;
        bytes[5 + 3 * n..7 + 3 * n].copy_from_slice(&value.to_le_bytes());
    }
    (bytes, 4 + 3 * records.len())
}

#[test]
fn real_gm107_750ti_table() {
    let (found, words) = read(&GM107_750TI).unwrap();
    assert_eq!(
        found,
        ThermalTable {
            version: 0x24,
            count: 14,
            declared: 14,
            end: ThermalListEnd::Declared,
        }
    );
    assert!(found.is_complete());
    assert_eq!(
        words[..14],
        [
            0x00_e001, 0x00_0049, 0x00_0001, 0x00_1249, 0x00_0000, 0x01_0447, 0xff, 0xff, 0xff,
            0xff, 0xff, 0xff, 0xff, 0xff
        ]
    );
    assert_eq!(
        thermal_table_records(&GM107_750TI, 0, &mut [0; THERMAL_TABLE_MAX_RECORDS]),
        None
    );
}

#[test]
fn the_end_id_and_a_short_image_end_the_list() {
    let (bytes, len) = table(&[(1, 0x1234), (2, 0xffff), (0xfe, 7), (3, 9)], 4);
    let (found, words) = read(&bytes[..len]).unwrap();
    assert_eq!(
        (found.count, found.declared, found.end),
        (2, 4, ThermalListEnd::EndId)
    );
    assert!(found.is_complete());
    assert_eq!(words[..3], [0x12_3401, 0xff_ff02, 0]);
    // The image ends inside the second record: the first one is kept.
    let (found, _) = read(&bytes[..4 + 3 + 2]).unwrap();
    // Stock keeps the records before a failed read; the result says the table is not whole.
    assert_eq!(
        (found.count, found.declared, found.end),
        (1, 4, ThermalListEnd::Truncated)
    );
    assert!(!found.is_complete());
    // The end id first, or the image ending inside the first record: no list.
    assert_eq!(read(&table(&[(0xfe, 0), (1, 1)], 2).0[..10]), None);
    assert_eq!(read(&bytes[..4 + 2]), None);
}

#[test]
fn tables_stock_refuses() {
    let (good, len) = table(&[(1, 2)], 1);
    assert!(read(&good[..len]).is_some());
    for (offset, value) in [
        (0usize, 0x1fu8),
        (0, 0x10),
        (1, 3),
        (1, 0),
        (3, 0),
        (3, 81),
        (3, 255),
    ] {
        let mut bad = good;
        bad[offset] = value;
        assert_eq!(read(&bad[..len]), None, "byte {offset} = {value:#x}");
    }
    // The header itself has to be readable.
    assert_eq!(read(&good[..3]), None);
}

#[test]
fn header_and_record_sizes_set_the_positions() {
    // A 6-byte header and 5-byte records: only the first three bytes of a record are read.
    let mut bytes = [0u8; 300];
    bytes[..4].copy_from_slice(&[0x20, 6, 5, 2]);
    bytes[6..9].copy_from_slice(&[0x11, 0x22, 0x33]);
    bytes[11..14].copy_from_slice(&[0x44, 0x55, 0x66]);
    let (found, words) = read(&bytes[..14]).unwrap();
    assert_eq!(
        found,
        ThermalTable {
            version: 0x20,
            count: 2,
            declared: 2,
            end: ThermalListEnd::Declared,
        }
    );
    assert_eq!(words[..2], [0x33_2211, 0x66_5544]);
    // 80 records is the most stock holds.
    let (mut full, _) = table(&[], 80);
    for n in 0..80 {
        full[4 + 3 * n] = n as u8;
    }
    let (found, words) = read(&full[..4 + 240]).unwrap();
    assert_eq!((found.count, words[79]), (80, 79));
}
