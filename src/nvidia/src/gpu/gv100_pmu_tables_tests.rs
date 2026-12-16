use super::*;
extern crate std;
use std::vec;
use std::vec::Vec;

/// Builds every group into a buffer laid out like the super-surface.
fn build(vb: &Vbios<'_>) -> Vec<(usize, Vec<u8>)> {
    let mut out = Vec::new();
    for (i, g) in GROUPS.iter().enumerate() {
        let mut buf = vec![0u8; g.region as usize];
        emit(vb, i, &mut |at, byte| buf[at as usize] = byte).expect("group builds");
        out.push((g.surface as usize, buf));
    }
    out
}

/// Bytes that differ from stock on the reference card: none since 3 Dec (all nine
/// groups byte-identical; several fields are [O] constants, see the module).
const UNRESOLVED_BYTES: usize = 0;

/// Needs the reference card's VBIOS and stock super-surface (not in the repo; stock bytes
/// are not redistributed): NV_RS_V100_VBIOS=<vbios.rom> NV_RS_V100_SURF=<surface.bin>,
/// the surface being the super-surface read back after stock's ninth group SET.
/// The legacy image is 0xe400 bytes and the extended image starts at 0x1fc00 there.
#[test]
fn matches_reference_stock_surface_when_fixture_present() {
    let (Ok(rom), Ok(surf)) = (
        std::env::var("NV_RS_V100_VBIOS"),
        std::env::var("NV_RS_V100_SURF"),
    ) else {
        return;
    };
    let rom = std::fs::read(rom).unwrap();
    let surf = std::fs::read(surf).unwrap();
    let bit = (0..rom.len() - 4)
        .find(|&i| &rom[i..i + 4] == b"BIT\0")
        .unwrap() as u32
        - 2;
    let vb = Vbios::new(&rom, bit, 0xe400, 0x1fc00 - 0xe400).expect("BIT 'P' found");
    let mut differ = 0;
    for ((surface, buf), g) in build(&vb).iter().zip(GROUPS.iter()) {
        let d = buf
            .iter()
            .zip(&surf[*surface..*surface + buf.len()])
            .filter(|(a, b)| a != b)
            .count();
        std::println!("class {:02x}: {} bytes differ of {}", g.class, d, buf.len());
        differ += d;
    }
    assert_eq!(differ, UNRESOLVED_BYTES);
}

#[test]
fn refuses_an_empty_image_without_panicking() {
    let rom = [0u8; 64];
    assert!(Vbios::new(&rom, 0, 0, 0).is_none());
}

/// A pseudo-random VBIOS whose BIT 'P' slots (and the DCB I2C device table) point at
/// in-ROM tables with small headers, so the serializers run on junk entries. Bytes lean
/// towards small values so entry types hit the cases the serializers handle.
fn random_rom(seed: u64) -> Vec<u8> {
    const LEN: usize = 0x4000;
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut rom = vec![0u8; LEN];
    for b in rom.iter_mut() {
        let r = next();
        *b = if r & 1 == 0 {
            (r >> 8) as u8 % 8
        } else {
            (r >> 8) as u8
        };
    }
    // BIT header at 0 (12 bytes, 6-byte tokens, one token): 'P' v2, 0x70 bytes at 0x40.
    rom[0..12].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 6, 1, 0]);
    rom[12..18].copy_from_slice(&[0x50, 2, 0x70, 0, 0x40, 0]);
    // DCB at 0x20; its I2C device table pointer (+0x12) is the eleventh table below.
    rom[0x36..0x38].copy_from_slice(&0x20u16.to_le_bytes());
    let slots = [0x00, 0x20, 0x28, 0x2c, 0x38, 0x3c, 0x40, 0x44, 0x4c, 0x6c];
    let mut k = 0;
    while k <= slots.len() {
        let at = 0x100 + k * 0x600;
        if k < slots.len() {
            let p = 0x40 + slots[k];
            rom[p..p + 4].copy_from_slice(&(at as u32).to_le_bytes());
        } else {
            rom[0x32..0x34].copy_from_slice(&(at as u16).to_le_bytes());
        }
        // Header: size 6..=9, then sizes and counts that pass the guards most of the time.
        let r = next();
        rom[at + 1] = 6 + (r % 4) as u8;
        let mut j = 2;
        while j < 6 {
            rom[at + j] = (next() % 48) as u8;
            j += 1;
        }
        k += 1;
    }
    rom
}

/// Junk VBIOS tables: every group is refused or written inside its region, never a
/// panic (an overflowing offset or shift panics here, as tests build with overflow
/// checks), and every serializer really writes on some inputs, so the check is live.
#[test]
fn writes_stay_inside_each_region() {
    let mut written = [0usize; GROUPS.len()];
    let mut seed = 1u64;
    while seed <= 4000 {
        let rom = random_rom(seed);
        let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).expect("token found");
        for (i, g) in GROUPS.iter().enumerate() {
            let mut n = 0usize;
            let _ = emit(&vb, i, &mut |at, _| {
                assert!(at < g.region, "class {:02x} wrote {at:#x}", g.class);
                n += 1;
            });
            written[i] += n;
        }
        // The copy-out shape and the SET group come from one reading of the table.
        if let Some((mask, _)) = pwr_device_status_shape(&vb) {
            let mut hdr = [0u8; 12];
            let idx = GROUPS.iter().position(|g| g.class == 0x28).unwrap();
            if emit(&vb, idx, &mut |at, b| {
                if (at as usize) < hdr.len() {
                    hdr[at as usize] = b;
                }
            })
            .is_some()
            {
                assert_eq!(hdr[8..12], mask.to_le_bytes());
            }
        }
        seed += 1;
    }
    for (g, n) in GROUPS.iter().zip(written) {
        assert!(n > 0, "class {:02x} never wrote a byte", g.class);
    }
}

/// Stock's twelve recorded requests (the nine SETs and three PWR_DEVICE copy-outs) have
/// these non-zero bytes and lengths, nothing else. [O]
#[test]
fn requests_match_the_recorded_stock_requests() {
    let stock: [(usize, u8, u8, u8); 10] = [
        (0x434, 0x13, 0x1c, 0),
        (0x124, 0x13, 0x1b, 0),
        (0x1f4, 0x13, 0x19, 0),
        (0x124, 0x13, 0x1a, 0),
        (0x24, 0x18, 0x2a, 0),
        (0x44, 0x18, 0x26, 0),
        (0x404, 0x18, 0x27, 0),
        (0x164, 0x18, 0x28, 0),
        (0x1f4, 0x18, 0x29, 0),
        (0x74, 0x18, 0x28, 1),
    ];
    for (cmd, &(len, unit, class, copy_out)) in stock.iter().enumerate() {
        assert_eq!(request_len(cmd), Some(len), "cmd {cmd}");
        assert!(len <= REQUEST_MAX);
        for i in 0..len {
            let want = match i {
                1 => unit,
                4 => 0x1b,
                0x10 => class,
                0x11 => copy_out,
                _ => 0,
            };
            assert_eq!(request_byte(cmd, i), want, "cmd {cmd} byte {i:#x}");
        }
    }
    assert_eq!(request_len(COPY_OUT_CMD + 1), None);
}

/// Stock's copy-out region on the reference card has exactly nine non-zero bytes. [O]
#[test]
fn copy_out_region_matches_the_recorded_stock_span() {
    let mut nonzero = Vec::new();
    for i in 0..COPY_OUT.region as usize {
        let b = copy_out_byte(0x83, 7, i);
        if b != 0 {
            nonzero.push((i, b));
        }
    }
    assert_eq!(
        nonzero,
        vec![
            (0, 0x01),
            (1, 0xff),
            (2, 0x28),
            (4, 0x08),
            (8, 0x83),
            (0xc10, 0x01),
            (0xc11, 0xff),
            (0xc12, 0xff),
            (0xc14, 0x07),
        ]
    );
}

#[test]
fn status_shape_matches_reference_card_when_fixture_present() {
    let Ok(rom) = std::env::var("NV_RS_V100_VBIOS") else {
        return;
    };
    let rom = std::fs::read(rom).unwrap();
    let bit = (0..rom.len() - 4)
        .find(|&i| &rom[i..i + 4] == b"BIT\0")
        .unwrap() as u32
        - 2;
    let vb = Vbios::new(&rom, bit, 0xe400, 0x1fc00 - 0xe400).unwrap();
    assert_eq!(pwr_device_status_shape(&vb), Some((0x83, 7)));
}

/// A BIT header at 0 with one 'P' v2 token whose data (at 0x40) is `p_size` bytes long.
fn rom_with_p(p_size: u16) -> Vec<u8> {
    let mut rom = vec![0u8; 0x400];
    rom[0..12].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 6, 1, 0]);
    let [lo, hi] = p_size.to_le_bytes();
    rom[12..18].copy_from_slice(&[0x50, 2, lo, hi, 0x40, 0]);
    rom
}

#[test]
fn table_slots_past_the_declared_p_data_are_absent() {
    let mut rom = rom_with_p(4);
    // Slot 0x3c holds a plausible in-ROM pointer, but the token declares 4 data bytes.
    rom[0x40 + 0x3c..0x40 + 0x40].copy_from_slice(&0x100u32.to_le_bytes());
    let vb = Vbios::new(&rom, 0, 0x400, 0).expect("token found");
    assert_eq!(vb.table(0x3c), None);
    assert_eq!(vb.table(0x00), Some(0));
    let mut rom = rom_with_p(0x40);
    rom[0x40 + 0x3c..0x40 + 0x40].copy_from_slice(&0x100u32.to_le_bytes());
    let vb = Vbios::new(&rom, 0, 0x400, 0).expect("token found");
    assert_eq!(vb.table(0x3c), Some(0x100));
}

#[test]
fn sparse_type_tables_are_refused() {
    let t = |types: &'static [u8]| move |k: usize| types.get(k).copied();
    assert_eq!(contiguous_count(3, t(&[1, 1, 0])), Some(2));
    assert_eq!(contiguous_count(3, t(&[2, 2, 2])), Some(3));
    assert_eq!(contiguous_count(3, t(&[0, 0, 0])), Some(0));
    assert_eq!(contiguous_count(3, t(&[1, 0, 1])), None);
    assert_eq!(contiguous_count(3, t(&[2, 0, 2])), None);
    assert_eq!(contiguous_count(3, t(&[1, 1])), None, "short table");
}

#[test]
fn pstate_sub_entries_that_spill_into_the_next_record_are_refused() {
    // P slot 0x00 -> pstate table at 0x100: header 6 bytes, base 3, 1 entry, sub 6 bytes.
    let pstate = |sn: u8| {
        let mut rom = rom_with_p(0x80);
        rom[0x40..0x44].copy_from_slice(&0x100u32.to_le_bytes());
        rom[0x100..0x106].copy_from_slice(&[0x10, 6, 3, 1, 6, sn]);
        rom
    };
    let pstate_index = GROUPS.iter().position(|g| g.class == 0x1c).unwrap();
    for (sn, fits) in [(86u8, true), (87, false)] {
        let mut rom = pstate(sn);
        rom.resize(0x2000, 0);
        let vb = Vbios::new(&rom, 0, 0x2000, 0).expect("token found");
        let built = emit(&vb, pstate_index, &mut |_, _| {});
        assert_eq!(built.is_some(), fits, "sn = {sn}");
    }
}

/// PWR_DEVICE slot count = highest device index + 1: 8 for the reference board's mask
/// (0x83), 16 for the #136 PCIe board's (0x83ff), where a fixed 8 faulted the PMU.
#[test]
fn pwr_device_slots_follow_the_highest_device() {
    assert_eq!(pwr_device_slots(0x83), 8);
    assert_eq!(pwr_device_slots(0x83ff), 16);
    assert_eq!(pwr_device_slots(0x1), 1);
    assert_eq!(pwr_device_slots(0x8000_0000), 32);
    assert_eq!(copy_out_byte(0x83ff, 7, 4), 16);
}

/// A PWR_DEVICE table (P slot 0x3c -> 0x100: header 6 bytes, 22-byte entries, 20 entries)
/// with these entry types and, for type 2, these input pairs.
fn rom_with_pwr_devices(types: &[u8], inputs: &[(usize, u8, u8)]) -> Vec<u8> {
    let mut rom = rom_with_p(0x80);
    rom[0x40 + 0x3c..0x40 + 0x40].copy_from_slice(&0x100u32.to_le_bytes());
    rom[0x100..0x106].copy_from_slice(&[0x20, 6, 22, 20, 0, 0]);
    for (i, &ty) in types.iter().enumerate() {
        rom[0x106 + i * 22] = ty;
    }
    for &(i, a, b) in inputs {
        rom[0x106 + i * 22 + 14] = a;
        rom[0x106 + i * 22 + 15] = b;
    }
    rom
}

fn pwr_device_header(rom: &[u8]) -> Option<[u8; 12]> {
    let vb = Vbios::new(rom, 0, rom.len() as u32, 0).expect("token found");
    let index = GROUPS.iter().position(|g| g.class == 0x28).unwrap();
    let mut hdr = [0u8; 12];
    emit(&vb, index, &mut |at, b| {
        if (at as usize) < hdr.len() {
            hdr[at as usize] = b;
        }
    })?;
    Some(hdr)
}

#[test]
fn pwr_device_header_count_is_derived_from_the_table() {
    // The reference board's shape: devices 0, 1 (type 1) and 7 (type 2, inputs 5 and 6).
    let reference = rom_with_pwr_devices(&[1, 1, 0, 0, 0, 0, 0, 2], &[(7, 5, 6)]);
    let hdr = pwr_device_header(&reference).expect("reference shape builds");
    assert_eq!(hdr[4], 8);
    assert_eq!(hdr[8..12], 0x83u32.to_le_bytes());
    let vb = Vbios::new(&reference, 0, reference.len() as u32, 0).unwrap();
    assert_eq!(pwr_device_status_shape(&vb), Some((0x83, 7)));

    // One type-2 device, a type-1 device at index 15: the count follows it to 16.
    let mut types = [0u8; 16];
    types[0] = 1;
    types[7] = 2;
    types[15] = 1;
    let wide = rom_with_pwr_devices(&types, &[(7, 5, 6)]);
    let hdr = pwr_device_header(&wide).expect("one type-2 device builds");
    assert_eq!(hdr[4], 16);
    assert_eq!(hdr[8..12], 0x8081u32.to_le_bytes());
}

/// The #136 PCIe board without a trailing `PWR_CHRELATIONSHIP` table: four type-2 devices
/// sharing inputs 1 and 2. Because the fallback sub-group is input-keyed and would collide,
/// we build the device-keyed slots and emit an empty sub-group header (count=0, mask=0)
/// with no colliding entries.
#[test]
fn several_type_2_devices_with_colliding_inputs_build_slots_only() {
    let rom = rom_with_pwr_devices(
        &[2, 2, 1, 1, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 0, 1],
        &[(0, 0, 2), (1, 1, 3), (6, 1, 2), (7, 5, 6)],
    );
    // The SET group builds (header is present), even though inputs 1 and 2 collide.
    assert!(pwr_device_header(&rom).is_some());
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    // mask covers all four type-2 devices (0,1,6,7) plus the type-1 devices (2,3,4,5,8,9,15).
    // types: 2,2,1,1,1,1,2,2,1,1,0,0,0,0,0,1 -> mask bits 0-9 and 15 = 0x83FF; sub-group skipped -> top 0.
    assert_eq!(pwr_device_status_shape(&vb), Some((0x83FF, 0)));

    let index = GROUPS.iter().position(|g| g.class == 0x28).unwrap();
    let mut buf = vec![0u8; GROUPS[index].region as usize];
    emit(&vb, index, &mut |at, b| buf[at as usize] = b).expect("emit ok");
    let sub = 0x30 + 32 * 0x150;
    assert_eq!(
        u32::from_le_bytes(buf[sub..sub + 4].try_into().unwrap()),
        0x00ff_ff01
    );
    assert_eq!(u16::from_le_bytes([buf[sub + 4], buf[sub + 5]]), 0);
    assert_eq!(
        u32::from_le_bytes(buf[sub + 8..sub + 12].try_into().unwrap()),
        0
    );
    assert!(buf[sub + 0x10..].iter().all(|&b| b == 0));
}

/// Several type-2 devices whose inputs are disjoint build fine: each input maps to its own
/// sub-group slot, so no entry is overwritten.
#[test]
fn several_type_2_devices_with_disjoint_inputs_build() {
    // Devices 0 and 7 are type 2; inputs (0,2) and (5,6) share nothing.
    let rom = rom_with_pwr_devices(&[2, 0, 0, 0, 0, 0, 0, 2], &[(0, 0, 2), (7, 5, 6)]);
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    // mask: type-2 at index 0 and 7 -> 0x81; top = highest input + 1 = 7.
    assert_eq!(pwr_device_status_shape(&vb), Some((0x81, 7)));

    // A colliding pair without a relationship table builds slots only (sub-group count = 0).
    let rom = rom_with_pwr_devices(&[2, 0, 0, 0, 0, 0, 0, 2], &[(0, 0, 2), (7, 2, 6)]);
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(pwr_device_status_shape(&vb), Some((0x81, 0)));
}

#[test]
fn stock_v100_power_topology_relationships_match_capture() {
    let mut rom = rom_with_pwr_devices(
        &[2, 2, 1, 1, 1, 1, 2, 2, 1, 1, 0, 0, 0, 0, 0, 1],
        &[(0, 0, 2), (1, 1, 3), (6, 1, 2), (7, 5, 6)],
    );
    // 7 trailing PWR_CHRELATIONSHIP entries (2b1d = 6 bytes each) matching stock V100 capture.
    rom[0x104] = 6;
    rom[0x105] = 7;
    let rel_base = 0x106 + 20 * 22;
    let rels: [(u8, u8, u32); 7] = [
        (1, 3, 0x0000_1000),
        (1, 4, 0x0000_1000),
        (1, 5, 0x0000_1000),
        (1, 2, 0xffff_f000),
        (0, 0, 0x0000_0000),
        (1, 1, 0xffff_f000),
        (1, 0, 0x0000_1000),
    ];
    for (j, &(ty, ch, w)) in rels.iter().enumerate() {
        let r = rel_base + j * 6;
        rom[r] = ty;
        rom[r + 1] = ch;
        rom[r + 2..r + 6].copy_from_slice(&w.to_le_bytes());
    }

    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).expect("token found");
    let index = GROUPS.iter().position(|g| g.class == 0x28).unwrap();
    let mut buf = vec![0u8; GROUPS[index].region as usize];
    emit(&vb, index, &mut |at, b| buf[at as usize] = b).expect("emit ok");

    let u32_at = |off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
    // Header: phys_mask = 0x833c, +0x1c = 0xff
    assert_eq!(u32_at(0x08), 0x83ff);
    assert_eq!(u32_at(0x18), 0x833c);
    assert_eq!(u32_at(0x1c), 0xff);
    // Transitive dependentChMask at +0x20 of type-2 slots 0, 1, 6, 7
    let slot_off = |i: usize| 0x30 + i * 0x150;
    assert_eq!(u32_at(slot_off(0) + 0x20), 0x38);
    assert_eq!(u32_at(slot_off(1) + 0x20), 0x34);
    assert_eq!(u32_at(slot_off(6) + 0x20), 0x30);
    assert_eq!(u32_at(slot_off(7) + 0x20), 0x3f);
    // Sub-group at 0x2a30 (surface 0x22de0)
    let sub = 0x30 + 32 * 0x150;
    let rel_off = |j: usize| sub + 0x10 + j * 0x40;
    assert_eq!(u32_at(sub), 0x00ff_ff01);
    assert_eq!(u16::from_le_bytes([buf[sub + 4], buf[sub + 5]]), 7);
    assert_eq!(u32_at(sub + 8), 0x6f);
    assert_eq!(u32_at(rel_off(0) + 4), 3);
    assert_eq!(u32_at(rel_off(0) + 8), 0x1000);
    assert_eq!(u32_at(rel_off(3) + 4), 2);
    assert_eq!(u32_at(rel_off(3) + 8), 0xffff_f000);
    assert_eq!(u32_at(rel_off(5) + 4), 1);
    assert_eq!(u32_at(rel_off(5) + 8), 0xffff_f000);
    assert_eq!(u32_at(rel_off(6) + 4), 0);
    assert_eq!(u32_at(rel_off(6) + 8), 0x1000);
}

#[test]
fn pwr_chrelationship_rejects_unknown_type_and_truncated_weight() {
    // Unknown relationship type (2 != WEIGHT) is refused by both shape and emit.
    let mut rom = rom_with_pwr_devices(&[1, 2], &[(1, 0, 0)]);
    rom[0x104] = 6;
    rom[0x105] = 1;
    let rel_base = 0x106 + 20 * 22;
    rom[rel_base] = 2; // unsupported relationship type
    rom[rel_base + 1] = 0;
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(pwr_device_status_shape(&vb), None);
    assert_eq!(pwr_device_header(&rom), None);

    // Valid type=1 but ROM truncated inside the 4-byte weight field: both shape and emit refuse.
    rom[rel_base] = 1;
    rom.truncate(rel_base + 4); // only 2 of 4 weight bytes present
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(pwr_device_status_shape(&vb), None);
    assert_eq!(pwr_device_header(&rom), None);
}

#[test]
fn pwr_chrelationship_deep_transitive_dep_mask_reaches_fixed_point() {
    // Descending 6-level summation chain: ch0 -> ch5 -> ch4 -> ch3 -> ch2 -> ch1 (ch1 physical).
    // Because ch0 sits at index 0 before ch2..ch5, a single ascending pass only yields 0x30
    // ({5, 4}) for ch0; reaching 0x3e ({5, 4, 3, 2, 1}) exercises multiple fixed-point passes.
    let mut rom = rom_with_pwr_devices(
        &[2, 1, 2, 2, 2, 2],
        &[(0, 0, 0), (5, 1, 1), (4, 2, 2), (3, 3, 3), (2, 4, 4)],
    );
    rom[0x104] = 6;
    rom[0x105] = 5;
    let rel_base = 0x106 + 20 * 22;
    let rel_targets: [u8; 5] = [5, 4, 3, 2, 1];
    for (j, &target_ch) in rel_targets.iter().enumerate() {
        let r = rel_base + j * 6;
        rom[r] = 1;
        rom[r + 1] = target_ch;
        rom[r + 2..r + 6].copy_from_slice(&0x1000u32.to_le_bytes());
    }
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    let index = GROUPS.iter().position(|g| g.class == 0x28).unwrap();
    let mut buf = vec![0u8; GROUPS[index].region as usize];
    emit(&vb, index, &mut |at, b| buf[at as usize] = b).expect("emit ok");
    let u32_at = |off: usize| u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
    // Header +0x1c preserves low-8 mask (0x3f here, 0x83 on SXM2, 0xff on PCIe).
    assert_eq!(u32_at(0x1c), 0x3f);
    // ch0 depends transitively on ch1..ch5 => mask 0x3e (single pass would only yield 0x30).
    let slot_off = |i: usize| 0x30 + i * 0x150;
    assert_eq!(u32_at(slot_off(0) + 0x20), 0x3e);
    assert_eq!(u32_at(slot_off(5) + 0x20), 0x1e);
}

#[test]
fn pwr_policy_tgp_limits_parses_stock_v100_pcie_and_rejects_invalid() {
    let mut rom = vec![0u8; 0x800];
    // BIT header at 0 (12 bytes, 6-byte tokens, 1 token): 'P' v2, 0x70 bytes at 0x40.
    rom[0..12].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 6, 1, 0]);
    rom[12..18].copy_from_slice(&[0x50, 2, 0x70, 0, 0x40, 0]);
    // Slot 0x2c (PWR_POLICY) -> table at 0x100.
    rom[0x40 + 0x2c..0x40 + 0x30].copy_from_slice(&0x100u32.to_le_bytes());
    let t = 0x100usize;
    let hs = 0x20usize;
    let es = 42usize;
    rom[t] = 0x30;
    rom[t + 1] = hs as u8;
    rom[t + 2] = es as u8;
    rom[t + 3] = 4; // 4 policy entries
    rom[t + 0x0a] = 2; // tgpPolicyIdx = 2 (stock V100-PCIE-32GB)
    let p2 = t + hs + 2 * es;
    rom[p2 + 2..p2 + 6].copy_from_slice(&100_000u32.to_le_bytes());
    rom[p2 + 6..p2 + 10].copy_from_slice(&250_000u32.to_le_bytes());
    rom[p2 + 10..p2 + 14].copy_from_slice(&250_000u32.to_le_bytes());

    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(
        pwr_policy_tgp_limits(&vb),
        Some((100_000, 250_000, 250_000))
    );

    // Unset tgpPolicyIdx (0xff) returns None.
    rom[t + 0x0a] = 0xff;
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(pwr_policy_tgp_limits(&vb), None);

    // Inverted bounds (min > rated) return None.
    rom[t + 0x0a] = 2;
    rom[p2 + 2..p2 + 6].copy_from_slice(&300_000u32.to_le_bytes());
    let vb = Vbios::new(&rom, 0, rom.len() as u32, 0).unwrap();
    assert_eq!(pwr_policy_tgp_limits(&vb), None);
}

#[test]
fn extract_vbios_vf_profile_parses_sxm2_and_pcie_and_clamps_volt_bounds() {
    let build_rom = |boost_mhz: u32, base_mhz: u32, vmin_uv: u32, vmax_uv: u32| {
        let mut rom = vec![0u8; 0x1000];
        rom[0..12].copy_from_slice(&[0xff, 0xb8, b'B', b'I', b'T', 0, 0, 0, 12, 6, 1, 0]);
        rom[12..18].copy_from_slice(&[0x50, 2, 0x74, 0, 0x40, 0]);
        // Slot 0x00 (PSTATE) -> 0x100, Slot 0x38 (VPSTATE) -> 0x300, Slot 0x6c (VOLT_DEVICE) -> 0x500
        rom[0x40..0x44].copy_from_slice(&0x100u32.to_le_bytes());
        rom[0x40 + 0x38..0x40 + 0x3c].copy_from_slice(&0x300u32.to_le_bytes());
        rom[0x40 + 0x6c..0x40 + 0x70].copy_from_slice(&0x500u32.to_le_bytes());

        // PSTATE table at 0x100: 1 entry (P0), hs=6, bs=4, n=1, ss=6, sn=1
        rom[0x100..0x106].copy_from_slice(&[0x50, 6, 4, 1, 6, 1]);
        rom[0x106] = 0x0f; // P0
        rom[0x10a..0x10c].copy_from_slice(&(base_mhz as u16).to_le_bytes());
        let mm = 135u32 | (boost_mhz << 14);
        rom[0x10c..0x110].copy_from_slice(&mm.to_le_bytes());

        // VPSTATE table at 0x300: 2 entries (0=base, 1=boost), hs=10, es=4, n=2, ss=4, sn=1
        rom[0x300..0x30a].copy_from_slice(&[0x10, 10, 4, 2, 4, 1, 1, 1, 0, 1]);
        let r0 = 0x30a;
        rom[r0 + 4..r0 + 8].copy_from_slice(&base_mhz.to_le_bytes());
        let r1 = r0 + 8;
        rom[r1 + 4..r1 + 8].copy_from_slice(&boost_mhz.to_le_bytes());

        // VOLT_DEVICE table at 0x500: 1 entry, hs=4, es=28, n=1
        rom[0x500..0x504].copy_from_slice(&[0x10, 4, 28, 1]);
        rom[0x504] = 0x03; // PWM
        rom[0x504 + 8..0x504 + 12].copy_from_slice(&vmin_uv.to_le_bytes());
        rom[0x504 + 12..0x504 + 16].copy_from_slice(&vmax_uv.to_le_bytes());
        rom
    };

    // V100-SXM2: 1530 MHz -> NDIV 204; raw VBIOS [300 mV, 1300 mV] clamps to [650 mV, 1050 mV].
    let sxm2 = build_rom(1530, 1290, 300_000, 1_300_000);
    let vb_sxm2 = Vbios::new(&sxm2, 0, sxm2.len() as u32, 0).unwrap();
    let prof_sxm2 = extract_vbios_vf_profile(&vb_sxm2).expect("sxm2 vf profile");
    assert_eq!(prof_sxm2.boost_gpc_mhz, 1530);
    assert_eq!(prof_sxm2.base_gpc_mhz, 1290);
    assert_eq!(prof_sxm2.min_gpc_mhz, 135);
    assert_eq!(prof_sxm2.boost_gpc_ndiv, 204);
    assert_eq!(
        prof_sxm2.volt_min_uv,
        crate::gpu::pmu_volt::MIN_SAFE_VOLT_UV
    );
    assert_eq!(
        prof_sxm2.volt_max_uv,
        crate::gpu::pmu_volt::MAX_SAFE_VOLT_UV
    );

    // V100-PCIe: 1380 MHz -> NDIV 184; custom max ceiling 950 mV respected.
    let pcie = build_rom(1380, 1245, 650_000, 950_000);
    let vb_pcie = Vbios::new(&pcie, 0, pcie.len() as u32, 0).unwrap();
    let prof_pcie = extract_vbios_vf_profile(&vb_pcie).expect("pcie vf profile");
    assert_eq!(prof_pcie.boost_gpc_mhz, 1380);
    assert_eq!(prof_pcie.boost_gpc_ndiv, 184);
    assert_eq!(prof_pcie.volt_max_uv, 950_000);
}
