use super::*;
extern crate std;
use std::vec;
use std::vec::Vec;

/// Oracle report: NV_RS_P100_ORACLE=<dir> holding card-*/prom.bin and card-*/surface0-*.bin
/// (stock super-surface). Prints every group's differing bytes; asserts nothing.
#[test]
fn p100_oracle_report() {
    let Ok(dir) = std::env::var("NV_RS_P100_ORACLE") else {
        return;
    };
    let mut cards: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    cards.sort();
    for card in cards {
        let rom = std::fs::read(card.join("prom.bin")).unwrap();
        let surf_path = std::fs::read_dir(&card)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .find(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("surface0-")
            })
            .unwrap();
        let surf = std::fs::read(surf_path).unwrap();
        let bit = (0..rom.len() - 4)
            .find(|&i| &rom[i..i + 4] == b"BIT\0")
            .unwrap() as u32
            - 2;
        let vb = Vbios::new(&rom, bit, 0xf400, 0x2d500 - 0xf400).expect("BIT 'P' found");
        std::println!("== {}", card.display());
        let mut total = 0;
        for (i, g) in GROUPS.iter().enumerate() {
            let mut buf = vec![0u8; g.region as usize];
            let ok = emit(&vb, i, &mut |at, byte| buf[at as usize] = byte).is_some();
            if let Ok(out) = std::env::var("NV_RS_P100_DUMP") {
                let name = card.file_name().unwrap().to_string_lossy().into_owned();
                std::fs::create_dir_all(std::format!("{out}/{name}")).unwrap();
                std::fs::write(std::format!("{out}/{name}/{:06x}.bin", g.surface), &buf).unwrap();
            }
            let s = &surf[g.surface as usize..g.surface as usize + buf.len()];
            let d: Vec<usize> = (0..buf.len()).filter(|&k| buf[k] != s[k]).collect();
            total += d.len();
            std::println!(
                "GROUP class {:02x}: emit={} differ {} (stock nz {})",
                g.class,
                ok,
                d.len(),
                s.iter().filter(|b| **b != 0).count()
            );
            if ok {
                for &k in d.iter().take(64) {
                    std::println!("   +{:#06x}: ours {:02x} stock {:02x}", k, buf[k], s[k]);
                }
            }
        }
        std::println!("TOTAL differ {}", total);
    }
}
