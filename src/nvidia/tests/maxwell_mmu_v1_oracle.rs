use nv_rs_core::uvm::mmu_v1::{
    index_bits, make_pde, make_pte, make_sked_reflected_pte, poisoned_pte, unmapped_pte, Aperture,
    PAGE_128K, PAGE_4K, PAGE_64K,
};
use nv_rs_core::uvm::va_space::Protection;

type PdeCase = (
    &'static str,
    Option<(u64, bool)>,
    Option<(u64, bool)>,
    &'static str,
);

fn parse_u64(s: &str) -> u64 {
    let s = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    u64::from_str_radix(s, 16).unwrap()
}

#[test]
fn maxwell_mmu_v1_regression_fixture() {
    // Fixture pinned at tests/oracles/maxwell_mmu_v1.json (schema
    // nvdriver.maxwell_mmu_v1_regression_fixture.v1). This test pins the same
    // golden vectors against the in-tree exact MMU v1 encoders so accidental
    // changes fail loudly. Provenance: master ac1dd0bb, citing NVIDIA 580.178.04
    // uvm_maxwell_mmu.c / hwref/maxwell/gm107/dev_mmu.h.

    // Geometry / index_bits (GM20x 64k-big and GM10x 128k-big).
    assert_eq!(index_bits(0, 0, false), 14, "GM20x PDE");
    assert_eq!(index_bits(0, 0, true), 13, "GM10x PDE");
    assert_eq!(index_bits(1, PAGE_4K, false), 14, "GM20x 4k PTE");
    assert_eq!(index_bits(1, PAGE_64K, false), 10, "GM20x 64k PTE");
    assert_eq!(index_bits(1, PAGE_4K, true), 15, "GM10x 4k PTE");
    assert_eq!(index_bits(1, PAGE_128K, true), 10, "GM10x 128k PTE");

    // PDE cases.
    let pde_cases: [PdeCase; 5] = [
        (
            "big_vid_small_sys",
            Some((0x0000_0000_7ffe_0000, true)),
            Some((0x0000_0001_0000_1000, false)),
            "0x0100001e007ffe01",
        ),
        (
            "big_sys_small_vid",
            Some((0x0000_0001_0000_2000, false)),
            Some((0x0000_0000_00ab_c000, true)),
            "0x0000abcd01000022",
        ),
        (
            "big_only_vid",
            Some((0x0000_0000_1234_5000, true)),
            None,
            "0x0000000800123451",
        ),
        (
            "small_only_sys",
            None,
            Some((0x0000_0002_3456_7000, false)),
            "0x0234567600000000",
        ),
        ("empty", None, None, "0x0000000000000000"),
    ];
    for (name, big, small, expected) in pde_cases {
        assert_eq!(make_pde(big, small), parse_u64(expected), "pde {name}");
    }

    // PTE cases.
    struct PteCase {
        name: &'static str,
        aperture: Aperture,
        phys: u64,
        prot: Protection,
        cached: bool,
        expected: &'static str,
    }
    let pte_cases = [
        PteCase {
            name: "sys_coh_rw_atomic_uncached",
            aperture: Aperture::SystemCoherent,
            phys: 0x0000_0001_2345_6000,
            prot: Protection::ReadWriteAtomic,
            cached: false,
            expected: "0x0000000501234561",
        },
        PteCase {
            name: "vid_ro_cached",
            aperture: Aperture::Video,
            phys: 0x0000_0000_7fdf_0000,
            prot: Protection::ReadOnly,
            cached: true,
            expected: "0x80000000007fdf05",
        },
        PteCase {
            name: "peer3_rw_cached",
            aperture: Aperture::Peer(3),
            phys: 0x0000_0000_8000_1000,
            prot: Protection::ReadWrite,
            cached: true,
            expected: "0x0000000260800011",
        },
        PteCase {
            name: "vid_rw_uncached",
            aperture: Aperture::Video,
            phys: 0x0000_0000_abcd_e000,
            prot: Protection::ReadWrite,
            cached: false,
            expected: "0x0000000100abcde1",
        },
        PteCase {
            name: "sys_coh_ro_cached",
            aperture: Aperture::SystemCoherent,
            phys: 0x0000_0002_0000_0000,
            prot: Protection::ReadOnly,
            cached: true,
            expected: "0x8000000402000005",
        },
        PteCase {
            name: "peer0_rw_atomic_uncached",
            aperture: Aperture::Peer(0),
            phys: 0x0000_0000_1000_0000,
            prot: Protection::ReadWriteAtomic,
            cached: false,
            expected: "0x0000000300100001",
        },
    ];
    for c in pte_cases {
        assert_eq!(
            make_pte(c.aperture, c.phys, c.prot, c.cached),
            parse_u64(c.expected),
            "pte {}",
            c.name
        );
    }

    // Special cases.
    assert_eq!(make_sked_reflected_pte(), parse_u64("0x00000ca000000001"));
    assert_eq!(unmapped_pte(PAGE_4K), parse_u64("0x0000000000000000"));
    assert_eq!(unmapped_pte(PAGE_64K), parse_u64("0x0000000000000002"));
    assert_eq!(unmapped_pte(PAGE_128K), parse_u64("0x0000000000000002"));
    assert_eq!(poisoned_pte(), parse_u64("0x800000011bad0007"));
}
