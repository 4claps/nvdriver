use super::*;

/// The class list stock 615.71.09 (open-kernel flavor) answered on the RTX 4090 (AD102) in the captures of
/// 2026-12-02 ([O], `nvidia-smi -q`, NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2).
#[rustfmt::skip]
const STOCK_RTX4090: [u32; 110] = [
    0x100, 0x101, 0x2, 0x80, 0x5, 0x78, 0x7e, 0x79, 0x76, 0x81,
    0x3e, 0x71, 0x0, 0x41, 0x1, 0x2080, 0xc639, 0xc638, 0xc640, 0xc637,
    0xf, 0x906f, 0x90cc, 0x83de, 0x90, 0xb1cc, 0xb2cc, 0xc763, 0x900e, 0x20,
    0x92, 0x90ce, 0xb1, 0x82, 0x83, 0xc2, 0x3f, 0x4, 0x2081, 0x2082,
    0x208f, 0x30f1, 0xdb, 0x402c, 0x9010, 0xa0bc, 0xa0bd, 0x50, 0x90cd, 0xf1,
    0xe0, 0xf8, 0xfb, 0xf9, 0xfe, 0x90d0, 0xda, 0xb0ce, 0xb0cd, 0xc574,
    0xc365, 0xc997, 0xc9c0, 0xc56f, 0xc7b5, 0xc561, 0x9067, 0x902d, 0x90f1, 0x844c,
    0x9072, 0x90e7, 0x90e6, 0x9074, 0x9096, 0xc076, 0xa06c, 0xa080, 0xa140, 0x8f,
    0xc369, 0x60, 0x40, 0x70, 0x73, 0x7d, 0x5080, 0x50a0, 0x503b, 0x503c,
    0xa081, 0xa084, 0xc372, 0xc67a, 0xc67b, 0xc67e, 0xc770, 0xc771, 0xc773, 0xc77d,
    0xc77f, 0xc9b0, 0xc9b7, 0xc9fa, 0xcb33, 0xde, 0xc46f, 0xc461, 0xc36f, 0xc361,
];

/// The engines GSP-RM 615 reported on that card (trial 615-2: static-info engine caps 0x30083e02 / 0x80044 =
/// NV2080 types 1, 9..13, 19, 28, 29, 34, 38, 51; FIFO device info: GR0 and COPY0..4).
struct Rtx4090;
impl Engines for Rtx4090 {
    fn in_fifo(&self, t: u32) -> bool {
        matches!(t, 1 | 9..=13)
    }
    fn in_caps(&self, t: u32) -> bool {
        let caps = [0x3008_3e02u32, 0x80044, 0];
        caps.get((t / 32) as usize)
            .is_some_and(|w| w >> (t % 32) & 1 != 0)
    }
}

#[test]
fn rtx4090_class_list_equals_stock() {
    let mut out = [0u32; CLASSLIST_MAX];
    let n = class_list(ad10x_db(2).unwrap(), &Rtx4090, &mut out).unwrap();
    assert_eq!(&out[..n], &STOCK_RTX4090[..]);
}

#[test]
fn removals_follow_the_engines() {
    // NVJPG goes with its caps bit; NVENC stays while one instance (NVENC1/2) is there; HDACODEC and
    // GRID_DISPLAYLESS never on a GSP client of this kind
    let mut out = [0u32; CLASSLIST_MAX];
    let n = class_list(ad10x_db(2).unwrap(), &Rtx4090, &mut out).unwrap();
    let list = &out[..n];
    assert!(!list.contains(&0xc9d1));
    assert!(list.contains(&0xc9b7));
    assert!(!list.contains(&0x90ec));
    assert!(!list.contains(&GRID_DISPLAYLESS));
    // no CE at all: the copy class goes
    struct NoCe;
    impl Engines for NoCe {
        fn in_fifo(&self, t: u32) -> bool {
            t == 1
        }
        fn in_caps(&self, _: u32) -> bool {
            false
        }
    }
    let n = class_list(ad10x_db(2).unwrap(), &NoCe, &mut out).unwrap();
    assert!(!out[..n].contains(&0xc7b5));
    assert!(!out[..n].contains(&0xc9b0));
}

#[test]
fn too_small_a_list_is_reported_with_the_count() {
    let mut out = [0u32; 10];
    assert_eq!(
        class_list(ad10x_db(2).unwrap(), &Rtx4090, &mut out),
        Err(110)
    );
}

#[test]
fn every_ad10x_chip_has_a_database() {
    for implementation in [2, 3, 4, 6, 7] {
        assert!(ad10x_db(implementation).is_some_and(|db| !db.is_empty()));
    }
    assert!(ad10x_db(5).is_none());
}

#[test]
fn exact_profile_lookup_preserves_all_current_databases() {
    for profile in crate::profile::PROFILES {
        for row in profile.class_db {
            assert_eq!(
                chip_db(profile.class_db, row.chip_id & 0x3f0, row.chip_id & 0xf),
                Some(row.classes)
            );
        }
        for (architecture, implementation) in [(0x1d0, 2), (0x190, 0x192), (0x192, 0), (0x400, 2)] {
            assert!(chip_db(profile.class_db, architecture, implementation).is_none());
        }
    }
}

#[test]
fn synthetic_future_chip_reuses_report_source_and_class_list_pipeline() {
    // Synthetic metadata only: no real chip ID, protocol or class support claimed.
    use crate::profile::ChipClasses;
    static CLASSES: [(u32, Eng); 3] = [
        (0xf001, Eng::Gpu),
        (0xf002, Eng::Reported(ReportedEngine::Caps(80))),
        (0xf003, Eng::Reported(ReportedEngine::Fifo(81))),
    ];
    let rows = [ChipClasses {
        name: "synthetic",
        chip_id: 0x3f1,
        classes: &CLASSES,
    }];
    let db = chip_db(&rows, 0x3f0, 1).unwrap();
    struct Evidence {
        caps: bool,
        fifo: bool,
    }
    impl Engines for Evidence {
        fn in_fifo(&self, t: u32) -> bool {
            t == 81 && self.fifo
        }
        fn in_caps(&self, t: u32) -> bool {
            t == 80 && self.caps
        }
    }
    for (caps, fifo, expected) in [
        (false, false, &[0xf001][..]),
        (true, false, &[0xf001, 0xf002][..]),
        (false, true, &[0xf001, 0xf003][..]),
        (true, true, &[0xf001, 0xf002, 0xf003][..]),
    ] {
        let mut out = [0; 3];
        let count = class_list(db, &Evidence { caps, fifo }, &mut out).unwrap();
        assert_eq!(&out[..count], expected);
    }
    assert!(chip_db(&rows, 0x3f0, 2).is_none());
    let duplicate = [
        ChipClasses {
            name: "a",
            chip_id: 0x3f1,
            classes: &CLASSES,
        },
        ChipClasses {
            name: "b",
            chip_id: 0x3f1,
            classes: &[],
        },
    ];
    assert!(chip_db(&duplicate, 0x3f0, 1).is_none());
}

#[test]
fn repeated_emitted_class_skips_redundant_engine_queries() {
    extern crate std;
    use core::cell::Cell;
    struct Counted<'a> {
        mask: u32,
        queries: &'a Cell<usize>,
    }
    impl Engines for Counted<'_> {
        fn in_fifo(&self, t: u32) -> bool {
            self.queries.set(self.queries.get() + 1);
            (self.mask.rotate_right(t % 32) & 1) != 0
        }
        fn in_caps(&self, t: u32) -> bool {
            self.in_fifo(t)
        }
    }
    // Exact old order, with the same production predicate.
    fn reference(
        db: &[(u32, Eng)],
        engines: &impl Engines,
        out: &mut [u32],
    ) -> Result<usize, usize> {
        let mut count = 0;
        let mut last = 0;
        for &(class, eng) in db {
            if class == GRID_DISPLAYLESS || !kept(eng, engines) || class == last {
                continue;
            }
            if count < out.len() {
                out[count] = class;
            }
            count += 1;
            last = class;
        }
        if count > out.len() {
            Err(count)
        } else {
            Ok(count)
        }
    }
    let old = Cell::new(0);
    let new = Cell::new(0);
    let mut cases = 0;
    for profile in crate::profile::PROFILES {
        for row in profile.class_db {
            for mask in [0, u32::MAX, 0x5555_5555, 0xaaaa_aaaa]
                .into_iter()
                .chain((0..32).map(|n| 1u32 << n))
            {
                for capacity in [0, 1, 10, CLASSLIST_MAX] {
                    let mut a = [u32::MAX; CLASSLIST_MAX];
                    let mut b = a;
                    assert_eq!(
                        reference(
                            row.classes,
                            &Counted {
                                mask,
                                queries: &old
                            },
                            &mut a[..capacity]
                        ),
                        class_list(
                            row.classes,
                            &Counted {
                                mask,
                                queries: &new
                            },
                            &mut b[..capacity]
                        )
                    );
                    assert_eq!(a, b);
                    cases += 1;
                }
            }
        }
    }
    assert!(new.get() < old.get());
    std::println!(
        "class-list cases={cases} old_queries={} new_queries={}",
        old.get(),
        new.get()
    );
    // The first absent instance must not suppress a later present instance.
    let db = [
        (0xf001, Eng::Reported(ReportedEngine::Fifo(3))),
        (0xf001, Eng::Reported(ReportedEngine::Fifo(4))),
        (0xf001, Eng::Reported(ReportedEngine::Fifo(5))),
    ];
    let queries = Cell::new(0);
    let mut out = [0; 1];
    assert_eq!(
        class_list(
            &db,
            &Counted {
                mask: 1 << 4,
                queries: &queries
            },
            &mut out
        ),
        Ok(1)
    );
    assert_eq!(out, [0xf001]);
    assert_eq!(queries.get(), 2);
}

#[test]
fn local_class_route_matches_previous_gate_for_all_boot42_tuples() {
    for profile in crate::profile::PROFILES {
        for arch in 0..64u32 {
            for implementation in 0..16u32 {
                let old = if arch == 0x19 {
                    profile
                        .class_db
                        .iter()
                        .find(|r| r.chip_id == 0x190 | implementation)
                        .map(|r| r.classes)
                } else {
                    None
                };
                assert_eq!(local_class_db(profile, arch << 4, implementation), old);
            }
        }
    }
}

/// The class list stock 580.178.04 answered on the RTX 4070 Laptop (AD106M, 10de:2860) [O]:
/// `captures/gfx580/ad106m-classlist-stock-580.json` record 49 (NV0080_CTRL_CMD_GPU_GET_CLASSLIST_V2, 121 classes;
/// checked against that file by `stock_580_fixture_is_the_committed_capture`).
#[rustfmt::skip]
const STOCK_580_AD106M: [u32; 121] = [
    0xf, 0x906f, 0x90cc, 0x93, 0x83de, 0x90, 0x100, 0x101, 0xb1cc, 0xb2cc,
    0x900e, 0x20, 0x92, 0x2, 0x80, 0x5, 0x78, 0x7e, 0x79, 0x90ce,
    0x76, 0xb1, 0x82, 0x83, 0x81, 0xc2, 0x3f, 0x3e, 0x71, 0x0,
    0x41, 0x1, 0x4, 0x2081, 0x2082, 0x2080, 0x208f, 0x30f1, 0xdb, 0x402c,
    0x9010, 0xa0bc, 0xa0bd, 0x50, 0x90cd, 0xc1, 0xe0, 0xfe, 0x90e8, 0xda,
    0xb297, 0x91, 0x83df, 0xc574, 0xc639, 0xc638, 0xc640, 0xc637, 0x90cf, 0xc763,
    0xf3, 0xf1, 0xf8, 0xfb, 0xf9, 0xc365, 0xc997, 0xc9c0, 0xc56f, 0xc7b5,
    0xc561, 0x9067, 0x902d, 0x90f1, 0x844c, 0x9072, 0x90e7, 0x90e6, 0x9074, 0x9096,
    0xc076, 0xa06c, 0xa080, 0xa140, 0xb6b9, 0xc369, 0x60, 0x72, 0x40, 0x70,
    0x73, 0x7d, 0x5080, 0x50a0, 0x503b, 0x503c, 0x95a1, 0xa081, 0xa082, 0xa084,
    0xc372, 0xc67a, 0xc67b, 0xc67e, 0xc770, 0xc771, 0xc773, 0xc77d, 0xc77f, 0xc9b0,
    0xc9b7, 0xc9fa, 0xcb33, 0xcbcb, 0xc572, 0xde, 0xc46f, 0xc461, 0xc36f, 0xc361,
    0x85b6,
];

/// The engines of that card [O]: stock GET_ENGINES_V2 in the same capture (record 182) lists NV2080 types GR0,
/// COPY0..3, NVDEC0, NVENC0, SW, SEC2, OFA0; FIFO knows GR0 and COPY0..3.
#[derive(Clone, Copy)]
struct Ad106m {
    caps: [u32; 3],
}
const AD106M: Ad106m = Ad106m {
    caps: [
        1 << 1 | 0xf << 9 | 1 << 0x13 | 1 << 0x1b,
        1 << (0x22 - 32) | 1 << (0x26 - 32) | 1 << (0x33 - 32),
        0,
    ],
};
impl Engines for Ad106m {
    fn in_fifo(&self, t: u32) -> bool {
        matches!(t, 1 | 9..=12)
    }
    fn in_caps(&self, t: u32) -> bool {
        self.caps
            .get((t / 32) as usize)
            .is_some_and(|w| w >> (t % 32) & 1 != 0)
    }
}

/// The 580 list of the AD106 database under `engines`: (classes, count).
fn list_580(engines: &impl Engines, gsp_has_pmu_class: bool) -> ([u32; CLASSLIST_MAX], usize) {
    let mut out = [0u32; CLASSLIST_MAX];
    let n = class_list_580_into(
        ad10x_db_580(6).unwrap(),
        engines,
        gsp_has_pmu_class,
        CLASSLIST_MAX,
        |i, c| out[i] = c,
    )
    .unwrap();
    (out, n)
}

#[test]
fn ad106m_580_class_list_equals_stock() {
    let (out, n) = list_580(&AD106M, true);
    assert_eq!(out[..n], STOCK_580_AD106M[..]);
}

#[test]
fn every_ad10x_chip_has_the_580_database() {
    for implementation in [2, 3, 4, 6, 7] {
        assert_eq!(ad10x_db_580(implementation), ad10x_db_580(6));
    }
    assert!(ad10x_db_580(5).is_none());
}

#[test]
fn removals_580_follow_the_engines() {
    let db = ad10x_db_580(6).unwrap();
    // ENG_INVALID rows are not in the database at all
    for class in [0xfc, 0xf2, 0xb0cc, 0x506f] {
        assert!(!db.iter().any(|&(c, _)| c == class), "{class:#x}");
    }
    let (out, n) = list_580(&AD106M, true);
    let list = &out[..n];
    // Gsp, OBJVMMU, HDACODEC (default branch / unsupported) and GRID_DISPLAYLESS go; NVJPG without its caps bit
    for class in [0xcbcc, 0xc310, 0xc58b, 0x90ec, GRID_DISPLAYLESS, 0xc9d1] {
        assert!(
            db.iter().any(|&(c, _)| c == class),
            "{class:#x} in the database"
        );
        assert!(!list.contains(&class), "{class:#x}");
    }
    // consecutive instances of one class are listed once
    assert_eq!(list.iter().filter(|&&c| c == 0xc7b5).count(), 1);
    // NVJPG stays with its caps bit (untested on silicon: no NVJPG on the captured AD106M)
    let mut jpeg = AD106M;
    jpeg.caps[1] |= 1 << (0x2b - 32);
    let (out, n) = list_580(&jpeg, true);
    assert!(out[..n].contains(&0xc9d1));
    // nothing but GR0: CE, NVDEC, NVENC, OFA and SEC2 go; KERNEL_DISPLAY, FIFO and GR0 stay. Modelled from the
    // `_nv030192rm` arms [A], not observed: no capture of an AD10x without these engines (e.g. SEC2 absent dropping
    // 0x95a1 / 0xb6b9)
    struct Gr0Only;
    impl Engines for Gr0Only {
        fn in_fifo(&self, t: u32) -> bool {
            t == 1
        }
        fn in_caps(&self, _: u32) -> bool {
            false
        }
    }
    let (out, n) = list_580(&Gr0Only, true);
    let list = &out[..n];
    for class in [0xc7b5, 0xc9b0, 0xc9b7, 0xc9fa, 0x95a1, 0xb6b9] {
        assert!(!list.contains(&class), "{class:#x}");
    }
    for class in [0xc997, 0xc77f, 0xc572, 0xc56f] {
        assert!(list.contains(&class), "{class:#x}");
    }
}

#[test]
fn metadata_does_not_grant_new_local_route_permission() {
    use crate::profile::ChipClasses;
    static OLD: [(u32, Eng); 1] = [(1, Eng::Gpu)];
    static FUTURE: [(u32, Eng); 2] = [(1, Eng::Gpu), (2, Eng::Reported(ReportedEngine::Caps(80)))];
    let databases = [
        ChipClasses {
            name: "existing",
            chip_id: 0x192,
            classes: &OLD,
        },
        ChipClasses {
            name: "same-family-unreviewed",
            chip_id: 0x195,
            classes: &FUTURE,
        },
        ChipClasses {
            name: "synthetic",
            chip_id: 0x3f1,
            classes: &FUTURE,
        },
    ];
    assert_eq!(
        admitted_class_db(&databases, LOCAL_CLASS_CHIPS, 0x190, 2),
        Some(&OLD[..])
    );
    assert_eq!(
        admitted_class_db(&databases, LOCAL_CLASS_CHIPS, 0x190, 5),
        None
    );
    assert_eq!(
        admitted_class_db(&databases, LOCAL_CLASS_CHIPS, 0x3f0, 1),
        None
    );
    // An explicitly reviewed synthetic route can reuse the same selector
    // and class-list implementation, without changing the old route.
    let routes = [0x192, 0x3f1];
    assert_eq!(
        admitted_class_db(&databases, &routes, 0x190, 2),
        Some(&OLD[..])
    );
    assert_eq!(
        admitted_class_db(&databases, &routes, 0x3f0, 1),
        Some(&FUTURE[..])
    );
    assert_eq!(admitted_class_db(&databases, &routes, 0x3f1, 0), None);
}

#[test]
fn pmu_class_is_last_only_when_gsp_rm_lists_it() {
    let (out, n) = list_580(&AD106M, true);
    let with = &out[..n];
    assert_eq!(with.last(), Some(&PMU_CLASS));
    assert_eq!(with.iter().filter(|&&c| c == PMU_CLASS).count(), 1);
    let (out, n) = list_580(&AD106M, false);
    let without = &out[..n];
    assert!(!without.contains(&PMU_CLASS));
    assert_eq!(without[..], with[..with.len() - 1]);
}

#[test]
fn too_small_a_580_list_is_reported_with_the_count() {
    // the v1 GET_CLASSLIST forms take the count (classList NULL) or a capped copy plus INVALID_PARAM_STRUCT
    let mut out = [0u32; 10];
    let r = class_list_580_into(ad10x_db_580(6).unwrap(), &AD106M, true, 10, |i, c| {
        out[i] = c
    });
    assert_eq!(r, Err(121));
    assert_eq!(out[..], STOCK_580_AD106M[..10]);
}

#[test]
fn stock_580_fixture_is_the_committed_capture() {
    // record 49 (the "49" key of `records`): cmd 0x800292, `pout` = numClasses, then classList[200], LE hex
    let json = include_str!("../../../../captures/gfx580/ad106m-classlist-stock-580.json");
    let rec = json
        .split_once("\"49\": {")
        .expect("capture has no record 49")
        .1;
    let rec = &rec[..rec.find('}').expect("record 49 unterminated")];
    assert!(
        rec.contains("\"cmd\": \"0x800292\""),
        "record 49 is not GET_CLASSLIST_V2"
    );
    assert!(rec.contains("\"rc\": 0,"), "record 49 failed");
    let hex = rec
        .split_once("\"pout\": \"")
        .expect("record 49 has no pout")
        .1;
    let hex = &hex[..hex.find('"').expect("pout unterminated")];
    assert_eq!(
        hex.len(),
        2 * (4 + 4 * CLASSLIST_MAX),
        "pout is not the 804-byte block"
    );
    let word = |i: usize| {
        let b = |j: usize| u32::from_str_radix(&hex[8 * i + 2 * j..8 * i + 2 * j + 2], 16).unwrap();
        b(0) | b(1) << 8 | b(2) << 16 | b(3) << 24
    };
    let n = word(0) as usize;
    assert_eq!(n, STOCK_580_AD106M.len());
    for (i, &class) in STOCK_580_AD106M.iter().enumerate() {
        assert_eq!(word(1 + i), class, "entry {i}");
    }
}

#[test]
fn pmu_row_is_the_only_row_of_its_class() {
    // `_nv013518rm` appends at the end only when no other database row has the PMU's class
    let db = ad10x_db_580(6).unwrap();
    let mut rows = db.iter().filter(|&&(c, e)| c == PMU_CLASS || e == Eng::Pmu);
    assert_eq!(rows.next(), Some(&(PMU_CLASS, Eng::Pmu)));
    assert_eq!(rows.next(), None);
}

#[test]
fn a_580_list_capped_at_its_length_or_one_short() {
    // 121 fits exactly; at 120 the re-added PMU class is the one cut, and the count is still reported
    for (cap, want) in [(121, Ok(121)), (120, Err(121))] {
        let mut out = [0u32; CLASSLIST_MAX];
        let r = class_list_580_into(ad10x_db_580(6).unwrap(), &AD106M, true, cap, |i, c| {
            out[i] = c
        });
        assert_eq!(r, want, "cap {cap}");
        assert_eq!(out[..cap], STOCK_580_AD106M[..cap], "cap {cap}");
        assert!(
            out[cap..].iter().all(|&c| c == 0),
            "cap {cap}: nothing written past the cap"
        );
    }
}

#[test]
fn boot_probe_fails_bring_up_only_when_the_transport_stopped() {
    let mut r = [0u8; 4 + 4 * CLASSLIST_MAX];
    r[..4].copy_from_slice(&2u32.to_le_bytes());
    r[4..8].copy_from_slice(&0xc56fu32.to_le_bytes());
    r[8..12].copy_from_slice(&PMU_CLASS.to_le_bytes());
    let listed = r;
    r[8..12].copy_from_slice(&0u32.to_le_bytes());
    // a stopped transport fails bring-up whatever the reply said
    for (st, reply) in [(0, Some(&listed[..])), (0, None), (0x40, None)] {
        assert_eq!(
            boot_class_list_probe(st, reply, false),
            Err(TransportStopped)
        );
    }
    // ordinary failures leave the PMU class unknown (GSP-RM's list), nonfatal
    assert_eq!(boot_class_list_probe(0, None, true), Ok(None));
    assert_eq!(
        boot_class_list_probe(0x1f, Some(&listed[..]), true),
        Ok(None)
    );
    assert_eq!(
        boot_class_list_probe(0, Some(&listed[..]), true),
        Ok(Some(true))
    );
    assert_eq!(
        boot_class_list_probe(0, Some(&r[..]), true),
        Ok(Some(false))
    );
    // an entry past numClasses does not count
    r[..4].copy_from_slice(&1u32.to_le_bytes());
    r[8..12].copy_from_slice(&PMU_CLASS.to_le_bytes());
    assert_eq!(
        boot_class_list_probe(0, Some(&r[..]), true),
        Ok(Some(false))
    );
}

#[test]
fn boot_transport_check_fails_only_when_the_transport_stopped() {
    assert_eq!(boot_transport_check(true), Ok(()));
    assert_eq!(boot_transport_check(false), Err(TransportStopped));
}

#[test]
fn sec2_is_exposed_only_where_the_580_database_has_a_sec2_class() {
    use super::ad10x_580_has_sec2;
    // the database holds both SEC2 classes of the stock list [O]; every AD10x implementation shares it
    let db = ad10x_db_580(6).unwrap();
    for class in [0xb6b9, 0x95a1] {
        assert!(db.contains(&(class, Eng::Sec2)), "{class:#x}");
        assert!(STOCK_580_AD106M.contains(&class), "{class:#x}");
    }
    for implementation in [2, 3, 4, 6, 7] {
        assert!(ad10x_580_has_sec2(implementation), "{implementation}");
    }
    // AD10x without a database (impl 5) and a non-AD10x implementation number: no SEC2 claim
    assert!(!ad10x_580_has_sec2(5));
    assert!(!ad10x_580_has_sec2(0));
}

#[test]
fn ad106m_caps_literal_matches_the_committed_engine_capture() {
    // record 182 of ad106m-engines-stock-580.json: GR0, COPY0..3, NVDEC0, NVENC0, SW, SEC2, OFA0
    let mut caps = [0u32; 3];
    for w in crate::gpu::gsp_split_turing::stock_ad106m_engines() {
        caps[(w / 32) as usize] |= 1 << (w % 32);
    }
    assert_eq!(caps, AD106M.caps);
}
