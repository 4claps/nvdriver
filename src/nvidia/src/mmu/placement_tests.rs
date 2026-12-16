extern crate std;
use super::*;
use crate::gpu::registers::RegisterIo;
use std::{collections::BTreeMap, format, string::String, vec::Vec};

#[test]
fn failed_internal_split_preserves_the_unprocessed_reservation() {
    let first = Region {
        base: 0,
        limit: 0x3fff,
        reserved_bytes: 0x1000,
        ..Region::default()
    };
    let second = Region {
        base: 0x4000,
        limit: 0x7fff,
        ..first
    };
    let mut table = RegionTable::<3>::from_regions(&[first, second]).unwrap();
    assert_eq!(split_internal_regions(&mut table), Err(Error::Capacity));
    assert_eq!(table.regions()[2], second);
    let after = table.regions().to_vec();
    assert_eq!(split_internal_regions(&mut table), Err(Error::Capacity));
    assert_eq!(table.regions(), after);

    let whole = Region {
        reserved_bytes: 0x4000,
        ..first
    };
    let mut table = RegionTable::<1>::from_regions(&[whole]).unwrap();
    split_internal_regions(&mut table).unwrap();
    assert_eq!(
        table.regions(),
        &[Region {
            internal_heap: true,
            ..whole
        }]
    );
}

struct Model {
    registers: BTreeMap<u32, u32>,
    trace: Vec<String>,
}
impl Model {
    fn new(values: &[(u32, u32)]) -> Self {
        Self {
            registers: values.iter().copied().collect(),
            trace: Vec::new(),
        }
    }
}
impl RegisterIo for Model {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let value = self.registers[&offset];
        self.trace.push(format!("R {offset:06x} 0x{value:x}"));
        Ok(value)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.registers.insert(offset, value);
        self.trace.push(format!("W {offset:06x} 0x{value:x}"));
        Ok(())
    }
}
impl fault_size::Services for Model {
    fn log(&mut self, _module: u32, _location: u32) -> Result<(), NvStatus> {
        Ok(())
    }
    fn nv046745(&mut self, _line: u32) -> Result<(), NvStatus> {
        Ok(())
    }
}

/// Register values of the traced V100 (target/trace/b3-bar0.txt): 0x12006c
/// line 37529, 0x100ce0 line 37530, 0x17e3f4 line 37583, 0x100a0c line
/// 37590, 0x100e34 line 37591, 0x100e48 line 37594, 0x2008 line 37597,
/// 0x104028 line 37598.
const V100: [(u32, u32); 8] = [
    (FRAMEBUFFER_RANGE, 0x20a),
    (ACCESS_COUNTER_ENTRIES, 0x1000),
    (0x10_0e34, 0x6000_2061),
    (0x10_0e48, 0x4000_1800),
    (FIFO_CHANNELS, 0x1000),
    (COPY_ENGINE_0_CAPABILITIES, 0x1ff),
    (LTC_GEOMETRY, 0x401c_0002),
    (LTC_COUNT, 0x10),
];

fn chain(
    registers: &[(u32, u32)],
    workaround: bool,
    attribute: u32,
    other: u64,
) -> Result<Placement, Error> {
    let mut model = Model::new(registers);
    let hidden_bytes = hidden_aperture_bytes(&mut model, HiddenConfig::GV100_FIRST_OPEN)?;
    first_open(Inputs {
        framebuffer_range: model.registers[&FRAMEBUFFER_RANGE],
        hidden_bytes,
        ltc_geometry: model.registers[&LTC_GEOMETRY],
        ltc_count: model.registers[&LTC_COUNT],
        workaround,
        attribute_bytes: attribute,
        other_heap_bytes: other,
    })
}

#[test]
fn traced_v100_registers_give_the_traced_placement() {
    let mut model = Model::new(&V100);
    let hidden = hidden_aperture_bytes(&mut model, HiddenConfig::GV100_FIRST_OPEN).unwrap();
    // 0x41000 + 0x30000 + 0x20000 + 4096 channels * 2 run queues * 0x4000.
    assert_eq!(hidden, 0x809_1000);
    assert_eq!(ce_fault_method_buffer_bytes(0x1ff), 0x4000);
    // Lines 37590 to 37598 of the transcript, in order.
    assert_eq!(
        model.trace,
        [
            "R 100a0c 0x1000",
            "R 100e34 0x60002061",
            "W 100e34 0x60002061",
            "R 100e34 0x60002061",
            "R 100e48 0x40001800",
            "W 100e48 0x40001800",
            "R 100e48 0x40001800",
            "R 002008 0x1000",
            "R 104028 0x1ff"
        ]
    );
    // Zero cross-object heap sizes: the kernel's lower bound of the region.
    let placement = chain(&V100, false, 0, 0).unwrap();
    assert_eq!(placement.usable, 0x8_0000_0000);
    assert_eq!(
        (placement.ranges.hidden_base, placement.ranges.hidden_limit),
        (0x200_0000, 0xa09_0fff)
    );
    assert_eq!(placement.layout.size, 0x5_7000);
    assert_eq!(
        (placement.reserved_base, placement.reserved_size),
        (0x7_fffa_0000, 0x6_0000)
    );
    assert_eq!(placement.bar1_instance_block(), 0x7_fffa_0000);
    assert_eq!(placement.bar2_instance_block(), 0x7_fffa_1000);
    assert_eq!(
        placement.comptag.unwrap().request,
        Request {
            size: 0x200_0000,
            alignment: 0x2_0000,
            small_pages: true
        }
    );
    assert_eq!(placement.comptag_store, Some(0x7_fdfa_0000));
    assert_eq!(placement.mmu_read_page, 0x7_fdf9_0000);
    assert_eq!(placement.mmu_write_page, 0x7_fdf8_0000);
    assert_eq!(placement.flush_page, 0x7_fdf7_f000);
    assert_eq!(placement.test_page, 0x7_fdf7_e000);
    assert_eq!(placement.later_wpr_sized_request, Ok(0x7_fde8_0000));
    assert_eq!(
        (placement.internal_base, placement.internal_end),
        (0x7_f99a_0000, 0x7_fffa_0000)
    );
    // The checked demand of bar2 agrees on these values.
    let demand =
        super::super::bar2::HiddenDemand::from_actual(0x4_0c20, 0x3_0000, &[0x2_0000], 0x800_0000)
            .unwrap();
    assert_eq!(demand.bytes(), hidden);
}

#[test]
fn a_request_that_leaves_a_gap_is_followed_by_one_that_fills_it() {
    // 24 LTCs: the store is aligned to 0x60000 and ends below the reserved base.
    let mut heap = InternalHeap::<4>::new(0x3_f29a_0000, 0x3_fffa_0000).unwrap();
    let store = heap
        .allocate(Request {
            size: 0x300_0000,
            alignment: 0x6_0000,
            small_pages: true,
        })
        .unwrap();
    assert_eq!(store.address, 0x3_fcf6_0000);
    let page = heap
        .allocate(Request {
            size: 0x10,
            alignment: 0x1_0000,
            small_pages: false,
        })
        .unwrap();
    assert_eq!(page.address, 0x3_fff9_0000);
    heap.release(page).unwrap();
    heap.release(store).unwrap();
    assert_eq!(heap.free_ranges(), [(0x3_f29a_0000, 0x3_fffa_0000)]);
    assert_eq!(heap.release(store), Err(Error::Foreign));
}

fn numbers(field: &str) -> Vec<u64> {
    field
        .split_whitespace()
        .map(|word| u64::from_str_radix(word, 16).unwrap())
        .collect()
}

fn region_row(region: &Region) -> [u64; 9] {
    [
        region.base,
        region.limit,
        region.reserved_bytes,
        u64::from(region.reserved),
        u64::from(region.performance),
        u64::from(region.compressed),
        u64::from(region.iso),
        u64::from(region.protected),
        u64::from(region.internal_heap),
    ]
}

fn parse_rows(words: &[&str]) -> Vec<[u64; 9]> {
    words
        .iter()
        .map(|word| {
            let fields: Vec<u64> = word
                .split(',')
                .map(|field| u64::from_str_radix(field, 16).unwrap())
                .collect();
            fields.try_into().unwrap()
        })
        .collect()
}

fn chain_registers(field: &str) -> Vec<(u32, u32)> {
    V100.iter()
        .zip(numbers(field))
        .map(|((offset, _), value)| (*offset, value as u32))
        .collect()
}

fn chain_words(placement: &Placement) -> Vec<u64> {
    let store = placement.comptag;
    std::vec![
        placement.usable,
        placement.megabytes,
        u64::from(placement.ltc_count),
        placement.ranges.hidden_base,
        placement.ranges.hidden_limit,
        placement.levels.directory_bytes / 0x1000,
        placement.levels.table_count,
        placement.layout.page_directory,
        placement.layout.page_tables,
        placement.layout.size,
        store.map_or(0, |store| u64::from(store.lines)),
        store.map_or(0, |store| store.request.size),
        store.map_or(0, |store| store.request.alignment),
        store.map_or(0, |store| u64::from(store.request.small_pages)),
        placement.reserved_base,
        placement.reserved_size,
        placement.usable_after,
        placement.internal_base,
        placement.internal_end,
    ]
}

#[test]
#[ignore = "requires the hash-pinned original memory placement oracle"]
fn compare_original_memory_placement() {
    let path =
        std::env::var_os("NV_RS_MEMORY_PLACEMENT_ORACLE").expect("generate the oracle first");
    let fixture = std::fs::read_to_string(path).unwrap();
    let mut counts: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    let mut requests = 0;
    for line in fixture.lines() {
        let fields: Vec<&str> = line.split(';').collect();
        let kind = fields[0];
        let entry = counts.entry(kind).or_default();
        entry.0 += 1;
        match kind {
            "chain" | "heap" | "heap-store" => {
                let registers = chain_registers(fields[1]);
                let workaround = fields[2] == "1";
                let sizes = numbers(fields[3]);
                let other = sizes[1] + sizes[2] + sizes[3] + sizes[4];
                let generic = kind != "chain";
                let result = fields[if generic { 5 } else { 4 }];
                let outputs = fields[if generic { 6 } else { 5 }];
                let rust = chain(&registers, workaround, sizes[0] as u32, other);
                if result != "ok" {
                    // The later request of the chain is the only stage whose
                    // failure leaves the placement itself valid.
                    assert!(
                        rust.is_err() || result.starts_with("fail:later"),
                        "{line}: {rust:x?}"
                    );
                    entry.1 += 1;
                    continue;
                }
                let placement = rust.unwrap_or_else(|error| panic!("{line}: {error:?}"));
                let expected: Vec<&str> = outputs.split_whitespace().collect();
                let mut common: Vec<u64> = expected[..19]
                    .iter()
                    .map(|word| u64::from_str_radix(word, 16).unwrap())
                    .collect();
                if placement.comptag.is_none() {
                    // Without a store the line count is not part of the result.
                    common[10] = 0;
                }
                assert_eq!(chain_words(&placement), common, "{line}");
                if !generic {
                    let named: Vec<u64> = expected[19..24]
                        .iter()
                        .map(|word| u64::from_str_radix(word, 16).unwrap())
                        .collect();
                    assert_eq!(
                        [
                            placement.comptag_store.unwrap_or(0),
                            placement.mmu_read_page,
                            placement.mmu_write_page,
                            placement.flush_page,
                            placement.test_page
                        ],
                        named[..],
                        "{line}"
                    );
                    match expected[24].strip_prefix('-') {
                        Some(_) => assert!(placement.later_wpr_sized_request.is_err(), "{line}"),
                        None => assert_eq!(
                            placement.later_wpr_sized_request,
                            Ok(u64::from_str_radix(expected[24], 16).unwrap()),
                            "{line}"
                        ),
                    }
                    continue;
                }
                // Generic requests against the same internal region.
                let mut heap = InternalHeap::<FREE_RANGES>::new(
                    placement.internal_base,
                    placement.internal_end,
                )
                .unwrap();
                if kind == "heap-store" {
                    let store = heap.allocate(placement.comptag.unwrap().request).unwrap();
                    assert_eq!(
                        store.address,
                        u64::from_str_radix(expected[19], 16).unwrap(),
                        "{line}"
                    );
                }
                let mut held: Vec<Option<Allocation>> = Vec::new();
                for (operation, outcome) in fields[4]
                    .split_whitespace()
                    .zip(fields[7].split_whitespace())
                {
                    let words: Vec<u64> = operation[2..]
                        .split(':')
                        .map(|word| u64::from_str_radix(word, 16).unwrap())
                        .collect();
                    if operation.starts_with('a') {
                        requests += 1;
                        let granted = heap.allocate(Request {
                            size: words[0],
                            alignment: words[1],
                            small_pages: words[3] != 0,
                        });
                        match outcome.strip_prefix('x') {
                            Some(status) => {
                                let status = u32::from_str_radix(status, 16).unwrap();
                                match granted {
                                    Err(Error::Status(code)) => assert_eq!(code, status, "{line}"),
                                    Err(Error::NoSpace) => assert_eq!(status, 0x51, "{line}"),
                                    other => panic!("{line}: {operation} {other:x?}"),
                                }
                                held.push(None);
                            }
                            None => {
                                let granted = granted.unwrap_or_else(|error| {
                                    panic!("{line}: {operation} {error:?}")
                                });
                                assert_eq!(
                                    granted.address,
                                    u64::from_str_radix(outcome, 16).unwrap(),
                                    "{line}: {operation}"
                                );
                                held.push(Some(granted));
                            }
                        }
                    } else if outcome == "f" {
                        heap.release(held[words[0] as usize].take().unwrap())
                            .unwrap();
                    } else {
                        assert_eq!(outcome, "n");
                        assert!(held.get(words[0] as usize).is_none_or(Option::is_none));
                    }
                }
            }
            "direct" => {
                // The requests after the BAR2 test page, each made by its
                // original requester.
                let registers = chain_registers(fields[1]);
                let placement = chain(&registers, false, 0, 0).unwrap();
                let outputs = numbers(fields[6]);
                assert_eq!(chain_words(&placement), outputs[..19], "{line}");
                let parameters = numbers(fields[4]);
                let [wpr, pmu, chip, count, bytes_each, image_bytes] = parameters[..] else {
                    panic!("malformed direct row");
                };
                let mut heap = InternalHeap::<FREE_RANGES>::new(
                    placement.internal_base,
                    placement.internal_end,
                )
                .unwrap();
                let store = heap.allocate(placement.comptag.unwrap().request).unwrap();
                assert_eq!(store.address, outputs[19], "{line}");
                first_open_requests(&mut heap).unwrap();
                let placed = init_locked(
                    &mut heap,
                    InitLockedRequests {
                        wpr: (wpr != 0).then_some(WPR_REQUEST_GV100),
                        wpr_shadow: true,
                        pmu_instance_block: pmu != 0,
                        pmu_surface_bytes: (chip != 0).then(|| {
                            crate::gpu::pmu_surface_size::super_surface(chip as u16, || {
                                panic!("no row uses a chip word that asks")
                            })
                            .bytes
                        }),
                    },
                )
                .unwrap_or_else(|error| panic!("{line}: {error:?}"));
                let mut rust: Vec<u64> = [
                    placed.wpr_primary,
                    placed.wpr_shadow,
                    placed.pmu_instance_block,
                    placed.pmu_surface,
                ]
                .iter()
                .flatten()
                .map(|granted| granted.address)
                .collect();
                let mut buffers = std::vec![[0; RUNLIST_BUFFERS]; count as usize / 2];
                fifo_init(
                    &mut heap,
                    InitRequests {
                        wpr: None,
                        wpr_shadow: false,
                        pmu_surface_bytes: None,
                        channels: (bytes_each / 0x20) as u32,
                    },
                    &mut buffers,
                )
                .unwrap();
                rust.extend(buffers.iter().flatten());
                let before = heap;
                let load = HsLoad::allocate(&mut heap, image_bytes as u32)
                    .unwrap_or_else(|error| panic!("{line}: {error:?}"));
                rust.push(load.image.address);
                rust.push(load.instance_block.address);
                rust.extend(load.levels.iter().map(|level| level.address));
                assert_eq!(rust, numbers(fields[7]), "{line}");
                // The original grants the image its address again once the
                // seven are released.
                load.release(&mut heap).unwrap();
                // Entries above the count are not part of the list.
                assert_eq!(heap.free_ranges(), before.free_ranges(), "{line}");
                requests += rust.len();
            }
            "hidden" => {
                let input = numbers(fields[1]);
                let output = numbers(fields[3]);
                let registers = [
                    (ACCESS_COUNTER_ENTRIES, input[7] as u32),
                    (0x10_0e34, input[8] as u32),
                    (0x10_0e48, input[9] as u32),
                    (FIFO_CHANNELS, input[10] as u32),
                    (COPY_ENGINE_0_CAPABILITIES, input[11] as u32),
                ];
                let config = HiddenConfig {
                    kernel_gmmu: input[4] != 0,
                    access_counter_buffers: (input[3] != 0xff).then_some(input[3] as u32),
                    channel_override: (input[5] != u64::MAX).then_some(input[5] as u32),
                    copy_engine: input[6] != 0,
                    ..HiddenConfig::GV100_FIRST_OPEN
                };
                let size = hidden_aperture_bytes(&mut Model::new(&registers), config);
                if fields[2] != "ok" {
                    assert_eq!(size, Err(Error::Asserted(0x2b)), "{line}");
                    entry.1 += 1;
                    continue;
                }
                assert_eq!(size, Ok(output[0] as u32), "{line}");
                let ranges = hidden_range(
                    Bar2Ranges {
                        visible_limit: input[0],
                        hidden_base: input[1],
                        hidden_limit: input[2],
                    },
                    || hidden_aperture_bytes(&mut Model::new(&registers), config),
                )
                .unwrap();
                assert_eq!(
                    (ranges.hidden_base, ranges.hidden_limit),
                    (output[1], output[2]),
                    "{line}"
                );
            }
            "base" => {
                let words: Vec<&str> = fields[1].split_whitespace().collect();
                let input = numbers(&words[..6].join(" "));
                let rows = parse_rows(&words[6..]);
                let regions: Vec<Region> = rows
                    .iter()
                    .map(|row| Region {
                        base: row[0],
                        limit: row[1],
                        reserved_bytes: row[2],
                        reserved: row[3] != 0,
                        performance: row[4] as u32,
                        compressed: row[5] != 0,
                        iso: row[6] != 0,
                        protected: row[7] != 0,
                        internal_heap: row[8] != 0,
                        lost_on_suspend: false,
                    })
                    .collect();
                let mut table = RegionTable::<MAX_REGIONS>::from_regions(&regions).unwrap();
                let mut usable = input[1];
                let rust = init_reserved(
                    &mut table,
                    &mut usable,
                    BaseInputs {
                        megabytes: input[0],
                        reserved_bytes: input[2],
                        extra_bytes: input[3],
                        at_bottom: input[4] != 0,
                        confidential: input[5] != 0,
                    },
                );
                if fields[2] != "ok" {
                    assert!(rust.is_err(), "{line}: {rust:x?}");
                    entry.1 += 1;
                    continue;
                }
                let base = rust.unwrap_or_else(|error| panic!("{line}: {error:?}"));
                let output: Vec<&str> = fields[3].split_whitespace().collect();
                let head = numbers(&output[..5].join(" "));
                // Instance block offsets 0 and 0x1000 as _nv044065rm leaves them.
                assert_eq!(
                    [base.base, base.size, usable, base.base, base.base + 0x1000],
                    head[..],
                    "{line}"
                );
                let after: Vec<[u64; 9]> = table.regions().iter().map(region_row).collect();
                assert_eq!(after, parse_rows(&output[5..]), "{line}");
            }
            "comptag" => {
                let input = numbers(fields[1]);
                let rust = comptag_geometry(input[0] as u32)
                    .and_then(|geometry| comptag_store(geometry, input[1] as u32, input[2]));
                if fields[2] != "ok" {
                    assert!(rust.is_err(), "{line}: {rust:x?}");
                    entry.1 += 1;
                    continue;
                }
                let output = numbers(fields[3]);
                match rust {
                    Ok(Some(store)) => assert_eq!(
                        [
                            u64::from(store.lines),
                            store.request.size,
                            store.request.alignment,
                            u64::from(store.request.small_pages)
                        ],
                        output[..],
                        "{line}"
                    ),
                    Ok(None) => assert_eq!(output[1..], [0, 0, 0], "{line}"),
                    Err(error) => panic!("{line}: {error:?}"),
                }
            }
            other => panic!("unknown kind {other}"),
        }
    }
    std::println!("cases by kind (total, refused): {counts:?}; generic requests {requests}");
    let total: usize = counts.values().map(|count| count.0).sum();
    // 10,065 first-open cases, 281 OBJFIFO InitLocked request sequences and
    // 1,081 sequences of the direct ACR path.
    assert_eq!(total, 11427);
}

#[test]
fn traced_v100_runlist_buffers_follow_the_wpr_and_the_pmu_surface() {
    let placement = chain(&V100, false, 0, 0).unwrap();
    let mut heap = placement.heap_after_test().unwrap();
    let mut buffers = [[0; RUNLIST_BUFFERS]; 13];
    // The replayed heap is the one `first_open` ended with.
    let mut same = heap;
    assert_eq!(
        same.allocate(WPR_REQUEST_GV100)
            .map(|granted| granted.address),
        placement.later_wpr_sized_request
    );
    assert_eq!(
        heap.free_ranges().last(),
        Some(&(placement.internal_base, 0x7_fdf7_f000))
    );
    let placed = fifo_init(
        &mut heap,
        InitRequests {
            wpr: Some(WPR_REQUEST_GV100),
            wpr_shadow: true,
            // Transcript line 147444: W 10a1c4 = 0x20207a00.
            pmu_surface_bytes: Some(0x20_7a00),
            // Transcript line 138793: R 2008 = 0x1000.
            channels: 0x1000,
        },
        &mut buffers,
    )
    .unwrap();
    assert_eq!(placed.wpr_primary, Some(0x7_fde8_0000));
    assert_eq!(placed.wpr_shadow, Some(0x7_fdda_0000));
    assert_eq!(placed.pmu_surface, Some(0x7_fdb9_8000));
    // The 0x2270 values of transcript lines 140727-140870 are the first
    // buffer of each pair, in pages.
    for (index, pair) in buffers.iter().enumerate() {
        assert_eq!(pair[0], 0x7_fdb7_0000 - 0x4_0000 * index as u64);
        assert_eq!(pair[1], pair[0] - 0x2_0000);
    }
    // The gap the instance blocks of the later channels fill (0x7fdb96000
    // and 0x7fdb90000 in the transcript).
    assert!(heap.free_ranges().contains(&(0x7_fdb9_0000, 0x7_fdb9_8000)));
}

#[test]
fn runlist_buffers_alone_take_the_top_of_the_heap() {
    // The direct bring-up path makes no WPR or PMU request before them.
    let placement = chain(&V100, false, 0, 0).unwrap();
    let mut heap = placement.heap_after_test().unwrap();
    let mut buffers = [[0; RUNLIST_BUFFERS]; 13];
    let placed = fifo_init(
        &mut heap,
        InitRequests {
            wpr: None,
            wpr_shadow: false,
            pmu_surface_bytes: None,
            channels: 0x1000,
        },
        &mut buffers,
    )
    .unwrap();
    assert_eq!(placed.wpr_primary, None);
    assert_eq!(buffers[0], [0x7_fdf5_0000, 0x7_fdf3_0000]);
    assert_eq!(buffers[12], [0x7_fdc5_0000, 0x7_fdc3_0000]);
}

/// The traced V100 after `init_locked` and the 26 runlist buffers.
fn traced_heap_before_the_hs_load() -> (InternalHeap<4>, InitLockedPlacement) {
    let placement = chain(&V100, false, 0, 0).unwrap();
    let mut heap = placement.heap_after_test().unwrap();
    let surface = crate::gpu::pmu_surface_size::super_surface(
        crate::gpu::pmu_surface_size::GV100_CHIP_WORD,
        || unreachable!(),
    );
    let placed = init_locked(
        &mut heap,
        InitLockedRequests {
            wpr: Some(WPR_REQUEST_GV100),
            wpr_shadow: true,
            pmu_instance_block: true,
            pmu_surface_bytes: Some(surface.bytes),
        },
    )
    .unwrap();
    let mut buffers = [[0; RUNLIST_BUFFERS]; 13];
    fifo_init(
        &mut heap,
        InitRequests {
            wpr: None,
            wpr_shadow: false,
            pmu_surface_bytes: None,
            channels: 0x1000,
        },
        &mut buffers,
    )
    .unwrap();
    assert_eq!(buffers[0], [0x7_fdb7_0000, 0x7_fdb5_0000]);
    assert_eq!(buffers[12], [0x7_fd87_0000, 0x7_fd85_0000]);
    (heap, placed)
}

#[test]
fn traced_v100_direct_acr_requests_land_at_the_traced_addresses() {
    let (mut heap, placed) = traced_heap_before_the_hs_load();
    let address = |granted: Option<Allocation>| granted.unwrap().address;
    assert_eq!(address(placed.wpr_primary), 0x7_fde8_0000);
    assert_eq!(address(placed.wpr_shadow), 0x7_fdda_0000);
    // Transcript line 147346: W 10a480 = 0x407fdf7e. The page the BAR2 test
    // released is the PMU instance block from PMU InitLocked on.
    assert_eq!(address(placed.pmu_instance_block), 0x7_fdf7_e000);
    assert_eq!(
        address(placed.pmu_instance_block),
        chain(&V100, false, 0, 0).unwrap().test_page
    );
    assert_eq!(address(placed.pmu_surface), 0x7_fdb9_8000);
    assert_eq!(placed.pmu_surface.unwrap().bytes, 0x20_8000);
    let before = heap;
    assert_eq!(
        before.free_ranges(),
        [
            (0x7_f99a_0000, 0x7_fd85_0000),
            (0x7_fdb9_0000, 0x7_fdb9_8000),
            (0x7_fdf6_0000, 0x7_fdf7_e000)
        ]
    );
    // Transcript lines 141133-141146: image 0x7fdf79000..0x7fdf7dfff,
    // instance block 0x87054 = 0x407fdf78, root 0x100cb8 = 0x7fdf770.
    let load = HsLoad::allocate(&mut heap, 0x4700).unwrap();
    assert_eq!(
        load.image,
        Allocation {
            address: 0x7_fdf7_9000,
            bytes: 0x5000
        }
    );
    assert_eq!(load.instance_block.address, 0x7_fdf7_8000);
    assert_eq!(load.levels[0].address, 0x7_fdf7_7000);
    assert_eq!(
        load.levels.map(|level| level.address)[1..],
        [0x7_fdf7_6000, 0x7_fdf7_5000, 0x7_fdf7_4000, 0x7_fdf7_3000]
    );
    assert_eq!(
        heap.free_ranges().last(),
        Some(&(0x7_fdf6_0000, 0x7_fdf7_3000))
    );
    load.release(&mut heap).unwrap();
    assert_eq!(heap.free_ranges(), before.free_ranges());
    // Released twice, nothing is taken for free.
    assert_eq!(load.release(&mut heap), Err(Error::Foreign));
}

#[test]
fn request_shapes_of_the_direct_acr_path() {
    assert_eq!(shape(hs_image_request(0x4700)), Ok((0x5000, 0x1000)));
    assert_eq!(shape(hs_image_request(0x4701)), Ok((0x5000, 0x1000)));
    // From 32 KiB up the image gets 64 KiB pages.
    assert_eq!(shape(hs_image_request(0x7f01)), Ok((0x1_0000, 0x1_0000)));
    assert_eq!(shape(hs_image_request(0)), Err(Error::Status(0x1f)));
    assert_eq!(shape(PMU_INSTANCE_BLOCK_REQUEST), Ok((0x1000, 0x1000)));
    assert_eq!(shape(FALCON_INSTANCE_BLOCK_REQUEST), Ok((0x1000, 0x1000)));
    assert_eq!(shape(PAGE_LEVEL_REQUEST), Ok((0x1000, 0x1000)));
    // 4 KiB pages keep the super surface from a 2 MiB alignment.
    assert_eq!(
        shape(pmu_surface_request(0x20_7a00)),
        Ok((0x20_8000, 0x1000))
    );
}

#[test]
fn a_failed_hs_load_leaves_the_heap_as_it_was() {
    // Room for the image, the instance block and three levels only.
    for bytes in [0x4000, 0x5000, 0x6000, 0x9000, 0xa000] {
        let mut heap = InternalHeap::<4>::new(0x10_0000, 0x10_0000 + bytes).unwrap();
        let before = heap;
        assert_eq!(HsLoad::allocate(&mut heap, 0x4700), Err(Error::NoSpace));
        assert_eq!(heap.free_ranges(), before.free_ranges());
    }
    let mut heap = InternalHeap::<4>::new(0x10_0000, 0x10_b000).unwrap();
    let load = HsLoad::allocate(&mut heap, 0x4700).unwrap();
    assert_eq!(load.levels[4].address, 0x10_0000);
    assert!(heap.free_ranges().is_empty());
    load.release(&mut heap).unwrap();
    assert_eq!(heap.free_ranges(), [(0x10_0000, 0x10_b000)]);
}

fn v100_first_open_inputs() -> Inputs {
    let mut model = Model::new(&V100);
    let hidden_bytes = hidden_aperture_bytes(&mut model, HiddenConfig::GV100_FIRST_OPEN).unwrap();
    Inputs {
        framebuffer_range: model.registers[&FRAMEBUFFER_RANGE],
        hidden_bytes,
        ltc_geometry: model.registers[&LTC_GEOMETRY],
        ltc_count: model.registers[&LTC_COUNT],
        workaround: false,
        attribute_bytes: 0,
        other_heap_bytes: 0,
    }
}

#[test]
fn quadro_gv100_display_placement_and_bar2_plan() {
    let inputs = v100_first_open_inputs();

    // Headless path is unchanged.
    let headless = first_open(inputs).unwrap();
    assert_eq!(
        first_open_with_display(inputs, None, None).unwrap(),
        headless
    );
    assert_eq!(headless.layout.bar1_instance, 0);
    assert_eq!(headless.bar1_instance_block(), headless.reserved_base);

    // Quadro GV100 32 GiB with NvDisplay v03_00 enabled and inactive VGA workspace (bit 3 == 0).
    let disp = first_open_with_display(inputs, Some(DisplayReservation::GV100), Some(0)).unwrap();
    assert_eq!(disp.usable, 0x8_0000_0000);
    assert_eq!(disp.layout.bar1_instance, 0x1_0000);
    assert_eq!(disp.layout.bar2_instance, 0x1_1000);
    assert_eq!(disp.bar1_instance_block(), disp.reserved_base + 0x1_0000);
    assert_eq!(disp.bar2_instance_block(), disp.reserved_base + 0x1_1000);
    // Display instance memory (64 KiB) grows reserved_size by 64 KiB over headless.
    assert_eq!(disp.reserved_size, headless.reserved_size + 0x1_0000);
    assert_eq!(disp.reserved_base, 0x8_0000_0000 - disp.reserved_size);
    // ISO heap adds up((4 << 19) + 0x4_0000, 0x1_0000) = 0x24_0000 (2.25 MiB).
    let headless_internal = headless.internal_end - headless.internal_base;
    let disp_internal = disp.internal_end - disp.internal_base;
    assert_eq!(disp_internal - headless_internal, 0x24_0000);
    // BAR2 plan anchored at bar1_instance_block() fits cleanly above DisplayInstanceMemory
    // and inside the reserved region without overlapping display instance memory.
    let plan = bar2_setup::Plan::new(bar2_setup::Inputs {
        visible_limit: disp.ranges.visible_limit,
        hidden_base: disp.ranges.hidden_base,
        hidden_limit: disp.ranges.hidden_limit,
        rm_aperture_limit: DEFAULT_RM_APERTURE_LIMIT,
        reserved_base: disp.bar1_instance_block(),
        default_window: (disp.megabytes << 20) - 0x10_0000,
        flush_page: disp.flush_page,
        verify_page: disp.test_page,
    })
    .unwrap();
    assert_eq!(plan.bar1_instance_block(), disp.bar1_instance_block());
    assert_eq!(plan.instance_block(), disp.bar2_instance_block());
    assert!(plan.bar1_instance_block() >= disp.reserved_base + 0x1_0000);
    assert!(
        plan.page_tables() + disp.levels.tables_bytes <= disp.reserved_base + disp.reserved_size
    );

    // Active VGA workspace at top - 256 KiB (`0x7_fffc_0000` -> reg = (0x7_fffc << 8) | 0x8).
    let vga_256k = (0x0007_fffcu32 << 8) | 0x8;
    assert_eq!(vga_workspace_extra_bytes(32 * 1024, vga_256k), 0x4_0000);
    let with_vga =
        first_open_with_display(inputs, Some(DisplayReservation::GV100), Some(vga_256k)).unwrap();
    assert_eq!(with_vga.reserved_size, disp.reserved_size + 0x4_0000);
    assert_eq!(
        with_vga.reserved_base,
        0x8_0000_0000 - with_vga.reserved_size
    );

    // `_nv044084rm` edge cases: invalid bit 3, PRI error word, > 0xfffff clamped to 0x1_0000.
    assert_eq!(vga_workspace_extra_bytes(32 * 1024, 0x07ff_fc00), 0);
    assert_eq!(vga_workspace_extra_bytes(32 * 1024, 0xbadf_1238), 0);
    // Top - 1 MiB (`0x7_fff0_0000`) -> diff = 0x10_0000 > 0xf_ffff -> clamped to 0x1_0000.
    let vga_1m = (0x0007_fff0u32 << 8) | 0x8;
    assert_eq!(vga_workspace_extra_bytes(32 * 1024, vga_1m), 0x1_0000);
    // Out-of-range base above top of VRAM wraps > 0xf_ffff -> clamped to 0x1_0000.
    let vga_oob = (0x0009_0000u32 << 8) | 0x8;
    assert_eq!(vga_workspace_extra_bytes(32 * 1024, vga_oob), 0x1_0000);
}

#[test]
fn verify_vga_display_class_fails_closed_before_engine_transition() {
    // Headless 3D controller (Tesla V100 `0x030200`): never reads DISPLAY_FUSE.
    let v100 = verify_vga_display_class(Ok(0x0302_00a1), || {
        panic!("3D controller must not query DISPLAY_FUSE")
    })
    .unwrap();
    assert_eq!(v100.pci_class, 0x0302_00a1);
    assert_eq!(v100.vga_display_present, None);
    assert_eq!(v100.mc_gpu_1f70_190a(), None);

    // VGA-class Quadro GV100 (`0x030000`) with unfused display (`bit 0 == 0`): preserves PDISP.
    let quadro = verify_vga_display_class(Ok(0x0300_00a1), || Ok(0)).unwrap();
    assert_eq!(quadro.pci_class, 0x0300_00a1);
    assert_eq!(quadro.vga_display_present, Some(true));
    assert_eq!(quadro.mc_gpu_1f70_190a(), Some(false));

    // VGA-class board with display fused off (`bit 0 == 1`): headless placement, PDISP off.
    let fused = verify_vga_display_class(Ok(0x0300_00a1), || Ok(1)).unwrap();
    assert_eq!(fused.vga_display_present, Some(false));
    assert_eq!(fused.mc_gpu_1f70_190a(), None);

    // Unreadable / PRI-error / bus-error PCI class or DISPLAY_FUSE must fail closed
    // instead of silently treating a VGA board as display-absent, and report the
    // exact offending register offset.
    assert_eq!(
        verify_vga_display_class(Err(-5), || Ok(0)),
        Err(DisplayVerifyError::Io {
            errno: -5,
            register: PCI_CLASS_REGISTER,
        })
    );
    assert_eq!(
        verify_vga_display_class(Ok(0xbad0_0001), || Ok(0)),
        Err(DisplayVerifyError::BadRegisterWord(PCI_CLASS_REGISTER))
    );
    assert_eq!(
        verify_vga_display_class(Ok(u32::MAX), || Ok(0)),
        Err(DisplayVerifyError::BadRegisterWord(PCI_CLASS_REGISTER))
    );
    assert_eq!(
        verify_vga_display_class(Ok(0x0300_00a1), || Err(-5)),
        Err(DisplayVerifyError::Io {
            errno: -5,
            register: DISPLAY_FUSE,
        })
    );
    assert_eq!(
        verify_vga_display_class(Ok(0x0300_00a1), || Ok(0xbadf_0100)),
        Err(DisplayVerifyError::BadRegisterWord(DISPLAY_FUSE))
    );
    assert_eq!(
        verify_vga_display_class(Ok(0x0300_00a1), || Ok(u32::MAX)),
        Err(DisplayVerifyError::BadRegisterWord(DISPLAY_FUSE))
    );
    assert_eq!(
        DisplayVerifyError::BadRegisterWord(DISPLAY_FUSE).errno(),
        -95
    );
}

#[test]
fn display_instance_memory_tracks_reservation_independently_of_workaround_prefix() {
    let base_inputs = v100_first_open_inputs();
    let headless = first_open(base_inputs).unwrap();
    assert_eq!(headless.display_instance_memory(), None);

    let mut wa_inputs = base_inputs;
    wa_inputs.workaround = true;
    let headless_wa = first_open(wa_inputs).unwrap();
    assert_eq!(headless_wa.layout.bar1_instance, BIG_PAGE);
    assert_eq!(headless_wa.display_instance_memory(), None);

    let disp_no_wa =
        first_open_with_display(base_inputs, Some(DisplayReservation::GV100), None).unwrap();
    assert_eq!(
        disp_no_wa.display_instance_memory(),
        Some(disp_no_wa.reserved_base)
    );
    assert_eq!(
        disp_no_wa.bar1_instance_block(),
        disp_no_wa.reserved_base + BIG_PAGE
    );

    let disp_with_wa =
        first_open_with_display(wa_inputs, Some(DisplayReservation::GV100), None).unwrap();
    assert_eq!(
        disp_with_wa.display_instance_memory(),
        Some(disp_with_wa.reserved_base + BIG_PAGE)
    );
    assert_eq!(
        disp_with_wa.bar1_instance_block(),
        disp_with_wa.reserved_base + 2 * BIG_PAGE
    );
}
