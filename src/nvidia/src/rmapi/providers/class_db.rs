//! The GPU's class database and the engine removals of the first open.
//!
//! Original (580.178.04), all executed by `tools/check_rmapi_binary.py` on the GPU object
//! its own attach built (case `gpu-slice3b`):
//!
//! * `gpuBuildClassDB` `_nv030181rm` copies the class descriptor list (GPU+0xd90) into the
//!   database (GPU+0xdc8, count GPU+0xdd8), leaving out class 0xffffffff and the engine
//!   descriptor 0xb33b1500.
//! * `gpuStatePreInit` `_nv031220rm` starts with the missing-engine sweep: every engine of
//!   the init list that is not constructed, or whose presence check fails, is destroyed and
//!   passed to `gpuDeleteEngineOnPreInit` `_nv030262rm`, which deletes the database records
//!   of that engine descriptor (`_nv030260rm` -> `_nv013519rm`). On the traced V100 the
//!   sweep removes KernelNvlink (0xce681800), OBJDISP (0xd1755e00), KernelDisplay
//!   (0x55952e00) and OBJHDA (0xd3bfb400), in that order; only KernelDisplay owns records.
//! * The presence check of the two display engines (`_nv030195rm`, GPU+0x128) is the fuse
//!   query 0xff00003b of OBJFUSE (`_nv028946rm` -> `_nv029006rm`: fuse word 0xc04, shift 0,
//!   mask 1; present when the field is 0), read through `_nv029045rm` after the Jtag
//!   function `_nv039060rm` (register 0x1373a0).
//! * `gpuGetClassList` `_nv030463rm` lists the database, skipping a class equal to the one
//!   listed before it.
//!
//! * The copy-engine class update of KernelCE StateLoad (`_nv019120rm`, mirrored by
//!   `_nv039842rm`) deletes the records of each stubbed logical copy engine
//!   (`Stage::Loaded`, mask from `providers::kernel_ce`). On a V100 this removes no class
//!   from the list (0xc3b5 stays through the other engines) but it changes the engine table.
//!
//! Not modelled: the registry key `SuppressClassList` (absent).
use super::class_db_gp100::DESCRIPTORS as GP100_DESCRIPTORS;
use super::class_db_gv100::DESCRIPTORS;
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// Engine descriptor the database builder leaves out (`ENG_INVALID`).
pub const ENGINE_INVALID: u32 = 0xb33b_1500;
pub const ENGINE_KERNEL_DISPLAY: u32 = 0x5595_2e00;
/// Engine descriptor of copy engine 0 (`ENG_CE(0)`); the instance is the low byte.
pub const ENGINE_COPY: u32 = 0x793c_eb00;
/// Register the Jtag function `_nv039060rm` reads before every fuse word.
pub const JTAG_REGISTER: u32 = 0x13_73a0;
/// Fuse word of id 0xff00003b: fuse block 0x21000 + 0xc04.
pub const DISPLAY_FUSE_REGISTER: u32 = 0x2_1c04;
/// The registers this producer needs from the hardware, in the original's read order.
pub const REGISTERS: [u32; 2] = [JTAG_REGISTER, DISPLAY_FUSE_REGISTER];
/// `NV0080_CTRL_GPU_CLASSLIST_MAX_SIZE`: the capacity the handler `_nv022202rm` declares.
pub const CLASS_LIST_CAPACITY: u32 = 200;

/// What the attach-time fuse query of the display engines read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayFuse {
    /// BAR0 0x1373a0. Bit 3 clear makes `_nv029045rm` log an assertion; the fuse word is
    /// read and used all the same.
    pub jtag: u32,
    /// BAR0 0x21c04.
    pub fuse: u32,
}

impl DisplayFuse {
    /// `_nv028946rm`: the display engines are present when the fuse field is 0.
    pub const fn display_present(&self) -> bool {
        self.fuse & 1 == 0
    }
}

/// State of the class database of one GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// After the attach: every record of the descriptor list.
    Constructed,
    /// After the missing-engine sweep of PreInit.
    Swept(DisplayFuse),
    /// After the copy-engine class update of KernelCE StateLoad as well: bit i of the mask
    /// names a stubbed logical copy engine (`providers::kernel_ce`).
    Loaded(DisplayFuse, u32),
}

impl Stage {
    /// Whether the records of `engine` have been deleted.
    pub const fn removed(&self, engine: u32) -> bool {
        match self {
            Stage::Constructed => false,
            Stage::Swept(fuse) => engine == ENGINE_KERNEL_DISPLAY && !fuse.display_present(),
            Stage::Loaded(fuse, stubbed) => {
                (engine == ENGINE_KERNEL_DISPLAY && !fuse.display_present())
                    || (engine & !0xff == ENGINE_COPY && (*stubbed >> (engine & 0xff)) & 1 != 0)
            }
        }
    }
}

/// Translates a GV100 class ID to the corresponding Maxwell (`0x110`/`0x120`), Pascal (`0x130`),
/// Turing (`0x160`), Ampere (`0x170`), Hopper (`0x180`), Ada (`0x190`), Blackwell
/// (`0x1a0`/`0x1b0`), or Rubin (`0x1c0`) class ID using the shared `chip_arch::arch_classes`
/// table, or returns `None` when the class does not exist on that architecture (e.g. `0xc361`
/// Volta doorbell / `0xc369` fault buffer on Maxwell).
///
/// 3D graphics classes (`0xc397` -> `0xb097`/`0xb197`/`0xc097`/`0xc197`/`0xc597`/`0xc697`/`0xc797`/
/// `0xc997`/`0xcb97`/`0xcd97`/`0xce97`/`0xcf97`) are attached to GR (`0xd334df00`), not
/// `ENGINE_KERNEL_DISPLAY`, so headless and mining cards (`display_present == false`) continue to
/// expose 3D render classes for PRIME offload (#172).
pub const fn map_class_for_arch(arch: [u32; 3], class: u32) -> Option<u32> {
    use crate::gpu::chip_arch::{arch_classes, ArchFamily};
    if (arch[0] & 0xf) != 0 {
        return Some(class);
    }
    let Some(family) = ArchFamily::from_boot42_arch(arch[0] >> 4) else {
        return Some(class);
    };
    let (compute, three_d, gpfifo, copy) = arch_classes(family, arch[1]);
    match class {
        // GM10x channels are KEPLER_CHANNEL_GPFIFO_B (0xa16f), as stock GM107 allocates
        // (verified on the Tesla M10); GM20x uses MAXWELL_CHANNEL_GPFIFO_A (0xb06f).
        0xc36f if arch[0] == 0x110 => Some(0xa16f),
        0xc36f => Some(gpfifo as u32),
        0xc3c0 => Some(compute as u32),
        0xc397 => Some(three_d as u32),
        0xc3b5 => Some(copy as u32),
        0xc361 => match family {
            ArchFamily::Maxwell1 | ArchFamily::Maxwell2 | ArchFamily::Pascal => None,
            _ => Some(class),
        },
        0xc369 => match family {
            ArchFamily::Maxwell1 | ArchFamily::Maxwell2 => None,
            ArchFamily::Pascal => Some(0xb069),
            _ => Some(class),
        },
        // Tegra194 GV11B NVDEC (15480000.nvdec) and NVENC (154c0000.nvenc) are
        // Host1x SoC engines outside 17000000.gpu, not discrete BAR0 engines.
        0xc3b0 | 0xc3b7 if (arch[0] >> 4) == 0x15 => None,
        other => Some(other),
    }
}

/// Raw engine ownership in attach order, after the stage's engine deletions. GP100 and GP104
/// have tables of their own; every other chip takes the GV100 table.
pub(super) fn stage_records(arch: [u32; 3], stage: Stage) -> impl Iterator<Item = (u32, u32)> {
    let descriptors: &'static [(u32, u32)] = if is_gp100(arch) {
        &GP100_DESCRIPTORS
    } else if matches!(arch, [0x130, 4, _]) {
        super::class_db_gp104::DESCRIPTORS
    } else {
        &DESCRIPTORS
    };
    descriptors.iter().copied().filter(move |(class, engine)| {
        *class != u32::MAX && *engine != ENGINE_INVALID && !stage.removed(*engine)
    })
}

/// GP100 (`arch[0] == 0x130 && arch[1] == 0`) has a class list of its own
/// (`class_db_gp100`), in NVIDIA's order and with the Pascal class numbers already in it.
const fn is_gp100(arch: [u32; 3]) -> bool {
    arch[0] == 0x130 && arch[1] == 0
}

/// The database records in order: `_nv030181rm`, then the deletions of the stage.
pub fn records(stage: Stage) -> impl Iterator<Item = (u32, u32)> {
    stage_records([0x140, 0, 0], stage)
}

/// Architecture-aware class database records (Maxwell, Pascal, Volta).
///
/// Pascal GP102..GP108 (`arch[0] == 0x130 && arch[1] != 0`) expose both `PASCAL_DMA_COPY_B`
/// (`0xc1b5`) and `PASCAL_DMA_COPY_A` (`0xc0b5`) on active copy engines (Nouveau `ce/gp102.c`,
/// stock GP102 `#371`/`#424`). Appending `(0xc0b5, engine)` contiguously lets adjacent-dedup
/// class lists emit it once while `engine_object` accepts `0xc0b5` on any non-stubbed CE.
/// The original GP104 table already includes both copy classes with their own engine sets.
///
/// GP100 and GP104 take their records from their own tables as they are; every other chip
/// maps the GV100 records.
pub fn records_for_arch(arch: [u32; 3], stage: Stage) -> impl Iterator<Item = (u32, u32)> {
    let gp104 = matches!(arch, [0x130, 4, _]);
    let own_table = gp104 || is_gp100(arch);
    let base = stage_records(arch, stage).filter_map(move |(class, engine)| {
        let mapped = if own_table {
            class
        } else {
            map_class_for_arch(arch, class)?
        };
        Some((mapped, engine))
    });
    let extra_c0b5 = (arch[0] == 0x130 && arch[1] != 0 && !gp104)
        .then(move || {
            records(stage)
                .filter(|(class, _)| *class == 0xc3b5)
                .map(|(_, engine)| (0xc0b5, engine))
        })
        .into_iter()
        .flatten();
    base.chain(extra_c0b5)
}

/// `gpuGetClassList` `_nv030463rm` with a list buffer and every engine accepted: writes the
/// classes to `list` (four bytes each) and returns their number, or status 0x3a when
/// more than `capacity` classes exist (the first `capacity` are still written).
pub fn class_list(stage: Stage, capacity: u32, list: &mut [u8]) -> Result<u32, NvStatus> {
    class_list_for_arch([0x140, 0, 0], stage, capacity, list)
}

pub fn class_list_for_arch(
    arch: [u32; 3],
    stage: Stage,
    capacity: u32,
    list: &mut [u8],
) -> Result<u32, NvStatus> {
    let mut count = 0u32;
    // The original's "previous class" starts at 0.
    let mut previous = 0u32;
    let mut overflow = false;
    for (class, _) in records_for_arch(arch, stage) {
        if class == previous {
            continue;
        }
        let offset = count as usize * 4;
        if count < capacity && offset + 4 <= list.len() {
            list[offset..offset + 4].copy_from_slice(&class.to_le_bytes());
        } else {
            overflow = true;
        }
        count += 1;
        previous = class;
    }
    if overflow {
        Err(status::INVALID_PARAM_STRUCT)
    } else {
        Ok(count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    extern crate std;
    use std::vec::Vec;

    const ABSENT: DisplayFuse = DisplayFuse { jtag: 0xa, fuse: 1 };
    const PRESENT: DisplayFuse = DisplayFuse { jtag: 0xa, fuse: 0 };

    #[test]
    fn database_sizes_of_a_gv100() {
        assert_eq!(DESCRIPTORS.len(), 121);
        assert_eq!(records(Stage::Constructed).count(), 118);
        assert_eq!(records(Stage::Swept(ABSENT)).count(), 109);
        assert_eq!(records(Stage::Swept(PRESENT)).count(), 118);
        let mut list = [0u8; 800];
        assert_eq!(class_list(Stage::Constructed, 200, &mut list), Ok(108));
        assert_eq!(class_list(Stage::Swept(ABSENT), 200, &mut list), Ok(99));
        // The nine display classes are the ones that go.
        let gone: Vec<u32> = records(Stage::Constructed)
            .filter(|(_, engine)| *engine == ENGINE_KERNEL_DISPLAY)
            .map(|(class, _)| class)
            .collect();
        assert_eq!(
            gone,
            [0x73, 0xc370, 0xc371, 0xc372, 0xc373, 0xc37a, 0xc37b, 0xc37d, 0xc37e]
        );
    }

    /// NVIDIA's 580.178.04 answer to 0x00800292 on both Tesla P100s (97 classes, display
    /// fused off), in order.
    const GP100_STOCK_CLASSES: [u32; 97] = [
        0xf, 0x906f, 0x90cc, 0x93, 0x83de, 0x90, 0x100, 0x101, 0xb1cc, 0xb2cc, 0x900e, 0x20, 0x92,
        0x2, 0x80, 0x5, 0x78, 0x7e, 0x79, 0x90ce, 0x76, 0xb1, 0x82, 0x83, 0x81, 0xc2, 0x3f, 0x3e,
        0x71, 0x0, 0x41, 0x1, 0x4, 0x2081, 0x2082, 0x2080, 0x208f, 0x30f1, 0xdb, 0x402c, 0x9010,
        0xa0bc, 0xa0bd, 0x50, 0x90cd, 0xc1, 0xe0, 0xfe, 0x90e8, 0xda, 0xb297, 0x91, 0x83df, 0xc574,
        0x90e0, 0x9067, 0x902d, 0x90f1, 0x844c, 0x9072, 0x90ec, 0x907f, 0x90e1, 0x90e7, 0x90e6,
        0x9074, 0x9096, 0xa0e1, 0xa0e0, 0xc0e1, 0xc0e0, 0xc076, 0x85b6, 0xa06c, 0xa080, 0xa140,
        0xb069, 0x60, 0x40, 0x70, 0x7d, 0x5080, 0x50a0, 0x503b, 0x503c, 0x95a1, 0xa081, 0xa082,
        0xa084, 0xc1b0, 0xc1b7, 0xc097, 0xc06f, 0xc0c0, 0xc0b5, 0xc572, 0xde,
    ];

    fn listed(arch: [u32; 3], stage: Stage) -> Vec<u32> {
        let mut list = [0u8; 800];
        let count = class_list_for_arch(arch, stage, CLASS_LIST_CAPACITY, &mut list).unwrap();
        (0..count as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect()
    }

    /// The records every chip got before GP100 had a list of its own: GV100's, mapped.
    fn mapped_gv100_records(arch: [u32; 3], stage: Stage) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = records(stage)
            .filter_map(|(class, engine)| {
                map_class_for_arch(arch, class).map(|mapped| (mapped, engine))
            })
            .collect();
        if arch[0] == 0x130 && arch[1] != 0 {
            out.extend(
                records(stage)
                    .filter(|(class, _)| *class == 0xc3b5)
                    .map(|(_, engine)| (0xc0b5, engine)),
            );
        }
        out
    }

    #[test]
    fn gp100_class_list_is_nvidias() {
        let gp100 = [0x130, 0, 0xa1];
        // After the sweep, and after the copy-engine update with CE3..CE8 stubbed (P100 PCIe).
        for stage in [Stage::Swept(ABSENT), Stage::Loaded(ABSENT, 0x1f8)] {
            assert_eq!(listed(gp100, stage), GP100_STOCK_CLASSES);
        }
        // The Pascal media classes are listed on their GV100 engines.
        let records: Vec<(u32, u32)> = records_for_arch(gp100, Stage::Swept(ABSENT)).collect();
        assert!(records.contains(&(0xc1b0, 0x8f99_e100)));
        for nvenc in 0..3 {
            assert!(records.contains(&(0xc1b7, 0xe97b_6c00 + nvenc)));
        }
        for gone in [0xc365, 0xb6b9, 0xa083, 0xc3b0, 0xc3b7, 0xc3e0, 0xc3e1] {
            assert!(records.iter().all(|(class, _)| *class != gone), "{gone:#x}");
        }
    }

    #[test]
    fn gp100_keeps_the_records_of_the_classes_it_had() {
        // Every class GP100 listed before keeps exactly its engine descriptors (the channel,
        // compute and copy objects are admitted by them), and with display present the
        // display classes are still there.
        let gp100 = [0x130, 0, 0xa1];
        for stage in [
            Stage::Constructed,
            Stage::Swept(ABSENT),
            Stage::Swept(PRESENT),
            Stage::Loaded(ABSENT, 0x1f8),
        ] {
            let old = mapped_gv100_records(gp100, stage);
            let new: Vec<(u32, u32)> = records_for_arch(gp100, stage).collect();
            for (class, _) in &new {
                if old.iter().any(|(c, _)| c == class) {
                    let a: Vec<_> = old.iter().filter(|(c, _)| c == class).collect();
                    let b: Vec<_> = new.iter().filter(|(c, _)| c == class).collect();
                    assert_eq!(a, b, "{class:#x} in {stage:?}");
                }
            }
            let new_classes = [0xa0e0, 0xa0e1, 0xc0e0, 0xc0e1, 0xc1b0, 0xc1b7];
            for (class, _) in &old {
                let dropped = [0xc365, 0xb6b9, 0xa083, 0xc3b0, 0xc3b7, 0xc3e0, 0xc3e1];
                assert!(
                    dropped.contains(class) || new.iter().any(|(c, _)| c == class),
                    "{class:#x} lost in {stage:?}"
                );
            }
            for (class, _) in &new {
                assert!(
                    new_classes.contains(class) || old.iter().any(|(c, _)| c == class),
                    "{class:#x} added in {stage:?}"
                );
            }
        }
    }

    #[test]
    fn other_chips_keep_the_mapped_gv100_records() {
        for arch in [
            [0x110, 7, 0xa1],
            [0x120, 4, 0xa1],
            [0x130, 2, 0xa1],
            [0x130, 7, 0xa1],
            [0x140, 0, 0xa1],
            [0x160, 2, 0xa1],
            [0x170, 2, 0xa1],
        ] {
            for stage in [
                Stage::Constructed,
                Stage::Swept(ABSENT),
                Stage::Loaded(PRESENT, 0x1f0),
            ] {
                let new: Vec<(u32, u32)> = records_for_arch(arch, stage).collect();
                assert_eq!(new, mapped_gv100_records(arch, stage), "{arch:#x?}");
            }
        }
    }

    #[test]
    fn gp104_copy_classes_and_engine_instances_match_stock_attach() {
        let arch = [0x130, 4, 0xa1];
        let records: Vec<_> = records_for_arch(arch, Stage::Constructed).collect();
        let copy_engines = |class| {
            records
                .iter()
                .filter_map(|&(id, engine)| (id == class).then_some(engine))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            copy_engines(0xc0b5),
            (ENGINE_COPY..ENGINE_COPY + 6).collect::<Vec<_>>()
        );
        assert_eq!(
            copy_engines(0xc1b5),
            (ENGINE_COPY..ENGINE_COPY + 4).collect::<Vec<_>>()
        );
    }

    #[test]
    fn a_short_buffer_is_reported_after_filling_it() {
        let mut list = [0xa5u8; 16];
        assert_eq!(
            class_list(Stage::Constructed, 4, &mut list),
            Err(status::INVALID_PARAM_STRUCT)
        );
        assert_eq!(&list[..4], &0xfu32.to_le_bytes());
        assert_eq!(&list[12..], &0x93u32.to_le_bytes());
    }

    #[test]
    fn headless_mining_cards_expose_arch_3d_classes_with_display_fused_off() {
        // Verify Pascal (P106/P104/P102), Turing (CMP 30HX-50HX), Ampere (CMP 70HX/90HX),
        // and Ada expose their architecture's 3D class even when display is fused off (#172).
        let cases = [
            ([0x130, 0, 0xa1], 0xc097u32, 0xc0c0u32), // GP100
            ([0x130, 6, 0xa1], 0xc197u32, 0xc1c0u32), // GP106 (P106-100)
            ([0x130, 4, 0xa1], 0xc197u32, 0xc1c0u32), // GP104 (P104-100)
            ([0x130, 2, 0xa1], 0xc197u32, 0xc1c0u32), // GP102 (P102-100)
            ([0x160, 8, 0xa1], 0xc597u32, 0xc5c0u32), // TU116 (CMP 30HX)
            ([0x170, 2, 0xa1], 0xc797u32, 0xc7c0u32), // GA102 (CMP 90HX)
            ([0x190, 2, 0xa1], 0xc997u32, 0xc9c0u32), // AD102
        ];
        for (arch, expected_3d, expected_compute) in cases {
            let mut list = [0u8; 800];
            let count = class_list_for_arch(arch, Stage::Swept(ABSENT), 200, &mut list)
                .expect("headless class list must succeed");
            let classes: Vec<u32> = (0..count as usize)
                .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
                .collect();
            assert!(
                classes.contains(&expected_3d),
                "arch {arch:#x?} missing 3D class {expected_3d:#x} when display fused off"
            );
            assert!(
                classes.contains(&expected_compute),
                "arch {arch:#x?} missing compute class {expected_compute:#x}"
            );
            assert!(
                !classes.contains(&0x73),
                "display-fused headless board should not expose NV04_DISPLAY_COMMON"
            );
        }
    }

    #[test]
    fn map_class_for_arch_matches_chip_profile_across_all_splits() {
        use crate::gpu::chip_arch::profile_for;
        let cases = [
            (0x11, 7), // GM107 (Maxwell1)
            (0x12, 4), // GM204 (Maxwell2)
            (0x13, 0), // GP100
            (0x13, 2), // GP102
            (0x14, 0), // GV100
            (0x16, 2), // TU102
            (0x17, 0), // GA100 (copy 0xc6b5)
            (0x17, 2), // GA102 (copy 0xc7b5)
            (0x18, 0), // GH100
            (0x19, 2), // AD102
            (0x1a, 0), // GB100 (Blackwell1)
            (0x1b, 2), // GB202 (Blackwell2)
            (0x1c, 0), // GR100 (Rubin)
        ];
        for (boot42_arch, boot42_impl) in cases {
            let profile = profile_for(boot42_arch, boot42_impl).expect("profile");
            let arch = [boot42_arch << 4, boot42_impl, 0xa1];
            assert_eq!(
                map_class_for_arch(arch, 0xc3c0),
                Some(u32::from(profile.compute_class))
            );
            assert_eq!(
                map_class_for_arch(arch, 0xc397),
                Some(u32::from(profile.three_d_class))
            );
            assert_eq!(
                map_class_for_arch(arch, 0xc36f),
                Some(u32::from(profile.channel_class))
            );
            assert_eq!(
                map_class_for_arch(arch, 0xc3b5),
                Some(u32::from(profile.copy_engine_class))
            );
        }
        // Explicitly assert GA100 vs GA10x copy class split and Blackwell1 vs Blackwell2 split.
        assert_eq!(map_class_for_arch([0x170, 0, 0], 0xc3b5), Some(0xc6b5));
        assert_eq!(map_class_for_arch([0x170, 2, 0], 0xc3b5), Some(0xc7b5));
        assert_eq!(map_class_for_arch([0x1a0, 0, 0], 0xc3c0), Some(0xcdc0));
        assert_eq!(map_class_for_arch([0x1b0, 2, 0], 0xc3c0), Some(0xcec0));
        assert_eq!(map_class_for_arch([0x1b0, 2, 0], 0xc3b5), Some(0xcab5));
    }

    #[test]
    fn gp102_class_list_and_records_expose_both_pascal_dma_copy_a_and_b() {
        // GP102 (#371): present CE mask 0x0f (CE0..CE3 active, CE4..CE8 stubbed).
        let stage = Stage::Loaded(PRESENT, 0x1f0);
        let mut list = [0u8; 800];
        let count = class_list_for_arch([0x130, 2, 0xa1], stage, 200, &mut list)
            .expect("GP102 class list must succeed");
        let classes: Vec<u32> = (0..count as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        assert_eq!(classes.iter().filter(|&&c| c == 0xc0b5).count(), 1);
        assert_eq!(classes.iter().filter(|&&c| c == 0xc1b5).count(), 1);

        let records: Vec<(u32, u32)> = records_for_arch([0x130, 2, 0xa1], stage).collect();
        for lce in 0..4u32 {
            assert!(records.contains(&(0xc0b5, ENGINE_COPY | lce)));
            assert!(records.contains(&(0xc1b5, ENGINE_COPY | lce)));
        }
        for lce in 4..9u32 {
            assert!(!records.contains(&(0xc0b5, ENGINE_COPY | lce)));
            assert!(!records.contains(&(0xc1b5, ENGINE_COPY | lce)));
        }

        // All CEs stubbed: neither copy class is exposed.
        let count_none = class_list_for_arch(
            [0x130, 2, 0xa1],
            Stage::Loaded(PRESENT, 0x1ff),
            200,
            &mut list,
        )
        .expect("stubbed-CE class list must succeed");
        let classes_none: Vec<u32> = (0..count_none as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        assert!(!classes_none.contains(&0xc0b5));
        assert!(!classes_none.contains(&0xc1b5));

        // GP100 exposes 0xc0b5 once and does not expose 0xc1b5.
        let count_gp100 =
            class_list_for_arch([0x130, 0, 0xa1], Stage::Swept(PRESENT), 200, &mut list)
                .expect("GP100 class list must succeed");
        let gp100_classes: Vec<u32> = (0..count_gp100 as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        assert_eq!(gp100_classes.iter().filter(|&&c| c == 0xc0b5).count(), 1);
        assert!(!gp100_classes.contains(&0xc1b5));
    }

    #[test]
    fn gv11b_filters_discrete_bar0_media_engines() {
        let mut list = [0u8; 800];
        let count = class_list_for_arch([0x150, 0xb, 0xa2], Stage::Swept(ABSENT), 200, &mut list)
            .expect("GV11B class list must succeed");
        let gv11b_classes: Vec<u32> = (0..count as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        for expected in [0xc3c0, 0xc397, 0x902d, 0xc3b5, 0xc36f, 0xc361, 0xc369] {
            assert!(gv11b_classes.contains(&expected), "missing {expected:#x}");
        }
        assert!(!gv11b_classes.contains(&0xc3b0));
        assert!(!gv11b_classes.contains(&0xc3b7));
        assert!(!gv11b_classes.contains(&0x73));

        let gv100_count =
            class_list_for_arch([0x140, 0, 0xa1], Stage::Swept(ABSENT), 200, &mut list)
                .expect("GV100 class list must succeed");
        let gv100_classes: Vec<u32> = (0..gv100_count as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        assert!(gv100_classes.contains(&0xc3b0));
        assert!(gv100_classes.contains(&0xc3b7));
    }

    #[test]
    fn engine_invalid_classes_00f2_b0cc_506f_match_stock_nv030181rm() {
        for cls in [0x00f2u32, 0xb0cc, 0x506f] {
            assert!(
                DESCRIPTORS
                    .iter()
                    .any(|&(c, e)| c == cls && e == ENGINE_INVALID),
                "expected {cls:#x} in DESCRIPTORS with ENGINE_INVALID"
            );
        }
        let mut list = [0u8; 800];
        let count = class_list(Stage::Constructed, 200, &mut list).unwrap();
        let classes: Vec<u32> = (0..count as usize)
            .map(|i| u32::from_le_bytes(list[4 * i..4 * i + 4].try_into().unwrap()))
            .collect();
        for cls in [0x00f2u32, 0xb0cc, 0x506f] {
            assert!(
                !classes.contains(&cls),
                "stock _nv030181rm excludes ENGINE_INVALID class {cls:#x}"
            );
        }
    }
}
