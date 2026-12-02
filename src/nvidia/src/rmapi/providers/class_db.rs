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

/// Translates a GV100 class ID to the corresponding Maxwell (`0x110`/`0x120`) or Pascal (`0x130`)
/// class ID, or returns `None` when the class does not exist on that architecture (e.g. `0xc361`
/// Volta doorbell / `0xc369` fault buffer on Maxwell).
pub const fn map_class_for_arch(arch: [u32; 3], class: u32) -> Option<u32> {
    match arch[0] {
        // Maxwell (GM10x / GM20x)
        0x110 | 0x120 => match class {
            0xc36f => Some(if arch[0] == 0x110 { 0xa16f } else { 0xb06f }), // KEPLER_CHANNEL_GPFIFO_B / MAXWELL_CHANNEL_GPFIFO_A
            0xc3c0 => Some(if arch[0] == 0x110 { 0xb0c0 } else { 0xb1c0 }), // MAXWELL_COMPUTE_A/B
            0xc397 => Some(if arch[0] == 0x110 { 0xb097 } else { 0xb197 }), // MAXWELL_A/B
            0xc3b5 => Some(0xb0b5),                                         // MAXWELL_DMA_COPY_A
            0xc361 | 0xc369 => None, // No Volta doorbell or replayable fault buffer on Maxwell
            other => Some(other),
        },
        // Pascal (GP100 / GP102..GP108)
        0x130 => match class {
            0xc36f => Some(0xc06f), // PASCAL_CHANNEL_GPFIFO_A
            0xc3c0 => Some(if arch[1] == 0 { 0xc0c0 } else { 0xc1c0 }), // PASCAL_COMPUTE_A/B
            0xc397 => Some(if arch[1] == 0 { 0xc097 } else { 0xc197 }), // PASCAL_A/B
            0xc3b5 => Some(if arch[1] == 0 { 0xc0b5 } else { 0xc1b5 }), // PASCAL_DMA_COPY_A/B
            0xc369 => Some(0xb069), // MAXWELL_FAULT_BUFFER_A
            0xc361 => None,         // No Volta doorbell on Pascal (`_nv040435rm` returns 0x56)
            other => Some(other),
        },
        _ => Some(class),
    }
}

/// The database records in order: `_nv030181rm`, then the deletions of the stage.
pub fn records(stage: Stage) -> impl Iterator<Item = (u32, u32)> {
    DESCRIPTORS.iter().copied().filter(move |(class, engine)| {
        *class != u32::MAX && *engine != ENGINE_INVALID && !stage.removed(*engine)
    })
}

/// Architecture-aware class database records (Maxwell, Pascal, Volta).
pub fn records_for_arch(arch: [u32; 3], stage: Stage) -> impl Iterator<Item = (u32, u32)> {
    records(stage).filter_map(move |(class, engine)| {
        map_class_for_arch(arch, class).map(|mapped| (mapped, engine))
    })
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
}
