//! Copy-engine topology as the information controls see it: which logical copy engines
//! (LCE) are stubbed, and the engine list that follows from it.
//!
//! Original (580.178.04, GV100), executed by `tools/check_rmapi_binary.py` (cases
//! `gpu-slice3c-*`) with the copy-engine stage bodies of the first open in front of the
//! handler: OBJCE StatePreInitLocked `_nv019109rm`, KernelCE StateInitLocked
//! `_nv039835rm`, OBJCE StateInitUnlocked `_nv019107rm`, OBJCE StatePreLoad `_nv019113rm`
//! and KernelCE StateLoad `_nv039837rm` (HAL +0x120). The Load of the shim owner calls
//! `_nv039840rm` (kceTopLevelPceLceMappingsUpdate), which issues the internal control
//! 0x20802a0d (`_nv057499rm` -> `_nv057498rm` -> OBJCE HAL +0x2b8 `_nv019124rm`); that
//! ends in the class-database pass `_nv019120rm` (OBJCE HAL +0x2a8), read at instruction
//! level:
//!
//! * for LCE `i`, `no_pce` is true when no PCE2LCE_CONFIG word (BAR0 0x104040 + 4 p,
//!   p < 9) has `i` in its low four bits;
//! * LCE 0 and 1 are the graphics copy engines: for them the LCE is kept when bit 30
//!   (shared) of GRCE_CONFIG(i) (BAR0 0x104034 + 4 i) is set, whatever `no_pce` says;
//! * a stubbed LCE gets OBJCE+0x488 = 1 and its class records (engine descriptor
//!   0x793ceb00 | i) are deleted; KernelCE mirrors the byte at +0x24d (`_nv039842rm`).
//!
//! `gpuUpdateEngineTable` `_nv031235rm` then lists every engine of its static table that
//! still owns a class record, and 0x20800170 (`_nv057800rm`) reports the list converted to
//! NV2080 engine types (`_nv030671rm`).
//!
//! What this module covers is the path the oracle executes: the mapping update with no
//! NVLink topology (KernelNvlink absent, so `_nv039739rm` answers NOT_SUPPORTED and the
//! physical side derives everything from the registers as it finds them). With KernelNvlink
//! present the original first rewrites the registers from its auto-configuration table
//! (`.data` records of 0xd4 bytes keyed by the NVLink topology); the result is again read
//! back from the same registers, so the rule above still describes the state, but the
//! register values are then the driver's own choice. This driver programs nothing: the
//! words are whatever the registers hold when its device node is first opened.
//!
//! Not modelled: the MIG filter `_nv041750rm` and the decompression-engine substitution
//! `_nv039783rm` of the handler, neither of which changed an entry in the executed cases.
use super::class_db::{self, DisplayFuse, Stage};
use crate::rmapi::status;
use nv_rs_abi::NvStatus;

/// Physical copy engines of a GV100 (OBJCE HAL +0x338 `_nv018952rm`).
pub const PCE_COUNT: usize = 9;
/// Graphics copy engines (OBJCE HAL +0x330).
pub const GRCE_COUNT: usize = 2;
/// Logical copy engines the GPU object constructs (GPU+0xdf4).
pub const LCE_COUNT: usize = 9;
/// BAR0 offsets, in the order the kernel adapter reads them: PCE2LCE_CONFIG(0..9), then
/// GRCE_CONFIG(0..2).
pub const REGISTERS: [u32; PCE_COUNT + GRCE_COUNT] = [
    0x10_4040, 0x10_4044, 0x10_4048, 0x10_404c, 0x10_4050, 0x10_4054, 0x10_4058, 0x10_405c,
    0x10_4060, 0x10_4034, 0x10_4038,
];
const GRCE_SHARED: u32 = 1 << 30;
const PCE_ASSIGNED_LCE_NONE: u32 = 0xf;
/// Size of 0x20800170 `NV2080_CTRL_GPU_GET_ENGINES_V2_PARAMS`: a count and 84 types.
pub const ENGINES_BYTES: usize = 340;

/// The PCE-LCE words of the first copy-engine shim as read from the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CeMapping {
    pub pce2lce: [u32; PCE_COUNT],
    pub grce: [u32; GRCE_COUNT],
}

impl CeMapping {
    /// From the values of [`REGISTERS`]. A word with the pattern the bus returns for a
    /// register that did not answer (0xbadxxxxx) makes the mapping unknown.
    pub fn from_registers(values: &[u32; PCE_COUNT + GRCE_COUNT]) -> Option<Self> {
        if values.iter().any(|value| value >> 20 == 0xbad) {
            return None;
        }
        let mut mapping = Self {
            pce2lce: [0; PCE_COUNT],
            grce: [0; GRCE_COUNT],
        };
        mapping.pce2lce.copy_from_slice(&values[..PCE_COUNT]);
        mapping.grce.copy_from_slice(&values[PCE_COUNT..]);
        Some(mapping)
    }

    /// Constructs a synthetic `CeMapping` exposing exactly the LCE bits in `present_mask`
    /// (bits `0..LCE_COUNT`), marking GRCE bits in `grce_shared_mask` (`0..GRCE_COUNT`) as
    /// shared (`GRCE_SHARED`).
    pub fn from_present_mask(present_mask: u32, grce_shared_mask: u32) -> Self {
        let mut mapping = Self {
            pce2lce: [PCE_ASSIGNED_LCE_NONE; PCE_COUNT],
            grce: [0; GRCE_COUNT],
        };
        for (lce, slot) in mapping.grce.iter_mut().enumerate() {
            if (grce_shared_mask >> lce) & 1 != 0 {
                *slot = GRCE_SHARED;
            }
        }
        let mut pce = 0usize;
        for lce in 0..LCE_COUNT {
            if (present_mask >> lce) & 1 == 0 {
                continue;
            }
            if lce < GRCE_COUNT && (grce_shared_mask >> lce) & 1 != 0 {
                continue;
            }
            if pce < PCE_COUNT {
                mapping.pce2lce[pce] = lce as u32;
                pce += 1;
            }
        }
        mapping
    }

    /// Default CE topology for pre-Volta architectures (Maxwell GM10x/GM20x and Pascal
    /// GP100..GP108) when the GV100 9-PCE crossbar register set does not apply.
    pub fn default_for_arch(arch: [u32; 3]) -> Option<Self> {
        match arch[0] {
            // Maxwell1 (GM107/GM108): async CE0 + GRCE CE2 (present=0x05; stock 580 M10 #245).
            0x110 => Some(Self::from_present_mask(0x05, 0)),
            // Maxwell2: GM206 exposes CE0 + GRCE CE2 (0x05); GM200/GM204 expose CE0/CE1 + CE2 (0x07).
            0x120 => {
                let mask = if arch[1] == 6 { 0x05 } else { 0x07 };
                Some(Self::from_present_mask(mask, 0))
            }
            // Pascal: GP100/GP102/GP104/GP106 default to 2 shared GRCEs + 2 async CEs (0x0f);
            // GP107/GP108 expose GRCE0 + async CE2 (0x05).
            0x130 => {
                if arch[1] >= 7 {
                    Some(Self::from_present_mask(0x05, 0x01))
                } else {
                    Some(Self::from_present_mask(0x0f, 0x03))
                }
            }
            _ => None,
        }
    }

    /// Architecture-aware CE topology decoder for [`REGISTERS`].
    ///
    /// - Volta (`0x140`): requires all 9 `PCE2LCE_CONFIG` + 2 `GRCE_CONFIG` words non-`0xbad`.
    /// - Pascal (`0x130`): reads only the chip's physical PCE window (6 on GP100, 4 on
    ///   GP102/GP104/GP106, 3 on GP107/GP108) plus `GRCE_CONFIG(0..2)` so unimplemented
    ///   GV100 PCE registers returning `0xbadf10xx` do not discard Pascal CE state (#177).
    /// - Maxwell (`0x110`/`0x120`): has no `PCE2LCE_CONFIG` crossbar at `0x104040`; returns
    ///   the fixed Maxwell CE topology (#245).
    pub fn from_registers_for_arch(
        arch: [u32; 3],
        values: &[u32; PCE_COUNT + GRCE_COUNT],
    ) -> Option<Self> {
        match arch[0] {
            0x110 | 0x120 => Self::default_for_arch(arch),
            0x130 => {
                let (pce_count, max_lce) = if arch[1] == 0 {
                    (6usize, 6u32)
                } else if arch[1] <= 6 {
                    (4usize, 4u32)
                } else {
                    (3usize, 3u32)
                };
                let max_lce_mask: u32 = (1u32 << max_lce) - 1;
                let mut mapping = Self {
                    pce2lce: [PCE_ASSIGNED_LCE_NONE; PCE_COUNT],
                    grce: [0; GRCE_COUNT],
                };
                let mut any_valid = false;
                for (dst, &val) in mapping.pce2lce[..pce_count]
                    .iter_mut()
                    .zip(&values[..pce_count])
                {
                    if val != u32::MAX && val >> 20 != 0xbad {
                        *dst = if (val & 0xf) < max_lce {
                            val
                        } else {
                            PCE_ASSIGNED_LCE_NONE
                        };
                        any_valid = true;
                    }
                }
                for (dst, &val) in mapping.grce.iter_mut().zip(&values[PCE_COUNT..]) {
                    if val != u32::MAX && val >> 20 != 0xbad {
                        *dst = val;
                        any_valid = true;
                    }
                }
                let present = (!mapping.stubbed()) & max_lce_mask;
                if any_valid && present != 0 {
                    Some(mapping)
                } else {
                    Self::default_for_arch(arch)
                }
            }
            _ => Self::from_registers(values),
        }
    }

    /// `_nv019120rm`: bit i set when LCE i is stubbed.
    pub fn stubbed(&self) -> u32 {
        let mut mask = 0;
        for lce in 0..LCE_COUNT {
            let no_pce = self.pce2lce.iter().all(|word| word & 0xf != lce as u32);
            let stub = if lce < GRCE_COUNT {
                no_pce && self.grce[lce] & GRCE_SHARED == 0
            } else {
                no_pce
            };
            mask |= u32::from(stub) << lce;
        }
        mask
    }

    /// Whether GRCE `lce` (`0` or `1`) has its `GRCE_SHARED` bit set.
    pub const fn grce_shared(&self, lce: usize) -> bool {
        lce < GRCE_COUNT && (self.grce[lce] & GRCE_SHARED) != 0
    }
}

/// The class database after KernelCE StateLoad.
pub fn stage(fuse: DisplayFuse, mapping: &CeMapping) -> Stage {
    Stage::Loaded(fuse, mapping.stubbed())
}

/// The static table `_nv031235rm` walks (`.rodata`, 16-byte records): RM engine type,
/// engine descriptor (class id << 8 | instance), valid byte, and the NV2080 engine type
/// `_nv030671rm` converts the RM type to.
#[rustfmt::skip]
pub static ENGINE_TABLE: [(u32, u32, bool, u32); 57] = [
    (0x1, 0xd334df00, true, 0x1),
    (0x2, 0xd334df01, true, 0x2),
    (0x3, 0xd334df02, true, 0x3),
    (0x4, 0xd334df03, true, 0x4),
    (0x5, 0xd334df04, true, 0x5),
    (0x6, 0xd334df05, true, 0x6),
    (0x7, 0xd334df06, true, 0x7),
    (0x8, 0xd334df07, true, 0x8),
    (0x9, 0x793ceb00, true, 0x9),
    (0xa, 0x793ceb01, true, 0xa),
    (0xb, 0x793ceb02, true, 0xb),
    (0xc, 0x793ceb03, true, 0xc),
    (0xd, 0x793ceb04, true, 0xd),
    (0xe, 0x793ceb05, true, 0xe),
    (0xf, 0x793ceb06, true, 0xf),
    (0x10, 0x793ceb07, true, 0x10),
    (0x11, 0x793ceb08, true, 0x11),
    (0x12, 0x793ceb09, true, 0x12),
    (0x13, 0x793ceb0a, true, 0x34),
    (0x14, 0x793ceb0b, true, 0x35),
    (0x15, 0x793ceb0c, true, 0x36),
    (0x16, 0x793ceb0d, true, 0x37),
    (0x17, 0x793ceb0e, true, 0x38),
    (0x18, 0x793ceb0f, true, 0x39),
    (0x19, 0x793ceb10, true, 0x3a),
    (0x1a, 0x793ceb11, true, 0x3b),
    (0x1b, 0x793ceb12, true, 0x3c),
    (0x1c, 0x793ceb13, true, 0x3d),
    (0x1d, 0x8f99e100, true, 0x13),
    (0x1e, 0x8f99e101, true, 0x14),
    (0x1f, 0x8f99e102, true, 0x15),
    (0x20, 0x8f99e103, true, 0x16),
    (0x21, 0x8f99e104, true, 0x17),
    (0x22, 0x8f99e105, true, 0x18),
    (0x23, 0x8f99e106, true, 0x19),
    (0x24, 0x8f99e107, true, 0x1a),
    (0x2e, 0x8dd91100, true, 0x23),
    (0x25, 0xe97b6c00, true, 0x1b),
    (0x26, 0xe97b6c01, true, 0x1c),
    (0x27, 0xe97b6c02, true, 0x1d),
    (0x28, 0xe97b6c03, true, 0x3f),
    (0x2d, 0x95a6f500, true, 0x22),
    (0x31, 0x28c40800, true, 0x26),
    (0x36, 0x2b3a5400, true, 0x2b),
    (0x37, 0x2b3a5401, true, 0x2c),
    (0x38, 0x2b3a5402, true, 0x2d),
    (0x39, 0x2b3a5403, true, 0x2e),
    (0x3a, 0x2b3a5404, true, 0x2f),
    (0x3b, 0x2b3a5405, true, 0x30),
    (0x3c, 0x2b3a5406, true, 0x31),
    (0x3d, 0x2b3a5407, true, 0x32),
    (0x3e, 0xdd7bab00, true, 0x33),
    (0x3f, 0xdd7bab01, true, 0x3e),
    (0x33, 0x23486d00, false, 0x28),
    (0x34, 0xf3d72200, false, 0x29),
    (0x35, 0x8a20bf00, false, 0x2a),
    (0x32, 0xf3e15500, false, 0x27),
];

/// 0x20800170 `NV2080_CTRL_CMD_GPU_GET_ENGINES_V2`: the count, then one NV2080 engine type
/// for each valid table entry whose engine descriptor still owns a class record. Words
/// after the list are not written.
pub fn engines(stage: Stage, params: &mut [u8]) -> NvStatus {
    let mut count = 0usize;
    // By reference: iterating the table by value copies it with a memcpy call, which the
    // kernel build of this crate does not link.
    for (_, descriptor, valid, reported) in ENGINE_TABLE.iter() {
        if !valid || !class_db::records(stage).any(|(_, engine)| engine == *descriptor) {
            continue;
        }
        let offset = 4 + 4 * count;
        if offset + 4 > params.len() {
            return status::INVALID_STATE;
        }
        params[offset..offset + 4].copy_from_slice(&reported.to_le_bytes());
        count += 1;
    }
    params[..4].copy_from_slice(&(count as u32).to_le_bytes());
    status::OK
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn traced_board_stubs_only_the_last_engine() {
        // First reads of the physical transcript of 0000:b3:00.0.
        let mapping = CeMapping {
            pce2lce: [2, 3, 4, 4, 5, 5, 6, 7, 0xf],
            grce: [0x4000_0004, 0x4000_0005],
        };
        assert_eq!(mapping.stubbed(), 0x100);
        let fuse = DisplayFuse { jtag: 0xa, fuse: 1 };
        let mut block = [0xa5u8; ENGINES_BYTES];
        assert_eq!(engines(stage(fuse, &mapping), &mut block), status::OK);
        let word =
            |index: usize| u32::from_le_bytes(block[4 * index..4 * index + 4].try_into().unwrap());
        assert_eq!(word(0), 15);
        assert_eq!(
            (word(1), word(2), word(9), word(10), word(15)),
            (1, 9, 0x10, 0x13, 0x26)
        );
        assert_eq!(word(16), 0xa5a5_a5a5);
    }
    #[test]
    fn unanswered_register_gives_no_mapping() {
        let mut values = [0u32; PCE_COUNT + GRCE_COUNT];
        assert!(CeMapping::from_registers(&values).is_some());
        values[3] = 0xbad0_0200;
        assert!(CeMapping::from_registers(&values).is_none());
    }

    #[test]
    fn maxwell_and_pascal_ignore_gv100_only_pce_slots() {
        // GM107 (Tesla M10, #245): all 11 GV100 PCE2LCE/GRCE registers read 0xbadf10xx.
        let bad = [0xbadf_1000u32; PCE_COUNT + GRCE_COUNT];
        let gm107 = CeMapping::from_registers_for_arch([0x110, 7, 0xa2], &bad).unwrap();
        assert_eq!((!gm107.stubbed()) & 0x1ff, 0x05);

        let gm200 = CeMapping::from_registers_for_arch([0x120, 0, 0xa1], &bad).unwrap();
        assert_eq!((!gm200.stubbed()) & 0x1ff, 0x07);

        let gm206 = CeMapping::from_registers_for_arch([0x120, 6, 0xa1], &bad).unwrap();
        assert_eq!((!gm206.stubbed()) & 0x1ff, 0x05);

        // GP102 (Tesla P40, #177): only PCE 0..4 and GRCE 0..2 exist; PCE 4..9 read 0xbadf10xx.
        let mut gp102_regs = [0xbadf_1000u32; PCE_COUNT + GRCE_COUNT];
        gp102_regs[0] = 2;
        gp102_regs[1] = 3;
        gp102_regs[2] = 0xf;
        gp102_regs[3] = 0xf;
        gp102_regs[9] = GRCE_SHARED | 2;
        gp102_regs[10] = GRCE_SHARED | 3;
        let gp102 = CeMapping::from_registers_for_arch([0x130, 2, 0xa1], &gp102_regs).unwrap();
        assert_eq!((!gp102.stubbed()) & 0x1ff, 0x0f);
        assert!(gp102.grce_shared(0) && gp102.grce_shared(1));

        // Bus-loss (0xffff_ffff) on Pascal must not treat GRCE_SHARED as valid live hardware.
        let bus_lost = [u32::MAX; PCE_COUNT + GRCE_COUNT];
        let gp102_fallback =
            CeMapping::from_registers_for_arch([0x130, 2, 0xa1], &bus_lost).unwrap();
        assert_eq!((!gp102_fallback.stubbed()) & 0x1ff, 0x0f);

        // Volta (GV100) still fails closed on any 0xbad register word.
        assert!(CeMapping::from_registers_for_arch([0x140, 0, 0xa1], &gp102_regs).is_none());
    }
}
