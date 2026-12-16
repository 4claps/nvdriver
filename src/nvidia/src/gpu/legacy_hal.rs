//! Actual selected OBJHAL metadata, 030179 BOOT/HAL binding, and Maxwell/Pascal
//! Pre-GSP Boot, MMU v1/v2, ACR/PMU/SEC2/GR/FECS, and FIFO/CCSR/PBDMA HAL.
//!
//! All algorithms, register offsets, and bit encodings below are ported directly
//! from REA of `nv-kernel.o_binary` (580.178.04) and verified against Unicorn
//! binary oracles (`tools/oracle_maxwell_pascal.py`).

use core::num::NonZeroU64;
use nv_rs_abi::NvStatus;

include!("legacy_hal_data.rs");

pub trait Io {
    fn store_gpu(&mut self, offset: u16, width: u8, value: u64) -> Result<(), NvStatus>;
}

pub struct LegacyHal {
    base: NonZeroU64,
    index: u32,
    image: [u8; 0x50],
}

impl LegacyHal {
    /// Original 006656 root-form object; typed shared Rust registry owns parent
    /// links and lifetime instead of a fabricated native C++ parent.
    pub fn gv100(base: NonZeroU64) -> Result<Self, NvStatus> {
        Self::selected(base, 0x23)
    }
    /// Shared original006656 root metadata, with an actually registered HAL.
    pub fn selected(base: NonZeroU64, index: u32) -> Result<Self, NvStatus> {
        if !matches!(index, 0x20 | 0x23) {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        base.get().checked_add(0x50).ok_or(NvStatus(0x40))?;
        let mut object = Self {
            base,
            index,
            image: [0; 0x50],
        };
        for (offset, value) in [
            (0, 0x05ea39a0),
            (8, 0x05ea39b8),
            (0x10, base.get() + 8),
            (0x38, base.get() + 8),
            (0x40, base.get()),
            (0x48, SETUP_IDENTITY),
        ] {
            object.image[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        Ok(object)
    }

    pub fn logical_base(&self) -> NonZeroU64 {
        self.base
    }

    pub fn image(&self) -> &[u8; 0x50] {
        &self.image
    }

    pub fn index(&self) -> u32 {
        self.index
    }

    pub fn setup_labels(&self) -> &'static [u64; 2] {
        &SETUP
    }

    pub fn interface_labels(&self) -> &'static [u64; 205] {
        &INTERFACES
    }

    /// Exact 030179 store/order with 034616/034617 selection. Only this actual
    /// registered HAL exists in the supplied selected owner; no other factory
    /// slot is invented. Missing match is executed original 56, not unavailable.
    pub fn bind_boot<B: Io>(
        &self,
        io: &mut B,
        boot0: u32,
        boot42: u32,
        soc_chip_id: u32,
    ) -> Result<NvStatus, NvStatus> {
        let key = if soc_chip_id == 0 { boot0 } else { soc_chip_id };
        io.store_gpu(0xde0, 32, u64::from(boot0))?;
        io.store_gpu(0xde4, 32, u64::from(boot42))?;
        let mut slots = [false; 113];
        slots[self.index as usize] = true;
        let Some(index) = crate::hardware::chip_dispatch(key, boot42, &slots) else {
            return Ok(NvStatus(0x56));
        };
        if index != self.index as usize {
            return Err(NvStatus(0x40));
        }
        io.store_gpu(0x9e8, 32, index as u64)?;
        io.store_gpu(0x1e68, 64, self.base.get())?;
        Ok(NvStatus::OK)
    }

    /// Multi-architecture HAL binding (Maxwell, Pascal, Volta, Turing, Ampere+) generalizing
    /// `bind_boot` off hardcoded GV100 slot 35.
    pub fn bind_boot_multi_arch<B: Io>(
        &self,
        io: &mut B,
        boot0: u32,
        boot42: u32,
        soc_chip_id: u32,
    ) -> Result<usize, NvStatus> {
        let key = if soc_chip_id == 0 { boot0 } else { soc_chip_id };
        io.store_gpu(0xde0, 32, u64::from(boot0))?;
        io.store_gpu(0xde4, 32, u64::from(boot42))?;
        let slots = [true; 113];
        let Some(index) = crate::hardware::chip_dispatch(key, boot42, &slots) else {
            return Err(NvStatus(0x56));
        };
        io.store_gpu(0x9e8, 32, index as u64)?;
        io.store_gpu(0x1e68, 64, self.base.get())?;
        Ok(index)
    }
}

/// Maxwell (`GM107`..`GM206`) & Pascal (`GP100`..`GP108`) chip identification
/// and HAL capability profiles.
pub mod chip {
    use super::MAXWELL_PASCAL_PROFILES;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ChipId {
        Gm107,
        Gm108,
        Gm200,
        Gm204,
        Gm206,
        Gp100,
        Gp102,
        Gp104,
        Gp106,
        Gp107,
        Gp108,
    }

    impl ChipId {
        pub const fn is_maxwell(self) -> bool {
            matches!(
                self,
                Self::Gm107 | Self::Gm108 | Self::Gm200 | Self::Gm204 | Self::Gm206
            )
        }

        pub const fn is_maxwell_gen1(self) -> bool {
            matches!(self, Self::Gm107 | Self::Gm108)
        }

        /// Maxwell/Pascal lack Volta's `0xc361` doorbell (`_nv040435rm`) and use BAR1 USERD
        /// (`GP_PUT` at `+0x8c`, `_nv027839rm`).
        pub const fn uses_bar1_userd(self) -> bool {
            true
        }

        /// Maxwell/Pascal do not support Volta SCG subcontexts (`VEID != 0`).
        pub const fn has_scg_subcontexts(self) -> bool {
            false
        }

        /// Per-chip pre-GSP firmware pack name for Maxwell/Pascal bring-up.
        pub const fn firmware_pack_name(self) -> &'static str {
            match self {
                Self::Gm107 | Self::Gm108 | Self::Gm200 | Self::Gm204 | Self::Gm206 => "gm20x.fw",
                Self::Gp100 => "gp100.fw",
                Self::Gp102 | Self::Gp104 | Self::Gp106 | Self::Gp107 | Self::Gp108 => "gp10x.fw",
            }
        }

        /// NUL-terminated `dev_err` text when this chip's pre-GSP pack is not loaded.
        /// Names the `request_firmware` path and `tools/extract_gv100_firmware.py`.
        pub const fn missing_firmware_log(self) -> &'static [u8] {
            match self {
                Self::Gm107 | Self::Gm108 | Self::Gm200 | Self::Gm204 | Self::Gm206 => {
                    b"pre-gsp firmware: nvidia-rs/580.178.04/gm20x.fw failed; extract with tools/extract_gv100_firmware.py --family gm20x, then copy target/firmware/nvidia-rs to /lib/firmware (docs/INSTALL.md)\0"
                }
                Self::Gp100 => {
                    b"pre-gsp firmware: nvidia-rs/580.178.04/gp100.fw failed; extract with tools/extract_gv100_firmware.py --family gp100, then copy target/firmware/nvidia-rs to /lib/firmware (docs/INSTALL.md)\0"
                }
                Self::Gp102 | Self::Gp104 | Self::Gp106 | Self::Gp107 | Self::Gp108 => {
                    b"pre-gsp firmware: nvidia-rs/580.178.04/gp10x.fw failed; extract with tools/extract_gv100_firmware.py --family gp10x, then copy target/firmware/nvidia-rs to /lib/firmware (docs/INSTALL.md)\0"
                }
            }
        }

        /// REA-verified 580.178.04 `(acr_hs_bundle, acr_sig_bundle)` pair for Maxwell/Pascal
        /// (`_nv016827rm`/`_nv016823rm` GM20x, `_nv016828rm`/`_nv016825rm` GP100, `_nv016888rm` GP10x),
        /// or `None` on GM107/GM108 which do not support ACR (`_nv016915rm`).
        pub const fn acr_firmware_bundles(self) -> Option<(u32, u32)> {
            match self {
                Self::Gm107 | Self::Gm108 => None,
                Self::Gm200 | Self::Gm204 | Self::Gm206 => Some((0x0114_32b8, 0x0114_3200)),
                Self::Gp100 => Some((0x0114_3290, 0x0114_31b8)),
                Self::Gp102 | Self::Gp104 | Self::Gp106 | Self::Gp107 | Self::Gp108 => {
                    Some((0x0114_3150, 0x0114_3150))
                }
            }
        }

        pub const fn is_maxwell_gen2(self) -> bool {
            matches!(self, Self::Gm200 | Self::Gm204 | Self::Gm206)
        }

        pub const fn is_pascal(self) -> bool {
            !self.is_maxwell()
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum MmuVersion {
        /// Maxwell 2-level MMU v1 (`gmmuFmtIsVersionSupported_GM10X`, `_nv040784rm`).
        V1 = 1,
        /// Pascal 5-level MMU v2 (`gmmuFmtIsVersionSupported_GP10X`, `_nv040785rm`).
        V2 = 2,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum AcrFalconTarget {
        /// GM107 / GM108: ACR not supported (`_nv016915rm` returns `0x56`).
        None,
        /// GM200..GM206 (`_nv016827rm`) & GP100 (`_nv016828rm`): ACR runs on PMU (`0x10a000`).
        Pmu,
        /// GP102..GP108 (`_nv016888rm`): ACR runs on SEC2 (`0x87000`).
        Sec2,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ChipProfile {
        pub id: ChipId,
        pub hal_index: u32,
        pub arch: u8,
        pub impl_id: u8,
        pub mmu_version: MmuVersion,
        pub va_bits: u8,
        pub supports_sparse: bool,
        pub supports_per_vas_big_page: bool,
        pub acr_target: AcrFalconTarget,
        pub acr_bundle_offset: u32,
        pub pmu_pri_reset: bool,
        pub runlist_entry_bytes: u8,
        pub max_channels: u32,
        pub fault_buffer_class: u32,
        pub gr_class: u32,
        pub compute_class: u32,
        pub copy_class: u32,
        pub gpfifo_class: u32,
    }

    pub fn profile_for_hal_index(hal_index: u32) -> Option<&'static ChipProfile> {
        let mut i = 0;
        while i < MAXWELL_PASCAL_PROFILES.len() {
            if MAXWELL_PASCAL_PROFILES[i].hal_index == hal_index {
                return Some(&MAXWELL_PASCAL_PROFILES[i]);
            }
            i += 1;
        }
        None
    }

    pub fn profile_for_arch_impl(arch: u8, impl_id: u8) -> Option<&'static ChipProfile> {
        let mut i = 0;
        while i < MAXWELL_PASCAL_PROFILES.len() {
            let p = &MAXWELL_PASCAL_PROFILES[i];
            if p.arch == arch && p.impl_id == impl_id {
                return Some(p);
            }
            i += 1;
        }
        None
    }

    /// Decode `NV_PMC_BOOT_0` (`0x000000`) / `NV_PMC_BOOT_42` (`0x0000a8`) into a
    /// Maxwell/Pascal profile. On Maxwell/Pascal, `boot_0[28:24]` is arch (`0x11`/`0x12`/`0x13`)
    /// and `boot_0[23:20]` is impl; when `boot_42` is populated, `boot_42[28:24]` / `[23:20]`
    /// carry the same fields.
    pub fn profile_for_pmc_boot(boot0: u32, boot42: u32) -> Option<&'static ChipProfile> {
        let word = if (boot42 >> 24) & 0x1f != 0 {
            boot42
        } else {
            boot0
        };
        let arch = ((word >> 24) & 0x1f) as u8;
        let impl_id = ((word >> 20) & 0x0f) as u8;
        profile_for_arch_impl(arch, impl_id)
    }

    pub fn profile_for_chip(id: ChipId) -> &'static ChipProfile {
        let mut i = 0;
        while i < MAXWELL_PASCAL_PROFILES.len() {
            if MAXWELL_PASCAL_PROFILES[i].id == id {
                return &MAXWELL_PASCAL_PROFILES[i];
            }
            i += 1;
        }
        &MAXWELL_PASCAL_PROFILES[0]
    }
}

/// Shared MMIO operation record for offline-verifiable register traces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmioOp {
    Write32 { reg: u32, val: u32 },
    Read32 { reg: u32 },
    Poll32 { reg: u32, mask: u32, expect: u32 },
}

/// Maxwell MMU v1 (`GM107`–`GM206`) page table formats, walker, instance-block PDB,
/// and TLB invalidation.
///
/// REA symbols in `nv-kernel.o_binary` (580.178.04):
/// - `_nv040784rm`: `gmmuFmtIsVersionSupported_GM10X` (`version == 1`)
/// - `_nv040761rm`: `gmmuFmtInitLevels_GM10X` (2-level dual 64K/128K + 4K, 40-bit VA)
/// - `_nv040765rm`: `gmmuFmtInitPdeMulti_GM10X` (8-byte dual PDE)
/// - `_nv040769rm`: `gmmuFmtInitPde_GM10X` (no-op on v1)
/// - `_nv040780rm`: `gmmuFmtInitPte_GM10X` (8-byte PTE)
/// - `_nv040750rm`: `gmmuFmtInitCaps_GM107` (sparse = false)
/// - `_nv040752rm`: `gmmuFmtInitCaps_GM20X` (sparse = true)
/// - `_nv040835rm`: `gmmuInstBlkInitPdb_GM107`
/// - `_nv040836rm`: `gmmuInstBlkInitPdb_GM20X` (adds per-VAS big page size bit 11)
/// - `_nv040839rm`: `gmmuInstBlkInitVaLimit_GM10X`
/// - `_nv040940rm`: `gmmuInvalidateTlbPdb_GM10X` (`0x100cb8` only)
/// - `_nv040639rm`: wait for `0x100c80` bits 23:16 (`PRI_FIFO_SPACE`) nonzero, before the trigger
/// - `_nv040663rm`: `gmmuInvalidateTlbTrigger_GM10X` (`0x100cbc`, then `0x100c80` bit 15 set)
pub mod mmu_v1 {
    use super::chip::ChipId;
    use super::MmioOp;
    use nv_rs_abi::NvStatus;

    /// The two `NV_PFB_PRI_MMU_CTRL` waits are the same on Maxwell and Pascal: stock installs
    /// `_nv040639rm` (HAL slot `0x160`, wait for `PRI_FIFO_SPACE` nonzero) and `_nv040663rm`
    /// (slot `0x168`, trigger then wait for `PRI_FIFO_EMPTY` set) for both families.
    pub use super::mmu_v2_pascal::{invalidate_space, MMU_CTRL_PRI_FIFO_EMPTY};

    pub const NV_PFB_PRI_MMU_CTRL: u32 = 0x0010_0c80;
    /// `NV_PFB_PRI_MMU_CTRL_VM_PG_SIZE` (bit 0): `0` = 128 KiB big pages, `1` = 64 KiB.
    /// GM10x lacks GM20x's per-VAS bit 11 (`0x800`), so bit 0 selects big-page size
    /// globally across the MMU (`_nv045759rm`, MIT nouveau `fb/gf100.c`).
    pub const MMU_CTRL_VM_PG_SIZE_64K: u32 = 1 << 0;
    /// GM10x broadcast LTC big-page control (`LTC_BROADCAST` `0x17e000` + `0x264`,
    /// reached via `_nv045002rm(..., 0xffffffff)` in `_nv045759rm`, MIT nouveau `ltc/gm107.c`).
    pub const NV_PLTCG_LTCS_LTSS_BIG_PAGE_CTRL: u32 = 0x0017_e264;
    /// Bit 1 of [`NV_PLTCG_LTCS_LTSS_BIG_PAGE_CTRL`]: `1` = 128 KiB big pages, `0` = 64 KiB.
    pub const LTC_BIG_PAGE_128K: u32 = 1 << 1;
    pub const NV_PFB_PRI_MMU_INVALIDATE_PDB: u32 = 0x0010_0cb8;
    pub const NV_PFB_PRI_MMU_INVALIDATE: u32 = 0x0010_0cbc;
    /// `_nv041678rm`: `NV_PFB_CSTATUS` / `NV_USABLE_FB_SIZE_IN_MB` (`reg << 20`).
    pub const NV_PFB_CSTATUS_VRAM_MB: u32 = 0x0011_83a4;
    /// `_nv027839rm`: BAR1 USERD `GP_PUT` register offset on Maxwell/Pascal.
    pub const USERD_GP_PUT_OFFSET: u32 = 0x8c;
    /// `_nv028142rm`: `NV_PTOP_DEVICE_INFO(0)` base register for runlist discovery.
    pub const NV_PTOP_DEVICE_INFO_BASE: u32 = 0x0002_2700;

    /// Exact `_nv041678rm` VRAM size calculation: `u64::from(reg) << 20` (1 MiB units).
    #[inline]
    pub const fn vram_bytes_from_cstatus(reg: u32) -> Option<u64> {
        if reg == 0 || reg == u32::MAX {
            None
        } else {
            Some((reg as u64) << 20)
        }
    }

    /// 2-level 40-bit Maxwell MMU v1 page-table index decomposition (`walk_or_alloc_v1`)
    /// for a 4 KiB page at `va` with `big_page_shift` (`16` = 64 KiB, `17` = 128 KiB).
    /// Returns `(pde_index, small_pte_index)`.
    #[inline]
    pub const fn walk_index_4k(va: u64, big_page_shift: u8) -> Option<(usize, usize)> {
        if big_page_shift != 16 && big_page_shift != 17 {
            return None;
        }
        let pde_shift = (big_page_shift as u64) + 10;
        let pde_idx = ((va >> pde_shift) & ((1u64 << (40 - pde_shift)) - 1)) as usize;
        let pte_bits = pde_shift - 12;
        let pte_idx = ((va >> 12) & ((1u64 << pte_bits) - 1)) as usize;
        Some((pde_idx, pte_idx))
    }

    pub const NV_MMU_PTE_KIND_PITCH: u8 = 0x00;
    pub const NV_MMU_PTE_KIND_SMSKED_MESSAGE: u8 = 0xca;

    /// Exact `_nv040784rm`: Maxwell supports MMU version 1 only.
    pub const fn is_version_supported(version: u32) -> bool {
        version == 1
    }

    /// Exact `_nv040750rm` (GM107/GM108 -> false) vs `_nv040752rm` (GM20X -> true).
    pub const fn supports_sparse(chip: ChipId) -> bool {
        matches!(chip, ChipId::Gm200 | ChipId::Gm204 | ChipId::Gm206)
    }

    /// Observed before/after BAR0 values from [`init_gm10x_big_page_128k`].
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Gm10xBigPageInit {
        pub mmu_ctrl_before: u32,
        pub mmu_ctrl_after: u32,
        pub ltc_ctrl_before: u32,
        pub ltc_ctrl_after: u32,
    }

    const BAR0_ACCESS_FAILED: NvStatus = NvStatus(0xffff);

    const fn valid_bar0(value: u32) -> bool {
        value != u32::MAX && (value >> 20) != 0xbad
    }

    /// Programs GM10x (GM107/GM108) into 128 KiB big-page mode, matching stock 580.178.04
    /// `_nv045759rm` (`defaultBigPageSize = 0x20000`) and MIT nouveau `gf100_fb_init_page` /
    /// `gm107_ltc_init`:
    /// - clears bit 0 (`MMU_CTRL_VM_PG_SIZE_64K`) of `NV_PFB_PRI_MMU_CTRL` (`0x100c80`);
    /// - sets bit 1 (`LTC_BIG_PAGE_128K`) of broadcast LTC `+0x264` (`0x17e264`).
    ///
    /// Non-GM10x chips (including GM20x, which uses per-PDB bit 11 via `_nv045760rm`, and
    /// Pascal+) return `Ok(None)` without touching BAR0. Already-configured cards skip writes
    /// idempotently. Both initial registers are read and validated before either write so an
    /// unreadable BAR0 value (`0xffff_ffff` or `0xbad*`) fails without mutating hardware; if
    /// `MMU_CTRL` is updated and a valid LTC readback confirms the LTC write did not latch,
    /// `MMU_CTRL` is best-effort restored to its prior value before returning the error
    /// (unreadable / bus-fault readbacks fail immediately without speculative rollback).
    pub fn init_gm10x_big_page_128k(
        chip: ChipId,
        io: &mut impl crate::gpu::registers::RegisterIo,
    ) -> Result<Option<Gm10xBigPageInit>, NvStatus> {
        if !chip.is_maxwell_gen1() {
            return Ok(None);
        }
        let mmu_before = io.read32(NV_PFB_PRI_MMU_CTRL)?;
        let ltc_before = io.read32(NV_PLTCG_LTCS_LTSS_BIG_PAGE_CTRL)?;
        if !valid_bar0(mmu_before) || !valid_bar0(ltc_before) {
            return Err(BAR0_ACCESS_FAILED);
        }

        let mmu_changed = mmu_before & MMU_CTRL_VM_PG_SIZE_64K != 0;
        let mmu_after = if mmu_changed {
            io.write32(NV_PFB_PRI_MMU_CTRL, mmu_before & !MMU_CTRL_VM_PG_SIZE_64K)?;
            let back = io.read32(NV_PFB_PRI_MMU_CTRL)?;
            if !valid_bar0(back) || back & MMU_CTRL_VM_PG_SIZE_64K != 0 {
                return Err(BAR0_ACCESS_FAILED);
            }
            back
        } else {
            mmu_before
        };

        let ltc_after = if ltc_before & LTC_BIG_PAGE_128K == 0 {
            io.write32(
                NV_PLTCG_LTCS_LTSS_BIG_PAGE_CTRL,
                ltc_before | LTC_BIG_PAGE_128K,
            )?;
            let back = io.read32(NV_PLTCG_LTCS_LTSS_BIG_PAGE_CTRL)?;
            if !valid_bar0(back) {
                return Err(BAR0_ACCESS_FAILED);
            }
            if back & LTC_BIG_PAGE_128K == 0 {
                if mmu_changed {
                    let _ = io.write32(NV_PFB_PRI_MMU_CTRL, mmu_before);
                }
                return Err(BAR0_ACCESS_FAILED);
            }
            back
        } else {
            ltc_before
        };

        Ok(Some(Gm10xBigPageInit {
            mmu_ctrl_before: mmu_before,
            mmu_ctrl_after: mmu_after,
            ltc_ctrl_before: ltc_before,
            ltc_ctrl_after: ltc_after,
        }))
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct LevelFmt {
        pub virt_addr_bit_lo: u8,
        pub virt_addr_bit_hi: u8,
        pub entry_size: u8,
        pub num_sub_levels: u8,
        pub is_page_table: bool,
    }

    /// Exact `_nv040761rm` (`gmmuFmtInitLevels_GM10X`).
    /// `big_page_shift` MUST be 16 (64 KiB) or 17 (128 KiB).
    pub const fn init_levels_gm10x(big_page_shift: u8) -> Result<[LevelFmt; 3], NvStatus> {
        if big_page_shift != 16 && big_page_shift != 17 {
            return Err(NvStatus(0x1f)); // NV_ERR_INVALID_ARGUMENT
        }
        Ok([
            // Level 0: PDE (dual big+small)
            LevelFmt {
                virt_addr_bit_lo: big_page_shift + 10,
                virt_addr_bit_hi: 39,
                entry_size: 8,
                num_sub_levels: 2,
                is_page_table: false,
            },
            // Level 1: Big PTE (64 KiB or 128 KiB)
            LevelFmt {
                virt_addr_bit_lo: big_page_shift,
                virt_addr_bit_hi: big_page_shift + 9,
                entry_size: 8,
                num_sub_levels: 0,
                is_page_table: true,
            },
            // Level 2: Small PTE (4 KiB)
            LevelFmt {
                virt_addr_bit_lo: 12,
                virt_addr_bit_hi: big_page_shift + 9,
                entry_size: 8,
                num_sub_levels: 0,
                is_page_table: true,
            },
        ])
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    pub enum PdeAperture {
        Invalid = 0,
        VideoMemory = 1,
        SysMemCoh = 2,
        SysMemNcoh = 3,
    }

    impl PdeAperture {
        pub const fn from_bits(v: u8) -> Self {
            match v & 3 {
                1 => Self::VideoMemory,
                2 => Self::SysMemCoh,
                3 => Self::SysMemNcoh,
                _ => Self::Invalid,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    pub enum PdeSize {
        Full = 0,
        Half = 1,
        Quarter = 2,
        Eighth = 3,
    }

    impl PdeSize {
        pub const fn from_bits(v: u8) -> Self {
            match v & 3 {
                1 => Self::Half,
                2 => Self::Quarter,
                3 => Self::Eighth,
                _ => Self::Full,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PdeMultiParams {
        pub aperture_big: PdeAperture,
        pub size: PdeSize,
        pub addr_big: u64,
        pub vol_big: bool,
        pub aperture_small: PdeAperture,
        pub vol_small: bool,
        pub addr_small: u64,
    }

    /// Exact `_nv040765rm` (`gmmuFmtInitPdeMulti_GM10X`) 8-byte dual PDE encoder.
    /// - `APERTURE_BIG`: bits `1:0`
    /// - `SIZE`: bits `3:2`
    /// - `ADDRESS_BIG_SYS`: bits `31:4` (phys >> 12); `ADDRESS_BIG_VID`: bits `28:4`
    /// - `APERTURE_SMALL`: bits `33:32`
    /// - `VOL_SMALL`: bit `34`
    /// - `VOL_BIG`: bit `35`
    /// - `ADDRESS_SMALL_SYS`: bits `63:36` (phys >> 12); `ADDRESS_SMALL_VID`: bits `60:36`
    pub const fn encode_pde_multi(p: PdeMultiParams) -> u64 {
        let big_mask: u64 = match p.aperture_big {
            PdeAperture::VideoMemory => 0x01ff_ffff, // 25 bits (28:4)
            _ => 0x0fff_ffff,                        // 28 bits (31:4)
        };
        let small_mask: u64 = match p.aperture_small {
            PdeAperture::VideoMemory => 0x01ff_ffff, // 25 bits (60:36)
            _ => 0x0fff_ffff,                        // 28 bits (63:36)
        };
        let mut raw: u64 = 0;
        raw |= (p.aperture_big as u64) & 0x3;
        raw |= ((p.size as u64) & 0x3) << 2;
        raw |= ((p.addr_big >> 12) & big_mask) << 4;
        raw |= ((p.aperture_small as u64) & 0x3) << 32;
        raw |= (p.vol_small as u64) << 34;
        raw |= (p.vol_big as u64) << 35;
        raw |= ((p.addr_small >> 12) & small_mask) << 36;
        raw
    }

    pub const fn decode_pde_multi(raw: u64) -> PdeMultiParams {
        let aperture_big = PdeAperture::from_bits((raw & 0x3) as u8);
        let size = PdeSize::from_bits(((raw >> 2) & 0x3) as u8);
        let big_mask: u64 = match aperture_big {
            PdeAperture::VideoMemory => 0x01ff_ffff,
            _ => 0x0fff_ffff,
        };
        let addr_big = ((raw >> 4) & big_mask) << 12;
        let aperture_small = PdeAperture::from_bits(((raw >> 32) & 0x3) as u8);
        let vol_small = ((raw >> 34) & 1) != 0;
        let vol_big = ((raw >> 35) & 1) != 0;
        let small_mask: u64 = match aperture_small {
            PdeAperture::VideoMemory => 0x01ff_ffff,
            _ => 0x0fff_ffff,
        };
        let addr_small = ((raw >> 36) & small_mask) << 12;
        PdeMultiParams {
            aperture_big,
            size,
            addr_big,
            vol_big,
            aperture_small,
            vol_small,
            addr_small,
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    pub enum PteAperture {
        VideoMemory = 0,
        Peer = 1,
        SysMemCoh = 2,
        SysMemNcoh = 3,
    }

    impl PteAperture {
        pub const fn from_bits(v: u8) -> Self {
            match v & 3 {
                1 => Self::Peer,
                2 => Self::SysMemCoh,
                3 => Self::SysMemNcoh,
                _ => Self::VideoMemory,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PteParams {
        pub valid: bool,
        pub privilege: bool,
        pub read_only: bool,
        pub encrypted: bool,
        pub phys_addr: u64,
        pub peer_id: u8,
        pub volatile: bool,
        pub aperture: PteAperture,
        pub lock: bool,
        pub kind: u8,
        pub comptagline: u32,
        pub read_disable: bool,
        pub write_disable: bool,
    }

    /// Exact `_nv040780rm` (`gmmuFmtInitPte_GM10X`) 8-byte PTE encoder.
    /// - `VALID`: bit 0, `PRIVILEGE`: bit 1, `READ_ONLY`: bit 2, `ENCRYPTED`: bit 3
    /// - `ADDRESS_SYS`: bits `31:4` (phys >> 12); `ADDRESS_VID`: bits `28:4`, `VID_PEER`: bits `31:29`
    /// - `VOL`: bit 32, `APERTURE`: bits `34:33`, `LOCK`: bit 35
    /// - `KIND`: bits `43:36`, `COMPTAGLINE`: bits `60:44` (17 bits), `READ_DISABLE`: bit 62, `WRITE_DISABLE`: bit 63
    pub const fn encode_pte(p: PteParams) -> u64 {
        let mut raw: u64 = 0;
        raw |= p.valid as u64;
        raw |= (p.privilege as u64) << 1;
        raw |= (p.read_only as u64) << 2;
        raw |= (p.encrypted as u64) << 3;
        match p.aperture {
            PteAperture::VideoMemory | PteAperture::Peer => {
                raw |= ((p.phys_addr >> 12) & 0x01ff_ffff) << 4;
                raw |= ((p.peer_id as u64) & 0x7) << 29;
            }
            PteAperture::SysMemCoh | PteAperture::SysMemNcoh => {
                raw |= ((p.phys_addr >> 12) & 0x0fff_ffff) << 4;
            }
        }
        raw |= (p.volatile as u64) << 32;
        raw |= ((p.aperture as u64) & 0x3) << 33;
        raw |= (p.lock as u64) << 35;
        raw |= (p.kind as u64) << 36;
        raw |= ((p.comptagline as u64) & 0x1_ffff) << 44;
        raw |= (p.read_disable as u64) << 62;
        raw |= (p.write_disable as u64) << 63;
        raw
    }

    pub const fn decode_pte(raw: u64) -> PteParams {
        let aperture = PteAperture::from_bits(((raw >> 33) & 0x3) as u8);
        let (phys_addr, peer_id) = match aperture {
            PteAperture::VideoMemory | PteAperture::Peer => {
                (((raw >> 4) & 0x01ff_ffff) << 12, ((raw >> 29) & 0x7) as u8)
            }
            PteAperture::SysMemCoh | PteAperture::SysMemNcoh => {
                (((raw >> 4) & 0x0fff_ffff) << 12, 0)
            }
        };
        PteParams {
            valid: (raw & 1) != 0,
            privilege: ((raw >> 1) & 1) != 0,
            read_only: ((raw >> 2) & 1) != 0,
            encrypted: ((raw >> 3) & 1) != 0,
            phys_addr,
            peer_id,
            volatile: ((raw >> 32) & 1) != 0,
            aperture,
            lock: ((raw >> 35) & 1) != 0,
            kind: ((raw >> 36) & 0xff) as u8,
            comptagline: ((raw >> 44) & 0x1_ffff) as u32,
            read_disable: ((raw >> 62) & 1) != 0,
            write_disable: ((raw >> 63) & 1) != 0,
        }
    }

    /// GM20X sparse PTE encoding (`VALID=0`, `VOL=1`, `_nv040752rm`).
    /// On GM107/GM108 (`_nv040750rm`), sparse is not supported and returns `NV_ERR_NOT_SUPPORTED`.
    pub const fn encode_sparse_pte(chip: ChipId) -> Result<u64, NvStatus> {
        if !supports_sparse(chip) {
            return Err(NvStatus(0x56));
        }
        Ok(1u64 << 32)
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct VaWalkV1 {
        pub pde_index: u32,
        pub big_pte_index: u32,
        pub small_pte_index: u32,
        pub big_page_offset: u32,
        pub small_page_offset: u32,
    }

    /// Walk a 40-bit Maxwell VA into PDE / Big-PTE / Small-PTE indices.
    pub const fn walk_va(va: u64, big_page_shift: u8) -> Result<VaWalkV1, NvStatus> {
        if big_page_shift != 16 && big_page_shift != 17 {
            return Err(NvStatus(0x1f));
        }
        if (va >> 40) != 0 {
            return Err(NvStatus(0x1f));
        }
        let pde_shift = big_page_shift + 10;
        let pde_index = ((va >> pde_shift) & ((1u64 << (40 - pde_shift)) - 1)) as u32;
        let big_pte_index = ((va >> big_page_shift) & 0x3ff) as u32;
        let small_bits = (big_page_shift + 10) - 12;
        let small_pte_index = ((va >> 12) & ((1u64 << small_bits) - 1)) as u32;
        let big_page_offset = (va & ((1u64 << big_page_shift) - 1)) as u32;
        let small_page_offset = (va & 0xfff) as u32;
        Ok(VaWalkV1 {
            pde_index,
            big_pte_index,
            small_pte_index,
            big_page_offset,
            small_page_offset,
        })
    }

    /// Instance block PDB words at `inst + 0x200` / `inst + 0x204` (`_nv040835rm` / `_nv040836rm`)
    /// and VA limit at `inst + 0x208` (`_nv040839rm`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct InstBlkPdbV1 {
        pub word_200: u32,
        pub word_204: u32,
        pub va_limit_208: u64,
    }

    pub const fn encode_inst_pdb(
        chip: ChipId,
        pdb_phys: u64,
        aperture: PdeAperture,
        volatile: bool,
        big_page_64k: bool,
        va_base: u64,
        va_limit: u64,
    ) -> InstBlkPdbV1 {
        let ap_bits = match aperture {
            PdeAperture::VideoMemory => 0u32,
            PdeAperture::SysMemCoh => 2u32,
            PdeAperture::SysMemNcoh => 3u32,
            PdeAperture::Invalid => 0u32,
        };
        let mut word_200 = ((pdb_phys as u32) & 0xffff_f000) | ((volatile as u32) << 2) | ap_bits;
        if chip.is_maxwell_gen2() && big_page_64k {
            // Exact `_nv040836rm`: GM20X per-VASpace 64K big page size at bit 11.
            word_200 |= 1 << 11;
        }
        let word_204 = ((pdb_phys >> 32) & 0xff) as u32;
        // Exact `_nv040839rm`: 40-bit VA limit encoded at inst + 0x208.
        let va_limit_208 = ((va_limit.wrapping_sub(va_base)) & 0x00ff_ffff_f000) | 0xfff;
        InstBlkPdbV1 {
            word_200,
            word_204,
            va_limit_208,
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct TlbInvalidateParams {
        pub pdb_phys: u64,
        pub pdb_is_sysmem: bool,
        pub all_va: bool,
        pub all_pdb: bool,
        pub hubtlb_only: bool,
        pub sys_membar: bool,
        pub ack_type: u8,
    }

    /// Exact `_nv040940rm` + `_nv040663rm` Maxwell TLB invalidation MMIO trace. The final poll
    /// waits for `PRI_FIFO_EMPTY` (bit 15) to be set, which is also what an idle MMU reads.
    /// The caller waits for [`invalidate_space`] first (`_nv040639rm`).
    /// Note: Maxwell writes ONLY `0x100cb8` (`NV_PFB_PRI_MMU_INVALIDATE_PDB`),
    /// never `0x100cec` (which was introduced on Pascal).
    pub fn encode_tlb_invalidate_mmio(p: TlbInvalidateParams) -> [MmioOp; 3] {
        let pdb_val = (((p.pdb_phys >> 12) as u32) << 4) | ((p.pdb_is_sysmem as u32) << 1);
        let mut inv_val: u32 = 1u32 << 31; // TRIGGER
        if p.all_va {
            inv_val |= 1 << 0;
        }
        if p.all_pdb {
            inv_val |= 1 << 1;
        }
        if p.hubtlb_only {
            inv_val |= 1 << 2;
        }
        if p.sys_membar {
            inv_val |= 1 << 6;
        }
        inv_val |= ((p.ack_type as u32) & 0x3) << 7;
        [
            MmioOp::Write32 {
                reg: NV_PFB_PRI_MMU_INVALIDATE_PDB,
                val: pdb_val,
            },
            MmioOp::Write32 {
                reg: NV_PFB_PRI_MMU_INVALIDATE,
                val: inv_val,
            },
            MmioOp::Poll32 {
                reg: NV_PFB_PRI_MMU_CTRL,
                mask: MMU_CTRL_PRI_FIFO_EMPTY,
                expect: MMU_CTRL_PRI_FIFO_EMPTY,
            },
        ]
    }
}

/// Pascal MMU v2 (`GP100`–`GP108`) 5-level 49-bit VA page table formats, walker,
/// instance-block PDB, TLB invalidation, and `0xb069` (`MAXWELL_FAULT_BUFFER_A`)
/// single-queue fault buffer handling vs Volta.
///
/// REA symbols in `nv-kernel.o_binary` (580.178.04):
/// - `_nv040785rm`: `gmmuFmtIsVersionSupported_GP10X` (`version == 2`)
/// - `_nv040762rm`: `gmmuFmtInitLevels_GP10X` (6 levels, 49-bit VA)
/// - `_nv040768rm`: `gmmuFmtInitPde_GP10X` (8-byte single PDE3/2/1)
/// - `_nv040766rm`: `gmmuFmtInitPdeMulti_GP10X` (16-byte dual PDE0)
/// - `_nv040781rm`: `gmmuFmtInitPte_GP10X` (8-byte PTE)
/// - `_nv040837rm`: `gmmuInstBlkInitPdb_GP10X`
/// - `_nv040840rm`: `gmmuInstBlkInitVaLimit_GP10X`
/// - `_nv040941rm`: `gmmuInvalidateTlbPdb_GP10X` (`0x100cb8` + `0x100cec`)
/// - `_nv040696rm`: `gmmuEnableFaultIntr_GP10X` (`0x160 = 0x200`, queue 1 only)
/// - `_nv040684rm`: `gmmuDisableFaultIntr_GP10X` (`0x180 = 0x200`, queue 1 only)
pub mod mmu_v2_pascal {
    use super::MmioOp;
    use nv_rs_abi::NvStatus;

    pub const NV_PFB_PRI_MMU_CTRL: u32 = 0x0010_0c80;
    pub const NV_PFB_PRI_MMU_INVALIDATE_PDB: u32 = 0x0010_0cb8;
    pub const NV_PFB_PRI_MMU_INVALIDATE: u32 = 0x0010_0cbc;
    pub const NV_PFB_PRI_MMU_INVALIDATE_UPPER_PDB: u32 = 0x0010_0cec;
    /// `NV_PFB_PRI_MMU_CTRL_PRI_FIFO_SPACE` (23:16): room for a new invalidate.
    pub const MMU_CTRL_PRI_FIFO_SPACE: u32 = 0x00ff_0000;
    /// `NV_PFB_PRI_MMU_CTRL_PRI_FIFO_EMPTY` (15): 1 once the invalidates sent are done. An
    /// idle P100 reads `0x0020_8001` (space 0x20, empty set).
    pub const MMU_CTRL_PRI_FIFO_EMPTY: u32 = 1 << 15;

    /// A TLB invalidate may be sent: the PRI FIFO has space (as nouveau's
    /// `gf100_vmm_invalidate` and NVIDIA's open RM wait before the writes).
    pub const fn invalidate_space(ctrl: u32) -> bool {
        ctrl != u32::MAX && ctrl & MMU_CTRL_PRI_FIFO_SPACE != 0
    }

    /// The invalidates sent are done: the PRI FIFO is empty again (`PRI_FIFO_EMPTY` set, as
    /// nouveau waits for after the trigger).
    pub const fn invalidate_done(ctrl: u32) -> bool {
        ctrl != u32::MAX && ctrl & MMU_CTRL_PRI_FIFO_EMPTY != 0
    }

    /// Pascal fault interrupt control via `NV_PMC_INTR_EN_SET(0)` / `NV_PMC_INTR_EN_CLEAR(0)`
    /// (`_nv040696rm` / `_nv040684rm`), vs Volta `NV_PFB_PRI_MMU_FAULT_BUFFER_*` (`0x100a2c`/`0x100a34`).
    pub const NV_PMC_INTR_EN_SET_0: u32 = 0x0000_0160;
    pub const NV_PMC_INTR_EN_CLEAR_0: u32 = 0x0000_0180;
    pub const NV_PMC_INTR_REPLAYABLE_FAULT_BIT: u32 = 0x0000_0200;
    pub const MAXWELL_FAULT_BUFFER_A_CLASS: u32 = 0xb069;
    pub const PASCAL_FAULT_QUEUE_REPLAYABLE: u32 = 1;

    /// Exact `_nv040785rm`: Pascal supports MMU version 2.
    pub const fn is_version_supported(version: u32) -> bool {
        version == 2
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct LevelFmt {
        pub virt_addr_bit_lo: u8,
        pub virt_addr_bit_hi: u8,
        pub entry_size: u8,
        pub num_sub_levels: u8,
        pub is_page_table: bool,
    }

    /// One 2 MiB Pascal BAR1 page-table span backed by owned VRAM.
    ///
    /// The caller must zero all five table pages before writing the returned
    /// entries. Unused directory slots and PTEs must remain invalid.
    pub struct Bar1VramSpan {
        table: u64,
        data: u64,
        pages: u16,
    }

    impl Bar1VramSpan {
        pub const PAGE: u64 = 0x1000;
        pub const VA: u64 = 0x20_0000;
        pub const TABLE_BYTES: u64 = 5 * Self::PAGE;

        pub fn new(table: u64, data: u64, bytes: u64) -> Option<Self> {
            if table == 0
                || data == 0
                || bytes == 0
                || bytes > Self::VA
                || (table | data | bytes) & (Self::PAGE - 1) != 0
            {
                return None;
            }
            let table_end = table.checked_add(Self::TABLE_BYTES)?;
            let data_end = data.checked_add(bytes)?;
            if table_end > 1 << 37 || data_end > 1 << 37 || (table < data_end && data < table_end) {
                return None;
            }
            Some(Self {
                table,
                data,
                pages: (bytes / Self::PAGE) as u16,
            })
        }

        pub fn directories(&self) -> [(u64, u64); 4] {
            let single = |page| {
                encode_pde_single(PdeSingleParams {
                    aperture: Aperture::VideoMemory,
                    volatile: false,
                    addr: self.table + page * Self::PAGE,
                })
            };
            let dual = encode_pde_multi(PdeMultiParams {
                aperture_big: Aperture::Invalid,
                vol_big: false,
                addr_big: 0,
                aperture_small: Aperture::VideoMemory,
                vol_small: false,
                addr_small: self.table + 4 * Self::PAGE,
            });
            // VA = 2 MiB uses PDE0 index 1 and zero for the upper indices.
            [
                (0, single(1)),
                (Self::PAGE, single(2)),
                (2 * Self::PAGE, single(3)),
                (3 * Self::PAGE + 16 + 8, dual[1]),
            ]
        }

        pub fn pte(&self, index: u16) -> Option<(u64, u64)> {
            if index >= self.pages {
                return None;
            }
            let page = u64::from(index);
            let word = encode_pte(PteParams {
                valid: true,
                aperture: Aperture::VideoMemory,
                volatile: false,
                encrypted: false,
                privilege: false,
                read_only: false,
                atomic_disable: true,
                phys_addr: self.data + page * Self::PAGE,
                peer_id: 0,
                comptagline: 0,
                kind: 0,
            });
            // GP100 PTE aperture 0 selects VRAM; its PDE aperture is 1.
            // See Nouveau's gp100_vmm_valid and gf100_vmm_aper.
            Some((4 * Self::PAGE + 8 * page, word & !(3 << 1)))
        }
    }

    /// Exact `_nv040762rm` (`gmmuFmtInitLevels_GP10X`): 6 levels covering 49-bit VA.
    pub const fn init_levels_gp10x() -> [LevelFmt; 6] {
        [
            // Level 0: PDE3 (bits 48:47)
            LevelFmt {
                virt_addr_bit_lo: 47,
                virt_addr_bit_hi: 48,
                entry_size: 8,
                num_sub_levels: 1,
                is_page_table: false,
            },
            // Level 1: PDE2 (bits 46:38)
            LevelFmt {
                virt_addr_bit_lo: 38,
                virt_addr_bit_hi: 46,
                entry_size: 8,
                num_sub_levels: 1,
                is_page_table: false,
            },
            // Level 2: PDE1 (bits 37:29)
            LevelFmt {
                virt_addr_bit_lo: 29,
                virt_addr_bit_hi: 37,
                entry_size: 8,
                num_sub_levels: 1,
                is_page_table: false,
            },
            // Level 3: PDE0 / 2M PTE (bits 28:21, 16-byte dual PDE)
            LevelFmt {
                virt_addr_bit_lo: 21,
                virt_addr_bit_hi: 28,
                entry_size: 16,
                num_sub_levels: 2,
                is_page_table: true,
            },
            // Level 4: 64K Big PTE (bits 20:16)
            LevelFmt {
                virt_addr_bit_lo: 16,
                virt_addr_bit_hi: 20,
                entry_size: 8,
                num_sub_levels: 0,
                is_page_table: true,
            },
            // Level 5: 4K Small PTE (bits 20:12)
            LevelFmt {
                virt_addr_bit_lo: 12,
                virt_addr_bit_hi: 20,
                entry_size: 8,
                num_sub_levels: 0,
                is_page_table: true,
            },
        ]
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    pub enum Aperture {
        Invalid = 0,
        VideoMemory = 1,
        SysMemCoh = 2,
        SysMemNcoh = 3,
    }

    impl Aperture {
        pub const fn from_bits(v: u8) -> Self {
            match v & 3 {
                1 => Self::VideoMemory,
                2 => Self::SysMemCoh,
                3 => Self::SysMemNcoh,
                _ => Self::Invalid,
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PdeSingleParams {
        pub aperture: Aperture,
        pub volatile: bool,
        pub addr: u64,
    }

    /// Exact `_nv040768rm` (`gmmuFmtInitPde_GP10X`) 8-byte single PDE (PDE3/2/1).
    /// - `IS_PTE`: bit 0 (`0` for PDE)
    /// - `APERTURE`: bits `2:1`
    /// - `VOL`: bit 3
    /// - `ADDR_SYS`: bits `53:8` (phys >> 12); `ADDR_VID`: bits `32:8` (phys >> 12)
    pub const fn encode_pde_single(p: PdeSingleParams) -> u64 {
        let mask: u64 = match p.aperture {
            Aperture::VideoMemory => 0x01ff_ffff, // 25 bits (32:8)
            _ => 0x3fff_ffff_ffff,                // 46 bits (53:8)
        };
        let mut raw: u64 = 0;
        raw |= ((p.aperture as u64) & 0x3) << 1;
        raw |= (p.volatile as u64) << 3;
        raw |= ((p.addr >> 12) & mask) << 8;
        raw
    }

    pub const fn decode_pde_single(raw: u64) -> PdeSingleParams {
        let aperture = Aperture::from_bits(((raw >> 1) & 0x3) as u8);
        let volatile = ((raw >> 3) & 1) != 0;
        let mask: u64 = match aperture {
            Aperture::VideoMemory => 0x01ff_ffff,
            _ => 0x3fff_ffff_ffff,
        };
        let addr = ((raw >> 8) & mask) << 12;
        PdeSingleParams {
            aperture,
            volatile,
            addr,
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PdeMultiParams {
        pub aperture_big: Aperture,
        pub vol_big: bool,
        pub addr_big: u64,
        pub aperture_small: Aperture,
        pub vol_small: bool,
        pub addr_small: u64,
    }

    /// Exact `_nv040766rm` (`gmmuFmtInitPdeMulti_GP10X`) 16-byte dual PDE0.
    /// - Word 0 (Big 64K PT, 256-byte aligned, shift 8):
    ///   `APERTURE_BIG` `2:1`, `VOL_BIG` bit 3, `ADDR_BIG_SYS` `53:4` (shift 8), `ADDR_BIG_VID` `32:4` (shift 8).
    /// - Word 1 (Small 4K PT, 4K aligned, shift 12):
    ///   `APERTURE_SMALL` `66:65` (word1 `2:1`), `VOL_SMALL` bit 67 (word1 bit 3),
    ///   `ADDR_SMALL_SYS` `117:72` (word1 `53:8`, shift 12), `ADDR_SMALL_VID` `96:72` (word1 `32:8`, shift 12).
    pub const fn encode_pde_multi(p: PdeMultiParams) -> [u64; 2] {
        let big_mask: u64 = match p.aperture_big {
            Aperture::VideoMemory => 0x1fff_ffff, // 29 bits (32:4)
            _ => 0x0003_ffff_ffff_ffff,           // 50 bits (53:4)
        };
        let small_mask: u64 = match p.aperture_small {
            Aperture::VideoMemory => 0x01ff_ffff, // 25 bits (32:8)
            _ => 0x3fff_ffff_ffff,                // 46 bits (53:8)
        };
        let mut lo: u64 = 0;
        lo |= ((p.aperture_big as u64) & 0x3) << 1;
        lo |= (p.vol_big as u64) << 3;
        lo |= ((p.addr_big >> 8) & big_mask) << 4;

        let mut hi: u64 = 0;
        hi |= ((p.aperture_small as u64) & 0x3) << 1;
        hi |= (p.vol_small as u64) << 3;
        hi |= ((p.addr_small >> 12) & small_mask) << 8;
        [lo, hi]
    }

    pub const fn decode_pde_multi(raw: [u64; 2]) -> PdeMultiParams {
        let aperture_big = Aperture::from_bits(((raw[0] >> 1) & 0x3) as u8);
        let vol_big = ((raw[0] >> 3) & 1) != 0;
        let big_mask: u64 = match aperture_big {
            Aperture::VideoMemory => 0x1fff_ffff,
            _ => 0x0003_ffff_ffff_ffff,
        };
        let addr_big = ((raw[0] >> 4) & big_mask) << 8;

        let aperture_small = Aperture::from_bits(((raw[1] >> 1) & 0x3) as u8);
        let vol_small = ((raw[1] >> 3) & 1) != 0;
        let small_mask: u64 = match aperture_small {
            Aperture::VideoMemory => 0x01ff_ffff,
            _ => 0x3fff_ffff_ffff,
        };
        let addr_small = ((raw[1] >> 8) & small_mask) << 12;
        PdeMultiParams {
            aperture_big,
            vol_big,
            addr_big,
            aperture_small,
            vol_small,
            addr_small,
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PteParams {
        pub valid: bool,
        pub aperture: Aperture,
        pub volatile: bool,
        pub encrypted: bool,
        pub privilege: bool,
        pub read_only: bool,
        pub atomic_disable: bool,
        pub phys_addr: u64,
        pub peer_id: u8,
        pub comptagline: u32,
        pub kind: u8,
    }

    /// Exact `_nv040781rm` (`gmmuFmtInitPte_GP10X`) 8-byte PTE encoder.
    /// - `VALID`: bit 0, `APERTURE`: bits `2:1`, `VOL`: bit 3, `ENCRYPTED`: bit 4
    /// - `PRIVILEGE`: bit 5, `READ_ONLY`: bit 6, `ATOMIC_DISABLE`: bit 7
    /// - `ADDR_SYS`: bits `53:8` (shift 12); `ADDR_VID`: bits `32:8` (shift 12), `PEER`: bits `35:33`
    /// - `COMPTAGLINE`: bits `53:36` (18 bits, when VID/PEER), `KIND`: bits `63:56`
    pub const fn encode_pte(p: PteParams) -> u64 {
        let mut raw: u64 = 0;
        raw |= p.valid as u64;
        raw |= ((p.aperture as u64) & 0x3) << 1;
        raw |= (p.volatile as u64) << 3;
        raw |= (p.encrypted as u64) << 4;
        raw |= (p.privilege as u64) << 5;
        raw |= (p.read_only as u64) << 6;
        raw |= (p.atomic_disable as u64) << 7;
        match p.aperture {
            Aperture::VideoMemory => {
                raw |= ((p.phys_addr >> 12) & 0x01ff_ffff) << 8;
                raw |= ((p.peer_id as u64) & 0x7) << 33;
                raw |= ((p.comptagline as u64) & 0x3_ffff) << 36;
            }
            _ => {
                raw |= ((p.phys_addr >> 12) & 0x3fff_ffff_ffff) << 8;
            }
        }
        raw |= (p.kind as u64) << 56;
        raw
    }

    pub const fn decode_pte(raw: u64) -> PteParams {
        let aperture = Aperture::from_bits(((raw >> 1) & 0x3) as u8);
        let (phys_addr, peer_id, comptagline) = match aperture {
            Aperture::VideoMemory => (
                ((raw >> 8) & 0x01ff_ffff) << 12,
                ((raw >> 33) & 0x7) as u8,
                ((raw >> 36) & 0x3_ffff) as u32,
            ),
            _ => ((((raw >> 8) & 0x3fff_ffff_ffff) << 12), 0, 0),
        };
        PteParams {
            valid: (raw & 1) != 0,
            aperture,
            volatile: ((raw >> 3) & 1) != 0,
            encrypted: ((raw >> 4) & 1) != 0,
            privilege: ((raw >> 5) & 1) != 0,
            read_only: ((raw >> 6) & 1) != 0,
            atomic_disable: ((raw >> 7) & 1) != 0,
            phys_addr,
            peer_id,
            comptagline,
            kind: ((raw >> 56) & 0xff) as u8,
        }
    }

    /// Pascal sparse PTE (`VALID=0`, `VOL=1`).
    pub const fn encode_sparse_pte() -> u64 {
        1u64 << 3
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct VaWalkV2 {
        pub pde3: u32,
        pub pde2: u32,
        pub pde1: u32,
        pub pde0: u32,
        pub pte_64k: u32,
        pub pte_4k: u32,
    }

    /// Walk a 49-bit Pascal VA across all 5 levels.
    pub const fn walk_va(va: u64) -> Result<VaWalkV2, NvStatus> {
        if (va >> 49) != 0 {
            return Err(NvStatus(0x1f));
        }
        Ok(VaWalkV2 {
            pde3: ((va >> 47) & 0x3) as u32,
            pde2: ((va >> 38) & 0x1ff) as u32,
            pde1: ((va >> 29) & 0x1ff) as u32,
            pde0: ((va >> 21) & 0xff) as u32,
            pte_64k: ((va >> 16) & 0x1f) as u32,
            pte_4k: ((va >> 12) & 0x1ff) as u32,
        })
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct InstBlkPdbV2 {
        pub word_200: u32,
        pub word_204: u32,
        pub va_limit_208: u64,
    }

    /// Exact `_nv040837rm` + `_nv040840rm` Pascal instance-block PDB & 49-bit VA limit.
    /// Sets bit 10 (`VER2` MMU format), `0x30` (ATS/priv), and bit 11 (64K big page).
    pub const fn encode_inst_pdb(
        pdb_phys: u64,
        aperture: Aperture,
        volatile: bool,
        big_page_64k: bool,
        va_base: u64,
        va_limit: u64,
    ) -> InstBlkPdbV2 {
        let ap_bits = match aperture {
            Aperture::VideoMemory => 0u32,
            Aperture::SysMemCoh => 2u32,
            Aperture::SysMemNcoh => 3u32,
            Aperture::Invalid => 0u32,
        };
        let mut word_200 = ((pdb_phys as u32) & 0xffff_f000)
            | ((volatile as u32) << 2)
            | ap_bits
            | (1 << 10) // NV_RAMIN_PAGE_DIR_BASE_VER2
            | 0x30;
        if big_page_64k {
            word_200 |= 1 << 11;
        }
        let word_204 = (pdb_phys >> 32) as u32;
        let va_limit_208 = (va_limit.wrapping_sub(va_base)) | 0xfff;
        InstBlkPdbV2 {
            word_200,
            word_204,
            va_limit_208,
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct TlbInvalidateParams {
        pub pdb_phys: u64,
        pub pdb_is_sysmem: bool,
        pub all_va: bool,
        pub all_pdb: bool,
        pub replay_mode: u8,
        pub sys_membar: bool,
        pub ack_type: u8,
        pub cache_level: u8,
    }

    /// Exact `_nv040941rm` + `_nv040663rm` Pascal TLB invalidation MMIO trace.
    /// Writes BOTH `0x100cb8` (`INVALIDATE_PDB`) and `0x100cec` (`INVALIDATE_UPPER_PDB`).
    pub fn encode_tlb_invalidate_mmio(p: TlbInvalidateParams) -> [MmioOp; 4] {
        let pdb_lo = (((p.pdb_phys >> 12) as u32) << 4) | ((p.pdb_is_sysmem as u32) << 1);
        let pdb_hi = ((p.pdb_phys >> 40) as u32) & 0x000f_ffff;
        let mut inv_val: u32 = 1u32 << 31; // TRIGGER
        if p.all_va {
            inv_val |= 1 << 0;
        }
        if p.all_pdb {
            inv_val |= 1 << 1;
        }
        inv_val |= ((p.replay_mode as u32) & 0x7) << 3;
        if p.sys_membar {
            inv_val |= 1 << 6;
        }
        inv_val |= ((p.ack_type as u32) & 0x3) << 7;
        inv_val |= ((p.cache_level as u32) & 0x7) << 24;
        [
            MmioOp::Write32 {
                reg: NV_PFB_PRI_MMU_INVALIDATE_PDB,
                val: pdb_lo,
            },
            MmioOp::Write32 {
                reg: NV_PFB_PRI_MMU_INVALIDATE_UPPER_PDB,
                val: pdb_hi,
            },
            MmioOp::Write32 {
                reg: NV_PFB_PRI_MMU_INVALIDATE,
                val: inv_val,
            },
            MmioOp::Poll32 {
                reg: NV_PFB_PRI_MMU_CTRL,
                mask: MMU_CTRL_PRI_FIFO_EMPTY,
                expect: MMU_CTRL_PRI_FIFO_EMPTY,
            },
        ]
    }

    /// Exact `_nv040696rm` / `_nv040684rm`: Pascal enables/disables replayable fault
    /// interrupts via `NV_PMC_INTR_EN_SET(0)` (`0x160`) / `NV_PMC_INTR_EN_CLEAR(0)` (`0x180`)
    /// with bit 9 (`0x200`), and ONLY for queue index 1 (returns `0x1f` INVALID_ARGUMENT otherwise).
    pub const fn fault_intr_mmio(queue: u32, enable: bool) -> Result<MmioOp, NvStatus> {
        if queue != PASCAL_FAULT_QUEUE_REPLAYABLE {
            return Err(NvStatus(0x1f)); // Exact _nv040696rm / _nv040684rm return status
        }
        Ok(MmioOp::Write32 {
            reg: if enable {
                NV_PMC_INTR_EN_SET_0
            } else {
                NV_PMC_INTR_EN_CLEAR_0
            },
            val: NV_PMC_INTR_REPLAYABLE_FAULT_BIT,
        })
    }

    /// 32-byte Pascal `MAXWELL_FAULT_BUFFER_A` (`0xb069`) entry decoded per `clb069.h`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PascalFaultEntry {
        pub inst_ptr: u64,
        pub inst_aperture: u8,
        pub fault_addr: u64,
        pub timestamp: u64,
        pub engine_id: u16,
        pub fault_type: u8,
        pub access_type: u8,
        pub client_id: u8,
        pub client_type: u8,
        pub gpc_id: u8,
        pub valid: bool,
    }

    impl PascalFaultEntry {
        pub const fn decode(words: [u32; 8]) -> Self {
            let inst_lo = (words[0] & 0xffff_f000) as u64;
            let inst_hi = (words[1] as u64) << 32;
            let inst_aperture = ((words[0] >> 8) & 0x3) as u8;
            let fault_addr = ((words[2] & 0xffff_f000) as u64) | ((words[3] as u64) << 32);
            let timestamp = (words[4] as u64) | ((words[5] as u64) << 32);
            let engine_id = (words[6] & 0x1ff) as u16;
            let w7 = words[7];
            Self {
                inst_ptr: inst_lo | inst_hi,
                inst_aperture,
                fault_addr,
                timestamp,
                engine_id,
                fault_type: (w7 & 0x1f) as u8,
                access_type: ((w7 >> 16) & 0xf) as u8,
                client_id: ((w7 >> 8) & 0x7f) as u8,
                client_type: ((w7 >> 20) & 0x1) as u8,
                gpc_id: ((w7 >> 24) & 0x1f) as u8,
                valid: (w7 & 0x8000_0000) != 0,
            }
        }
    }
}

/// Maxwell & Pascal Pre-GSP Boot: ACR WPR/LSFM bootstrap, PMU/SEC2 falcon reset &
/// IMEM/DMEM transfer, and GR/FECS/GPCCS netlist & golden context creation.
///
/// REA symbols in `nv-kernel.o_binary` (580.178.04):
/// - `OBJACR` (`_nv005947rm`): `_nv016915rm` (GM10X NOT_SUPPORTED `0x56`),
///   `_nv016827rm` (GM20X PMU bundle `0x11432b8`), `_nv016828rm` (GP100 PMU bundle `0x1143290`),
///   `_nv016888rm` (GP102..GP108 SEC2 bundle `0x1143150`)
/// - `OBJPMU` (`_nv006032rm +0x78`): `_nv052249rm` (GM107..GP100 `0x56`),
///   `_nv052252rm` (GP102..GP108 `0x10a3c0` + 10 readbacks)
/// - `OBJFLCN` (`_nv005876rm +0x1e0`): `_nv028456rm` (`+0x1c0`/`+0x1c4` DMEM, `0x01000000` AINCW)
pub mod pre_gsp_boot {
    use super::chip::{profile_for_chip, AcrFalconTarget, ChipId};
    use super::MmioOp;
    use nv_rs_abi::NvStatus;

    pub const NV_PMC_ENABLE: u32 = 0x0000_0200;
    pub const NV_PMC_ENABLE_PMU_BIT: u32 = 1 << 13;

    pub const PMU_FALCON_BASE: u32 = 0x0010_a000;
    pub const SEC2_FALCON_BASE: u32 = 0x0008_7000;
    pub const FECS_FALCON_BASE: u32 = 0x0040_9000;
    pub const GPCCS_FALCON_BASE: u32 = 0x0041_a000;

    pub const NV_PPWR_FALCON_ENGINE: u32 = 0x0010_a3c0;

    // Falcon register offsets (`_nv028456rm`)
    pub const FALCON_CPUCTL: u32 = 0x100;
    pub const FALCON_BOOTVEC: u32 = 0x104;
    pub const FALCON_DMACTL: u32 = 0x10c;
    pub const FALCON_IMEMC_BASE: u32 = 0x180;
    pub const FALCON_IMEMD_BASE: u32 = 0x184;
    pub const FALCON_IMEMT_BASE: u32 = 0x188;
    pub const FALCON_DMEMC_BASE: u32 = 0x1c0;
    pub const FALCON_DMEMD_BASE: u32 = 0x1c4;
    pub const FALCON_MEMC_AINCW: u32 = 0x0100_0000;
    pub const FALCON_MEMC_AINCR: u32 = 0x0200_0000;
    pub const FALCON_MEMC_SECURE: u32 = 0x1000_0000;

    // MMU VPR/WPR registers (`_nv016745rm`/`_nv016948rm`):
    // 0x100cd0 is VPR_INFO; 0x100cd4 is self-indexed WPR_INFO (write index&0xf, read data).
    pub const NV_PFB_PRI_MMU_VPR_INFO: u32 = 0x0010_0cd0;
    pub const NV_PFB_PRI_MMU_WPR_INFO: u32 = 0x0010_0cd4;
    pub const NV_PFB_PRI_MMU_WPR_INFO_INDEX: u32 = NV_PFB_PRI_MMU_WPR_INFO;
    pub const NV_PFB_PRI_MMU_WPR_INFO_DATA: u32 = NV_PFB_PRI_MMU_WPR_INFO;
    pub const WPR_INFO_INDEX_ALLOW_READ: u32 = 0;
    pub const WPR_INFO_INDEX_ALLOW_WRITE: u32 = 1;
    pub const WPR_INFO_INDEX_WPR1_ADDR_LO: u32 = 2;
    pub const WPR_INFO_INDEX_WPR1_ADDR_HI: u32 = 3;

    // FECS / GPCCS golden context registers
    pub const NV_PGRAPH_PRI_FECS_CTXSW_MAILBOX_0: u32 = 0x0040_9040;
    pub const NV_PGRAPH_PRI_FECS_CTXSW_MAILBOX_1: u32 = 0x0040_9044;
    pub const NV_PGRAPH_PRI_FECS_METHOD_DATA: u32 = 0x0040_9500;
    pub const NV_PGRAPH_PRI_FECS_METHOD_PUSH: u32 = 0x0040_9504;
    pub const FECS_METHOD_WFI_GOLDEN_SAVE: u32 = 0x0000_0009;
    pub const FECS_METHOD_DISCOVER_IMAGE_SIZE: u32 = 0x0000_0010;
    pub const FECS_METHOD_DISCOVER_ZCULL_IMAGE_SIZE: u32 = 0x0000_0016;
    pub const FECS_METHOD_DISCOVER_PM_IMAGE_SIZE: u32 = 0x0000_0025;
    pub const FECS_METHOD_GOLDEN_IMAGE_SAVE: u32 = 0x0000_0004;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct AcrBootstrapPlan {
        pub target: AcrFalconTarget,
        pub falcon_base: u32,
        pub bundle_offset: u32,
        pub lsfm_falcon_mask: u32,
    }

    /// Resolve ACR bootstrap plan for Maxwell/Pascal (`OBJACR` `_nv005947rm`).
    /// Returns `NV_ERR_NOT_SUPPORTED` (`0x56`) on GM107/GM108 (`_nv016915rm`).
    pub fn acr_bootstrap_plan(chip: ChipId) -> Result<AcrBootstrapPlan, NvStatus> {
        let p = profile_for_chip(chip);
        match p.acr_target {
            AcrFalconTarget::None => Err(NvStatus(0x56)),
            AcrFalconTarget::Pmu => Ok(AcrBootstrapPlan {
                target: AcrFalconTarget::Pmu,
                falcon_base: PMU_FALCON_BASE,
                bundle_offset: p.acr_bundle_offset,
                // FECS (bit 0), GPCCS (bit 1), PMU (bit 2)
                lsfm_falcon_mask: 0x07,
            }),
            AcrFalconTarget::Sec2 => Ok(AcrBootstrapPlan {
                target: AcrFalconTarget::Sec2,
                falcon_base: SEC2_FALCON_BASE,
                bundle_offset: p.acr_bundle_offset,
                // FECS (bit 0), GPCCS (bit 1), PMU (bit 2), SEC2 (bit 7)
                lsfm_falcon_mask: 0x87,
            }),
        }
    }

    /// Encode WPR1 region query via self-indexed `NV_PFB_PRI_MMU_WPR_INFO` (`0x100cd4`,
    /// REA `_nv016745rm`/`_nv016948rm`). Full bounds/access decoding is
    /// `acr_wpr_region::read_region`; register `0x100cd0` is VPR.
    pub fn encode_wpr_query_mmio() -> [MmioOp; 4] {
        [
            MmioOp::Write32 {
                reg: NV_PFB_PRI_MMU_WPR_INFO,
                val: WPR_INFO_INDEX_WPR1_ADDR_LO,
            },
            MmioOp::Read32 {
                reg: NV_PFB_PRI_MMU_WPR_INFO,
            },
            MmioOp::Write32 {
                reg: NV_PFB_PRI_MMU_WPR_INFO,
                val: WPR_INFO_INDEX_WPR1_ADDR_HI,
            },
            MmioOp::Read32 {
                reg: NV_PFB_PRI_MMU_WPR_INFO,
            },
        ]
    }

    /// Decodes `(start, end_inclusive)` bytes from raw `NV_PFB_PRI_MMU_WPR_INFO` (`0x100cd4`)
    /// `ADDR_LO` (`index=2`) and `ADDR_HI` (`index=3`) words (`_nv016745rm`).
    pub const fn decode_wpr_bounds(lo_raw: u32, hi_raw: u32) -> Option<(u64, u64)> {
        if (lo_raw & 0xf) != WPR_INFO_INDEX_WPR1_ADDR_LO
            || (hi_raw & 0xf) != WPR_INFO_INDEX_WPR1_ADDR_HI
        {
            return None;
        }
        let start = ((lo_raw >> 4) as u64) << 12;
        let last_base = ((hi_raw >> 4) as u64) << 12;
        if start == 0 || last_base < start {
            return None;
        }
        Some((start, last_base + 0x1_ffff))
    }

    /// Discovered GR & CE runlist IDs from `NV_PTOP_DEVICE_INFO` (`0x22700`, `_nv028142rm`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct PtopRunlistDiscovery {
        pub gr_runlist: u32,
        pub ce_runlist: u32,
        pub entries_scanned: u32,
    }

    /// Parses up to 64 `NV_PTOP_DEVICE_INFO` entries (`0x22700 + i*4`, `_nv028142rm`) to
    /// extract real GR and CE runlist IDs on Maxwell/Pascal.
    pub fn parse_ptop_device_info(
        mut read32: impl FnMut(u32) -> Option<u32>,
    ) -> PtopRunlistDiscovery {
        let mut gr_runlist = 0u32;
        let mut ce_runlist = 1u32;
        let mut entries_scanned = 0u32;
        let mut current_engine_type: Option<u32> = None;
        let mut i = 0u32;
        while i < 64 {
            let Some(word) = read32(0x0002_2700 + i * 4) else {
                break;
            };
            if word == 0 || word == 0xffff_ffff || (word >> 20) == 0xbad {
                break;
            }
            entries_scanned += 1;
            let entry_type = word & 0x3;
            match entry_type {
                // ENTRY_ENGINE_TYPE (3): engine enum in bits [30:26]
                3 => {
                    current_engine_type = Some((word >> 26) & 0x1f);
                }
                // ENTRY_DATA (1): runlist_id valid when bit 28 set, runlist in bits [13:9]
                1 if (word & (1 << 28)) != 0 => {
                    let rl = (word >> 9) & 0x1f;
                    match current_engine_type {
                        Some(0) => gr_runlist = rl,     // GR
                        Some(1..=3) => ce_runlist = rl, // CE0..CE2
                        _ => {}
                    }
                }
                _ => {}
            }
            if (word & (1 << 31)) == 0 {
                current_engine_type = None;
            }
            i += 1;
        }
        PtopRunlistDiscovery {
            gr_runlist,
            ce_runlist,
            entries_scanned,
        }
    }

    /// Exact `OBJPMU` reset (`_nv006032rm +0x78`):
    /// - `GM107..GP100` (`_nv052249rm`): returns `NvStatus(0x56)` (no `0x10a3c0` PRI reset).
    /// - `GP102..GP108` (`_nv052252rm`): writes `0x10a3c0 = hold_reset ? 1 : 0` followed by
    ///   10 readbacks of `0x10a3c0` to flush the reset pulse.
    pub fn pmu_pri_reset_mmio(
        chip: ChipId,
        hold_reset: bool,
        out: &mut [MmioOp; 11],
    ) -> Result<usize, NvStatus> {
        let p = profile_for_chip(chip);
        if !p.pmu_pri_reset {
            return Err(NvStatus(0x56));
        }
        out[0] = MmioOp::Write32 {
            reg: NV_PPWR_FALCON_ENGINE,
            val: hold_reset as u32,
        };
        let mut i = 1;
        while i < 11 {
            out[i] = MmioOp::Read32 {
                reg: NV_PPWR_FALCON_ENGINE,
            };
            i += 1;
        }
        Ok(11)
    }

    /// Exact `_nv028456rm`: Falcon DMEM write sequence via `falcon_base + 0x1c0 + port*8`
    /// (`DMEMC` with `AINCW` `0x01000000`) and `falcon_base + 0x1c4 + port*8` (`DMEMD`).
    pub fn falcon_dmem_write_mmio(
        falcon_base: u32,
        port: u32,
        dmem_offset: u32,
        words: &[u32],
        out: &mut [MmioOp],
    ) -> Result<usize, NvStatus> {
        if (dmem_offset & 3) != 0 || port >= 4 || out.len() < words.len() + 1 {
            return Err(NvStatus(0x1f));
        }
        let dmemc = falcon_base + FALCON_DMEMC_BASE + port * 8;
        let dmemd = falcon_base + FALCON_DMEMD_BASE + port * 8;
        out[0] = MmioOp::Write32 {
            reg: dmemc,
            val: (dmem_offset & 0x00ff_fffc) | FALCON_MEMC_AINCW,
        };
        let mut i = 0;
        while i < words.len() {
            out[i + 1] = MmioOp::Write32 {
                reg: dmemd,
                val: words[i],
            };
            i += 1;
        }
        Ok(words.len() + 1)
    }

    /// Falcon IMEM write sequence via `falcon_base + 0x180/0x184/0x188 + port*16`.
    pub fn falcon_imem_write_mmio(
        falcon_base: u32,
        port: u32,
        imem_offset: u32,
        tag: u16,
        secure: bool,
        words: &[u32],
        out: &mut [MmioOp],
    ) -> Result<usize, NvStatus> {
        if (imem_offset & 3) != 0 || port >= 4 || out.len() < words.len() + 2 {
            return Err(NvStatus(0x1f));
        }
        let imemc = falcon_base + FALCON_IMEMC_BASE + port * 16;
        let imemd = falcon_base + FALCON_IMEMD_BASE + port * 16;
        let imemt = falcon_base + FALCON_IMEMT_BASE + port * 16;
        let mut ctrl = (imem_offset & 0x00ff_fffc) | FALCON_MEMC_AINCW;
        if secure {
            ctrl |= FALCON_MEMC_SECURE;
        }
        out[0] = MmioOp::Write32 {
            reg: imemc,
            val: ctrl,
        };
        out[1] = MmioOp::Write32 {
            reg: imemt,
            val: tag as u32,
        };
        let mut i = 0;
        while i < words.len() {
            out[i + 2] = MmioOp::Write32 {
                reg: imemd,
                val: words[i],
            };
            i += 1;
        }
        Ok(words.len() + 2)
    }

    /// Encode FECS method push for Maxwell/Pascal GR golden context discovery/creation
    /// (`NV_PGRAPH_PRI_FECS_CTXSW_MAILBOX(0)` clear -> `METHOD_DATA` -> `METHOD_PUSH` ->
    /// poll `MAILBOX(0)` non-zero).
    pub fn fecs_method_push_mmio(method: u32, data: u32) -> [MmioOp; 4] {
        [
            MmioOp::Write32 {
                reg: NV_PGRAPH_PRI_FECS_CTXSW_MAILBOX_0,
                val: 0,
            },
            MmioOp::Write32 {
                reg: NV_PGRAPH_PRI_FECS_METHOD_DATA,
                val: data,
            },
            MmioOp::Write32 {
                reg: NV_PGRAPH_PRI_FECS_METHOD_PUSH,
                val: method,
            },
            MmioOp::Read32 {
                reg: NV_PGRAPH_PRI_FECS_CTXSW_MAILBOX_0,
            },
        ]
    }

    /// Poll iterations for `exec_mmio_ops`. Matches the kernel bring-up loops
    /// (10_000 x 1 us); a poll that never matches must fail loudly, never
    /// silently continue with the last observed value.
    pub const MMIO_POLL_ITERATIONS: u32 = 10_000;

    /// Failure classes for `exec_mmio_ops`. `Register` preserves the provider's
    /// own error; `BusLost` is a `0xffff_ffff`/`0xbad*` BAR0 readback (device
    /// gone or reset); `Timeout` means the poll exhausted `MMIO_POLL_ITERATIONS`
    /// without matching.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ExecError<E> {
        Register(E),
        BusLost,
        Timeout,
    }

    /// Executes a slice of `MmioOp` against a caller-owned register provider,
    /// returning the last read value (if any). Polls are decomposed into plain
    /// `Read32` operations, so the provider never receives `Poll32`. A poll
    /// that reads a lost BAR0 (`0xffff_ffff` or `0xbad*_****`) or never reaches
    /// its condition is an error instead of a silent success with a stale
    /// readback.
    pub fn exec_mmio_ops<E: Copy>(
        mut apply: impl FnMut(MmioOp) -> Result<u32, E>,
        ops: &[MmioOp],
        mut delay_us: impl FnMut(),
    ) -> Result<u32, ExecError<E>> {
        let mut last_read = 0u32;
        for &op in ops {
            match op {
                MmioOp::Write32 { .. } => {
                    apply(op).map_err(ExecError::Register)?;
                }
                MmioOp::Read32 { .. } => {
                    last_read = apply(op).map_err(ExecError::Register)?;
                }
                MmioOp::Poll32 { reg, mask, expect } => {
                    let mut matched = false;
                    for _ in 0..MMIO_POLL_ITERATIONS {
                        let value = apply(MmioOp::Read32 { reg }).map_err(ExecError::Register)?;
                        if value == u32::MAX || value >> 20 == 0xbad {
                            return Err(ExecError::BusLost);
                        }
                        last_read = value;
                        if value & mask == expect {
                            matched = true;
                            break;
                        }
                        delay_us();
                    }
                    if !matched {
                        return Err(ExecError::Timeout);
                    }
                }
            }
        }
        Ok(last_read)
    }
}

/// Maxwell & Pascal FIFO Runlist (8-byte entries), CCSR (`0x800000`), and PBDMA/RAMFC
/// channel initialization.
///
/// REA symbols in `nv-kernel.o_binary` (580.178.04):
/// - `_nv040406rm`: `kfifoRunlistGetEntrySize_GM107` -> `8` bytes (all Maxwell & Pascal!)
/// - `_nv040407rm`: `kfifoRunlistGetEntrySize_GV100` -> `16` bytes (Volta+)
/// - `_nv040435rm`: `kfifoGetUsermodeDoorbell_GM107` -> `0x56` (no `0x810090` doorbell)
/// - `_nv028203rm`: `fifoRunlistWriteSubmit_GM107` (`0x2270` & `0x2274`)
/// - `_nv028191rm`: `fifoRunlistPollPending_GM107` (`0x2284 + runlist_id * 8` bit 20)
/// - `_nv028142rm`: `fifoRunlistPreempt_GM107` (`0x2a30 + runlist_id * 4 = 0`)
/// - `_nv028126rm`: `fifoRunlistSchedDisable_GM107` (`0x262c = 1 << runlist_id`)
/// - `_nv027684rm`: `fifoCcsrBind_GM107` (`0x800000 + chid * 8`)
/// - `_nv027719rm`: `fifoCcsrUnbind_GM107` (`0x800000 + chid * 8 = 0`)
/// - `_nv027818rm`: `fifoCcsrEnable_GM107` (`0x800004 + chid * 8 |= 0x100`)
/// - `_nv040204rm`: `fifoCcsrDisable_GM107` (`0x800004 + chid * 8 |= 0x800`)
/// - `_nv027717rm`: `fifoCcsrGetStatus_GM107` (`0x800004 + chid * 8`)
/// - `_nv027896rm`: `fifoPbdmaGpBase_GM107` (`pbdma_id * 0x2000 + 0x40048`)
/// - `_nv027839rm`: `fifoUserdOffsets_GM107` (`GET=0x40, PUT=0x44, GP_GET=0x88, GP_PUT=0x8c`)
/// - `_nv027748rm`: `fifoRamfcWriteUserd_GM107` (`word2 = (target & 3) | ((addr >> shift) << 9)`, `word3 = (addr >> 32) & 0xff`)
pub mod fifo {
    use super::chip::{profile_for_chip, ChipId};
    use super::MmioOp;

    pub const NV_PFIFO_RUNLIST_BASE: u32 = 0x0000_2270;
    pub const NV_PFIFO_RUNLIST: u32 = 0x0000_2274;
    pub const NV_PFIFO_ENG_RUNLIST_STATUS_BASE: u32 = 0x0000_2284;
    pub const NV_PFIFO_ENG_RUNLIST_PENDING_BIT: u32 = 0x0010_0000;
    pub const NV_PFIFO_SCHED_DISABLE: u32 = 0x0000_262c;
    pub const NV_PFIFO_PREEMPT_RUNLIST_BASE: u32 = 0x0000_2a30;

    pub const NV_PCCSR_CHANNEL_INST_BASE: u32 = 0x0080_0000;
    pub const NV_PCCSR_CHANNEL_BASE: u32 = 0x0080_0004;
    pub const NV_PCCSR_CHANNEL_STRIDE: u32 = 8;
    pub const NV_PCCSR_CHANNEL_INST_BIND: u32 = 0x8000_0000;
    pub const NV_PCCSR_CHANNEL_ENABLE_SET: u32 = 0x0000_0100;
    pub const NV_PCCSR_CHANNEL_ENABLE_CLR: u32 = 0x0000_0800;

    pub const NV_PPBDMA_BASE: u32 = 0x0004_0000;
    pub const NV_PPBDMA_STRIDE: u32 = 0x0000_2000;
    pub const NV_PPBDMA_GP_BASE_OFF: u32 = 0x0048;

    // Exact `_nv027839rm` USERD offsets
    pub const USERD_GET_OFFSET: u32 = 0x40;
    pub const USERD_PUT_OFFSET: u32 = 0x44;
    pub const USERD_GP_GET_OFFSET: u32 = 0x88;
    pub const USERD_GP_PUT_OFFSET: u32 = 0x8c;

    /// Exact `_nv040406rm`: 8 bytes for all Maxwell & Pascal chips (vs 16 on Volta `_nv040407rm`).
    pub fn runlist_entry_size(chip: ChipId) -> u8 {
        profile_for_chip(chip).runlist_entry_bytes
    }

    /// Chips whose copy-engine runlists are read from the PTOP device-info table.
    pub const fn copy_runlists_from_ptop(chip: ChipId) -> bool {
        matches!(
            chip,
            ChipId::Gm107 | ChipId::Gp100 | ChipId::Gp102 | ChipId::Gp104
        )
    }

    /// Build a bitmask of runlists confirmed to host copy engines by the PTOP table.
    pub fn copy_runlist_mask(copy: [Option<u8>; 9]) -> u32 {
        copy.into_iter().flatten().fold(0, |mask, runlist| {
            mask | (1u32 << (u32::from(runlist) & 31))
        })
    }

    /// Runlists 1..=5 are video runlists. 16-byte runlist chips always skip the hardware TSG
    /// preempt there. Maxwell keeps that guard unless PTOP confirms a copy engine on the runlist.
    /// Pascal puts copy engines there, so it preempts in hardware.
    pub const fn skips_tsg_preempt(
        legacy_8b_runlist: bool,
        is_maxwell: bool,
        runlist: u8,
        copy_runlist_mask: u32,
    ) -> bool {
        matches!(runlist, 1..=5)
            && (!legacy_8b_runlist
                || (is_maxwell && (copy_runlist_mask & (1u32 << (runlist as u32))) == 0))
    }

    /// Decode the copy-engine records in the Pascal PTOP device-info table.
    pub fn pascal_copy_runlists(words: impl IntoIterator<Item = u32>) -> Option<[Option<u8>; 9]> {
        let mut copy = [None; 9];
        let mut fields = 0u8;
        let mut instance = None;
        let mut runlist = None;
        let mut engine_type = None;

        for word in words {
            if word == u32::MAX || word >> 20 == 0xbad {
                return None;
            }
            let tag = word & 3;
            if word == 0 && fields == 0 {
                continue;
            }
            if tag == 0 || fields & (1 << tag) != 0 {
                return None;
            }
            fields |= 1 << tag;
            match tag {
                1 => instance = Some(((word >> 26) & 15) as usize),
                2 if word & 16 != 0 => runlist = Some(((word >> 21) & 15) as u8),
                3 => engine_type = Some((word & 0x7fff_fffc) >> 2),
                _ => {}
            }
            if word >> 31 != 0 {
                continue;
            }

            let ce = match engine_type? {
                ty @ 1..=3 => Some((ty - 1) as usize),
                0x13 => Some(instance?),
                _ => None,
            };
            if let Some(ce) = ce {
                let slot = copy.get_mut(ce)?;
                if slot.replace(runlist?).is_some() {
                    return None;
                }
            }
            fields = 0;
            instance = None;
            runlist = None;
            engine_type = None;
        }

        (fields == 0).then_some(copy)
    }

    /// Encode an 8-byte Maxwell/Pascal channel runlist entry (`NV_RAMRL_ENTRY` type=CHID).
    pub const fn encode_runlist_channel_v1(chid: u32) -> [u32; 2] {
        [chid & 0x0fff, 0]
    }

    /// Encode an 8-byte Maxwell/Pascal TSG header runlist entry (`NV_RAMRL_ENTRY` type=TSG).
    /// - word0: bit 0 = 1 (`TYPE_TSG`), bits `15:8` = timeslice (`scale << 4 | timeout`),
    ///   bits `23:16` = `tsg_length`
    /// - word1: bits `11:0` = `tsg_id`
    pub const fn encode_runlist_tsg_v1(
        tsg_id: u32,
        tsg_length: u8,
        timeslice_scale: u8,
        timeslice_timeout: u8,
    ) -> [u32; 2] {
        let w0 = 1u32
            | (((timeslice_timeout as u32) & 0xf) << 8)
            | (((timeslice_scale as u32) & 0xf) << 12)
            | ((tsg_length as u32) << 16);
        let w1 = tsg_id & 0x0fff;
        [w0, w1]
    }

    /// Pascal TSG identifier, timeslice and member count share word zero.
    pub const fn encode_pascal_runlist_tsg(
        id: u32,
        length: u8,
        scale: u8,
        timeout: u8,
    ) -> Option<[u32; 2]> {
        if id >= 4096 || length >= 64 || scale >= 16 {
            return None;
        }
        let control = (1 << 13) | (scale as u32) << 14 | (timeout as u32) << 18;
        Some([id | control | (length as u32) << 26, 0])
    }

    /// Pascal stores the CHID/runqueue and VRAM instance page in separate words.
    pub const fn encode_pascal_runlist_channel(entry: [u32; 4]) -> Option<[u32; 2]> {
        if entry[0] & 0x30 != 0 || entry[3] > 0xfff {
            return None;
        }
        let channel = entry[2] & 0xfff;
        let runqueue = (entry[0] >> 1) & 1;
        Some([
            channel | (runqueue << 14),
            (entry[2] >> 12) | (entry[3] << 20),
        ])
    }

    /// Exact `_nv028203rm` + `_nv028191rm`: runlist base/submit + pending poll.
    pub const fn encode_runlist_submit_mmio(
        base_page: u32,
        target: u32,
        num_entries: u16,
        runlist_id: u32,
    ) -> [MmioOp; 3] {
        [
            MmioOp::Write32 {
                reg: NV_PFIFO_RUNLIST_BASE,
                val: (base_page & 0x0fff_ffff) | ((target & 0x3) << 28),
            },
            MmioOp::Write32 {
                reg: NV_PFIFO_RUNLIST,
                val: (num_entries as u32) | ((runlist_id & 0xf) << 20),
            },
            MmioOp::Poll32 {
                reg: NV_PFIFO_ENG_RUNLIST_STATUS_BASE + runlist_id * 8,
                mask: NV_PFIFO_ENG_RUNLIST_PENDING_BIT,
                expect: 0,
            },
        ]
    }

    /// Exact `_nv028142rm` runlist preempt.
    pub const fn encode_runlist_preempt_mmio(runlist_id: u32) -> MmioOp {
        MmioOp::Write32 {
            reg: NV_PFIFO_PREEMPT_RUNLIST_BASE + runlist_id * 4,
            val: 0,
        }
    }

    /// Exact `_nv028126rm` runlist schedule disable.
    pub const fn encode_runlist_sched_disable_mmio(runlist_id: u32) -> MmioOp {
        MmioOp::Write32 {
            reg: NV_PFIFO_SCHED_DISABLE,
            val: 1u32 << (runlist_id & 0x1f),
        }
    }

    /// Exact `_nv027684rm`: bind channel instance block in CCSR (`0x800000 + chid * 8`).
    pub const fn ccsr_bind_mmio(chid: u32, inst_phys: u64, target: u32) -> MmioOp {
        let reg = NV_PCCSR_CHANNEL_INST_BASE + chid * NV_PCCSR_CHANNEL_STRIDE;
        let val = (((inst_phys >> 12) as u32) & 0x0fff_ffff)
            | ((target & 0x3) << 28)
            | NV_PCCSR_CHANNEL_INST_BIND;
        MmioOp::Write32 { reg, val }
    }

    /// Exact `_nv027719rm`: unbind channel in CCSR (`0x800000 + chid * 8 = 0`).
    pub const fn ccsr_unbind_mmio(chid: u32) -> MmioOp {
        MmioOp::Write32 {
            reg: NV_PCCSR_CHANNEL_INST_BASE + chid * NV_PCCSR_CHANNEL_STRIDE,
            val: 0,
        }
    }

    /// Exact `_nv027818rm`: enable channel via `0x800004 + chid * 8 |= 0x100`.
    pub const fn ccsr_enable_mmio(chid: u32, cur_status: u32) -> MmioOp {
        MmioOp::Write32 {
            reg: NV_PCCSR_CHANNEL_BASE + chid * NV_PCCSR_CHANNEL_STRIDE,
            val: cur_status | NV_PCCSR_CHANNEL_ENABLE_SET,
        }
    }

    /// Exact `_nv040204rm`: disable channel via `0x800004 + chid * 8 |= 0x800`.
    pub const fn ccsr_disable_mmio(chid: u32, cur_status: u32) -> MmioOp {
        MmioOp::Write32 {
            reg: NV_PCCSR_CHANNEL_BASE + chid * NV_PCCSR_CHANNEL_STRIDE,
            val: cur_status | NV_PCCSR_CHANNEL_ENABLE_CLR,
        }
    }

    /// Exact `_nv027717rm`: CCSR status register address.
    pub const fn ccsr_status_reg(chid: u32) -> u32 {
        NV_PCCSR_CHANNEL_BASE + chid * NV_PCCSR_CHANNEL_STRIDE
    }

    /// Exact `_nv027896rm`: PBDMA `GP_BASE` register address.
    pub const fn pbdma_gp_base_reg(pbdma_id: u32) -> u32 {
        NV_PPBDMA_BASE + pbdma_id * NV_PPBDMA_STRIDE + NV_PPBDMA_GP_BASE_OFF
    }

    /// Exact `_nv027748rm`: RAMFC USERD pointer encoding (`word2` and `word3`).
    pub const fn encode_ramfc_userd_ptr(addr: u64, shift: u8, target: u32) -> (u32, u32) {
        let word2 = (target & 0x3) | (((addr >> (shift & 0x3f)) as u32) << 9);
        let word3 = ((addr >> 32) & 0xff) as u32;
        (word2, word3)
    }

    /// Maxwell/Pascal RAMFC channel initialization words (offsets into instance block).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct RamfcInit {
        pub gp_base_lo: u32,
        pub gp_base_hi: u32,
        pub userd_lo: u32,
        pub userd_hi: u32,
        pub hce_ctrl: u32,
        pub formats: u32,
    }

    pub const fn build_ramfc_init(
        gpfifo_va: u64,
        gpfifo_log2_entries: u8,
        userd_phys: u64,
        userd_target: u32,
    ) -> RamfcInit {
        let gp_base_lo = (gpfifo_va as u32) & 0xffff_fff8;
        let gp_base_hi =
            (((gpfifo_va >> 32) as u32) & 0xff) | (((gpfifo_log2_entries as u32) & 0x1f) << 16);
        let (userd_lo, userd_hi) = encode_ramfc_userd_ptr(userd_phys, 9, userd_target);
        RamfcInit {
            gp_base_lo,
            gp_base_hi,
            userd_lo,
            userd_hi,
            hce_ctrl: 0x0000_0020,
            formats: 0x0000_0000,
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use std::{vec, vec::Vec};
    include!("legacy_hal_original.rs");

    struct Backend {
        bytes: Vec<u8>,
        offsets: Vec<u16>,
    }

    impl Io for Backend {
        fn store_gpu(&mut self, offset: u16, width: u8, value: u64) -> Result<(), NvStatus> {
            self.offsets.push(offset);
            let start = usize::from(offset);
            let length = usize::from(width / 8);
            self.bytes[start..start + length].copy_from_slice(&value.to_le_bytes()[..length]);
            Ok(())
        }
    }

    #[test]
    fn gtx_850m_copy_runlists_come_from_ptop_and_preempt_in_hardware() {
        // Nonzero words of BAR0 0x22700, read on a GTX 850M (10de:1391) under the stock 580.178.04.
        let gm107 = [
            0x8006183e, 0x80000003, 0x400005, 0x90828c3e, 0x80000007, 0x1040ad, 0x9403aa3e,
            0x8000000f, 0x1060dd, 0x84289e3e, 0x80000043, 0x84085, 0x8c679c3e, 0x80000037, 0x87095,
            0x8848243e, 0x8000003b, 0x1c80cd,
        ];
        let copy = fifo::pascal_copy_runlists(gm107).unwrap();
        assert_eq!(copy[..3], [Some(4), None, Some(0)]);
        assert!(fifo::copy_runlists_from_ptop(chip::ChipId::Gm107));
        let mask = fifo::copy_runlist_mask(copy);
        assert_ne!(mask & (1 << 4), 0);
        assert_ne!(mask & (1 << 0), 0);
        for video_runlist in [1, 2, 3, 5] {
            assert_eq!(mask & (1 << video_runlist), 0);
            assert!(fifo::skips_tsg_preempt(true, true, video_runlist, mask));
            assert!(fifo::skips_tsg_preempt(true, true, video_runlist, 0));
            // 16-byte runlist chips keep the video guard whatever PTOP says.
            assert!(fifo::skips_tsg_preempt(false, false, video_runlist, mask));
            assert!(fifo::skips_tsg_preempt(
                false,
                false,
                video_runlist,
                u32::MAX
            ));
            // Pascal puts copy engines on these runlists and preempts in hardware.
            assert!(!fifo::skips_tsg_preempt(true, false, video_runlist, 0));
        }
        assert!(!fifo::skips_tsg_preempt(true, true, 4, mask));
        assert!(!fifo::skips_tsg_preempt(true, true, 0, mask));
        assert!(!fifo::skips_tsg_preempt(true, true, 6, mask));
        assert!(!fifo::skips_tsg_preempt(false, false, 0, 0));
        assert!(!fifo::skips_tsg_preempt(false, false, 6, 0));
        let malformed_mask = fifo::pascal_copy_runlists([u32::MAX])
            .map(fifo::copy_runlist_mask)
            .unwrap_or(0);
        assert_eq!(malformed_mask, 0);
        assert!(fifo::skips_tsg_preempt(true, true, 4, malformed_mask));
        assert!(!fifo::copy_runlists_from_ptop(chip::ChipId::Gm204));
        assert!(!fifo::skips_tsg_preempt(true, true, 0, 0));
        assert!(!fifo::skips_tsg_preempt(true, true, 6, 0));
        assert!(!fifo::skips_tsg_preempt(true, false, 4, mask));
        assert!(fifo::skips_tsg_preempt(false, false, 4, 1 << 4));
    }

    #[test]
    fn pascal_copy_runlists_match_next_p100_and_p104() {
        // PR #282 hardware fixtures (7d19fff). Nonzero words from the hardware PTOP table at BAR0 0x22700.
        let gp100 = [
            0x8006183e, 0x80000003, 0x400005, 0x98c28c3e, 0x8000004f, 0x1040ad, 0x9ce30e3e,
            0x8000004f, 0x41040b5, 0xac03aa3e, 0x8000004f, 0x81040dd, 0x84289e3e, 0x80000043,
            0x84015, 0x8c679c3e, 0x80000037, 0x87095, 0x8848243e, 0x8000003b, 0x1c80cd, 0x9080a63e,
            0x8000003b, 0x41cc08d, 0xa1052c3e, 0x8000004f, 0xc1040e5, 0xa525ae3e, 0x8000004f,
            0x101040ed, 0xa941303e, 0x8000004f, 0x141040f5, 0x94a2083e, 0x8000003b, 0x81d00a5,
            0x800b320e, 0x8000004b, 0xa00001,
        ];
        let gp104 = [
            0x8006183e, 0x80000003, 0x400005, 0x9c028c3e, 0x8000004f, 0x1040ad, 0xa0030e3e,
            0x8000004f, 0x41040b5, 0x94a3aa3e, 0x8000004f, 0x81040dd, 0x8c679c3e, 0x80000037,
            0x87095, 0x98c52c3e, 0x8000004f, 0xc1040e5,
        ];
        assert_eq!(
            fifo::pascal_copy_runlists(gp100),
            Some([
                Some(6),
                Some(7),
                Some(0),
                Some(8),
                Some(9),
                Some(10),
                None,
                None,
                None,
            ])
        );
        assert_eq!(
            fifo::pascal_copy_runlists(gp104),
            Some([
                Some(0),
                Some(0),
                Some(5),
                Some(6),
                None,
                None,
                None,
                None,
                None,
            ])
        );

        // A data word with runlist 5 followed by each direct CE type.
        for ty in 1..=3 {
            let copy = fifo::pascal_copy_runlists([0x80a0_0012, (ty << 2) | 3]).unwrap();
            assert_eq!(copy[(ty - 1) as usize], Some(5));
        }
        let ce2 = [0x80a0_0012, 0x0f];
        assert_eq!(fifo::pascal_copy_runlists(ce2.into_iter().chain(ce2)), None);
        assert_eq!(fifo::pascal_copy_runlists([ce2[0], ce2[0], ce2[1]]), None);
        assert_eq!(fifo::pascal_copy_runlists([ce2[0]]), None);
        assert_eq!(fifo::pascal_copy_runlists([ce2[0], 0, ce2[1]]), None);
        assert_eq!(fifo::pascal_copy_runlists([ce2[0], 0x4f]), None);
        assert_eq!(fifo::pascal_copy_runlists([0x0f]), None);
        assert_eq!(fifo::pascal_copy_runlists([0x80a0_0002, 0x0f]), None);
        assert_eq!(
            fifo::pascal_copy_runlists([ce2[0], 0x8000_004f, 0x2400_0001]),
            None
        );
        assert_eq!(fifo::pascal_copy_runlists([u32::MAX]), None);
        assert_eq!(fifo::pascal_copy_runlists([0xbad0_0000]), None);
    }

    #[test]
    fn actual_original_hal_object_initializer_and_boot_bindings_match() {
        let hal = LegacyHal::gv100(NonZeroU64::new(0x24070000).unwrap()).unwrap();
        assert_eq!(hal.image(), &ORIGINAL_HAL);
        assert_eq!(hal.interface_labels(), &ORIGINAL_INTERFACES);
        for &(boot0, boot42, soc, pattern, status, index, pointer) in ORIGINAL_BOOT_ROWS {
            let mut backend = Backend {
                bytes: vec![pattern; 0x6e70],
                offsets: Vec::new(),
            };
            assert_eq!(
                hal.bind_boot(&mut backend, boot0, boot42, soc),
                Ok(NvStatus(status))
            );
            assert_eq!(
                u32::from_le_bytes(backend.bytes[0xde0..0xde4].try_into().unwrap()),
                boot0
            );
            assert_eq!(
                u32::from_le_bytes(backend.bytes[0xde4..0xde8].try_into().unwrap()),
                boot42
            );
            assert_eq!(
                u32::from_le_bytes(backend.bytes[0x9e8..0x9ec].try_into().unwrap()),
                index
            );
            assert_eq!(
                u64::from_le_bytes(backend.bytes[0x1e68..0x1e70].try_into().unwrap()),
                pointer
            );
            assert_eq!(
                backend.offsets,
                if status == 0 {
                    vec![0xde0, 0xde4, 0x9e8, 0x1e68]
                } else {
                    vec![0xde0, 0xde4]
                }
            );
        }
    }

    #[test]
    fn maxwell_pascal_chip_profiles_match_rea_hal_table() {
        assert_eq!(MAXWELL_PASCAL_PROFILES.len(), 11);
        for &(hal_idx, arch, impl_id, mmu_ver, sparse, acr_bundle, pri_reset, rl_bytes, max_ch) in
            ORIGINAL_MAXWELL_PASCAL_PROFILES
        {
            let p = chip::profile_for_hal_index(hal_idx).unwrap();
            assert_eq!(p.arch, arch);
            assert_eq!(p.impl_id, impl_id);
            assert_eq!(p.mmu_version as u8, mmu_ver);
            assert_eq!(p.supports_sparse, sparse);
            assert_eq!(p.acr_bundle_offset, acr_bundle);
            assert_eq!(p.pmu_pri_reset, pri_reset);
            assert_eq!(p.runlist_entry_bytes, rl_bytes);
            assert_eq!(p.max_channels, max_ch);
            let boot0 = ((arch as u32) << 24) | ((impl_id as u32) << 20);
            assert_eq!(chip::profile_for_pmc_boot(boot0, 0).unwrap().id, p.id);
        }
    }

    #[test]
    fn maxwell_mmu_v1_levels_pde_pte_walker_and_tlb_match_rea() {
        assert!(mmu_v1::is_version_supported(1));
        assert!(!mmu_v1::is_version_supported(2));
        assert!(!mmu_v1::supports_sparse(chip::ChipId::Gm107));
        assert!(mmu_v1::supports_sparse(chip::ChipId::Gm200));
        assert_eq!(
            mmu_v1::encode_sparse_pte(chip::ChipId::Gm107),
            Err(NvStatus(0x56))
        );
        assert_eq!(
            mmu_v1::encode_sparse_pte(chip::ChipId::Gm204),
            Ok(1u64 << 32)
        );

        let lv64 = mmu_v1::init_levels_gm10x(16).unwrap();
        assert_eq!(
            (lv64[0].virt_addr_bit_lo, lv64[0].virt_addr_bit_hi),
            (26, 39)
        );
        assert_eq!(
            (lv64[1].virt_addr_bit_lo, lv64[1].virt_addr_bit_hi),
            (16, 25)
        );
        assert_eq!(
            (lv64[2].virt_addr_bit_lo, lv64[2].virt_addr_bit_hi),
            (12, 25)
        );

        let lv128 = mmu_v1::init_levels_gm10x(17).unwrap();
        assert_eq!(
            (lv128[0].virt_addr_bit_lo, lv128[0].virt_addr_bit_hi),
            (27, 39)
        );
        assert_eq!(
            (lv128[1].virt_addr_bit_lo, lv128[1].virt_addr_bit_hi),
            (17, 26)
        );
        assert_eq!(
            (lv128[2].virt_addr_bit_lo, lv128[2].virt_addr_bit_hi),
            (12, 26)
        );
        assert_eq!(mmu_v1::init_levels_gm10x(18), Err(NvStatus(0x1f)));

        let pde_in = mmu_v1::PdeMultiParams {
            aperture_big: mmu_v1::PdeAperture::VideoMemory,
            size: mmu_v1::PdeSize::Half,
            addr_big: 0x0001_2345_0000,
            vol_big: true,
            aperture_small: mmu_v1::PdeAperture::SysMemCoh,
            vol_small: true,
            addr_small: 0x0009_abcd_0000,
        };
        let pde_raw = mmu_v1::encode_pde_multi(pde_in);
        assert_eq!(pde_raw, ORIGINAL_MMU_V1_PDE_VECTOR);
        assert_eq!(mmu_v1::decode_pde_multi(pde_raw), pde_in);

        let pte_in = mmu_v1::PteParams {
            valid: true,
            privilege: true,
            read_only: false,
            encrypted: false,
            phys_addr: 0x0000_55aa_1000,
            peer_id: 3,
            volatile: true,
            aperture: mmu_v1::PteAperture::VideoMemory,
            lock: true,
            kind: 0xfe,
            comptagline: 0x1_2345,
            read_disable: false,
            write_disable: true,
        };
        let pte_raw = mmu_v1::encode_pte(pte_in);
        assert_eq!(pte_raw, ORIGINAL_MMU_V1_PTE_VECTOR);
        assert_eq!(mmu_v1::decode_pte(pte_raw), pte_in);

        let w = mmu_v1::walk_va(0x0000_00ab_cdef_1234, 16).unwrap();
        assert_eq!(w.pde_index, (0x00ab_cdef_1234u64 >> 26) as u32);
        assert_eq!(
            w.big_pte_index,
            ((0x00ab_cdef_1234u64 >> 16) & 0x3ff) as u32
        );
        assert_eq!(
            w.small_pte_index,
            ((0x00ab_cdef_1234u64 >> 12) & 0x3fff) as u32
        );
        assert_eq!(mmu_v1::walk_va(1u64 << 40, 16), Err(NvStatus(0x1f)));

        // Instance block PDB GM107 vs GM200 (bit 11 difference)
        let pdb_gm107 = mmu_v1::encode_inst_pdb(
            chip::ChipId::Gm107,
            0x0000_0003_4567_8000,
            mmu_v1::PdeAperture::SysMemCoh,
            true,
            true,
            0,
            0x00ff_ffff_ffff,
        );
        let pdb_gm200 = mmu_v1::encode_inst_pdb(
            chip::ChipId::Gm200,
            0x0000_0003_4567_8000,
            mmu_v1::PdeAperture::SysMemCoh,
            true,
            true,
            0,
            0x00ff_ffff_ffff,
        );
        assert_eq!(pdb_gm107.word_200, 0x4567_8006);
        assert_eq!(pdb_gm200.word_200, 0x4567_8806);
        assert_eq!(pdb_gm200.word_204, 0x03);

        // TLB invalidate Maxwell: 0x100cb8 + 0x100cbc + poll 0x100c80 (NO 0x100cec)
        let ops = mmu_v1::encode_tlb_invalidate_mmio(mmu_v1::TlbInvalidateParams {
            pdb_phys: 0x0000_0001_2345_6000,
            pdb_is_sysmem: true,
            all_va: true,
            all_pdb: false,
            hubtlb_only: false,
            sys_membar: true,
            ack_type: 1,
        });
        assert_eq!(
            ops[0],
            MmioOp::Write32 {
                reg: 0x100cb8,
                val: 0x0123_4562
            }
        );
        assert_eq!(
            ops[1],
            MmioOp::Write32 {
                reg: 0x100cbc,
                val: 0x8000_00c1
            }
        );
    }

    #[test]
    fn pascal_bar1_vram_span_has_distinct_userd_pages() {
        use mmu_v2_pascal::Bar1VramSpan as Span;
        let table = 0x3fcd_fa000;
        let data = 0x3fce_00000;
        let span = Span::new(table, data, Span::VA).unwrap();
        for index in 0..512 {
            let (offset, pte) = span.pte(index).unwrap();
            assert_eq!(offset, 4 * Span::PAGE + 8 * u64::from(index));
            assert_eq!(pte & 7, 1); // Valid with a VRAM aperture.
            assert_eq!(
                ((pte >> 8) & 0x01ff_ffff) << 12,
                data + u64::from(index) * Span::PAGE
            );
        }
        assert!(span.pte(512).is_none());
        assert!(Span::new(data, data, Span::PAGE).is_none());
        assert!(Span::new(table, data, Span::VA + Span::PAGE).is_none());
        assert_eq!(
            span.directories(),
            [
                (0, 0x3fcdfb02),
                (0x1000, 0x3fcdfc02),
                (0x2000, 0x3fcdfd02),
                (0x3018, 0x3fcdfe02),
            ],
        );
        assert_eq!(span.pte(0), Some((0x4000, 0x3fce0081)));
        assert_eq!(span.pte(511), Some((0x4ff8, 0x3fcfff81)));
        let limit = 1u64 << 37;
        assert!(Span::new(table, limit - Span::PAGE, Span::PAGE).is_some());
        assert!(Span::new(table, limit, Span::PAGE).is_none());
        assert!(Span::new(table, data + 1, Span::PAGE).is_none());
    }

    #[test]
    fn pascal_mmu_v2_levels_pde_pte_tlb_and_fault_buffer_match_rea() {
        assert!(!mmu_v2_pascal::is_version_supported(1));
        assert!(mmu_v2_pascal::is_version_supported(2));

        let lv = mmu_v2_pascal::init_levels_gp10x();
        assert_eq!(
            (
                lv[0].virt_addr_bit_lo,
                lv[0].virt_addr_bit_hi,
                lv[0].entry_size
            ),
            (47, 48, 8)
        );
        assert_eq!(
            (
                lv[3].virt_addr_bit_lo,
                lv[3].virt_addr_bit_hi,
                lv[3].entry_size
            ),
            (21, 28, 16)
        );
        assert_eq!(
            (
                lv[4].virt_addr_bit_lo,
                lv[4].virt_addr_bit_hi,
                lv[4].entry_size
            ),
            (16, 20, 8)
        );
        assert_eq!(
            (
                lv[5].virt_addr_bit_lo,
                lv[5].virt_addr_bit_hi,
                lv[5].entry_size
            ),
            (12, 20, 8)
        );

        let pde_s = mmu_v2_pascal::PdeSingleParams {
            aperture: mmu_v2_pascal::Aperture::SysMemCoh,
            volatile: true,
            addr: 0x0000_1234_5678_9000,
        };
        let raw_s = mmu_v2_pascal::encode_pde_single(pde_s);
        assert_eq!(raw_s, ORIGINAL_MMU_V2_PDE_SINGLE_VECTOR);
        assert_eq!(mmu_v2_pascal::decode_pde_single(raw_s), pde_s);

        let pde_m = mmu_v2_pascal::PdeMultiParams {
            aperture_big: mmu_v2_pascal::Aperture::VideoMemory,
            vol_big: true,
            addr_big: 0x0000_0001_2345_6700,
            aperture_small: mmu_v2_pascal::Aperture::SysMemNcoh,
            vol_small: false,
            addr_small: 0x0000_2345_6789_a000,
        };
        let raw_m = mmu_v2_pascal::encode_pde_multi(pde_m);
        assert_eq!(raw_m, ORIGINAL_MMU_V2_PDE_MULTI_VECTOR);
        assert_eq!(mmu_v2_pascal::decode_pde_multi(raw_m), pde_m);

        let pte = mmu_v2_pascal::PteParams {
            valid: true,
            aperture: mmu_v2_pascal::Aperture::VideoMemory,
            volatile: true,
            encrypted: false,
            privilege: true,
            read_only: false,
            atomic_disable: true,
            phys_addr: 0x0000_0000_abcd_e000,
            peer_id: 2,
            comptagline: 0x2_3456,
            kind: 0xdb,
        };
        let raw_pte = mmu_v2_pascal::encode_pte(pte);
        assert_eq!(raw_pte, ORIGINAL_MMU_V2_PTE_VECTOR);
        assert_eq!(mmu_v2_pascal::decode_pte(raw_pte), pte);

        // Pascal TLB invalidate writes BOTH 0x100cb8 and 0x100cec
        let params = mmu_v2_pascal::TlbInvalidateParams {
            pdb_phys: 0x0000_0501_2345_6000,
            pdb_is_sysmem: true,
            all_va: true,
            all_pdb: false,
            replay_mode: 0,
            sys_membar: true,
            ack_type: 1,
            cache_level: 0,
        };
        let ops = mmu_v2_pascal::encode_tlb_invalidate_mmio(params);
        assert_eq!(
            ops[0],
            MmioOp::Write32 {
                reg: 0x100cb8,
                val: 0x0123_4562
            }
        );
        assert_eq!(
            ops[1],
            MmioOp::Write32 {
                reg: 0x100cec,
                val: 0x0000_0005
            }
        );
        assert_eq!(
            ops[3],
            MmioOp::Poll32 {
                reg: 0x100c80,
                mask: 1 << 15,
                expect: 1 << 15,
            }
        );

        // Pascal 0xb069 fault buffer intr: queue 1 -> 0x160/0x180 = 0x200; queue 0 -> 0x1f
        assert_eq!(
            mmu_v2_pascal::fault_intr_mmio(1, true),
            Ok(MmioOp::Write32 {
                reg: 0x160,
                val: 0x200
            })
        );
        assert_eq!(
            mmu_v2_pascal::fault_intr_mmio(1, false),
            Ok(MmioOp::Write32 {
                reg: 0x180,
                val: 0x200
            })
        );
        assert_eq!(mmu_v2_pascal::fault_intr_mmio(0, true), Err(NvStatus(0x1f)));

        let entry = mmu_v2_pascal::PascalFaultEntry::decode([
            0x1234_5200,
            0x0000_0001,
            0xabcd_e000,
            0x0000_0002,
            0x1122_3344,
            0x5566_7788,
            0x0000_0015,
            0x8312_3405,
        ]);
        assert!(entry.valid);
        assert_eq!(entry.inst_ptr, 0x0000_0001_1234_5000);
        assert_eq!(entry.inst_aperture, 2);
        assert_eq!(entry.fault_addr, 0x0000_0002_abcd_e000);
        assert_eq!(entry.fault_type, 5);
        assert_eq!(entry.client_id, 0x34);
        assert_eq!(entry.access_type, 2);
        assert_eq!(entry.client_type, 1);
        assert_eq!(entry.gpc_id, 3);
    }

    #[test]
    fn pre_gsp_boot_acr_pmu_falcon_and_fifo_match_rea() {
        assert_eq!(
            pre_gsp_boot::acr_bootstrap_plan(chip::ChipId::Gm107),
            Err(NvStatus(0x56))
        );
        assert_eq!(
            pre_gsp_boot::acr_bootstrap_plan(chip::ChipId::Gm200)
                .unwrap()
                .bundle_offset,
            0x0114_32b8
        );
        assert_eq!(
            pre_gsp_boot::acr_bootstrap_plan(chip::ChipId::Gp100)
                .unwrap()
                .bundle_offset,
            0x0114_3290
        );
        assert_eq!(
            pre_gsp_boot::acr_bootstrap_plan(chip::ChipId::Gp102)
                .unwrap()
                .bundle_offset,
            0x0114_3150
        );

        let mut pmu_ops = [MmioOp::Read32 { reg: 0 }; 11];
        assert_eq!(
            pre_gsp_boot::pmu_pri_reset_mmio(chip::ChipId::Gp100, true, &mut pmu_ops),
            Err(NvStatus(0x56))
        );
        assert_eq!(
            pre_gsp_boot::pmu_pri_reset_mmio(chip::ChipId::Gp102, true, &mut pmu_ops),
            Ok(11)
        );
        assert_eq!(
            pmu_ops[0],
            MmioOp::Write32 {
                reg: 0x10a3c0,
                val: 1
            }
        );
        assert_eq!(pmu_ops[10], MmioOp::Read32 { reg: 0x10a3c0 });

        let mut dmem_ops = [MmioOp::Read32 { reg: 0 }; 4];
        let n = pre_gsp_boot::falcon_dmem_write_mmio(
            pre_gsp_boot::PMU_FALCON_BASE,
            0,
            0x100,
            &[0xdead_beef, 0xcafe_babe],
            &mut dmem_ops,
        )
        .unwrap();
        assert_eq!(n, 3);
        assert_eq!(
            dmem_ops[0],
            MmioOp::Write32 {
                reg: 0x10a1c0,
                val: 0x0100_0100
            }
        );
        assert_eq!(
            dmem_ops[1],
            MmioOp::Write32 {
                reg: 0x10a1c4,
                val: 0xdead_beef
            }
        );

        // FIFO runlist (8 bytes), submit, CCSR, PBDMA, RAMFC
        assert_eq!(fifo::runlist_entry_size(chip::ChipId::Gm107), 8);
        assert_eq!(fifo::runlist_entry_size(chip::ChipId::Gp100), 8);
        assert_eq!(fifo::runlist_entry_size(chip::ChipId::Gp108), 8);
        assert_eq!(fifo::encode_runlist_channel_v1(0x42), [0x42, 0]);
        assert_eq!(fifo::encode_runlist_tsg_v1(7, 4, 3, 8), [0x0004_3801, 7]);
        assert_eq!(
            fifo::encode_pascal_runlist_tsg(7, 8, 4, 0x80),
            Some([0x2201_2007, 0])
        );
        assert_eq!(fifo::encode_pascal_runlist_tsg(7, 64, 0, 0x80), None);
        assert_eq!(
            fifo::encode_pascal_runlist_channel([2, 0, 0x3fc0_0007, 3]),
            Some([0x4007, 0x0033_fc00]),
        );
        assert_eq!(fifo::encode_pascal_runlist_channel([0x30, 0, 7, 0]), None);
        let rl = fifo::encode_runlist_submit_mmio(0x12345, 2, 16, 1);
        assert_eq!(
            rl[0],
            MmioOp::Write32 {
                reg: 0x2270,
                val: 0x2001_2345
            }
        );
        assert_eq!(
            rl[1],
            MmioOp::Write32 {
                reg: 0x2274,
                val: 0x0010_0010
            }
        );
        assert_eq!(
            fifo::ccsr_bind_mmio(5, 0x0000_0000_1234_5000, 0),
            MmioOp::Write32 {
                reg: 0x800028,
                val: 0x8001_2345
            }
        );
        assert_eq!(
            fifo::ccsr_enable_mmio(5, 0),
            MmioOp::Write32 {
                reg: 0x80002c,
                val: 0x100
            }
        );
        assert_eq!(
            fifo::ccsr_disable_mmio(5, 0),
            MmioOp::Write32 {
                reg: 0x80002c,
                val: 0x800
            }
        );
        assert_eq!(fifo::pbdma_gp_base_reg(2), 0x44048);
        assert_eq!(
            fifo::encode_ramfc_userd_ptr(0x0000_0005_1234_5000, 9, 2),
            ((0x1234_5000u32) | 2, 5)
        );
    }

    #[test]
    fn exec_mmio_ops_reports_poll_timeout_bus_loss_and_last_read() {
        use super::MmioOp;
        use pre_gsp_boot::{exec_mmio_ops, ExecError};

        // Writes return their provider result; the executor returns the last read.
        let ops = [
            MmioOp::Write32 { reg: 1, val: 7 },
            MmioOp::Read32 { reg: 2 },
        ];
        let mut reads = 0u32;
        let result: Result<u32, ExecError<i32>> = exec_mmio_ops(
            |op| match op {
                MmioOp::Write32 { reg, val } => {
                    assert_eq!((reg, val), (1, 7));
                    Ok(0)
                }
                MmioOp::Read32 { reg } => {
                    reads += 1;
                    Ok(reg + 100)
                }
                MmioOp::Poll32 { .. } => Err(-22),
            },
            &ops,
            || {},
        );
        assert_eq!(result, Ok(102));
        assert_eq!(reads, 1);

        // A poll that never matches is a timeout, never a silent success.
        let poll = [MmioOp::Poll32 {
            reg: 0x10_0c80,
            mask: 1 << 15,
            expect: 0,
        }];
        let result: Result<u32, ExecError<()>> = exec_mmio_ops(
            |op| match op {
                MmioOp::Read32 { .. } => Ok(1 << 15),
                MmioOp::Write32 { .. } => Ok(0),
                MmioOp::Poll32 { .. } => unreachable!(),
            },
            &poll,
            || {},
        );
        assert_eq!(result, Err(ExecError::Timeout));

        // A poll that observes a lost BAR0 (`0xffff_ffff`) fails immediately.
        let result: Result<u32, ExecError<()>> = exec_mmio_ops(
            |op| match op {
                MmioOp::Read32 { .. } => Ok(u32::MAX),
                MmioOp::Write32 { .. } => Ok(0),
                MmioOp::Poll32 { .. } => unreachable!(),
            },
            &poll,
            || {},
        );
        assert_eq!(result, Err(ExecError::BusLost));

        // `0xbad*` PRI error readbacks are also bus loss.
        let result: Result<u32, ExecError<()>> = exec_mmio_ops(
            |op| match op {
                MmioOp::Read32 { .. } => Ok(0xbad0_0001),
                MmioOp::Write32 { .. } => Ok(0),
                MmioOp::Poll32 { .. } => unreachable!(),
            },
            &poll,
            || {},
        );
        assert_eq!(result, Err(ExecError::BusLost));

        // A matching poll succeeds with the matched value as the last read.
        let mut values = [1u32 << 15, 1 << 15, 0, 0x42].into_iter();
        let result: Result<u32, ExecError<()>> = exec_mmio_ops(
            |op| match op {
                MmioOp::Read32 { .. } => Ok(values.next().unwrap()),
                MmioOp::Write32 { .. } => Ok(0),
                MmioOp::Poll32 { .. } => unreachable!(),
            },
            &poll,
            || {},
        );
        assert_eq!(result, Ok(0));

        // Provider errors are preserved.
        let result: Result<u32, ExecError<&str>> = exec_mmio_ops(
            |op| match op {
                MmioOp::Read32 { .. } => Err("gone"),
                MmioOp::Write32 { .. } => Ok(0),
                MmioOp::Poll32 { .. } => unreachable!(),
            },
            &[MmioOp::Read32 { reg: 3 }],
            || {},
        );
        assert_eq!(result, Err(ExecError::Register("gone")));
    }

    #[test]
    fn maxwell_pascal_vram_sizing_mmu_v1_walk_and_video_bases_match_580_rea() {
        // _nv041678rm: 0x1183a4 << 20
        assert_eq!(
            mmu_v1::vram_bytes_from_cstatus(8192),
            Some(8 * 1024 * 1024 * 1024)
        );
        assert_eq!(
            mmu_v1::vram_bytes_from_cstatus(12288),
            Some(12 * 1024 * 1024 * 1024)
        );
        assert_eq!(mmu_v1::vram_bytes_from_cstatus(0), None);
        assert_eq!(mmu_v1::vram_bytes_from_cstatus(u32::MAX), None);

        // 2-level 40-bit MMU v1 walk (64 KiB big page -> PDE bits 39:26, 4 KiB PTE bits 25:12)
        assert_eq!(
            mmu_v1::walk_index_4k(0x0000_0000_0402_3000, 16),
            Some((1, 0x23))
        );
        // 128 KiB big page -> PDE bits 39:27, 4 KiB PTE bits 26:12
        assert_eq!(
            mmu_v1::walk_index_4k(0x0000_0000_0801_0000, 17),
            Some((1, 0x10))
        );
        assert_eq!(mmu_v1::walk_index_4k(0x1000, 15), None);

        assert!(chip::ChipId::Gm204.uses_bar1_userd());
        assert!(!chip::ChipId::Gp102.has_scg_subcontexts());
        assert_eq!(chip::ChipId::Gm204.firmware_pack_name(), "gm20x.fw");
        assert_eq!(chip::ChipId::Gp100.firmware_pack_name(), "gp100.fw");
        assert_eq!(chip::ChipId::Gp102.firmware_pack_name(), "gp10x.fw");

        use crate::gpu::video_falcon::VideoEngine;
        assert_eq!(VideoEngine::Nvdec0.class_id_for_arch(0x124), 0xb0b0);
        assert_eq!(VideoEngine::Nvdec0.class_id_for_arch(0x130), 0xc1b0);
        assert_eq!(VideoEngine::Nvdec0.class_id_for_arch(0x132), 0xc2b0);
        assert_eq!(VideoEngine::Nvdec0.base_for_arch(0x172), 0x0084_8000);
    }

    /// Stock `_nv040663rm` writes `0x100cbc` and then reads `0x100c80` until bit 15
    /// (`PRI_FIFO_EMPTY`) is set. An idle MMU already shows it set, so the wait must match
    /// an idle readback and must not match a busy one.
    #[test]
    fn maxwell_tlb_invalidate_waits_for_pri_fifo_empty_set() {
        let ops = mmu_v1::encode_tlb_invalidate_mmio(mmu_v1::TlbInvalidateParams {
            pdb_phys: 0x0000_0001_2345_6000,
            pdb_is_sysmem: true,
            all_va: true,
            all_pdb: true,
            hubtlb_only: false,
            sys_membar: true,
            ack_type: 1,
        });
        let MmioOp::Poll32 { reg, mask, expect } = ops[2] else {
            panic!("the Maxwell invalidate must end in a poll");
        };
        assert_eq!(reg, 0x0010_0c80);
        let done = |ctrl: u32| ctrl & mask == expect;
        // Idle: FIFO space nonzero, PRI_FIFO_EMPTY set.
        assert!(done(0x0010_8000));
        // Busy: the invalidate is still in the FIFO.
        assert!(!done(0x0010_0000));
        assert_eq!((mask, expect), (1 << 15, 1 << 15));
    }

    /// Stock `_nv040639rm` (HAL slot `0x160`, called ahead of the trigger) reads `0x100c80`
    /// until bits 23:16 (`PRI_FIFO_SPACE`) are nonzero.
    #[test]
    fn maxwell_tlb_invalidate_space_is_pri_fifo_space_nonzero() {
        use mmu_v1::invalidate_space;
        assert!(invalidate_space(0x0010_8000));
        assert!(invalidate_space(0x0001_0000) && invalidate_space(0x0080_0000));
        // No space: every other bit set does not count.
        assert!(!invalidate_space(0xff00_ffff));
        assert!(!invalidate_space(0x0000_8000));
        // A lost bus reads all ones.
        assert!(!invalidate_space(u32::MAX));
    }

    /// The Maxwell arm of `LiveEngine::flush_tlb_checked` waits for PRI FIFO space before it
    /// runs the invalidate ops, in the order stock calls slots `0x160` and `0x168`.
    #[test]
    fn maxwell_flush_tlb_waits_for_space_before_the_invalidate() {
        let engine = include_str!("../../kernel/rmapi_engine.rs");
        let arm = engine
            .split_once("EngineArchMode::Maxwell(_) => {\n                let ops = mmu_v1::encode_tlb_invalidate_mmio")
            .and_then(|(_, rest)| rest.split_once("EngineArchMode::Pascal(_) => {"))
            .map(|(arm, _)| arm)
            .expect("Maxwell arm of flush_tlb_checked");
        let space = arm
            .find("self.poll_mmu_ctrl_checked(mmu_v1::invalidate_space)?;")
            .expect("PRI FIFO space wait");
        let run = arm
            .find("self.exec_legacy_mmio_checked(op)?;")
            .expect("invalidate ops");
        assert!(space < run);
    }

    #[test]
    fn pascal_invalidate_requires_fifo_empty() {
        use mmu_v2_pascal::{encode_tlb_invalidate_mmio, invalidate_done, invalidate_space};
        let idle = 0x0020_8001;
        assert!(invalidate_space(idle));
        assert!(!invalidate_space(0x0000_8001));
        assert!(!invalidate_space(u32::MAX));
        let params = mmu_v2_pascal::TlbInvalidateParams {
            pdb_phys: 0x1000,
            pdb_is_sysmem: false,
            all_va: true,
            all_pdb: true,
            replay_mode: 0,
            sys_membar: true,
            ack_type: 1,
            cache_level: 0,
        };
        let ops = encode_tlb_invalidate_mmio(params);
        let MmioOp::Poll32 { mask, expect, .. } = ops[3] else {
            panic!("the fourth op is the poll");
        };
        assert!(invalidate_done(idle));
        assert!(!invalidate_done(0x0001_0000));
        assert!(!invalidate_done(u32::MAX));
        assert_eq!(idle & mask, expect);
        assert_ne!(0x0001_0000 & mask, expect);
    }

    #[test]
    fn missing_pre_gsp_firmware_log_names_file_and_extractor() {
        fn has(hay: &[u8], needle: &[u8]) -> bool {
            hay.windows(needle.len()).any(|window| window == needle)
        }
        let cases: [(chip::ChipId, &[u8], &[u8]); 3] = [
            (
                chip::ChipId::Gp107,
                b"nvidia-rs/580.178.04/gp10x.fw",
                b"tools/extract_gv100_firmware.py --family gp10x",
            ),
            (
                chip::ChipId::Gp100,
                b"nvidia-rs/580.178.04/gp100.fw",
                b"tools/extract_gv100_firmware.py --family gp100",
            ),
            (
                chip::ChipId::Gm204,
                b"nvidia-rs/580.178.04/gm20x.fw",
                b"tools/extract_gv100_firmware.py --family gm20x",
            ),
        ];
        for (id, path, hint) in cases {
            let msg = id.missing_firmware_log();
            assert_eq!(
                msg.last().copied(),
                Some(0),
                "{id:?} log is not NUL-terminated"
            );
            assert!(has(msg, path), "{id:?} log does not name {path:?}: {msg:?}");
            assert!(
                has(msg, hint),
                "{id:?} log does not name the extractor: {msg:?}"
            );
        }
        assert_eq!(
            chip::ChipId::Gp102.missing_firmware_log(),
            chip::ChipId::Gp107.missing_firmware_log()
        );
        assert_eq!(
            chip::ChipId::Gm107.missing_firmware_log(),
            chip::ChipId::Gm204.missing_firmware_log()
        );
    }

    struct MockBar0 {
        mmu: u32,
        ltc: u32,
        writes: std::vec::Vec<(u32, u32)>,
        reads: usize,
        ignore_mmu_writes: bool,
        ignore_ltc_writes: bool,
        ltc_post_write_readback: Option<u32>,
        ltc_written: bool,
    }

    impl MockBar0 {
        fn new(mmu: u32, ltc: u32) -> Self {
            Self {
                mmu,
                ltc,
                writes: std::vec::Vec::new(),
                reads: 0,
                ignore_mmu_writes: false,
                ignore_ltc_writes: false,
                ltc_post_write_readback: None,
                ltc_written: false,
            }
        }
    }

    impl crate::gpu::registers::RegisterIo for MockBar0 {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            self.reads += 1;
            match offset {
                mmu_v1::NV_PFB_PRI_MMU_CTRL => Ok(self.mmu),
                mmu_v1::NV_PLTCG_LTCS_LTSS_BIG_PAGE_CTRL => {
                    if self.ltc_written
                        && let Some(override_val) = self.ltc_post_write_readback
                    {
                        return Ok(override_val);
                    }
                    Ok(self.ltc)
                }
                _ => Err(NvStatus(0x1f)),
            }
        }
        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            self.writes.push((offset, value));
            match offset {
                mmu_v1::NV_PFB_PRI_MMU_CTRL => {
                    if !self.ignore_mmu_writes {
                        self.mmu = value;
                    }
                }
                mmu_v1::NV_PLTCG_LTCS_LTSS_BIG_PAGE_CTRL => {
                    self.ltc_written = true;
                    if !self.ignore_ltc_writes {
                        self.ltc = value;
                    }
                }
                _ => return Err(NvStatus(0x1f)),
            }
            Ok(())
        }
    }

    #[test]
    fn gm10x_big_page_init_clears_mmu_bit0_and_sets_ltc_bit1() {
        for chip in [chip::ChipId::Gm107, chip::ChipId::Gm108] {
            let mut io = MockBar0::new(0x0020_8001, 0x3f80_0ff1);
            let res = mmu_v1::init_gm10x_big_page_128k(chip, &mut io)
                .unwrap()
                .expect("GM10x must return Some");
            assert_eq!(res.mmu_ctrl_before, 0x0020_8001);
            assert_eq!(res.mmu_ctrl_after, 0x0020_8000);
            assert_eq!(res.ltc_ctrl_before, 0x3f80_0ff1);
            assert_eq!(res.ltc_ctrl_after, 0x3f80_0ff3);
            assert_eq!(
                io.writes,
                std::vec![
                    (mmu_v1::NV_PFB_PRI_MMU_CTRL, 0x0020_8000),
                    (mmu_v1::NV_PLTCG_LTCS_LTSS_BIG_PAGE_CTRL, 0x3f80_0ff3),
                ]
            );
        }
    }

    #[test]
    fn gm10x_big_page_init_is_idempotent_when_already_128k() {
        let mut io = MockBar0::new(0x0020_8000, 0x3f80_0ff3);
        let res = mmu_v1::init_gm10x_big_page_128k(chip::ChipId::Gm107, &mut io)
            .unwrap()
            .unwrap();
        assert_eq!(res.mmu_ctrl_after, 0x0020_8000);
        assert_eq!(res.ltc_ctrl_after, 0x3f80_0ff3);
        assert!(io.writes.is_empty(), "stock-prepared card needs no writes");
        assert_eq!(io.reads, 2);
    }

    #[test]
    fn gm10x_big_page_init_skips_non_gm10x_chips() {
        for chip in [
            chip::ChipId::Gm200,
            chip::ChipId::Gm204,
            chip::ChipId::Gm206,
            chip::ChipId::Gp100,
            chip::ChipId::Gp104,
            chip::ChipId::Gp107,
        ] {
            let mut io = MockBar0::new(0x0020_8001, 0x3f80_0ff1);
            assert_eq!(mmu_v1::init_gm10x_big_page_128k(chip, &mut io), Ok(None));
            assert_eq!(io.reads, 0, "{chip:?} must not read BAR0");
            assert!(io.writes.is_empty(), "{chip:?} must not write BAR0");
        }
    }

    #[test]
    fn gm10x_big_page_init_rejects_unreadable_bar0_and_unlatched_writes() {
        for bad in [u32::MAX, 0xbadf_1201] {
            let mut io = MockBar0::new(bad, 0x3f80_0ff3);
            assert_eq!(
                mmu_v1::init_gm10x_big_page_128k(chip::ChipId::Gm107, &mut io),
                Err(NvStatus(0xffff))
            );
            assert!(io.writes.is_empty());

            // Both already-configured and 64 KiB initial MMU values must fail
            // before writing when LTC is unreadable.
            for mmu in [0x0020_8000, 0x0020_8001] {
                let mut io2 = MockBar0::new(mmu, bad);
                assert_eq!(
                    mmu_v1::init_gm10x_big_page_128k(chip::ChipId::Gm107, &mut io2),
                    Err(NvStatus(0xffff))
                );
                assert!(io2.writes.is_empty(), "must not write MMU when LTC is bad");
                assert_eq!(io2.mmu, mmu);
            }
        }

        // Write does not latch in MMU_CTRL -> error.
        let mut stuck_mmu = MockBar0::new(0x0020_8001, 0x3f80_0ff3);
        stuck_mmu.ignore_mmu_writes = true;
        assert_eq!(
            mmu_v1::init_gm10x_big_page_128k(chip::ChipId::Gm107, &mut stuck_mmu),
            Err(NvStatus(0xffff))
        );

        // Write does not latch in LTC_BIG_PAGE_CTRL when MMU was already 128 KiB -> error,
        // no spurious MMU write.
        let mut stuck_ltc = MockBar0::new(0x0020_8000, 0x3f80_0ff1);
        stuck_ltc.ignore_ltc_writes = true;
        assert_eq!(
            mmu_v1::init_gm10x_big_page_128k(chip::ChipId::Gm107, &mut stuck_ltc),
            Err(NvStatus(0xffff))
        );
        assert_eq!(
            stuck_ltc.writes,
            std::vec![(mmu_v1::NV_PLTCG_LTCS_LTSS_BIG_PAGE_CTRL, 0x3f80_0ff3)]
        );
    }

    #[test]
    fn gm10x_big_page_init_restores_mmu_when_ltc_write_fails_to_latch() {
        let mut io = MockBar0::new(0x0020_8001, 0x3f80_0ff1);
        io.ignore_ltc_writes = true;
        assert_eq!(
            mmu_v1::init_gm10x_big_page_128k(chip::ChipId::Gm107, &mut io),
            Err(NvStatus(0xffff))
        );
        assert_eq!(
            io.mmu, 0x0020_8001,
            "MMU_CTRL must be restored to prior value if LTC fails to latch"
        );
        assert_eq!(
            io.writes,
            std::vec![
                (mmu_v1::NV_PFB_PRI_MMU_CTRL, 0x0020_8000),
                (mmu_v1::NV_PLTCG_LTCS_LTSS_BIG_PAGE_CTRL, 0x3f80_0ff3),
                (mmu_v1::NV_PFB_PRI_MMU_CTRL, 0x0020_8001),
            ]
        );
    }

    #[test]
    fn gm10x_big_page_init_does_not_restore_mmu_when_ltc_readback_is_unreadable() {
        for bad in [u32::MAX, 0xbadf_1201] {
            let mut io = MockBar0::new(0x0020_8001, 0x3f80_0ff1);
            io.ltc_post_write_readback = Some(bad);
            assert_eq!(
                mmu_v1::init_gm10x_big_page_128k(chip::ChipId::Gm107, &mut io),
                Err(NvStatus(0xffff))
            );
            assert_eq!(
                io.writes,
                std::vec![
                    (mmu_v1::NV_PFB_PRI_MMU_CTRL, 0x0020_8000),
                    (mmu_v1::NV_PLTCG_LTCS_LTSS_BIG_PAGE_CTRL, 0x3f80_0ff3),
                ],
                "unreadable LTC readback must abort without speculative MMU restore"
            );
            assert_eq!(io.mmu, 0x0020_8000);
        }
    }

    #[test]
    fn legacy_start_wires_gm10x_big_page_128k_init_before_acr() {
        let src = include_str!("../../kernel/adapter_start.rs");
        let start = src
            .find("fn boot_maxwell_pascal_pre_gsp_inner(")
            .expect("boot_maxwell_pascal_pre_gsp_inner present in adapter_start.rs");
        let body = &src[start..];
        let bp_pos = body
            .find("init_gm10x_big_page_128k")
            .expect("boot_maxwell_pascal_pre_gsp_inner must call init_gm10x_big_page_128k");
        let acr_pos = body
            .find("pre_gsp_boot::acr_bootstrap_plan")
            .expect("acr_bootstrap_plan present");
        assert!(
            bp_pos < acr_pos,
            "GM10x big-page mode init must run before ACR / engine bring-up"
        );
    }
}
