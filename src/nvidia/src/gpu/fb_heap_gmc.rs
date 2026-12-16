//! The heap the 615.71.09 CPU-RM reports for an AD10x GPU run by GSP-RM (Linux, PMA): `NV2080_CTRL_FB_INFO_INDEX_
//! HEAP_SIZE` is `pmaGetTotalMemory` (mem_mgr_gm107.c `_fbGetFbInfos`), the sum of the PMA regions, and CUDA reports
//! that sum as the device's total memory.
//!
//! How the CPU-RM gets there from GSP-RM's region table (static info `fbRegionInfoParams`):
//! * `memmgrInitBaseFbRegions_FWCLIENT` (mem_mgr_gsp_client.c) copies the regions; one with `reserved != 0` is a
//!   reserved region as a whole (`bRsvdRegion`), the others make up `fbUsableMemSize`;
//! * `memmgrCalcReservedFbSpace` (mem_mgr.c) sizes the CPU-RM reserved heap with `memmgrCalcReservedFbSpaceHal_GM107`
//!   ([`reserved_heap`]) and books it on the fastest non-reserved, non-protected region large enough to hold it
//!   (`bPreferSlowRegion` is false on Linux, so the slow part joins the fast one);
//! * `memmgrRegionSetupCommon` (mem_mgr_regions.c) splits that block off the top of the region as an internal-heap
//!   region;
//! * `memmgrPmaRegisterRegions` (mem_mgr.c) registers every region that is neither reserved nor internal.
//!
//! [`reserved_heap`] holds the parts of `memmgrCalcReservedFbSpaceHal_GM107` that apply to a GSP client on Linux:
//! the circular buffer (1 MiB, fast), USERD (2 MiB, `memmgrGetUserdReservedFbSpace_GM107`), runlist entries
//! (4096 * 8 * 7 * 2, `_GM107`), small and big page PTEs for the whole usable FB (`!RMCFG_FEATURE_PLATFORM_GSP`;
//! 4 KiB pages, 64 KiB big pages: `kgmmuGetMaxBigPageSize_GM107` returns 128 KiB only with per-VA-space big pages,
//! which kern_gmmu.c `_kgmmuInitRegistryOverrides` leaves off without `RmDisableBigPagePerAddressSpace`, so it returns
//! `defaultBigPageSize`, 64 KiB on AD10x in g_kern_gmmu_nvoc.c), the maximum context size (`memmgrGetMaxContextSize_
//! AD102` -> `_GA100` -> `_TU102`: 32 MiB with PMA plus 7 MiB for CeUtils; the GA100 100 MiB applies to GSP-RM only),
//! 1 MiB for UVM (`memmgrCalcReservedFbSpaceForUVM_GM107`), and the MMU fault buffers (0: both are in system memory
//! without confidential compute, `kgmmuFaultBufferGetAddressSpace`); no registry increase, no attribute buffer
//! (`memmgrGetGrHeapReservationSize_b2b553`), no fault method buffers (GSP-RM's). The sum is rounded up to 64 KiB.
//!
//! [`reserved_heap`] also takes the user register access map (`pGpu->userRegisterAccessMapSize`, what GSP-RM answers
//! to `NV2080_CTRL_CMD_INTERNAL_GPU_GET_USER_REGISTER_ACCESS_MAP`; 512 KiB on the RTX 4090 [O]).
//!
//! [`cpu_rm_reserved`] is the CPU-RM reserved memory (`memmgrPreInitReservedMemory_GM107`, sized for a GSP client):
//! display instance memory (0x10000 with a KernelDisplay), the BAR1 and BAR2 instance blocks
//! (`GF100_BUS_INSTANCEBLOCK_SIZE` each) and the BAR2 page directories and tables (`memmgrReserveBar2BackingStore`)
//! for the CPU-visible BAR2 aperture alone (`kbusSetBarsApertureSize_GM107`: `BUS_BAR2_APERTURE_MB`, 32 MiB without
//! `RMBar2ApertureSizeMB`; a FWCLIENT has no CPU-invisible part, `kbusGetVaLimitForBar2_FWCLIENT`), rounded up to
//! 64 KiB by `memmgrInitReservedMemory_GM107`. That function places it at the top of the last non-reserved,
//! non-protected region (`memmgrGetLastUsableFbRegion`; `bReservedMemAtBottom` is never set), 64 KiB aligned
//! downwards, as a region of its own (`CPU_RM_RESERVED`), and takes it off `fbUsableMemSize` before
//! `memmgrCalcReservedFbSpace` runs (`memmgrStateInitLocked_IMPL`). On the RTX 4090 it is 0x30000, as stock's
//! reservation table shows (`tools/probe_fb_stats.py`, `NV2080_CTRL_CMD_FB_STATS_GET`, `cpu.reserved` 196608) [O].
//!
//! The start of GSP-RM's usable region depends on what the CPU-RM sends GSP-RM: the UEFI console size
//! (`rm_get_uefi_console_size`, NVGMC_SI_CONSOLE_MEM_SIZE; 0x300000 for the RTX 4090's efifb console [O]) and
//! `NVGMC_SI_PLATFORM_FLAGS_RESERVE_ZERO_FB_ADDR_AS_REGION` (the AD10x HAL default); GSP-RM's usable region then
//! starts 0x3c0000 higher (stock 0x65a0000): under nvidia_rs the console size alone moved it to 0x64e0000, the flag
//! the last 0xc0000 [HW]. This shrinks `usable`.
//!
//! With these the stock parts are reproduced exactly: PTEs 0x3256000 for stock's usable size, circular buffer,
//! USERD, runlists, contexts, access map and UVM sum to 0x5e50000 after rounding, the stock reserved heap [O].

use crate::gpu::gsp_gmc::FbRegion;

const MIB: u64 = 1 << 20;
const PAGE_64K: u64 = 0x1_0000;
/// `kgmmuGetMaxBigPageSize_GM107` -> `defaultBigPageSize` (AD10x, per-VA-space big pages off).
const BIG_PAGE: u64 = 0x1_0000;

const fn round_up(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

/// `memmgrCalcReservedFbSpaceHal_GM107` for an AD10x GSP client on Linux: the CPU-RM reserved heap (fast + slow)
/// for `usable` bytes of non-reserved video memory and a user register access map of `access_map` bytes
/// (`pGpu->userRegisterAccessMapSize`, 0 when GSP-RM reports none), capped at half of `usable`.
pub const fn reserved_heap(usable: u64, access_map: u64) -> u64 {
    let fast = MIB; // circular buffer & fudge
    let small_pte = round_up(usable / 0x1000 * 8, 0x1000);
    let big_pte = round_up(usable / BIG_PAGE * 8, 0x1000);
    let userd = 2 * MIB;
    let runlist = 4096 * 8 * 7 * 2;
    let max_context = 32 * MIB + 7 * MIB;
    let uvm = MIB;
    let fault_buffers = 0;
    // the access map is added last, before the capping (`kgraphicsDoesUcodeSupportPrivAccessMap`: true on every GSP
    // chip, g_kernel_graphics_nvoc.c)
    let slow =
        userd + runlist + small_pte + big_pte + max_context + uvm + fault_buffers + access_map;
    let (fast, slow) = if fast + slow > usable / 2 {
        // `*rsvdFastSize * fbUsableMemSize / 2 / (*rsvdFastSize + *rsvdSlowSize)`, left to right
        let f = fast.saturating_mul(usable) / 2 / (fast + slow);
        (f, usable / 2 - f)
    } else {
        (fast, slow)
    };
    // !bPreferSlowRegion: everything in the fast region, rounded to 64 KiB
    round_up(fast + slow, PAGE_64K)
}

fn size(r: &FbRegion) -> u64 {
    r.limit.saturating_sub(r.base).saturating_add(1)
}

/// `GF100_BUS_INSTANCEBLOCK_SIZE`
const INSTANCE_BLOCK: u64 = 0x1000;
/// `RM_PAGE_SIZE`
const RM_PAGE: u64 = 0x1000;
/// `BUS_BAR2_APERTURE_MB`: a GSP client's CPU-visible BAR2 VA range, the whole BAR2 VA range of a FWCLIENT
const BAR2_APERTURE: u64 = 32 * MIB;
/// `kbusGetSizeOfBar2PageDirs_GM107` walks the directory levels from the root down to PD0, each entry's VA span
/// (`mmuFmtEntryVirtAddrMask + 1`) and size: MMU format version 2 (`kgmmuFmtInitLevels_GP10X`/`_GA10X`: PD3 [48:47],
/// PD2 [46:38], PD1 [37:29], PD0 [28:21] with dual 16-byte PDEs) and version 3 (`kgmmuFmtInitLevels_GH10X`: PD4 [56]
/// above them).
const BAR2_DIRS_V2: [(u32, u64); 4] = [(47, 8), (38, 8), (29, 8), (21, 16)];
const BAR2_DIRS_V3: [(u32, u64); 5] = [(56, 8), (47, 8), (38, 8), (29, 8), (21, 16)];
/// The 4 KiB page table level (`mmuFmtFindLevelWithPageShift(.., 12)`): [20:12], 8-byte PTEs.
const PT_SPAN_SHIFT: u32 = 21;
const PT_ENTRY: u64 = 8;

/// `_kbusGetSizeOfBar2PageDir_GM107` for the CPU-visible aperture `[0, BAR2_APERTURE - 1]`: the entries the range
/// needs (`NV_CEIL(vaLimit - vaBase, vaPerEntry)`, `vaLimit` inclusive), 4 KiB rounded.
const fn bar2_dir(span_shift: u32, entry: u64) -> u64 {
    round_up(
        (BAR2_APERTURE - 1).div_ceil(1 << span_shift) * entry,
        RM_PAGE,
    )
}

/// `kbusGetSizeOfBar2PageDirs_GM107` for a FWCLIENT (contiguous: no CPU-invisible part).
pub const fn bar2_page_dirs(mmu_v3: bool) -> u64 {
    let mut size = 0;
    let mut i = 0;
    if mmu_v3 {
        while i < BAR2_DIRS_V3.len() {
            size += bar2_dir(BAR2_DIRS_V3[i].0, BAR2_DIRS_V3[i].1);
            i += 1;
        }
    } else {
        while i < BAR2_DIRS_V2.len() {
            size += bar2_dir(BAR2_DIRS_V2[i].0, BAR2_DIRS_V2[i].1);
            i += 1;
        }
    }
    size
}

/// `kbusGetSizeOfBar2PageTables_GM107` for a FWCLIENT: `vaLimit` is the aperture size; whole 4 KiB-page tables
/// (`mmuFmtLevelSize`) when it spans at least one, else only the entries it needs.
pub const fn bar2_page_tables() -> u64 {
    let span = 1u64 << PT_SPAN_SHIFT;
    let floor = BAR2_APERTURE / span;
    if floor == 0 {
        BAR2_APERTURE.div_ceil(RM_PAGE) * PT_ENTRY
    } else {
        BAR2_APERTURE.div_ceil(span) * ((span / RM_PAGE) * PT_ENTRY)
    }
}

/// The CPU-RM reserved memory of a GSP client (`memmgrPreInitReservedMemory_GM107` with BAR instance blocks and
/// BAR2 page tables in video memory, the defaults without `RMInstLoc` overrides), rounded up to 64 KiB as
/// `memmgrInitReservedMemory_GM107` does. `display`: the GPU has a KernelDisplay.
pub const fn cpu_rm_reserved(display: bool, mmu_v3: bool) -> u64 {
    let mut a = if display { 0x1_0000 } else { 0 };
    // BAR1, then BAR2 instance block
    a = round_up(a, INSTANCE_BLOCK) + INSTANCE_BLOCK;
    a = round_up(a, INSTANCE_BLOCK) + INSTANCE_BLOCK;
    // memmgrReserveBar2BackingStore: page directories, then page tables, each 4 KiB aligned
    a = round_up(a, RM_PAGE) + bar2_page_dirs(mmu_v3);
    a = round_up(a, RM_PAGE) + bar2_page_tables();
    a = round_up(a, RM_PAGE);
    round_up(a, PAGE_64K)
}

/// The numbers of GSP-RM's region table that `pmaGetTotalMemory` depends on: the size of the non-reserved regions
/// (`fbUsableMemSize`), the last of them that is not protected (where the CPU-RM reserved memory goes) and the largest
/// of the others that may hold the reserved heap (not protected). Kept instead of the total because the access map
/// that the reserved heap includes is only known once GSP-RM answers controls. All zero: no region table (580).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PmaRegions {
    pub usable: u64,
    /// size of the last non-reserved, non-protected region (`memmgrGetLastUsableFbRegion`), 0 if there is none
    pub last: u64,
    /// end of that region (`limit + 1`)
    pub last_top: u64,
    /// size of the largest other non-reserved, non-protected region
    pub largest_other: u64,
}

impl PmaRegions {
    /// `None` without a usable region.
    pub fn of(regions: &[FbRegion]) -> Option<Self> {
        // GSP-RM's region table: a sum past u64 is a table the RM never builds, not a panic in the kernel
        let usable: u64 = regions
            .iter()
            .filter(|r| r.reserved == 0 && r.limit > r.base)
            .map(size)
            .try_fold(0u64, |acc, n| acc.checked_add(n))?;
        if usable == 0 {
            return None;
        }
        let holds = |r: &&FbRegion| r.reserved == 0 && !r.protected && r.limit > r.base;
        let last = regions.iter().rposition(|r| holds(&r));
        let largest_other = regions
            .iter()
            .enumerate()
            .filter(|(i, r)| Some(*i) != last && holds(r))
            .map(|(_, r)| size(r))
            .max()
            .unwrap_or(0);
        let (last, last_top) = match last {
            Some(i) => (size(&regions[i]), regions[i].limit.saturating_add(1)),
            None => (0, 0),
        };
        Some(Self {
            usable,
            last,
            last_top,
            largest_other,
        })
    }

    /// What `memmgrInitReservedMemory_GM107` takes off the top of the last usable region for `reserved` bytes of
    /// CPU-RM reserved memory: from the 64 KiB-aligned base below the region's end up to the end. 0 when the region is
    /// missing or too small (stock then fails the region insert).
    pub const fn cpu_rm_carve(&self, reserved: u64) -> u64 {
        if reserved == 0 || self.last_top < reserved {
            return 0;
        }
        let base = (self.last_top - reserved) / PAGE_64K * PAGE_64K;
        let carve = self.last_top - base;
        if carve > self.last {
            0
        } else {
            carve
        }
    }

    /// `pmaGetTotalMemory` after the CPU-RM's region setup: the CPU-RM reserved memory comes off the last usable
    /// region and `fbUsableMemSize`; then the reserved heap, sized for what is left, which `memmgrCalcReservedFbSpace`
    /// books on the fastest non-reserved, non-protected region that holds it (so it is carved whenever the largest
    /// such region does); nothing is carved when none does. 0 without a region table.
    pub const fn total(&self, access_map: u64, cpu_rm_reserved: u64) -> u64 {
        if self.usable == 0 {
            return 0;
        }
        let carve = self.cpu_rm_carve(cpu_rm_reserved);
        // `carve` is at most `last`, but rounded up to a page it can pass `usable` when region ends are not page
        // aligned (a table the RM does not build): nothing is left then, rather than an underflow in the kernel
        let usable = self
            .usable
            .saturating_sub(carve.div_ceil(RM_PAGE).saturating_mul(RM_PAGE));
        let last = self.last - carve;
        let largest = if last > self.largest_other {
            last
        } else {
            self.largest_other
        };
        let reserve = reserved_heap(usable, access_map);
        if largest >= reserve {
            // `largest` (`last - carve`) can be up to a page above `usable` (the carve comes off it page rounded)
            usable.saturating_sub(reserve)
        } else {
            usable
        }
    }
}

#[cfg(test)]
#[path = "fb_heap_gmc_tests.rs"]
mod tests;
