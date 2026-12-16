//! Exact Hopper (GH100) & Blackwell (GB100/GB202) 6-level 57-bit MMU V3 page-table entry
//! encoders and page-tree geometry, matching NVIDIA 580.178.04 `nvidia-uvm/uvm_hopper_mmu.c`,
//! `nvidia-uvm/uvm_blackwell_mmu.c`, and `hwref/hopper/gh100/dev_mmu.h` bit-for-bit.
//!
//! Hardware page-tree layout (`uvm_hopper_mmu.c:24-32`, `uvm_blackwell_mmu.c:24-32`):
//! - Depth 0: PDE4 (`56:56`, 1 bit, 2 entries x 8 B, 4 KiB-aligned)
//! - Depth 1: PDE3 (`55:47`, 9 bits, 512 entries x 8 B)
//! - Depth 2: PDE2 (`46:38`, 9 bits; or 256 GiB leaf PTE on Blackwell discrete)
//! - Depth 3: PDE1 (`37:29`, 9 bits; or 512 MiB leaf PTE on Hopper/Blackwell)
//! - Depth 4: PDE0 (`28:21`, 8 bits, 256 dual entries x 16 B: low = BIG 64K, high = SMALL 4K; or 2 MiB PTE)
//! - Depth 5: PTE_64K (`20:16`, 5 bits, 256 B table) / PTE_4K (`20:12`, 9 bits, 4 KiB table)

use super::va_space::Protection;

pub const PAGE_4K: u64 = 1 << 12;
pub const PAGE_64K: u64 = 1 << 16;
pub const PAGE_2M: u64 = 1 << 21;
pub const PAGE_512M: u64 = 1 << 29;
pub const PAGE_256G: u64 = 1 << 38;

pub const NUM_VA_BITS: u32 = 57;

/// `NV_MMU_VER3_PTE_APERTURE_*` (bits 2:1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aperture {
    Video,
    Peer(u8),
    SystemCoherent,
    SystemNonCoherent,
}

/// `NV_MMU_VER3_PDE_APERTURE_*` (bits 2:1) and `DUAL_PDE_APERTURE_SMALL_*` (bits 66:65).
pub const PDE_APERTURE_INVALID: u64 = 0 << 1;
pub const PDE_APERTURE_VIDEO_MEMORY: u64 = 1 << 1;
pub const PDE_APERTURE_SYSTEM_COHERENT_MEMORY: u64 = 2 << 1;
pub const PDE_APERTURE_SYSTEM_NON_COHERENT_MEMORY: u64 = 3 << 1;

/// `NV_MMU_VER3_PDE_PCF_*` (bits 5:3, also `DUAL_PDE_PCF_BIG` 5:3 and `PCF_SMALL` 69:67).
pub const PDE_PCF_VALID_CACHED_ATS_ALLOWED: u64 = 0x0;
pub const PDE_PCF_VALID_UNCACHED_ATS_ALLOWED: u64 = 0x1;
pub const PDE_PCF_VALID_CACHED_ATS_NOT_ALLOWED: u64 = 0x2;
pub const PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED: u64 = 0x3;
pub const PDE_PCF_INVALID_ATS_ALLOWED: u64 = 0x0;
pub const PDE_PCF_SPARSE_ATS_ALLOWED: u64 = 0x1;
pub const PDE_PCF_INVALID_ATS_NOT_ALLOWED: u64 = 0x2;
pub const PDE_PCF_SPARSE_ATS_NOT_ALLOWED: u64 = 0x3;

/// `NV_MMU_VER3_PTE_VALID_TRUE` (bit 0).
pub const PTE_VALID_TRUE: u64 = 1 << 0;

/// `NV_MMU_VER3_PTE_PCF_*` invalid-entry encodings (bits 7:3 when VALID=0).
pub const PTE_PCF_INVALID: u64 = 0x00;
pub const PTE_PCF_SPARSE: u64 = 0x01;
pub const PTE_PCF_MAPPING_NOWHERE: u64 = 0x02;
pub const PTE_PCF_NO_VALID_4KB_PAGE: u64 = 0x03;

/// `NV_MMU_VER3_PTE_PCF_*` valid-entry encodings (bits 7:3 when VALID=1).
pub const PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACE: u64 = 0x00;
pub const PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACE: u64 = 0x01;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACE: u64 = 0x08;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACE: u64 = 0x09;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACE: u64 = 0x0c;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACE: u64 = 0x0d;
pub const PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD: u64 = 0x10;
pub const PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD: u64 = 0x11;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACD: u64 = 0x18;
pub const PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACD: u64 = 0x19;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACD: u64 = 0x1c;
pub const PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACD: u64 = 0x1d;
pub const PTE_PCF_PRIVILEGE_RO_NO_ATOMIC_UNCACHED_ACD: u64 = 0x1f;

/// `NV_MMU_PTE_KIND_*` for Hopper/Blackwell (`hwref/hopper/gh100/dev_mmu.h`, bits 11:8).
pub const PTE_KIND_PITCH: u64 = 0x0;
pub const PTE_KIND_GENERIC_MEMORY: u64 = 0x6;
pub const PTE_KIND_SMSKED_MESSAGE: u64 = 0xf;

/// Supported page-size bitmask for Hopper (`uvm_hopper_mmu.c`).
pub const HOPPER_PAGE_SIZES: u64 = PAGE_512M | PAGE_2M | PAGE_64K | PAGE_4K;
/// Supported page-size bitmask for Blackwell discrete (`uvm_blackwell_mmu.c:60`).
pub const BLACKWELL_PAGE_SIZES: u64 = PAGE_256G | PAGE_512M | PAGE_2M | PAGE_64K | PAGE_4K;
/// Supported page-size bitmask for Blackwell integrated (`uvm_blackwell_mmu.c:65`).
pub const BLACKWELL_INTEGRATED_PAGE_SIZES: u64 = PAGE_2M | PAGE_64K | PAGE_4K;

/// Page-table depth for a given page size (`page_table_depth_hopper` / `page_table_depth_blackwell`).
#[inline]
pub const fn page_table_depth(page_size: u64, blackwell_256g: bool) -> u32 {
    match page_size {
        PAGE_2M => 4,
        PAGE_512M => 3,
        PAGE_256G if blackwell_256g => 2,
        _ => 5,
    }
}

/// Number of 64-bit words per index at `depth` (`entries_per_index_hopper`).
#[inline]
pub const fn entries_per_index(depth: u32) -> u32 {
    if depth == 4 {
        2
    } else {
        1
    }
}

/// Byte size of one directory/table entry at `depth` (`entry_size_hopper`).
#[inline]
pub const fn entry_size(depth: u32) -> usize {
    (entries_per_index(depth) as usize) * 8
}

/// Number of VA index bits consumed at `depth` (`index_bits_hopper`).
#[inline]
pub const fn index_bits(depth: u32, page_size: u64) -> u32 {
    match depth {
        0 => 1,
        1..=3 => 9,
        4 => 8,
        5 => match page_size {
            PAGE_4K => 9,
            PAGE_64K => 5,
            _ => 0,
        },
        _ => 0,
    }
}

/// Byte allocation size of the table at `depth` (`allocation_size_hopper`).
#[inline]
pub const fn allocation_size(depth: u32, page_size: u64) -> usize {
    if depth == 5 && page_size == PAGE_64K {
        256
    } else {
        4096
    }
}

/// Extracts the 6 Hopper/Blackwell 57-bit VA indices `(pde4, pde3, pde2, pde1, pde0, pte4k)`.
#[inline]
pub const fn va_indices_4k(va: u64) -> (u16, u16, u16, u16, u16, u16) {
    (
        ((va >> 56) & 0x1) as u16,
        ((va >> 47) & 0x1ff) as u16,
        ((va >> 38) & 0x1ff) as u16,
        ((va >> 29) & 0x1ff) as u16,
        ((va >> 21) & 0xff) as u16,
        ((va >> 12) & 0x1ff) as u16,
    )
}

/// Exact `pte_pcf` (`uvm_hopper_mmu.c:129-172`).
#[inline]
pub const fn pte_pcf(prot: Protection, cached: bool, access_counters_enabled: bool) -> u64 {
    match (access_counters_enabled, prot, cached) {
        (true, Protection::ReadOnly, true) => PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACE,
        (true, Protection::ReadOnly, false) => PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACE,
        (true, Protection::ReadWrite, true) => PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACE,
        (true, Protection::ReadWrite, false) => PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACE,
        (true, Protection::ReadWriteAtomic, true) => PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACE,
        (true, Protection::ReadWriteAtomic, false) => PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACE,
        (false, Protection::ReadOnly, true) => PTE_PCF_REGULAR_RO_NO_ATOMIC_CACHED_ACD,
        (false, Protection::ReadOnly, false) => PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACD,
        (false, Protection::ReadWrite, true) => PTE_PCF_REGULAR_RW_NO_ATOMIC_CACHED_ACD,
        (false, Protection::ReadWrite, false) => PTE_PCF_REGULAR_RW_NO_ATOMIC_UNCACHED_ACD,
        (false, Protection::ReadWriteAtomic, true) => PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD,
        (false, Protection::ReadWriteAtomic, false) => PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD,
    }
}

/// Exact `make_pte_hopper` (`uvm_hopper_mmu.c:174-218`), shared by Hopper and Blackwell.
#[inline]
pub const fn make_pte(
    aperture: Aperture,
    phys: u64,
    prot: Protection,
    cached: bool,
    access_counters_enabled: bool,
) -> u64 {
    let ap_bits: u64 = match aperture {
        Aperture::Video => 0,
        Aperture::Peer(_) => 1,
        Aperture::SystemCoherent => 2,
        Aperture::SystemNonCoherent => 3,
    };
    let pcf = pte_pcf(prot, cached, access_counters_enabled);
    let shifted = phys >> 12;
    let addr_bits = match aperture {
        // NV_MMU_VER3_PTE_ADDRESS_VID 39:12 (28 bits)
        Aperture::Video => (shifted & 0x0fff_ffff) << 12,
        // NV_MMU_VER3_PTE_ADDRESS_SYS / PEER 51:12 (40 bits)
        Aperture::Peer(_) | Aperture::SystemCoherent | Aperture::SystemNonCoherent => {
            (shifted & 0x00ff_ffff_ffff) << 12
        }
    };
    let peer_bits = match aperture {
        Aperture::Peer(id) => ((id as u64) & 0x7) << 61,
        _ => 0,
    };
    PTE_VALID_TRUE
        | (ap_bits << 1)
        | (pcf << 3)
        | (PTE_KIND_GENERIC_MEMORY << 8)
        | addr_bits
        | peer_bits
}

/// The 4 KiB PTE of page `page` (0..512) of the 2 MiB window that the 2 MiB PTE `pte_2m` maps: the same aperture, PCF,
/// kind and peer bits, the address advanced by `page` pages. Stock builds 2 MiB and 4 KiB PTEs with the same
/// `make_pte_hopper` (580.178.04 uvm_hopper_mmu.c:174-218; Blackwell copies Hopper's HAL and replaces only
/// `page_table_depth`, uvm_blackwell_mmu.c:68-86), whose address field holds `phys >> 12` from bit 12 for every
/// aperture (`ADDRESS_VID` 39:12, uvm_hopper_mmu.c:46; `ADDRESS` 51:12, hwref gh100 dev_mmu.h:536). A 2 MiB-aligned
/// address leaves bits 20:12 zero, so OR-ing the page index in equals `make_pte` of `phys + page * 4 KiB`. The V2
/// counterpart is `mmu_v2::split_2m_pte`, whose address field starts at bit 8.
#[inline]
pub const fn split_2m_pte(pte_2m: u64, page: usize) -> u64 {
    pte_2m | ((page as u64 & 0x1ff) << 12)
}

/// A PTE as NVIDIA's kernel side writes it (`kgmmuTranslatePtePcfFromSw_GH100`): access counters off, system memory
/// coherent and uncached, video memory cached, read-only without atomics. `kind`: `NV_MMU_PTE_KIND_*` (4 bits here).
#[inline]
pub const fn make_rm_pte(
    phys: u64,
    sysmem: bool,
    kind: u8,
    privileged: bool,
    read_only: bool,
) -> u64 {
    // NV_MMU_VER3_PTE_PCF: 0 uncached, 1 privilege, 2 read-only, 3 no atomics, 4 access counters disabled
    let pcf = 0x10
        | if sysmem { 0x1 } else { 0 }
        | if privileged { 0x2 } else { 0 }
        | if read_only { 0xc } else { 0 };
    PTE_VALID_TRUE
        | if sysmem { 2 << 1 } else { 0 }
        | (pcf << 3)
        | ((kind as u64 & 0xf) << 8)
        | (phys & PDE_ADDRESS)
}

/// The V3 form of a leaf PTE in the V2 format with a Turing or later kind (`mmu_v2::make_pte_4k_kind` and the like, whose
/// Volta kinds are already mapped): the same memory, protection and caching. Access counters stay on, as `make_pte`
/// writes them for UVM. An invalid entry has no V3 counterpart of its own here and becomes 0; so does one whose kind does
/// not fit V3's four bits or whose address is above bit 51, so that an access faults instead of using another kind or page.
#[inline]
pub const fn from_v2_pte(v2: u64) -> u64 {
    use super::mmu_v2;
    let kind = v2 >> 56;
    if v2 & PTE_VALID_TRUE == 0 || kind > 0xf {
        return 0;
    }
    if kind == PTE_KIND_SMSKED_MESSAGE {
        return make_sked_reflected_pte();
    }
    let aperture = (v2 >> 1) & 3;
    // NV_MMU_VER2_PTE_ADDRESS_VID 32:8 (with the peer id in 35:33) or _SYS 53:8
    let (page, peer) = if aperture < 2 {
        (
            (v2 >> 8) & 0x01ff_ffff,
            if aperture == 1 { (v2 >> 33) & 7 } else { 0 },
        )
    } else {
        ((v2 >> 8) & 0x3fff_ffff_ffff, 0)
    };
    let pcf = if v2 & mmu_v2::PTE_VOL_TRUE != 0 {
        0x1
    } else {
        0
    } | if v2 & mmu_v2::PTE_PRIVILEGE_TRUE != 0 {
        0x2
    } else {
        0
    } | if v2 & mmu_v2::PTE_READ_ONLY_TRUE != 0 {
        0x4
    } else {
        0
    } | if v2 & mmu_v2::PTE_ATOMIC_DISABLE_TRUE != 0 {
        0x8
    } else {
        0
    };
    if page >> 40 != 0 {
        return 0; // above V3's address field
    }
    PTE_VALID_TRUE | (aperture << 1) | (pcf << 3) | (kind << 8) | (page << 12) | (peer << 61)
}

/// `NV_MMU_VER3_PDE_ADDRESS` / `_PTE_ADDRESS` (bits 51:12), in place.
pub const PDE_ADDRESS: u64 = 0x000f_ffff_ffff_f000;

/// The child table a directory entry points to: `None` for a PTE or an entry without one.
#[inline]
pub const fn pde_child(entry: u64) -> Option<u64> {
    if entry & PTE_VALID_TRUE != 0 || entry & PDE_APERTURE_SYSTEM_NON_COHERENT_MEMORY == 0 {
        None
    } else {
        Some(entry & PDE_ADDRESS)
    }
}

/// Exact `make_sked_reflected_pte_hopper` (`uvm_hopper_mmu.c:220-231`):
/// `VALID=1 | APERTURE=SYS_NON_COHERENT(3) | PCF=REGULAR_RW_ATOMIC_UNCACHED_ACE(1) | KIND=SMSKED_MESSAGE(0xf)`.
#[inline]
pub const fn make_sked_reflected_pte() -> u64 {
    PTE_VALID_TRUE
        | (3 << 1)
        | (PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACE << 3)
        | (PTE_KIND_SMSKED_MESSAGE << 8)
}

/// Exact `make_sparse_pte_hopper` (`uvm_hopper_mmu.c:233-237`): `VALID=0 | PCF=SPARSE(1)`.
#[inline]
pub const fn make_sparse_pte() -> u64 {
    PTE_PCF_SPARSE << 3
}

/// Sparse single-PDE entry (`IS_PTE=0 | APERTURE=INVALID(0) | PCF=SPARSE_ATS_*`).
#[inline]
pub const fn make_sparse_single_pde(ats_allowed: bool) -> u64 {
    let pcf = if ats_allowed {
        PDE_PCF_SPARSE_ATS_ALLOWED
    } else {
        PDE_PCF_SPARSE_ATS_NOT_ALLOWED
    };
    pcf << 3
}

/// Returns `true` when `entry` is a sparse MMU v3 PDE (`IS_PTE=0, APERTURE=INVALID, PCF=SPARSE_*`).
#[inline]
pub const fn is_sparse_single_pde(entry: u64) -> bool {
    let pcf = (entry >> 3) & 0x7;
    (entry & 0x7) == 0
        && (pcf == PDE_PCF_SPARSE_ATS_ALLOWED || pcf == PDE_PCF_SPARSE_ATS_NOT_ALLOWED)
}

/// Exact `unmapped_pte_hopper` (`uvm_hopper_mmu.c:239-251`):
/// `0` for non-64K, `VALID=0 | PCF=NO_VALID_4KB_PAGE(3)` for 64K.
#[inline]
pub const fn unmapped_pte(page_size: u64) -> u64 {
    if page_size == PAGE_64K {
        PTE_PCF_NO_VALID_4KB_PAGE << 3
    } else {
        0
    }
}

/// Exact `poisoned_pte_hopper` (`uvm_hopper_mmu.c:253-269`):
/// VID `0x2bad000000`, `PCF=PRIVILEGE_RO_NO_ATOMIC_UNCACHED_ACD(0x1f)`, `KIND=GENERIC_MEMORY(6)`.
#[inline]
pub const fn poisoned_pte() -> u64 {
    const POISON_ADDR: u64 = 0x2bad000000;
    PTE_VALID_TRUE
        | (PTE_PCF_PRIVILEGE_RO_NO_ATOMIC_UNCACHED_ACD << 3)
        | (PTE_KIND_GENERIC_MEMORY << 8)
        | (((POISON_ADDR >> 12) & 0x0fff_ffff) << 12)
}

/// Exact `single_pde_hopper` (`uvm_hopper_mmu.c:367-401`) for PDE4, PDE3, PDE2, PDE1.
#[inline]
pub const fn make_single_pde(phys: Option<(u64, bool)>, ats_allowed: bool) -> u64 {
    let pcf = match (phys.is_some(), ats_allowed) {
        (true, true) => PDE_PCF_VALID_UNCACHED_ATS_ALLOWED,
        (true, false) => PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED,
        (false, true) => PDE_PCF_INVALID_ATS_ALLOWED,
        (false, false) => PDE_PCF_INVALID_ATS_NOT_ALLOWED,
    };
    let mut bits = pcf << 3;
    if let Some((addr, is_video)) = phys {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        // IS_PTE=0 (bit 0 = 0), ADDRESS 51:12
        bits |= ap | (((addr >> 12) & 0x00ff_ffff_ffff) << 12);
    }
    bits
}

/// Exact `make_pde_hopper` dual PDE (depth 4 / PDE0, `uvm_hopper_mmu.c:403-501`).
/// Returns `[big_64k_half, small_4k_half]`.
#[inline]
pub const fn make_dual_pde(
    big: Option<(u64, bool)>,
    small: Option<(u64, bool)>,
    ats_allowed: bool,
) -> [u64; 2] {
    let big_pcf = match (big.is_some(), ats_allowed) {
        (true, true) => PDE_PCF_VALID_UNCACHED_ATS_ALLOWED,
        (true, false) => PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED,
        (false, true) => PDE_PCF_INVALID_ATS_ALLOWED,
        (false, false) => PDE_PCF_INVALID_ATS_NOT_ALLOWED,
    };
    let mut big_bits = big_pcf << 3;
    if let Some((addr, is_video)) = big {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        // NV_MMU_VER3_DUAL_PDE_ADDRESS_BIG 51:8 (shift = 8!)
        big_bits |= ap | (((addr >> 8) & 0x0fff_ffff_ffff) << 8);
    }

    let small_pcf = match (small.is_some(), ats_allowed) {
        (true, true) => PDE_PCF_VALID_UNCACHED_ATS_ALLOWED,
        (true, false) => PDE_PCF_VALID_UNCACHED_ATS_NOT_ALLOWED,
        (false, true) => PDE_PCF_INVALID_ATS_ALLOWED,
        (false, false) => PDE_PCF_INVALID_ATS_NOT_ALLOWED,
    };
    let mut small_bits = small_pcf << 3;
    if let Some((addr, is_video)) = small {
        let ap = if is_video {
            PDE_APERTURE_VIDEO_MEMORY
        } else {
            PDE_APERTURE_SYSTEM_COHERENT_MEMORY
        };
        // NV_MMU_VER3_DUAL_PDE_ADDRESS_SMALL 115:76 -> [51:12] in upper u64
        small_bits |= ap | (((addr >> 12) & 0x00ff_ffff_ffff) << 12);
    }

    [big_bits, small_bits]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_hopper_blackwell_pte_and_pde_encodings() {
        // SKED reflected PTE: VALID(1) | AP=3<<1 (6) | PCF=1<<3 (8) | KIND=0xf<<8 (0xf00) = 0xf0f
        assert_eq!(make_sked_reflected_pte(), 0x0000_0000_0000_0f0f);
        // Sparse PTE: VALID=0 | PCF=1<<3 = 0x8
        assert_eq!(make_sparse_pte(), 0x0000_0000_0000_0008);
        // Unmapped PTE: 0 for 4K/2M, 0x18 (PCF=3<<3) for 64K
        assert_eq!(unmapped_pte(PAGE_4K), 0);
        assert_eq!(unmapped_pte(PAGE_2M), 0);
        assert_eq!(unmapped_pte(PAGE_64K), 0x18);
        // Poisoned PTE: 0x2bad000000 | VALID(1) | PCF=0x1f<<3 (0xf8) | KIND=6<<8 (0x600)
        assert_eq!(poisoned_pte(), 0x0000_002b_ad00_06f9);

        // Sysmem coherent, uncached, ReadWriteAtomic, ACE=true
        // phys = 0x1_2345_6000 -> bits 51:12 = 0x1_2345_6000; VALID=1, AP=2<<1 (4), PCF=1<<3 (8), KIND=6<<8
        let pte = make_pte(
            Aperture::SystemCoherent,
            0x1_2345_6000,
            Protection::ReadWriteAtomic,
            false,
            true,
        );
        assert_eq!(pte, 0x0000_0001_2345_660d);

        // Peer 5, cached, ReadWrite, ACD (access_counters_enabled=false -> PCF=0x18<<3 = 0xc0)
        let peer_pte = make_pte(
            Aperture::Peer(5),
            0x0_8000_1000,
            Protection::ReadWrite,
            true,
            false,
        );
        assert_eq!(peer_pte, (5u64 << 61) | 0x0000_0000_8000_16c3);

        // Vidmem, cached, ReadOnly, ACE -> PCF=0x0c<<3 = 0x60, AP=0
        let vid_pte = make_pte(
            Aperture::Video,
            0x0_7fdf_0000,
            Protection::ReadOnly,
            true,
            true,
        );
        assert_eq!(vid_pte, 0x0000_0000_7fdf_0661);

        // Single PDE in vidmem, ATS allowed -> AP=1<<1 (2), PCF=1<<3 (8) -> 0xa
        assert_eq!(
            make_single_pde(Some((0x0_7ffe_0000, true)), true),
            0x0000_0000_7ffe_000a
        );
        // Single PDE invalid, ATS not allowed -> PCF=2<<3 = 0x10
        assert_eq!(make_single_pde(None, false), 0x10);

        // Dual PDE: big in sysmem 256B-aligned (0x1_0000_0100), small in vidmem 4K-aligned (0x7ffe_1000)
        let [big, small] = make_dual_pde(
            Some((0x1_0000_0100, false)),
            Some((0x0_7ffe_1000, true)),
            true,
        );
        assert_eq!(big, 0x0000_0001_0000_010c);
        assert_eq!(small, 0x0000_0000_7ffe_100a);
    }

    /// The doorbell page in BAR1 (`kfifoConstructUsermodeMemdescs_GH100`): register offset 0x30000 as coherent system
    /// memory of kind SMSKED_MESSAGE, uncached, access counters off.
    #[test]
    fn the_doorbell_pte() {
        let pte = make_rm_pte(0x3_0000, true, PTE_KIND_SMSKED_MESSAGE as u8, false, false);
        assert_eq!(pte, 0x3_0000 | 0xf << 8 | 0x11 << 3 | 2 << 1 | 1);
    }

    #[test]
    fn rm_pte_matches_the_named_pcf_values() {
        let pcf = |pte: u64| (pte >> 3) & 0x1f;
        let vid = make_rm_pte(0x2_e720_0000, false, 0x6, false, false);
        assert_eq!(vid, 0x2_e720_0000 | 0x600 | (0x10 << 3) | 1);
        assert_eq!(pcf(vid), PTE_PCF_REGULAR_RW_ATOMIC_CACHED_ACD);
        let sys = make_rm_pte(0x1_2345_6000, true, 0, false, false);
        assert_eq!(sys, 0x1_2345_6000 | (0x11 << 3) | (2 << 1) | 1);
        assert_eq!(pcf(sys), PTE_PCF_REGULAR_RW_ATOMIC_UNCACHED_ACD);
        assert_eq!(
            pcf(make_rm_pte(0, true, 0, false, true)),
            PTE_PCF_REGULAR_RO_NO_ATOMIC_UNCACHED_ACD
        );
        assert_eq!(
            pcf(make_rm_pte(0, true, 0, true, true)),
            PTE_PCF_PRIVILEGE_RO_NO_ATOMIC_UNCACHED_ACD
        );
        // the same entry the UVM side writes, but for its access counters flag
        assert_eq!(
            vid,
            make_pte(
                Aperture::Video,
                0x2_e720_0000,
                Protection::ReadWriteAtomic,
                true,
                false
            )
        );
    }

    #[test]
    fn from_v2_pte_equals_the_v3_encoder() {
        use crate::uvm::mmu_v2;
        const GENERIC: u64 = PTE_KIND_GENERIC_MEMORY;
        for prot in [
            Protection::ReadOnly,
            Protection::ReadWrite,
            Protection::ReadWriteAtomic,
        ] {
            for cached in [false, true] {
                let pa = 0x2_e71f_f000;
                assert_eq!(
                    from_v2_pte(mmu_v2::make_pte_4k_kind(pa, true, prot, cached, GENERIC)),
                    make_pte(Aperture::Video, pa, prot, cached, true)
                );
                let pa = 0x7f_2345_6000; // system memory above what 25 address bits hold
                assert_eq!(
                    from_v2_pte(mmu_v2::make_pte_4k_kind(pa, false, prot, cached, GENERIC)),
                    make_pte(Aperture::SystemCoherent, pa, prot, cached, true)
                );
                assert_eq!(
                    from_v2_pte(mmu_v2::make_pte_sys_non_coherent_4k_kind(
                        pa, prot, cached, GENERIC
                    )),
                    make_pte(Aperture::SystemNonCoherent, pa, prot, cached, true)
                );
                let pa = 0x8000_1000;
                assert_eq!(
                    from_v2_pte(mmu_v2::make_pte_peer_4k_kind(pa, 5, prot, cached, GENERIC)),
                    make_pte(Aperture::Peer(5), pa, prot, cached, true)
                );
            }
        }
        // the SKED page (its Volta kind 0xca mapped to 0x0f before), pitch, and invalid entries
        assert_eq!(from_v2_pte((0x0f << 56) | 1), make_sked_reflected_pte());
        assert_eq!(
            from_v2_pte(mmu_v2::make_pte_4k(
                0x1000,
                true,
                Protection::ReadWriteAtomic,
                true
            )),
            0x1001
        );
        assert_eq!(from_v2_pte(0), 0);
        // Kinds that only exist in eight bits: not 0xf (a reflected SKED entry) and not 0xb
        assert_eq!(from_v2_pte((0x1f << 56) | 1), 0);
        assert_eq!(from_v2_pte((0xdb << 56) | 1), 0);
        // system memory at the end of V3's address field, and one bit above it
        let sys = |pa| from_v2_pte(mmu_v2::make_pte_4k(pa, false, Protection::ReadWrite, true));
        assert_eq!(sys(PDE_ADDRESS) & PDE_ADDRESS, PDE_ADDRESS);
        assert_eq!(sys(1 << 52), 0);
    }

    #[test]
    fn pde_child_reads_back_what_the_encoders_write() {
        let pa = 0x2_e71f_f000;
        assert_eq!(
            pde_child(make_single_pde(Some((pa, true)), false)),
            Some(pa)
        );
        assert_eq!(
            pde_child(make_dual_pde(None, Some((pa, true)), false)[1]),
            Some(pa)
        );
        assert_eq!(pde_child(make_single_pde(None, false)), None);
        assert_eq!(pde_child(0), None);
        assert_eq!(pde_child(make_rm_pte(pa, false, 0, false, false)), None);
    }

    #[test]
    fn hopper_blackwell_page_tree_geometry() {
        assert_eq!(page_table_depth(PAGE_2M, false), 4);
        assert_eq!(page_table_depth(PAGE_512M, false), 3);
        assert_eq!(page_table_depth(PAGE_256G, false), 5);
        assert_eq!(page_table_depth(PAGE_256G, true), 2);
        assert_eq!(entries_per_index(4), 2);
        assert_eq!(entry_size(4), 16);
        assert_eq!(allocation_size(5, PAGE_64K), 256);
        assert_eq!(allocation_size(5, PAGE_4K), 4096);

        // 57-bit VA split
        let (i4, i3, i2, i1, i0, ip) = va_indices_4k(0x0100_0000_0000_0000);
        assert_eq!((i4, i3, i2, i1, i0, ip), (1, 0, 0, 0, 0, 0));
    }
}
