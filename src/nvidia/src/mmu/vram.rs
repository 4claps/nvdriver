//! Selected GV100 framebuffer ranges and unpublished allocation ownership.
//! LOCAL_MEMORY_RANGE is the original041679/043988 source, not BAR1 length.
//! Owning an arena does not initialize DRAM, scrub VPR, stop engines, or remove
//! OS framebuffer users. A kernel supplier must prove those before admission.
use super::pramin::Registers;
use core::{
    num::NonZeroU64,
    sync::atomic::{AtomicU64, Ordering},
};
use nv_rs_abi::NvStatus;
/// Register read by the original `_nv041679rm` local-memory-size HAL.
pub const LOCAL_MEMORY_RANGE: u32 = 0x0010_0ce0;
static NEXT: AtomicU64 = AtomicU64::new(1);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub start: u64,
    pub end: u64,
}
impl Range {
    fn overlap(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register(NvStatus),
    VprScrubRequired,
    Geometry,
    Busy,
    Capacity,
    Invalid,
    Foreign,
}
/// Original041679: register100ce0, ECC consumes one-sixteenth of the lower
/// range. This is addressable usable size, not a proof of trained/live memory.
pub fn usable_bytes(raw: u32) -> u64 {
    let bytes = u64::from((raw >> 4) & 0x3f) << ((raw & 15) + 20);
    if raw & (1 << 30) != 0 {
        bytes / 16 * 15
    } else {
        bytes
    }
}

/// Read the original local-memory-size HAL through a caller-owned register reader.
///
/// The caller selects the matching HAL and holds its register lock. This performs
/// one read, preserves the reader's error, and does not infer capacity from BAR1.
/// Zero remains zero, as in `_nv041679rm`; this does not establish DRAM readiness
/// or subtract firmware, display, or allocator reservations.
pub fn read_usable_bytes<E>(read: impl FnOnce(u32) -> Result<u32, E>) -> Result<u64, E> {
    read(LOCAL_MEMORY_RANGE).map(usable_bytes)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Discovered {
    bytes: u64,
    partitions: u32,
    wpr: [Option<Range>; 2],
}
impl Discovered {
    pub fn bytes(self) -> u64 {
        self.bytes
    }
    pub fn partitions(self) -> u32 {
        self.partitions
    }
    pub fn protected(self) -> [Option<Range>; 2] {
        self.wpr
    }
    /// Returns a copy whose addressable VRAM size is clamped downward to `limit_mb` MiB
    /// (`0` = unclamped) while preserving partition count and hardware WPR ranges.
    #[inline]
    pub const fn with_vram_limit_mb(mut self, limit_mb: u32) -> Self {
        self.bytes = clamp_vram_bytes(self.bytes, limit_mb);
        self
    }
}
/// `NV_PTOP_SCAL_NUM_FBPS`: FBP count read by the GM20x FBP-mask HAL `_nv044748rm` (`[4:0]`).
pub const MAXWELL_NUM_FBPS: u32 = 0x0002_2438;
/// `NV_PTOP_SCAL_NUM_FBPAS`: FBPA count read by the FBPA-mask HAL `_nv030402rm` (whole word).
pub const MAXWELL_NUM_FBPAS: u32 = 0x0002_243c;
/// `NV_PTOP_SCAL_NUM_FBPA_PER_FBP`: read by `_nv044884rm` (`[4:0]`).
pub const MAXWELL_NUM_FBPAS_PER_FBP: u32 = 0x0002_2458;
/// FBP floorsweep fuse word: OBJFUSE query `0xff000035`, which the GM20x fuse HAL `_nv029002rm`
/// resolves to fuse word `0xd38`, shift 0, mask `0xffff` (fuse block at `0x21000`).
pub const MAXWELL_FUSE_OPT_FBP: u32 = 0x0002_1d38;
/// FBIO (FBPA) floorsweep fuse word: OBJFUSE query `0xff000033`, resolved through
/// `_nv028950rm` to fuse word `0xc14`, shift 0, mask `0xffff` on GM10x and GM20x alike.
pub const MAXWELL_FUSE_OPT_FBIO: u32 = 0x0002_1c14;
/// Unicast `NV_PFBPA_CSTATUS` of FBPA 0. `_nv045583rm` forms the unicast address of FBPA `i`
/// as `((0x110 + i) << 12) + 0x20c`; `0x10f20c` is the broadcast copy, i.e. ONE partition's size.
pub const MAXWELL_FBPA_CSTATUS: u32 = 0x0011_020c;
pub const MAXWELL_FBPA_STRIDE: u32 = 0x1000;
/// `_nv045067rm` / `_nv043986rm` keep `[16:0]` of `CSTATUS` (MiB).
pub const MAXWELL_FBPA_CSTATUS_MB_MASK: u32 = 0x0001_ffff;
/// `NV_PTOP_SCAL_NUM_LTC_PER_FBP`: read by `_nv044974rm` (`[4:0]`).
pub const MAXWELL_NUM_LTCS_PER_FBP: u32 = 0x0002_2450;
/// Per-FBP LTC floorsweep fuse word of FBP 0: `_nv044756rm` reads raw fuse word
/// `0xd70 + 4 * fbp` through the fuse block (`0x21000`); bit set = LTC fused off.
pub const MAXWELL_FUSE_STATUS_OPT_LTC_FBP: u32 = 0x0002_1d70;

/// Exact `_nv030402rm` FBPA enable mask: `!fuse(0xff000033) & ((1 << num_fbpas) - 1)`.
///
/// The fuse word is masked to `[15:0]` before inversion, as `_nv028950rm` dictates.
const fn maxwell_fbpa_enable_mask(num_fbpas: u32, fbio_fuse: u32) -> u64 {
    let inverted = (!(fbio_fuse & 0xffff)) as u64;
    if num_fbpas == 0 {
        0
    } else if num_fbpas > 64 {
        inverted
    } else {
        inverted & (u64::MAX >> (64 - num_fbpas))
    }
}

/// Total Maxwell framebuffer the way 580.178.04 sizes it on GM10x (`_nv043986rm`) and GM20x
/// (`_nv043987rm`): the sum of every enabled FBPA's own `NV_PFBPA_CSTATUS` (MiB in `[16:0]`).
///
/// On Maxwell the `_nv005925rm` local-memory-size slot is `_nv041677rm`, which returns
/// `NV_ERR_NOT_SUPPORTED` (`0x56`) and reads nothing; the real size comes from this sum.
/// - GM10x: iterate every bit of the FBPA enable mask ([`maxwell_fbpa_enable_mask`]).
/// - GM20x: iterate FBP `i` in `!fuse(0xff000035) & ((1 << NUM_FBPS) - 1)`, and inside it the
///   FBPA bits `j` of `(fbpa_mask >> (i * per_fbp)) & ((1 << per_fbp) - 1)` (`_nv044742rm`), reading
///   physical FBPA `i * per_fbp + j`. An FBP whose LTC mask
///   `!fuse(0x21d70 + 4 * i) & ((1 << NUM_LTC_PER_FBP) - 1)` (`_nv044756rm`) is empty is skipped,
///   as stock does after its assert.
///
/// Returns `None` (caller falls back) on any unreadable/`0xbadf....` register, an empty mask, a
/// zero FBPA- or LTC-per-FBP count (stock asserts there), or an empty sum. Not modelled: the
/// virtualised-part branches (`OBJGPU+0x4de4`, `+0x52fc`) and the `+0x4360` bit 2 LTC-mask override.
pub fn read_maxwell_fb_bytes(
    gm20x: bool,
    mut read32: impl FnMut(u32) -> Option<u32>,
) -> Option<u64> {
    let mut rd = |reg: u32| read32(reg).filter(|&v| v != 0xffff_ffff && (v >> 20) != 0xbad);
    let num_fbpas = rd(MAXWELL_NUM_FBPAS)?;
    let fbpa_mask = maxwell_fbpa_enable_mask(num_fbpas, rd(MAXWELL_FUSE_OPT_FBIO)?);
    if fbpa_mask == 0 {
        return None;
    }
    fn cstatus_mb(rd: &mut impl FnMut(u32) -> Option<u32>, fbpa: u32) -> Option<u64> {
        let reg = MAXWELL_FBPA_CSTATUS.checked_add(fbpa.checked_mul(MAXWELL_FBPA_STRIDE)?)?;
        Some(u64::from(rd(reg)? & MAXWELL_FBPA_CSTATUS_MB_MASK))
    }
    let mut total_mb = 0u64;
    if gm20x {
        let num_fbps = rd(MAXWELL_NUM_FBPS)? & 0x1f;
        let fbp_fuse = rd(MAXWELL_FUSE_OPT_FBP)? & 0xffff;
        let per_fbp = rd(MAXWELL_NUM_FBPAS_PER_FBP)? & 0x1f;
        let ltcs_per_fbp = rd(MAXWELL_NUM_LTCS_PER_FBP)? & 0x1f;
        if per_fbp == 0 || ltcs_per_fbp == 0 {
            return None;
        }
        let fbp_mask = !fbp_fuse & ((1u32 << num_fbps) - 1);
        for fbp in 0..num_fbps {
            if fbp_mask & (1 << fbp) == 0 {
                continue;
            }
            let ltc_fuse = rd(MAXWELL_FUSE_STATUS_OPT_LTC_FBP + 4 * fbp)?;
            if (!ltc_fuse & ((1u32 << ltcs_per_fbp) - 1)) == 0 {
                continue;
            }
            let shift = fbp * per_fbp;
            let sub = if shift >= 64 {
                0
            } else {
                (fbpa_mask >> shift) & ((1u64 << per_fbp) - 1)
            };
            for j in 0..per_fbp {
                if sub & (1 << j) != 0 {
                    total_mb += cstatus_mb(&mut rd, shift + j)?;
                }
            }
        }
    } else {
        for fbpa in 0..64u32 {
            if fbpa_mask & (1u64 << fbpa) != 0 {
                total_mb += cstatus_mb(&mut rd, fbpa)?;
            }
        }
    }
    (total_mb != 0).then_some(total_mb << 20)
}

/// Lower + upper range of `0x100ce0` as GM10x/GM20x RM programs it (`_nv046003rm`): lower
/// scale `[3:0]` / magnitude `[9:4]` (with the ECC one-sixteenth of [`usable_bytes`]) plus upper
/// scale `[13:10]` / magnitude `[19:14]`. On a GTX 970 `0x20581386` is 3584 + 512 MiB.
pub fn maxwell_local_memory_range_bytes(raw: u32) -> u64 {
    let upper = u64::from((raw >> 14) & 0x3f) << (((raw >> 10) & 0xf) + 20);
    usable_bytes(raw) + upper
}

/// Sizes outside 64 MiB..=4 TiB are treated as unreadable.
const VRAM_BYTES_PLAUSIBLE: core::ops::RangeInclusive<u64> = 0x0400_0000..=(1u64 << 42);

/// 3-tier VRAM sizing across Maxwell–Blackwell:
/// - Maxwell (`GM10x`/`GM20x`): `_nv005925rm` wires `_nv041677rm` (NOT_SUPPORTED, no read); the
///   size is the per-FBPA `NV_PFBPA_CSTATUS` sum of `_nv043986rm`/`_nv043987rm`
///   ([`read_maxwell_fb_bytes`]). If that cannot be read, falls back to the lower + upper ranges
///   stock programs into `0x100ce0` ([`maxwell_local_memory_range_bytes`]; a fallback, not the
///   stock sizing path).
/// - Pascal/Volta/Turing (`GP10x`/`GV100`/`TU10x`, `_nv041679rm`): `0x100ce0` bitfield (`usable_bytes`).
///   Stock wires `_nv041679rm` from GP102 on; GP100 takes `_nv043987rm` (the GM20x sum) in
///   580.178.04 but is still sized from `0x100ce0` here (unchanged, not yet compared).
/// - Ampere+ (`GA100+`, `_nv041678rm`): `0x1183a4` (MB in `[19:0]` `<< 20`).
pub fn read_vram_bytes_for_family(
    family: crate::gpu::chip_arch::ArchFamily,
    mut read32: impl FnMut(u32) -> Option<u32>,
) -> Option<u64> {
    use crate::gpu::chip_arch::ArchFamily;
    let valid = |v: u32| v != 0 && v != 0xffff_ffff && (v >> 20) != 0xbad;
    let bytes = match family {
        // GM107/GM108: the sum over the FBPs (count in `0x22438` [4:0]) of `0x11020c + fbp *
        // 0x1000` (MB in [19:0]), as stock GM107 reads it (0x22438 = 2, 0x11020c = 0x11120c =
        // 0x1000 on a Tesla M10 die = 8 GiB). `0x10f20c` there is one partition's 4096 MB, so
        // the old read reported half the VRAM (hwtest 29cb).
        ArchFamily::Maxwell1
            if read32(0x0002_2438)
                .filter(|&v| valid(v))
                .is_some_and(|v| v & 0x1f != 0) =>
        {
            let fbps = read32(0x0002_2438)? & 0x1f;
            let mut mb = 0u64;
            for fbp in 0..fbps {
                let raw = read32(0x0011_020c + fbp * 0x1000).filter(|&v| valid(v))?;
                mb += u64::from(raw & 0x000f_ffff);
            }
            mb << 20
        }
        ArchFamily::Maxwell1 | ArchFamily::Maxwell2 => {
            // An implausible sum (e.g. a nonzero total below 64 MiB) must still reach the
            // 0x100ce0 fallback rather than fail the final range check.
            match read_maxwell_fb_bytes(family == ArchFamily::Maxwell2, &mut read32)
                .filter(|b| VRAM_BYTES_PLAUSIBLE.contains(b))
            {
                Some(bytes) => bytes,
                None => {
                    maxwell_local_memory_range_bytes(read32(0x0010_0ce0).filter(|&v| valid(v))?)
                }
            }
        }
        ArchFamily::Pascal | ArchFamily::Volta | ArchFamily::Turing => {
            usable_bytes(read32(0x0010_0ce0).filter(|&v| valid(v))?)
        }
        ArchFamily::Ampere
        | ArchFamily::Ada
        | ArchFamily::Hopper
        | ArchFamily::Blackwell1
        | ArchFamily::Blackwell2
        | ArchFamily::Rubin => {
            // GA100 (PMC_BOOT_42 chip 0x170) keeps `kmemsysReadUsableFbSize_GP102`: its 0x1183a4 is a
            // priv error. GA102 and later use `_GA102`, which has no fallback.
            match read32(0x0011_83a4).filter(|&v| valid(v)) {
                Some(raw) => u64::from(raw & 0x000f_ffff) << 20,
                None if read32(0x0000_0a00).is_some_and(|b| (b >> 20) & 0x3ff == 0x170) => {
                    usable_bytes(read32(0x0010_0ce0).filter(|&v| valid(v))?)
                }
                None => return None,
            }
        }
    };
    if VRAM_BYTES_PLAUSIBLE.contains(&bytes) {
        Some(bytes)
    } else {
        None
    }
}

/// Clamps detected physical VRAM size downward when an opt-in `vram_limit_mb` override is set
/// (`#174`: allows unlocked CMP 100-100 / CMP 170HX cards with defective upper HBM banks to clamp
/// cleanly to their verified good ceiling as a single source of truth; never exceeds `detected_bytes`).
#[inline]
pub const fn clamp_vram_bytes(detected_bytes: u64, limit_mb: u32) -> u64 {
    if limit_mb == 0 {
        return detected_bytes;
    }
    let limit_bytes = (limit_mb as u64) << 20;
    if limit_bytes < detected_bytes {
        limit_bytes
    } else {
        detected_bytes
    }
}

/// Resolves the effective VRAM limit in MiB for a PCI BDF, preferring a per-BDF entry in
/// `vram_limit_mb_map` (e.g. `"0000:41:00.0=40960,42:00.0=0"`) over the global `vram_limit_mb`.
///
/// An explicit `=0` entry disables clamping for that specific board even when a global
/// ceiling is set.
pub fn effective_vram_limit_mb_for_bdf(
    global_limit_mb: u32,
    map_spec: &[u8],
    domain: u16,
    bus: u8,
    dev: u8,
    func: u8,
) -> u32 {
    if !map_spec.is_empty() {
        crate::gpu::hbm_clock::parse_bdf_clock_override_bytes(map_spec, domain, bus, dev, func)
            .unwrap_or(global_limit_mb)
    } else {
        global_limit_mb
    }
}

/// Clamps a GSP-RM client heap end address `[heap_base, natural_last]` downward to an
/// absolute VRAM ceiling of `limit_mb` MiB (`limit_bytes - 1`) while leaving WPR2 / FRTS /
/// internal top-of-VRAM allocations intact (`#174`: single source of truth for `client_last`,
/// `Node` allocator, `FB_GET_INFO_V2`, and `NVOS32_FUNCTION_INFO`).
///
/// Returns `None` if `natural_last < heap_base` or the configured ceiling falls below
/// `heap_base` (empty client heap), so callers reject or avoid publishing an inverted range.
#[inline]
pub const fn clamp_client_heap_last(
    heap_base: u64,
    natural_last: u64,
    limit_mb: u32,
) -> Option<u64> {
    if natural_last < heap_base {
        return None;
    }
    if limit_mb == 0 {
        return Some(natural_last);
    }
    let ceiling = ((limit_mb as u64) << 20).saturating_sub(1);
    if ceiling < heap_base {
        return None;
    }
    Some(if ceiling < natural_last {
        ceiling
    } else {
        natural_last
    })
}

/// Computes the effective `vram_limit_bytes` cap for `NV2080_CTRL_CMD_FB_GET_INFO_V2`
/// `RAM_SIZE` patching on GSP-RM GPUs: returns `0` when no limit is configured (`limit_mb == 0`)
/// or physical framebuffer size is unknown, and otherwise bounds `limit_mb << 20` by the physical
/// framebuffer size (`physical_fb_bytes`) so an oversized limit neither inflates `RAM_SIZE` past
/// installed VRAM nor lowers a valid firmware `RAM_SIZE` to the smaller client-heap size.
#[inline]
pub const fn effective_vram_limit_bytes(physical_fb_bytes: u64, limit_mb: u32) -> u64 {
    if limit_mb == 0 || physical_fb_bytes == 0 {
        return 0;
    }
    let configured = (limit_mb as u64) << 20;
    if configured < physical_fb_bytes {
        configured
    } else {
        physical_fb_bytes
    }
}

/// Computes `(vram_cursor, vram_floor, video_last)` for a GV100-class VRAM ceiling:
/// - `vram_usable == 0` (unprobed fallback): assumes 32 GiB (`0x8_0000_0000`).
/// - `vram_usable >= 1 GiB`: reserves top 48 MiB (`0x0300_0000`) for placement/PMU/WPR,
///   places the internal downward allocator in `[top - 512 MiB .. top - 48 MiB)`, and
///   exposes `[0 .. top - 512 MiB)` as the RM user video heap.
/// - `0 < vram_usable < 1 GiB` (e.g. a small `vram_limit_mb` clamp): scales the reserved
///   headroom and internal window proportionally inside `[0, vram_usable)` so neither the
///   allocator window nor `video_last` ever exceeds the clamped limit.
#[inline]
pub const fn gv100_vram_window(vram_usable: u64) -> (u64, u64, u64) {
    if vram_usable == 0 {
        let top = 0x8_0000_0000u64;
        let cursor = top - 0x0300_0000;
        let floor = top - 0x2000_0000;
        return (cursor, floor, floor - 1);
    }
    if vram_usable >= 0x4000_0000 {
        let cursor = vram_usable - 0x0300_0000;
        let floor = vram_usable - 0x2000_0000;
        return (cursor, floor, floor - 1);
    }
    let top = vram_usable & !0xfff;
    let reserve_top = (top / 16) & !0xfff;
    let engine_span = (top / 4) & !0xfff;
    let cursor = top.saturating_sub(reserve_top);
    let floor = cursor.saturating_sub(engine_span);
    (cursor, floor, floor.saturating_sub(1))
}

/// Computes `(vram_cursor, vram_floor, video_last)` for Maxwell/Pascal legacy pre-GSP GPUs:
/// - `vram_bytes == 0` (unprobed fallback): assumes 16 GiB (`0x4_0000_0000`).
/// - `vram_bytes >= 512 MiB`: reserves `min(total / 8, 512 MiB)` at top with a 48 MiB top guard.
/// - `0 < vram_bytes < 512 MiB` (small `vram_limit_mb` / `vram_limit_map` clamp): scales the
///   reserved region (`total / 8`) and top guard (`reserved / 4`) strictly inside `[0, vram_bytes)`
///   so `video_last < vram_floor <= vram_cursor <= vram_bytes` always holds.
#[inline]
pub const fn legacy_vram_window(vram_bytes: u64) -> (u64, u64, u64) {
    if vram_bytes == 0 {
        let top = 16 * 1024 * 1024 * 1024u64;
        let floor = top - 512 * 1024 * 1024;
        let cursor = top - 48 * 1024 * 1024;
        return (cursor, floor, floor - 1);
    }
    if vram_bytes >= 512 * 1024 * 1024 {
        let reserved = if vram_bytes / 8 < 512 * 1024 * 1024 {
            (vram_bytes / 8) & !0xfff
        } else {
            512 * 1024 * 1024
        };
        let floor = vram_bytes.saturating_sub(reserved);
        let cursor = vram_bytes.saturating_sub(48 * 1024 * 1024);
        return (cursor, floor, floor.saturating_sub(1));
    }
    let top = vram_bytes & !0xfff;
    let reserved = (top / 8) & !0xfff;
    let floor = top.saturating_sub(reserved);
    let top_guard = (reserved / 4) & !0xfff;
    let cursor = top.saturating_sub(top_guard);
    (cursor, floor, floor.saturating_sub(1))
}

/// `gp100_vram_reserve` (module parameter): how much of the top of a Tesla P100's VRAM the
/// signed runtime keeps for itself. 0, the default, is the layout from before the parameter.
/// Any other value than 0, 1, 2 or 3 is taken as 0 (the shim logs it once).
pub const fn gp100_vram_reserve_setting(raw: u32) -> u32 {
    if raw <= 3 {
        raw
    } else {
        0
    }
}

/// Arena size for `gp100_vram_reserve` 1 and 2.
pub const GP100_SMALL_ARENA_BYTES: u64 = 64 * 1024 * 1024;
/// What NVIDIA's 580.178.04 driver keeps of a Tesla P100 PCIe 16 GB: `cuDeviceTotalMem` there is
/// 17 059 545 088 bytes of 16 GiB and nvidia-smi shows "Reserved 115 MiB", so the heap ends
/// 120 324 096 bytes (114.75 MiB, `FB_GET_INFO_V2` HEAP_SIZE 0xfe3500 KiB) below the top.
/// `gp100_vram_reserve` 3 reserves exactly this. It is a multiple of 256 KiB, so the heap end
/// stays on a boundary of every page size below 2 MiB.
pub const GP100_NVIDIA_RESERVED_BYTES: u64 = 0x072c_0000;
/// Distance of the WPR shadow from the top of VRAM: today's (settings 0 and 1) and the small one
/// (settings 2 and 3). Everything a GP100 start places from the shadow up (at most about 15.8 MiB with
/// the PMU RTOS) must end at or below the top; the kernel checks that at build time and the
/// firmware preparation refuses a start whose end passes the top.
pub const GP100_SHADOW_TOP_BYTES: u64 = 0x0800_0000;
pub const GP100_SHADOW_TOP_SMALL_BYTES: u64 = 0x0200_0000;

/// The top of VRAM on the GP100 signed runtime, for usable VRAM `fb` (`0x100ce0`, after
/// `vram_limit_mb`) and a `gp100_vram_reserve` setting (normalised with
/// [`gp100_vram_reserve_setting`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gp100VramLayout {
    /// Lowest byte of the internal arena; the RM user heap is `[0, arena_floor)`.
    pub arena_floor: u64,
    /// The arena's first cursor (it grows down from here): the arena is `[arena_floor, arena_top)`.
    pub arena_top: u64,
    /// WPR shadow: the firmware and scratch area start here.
    pub shadow: u64,
    /// `fb - arena_floor`: what nvidia-smi shows as reserved.
    pub reserved: u64,
}

/// The layout for `fb` and `setting`:
/// - 0: [`legacy_vram_window`] (arena floor `fb - min(fb / 8, 512 MiB)`), shadow `fb - 128 MiB`,
///   arena top the lower of the window's cursor and the shadow. Bit for bit the layout from
///   before `gp100_vram_reserve`.
/// - 1: shadow `fb - 128 MiB` as in 0, arena the 64 MiB right below it (reserved 192 MiB).
/// - 2: shadow `fb - 32 MiB`, arena the 64 MiB right below it (reserved 96 MiB).
/// - 3: the shadow where 2 puts it, `fb - 32 MiB`, and the arena from there down to
///   `fb - GP100_NVIDIA_RESERVED_BYTES` (82.75 MiB): reserved 114.75 MiB, NVIDIA's figure.
///
/// The caller refuses the start when `shadow <= arena_floor` (VRAM too small), as before.
pub const fn gp100_vram_layout(fb: u64, setting: u32) -> Gp100VramLayout {
    let (cursor, window_floor, _) = legacy_vram_window(fb);
    let top = if fb == 0 { 16 * 1024 * 1024 * 1024 } else { fb };
    let setting = gp100_vram_reserve_setting(setting);
    let shadow = top.saturating_sub(if setting >= 2 {
        GP100_SHADOW_TOP_SMALL_BYTES
    } else {
        GP100_SHADOW_TOP_BYTES
    });
    let (arena_floor, arena_top) = if setting == 0 {
        (window_floor, if cursor < shadow { cursor } else { shadow })
    } else if setting == 3 {
        (top.saturating_sub(GP100_NVIDIA_RESERVED_BYTES), shadow)
    } else {
        (shadow.saturating_sub(GP100_SMALL_ARENA_BYTES), shadow)
    };
    Gp100VramLayout {
        arena_floor,
        arena_top,
        shadow,
        reserved: top.saturating_sub(arena_floor),
    }
}

#[test]
fn ph400_cstatus_decode_matches_r580_cold_post_and_pre_devinit_observation() {
    use crate::gpu::chip_arch::ArchFamily;

    // Owner PH400 field evidence: after VFIO reset + R580 cold init the working
    // driver reads CSTATUS (0x100ce0) as 0x209 on the 16 GiB P100. Base 32,
    // exponent 9: 32 << 29 == 16 GiB, ECC bit (30) clear.
    assert_eq!(usable_bytes(0x209), 16 * 1024 * 1024 * 1024);
    // Same board with ECC enabled (bit 30) reserves one sixteenth: 15 GiB.
    assert_eq!(usable_bytes(0x4000_0209), 15 * 1024 * 1024 * 1024);
    assert_eq!(
        read_vram_bytes_for_family(ArchFamily::Pascal, |reg| (reg == 0x100ce0).then_some(0x209)),
        Some(16 * 1024 * 1024 * 1024)
    );
    // nvdriver's observed pre-DEVINIT cold read: CSTATUS zero. This must reject
    // VRAM admission, never fall through to a synthetic size.
    assert_eq!(
        read_vram_bytes_for_family(ArchFamily::Pascal, |reg| (reg == 0x100ce0).then_some(0)),
        None
    );
    // A lost BAR0 must reject admission as well.
    assert_eq!(
        read_vram_bytes_for_family(ArchFamily::Pascal, |_| Some(u32::MAX)),
        None
    );
}

/// PCI device ID of the Tesla M60 (GM204GL, 8192 MiB per GPU; [O] stock `memory.total` 8192 MiB, ECC off).
pub const TESLA_M60_PCI_DEVICE: u16 = 0x13f2;
/// PCI device ID of the Tesla P40 (GP102GL, 24576 MiB raw; [O] stock `memory.total` 23040 MiB with ECC on).
pub const TESLA_P40_PCI_DEVICE: u16 = 0x1b38;

/// Boards whose physical framebuffer differs from the synthetic 16 GiB fallback and therefore must
/// never be admitted on that fallback: GP100 (cold CSTATUS), Tesla M60 (8 GiB: the fallback would
/// publish 2x the physical DRAM, so the allocator would hand out addresses with nothing behind them)
/// and Tesla P40 (24 GiB: the fallback would silently drop a third of the board).
pub const fn legacy_requires_physical_probe(
    chip: crate::gpu::legacy_hal::chip::ChipId,
    pci_device: u16,
) -> bool {
    use crate::gpu::legacy_hal::chip::ChipId;
    matches!(chip, ChipId::Gp100)
        || (matches!(chip, ChipId::Gm204) && pci_device == TESLA_M60_PCI_DEVICE)
        || (matches!(chip, ChipId::Gp102) && pci_device == TESLA_P40_PCI_DEVICE)
}

/// Admit a measured legacy capacity before applying an administrative limit.
///
/// A cold GP100 (CSTATUS not yet established by DEVINIT) must never have the
/// synthetic 16 GiB fallback published as its framebuffer size, so GP100 is
/// admitted only with a physical probe of at least 256 MiB. The same gate applies
/// to the Tesla M60 and Tesla P40 ([`legacy_requires_physical_probe`]). The configured
/// `vram_limit_mb`/`vram_limit_map` clamp is applied after admission, so a
/// probed 16 GiB board with a small administrative limit stays admitted and
/// is clamped, never rejected. Other chips keep the historical fallback.
pub fn legacy_runtime_capacity(
    chip: crate::gpu::legacy_hal::chip::ChipId,
    pci_device: u16,
    probed: bool,
    bytes: u64,
    limit_mb: u32,
) -> Option<u64> {
    if legacy_requires_physical_probe(chip, pci_device) && (!probed || bytes < 256 << 20) {
        return None;
    }
    let raw = if bytes < 256 << 20 { 16 << 30 } else { bytes };
    Some(clamp_vram_bytes(raw, limit_mb))
}

#[test]
fn legacy_runtime_requires_physical_gp100_capacity_before_clamping() {
    use crate::gpu::legacy_hal::chip::ChipId::*;
    assert_eq!(
        legacy_runtime_capacity(Gp100, 0x15f8, false, 16 << 30, 0),
        None
    );
    assert_eq!(legacy_runtime_capacity(Gp100, 0x15f8, true, 0, 0), None);
    assert_eq!(
        legacy_runtime_capacity(Gp100, 0x15f8, true, 128 << 20, 0),
        None
    );
    assert_eq!(
        legacy_runtime_capacity(Gp100, 0x15f8, true, 16 << 30, 128),
        Some(128 << 20)
    );
    for chip in [Gm200, Gp102, Gp106] {
        assert_eq!(
            legacy_runtime_capacity(chip, 0, false, 0, 0),
            Some(16 << 30)
        );
        assert_eq!(
            legacy_runtime_capacity(chip, 0, true, 8 << 30, 0),
            Some(8 << 30)
        );
    }
}

#[test]
fn legacy_runtime_never_admits_unprobed_tesla_m60_or_p40_on_the_16_gib_fallback() {
    use crate::gpu::legacy_hal::chip::ChipId::*;
    let (m60, p40) = (TESLA_M60_PCI_DEVICE, TESLA_P40_PCI_DEVICE);
    // Unprobed or implausibly small probe: refused (the 16 GiB fallback is 2x an M60, 2/3 of a P40).
    for (chip, dev) in [(Gm204, m60), (Gp102, p40)] {
        assert_eq!(
            legacy_runtime_capacity(chip, dev, false, 0, 0),
            None,
            "{dev:#x}"
        );
        assert_eq!(
            legacy_runtime_capacity(chip, dev, false, 16 << 30, 0),
            None,
            "{dev:#x}"
        );
        assert_eq!(
            legacy_runtime_capacity(chip, dev, true, 0, 0),
            None,
            "{dev:#x}"
        );
        assert_eq!(
            legacy_runtime_capacity(chip, dev, true, 128 << 20, 0),
            None,
            "{dev:#x}"
        );
        assert!(legacy_requires_physical_probe(chip, dev));
    }
    // Probed: admitted at the measured size ([O] stock memory.total), limit clamps after admission.
    assert_eq!(
        legacy_runtime_capacity(Gm204, m60, true, 8192 << 20, 0),
        Some(8192 << 20)
    );
    assert_eq!(
        legacy_runtime_capacity(Gp102, p40, true, 23040 << 20, 0),
        Some(23040 << 20)
    );
    assert_eq!(
        legacy_runtime_capacity(Gp102, p40, true, 23040 << 20, 4096),
        Some(4096 << 20)
    );
    // Same chips with other device IDs (GTX 970/980, TITAN X Pascal / 1080 Ti) keep the historical fallback.
    assert_eq!(
        legacy_runtime_capacity(Gm204, 0x13c2, false, 0, 0),
        Some(16 << 30)
    );
    assert_eq!(
        legacy_runtime_capacity(Gp102, 0x1b06, false, 0, 0),
        Some(16 << 30)
    );
    // The device match is tied to the chip: a mismatched pair is not gated.
    assert!(!legacy_requires_physical_probe(Gp104, m60));
    assert!(!legacy_requires_physical_probe(Gm200, p40));
}

/// Select the raw framebuffer size published to the RM node and UVM.
///
/// GP100 sizes arrive already admitted and clamped by the caller and are
/// passed through unchanged - the synthetic 16 GiB fallback must never
/// re-promote them. Every other legacy chip keeps the historical fallback
/// for sizes below 256 MiB.
pub fn legacy_raw_vram(chip: crate::gpu::legacy_hal::chip::ChipId, bytes: u64) -> u64 {
    use crate::gpu::legacy_hal::chip::ChipId;
    if chip == ChipId::Gp100 || bytes >= 256 << 20 {
        bytes
    } else {
        16 << 30
    }
}

/// Legacy USERD-BAR1 initialization eligibility (base semantics).
///
/// The Pascal USERD array is placed in BAR1 only when the size was
/// physically probed and the clamped size is at least 256 MiB. GP100
/// capacity admission is a separate gate (see legacy_runtime_capacity);
/// this predicate is unchanged from the base driver for every legacy chip.
pub const fn legacy_userd_eligible(probed: bool, clamped_bytes: u64) -> bool {
    probed && clamped_bytes >= 256 << 20
}

#[test]
fn legacy_raw_vram_never_re_promotes_an_admitted_gp100_size() {
    use crate::gpu::legacy_hal::chip::ChipId::*;
    assert_eq!(legacy_raw_vram(Gp100, 128 << 20), 128 << 20);
    assert_eq!(legacy_raw_vram(Gp100, 16 << 30), 16 << 30);
    assert_eq!(legacy_raw_vram(Gp104, 128 << 20), 16 << 30);
    assert_eq!(legacy_raw_vram(Gp104, 8 << 30), 8 << 30);
    assert_eq!(legacy_raw_vram(Gm200, 0), 16 << 30);
}

#[test]
fn legacy_userd_eligibility_keeps_base_semantics() {
    assert!(legacy_userd_eligible(true, 16 << 30));
    assert!(!legacy_userd_eligible(true, 128 << 20));
    assert!(!legacy_userd_eligible(false, 16 << 30));
    assert!(!legacy_userd_eligible(false, 0));
}

#[derive(Default)]
pub struct Probe {
    wpr_selector: Option<u32>,
    vpr_selector: Option<u32>,
}
impl Probe {
    pub const fn new() -> Self {
        Self {
            wpr_selector: None,
            vpr_selector: None,
        }
    }
    pub fn recovery_required(&self) -> bool {
        self.wpr_selector.is_some() || self.vpr_selector.is_some()
    }
    pub fn recover(&mut self, io: &mut impl Registers) -> Result<(), Error> {
        if let Some(selector) = self.wpr_selector {
            io.write32(0x100cd4, selector).map_err(Error::Register)?;
            self.wpr_selector = None;
        }
        if let Some(selector) = self.vpr_selector {
            io.write32(0x100cd0, selector).map_err(Error::Register)?;
            self.vpr_selector = None;
        }
        Ok(())
    }
    /// Caller serializes the entire selector sequence. Uncertain register IO
    /// retains original selector values and requires recover before retry.
    pub fn discover(&mut self, io: &mut impl Registers) -> Result<Discovered, Error> {
        if self.recovery_required() {
            return Err(Error::Busy);
        }
        let bytes = usable_bytes(io.read32(0x100ce0).map_err(Error::Register)?);
        let partitions = io.read32(0x12006c).map_err(Error::Register)? & 0x1f;
        if !(0x200000..=1u64 << 40).contains(&bytes) || partitions == 0 {
            return Err(Error::Geometry);
        }
        self.vpr_selector = Some(io.read32(0x100cd0).map_err(Error::Register)? & 15);
        io.write32(0x100cd0, 2).map_err(Error::Register)?;
        let scrub = io.read32(0x100cd0).map_err(Error::Register)? & 16 != 0;
        self.recover(io)?;
        if scrub {
            return Err(Error::VprScrubRequired);
        }
        self.wpr_selector = Some(io.read32(0x100cd4).map_err(Error::Register)? & 15);
        let mut wpr = [None; 2];
        for (index, slot) in wpr.iter_mut().enumerate() {
            // Exact016745 start/end decoding; supported region count2 is the
            // executed005947+148→016916 and016731 constructor result.
            io.write32(0x100cd4, (index as u32 + 1) * 2)
                .map_err(Error::Register)?;
            let start = u64::from(io.read32(0x100cd4).map_err(Error::Register)? >> 4) << 12;
            io.write32(0x100cd4, (index as u32 + 1) * 2 + 1)
                .map_err(Error::Register)?;
            let last = u64::from(io.read32(0x100cd4).map_err(Error::Register)? >> 4) << 12;
            if start <= last {
                *slot = Some(Range {
                    start,
                    end: last.checked_add(0x20000).ok_or(Error::Geometry)?,
                });
            }
        }
        self.recover(io)?;
        Ok(Discovered {
            bytes,
            partitions,
            wpr,
        })
    }
}
struct Record {
    generation: u64,
    range: Range,
    pins: u32,
}
static NEXT_ALLOCATION: AtomicU64 = AtomicU64::new(1);
/// Opaque allocation identity; it is not a GPU VA or a CPU mapping.
pub struct Allocation {
    owner: u64,
    slot: usize,
    generation: u64,
}
pub struct Pin {
    owner: u64,
    slot: usize,
    generation: u64,
}
/// Stable caller-owned slot storage. Kernel owners allocate it separately and
/// initialize each slot directly; no large array crosses a return-value ABI.
pub struct Slot {
    record: Option<Record>,
}
impl Slot {
    pub const fn empty() -> Self {
        Self { record: None }
    }
}
pub struct Heap<'a, const N: usize> {
    owner: NonZeroU64,
    facts: Discovered,
    records: &'a mut [Slot; N],
}
impl<'a, const N: usize> Heap<'a, N> {
    /// Borrow exclusive initialized slot storage for the complete heap lifetime.
    /// Active records cannot be replaced, moved, or aliased by another heap.
    pub fn new(facts: Discovered, records: &'a mut [Slot; N]) -> Result<Self, Error> {
        if records.iter().any(|slot| slot.record.is_some()) {
            return Err(Error::Busy);
        }
        let owner = NonZeroU64::new(
            NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
                .map_err(|_| Error::Capacity)?,
        )
        .ok_or(Error::Capacity)?;
        Ok(Self {
            owner,
            facts,
            records,
        })
    }
    fn index(&self, a: &Allocation) -> Result<usize, Error> {
        if a.owner != self.owner.get() {
            return Err(Error::Foreign);
        }
        self.records
            .get(a.slot)
            .and_then(|slot| slot.record.as_ref())
            .filter(|r| r.generation == a.generation)
            .map(|_| a.slot)
            .ok_or(Error::Foreign)
    }
    pub fn pin_count(&self, a: &Allocation) -> Result<u32, Error> {
        Ok(self.records[self.index(a)?]
            .record
            .as_ref()
            .ok_or(Error::Foreign)?
            .pins)
    }
    pub fn range(&self, a: &Allocation) -> Result<Range, Error> {
        Ok(self.records[self.index(a)?]
            .record
            .as_ref()
            .ok_or(Error::Foreign)?
            .range)
    }
    pub fn allocate(&mut self, bytes: u64, alignment: u64) -> Result<Allocation, Error> {
        if bytes == 0 || alignment < 256 || !alignment.is_power_of_two() {
            return Err(Error::Invalid);
        }
        let slot = self
            .records
            .iter()
            .position(|slot| slot.record.is_none())
            .ok_or(Error::Capacity)?;
        let mut at = 0x40000u64;
        loop {
            at = at
                .checked_add(alignment - 1)
                .map(|v| v & !(alignment - 1))
                .ok_or(Error::Capacity)?;
            let end = at.checked_add(bytes).ok_or(Error::Capacity)?;
            if end > self.facts.bytes - 0x100000 {
                return Err(Error::Capacity);
            }
            let candidate = Range { start: at, end };
            let mut next = at;
            for reserved in self.facts.wpr.iter().flatten().copied().chain(
                self.records
                    .iter()
                    .filter_map(|slot| slot.record.as_ref())
                    .map(|r| r.range),
            ) {
                if candidate.overlap(reserved) {
                    next = next.max(reserved.end);
                }
            }
            if next == at {
                let generation = NEXT_ALLOCATION
                    .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| v.checked_add(1))
                    .map_err(|_| Error::Capacity)?;
                self.records[slot].record = Some(Record {
                    generation,
                    range: candidate,
                    pins: 0,
                });
                return Ok(Allocation {
                    owner: self.owner.get(),
                    slot,
                    generation,
                });
            }
            at = next;
        }
    }
    pub fn pin(&mut self, a: &Allocation) -> Result<Pin, Error> {
        let i = self.index(a)?;
        let r = self.records[i].record.as_mut().ok_or(Error::Foreign)?;
        r.pins = r.pins.checked_add(1).ok_or(Error::Capacity)?;
        Ok(Pin {
            owner: a.owner,
            slot: a.slot,
            generation: a.generation,
        })
    }
    pub fn unpin(&mut self, p: Pin) -> Result<(), (Error, Pin)> {
        let a = Allocation {
            owner: p.owner,
            slot: p.slot,
            generation: p.generation,
        };
        let i = match self.index(&a) {
            Ok(i) => i,
            Err(e) => return Err((e, p)),
        };
        let Some(r) = self.records[i].record.as_mut() else {
            return Err((Error::Foreign, p));
        };
        if r.pins == 0 {
            return Err((Error::Invalid, p));
        }
        r.pins -= 1;
        Ok(())
    }
    pub fn free(&mut self, a: &Allocation) -> Result<(), Error> {
        let i = self.index(a)?;
        if self.records[i].record.as_ref().ok_or(Error::Foreign)?.pins != 0 {
            return Err(Error::Busy);
        }
        self.records[i].record = None;
        Ok(())
    }
    pub fn empty(&self) -> bool {
        self.records.iter().all(|slot| slot.record.is_none())
    }
}
/// Use of a top-down internal VRAM arena (`LiveEngine::alloc_vram` on the legacy Pascal path):
/// a bump allocator with no free, so its use only grows for the life of an activation. Keeps
/// what the bring-up notes report: bytes used and left at each new [`ArenaWatch::STEP`]
/// boundary of use, failed allocations, and whether the one "arena full" warning was given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaWatch {
    /// The cursor when the arena was set up (its top); 0 = not watching.
    top: u64,
    floor: u64,
    /// The highest use already reported, in whole steps.
    steps: u64,
    failures: u32,
    /// The arena-full warning was given (once per engine for the life of the module).
    warned: bool,
}

impl Default for ArenaWatch {
    fn default() -> Self {
        Self::new()
    }
}

impl ArenaWatch {
    /// Use is reported each time it crosses a new multiple of 8 MiB.
    pub const STEP: u64 = 8 * 1024 * 1024;

    pub const fn new() -> Self {
        Self {
            top: 0,
            floor: 0,
            steps: 0,
            failures: 0,
            warned: false,
        }
    }

    /// Starts watching an arena `[floor, top)` (a new activation). The warning stays given.
    pub fn start(&mut self, top: u64, floor: u64) {
        self.top = top;
        self.floor = floor;
        self.steps = 0;
        self.failures = 0;
    }

    pub const fn watching(&self) -> bool {
        self.top != 0
    }

    /// `(used, left)` bytes for cursor `cursor`.
    pub const fn usage(&self, cursor: u64) -> (u64, u64) {
        (
            self.top.saturating_sub(cursor),
            cursor.saturating_sub(self.floor),
        )
    }

    /// After a successful allocation that left the cursor at `cursor`: `(used, left)` when the
    /// use crossed a multiple of [`Self::STEP`] not reported before, else `None`.
    pub fn allocated(&mut self, cursor: u64) -> Option<(u64, u64)> {
        if !self.watching() {
            return None;
        }
        let (used, left) = self.usage(cursor);
        let steps = used / Self::STEP;
        if steps > self.steps {
            self.steps = steps;
            Some((used, left))
        } else {
            None
        }
    }

    /// After a failed allocation: true the first time (give the warning), false after.
    pub fn failed(&mut self) -> bool {
        if !self.watching() {
            return false;
        }
        self.failures = self.failures.saturating_add(1);
        !core::mem::replace(&mut self.warned, true)
    }

    pub const fn failures(&self) -> u32 {
        self.failures
    }
}

/// A byte count for a 32-bit bring-up note (saturated).
pub const fn note_bytes(bytes: u64) -> u32 {
    if bytes > u32::MAX as u64 {
        u32::MAX
    } else {
        bytes as u32
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    struct Io {
        wpr: u32,
        vpr: u32,
        calls: usize,
        fail: usize,
        scrub: bool,
    }
    impl Registers for Io {
        fn read32(&mut self, o: u32) -> Result<u32, NvStatus> {
            self.calls += 1;
            if self.calls == self.fail {
                return Err(NvStatus(0x65));
            }
            Ok(match o {
                0x100ce0 => 0x80,
                0x12006c => 2,
                0x100cd0 => self.vpr | if self.scrub { 16 } else { 0 },
                0x100cd4 => {
                    self.wpr
                        | match self.wpr {
                            2 => 0x1000,
                            3 => 0x1200,
                            4 => 0x3000,
                            _ => 0,
                        }
                }
                _ => panic!("unexpectedread"),
            })
        }
        fn write32(&mut self, o: u32, v: u32) -> Result<(), NvStatus> {
            self.calls += 1;
            match o {
                0x100cd0 => self.vpr = v,
                0x100cd4 => self.wpr = v,
                _ => panic!("unexpectedwrite"),
            };
            if self.calls == self.fail {
                Err(NvStatus(0x65))
            } else {
                Ok(())
            }
        }
    }
    fn io() -> Io {
        Io {
            wpr: 5,
            vpr: 7,
            calls: 0,
            fail: 0,
            scrub: false,
        }
    }
    mod original {
        include!("vram_size_vectors.rs");
    }
    #[test]
    fn complete_register_size_fields_match_original_instructions() {
        for &(raw, expected) in original::VECTORS {
            assert_eq!(usable_bytes(raw), expected);
        }
    }
    #[test]
    fn local_memory_reader_preserves_capacity_ecc_and_read_failures() {
        for (raw, expected) in [
            (0x6a, 6u64 << 30),
            (0x3a, 3u64 << 30),
            (0x20a, 32u64 << 30),
            (0x4000_006a, (6u64 << 30) / 16 * 15),
            (0, 0),
        ] {
            let bytes = read_usable_bytes(|offset| {
                assert_eq!(offset, LOCAL_MEMORY_RANGE);
                Ok::<_, NvStatus>(raw)
            });
            assert_eq!(bytes, Ok(expected));
        }
        assert_eq!(
            read_usable_bytes(|_| Err::<u32, _>(NvStatus(0x65))),
            Err(NvStatus(0x65))
        );
    }
    #[test]
    fn discovered_protection_ranges_and_owned_allocator_never_overlap() {
        let mut io = io();
        let facts = Probe::new().discover(&mut io).unwrap();
        assert_eq!((io.wpr, io.vpr), (5, 7));
        assert_eq!(facts.bytes(), 8 << 20);
        assert_eq!(facts.partitions(), 2);
        assert_eq!(
            facts.protected(),
            [
                Some(Range {
                    start: 0x100000,
                    end: 0x140000
                }),
                None
            ]
        );
        let mut storage = [const { Slot::empty() }; 2];
        let mut heap = Heap::new(facts, &mut storage).unwrap();
        let a = heap.allocate(0x100000, 0x40000).unwrap();
        assert_eq!(heap.range(&a).unwrap().start, 0x140000);
        let b = heap.allocate(256, 256).unwrap();
        assert_eq!(heap.range(&b).unwrap().start, 0x40000);
        assert!(matches!(heap.allocate(256, 256), Err(Error::Capacity)));
        let p = heap.pin(&a).unwrap();
        assert_eq!(heap.free(&a), Err(Error::Busy));
        let mut other_storage = [const { Slot::empty() }; 2];
        let mut foreign = Heap::new(facts, &mut other_storage).unwrap();
        let c = foreign.allocate(256, 256).unwrap();
        assert_eq!(foreign.range(&a), Err(Error::Foreign));
        let (e, p) = foreign.unpin(p).err().unwrap();
        assert_eq!(e, Error::Foreign);
        assert!(heap.unpin(p).is_ok());
        heap.free(&a).unwrap();
        assert_eq!(heap.range(&a), Err(Error::Foreign));
        heap.free(&b).unwrap();
        foreign.free(&c).unwrap();
        assert!(heap.empty());
    }
    #[test]
    fn all_selector_failures_retain_restoration_and_active_vpr_is_refused() {
        let mut baseline = io();
        Probe::new().discover(&mut baseline).unwrap();
        for fail in 1..=baseline.calls {
            let mut io = io();
            io.fail = fail;
            let mut probe = Probe::new();
            assert!(probe.discover(&mut io).is_err());
            io.fail = 0;
            probe.recover(&mut io).unwrap();
            assert_eq!((io.wpr, io.vpr), (5, 7));
        }
        let mut io = io();
        io.scrub = true;
        let mut probe = Probe::new();
        assert_eq!(probe.discover(&mut io), Err(Error::VprScrubRequired));
        assert!(!probe.recovery_required());
        assert_eq!((io.wpr, io.vpr), (5, 7));
    }

    #[test]
    fn clamp_vram_bytes_preserves_unlocked_cmp_and_clamps_downward_only() {
        use crate::gpu::chip_arch::ArchFamily;

        let g12 = 12u64 << 30;
        let g22 = 22u64 << 30;
        let g40 = 40u64 << 30;
        let g64 = 64u64 << 30;
        let g80 = 80u64 << 30;
        // 0 = unclamped (preserves full 12 GiB CMP 100-100 / 22 GiB 2080 Ti / 64 GiB CMP 170HX).
        assert_eq!(clamp_vram_bytes(g12, 0), g12);
        assert_eq!(clamp_vram_bytes(g22, 0), g22);
        assert_eq!(clamp_vram_bytes(g64, 0), g64);
        // Clamps 80 GiB CMP 170HX safely down to 40 GiB (40960 MiB), and 12 GiB CMP 100-100 to 11264 MiB.
        assert_eq!(clamp_vram_bytes(g80, 40960), g40);
        assert_eq!(clamp_vram_bytes(g12, 11264), 11264u64 << 20);
        // Never exceeds physical detected VRAM.
        assert_eq!(clamp_vram_bytes(g12, 65536), g12);

        // Live hardware register detection for unlocked CMP 100-100 (12 GiB GP100),
        // 22 GiB RTX 2080 Ti (TU102), and 40/64/80 GiB CMP 170HX (GA100) has zero SKU caps.
        // 0x100ce0: 12 GiB = 12 << (10 + 20) -> base=12 (0xc << 4), range=10 (0xa).
        let raw_12g_100ce0 = (12u32 << 4) | 10u32;
        assert_eq!(
            read_vram_bytes_for_family(ArchFamily::Pascal, |r| (r == 0x10_0ce0)
                .then_some(raw_12g_100ce0)),
            Some(g12)
        );
        // 22 GiB = 22 << (10 + 20) -> base=22 (0x16 << 4), range=10.
        let raw_22g_100ce0 = (22u32 << 4) | 10u32;
        assert_eq!(
            read_vram_bytes_for_family(ArchFamily::Turing, |r| (r == 0x10_0ce0)
                .then_some(raw_22g_100ce0)),
            Some(g22)
        );
        // Ampere 0x1183a4 reports exact MiB in [19:0]: 40960 / 65536 / 81920 MiB.
        for (mb, expected) in [(40960u32, g40), (65536u32, g64), (81920u32, g80)] {
            assert_eq!(
                read_vram_bytes_for_family(ArchFamily::Ampere, |r| (r == 0x11_83a4).then_some(mb)),
                Some(expected)
            );
        }
        // A100 PCIe 40 GB (seen in a VFIO guest): 0x1183a4 is a priv error, 0x100ce0 is 0x28a (40 x 1 GiB).
        assert_eq!(
            read_vram_bytes_for_family(ArchFamily::Ampere, |r| match r {
                0x11_83a4 => Some(0xbadf_5040),
                0x10_0ce0 => Some(0x28a),
                0xa00 => Some(0x1700_00a1),
                _ => None,
            }),
            Some(g40)
        );
        // GA102 and later (kmemsysReadUsableFbSize_GA102) have no 0x100ce0 fallback, as on master.
        for (family, boot42) in [
            (ArchFamily::Ampere, 0x1720_00a1),
            (ArchFamily::Ada, 0x1940_00a1),
        ] {
            assert_eq!(
                read_vram_bytes_for_family(family, |r| match r {
                    0x11_83a4 => Some(0xbadf_5040),
                    0x10_0ce0 => Some(0x28a),
                    0xa00 => Some(boot42),
                    _ => None,
                }),
                None
            );
        }

        // Per-BDF vram_limit_mb_map overrides global ceiling and supports explicit =0 unclamped.
        let map = b"0000:41:00.0=40960,42:00.0=0,43:00.0=11264";
        assert_eq!(
            effective_vram_limit_mb_for_bdf(32768, map, 0, 0x41, 0, 0),
            40960
        );
        assert_eq!(
            effective_vram_limit_mb_for_bdf(32768, map, 0, 0x42, 0, 0),
            0
        );
        assert_eq!(
            effective_vram_limit_mb_for_bdf(32768, map, 0, 0x43, 0, 0),
            11264
        );
        assert_eq!(
            effective_vram_limit_mb_for_bdf(32768, map, 0, 0x44, 0, 0),
            32768
        );

        // GSP-RM client_last clamping uses limit_bytes - 1 as an absolute VRAM ceiling,
        // keeps WPR2/internal top intact, and returns None when the ceiling falls below heap_base.
        let heap_base = 0x20_0000u64;
        let natural_last = (63u64 << 30) - 1;
        assert_eq!(
            clamp_client_heap_last(heap_base, natural_last, 0),
            Some(natural_last)
        );
        assert_eq!(
            clamp_client_heap_last(heap_base, natural_last, 40960),
            Some((40960u64 << 20) - 1)
        );
        // Limits whose absolute ceiling falls below heap_base (2 MiB) yield an empty heap (None).
        assert_eq!(clamp_client_heap_last(heap_base, natural_last, 1), None);
        assert_eq!(clamp_client_heap_last(heap_base, natural_last, 2), None);
        assert_eq!(
            clamp_client_heap_last(heap_base, natural_last, 3),
            Some((3u64 << 20) - 1)
        );
        // Clamping above natural_last never expands past GSP-reserved top-of-VRAM.
        assert_eq!(
            clamp_client_heap_last(heap_base, natural_last, 81920),
            Some(natural_last)
        );

        // Discovered::with_vram_limit_mb preserves WPR & partition count while clamping downward only.
        let mut reg_io = io();
        let disc = Probe::new().discover(&mut reg_io).unwrap();
        assert_eq!(disc.bytes(), 8u64 << 20);
        let clamped = disc.with_vram_limit_mb(4);
        assert_eq!(clamped.bytes(), 4u64 << 20);
        assert_eq!(clamped.partitions(), disc.partitions());
        assert_eq!(clamped.protected(), disc.protected());
        assert_eq!(disc.with_vram_limit_mb(256).bytes(), disc.bytes());

        // gv100_vram_window keeps cursor/floor/video_last within [0, clamped_vram) even for
        // sub-1 GiB limits instead of falling back to 32 GiB.
        assert_eq!(
            gv100_vram_window(0),
            (0x7_fd00_0000, 0x7_e000_0000, 0x7_dfff_ffff)
        );
        assert_eq!(
            gv100_vram_window(16u64 << 30),
            (0x3_fd00_0000, 0x3_e000_0000, 0x3_dfff_ffff)
        );
        for small_mb in [16u64, 64, 256, 512, 768] {
            let limit = small_mb << 20;
            let (cursor, floor, video_last) = gv100_vram_window(limit);
            assert!(video_last < floor, "small_mb={small_mb}");
            assert!(floor < cursor, "small_mb={small_mb}");
            assert!(cursor < limit, "small_mb={small_mb}");
        }

        // legacy_vram_window preserves small clamped limits (< 256 MiB / < 512 MiB) instead of
        // jumping up to 16 GiB, keeping video_last < floor < cursor < limit.
        assert_eq!(
            legacy_vram_window(0),
            (
                (16u64 << 30) - (48 << 20),
                (16u64 << 30) - (512 << 20),
                (16u64 << 30) - (512 << 20) - 1,
            )
        );
        for mb in [16u64, 64, 128, 256, 512, 4096] {
            let limit = mb << 20;
            let (cursor, floor, video_last) = legacy_vram_window(limit);
            assert!(video_last < floor, "legacy mb={mb}");
            assert!(floor < cursor, "legacy mb={mb}");
            assert!(cursor < limit, "legacy mb={mb}");
        }
    }

    #[test]
    fn gp100_layout_for_16_gib_and_the_default() {
        let mib = 1024 * 1024u64;
        let fb = 16 * 1024 * mib;
        // 0: the layout from before the parameter, the same window every legacy GPU gets.
        let (cursor, floor, video_last) = legacy_vram_window(fb);
        let zero = gp100_vram_layout(fb, 0);
        assert_eq!(zero.arena_floor, floor);
        assert_eq!(zero.arena_floor, video_last + 1);
        assert_eq!(zero.shadow, fb - 0x0800_0000);
        assert_eq!(zero.arena_top, cursor.min(fb - 0x0800_0000));
        assert_eq!(
            zero,
            Gp100VramLayout {
                arena_floor: 0x3_e000_0000,
                arena_top: 0x3_f800_0000,
                shadow: 0x3_f800_0000,
                reserved: 512 * mib,
            }
        );
        assert_eq!(
            gp100_vram_layout(fb, 1),
            Gp100VramLayout {
                arena_floor: 0x3_f400_0000,
                arena_top: 0x3_f800_0000,
                shadow: 0x3_f800_0000,
                reserved: 192 * mib,
            }
        );
        assert_eq!(
            gp100_vram_layout(fb, 2),
            Gp100VramLayout {
                arena_floor: 0x3_fa00_0000,
                arena_top: 0x3_fe00_0000,
                shadow: 0x3_fe00_0000,
                reserved: 96 * mib,
            }
        );
        // 3: NVIDIA's reserve. The heap [0, arena_floor) is what cuDeviceTotalMem reports:
        // 17 059 545 088 bytes, as under NVIDIA's driver; firmware where 2 puts it.
        let nvidia = gp100_vram_layout(fb, 3);
        assert_eq!(
            nvidia,
            Gp100VramLayout {
                arena_floor: 0x3_f8d4_0000,
                arena_top: 0x3_fe00_0000,
                shadow: 0x3_fe00_0000,
                reserved: 120_324_096,
            }
        );
        assert_eq!(nvidia.arena_floor, 17_059_545_088);
        // FB_GET_INFO_V2 HEAP_SIZE (KiB) as NVIDIA's driver answers it on the card.
        assert_eq!(nvidia.arena_floor >> 10, 0x00fe_3500);
        assert_eq!(nvidia.reserved, 114 * mib + 768 * 1024);
        assert_eq!(nvidia.shadow, gp100_vram_layout(fb, 2).shadow);
        assert!(nvidia.reserved > gp100_vram_layout(fb, 2).reserved);
        assert_eq!(nvidia.arena_floor & 0x3_ffff, 0);
        // Unknown settings are 0.
        for raw in [4, 7, u32::MAX] {
            assert_eq!(gp100_vram_reserve_setting(raw), 0);
            assert_eq!(gp100_vram_layout(fb, raw), zero);
        }
        for raw in 0..=3 {
            assert_eq!(gp100_vram_reserve_setting(raw), raw);
        }
        // Every setting: heap below the arena, arena below the shadow, the shadow 256 KiB
        // aligned, and room above the shadow for the RTOS firmware and scratch area (15.8 MiB)
        // with 8 MiB to spare.
        for fb in [16 * 1024 * mib, 12 * 1024 * mib, 4 * 1024 * mib] {
            for setting in 0..=3 {
                let l = gp100_vram_layout(fb, setting);
                assert!(l.arena_floor < l.arena_top, "{fb:x} {setting}");
                assert!(l.arena_top <= l.shadow, "{fb:x} {setting}");
                assert_eq!(l.shadow & 0x3_ffff, 0, "{fb:x} {setting}");
                assert!(l.shadow + 24 * mib <= fb, "{fb:x} {setting}");
                assert_eq!(l.reserved, fb - l.arena_floor);
            }
        }
        // 1 GiB at setting 0: the window floor reaches the shadow, so the start refuses
        // (`shadow <= arena_floor`), as before.
        let small = gp100_vram_layout(1024 * mib, 0);
        assert!(small.shadow <= small.arena_floor);
        // At 1 and 2 a 1 GiB card keeps a 64 MiB arena below the shadow, at 3 NVIDIA's reserve.
        assert_eq!(gp100_vram_layout(1024 * mib, 2).reserved, 96 * mib);
        assert_eq!(
            gp100_vram_layout(1024 * mib, 3).reserved,
            GP100_NVIDIA_RESERVED_BYTES
        );
    }

    #[test]
    fn arena_watch_reports_each_new_8_mib_step_once() {
        let mib = 1024 * 1024u64;
        let top = 16 * 1024 * mib - 128 * mib;
        let floor = 16 * 1024 * mib - 512 * mib;
        let mut watch = ArenaWatch::new();
        // Not started: nothing reported, a failure gives no warning.
        assert_eq!(watch.allocated(top - 9 * mib), None);
        assert!(!watch.failed());
        watch.start(top, floor);
        assert_eq!(watch.allocated(top - 4 * mib), None);
        assert_eq!(watch.allocated(top - 8 * mib), Some((8 * mib, 376 * mib)));
        assert_eq!(watch.allocated(top - 12 * mib), None);
        // A jump over two boundaries is one report.
        assert_eq!(watch.allocated(top - 25 * mib), Some((25 * mib, 359 * mib)));
        assert_eq!(watch.allocated(top - 31 * mib), None);
        assert_eq!(watch.usage(top - 31 * mib), (31 * mib, 353 * mib));
        // The first failure warns, later ones only count.
        assert!(watch.failed());
        assert!(!watch.failed());
        assert_eq!(watch.failures(), 2);
        // A new activation restarts the steps and the count, not the warning.
        watch.start(top, floor);
        assert_eq!(watch.failures(), 0);
        assert_eq!(watch.allocated(top - 8 * mib), Some((8 * mib, 376 * mib)));
        assert!(!watch.failed());
        assert_eq!(note_bytes(384 * mib), 0x1800_0000);
        assert_eq!(note_bytes(u64::MAX), u32::MAX);
    }

    /// Register file of a GM20x/GM10x board for the Maxwell FB-size tests. Unlisted offsets
    /// answer like an absent PRI target (`0xbadf1100`).
    fn maxwell_regs(regs: &'static [(u32, u32)]) -> impl FnMut(u32) -> Option<u32> {
        move |reg| {
            Some(
                regs.iter()
                    .find(|&&(r, _)| r == reg)
                    .map_or(0xbadf_1100, |&(_, v)| v),
            )
        }
    }

    /// GTX 970 (GM204, PMC_BOOT_0 0x124020a1): every value below was read on the board,
    /// read-only, under nouveau (#615). Its cut L2 slice is LTC 0 of FBP 0 (`0x21d70` = 1); FBP 0
    /// keeps one LTC, so it is still counted. The 0xbadf PRI reads of absent partitions are the
    /// helper's default.
    const GTX_970: &[(u32, u32)] = &[
        (0x0002_2438, 0x4),
        (0x0002_243c, 0x4),
        (0x0002_2458, 0x1),
        (0x0002_2450, 0x2),
        (0x0002_1d70, 0x1),
        (0x0002_1d74, 0x0),
        (0x0002_1d78, 0x0),
        (0x0002_1d7c, 0x0),
        (0x0002_1c14, 0x0),
        (0x0002_1d38, 0x0),
        (0x0002_1d3c, 0x0),
        (0x0010_f20c, 0x400),
        (0x0011_020c, 0x400),
        (0x0011_120c, 0x400),
        (0x0011_220c, 0x400),
        (0x0011_320c, 0x400),
        (0x0010_0ce0, 0x2058_1386),
    ];

    #[test]
    fn gm204_gtx970_sizes_4096_mib_from_per_fbpa_cstatus_sum() {
        use crate::gpu::chip_arch::ArchFamily;
        // 4 enabled FBPAs x 1024 MiB. The broadcast 0x10f20c (one partition) gave 1024 MiB.
        assert_eq!(
            read_vram_bytes_for_family(ArchFamily::Maxwell2, maxwell_regs(GTX_970)),
            Some(4096u64 << 20)
        );
        assert_eq!(
            read_maxwell_fb_bytes(true, maxwell_regs(GTX_970)),
            Some(4096u64 << 20)
        );
        // The lower range of 0x100ce0 on the same card is the 3.5 GiB segment, not the total.
        assert_eq!(usable_bytes(0x2058_1386), 3584u64 << 20);
    }

    #[test]
    fn maxwell_undersized_fbpa_sum_falls_back_to_the_programmed_range() {
        use crate::gpu::chip_arch::ArchFamily;
        // Four partitions answering 8 MiB each sum to 32 MiB, below the plausible floor:
        // the programmed 0x100ce0 range (3584 + 512 MiB) must be used, not "unknown".
        const UNDERSIZED: &[(u32, u32)] = &[
            (0x0002_2438, 0x4),
            (0x0002_243c, 0x4),
            (0x0002_2458, 0x1),
            (0x0002_2450, 0x2),
            (0x0002_1d70, 0x0),
            (0x0002_1d74, 0x0),
            (0x0002_1d78, 0x0),
            (0x0002_1d7c, 0x0),
            (0x0002_1c14, 0x0),
            (0x0002_1d38, 0x0),
            (0x0011_020c, 0x8),
            (0x0011_120c, 0x8),
            (0x0011_220c, 0x8),
            (0x0011_320c, 0x8),
            (0x0010_0ce0, 0x2058_1386),
        ];
        assert_eq!(
            read_maxwell_fb_bytes(true, maxwell_regs(UNDERSIZED)),
            Some(32u64 << 20)
        );
        assert_eq!(
            read_vram_bytes_for_family(ArchFamily::Maxwell2, maxwell_regs(UNDERSIZED)),
            Some(4096u64 << 20)
        );
    }

    /// Tesla P40 (GP102GL, 10de:1b38): 24 GiB GDDR5X.
    /// - `[O]` Observed BAR0 `0x100ce0` in stock `580.178.04` mmiotrace (`#631` / `#970`):
    ///   `0x4000_0309` (magnitude `48` in `[9:4]`, scale `9` = 512 MiB units, bit 30 ECC set
    ///   -> 23,040 MiB; `0x0000_0309` ECC off -> 24,576 MiB).
    /// - `[D]` Algebraically equivalent 1 GiB-scale encoding (`24 x 1 GiB` = `0x4000_018a` /
    ///   `0x0000_018a`) decoding to the same stock `memory.total` (23,040 MiB / 24,576 MiB).
    #[test]
    fn tesla_p40_golden_vram_vectors_match_stock() {
        use crate::gpu::chip_arch::ArchFamily;
        let p40 = |raw: u32| {
            read_vram_bytes_for_family(ArchFamily::Pascal, move |reg| {
                (reg == LOCAL_MEMORY_RANGE).then_some(raw)
            })
        };
        // [O] Observed stock 0x100ce0 register encoding (48 x 512 MiB)
        assert_eq!(p40(0x4000_0309), Some(23_040u64 << 20), "[O] ECC enabled");
        assert_eq!(p40(0x0000_0309), Some(24_576u64 << 20), "[O] ECC disabled");
        assert_eq!(usable_bytes(0x4000_0309), (24u64 << 30) / 16 * 15);
        assert_eq!(
            read_usable_bytes(|_| Ok::<_, NvStatus>(0x4000_0309)),
            Ok(23_040u64 << 20)
        );
        // [D] Equivalent 1 GiB-scale encoding (24 x 1 GiB)
        assert_eq!(p40(0x4000_018a), Some(23_040u64 << 20), "[D] ECC enabled");
        assert_eq!(p40(0x0000_018a), Some(24_576u64 << 20), "[D] ECC disabled");
        assert_eq!(usable_bytes(0x4000_018a), (24u64 << 30) / 16 * 15);
        assert_eq!(
            read_usable_bytes(|_| Ok::<_, NvStatus>(0x4000_018a)),
            Ok(23_040u64 << 20)
        );
    }

    /// Tesla M60 (GM204GL, 10de:13f2): the GM204 topology of the GTX 970 vector above (4 FBP x 1 FBPA,
    /// 2 LTC per FBP), with each FBPA `CSTATUS` at 2048 MiB ([D] derived; the per-FBPA registers of the
    /// M60 itself were not captured). The sum must equal the stock `memory.total` of the physical
    /// board ([O] 8192 MiB, ECC disabled). Maxwell ECC carve-out is out of scope until its register is
    /// disassembled.
    const TESLA_M60: &[(u32, u32)] = &[
        (0x0002_2438, 0x4),
        (0x0002_243c, 0x4),
        (0x0002_2458, 0x1),
        (0x0002_2450, 0x2),
        (0x0002_1d70, 0x0),
        (0x0002_1d74, 0x0),
        (0x0002_1d78, 0x0),
        (0x0002_1d7c, 0x0),
        (0x0002_1c14, 0x0),
        (0x0002_1d38, 0x0),
        (0x0010_f20c, 0x800),
        (0x0011_020c, 0x800),
        (0x0011_120c, 0x800),
        (0x0011_220c, 0x800),
        (0x0011_320c, 0x800),
    ];

    #[test]
    fn tesla_m60_golden_vram_vector_sums_four_fbpas_to_8192_mib() {
        use crate::gpu::chip_arch::ArchFamily;
        assert_eq!(
            read_maxwell_fb_bytes(true, maxwell_regs(TESLA_M60)),
            Some(8_192u64 << 20)
        );
        assert_eq!(
            read_vram_bytes_for_family(ArchFamily::Maxwell2, maxwell_regs(TESLA_M60)),
            Some(8_192u64 << 20)
        );
    }

    #[test]
    fn gm20x_reads_only_enabled_fbp_and_fbpa_partitions() {
        // GM200-like: 6 FBPs x 1 FBPA, FBP 5 fused off (0x21d38 bit 5) and FBPA 5 fused off in
        // FBIO; FBPA 5 answers PRI errors, so reading it would fail the sum.
        const SIX_FBP_ONE_OFF: &[(u32, u32)] = &[
            (0x0002_2438, 0x6),
            (0x0002_243c, 0x6),
            (0x0002_2458, 0x1),
            (0x0002_2450, 0x2),
            (0x0002_1d70, 0x0),
            (0x0002_1d74, 0x0),
            (0x0002_1d78, 0x0),
            (0x0002_1d7c, 0x0),
            (0x0002_1d80, 0x0),
            (0x0002_1d84, 0x0),
            (0x0002_1c14, 0x20),
            (0x0002_1d38, 0x20),
            (0x0011_020c, 0x400),
            (0x0011_120c, 0x400),
            (0x0011_220c, 0x400),
            (0x0011_320c, 0x400),
            (0x0011_420c, 0x400),
        ];
        assert_eq!(
            read_maxwell_fb_bytes(true, maxwell_regs(SIX_FBP_ONE_OFF)),
            Some(5120u64 << 20)
        );

        // FBP fuse alone also removes its partition from the sum (stock iterates the FBP mask
        // first), even when the FBIO fuse leaves that FBPA enabled and it answers.
        const FBP_FUSE_ONLY: &[(u32, u32)] = &[
            (0x0002_2438, 0x4),
            (0x0002_243c, 0x4),
            (0x0002_2458, 0x1),
            (0x0002_2450, 0x2),
            (0x0002_1d70, 0x0),
            (0x0002_1d74, 0x0),
            (0x0002_1d78, 0x0),
            (0x0002_1d7c, 0x0),
            (0x0002_1c14, 0x0),
            (0x0002_1d38, 0x8),
            (0x0011_020c, 0x400),
            (0x0011_120c, 0x400),
            (0x0011_220c, 0x400),
            (0x0011_320c, 0x400),
        ];
        assert_eq!(
            read_maxwell_fb_bytes(true, maxwell_regs(FBP_FUSE_ONLY)),
            Some(3072u64 << 20)
        );

        // Two FBPAs per FBP: FBPA index = fbp * per_fbp + j; FBIO bit 1 (FBP 0, j = 1) fused.
        const TWO_PER_FBP: &[(u32, u32)] = &[
            (0x0002_2438, 0x2),
            (0x0002_243c, 0x4),
            (0x0002_2458, 0x2),
            (0x0002_2450, 0x2),
            (0x0002_1d70, 0x0),
            (0x0002_1d74, 0x0),
            (0x0002_1c14, 0x2),
            (0x0002_1d38, 0x0),
            (0x0011_020c, 0x200),
            (0x0011_220c, 0x200),
            (0x0011_320c, 0x200),
        ];
        assert_eq!(
            read_maxwell_fb_bytes(true, maxwell_regs(TWO_PER_FBP)),
            Some(1536u64 << 20)
        );

        // CSTATUS keeps [16:0] only.
        const WIDE: &[(u32, u32)] = &[
            (0x0002_2438, 0x1),
            (0x0002_243c, 0x1),
            (0x0002_2458, 0x1),
            (0x0002_2450, 0x2),
            (0x0002_1d70, 0x0),
            (0x0002_1c14, 0x0),
            (0x0002_1d38, 0x0),
            (0x0011_020c, 0x000e_0800),
        ];
        assert_eq!(
            read_maxwell_fb_bytes(true, maxwell_regs(WIDE)),
            Some(2048u64 << 20)
        );
    }

    #[test]
    fn gm10x_sums_every_fbpa_the_fbio_fuse_leaves_enabled() {
        use crate::gpu::chip_arch::ArchFamily;
        // GM107 with 2 FBPAs of 4096 MiB (#245 Tesla M10 per-GPU layout): the broadcast read
        // is one partition (4096), the stock sum is 8192.
        const GM107_8G: &[(u32, u32)] = &[
            (0x0002_243c, 0x2),
            (0x0002_1c14, 0x0),
            (0x0010_f20c, 0x1000),
            (0x0011_020c, 0x1000),
            (0x0011_120c, 0x1000),
        ];
        assert_eq!(
            read_vram_bytes_for_family(ArchFamily::Maxwell1, maxwell_regs(GM107_8G)),
            Some(8192u64 << 20)
        );
        // FBIO fuse bit 0 removes FBPA 0; GM10x does not read the FBP count or fuse.
        const GM107_FUSED: &[(u32, u32)] =
            &[(0x0002_243c, 0x2), (0x0002_1c14, 0x1), (0x0011_120c, 0x800)];
        assert_eq!(
            read_maxwell_fb_bytes(false, maxwell_regs(GM107_FUSED)),
            Some(2048u64 << 20)
        );
    }

    #[test]
    fn maxwell_fb_size_refuses_unusable_topology_and_falls_back() {
        use crate::gpu::chip_arch::ArchFamily;
        // Zero FBPAs per FBP: stock asserts; refuse rather than double count.
        const PER_FBP_ZERO: &[(u32, u32)] = &[
            (0x0002_2438, 0x4),
            (0x0002_243c, 0x4),
            (0x0002_2458, 0x0),
            (0x0002_2450, 0x2),
            (0x0002_1d70, 0x0),
            (0x0002_1d74, 0x0),
            (0x0002_1d78, 0x0),
            (0x0002_1d7c, 0x0),
            (0x0002_1c14, 0x0),
            (0x0002_1d38, 0x0),
            (0x0011_020c, 0x400),
        ];
        assert_eq!(
            read_maxwell_fb_bytes(true, maxwell_regs(PER_FBP_ZERO)),
            None
        );
        // Every FBPA fused: empty mask.
        const ALL_FUSED: &[(u32, u32)] = &[(0x0002_243c, 0x4), (0x0002_1c14, 0xf)];
        assert_eq!(read_maxwell_fb_bytes(false, maxwell_regs(ALL_FUSED)), None);
        // An enabled FBPA that answers a PRI error fails the sum; the family reader then falls
        // back to the lower + upper ranges stock programmed into 0x100ce0.
        const DEAD_FBPA: &[(u32, u32)] = &[
            (0x0002_2438, 0x4),
            (0x0002_243c, 0x4),
            (0x0002_2458, 0x1),
            (0x0002_2450, 0x2),
            (0x0002_1d70, 0x0),
            (0x0002_1d74, 0x0),
            (0x0002_1d78, 0x0),
            (0x0002_1d7c, 0x0),
            (0x0002_1c14, 0x0),
            (0x0002_1d38, 0x0),
            (0x0011_020c, 0x400),
            (0x0010_0ce0, 0x2058_1386),
        ];
        assert_eq!(read_maxwell_fb_bytes(true, maxwell_regs(DEAD_FBPA)), None);
        assert_eq!(
            read_vram_bytes_for_family(ArchFamily::Maxwell2, maxwell_regs(DEAD_FBPA)),
            Some(4096u64 << 20)
        );
    }

    #[test]
    fn gm20x_skips_an_fbp_whose_ltcs_are_all_fused() {
        // FBP 2 keeps its FBPA (FBIO fuse clear, CSTATUS answers) but both LTCs are fused off:
        // stock asserts and does not count it.
        const FBP2_NO_LTC: &[(u32, u32)] = &[
            (0x0002_2438, 0x4),
            (0x0002_243c, 0x4),
            (0x0002_2458, 0x1),
            (0x0002_2450, 0x2),
            (0x0002_1d70, 0x0),
            (0x0002_1d74, 0x0),
            (0x0002_1d78, 0x3),
            (0x0002_1d7c, 0x0),
            (0x0002_1c14, 0x0),
            (0x0002_1d38, 0x0),
            (0x0011_020c, 0x400),
            (0x0011_120c, 0x400),
            (0x0011_220c, 0x400),
            (0x0011_320c, 0x400),
        ];
        assert_eq!(
            read_maxwell_fb_bytes(true, maxwell_regs(FBP2_NO_LTC)),
            Some(3072u64 << 20)
        );
        // Zero LTCs per FBP: stock asserts; refuse.
        const NO_LTCS: &[(u32, u32)] = &[
            (0x0002_2438, 0x1),
            (0x0002_243c, 0x1),
            (0x0002_2458, 0x1),
            (0x0002_2450, 0x0),
            (0x0002_1c14, 0x0),
            (0x0002_1d38, 0x0),
            (0x0011_020c, 0x400),
        ];
        assert_eq!(read_maxwell_fb_bytes(true, maxwell_regs(NO_LTCS)), None);
    }

    #[test]
    fn maxwell_local_memory_range_adds_the_upper_range() {
        // GTX 970: lower 56 << 26 = 3584 MiB, upper 32 << 24 = 512 MiB.
        assert_eq!(maxwell_local_memory_range_bytes(0x2058_1386), 4096u64 << 20);
        // Uniform part: no upper range, ECC bit keeps the lower one-sixteenth rule.
        assert_eq!(
            maxwell_local_memory_range_bytes((16 << 4) | 10),
            16u64 << 30
        );
        assert_eq!(
            maxwell_local_memory_range_bytes((1 << 30) | (16 << 4) | 10),
            15u64 << 30
        );
    }

    #[test]
    fn maxwell_fbpa_enable_mask_matches_nv030402rm() {
        assert_eq!(maxwell_fbpa_enable_mask(4, 0), 0xf);
        assert_eq!(maxwell_fbpa_enable_mask(4, 0x5), 0xa);
        // The fuse word is masked to [15:0] before inversion.
        assert_eq!(maxwell_fbpa_enable_mask(4, 0xffff_0000), 0xf);
        assert_eq!(maxwell_fbpa_enable_mask(0, 0), 0);
        // The inverted fuse word is zero-extended from 32 bits, as in `_nv030402rm`.
        assert_eq!(maxwell_fbpa_enable_mask(64, 0), 0xffff_ffff);
        assert_eq!(maxwell_fbpa_enable_mask(65, 0xffff), 0xffff_0000);
    }
}
