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
}
/// 3-tier VRAM sizing across Maxwell–Blackwell (`_nv005925rm`):
/// - Maxwell (`GM10x`/`GM20x`, `_nv041677rm`): `NV_PFB_FBPA_CSTATUS` (`0x10f20c`, MB in `[19:0]`).
/// - Pascal/Volta/Turing (`GP10x`/`GV100`/`TU10x`, `_nv041679rm`): `0x100ce0` bitfield (`usable_bytes`).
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
            if let Some(raw) = read32(0x0010_f20c).filter(|&v| valid(v)) {
                let mb = u64::from(raw & 0x000f_ffff);
                if mb >= 64 {
                    mb << 20
                } else {
                    usable_bytes(read32(0x0010_0ce0).filter(|&v| valid(v))?)
                }
            } else {
                usable_bytes(read32(0x0010_0ce0).filter(|&v| valid(v))?)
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
            let raw = read32(0x0011_83a4).filter(|&v| valid(v))?;
            u64::from(raw & 0x000f_ffff) << 20
        }
    };
    if (0x0400_0000..=(1u64 << 42)).contains(&bytes) {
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
        let g12 = 12u64 << 30;
        let g64 = 64u64 << 30;
        let g80 = 80u64 << 30;
        // 0 = unclamped (preserves full 12 GiB CMP 100-100 / 64 GiB CMP 170HX).
        assert_eq!(clamp_vram_bytes(g12, 0), g12);
        assert_eq!(clamp_vram_bytes(g64, 0), g64);
        // Clamps 80 GiB CMP 170HX safely down to 40 GiB (40960 MiB).
        assert_eq!(clamp_vram_bytes(g80, 40960), 40u64 << 30);
        // Never exceeds physical detected VRAM.
        assert_eq!(clamp_vram_bytes(g12, 65536), g12);
    }
}
