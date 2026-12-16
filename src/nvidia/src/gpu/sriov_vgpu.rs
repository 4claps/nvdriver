//! SR-IOV & vGPU Host/Guest Virtualization (`0xa080`–`0xa084`).
//!
//! Implements `RMSetSriovMode`, `RMSetSriovHeavyMode`, VF BAR1/VRAM slicing,
//! and `RmEnableVgpuSriovSysmemDirtyPageTracking` for live VM migration.

use super::{chip_arch::ArchFamily, registers::RegisterIo};
use crate::rmapi::status;
use core::ops::{Index, IndexMut};
use nv_rs_abi::NvStatus;

pub const MAX_VF_VMMU_GFIDS: usize = 32;
const REG_PFB_PRI_MMU_SRIOV_VMMU_TABLE_BASE: u32 = 0x001f_0000;
const REG_PFB_PRI_MMU_SRIOV_VMMU_SEGMENT_VALID_BASE: u32 = 0x001f_4000;
const REG_PFB_PRI_MMU_HYPERVISOR_CTL_TU102: u32 = 0x0010_0ed0;
const REG_PFB_PRI_MMU_VMMU_CFG0_TU102: u32 = 0x0010_0ef8;
pub const REG_PFB_FBHUB_VMMU_CFG0_TU102: u32 = 0x0000_a0d4;
const REG_PFB_PRI_MMU_HYPERVISOR_CTL_GH100: u32 = 0x001f_a5d0;
const REG_PFB_PRI_MMU_VMMU_CFG0_GH100: u32 = 0x001f_a5f8;
const VMMU_WORDS_PER_GFID: usize = 32;

/// A VF's GFID, `1..MAX_VF_VMMU_GFIDS`; GFID 0 is the PF. Only [`Gfid::new`] builds one, so a
/// [`PerGfid`] table never sees an index outside its entries. The zeroed value of an unused
/// record names entry 0, which no VF owns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Gfid(u8);

impl Gfid {
    pub const fn new(raw: u32) -> Option<Self> {
        if raw != 0 && (raw as usize) < MAX_VF_VMMU_GFIDS {
            Some(Self(raw as u8))
        } else {
            None
        }
    }

    pub const fn get(self) -> u32 {
        self.0 as u32
    }

    pub fn all() -> impl Iterator<Item = Self> {
        (1..MAX_VF_VMMU_GFIDS as u8).map(Self)
    }
}

/// One entry per VF GFID, indexed only by [`Gfid`].
#[derive(Clone, Copy)]
pub struct PerGfid<T>([T; MAX_VF_VMMU_GFIDS]);

impl<T> PerGfid<T> {
    pub const fn new(entries: [T; MAX_VF_VMMU_GFIDS]) -> Self {
        Self(entries)
    }

    pub fn iter(&self) -> impl Iterator<Item = (Gfid, &T)> {
        Gfid::all().zip(self.0[1..].iter())
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (Gfid, &mut T)> {
        Gfid::all().zip(self.0[1..].iter_mut())
    }

    pub fn get(&self, raw: u32) -> Option<&T> {
        Gfid::new(raw).map(|gfid| &self[gfid])
    }
}

impl<T: Default> Default for PerGfid<T> {
    fn default() -> Self {
        Self(core::array::from_fn(|_| T::default()))
    }
}

impl<T> Index<Gfid> for PerGfid<T> {
    type Output = T;

    fn index(&self, gfid: Gfid) -> &T {
        &self.0[gfid.0 as usize]
    }
}

impl<T> IndexMut<Gfid> for PerGfid<T> {
    fn index_mut(&mut self, gfid: Gfid) -> &mut T {
        &mut self.0[gfid.0 as usize]
    }
}

/// Sets `NV_RAMRL_ENTRY_TSG_GFID` in the first word of a TSG header.
pub const fn encode_tsg_gfid(header: u32, gfid: u8) -> u32 {
    (header & !0x0ff0) | ((gfid as u32) << 4)
}

fn vmmu_uses_turing_regs(family: ArchFamily) -> bool {
    matches!(
        family,
        ArchFamily::Turing | ArchFamily::Ampere | ArchFamily::Ada
    )
}

fn vmmu_reg_accessible(word: u32) -> bool {
    word != u32::MAX && word & 0xfff0_0000 != 0xbad0_0000
}

fn read_vmmu_word(io: &mut impl RegisterIo, offset: u32) -> Result<u32, NvStatus> {
    let value = io.read32(offset)?;
    vmmu_reg_accessible(value)
        .then_some(value)
        .ok_or(status::INVALID_STATE)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VmmuGeometry {
    segment_bytes: u64,
    segments_per_gfid: u32,
    turing_registers: bool,
}

#[derive(Default)]
struct BitmapWords {
    known: u32,
    words: [u32; VMMU_WORDS_PER_GFID],
}

impl BitmapWords {
    fn contains(&self, word: u32) -> bool {
        self.known & (1 << word) != 0
    }

    fn prior(
        &self,
        io: &mut impl RegisterIo,
        offset: u32,
        word: u32,
        mask: u32,
    ) -> Result<u32, NvStatus> {
        if self.contains(word) {
            return Ok(self.words[word as usize]);
        }
        if mask == u32::MAX {
            return Ok(0);
        }
        read_vmmu_word(io, offset)
    }

    fn record(&mut self, word: u32, value: u32) {
        self.words[word as usize] = value;
        self.known |= 1 << word;
    }
}

#[derive(Default)]
struct VmmuSlotWords {
    key: u32,
    active: bool,
    table: BitmapWords,
    valid: BitmapWords,
}

impl VmmuSlotWords {
    fn bind(&mut self, gfid: Gfid, words: u32, turing_registers: bool) -> Result<(), NvStatus> {
        let key = ((turing_registers as u32) << 31) | (gfid.get() << 16) | words;
        if self.key != key {
            if self.active {
                return Err(status::INVALID_STATE);
            }
            self.valid.known = 0;
            self.key = key;
        }
        self.active = true;
        Ok(())
    }
}

/// PF-owned bitmap state indexed by GFID. Valid-word state survives retirement of each VF lease.
#[derive(Default)]
pub struct VmmuOwnership {
    slots: PerGfid<VmmuSlotWords>,
}

impl VmmuOwnership {
    pub fn complete_retirement(&mut self, gfid: Gfid) {
        let slot = &mut self.slots[gfid];
        slot.active = false;
        slot.table.known = 0;
    }
}

impl VmmuGeometry {
    pub const fn segment_bytes(self) -> u64 {
        self.segment_bytes
    }

    pub fn read(io: &mut impl RegisterIo, family: ArchFamily) -> Result<Self, NvStatus> {
        let turing_registers = vmmu_uses_turing_regs(family);
        let reg = if turing_registers {
            REG_PFB_PRI_MMU_VMMU_CFG0_TU102
        } else {
            REG_PFB_PRI_MMU_VMMU_CFG0_GH100
        };
        let cfg0 = read_vmmu_word(io, reg)?;
        let code = cfg0 & 7;
        let segments_per_gfid = if turing_registers {
            cfg0 >> 22
        } else {
            cfg0 >> 16
        };
        if code > 5 || segments_per_gfid == 0 || segments_per_gfid > VMMU_WORDS_PER_GFID as u32 * 32
        {
            return Err(status::INVALID_STATE);
        }
        Ok(Self {
            segment_bytes: (32u64 << 20) << code,
            segments_per_gfid,
            turing_registers,
        })
    }

    /// Programs a segment-aligned framebuffer span already reserved by the PF for this VF.
    /// The caller owns the framebuffer flush and TLB invalidation.
    pub fn program(
        self,
        io: &mut impl RegisterIo,
        ownership: &mut VmmuOwnership,
        gfid: Gfid,
        base: u64,
        bytes: u64,
    ) -> Result<(), NvStatus> {
        let span = self.segment_span(base, bytes)?;
        let slot = &mut ownership.slots[gfid];
        slot.bind(gfid, span.2, self.turing_registers)?;
        let (ctl, enable) = self.hypervisor_ctl();
        let value = read_vmmu_word(io, ctl)?;
        if value & enable != enable {
            io.write32(ctl, value | enable)?;
        }

        self.update_table(io, slot, gfid, span, true)
    }

    pub fn clear(
        self,
        io: &mut impl RegisterIo,
        ownership: &mut VmmuOwnership,
        gfid: Gfid,
        base: u64,
        bytes: u64,
    ) -> Result<(), NvStatus> {
        let span = self.segment_span(base, bytes)?;
        let slot = &mut ownership.slots[gfid];
        slot.bind(gfid, span.2, self.turing_registers)?;
        read_vmmu_word(io, self.hypervisor_ctl().0)?;
        self.update_table(io, slot, gfid, span, false)
    }

    fn hypervisor_ctl(self) -> (u32, u32) {
        if self.turing_registers {
            (REG_PFB_PRI_MMU_HYPERVISOR_CTL_TU102, 0x101)
        } else {
            (REG_PFB_PRI_MMU_HYPERVISOR_CTL_GH100, 0x1)
        }
    }

    pub fn validate_span(self, base: u64, bytes: u64) -> Result<(), NvStatus> {
        self.segment_span(base, bytes).map(|_| ())
    }

    fn segment_span(self, base: u64, bytes: u64) -> Result<(u32, u32, u32), NvStatus> {
        let start = base / self.segment_bytes;
        let end = start
            .checked_add(bytes / self.segment_bytes)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        let words = self.segments_per_gfid.div_ceil(32);
        if start == end
            || !base.is_multiple_of(self.segment_bytes)
            || !bytes.is_multiple_of(self.segment_bytes)
            || end > u64::from(self.segments_per_gfid)
        {
            return Err(NvStatus::INVALID_ARGUMENT);
        }

        Ok((start as u32, end as u32, words))
    }

    fn update_table(
        self,
        io: &mut impl RegisterIo,
        ownership: &mut VmmuSlotWords,
        gfid: Gfid,
        (start, end, words): (u32, u32, u32),
        enable: bool,
    ) -> Result<(), NvStatus> {
        for word in start / 32..=(end - 1) / 32 {
            if !enable && !ownership.table.contains(word) {
                continue;
            }
            let first = word * 32;
            let lo = start.saturating_sub(first);
            let hi = (end - first).min(32);
            let mask = (u32::MAX << lo) & (u32::MAX >> (32 - hi));
            let off = (gfid.get() * words + word) * 4;
            let valid = if enable && !self.turing_registers {
                let valid = REG_PFB_PRI_MMU_SRIOV_VMMU_SEGMENT_VALID_BASE + off;
                Some((valid, ownership.valid.prior(io, valid, word, mask)?))
            } else {
                None
            };
            let table = REG_PFB_PRI_MMU_SRIOV_VMMU_TABLE_BASE + off;
            let current = ownership.table.prior(io, table, word, mask)?;
            let value = if enable {
                current | mask
            } else {
                current & !mask
            };
            io.write32(table, value)?;
            ownership.table.record(word, value);
            if let Some((valid, current)) = valid {
                let value = current | mask;
                if current != value {
                    io.write32(valid, value)?;
                }
                ownership.valid.record(word, value);
            }
        }
        Ok(())
    }
}

/// SR-IOV virtualization operating mode (`RMSetSriovMode` / `RMSetSriovHeavyMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SriovMode {
    Disabled,
    Standard,
    Heavy,
}

/// One active SR-IOV Virtual Function (`0xa082` `NVA082_HOST_VGPU_DEVICE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VgpuVfInstance {
    pub gfid: u8,
    pub vram_offset: u64,
    pub vram_size: u64,
    pub dirty_tracking_enabled: bool,
    pub dirty_page_bitmap: u64,
}

/// Host SR-IOV / vGPU partition manager (supports up to 16 VFs, zero heap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SriovVgpuManager {
    pub mode: SriovMode,
    pub max_vfs: u8,
    pub total_vram_bytes: u64,
    pub next_vram_offset: u64,
    pub vfs: [Option<VgpuVfInstance>; 16],
}

impl Default for SriovVgpuManager {
    fn default() -> Self {
        Self::new(32 * 1024 * 1024 * 1024)
    }
}

impl SriovVgpuManager {
    pub const fn new(total_vram_bytes: u64) -> Self {
        Self {
            mode: SriovMode::Disabled,
            max_vfs: 16,
            total_vram_bytes,
            next_vram_offset: 0,
            vfs: [None; 16],
        }
    }

    /// Enables SR-IOV mode (`Standard` or `Heavy`).
    pub fn set_mode(&mut self, mode: SriovMode) -> NvStatus {
        self.mode = mode;
        NvStatus::OK
    }

    /// Provisions a VF (`gfid = 1..=16`) with a dedicated VRAM slice.
    pub fn create_vf(&mut self, vram_size: u64) -> Result<u8, NvStatus> {
        if self.mode == SriovMode::Disabled {
            return Err(NvStatus(0x56)); // NV_ERR_NOT_SUPPORTED
        }
        if vram_size == 0 || self.next_vram_offset.saturating_add(vram_size) > self.total_vram_bytes
        {
            return Err(NvStatus(0x1a)); // NV_ERR_INSUFFICIENT_RESOURCES
        }
        for (idx, slot) in self.vfs.iter_mut().enumerate() {
            if slot.is_none() {
                let gfid = (idx as u8) + 1;
                let off = self.next_vram_offset;
                self.next_vram_offset = off.saturating_add(vram_size);
                *slot = Some(VgpuVfInstance {
                    gfid,
                    vram_offset: off,
                    vram_size,
                    dirty_tracking_enabled: false,
                    dirty_page_bitmap: 0,
                });
                return Ok(gfid);
            }
        }
        Err(NvStatus(0x1a))
    }

    /// Enables or disables live-migration sysmem/VRAM dirty-page tracking for `gfid`.
    pub fn set_dirty_page_tracking(&mut self, gfid: u8, enable: bool) -> NvStatus {
        for slot in self.vfs.iter_mut() {
            if let Some(vf) = slot.as_mut() {
                if vf.gfid == gfid {
                    vf.dirty_tracking_enabled = enable;
                    if !enable {
                        vf.dirty_page_bitmap = 0;
                    }
                    return NvStatus::OK;
                }
            }
        }
        NvStatus(0x57) // NV_ERR_OBJECT_NOT_FOUND
    }

    /// Marks a guest page index dirty during live migration and returns the bitmap.
    pub fn mark_dirty_page(&mut self, gfid: u8, page_idx: u8) -> Result<u64, NvStatus> {
        for slot in self.vfs.iter_mut() {
            if let Some(vf) = slot.as_mut() {
                if vf.gfid == gfid {
                    if vf.dirty_tracking_enabled && page_idx < 64 {
                        vf.dirty_page_bitmap |= 1u64 << page_idx;
                    }
                    return Ok(vf.dirty_page_bitmap);
                }
            }
        }
        Err(NvStatus(0x57))
    }

    /// Destroys a VF instance and rewinds `next_vram_offset` to the highest active watermark.
    pub fn destroy_vf(&mut self, gfid: u8) -> NvStatus {
        let mut found = false;
        let mut watermark = 0u64;
        for slot in self.vfs.iter_mut() {
            if let Some(vf) = *slot {
                if vf.gfid == gfid {
                    *slot = None;
                    found = true;
                } else {
                    let end = vf.vram_offset.saturating_add(vf.vram_size);
                    if end > watermark {
                        watermark = end;
                    }
                }
            }
        }
        if found {
            self.next_vram_offset = watermark;
            NvStatus::OK
        } else {
            NvStatus(0x57)
        }
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use std::collections::BTreeMap;
    use std::vec::Vec;

    #[derive(Default)]
    struct Registers {
        values: BTreeMap<u32, u32>,
        writes: Vec<(u32, u32)>,
        read_failure: Option<u32>,
        write_failure: Option<u32>,
    }

    impl RegisterIo for Registers {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            if self.read_failure == Some(offset) {
                return Err(status::INVALID_STATE);
            }
            Ok(self.values.get(&offset).copied().unwrap_or(0))
        }

        fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
            if self.write_failure == Some(offset) {
                return Err(status::INVALID_STATE);
            }
            self.writes.push((offset, value));
            self.values.insert(offset, value);
            Ok(())
        }
    }

    fn g(raw: u32) -> Gfid {
        Gfid::new(raw).unwrap()
    }

    #[test]
    fn gfids_outside_the_vf_range_never_index_a_table() {
        for raw in [0, MAX_VF_VMMU_GFIDS as u32, u32::MAX] {
            assert_eq!(Gfid::new(raw), None);
        }
        let mut table = PerGfid::new([0u32; MAX_VF_VMMU_GFIDS]);
        table[g(31)] = 7;
        assert_eq!(
            (
                table.get(31),
                table.get(32),
                table.get(u32::MAX),
                table.get(0)
            ),
            (Some(&7), None, None, None)
        );
        assert_eq!(
            table.iter().map(|(gfid, _)| gfid.get()).collect::<Vec<_>>(),
            (1..32).collect::<Vec<_>>()
        );
    }

    #[test]
    fn ampere_vmmu_programs_only_the_selected_gfid_segments() {
        let mut io = Registers::default();
        let mut ownership = VmmuOwnership::default();
        io.values.insert(0x0010_0ef8, (64 << 22) | 1);
        io.values.insert(0x001f_0010, 1);
        let config = VmmuGeometry::read(&mut io, ArchFamily::Ampere).unwrap();
        let seg = 64 << 20;
        assert_eq!(config.segment_bytes(), seg);
        assert_eq!(
            config.program(&mut io, &mut ownership, g(2), 31 * seg, 3 * seg),
            Ok(())
        );
        assert_eq!(
            io.writes,
            [
                (0x0010_0ed0, 0x101),
                (0x001f_0010, 0x8000_0001),
                (0x001f_0014, 3)
            ]
        );
        assert_eq!(
            config.validate_span(63 * seg, 2 * seg),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(
            config.program(&mut io, &mut ownership, g(2), 63 * seg, 2 * seg),
            Err(NvStatus::INVALID_ARGUMENT)
        );
        assert_eq!(io.writes.len(), 3);
        io.writes.clear();
        assert_eq!(
            config.clear(&mut io, &mut ownership, g(2), 31 * seg, 3 * seg),
            Ok(())
        );
        assert_eq!(io.writes, [(0x001f_0010, 1), (0x001f_0014, 0)]);
    }

    #[test]
    fn vmmu_propagates_independent_access_failures() {
        let mut io = Registers::default();
        let mut ownership = VmmuOwnership::default();
        let ctl = REG_PFB_PRI_MMU_HYPERVISOR_CTL_TU102;
        let offset = REG_PFB_PRI_MMU_SRIOV_VMMU_TABLE_BASE + 4;
        io.values.insert(REG_PFB_PRI_MMU_VMMU_CFG0_TU102, 32 << 22);
        let config = VmmuGeometry::read(&mut io, ArchFamily::Ampere).unwrap();
        let seg = config.segment_bytes();

        for inaccessible in [u32::MAX, 0xbadf_0101, 0xbad0_0000] {
            io.values.insert(ctl, inaccessible);
            assert_eq!(
                config.program(&mut io, &mut ownership, g(1), 0, seg),
                Err(status::INVALID_STATE)
            );
            assert!(io.writes.is_empty());
        }
        io.values.insert(ctl, 0x101);
        io.read_failure = Some(offset);
        assert_eq!(
            config.program(&mut io, &mut ownership, g(1), 0, seg),
            Err(status::INVALID_STATE)
        );
        assert_eq!(config.clear(&mut io, &mut ownership, g(1), 0, seg), Ok(()));
        assert!(io.writes.is_empty());
        io.read_failure = None;
        io.write_failure = Some(offset);
        assert_eq!(
            config.program(&mut io, &mut ownership, g(1), 0, seg),
            Err(status::INVALID_STATE)
        );
        assert!(io.writes.is_empty());
        io.write_failure = None;
        assert_eq!(
            config.program(&mut io, &mut ownership, g(1), seg, seg),
            Ok(())
        );
        assert_eq!(io.writes, [(offset, 2)]);
    }

    #[test]
    fn vmmu_rejects_unverified_geometry() {
        let mut io = Registers::default();
        let cfg = REG_PFB_PRI_MMU_VMMU_CFG0_GH100;
        for word in [0, u32::MAX, 0xbadf_0000, (1025 << 16) | 1, (64 << 16) | 7] {
            io.values.insert(cfg, word);
            assert_eq!(
                VmmuGeometry::read(&mut io, ArchFamily::Hopper),
                Err(status::INVALID_STATE)
            );
        }
        io.values.insert(cfg, 64 << 16);
        io.read_failure = Some(cfg);
        assert_eq!(
            VmmuGeometry::read(&mut io, ArchFamily::Hopper),
            Err(status::INVALID_STATE)
        );
        assert!(io.writes.is_empty());
    }

    #[test]
    fn ampere_can_replace_and_clear_fully_owned_vmmu_words() {
        let mut io = Registers::default();
        let mut ownership = VmmuOwnership::default();
        io.values
            .insert(REG_PFB_PRI_MMU_VMMU_CFG0_TU102, (64 << 22) | 1);
        let config = VmmuGeometry::read(&mut io, ArchFamily::Ampere).unwrap();
        let bytes = 64 * config.segment_bytes();
        let first = REG_PFB_PRI_MMU_SRIOV_VMMU_TABLE_BASE + 8;
        assert_eq!(
            config.program(&mut io, &mut ownership, g(1), 0, bytes),
            Ok(())
        );
        assert_eq!(
            config.program(&mut io, &mut ownership, g(1), 0, bytes),
            Ok(())
        );
        assert_eq!(io.values[&first], u32::MAX);
        assert_eq!(io.values[&(first + 4)], u32::MAX);
        assert_eq!(
            config.clear(&mut io, &mut ownership, g(1), 0, config.segment_bytes()),
            Ok(())
        );
        assert_eq!(io.values[&first], u32::MAX - 1);
        assert_eq!(
            config.clear(&mut io, &mut ownership, g(1), 0, bytes),
            Ok(())
        );
        assert_eq!(
            &io.writes[io.writes.len() - 2..],
            &[(first, 0), (first + 4, 0)]
        );
    }

    #[test]
    fn hopper_vmmu_programs_segment_valid_bits() {
        let mut io = Registers::default();
        let mut ownership = VmmuOwnership::default();
        io.values.insert(0x001f_a5f8, 64 << 16);
        let config = VmmuGeometry::read(&mut io, ArchFamily::Hopper).unwrap();
        assert_eq!(config.segment_bytes(), 32 << 20);
        assert_eq!(
            config.program(
                &mut io,
                &mut ownership,
                g(1),
                0,
                32 * config.segment_bytes()
            ),
            Ok(())
        );
        assert_eq!(
            io.writes,
            [
                (0x001f_a5d0, 1),
                (0x001f_0008, u32::MAX),
                (0x001f_4008, u32::MAX)
            ]
        );
        io.writes.clear();
        assert_eq!(
            config.program(
                &mut io,
                &mut ownership,
                g(1),
                0,
                32 * config.segment_bytes()
            ),
            Ok(())
        );
        assert_eq!(io.writes, [(0x001f_0008, u32::MAX)]);

        assert_eq!(
            config.clear(
                &mut io,
                &mut ownership,
                g(1),
                0,
                32 * config.segment_bytes()
            ),
            Ok(())
        );
        ownership.complete_retirement(g(1));
        io.writes.clear();
        assert_eq!(
            config.program(&mut io, &mut ownership, g(1), 0, config.segment_bytes()),
            Ok(())
        );
        assert_eq!(io.writes, [(0x001f_0008, 1)]);
    }

    #[test]
    fn hopper_does_not_import_an_ambiguous_bitmap_word() {
        let mut io = Registers::default();
        let mut ownership = VmmuOwnership::default();
        io.values.insert(REG_PFB_PRI_MMU_VMMU_CFG0_GH100, 32 << 16);
        io.values.insert(REG_PFB_PRI_MMU_HYPERVISOR_CTL_GH100, 1);
        let config = VmmuGeometry::read(&mut io, ArchFamily::Hopper).unwrap();
        let bytes = config.segment_bytes();
        for reg in [
            REG_PFB_PRI_MMU_SRIOV_VMMU_TABLE_BASE + 4,
            REG_PFB_PRI_MMU_SRIOV_VMMU_SEGMENT_VALID_BASE + 4,
        ] {
            for fault in [u32::MAX, 0xbadf_0000, 0xbad0_1234] {
                io.values.insert(reg, fault);
                assert_eq!(
                    config.program(&mut io, &mut ownership, g(1), 0, bytes),
                    Err(status::INVALID_STATE)
                );
                assert_eq!(
                    config.clear(&mut io, &mut ownership, g(1), 0, bytes),
                    Ok(())
                );
                assert!(io.writes.is_empty());
            }
            io.values.remove(&reg);
        }
        assert_eq!(
            config.program(&mut io, &mut ownership, g(1), 0, 32 * bytes),
            Ok(())
        );
        assert_eq!(
            config.program(&mut io, &mut ownership, g(1), 0, bytes),
            Ok(())
        );
        assert_eq!(
            config.clear(&mut io, &mut ownership, g(1), 0, bytes),
            Ok(())
        );
        assert_eq!(
            io.values[&(REG_PFB_PRI_MMU_SRIOV_VMMU_TABLE_BASE + 4)],
            u32::MAX - 1
        );
        assert_eq!(
            io.values[&(REG_PFB_PRI_MMU_SRIOV_VMMU_SEGMENT_VALID_BASE + 4)],
            u32::MAX
        );
    }

    #[test]
    fn tsg_gfid_preserves_all_other_header_bits() {
        assert_eq!(encode_tsg_gfid(0xdead_beef, 0x5a), 0xdead_b5af);
        assert_eq!(encode_tsg_gfid(0xdead_beef, 0), 0xdead_b00f);
    }

    #[test]
    fn sriov_vf_allocation_and_dirty_page_tracking_work() {
        let mut mgr = SriovVgpuManager::new(16 * 1024 * 1024 * 1024);
        assert_eq!(mgr.create_vf(4 * 1024 * 1024 * 1024), Err(NvStatus(0x56)));
        mgr.set_mode(SriovMode::Heavy);

        let vf1 = mgr.create_vf(4 * 1024 * 1024 * 1024).unwrap();
        assert_eq!(vf1, 1);
        assert_eq!(mgr.set_dirty_page_tracking(vf1, true), NvStatus::OK);
        assert_eq!(mgr.mark_dirty_page(vf1, 3).unwrap(), 1 << 3);
        assert_eq!(mgr.destroy_vf(vf1), NvStatus::OK);
        // Destroying the sole VF reclaims VRAM watermark so a full 16 GiB VF fits.
        assert_eq!(mgr.create_vf(16 * 1024 * 1024 * 1024).unwrap(), 1);
    }
}
