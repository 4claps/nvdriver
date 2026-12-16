//! GV100 first-open memory placement, computed as the original computes it.
//!
//! Original producers, in first-open order (PF, no display engine):
//!
//! * region table: MemoryManager+340 `_nv043988rm` from register 0x100ce0
//!   (`vram::usable_bytes`, `_nv041679rm`) and the LTC count `_nv044754rm`;
//! * comptag geometry: MemorySystem+ef0 `_nv045239rm` -> `_nv045238rm`;
//! * BAR2 hidden range: KernelBus+168 `_nv039317rm` with the size of
//!   KernelBus+170 `_nv039316rm` (fault buffers `_nv040937rm`, access-counter
//!   buffers `_nv059748rm`, fault-method buffers `_nv040202rm`);
//! * reserved size: `_nv044065rm` and `_nv044075rm`;
//! * comptag store size: MemorySystem+ef8 `_nv044284rm`, +f28 `_nv044460rm`;
//! * reserved base and region: `_nv043997rm`, `_nv044000rm`;
//! * internal heap region: MemoryManager+300 `_nv043815rm`, `_nv043817rm`,
//!   `_nv044072rm`;
//! * framebuffer requests: `_nv014072rm` -> `_nv043803rm` -> `_nv060574rm` ->
//!   `_nv035538rm`, modelled by [`InternalHeap`] for contiguous requests in
//!   one internal region.
//!
//! * requests after the BAR2 test page, in the original order when the WPR
//!   shadow is copied without a copy-engine channel: [`init_locked`] (WPR
//!   primary and shadow, PMU instance block, PMU super surface),
//!   [`fifo_init`] (runlist buffers) and [`HsLoad`] (HS image, Falcon
//!   instance block, the five page levels of the Falcon address space).
//!
//! Every function here is compared with those instructions by
//! `tools/check_gpu_memory_placement_binary.py`. Inputs the original takes
//! from objects this crate does not construct are parameters; nothing is
//! defaulted silently.
use super::{bar2_setup, vram};
use crate::gpu::gmmu_fault_buffer_size as fault_size;
use nv_rs_abi::NvStatus;

/// Access-counter buffer entries, read by OBJUVM+1b8 `_nv059748rm`.
pub const ACCESS_COUNTER_ENTRIES: u32 = 0x10_0a0c;
/// Channel count, read by OBJFIFO+1a8 `_nv027729rm`.
pub const FIFO_CHANNELS: u32 = 0x2008;
/// Offset 0x28 of the first copy engine's aperture (0x104000 on the traced
/// V100), read by OBJCE+320 `_nv018880rm`.
pub const COPY_ENGINE_0_CAPABILITIES: u32 = 0x10_4028;
/// Offset 0x3f4 of the LTC broadcast aperture, read by `_nv045563rm`.
pub const LTC_GEOMETRY: u32 = 0x17_e3f4;
/// LTC count in the low five bits, read by MemorySystem+b10 `_nv044754rm`.
pub const LTC_COUNT: u32 = 0x12_006c;
/// Framebuffer range, read by KernelMemorySystem+108 `_nv041679rm`.
pub const FRAMEBUFFER_RANGE: u32 = 0x10_0ce0;
/// `NV_FUSE_STATUS_OPT_DISPLAY` on GV100 (`_nv030374rm`): bit 0 set means display is fused off.
pub const DISPLAY_FUSE: u32 = 0x2_1c04;
/// `NV_PDISP_VGA_WORKSPACE_BASE` on NvDisplay (`_nv060397rm` / `_nv060370rm`).
pub const VGA_WORKSPACE_BASE: u32 = 0x62_5f04;
/// Run queues: KernelFifo+190 `_nv040337rm`.
pub const RUN_QUEUES: u32 = 2;
/// Aperture limits `_nv039557rm` sets without a registry override when
/// neither of its two GPU predicates holds: 32 MiB visible, 16 MiB for RM.
pub const DEFAULT_VISIBLE_LIMIT: u64 = 0x01ff_ffff;
pub const DEFAULT_RM_APERTURE_LIMIT: u64 = 0x00ff_ffff;
/// Size and alignment of each OBJGMMU dummy page: `_nv029392rm` returns the
/// default big page size (KernelGmmu+498) without the registry key.
pub const DUMMY_PAGE_BYTES: u64 = 0x1_0000;

const PAGE: u64 = 0x1000;
const BIG_PAGE: u64 = 0x1_0000;
const HUGE_PAGE: u64 = 0x20_0000;
/// `_nv040818rm`: requests below this size get 4 KiB pages.
const BIG_PAGE_THRESHOLD: u64 = 0x8000;
const MEGABYTE: u64 = 0x10_0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Register(NvStatus),
    /// The original reports an assertion with this line for the inputs.
    Asserted(u32),
    /// The original fails with this status.
    Status(u32),
    /// The page levels are outside what `bar2_setup` models.
    Levels(bar2_setup::Error),
    /// A region table shape the model does not cover.
    Regions,
    /// No free range of the internal region holds the request.
    NoSpace,
    /// More free ranges or regions than the fixed tables hold.
    Capacity,
    /// The released range is not an allocation of this heap.
    Foreign,
}
impl From<NvStatus> for Error {
    fn from(status: NvStatus) -> Self {
        Self::Register(status)
    }
}

const fn page_up32(value: u32) -> u32 {
    value.wrapping_add(0xfff) & 0xffff_f000
}
const fn up(value: u64, unit: u64) -> u64 {
    value.wrapping_add(unit - 1) & !(unit - 1)
}

/// OBJCE+378 `_nv018898rm` over OBJCE+320 `_nv018880rm`: the size of one
/// fault-method buffer from the population count of the low sixteen bits.
pub const fn ce_fault_method_buffer_bytes(capabilities: u32) -> u32 {
    let engines = (capabilities & 0xffff).count_ones();
    page_up32(engines.wrapping_mul(13).wrapping_add(2).wrapping_mul(0x87))
}

/// Objects `_nv039316rm` consults besides registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HiddenConfig {
    pub fault: fault_size::Inputs,
    /// GPU+1f90 present; without it the size is zero.
    pub kernel_gmmu: bool,
    /// OBJUVM+220 when GPU+22f0 is present.
    pub access_counter_buffers: Option<u32>,
    /// KernelFifo+458 when KernelFifo+456 is set.
    pub channel_override: Option<u32>,
    /// A copy engine object exists (`_nv018874rm`).
    pub copy_engine: bool,
}
impl HiddenConfig {
    /// GV100 first open: OBJUVM+220 is 1 (property initializer
    /// `_nv005845rm`), no channel override, a copy engine present, and the
    /// fault-buffer rewrite predicates clear (the traced V100 shows the
    /// read, write, read form of `_nv040937rm`).
    pub const GV100_FIRST_OPEN: Self = Self {
        fault: fault_size::Inputs {
            gpu_1e60_54: false,
            gpu_90e: false,
            gpu_4de2: false,
        },
        kernel_gmmu: true,
        access_counter_buffers: Some(1),
        channel_override: None,
        copy_engine: true,
    };
}

/// KernelBus+170 `_nv039316rm` on a PF, with the register accesses in the
/// original order. All arithmetic is 32-bit as in the original.
pub fn hidden_aperture_bytes<S: fault_size::Services>(
    services: &mut S,
    config: HiddenConfig,
) -> Result<u32, Error> {
    if !config.kernel_gmmu {
        return Ok(0);
    }
    let mut counters = 0u32;
    for _ in 0..config.access_counter_buffers.unwrap_or(0) {
        counters = counters.wrapping_add(services.read32(ACCESS_COUNTER_ENTRIES)? << 5);
    }
    let nonreplayable = fault_size::fault_buffer_size(services, config.fault, 0)?;
    let replayable = fault_size::fault_buffer_size(services, config.fault, 1)?;
    // KernelFifo+218 _nv040202rm(gpu, fifo, 0).
    let channels = services.read32(FIFO_CHANNELS)?;
    if channels == 0 {
        return Err(Error::Asserted(0x2b));
    }
    let groups = match config.channel_override {
        Some(limit) if limit < channels => limit,
        _ => channels,
    };
    let buffer = if config.copy_engine {
        ce_fault_method_buffer_bytes(services.read32(COPY_ENGINE_0_CAPABILITIES)?)
    } else {
        0
    };
    let fifo = RUN_QUEUES.wrapping_mul(groups).wrapping_mul(buffer);
    Ok(page_up32(replayable)
        .wrapping_add(page_up32(nonreplayable))
        .wrapping_add(counters)
        .wrapping_add(0xfff)
        .wrapping_add(fifo)
        & 0xffff_f000)
}

/// The BAR2 range words of KernelBus (+45d8, +45e0, +45e8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bar2Ranges {
    pub visible_limit: u64,
    pub hidden_base: u64,
    pub hidden_limit: u64,
}

/// KernelBus+168 `_nv039317rm`: the size is asked for only while no hidden
/// limit is set.
pub fn hidden_range(
    mut ranges: Bar2Ranges,
    size: impl FnOnce() -> Result<u32, Error>,
) -> Result<Bar2Ranges, Error> {
    if ranges.hidden_limit == 0 {
        let size = size()?;
        if size != 0 {
            if ranges.hidden_base == 0 && ranges.visible_limit != 0 {
                ranges.hidden_base = ranges.visible_limit + 1;
            }
            ranges.hidden_limit = u64::from(size - 1).wrapping_add(ranges.hidden_base);
        }
    }
    Ok(ranges)
}

/// Offsets inside reserved memory and its size before rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservedLayout {
    pub bar1_instance: u64,
    pub bar2_instance: u64,
    pub page_directory: u64,
    pub page_tables: u64,
    pub size: u64,
}

/// `_nv044065rm` and `_nv044075rm` without a display engine and without the
/// MemorySystem extra region: `workaround` is registry RMBug1848110War == 1.
pub fn pre_init_reserved(workaround: bool, levels: &bar2_setup::LevelSizes) -> ReservedLayout {
    let start = if workaround { 0x1_0000 } else { 0 };
    pre_init_reserved_from_offset(start, levels)
}

/// BAR instance blocks and BAR2 levels after the display/MemorySystem prefix
/// of `_nv044065rm` has been accounted for, with framebuffer apertures.
pub(super) fn pre_init_reserved_from_offset(
    start: u64,
    levels: &bar2_setup::LevelSizes,
) -> ReservedLayout {
    let bar1_instance = up(start, PAGE);
    let page_directory = up(bar1_instance + 2 * PAGE, PAGE);
    let page_tables = up(page_directory + levels.directory_bytes, PAGE);
    ReservedLayout {
        bar1_instance,
        bar2_instance: bar1_instance + PAGE,
        page_directory,
        page_tables,
        size: up(page_tables + levels.tables_bytes, PAGE),
    }
}

/// One framebuffer region descriptor (0x28 bytes at MemoryManager+858).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Region {
    pub base: u64,
    pub limit: u64,
    pub reserved_bytes: u64,
    pub reserved: bool,
    pub performance: u32,
    pub compressed: bool,
    pub iso: bool,
    pub protected: bool,
    pub internal_heap: bool,
    pub lost_on_suspend: bool,
}

/// Entries of the original table.
pub const MAX_REGIONS: usize = 16;

/// The region table; `N` may be smaller than the original sixteen entries
/// where a caller knows its bound (the kernel keeps its stack frames small).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionTable<const N: usize = MAX_REGIONS> {
    count: usize,
    regions: [Region; N],
}
impl<const N: usize> Default for RegionTable<N> {
    fn default() -> Self {
        Self::new()
    }
}
impl<const N: usize> RegionTable<N> {
    pub const fn new() -> Self {
        Self {
            count: 0,
            regions: [Region {
                base: 0,
                limit: 0,
                reserved_bytes: 0,
                reserved: false,
                performance: 0,
                compressed: false,
                iso: false,
                protected: false,
                internal_heap: false,
                lost_on_suspend: false,
            }; N],
        }
    }
    pub fn from_regions(regions: &[Region]) -> Result<Self, Error> {
        let mut table = Self::new();
        for region in regions {
            table.push(*region)?;
        }
        Ok(table)
    }
    /// Append one region as a table initializer does.
    pub fn push(&mut self, region: Region) -> Result<(), Error> {
        if self.count >= N {
            return Err(Error::Capacity);
        }
        self.regions[self.count] = region;
        self.count += 1;
        Ok(())
    }
    pub fn regions(&self) -> &[Region] {
        &self.regions[..self.count]
    }
    /// `_nv014086rm`: duplicate entry `index` into the one above it.
    fn open(&mut self, index: usize) -> Result<(), Error> {
        if self.count >= N {
            // The original asserts at sixteen entries; a smaller table ends here.
            return Err(if N < MAX_REGIONS {
                Error::Capacity
            } else {
                Error::Asserted(0x83)
            });
        }
        let mut slot = self.count;
        while slot > index {
            self.regions[slot] = core::hint::black_box(self.regions[slot - 1]);
            slot -= 1;
        }
        self.count += 1;
        Ok(())
    }
    /// `_nv044000rm`: place a region inside the one that contains it and
    /// return its index.
    pub fn insert(&mut self, new: Region) -> Result<usize, Error> {
        let index = self
            .regions()
            .iter()
            .position(|region| region.base <= new.base && new.limit <= region.limit)
            .ok_or(Error::Asserted(0xb5))?;
        let old = self.regions[index];
        if old.base == new.base && old.limit == new.limit {
            self.regions[index] = new;
            return Ok(index);
        }
        if old.base == new.base {
            self.open(index)?;
            self.regions[index] = new;
            self.regions[index + 1].base = new.limit + 1;
            return Ok(index);
        }
        if old.limit == new.limit {
            self.open(index)?;
            self.regions[index + 1] = new;
            self.regions[index].limit = new.base - 1;
            return Ok(index + 1);
        }
        if self.count + 2 > N {
            return Err(if N < MAX_REGIONS {
                Error::Capacity
            } else {
                Error::Asserted(0x83)
            });
        }
        self.open(index)?;
        self.regions[index + 1] = new;
        self.open(index + 1)?;
        self.regions[index + 2] = old;
        self.regions[index + 2].base = new.limit + 1;
        self.regions[index].limit = new.base - 1;
        Ok(index + 1)
    }
}

/// Inputs of `_nv043997rm` besides the region table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseInputs {
    /// MemoryManager+830.
    pub megabytes: u64,
    /// MemoryManager+490 as PreInit left it.
    pub reserved_bytes: u64,
    /// MemorySystem+1388.
    pub extra_bytes: u64,
    /// MemoryManager+cec.
    pub at_bottom: bool,
    /// `_nv030875rm`: byte 231 of the GPU+23c0 object.
    pub confidential: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Base {
    pub base: u64,
    pub size: u64,
}

/// `_nv043997rm` on a PF without a display engine and with GPU+998, GPU+52fc
/// and GPU+916 clear: rounds the reserved size, places it and inserts its
/// region. `usable` is MemoryManager+820.
pub fn init_reserved<const N: usize>(
    table: &mut RegionTable<N>,
    usable: &mut u64,
    inputs: BaseInputs,
) -> Result<Base, Error> {
    let mut size = inputs.reserved_bytes;
    if inputs.extra_bytes != 0 {
        size = up(size, BIG_PAGE).wrapping_add(inputs.extra_bytes);
    }
    size = up(size, BIG_PAGE);
    // MemoryManager+320 _nv043823rm.
    if size >= MEGABYTE {
        return Err(Error::Status(0x1a));
    }
    let chosen = table
        .regions()
        .iter()
        .rposition(|region| !region.reserved && region.protected == inputs.confidential);
    let base;
    if inputs.at_bottom {
        base = chosen.map_or(0, |index| up(table.regions[index].base, PAGE));
        size = up(size, PAGE);
    } else {
        let mut top = inputs.megabytes << 20;
        if let Some(index) = chosen {
            top = top.min(table.regions[index].limit.wrapping_add(1));
        }
        base = top.wrapping_sub(size) & !(PAGE - 1);
        size = top.wrapping_sub(base);
        if size >> 32 != 0 {
            return Err(Error::Asserted(0x4d9));
        }
    }
    if *usable < size {
        return Err(Error::Asserted(0x4e9));
    }
    *usable -= up(size, PAGE);
    if chosen.is_some() && size != 0 {
        table.insert(Region {
            base,
            limit: base.wrapping_add(size).wrapping_sub(1),
            reserved_bytes: size,
            reserved: true,
            performance: 0,
            compressed: false,
            iso: false,
            protected: inputs.confidential,
            internal_heap: true,
            lost_on_suspend: true,
        })?;
    }
    Ok(Base { base, size })
}

/// The LTC word `_nv045238rm` decodes (MemorySystem+1394, +1398, +139c).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub unit: u32,
    pub multiplier: u32,
    pub per_line: u32,
}
pub fn comptag_geometry(raw: u32) -> Result<Geometry, Error> {
    let per_line = raw & 0xffff;
    if per_line == 0 {
        return Err(Error::Asserted(0x15c));
    }
    Ok(Geometry {
        unit: 0x200 << (raw >> 24 & 0xf),
        multiplier: raw >> 28,
        per_line,
    })
}

/// A contiguous framebuffer request as its descriptor carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Request {
    pub size: u64,
    pub alignment: u64,
    /// The descriptor's page size was set to 4 KiB (MemoryManager+358
    /// `_nv044111rm`, as `_nv044460rm` does for the comptag store).
    pub small_pages: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Store {
    /// MemorySystem+13b4.
    pub lines: u32,
    pub request: Request,
}

/// `_nv043683rm`: least common multiple with its overflow assertion.
fn common_multiple(first: u64, second: u64) -> Result<u64, Error> {
    let (high, low) = if first < second {
        (second, first)
    } else {
        (first, second)
    };
    if low == 0 {
        return Ok(high);
    }
    let (mut divisor, mut rest) = (high, low);
    while rest != 0 {
        (divisor, rest) = (rest, divisor % rest);
    }
    let multiple = (low / divisor).wrapping_mul(high);
    if multiple < high || multiple % high != 0 || multiple % low != 0 {
        return Err(Error::Asserted(0x40d));
    }
    Ok(multiple)
}

/// MemorySystem+ef8 `_nv044284rm` and +f28 `_nv044460rm` on GV100: one tag
/// line per 64 KiB of usable memory up to 0x3ffff lines, per-LTC bytes
/// rounded to the unit, aligned to the common multiple of 4 KiB per LTC and
/// 128 KiB. `None` when the size is zero and no descriptor is created.
pub fn comptag_store(
    geometry: Geometry,
    ltc_count: u32,
    usable: u64,
) -> Result<Option<Store>, Error> {
    comptag_store_aligned(geometry, ltc_count, usable, 0x1000, 0x2_0000)
}

/// Alignment fields MemorySystem+13a4/+13a8, selected by its geometry HAL.
/// GP106's `_nv045238rm` supplies 0x800/0x10000; the GV100 wrapper
/// `_nv045239rm` replaces them with 0x1000/0x20000.
pub(super) fn comptag_store_aligned(
    geometry: Geometry,
    ltc_count: u32,
    usable: u64,
    per_ltc_alignment: u64,
    minimum_alignment: u64,
) -> Result<Option<Store>, Error> {
    let ltcs = ltc_count & 0x1f;
    if ltcs == 0 {
        return Err(Error::Asserted(0x3f1));
    }
    if usable == 0 {
        return Err(Error::Asserted(0x191));
    }
    let lines = usable.wrapping_add(0xffff) / 0x1_0000;
    if lines >> 32 != 0 {
        return Err(Error::Asserted(0x1a0));
    }
    let lines = (lines as u32).min(0x3_ffff);
    let bytes = (geometry
        .unit
        .wrapping_sub(1)
        .wrapping_add(geometry.per_line.wrapping_mul(lines))
        / geometry.unit)
        .wrapping_mul(geometry.multiplier.wrapping_mul(geometry.unit))
        .wrapping_mul(ltcs);
    if bytes == 0 {
        return Ok(None);
    }
    let alignment = common_multiple(per_ltc_alignment * u64::from(ltcs), minimum_alignment)?;
    let size = (u64::from(bytes).div_ceil(alignment) as u32).wrapping_mul(alignment as u32);
    if size == 0 {
        // Descriptor creation rejects a zero size.
        return Err(Error::Status(0x1f));
    }
    Ok(Some(Store {
        lines,
        request: Request {
            size: u64::from(size),
            alignment,
            small_pages: true,
        },
    }))
}

/// MemoryManager+300 `_nv043815rm` on a PF with the slow-region preference
/// clear: the bytes the internal heap region takes from the top of the
/// usable region. `attribute_bytes` is MemoryManager+308; `other_bytes` is
/// the sum of MemoryManager+318, +310, +1d8, KernelGmmu+128, the
/// fault-method buffers in framebuffer memory and the access map. Each term
/// only adds, so zeros give a lower bound.
pub fn internal_heap_bytes(
    usable: u64,
    comptag_bytes: u64,
    attribute_bytes: u32,
    other_bytes: u64,
) -> u64 {
    let mut first = comptag_bytes + u64::from(attribute_bytes) + MEGABYTE;
    let small = up((usable >> 12) * 8, PAGE);
    let big = up((usable / BIG_PAGE) * 8, PAGE);
    let mut second = small + MEGABYTE + big + other_bytes;
    if (usable >> 1) < first + second {
        first = (usable.wrapping_mul(first) >> 1) / (first + second);
        second = (usable >> 1) - first;
    }
    up(first + second, BIG_PAGE)
}

/// The three requests returned by MemoryManager+300 to `_nv043817rm`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeapReservations {
    pub fast: u64,
    pub slow: u64,
    pub iso: u64,
}

/// `_nv043817rm`: choose the highest/lowest-performance eligible regions and
/// the highest-performance ISO region. Equal performance retains the earlier
/// entry. Console/protected holes remain separate descriptors.
pub fn assign_internal_regions<const N: usize>(
    table: &mut RegionTable<N>,
    usable: u64,
    bytes: HeapReservations,
    confidential: bool,
) -> Result<(), Error> {
    if usable == 0 || table.count == 0 {
        return Ok(());
    }
    let total = bytes.fast.wrapping_add(bytes.slow).wrapping_add(bytes.iso);
    let (mut fast, mut slow, mut iso): (Option<usize>, Option<usize>, Option<usize>) =
        (None, None, None);
    for (index, region) in table.regions().iter().enumerate() {
        if region.reserved
            || (!confidential && region.protected)
            || total > region.limit.wrapping_add(1).wrapping_sub(region.base)
        {
            continue;
        }
        if fast.is_none_or(|old| table.regions[old].performance < region.performance) {
            fast = Some(index);
        }
        if slow.is_none_or(|old| table.regions[old].performance > region.performance) {
            slow = Some(index);
        }
        if region.iso && iso.is_none_or(|old| table.regions[old].performance < region.performance) {
            iso = Some(index);
        }
    }
    let (Some(fast), Some(slow), Some(iso)) = (fast, slow, iso) else {
        return Err(Error::Asserted(0x976));
    };
    // Preserve the original ISO, slow, fast accumulation order.
    for (index, bytes) in [(iso, bytes.iso), (slow, bytes.slow), (fast, bytes.fast)] {
        table.regions[index].reserved_bytes =
            table.regions[index].reserved_bytes.wrapping_add(bytes);
    }
    Ok(())
}

/// The physical-GPU, no-memory-onlining/no-heap-limit-override part of
/// `_nv044072rm`: split each assigned top range into an internal descriptor.
pub fn split_internal_regions<const N: usize>(table: &mut RegionTable<N>) -> Result<(), Error> {
    let mut index = 0;
    while index < table.count {
        let region = table.regions[index];
        let size = region.limit.wrapping_add(1).wrapping_sub(region.base);
        if !region.reserved && region.reserved_bytes != 0 && region.reserved_bytes <= size {
            let internal = table.insert(Region {
                base: region
                    .limit
                    .wrapping_add(1)
                    .wrapping_sub(region.reserved_bytes),
                internal_heap: true,
                lost_on_suspend: false,
                ..region
            })?;
            if internal != index {
                table.regions[index].reserved_bytes = 0;
            }
            index = internal;
        }
        index += 1;
    }
    Ok(())
}

/// `_nv043817rm` and `_nv044072rm` for a table with one region that is not
/// reserved: the top `bytes` of it become the internal heap region. Returns
/// its base and end.
pub fn carve_internal_region<const N: usize>(
    table: &mut RegionTable<N>,
    bytes: u64,
    confidential: bool,
) -> Result<(u64, u64), Error> {
    let mut open = table
        .regions()
        .iter()
        .enumerate()
        .filter(|(_, region)| !region.reserved);
    let (index, region) = match (open.next(), open.next()) {
        (Some((index, region)), None) => (index, *region),
        _ => return Err(Error::Regions),
    };
    let size = region.limit.wrapping_add(1).wrapping_sub(region.base);
    if (!confidential && region.protected) || bytes > size || !region.iso {
        return Err(Error::Asserted(0x976));
    }
    if bytes == 0 || region.reserved_bytes != 0 {
        return Err(Error::Regions);
    }
    let base = region.limit + 1 - bytes;
    table.regions[index].reserved_bytes = 0;
    table.insert(Region {
        base,
        reserved_bytes: bytes,
        internal_heap: true,
        lost_on_suspend: false,
        ..region
    })?;
    Ok((base, region.limit + 1))
}

/// Page size of `_nv043861rm` (2 MiB from 2 MiB up, 64 KiB from 32 KiB
/// up, else 4 KiB; KernelGmmu+6728 is set on GV100), then size and
/// alignment of MemoryManager+1c8 `_nv043790rm` without compression.
pub fn shape(request: Request) -> Result<(u64, u64), Error> {
    let page = if request.small_pages || request.size < BIG_PAGE_THRESHOLD {
        PAGE
    } else if request.size >= HUGE_PAGE {
        HUGE_PAGE
    } else {
        BIG_PAGE
    };
    let alignment = match request.alignment {
        0 => page,
        given if given > page && given % page == 0 => given,
        given if given <= page && page % given == 0 => page,
        // The descriptor path sets the forced-alignment flag.
        _ => return Err(Error::Status(0x1f)),
    };
    let size = request.size.checked_add(page - 1).ok_or(Error::NoSpace)? / page * page;
    if size == 0 {
        return Err(Error::Status(0x1f));
    }
    Ok((size, alignment))
}
/// A granted request: its address and the bytes the heap holds for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Allocation {
    pub address: u64,
    pub bytes: u64,
}

/// Free ranges the full-size model keeps.
pub const FREE_RANGES: usize = 16;

/// The free ranges of the internal heap region for contiguous requests that
/// grow down, as `_nv035538rm` serves them after `_nv043803rm` chose page
/// size, size and alignment. Not modelled, and therefore not to be assumed:
/// blacklisted (retired) pages inside the region, noncontiguous requests,
/// fixed-address requests and requests of other owners than RM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InternalHeap<const N: usize = FREE_RANGES> {
    count: usize,
    /// Ascending, disjoint, not adjacent; each is start and end.
    free: [(u64, u64); N],
}
impl<const N: usize> InternalHeap<N> {
    pub const fn empty() -> Self {
        Self {
            count: 0,
            free: [(0, 0); N],
        }
    }
    /// Initialize an unused pool in place, without moving its free-list array.
    pub fn initialize(&mut self, base: u64, end: u64) -> Result<(), Error> {
        if base >= end {
            return Err(Error::Regions);
        }
        if N == 0 {
            return Err(Error::Capacity);
        }
        self.count = 1;
        self.free[0] = (base, end);
        Ok(())
    }
    pub fn new(base: u64, end: u64) -> Result<Self, Error> {
        if base >= end {
            return Err(Error::Regions);
        }
        if N == 0 {
            return Err(Error::Capacity);
        }
        let mut free = [(0, 0); N];
        free[0] = (base, end);
        Ok(Self { count: 1, free })
    }
    pub fn free_ranges(&self) -> &[(u64, u64)] {
        &self.free[..self.count]
    }
    /// Remove caller-owned firmware/protected bytes before serving requests.
    /// This changes only the CPU free list; no hardware protection is changed.
    pub fn exclude(&mut self, base: u64, end: u64) -> Result<(), Error> {
        if base >= end {
            return Err(Error::Regions);
        }
        let mut index = 0;
        while index < self.count {
            let (low, high) = self.free[index];
            if end <= low || high <= base {
                index += 1;
                continue;
            }
            if base <= low && high <= end {
                self.close(index);
                continue;
            }
            if base <= low {
                self.free[index].0 = end;
            } else if high <= end {
                self.free[index].1 = base;
            } else {
                if self.count == N {
                    return Err(Error::Capacity);
                }
                self.open(index);
                self.free[index] = (low, base);
                self.free[index + 1] = (end, high);
                index += 1;
            }
            index += 1;
        }
        Ok(())
    }
    /// Duplicate entry `index` into the one above it. The moves go through
    /// opaque values so that no memmove call is generated.
    fn open(&mut self, index: usize) {
        let mut slot = self.count;
        while slot > index {
            self.free[slot] = core::hint::black_box(self.free[slot - 1]);
            slot -= 1;
        }
        self.count += 1;
    }
    /// Remove entry `index`.
    fn close(&mut self, index: usize) {
        let mut slot = index;
        while slot + 1 < self.count {
            self.free[slot] = core::hint::black_box(self.free[slot + 1]);
            slot += 1;
        }
        self.count -= 1;
    }
    /// The highest free range that holds the request, at the highest
    /// aligned address in it.
    pub fn allocate(&mut self, request: Request) -> Result<Allocation, Error> {
        let (size, alignment) = shape(request)?;
        for index in (0..self.count).rev() {
            let (start, end) = self.free[index];
            if end - start < size {
                continue;
            }
            let address = (end - size) / alignment * alignment;
            if address < start {
                continue;
            }
            let above = (address + size, end);
            if address == start && above.0 == above.1 {
                self.close(index);
            } else if address == start {
                self.free[index] = above;
            } else if above.0 == above.1 {
                self.free[index] = (start, address);
            } else {
                if self.count == N {
                    return Err(Error::Capacity);
                }
                self.open(index);
                self.free[index] = (start, address);
                self.free[index + 1] = above;
            }
            return Ok(Allocation {
                address,
                bytes: size,
            });
        }
        Err(Error::NoSpace)
    }
    /// Returns a range to the free list and joins it with its neighbours.
    pub fn release(&mut self, allocation: Allocation) -> Result<(), Error> {
        let (start, end) = (
            allocation.address,
            allocation
                .address
                .checked_add(allocation.bytes)
                .ok_or(Error::Foreign)?,
        );
        if start >= end {
            return Err(Error::Foreign);
        }
        let position = self.free[..self.count]
            .iter()
            .position(|range| range.0 >= end)
            .unwrap_or(self.count);
        if position > 0 && self.free[position - 1].1 > start {
            return Err(Error::Foreign);
        }
        let joins_below = position > 0 && self.free[position - 1].1 == start;
        let joins_above = position < self.count && self.free[position].0 == end;
        match (joins_below, joins_above) {
            (true, true) => {
                self.free[position - 1].1 = self.free[position].1;
                self.close(position);
            }
            (true, false) => self.free[position - 1].1 = end,
            (false, true) => self.free[position].0 = start,
            (false, false) => {
                if self.count == N {
                    return Err(Error::Capacity);
                }
                self.open(position);
                self.free[position] = (start, end);
            }
        }
        Ok(())
    }
}

/// Register values and software inputs of the first-open placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inputs {
    /// Register 0x100ce0.
    pub framebuffer_range: u32,
    /// Result of [`hidden_aperture_bytes`].
    pub hidden_bytes: u32,
    /// Register 0x17e3f4.
    pub ltc_geometry: u32,
    /// Register 0x12006c.
    pub ltc_count: u32,
    /// Registry RMBug1848110War == 1.
    pub workaround: bool,
    /// See [`internal_heap_bytes`].
    pub attribute_bytes: u32,
    pub other_heap_bytes: u64,
}

/// Everything first open places before the BAR2 pattern test ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    /// MemoryManager+820 after the region table is built.
    pub usable: u64,
    /// MemoryManager+830.
    pub megabytes: u64,
    pub ltc_count: u32,
    pub ranges: Bar2Ranges,
    pub levels: bar2_setup::LevelSizes,
    /// Offsets inside reserved memory.
    pub layout: ReservedLayout,
    pub comptag: Option<Store>,
    pub reserved_base: u64,
    pub reserved_size: u64,
    pub usable_after: u64,
    pub internal_base: u64,
    pub internal_end: u64,
    pub comptag_store: Option<u64>,
    /// OBJGMMU+408 ("MMU read") and +410 ("MMU write").
    pub mmu_read_page: u64,
    pub mmu_write_page: u64,
    /// KernelBus+acc8, allocated by `_nv039577rm`.
    pub flush_page: u64,
    /// The page of the BAR2 pattern test `_nv039656rm`.
    pub test_page: u64,
    /// Where a 0xe0000-byte request aligned to 0x20000 lands once the test
    /// released its page. The WPR image has this size and alignment; that
    /// no other request precedes it is not established here.
    pub later_wpr_sized_request: Result<u64, Error>,
    /// Offset of `DisplayInstanceMemory` from `reserved_base` (`0` or `BIG_PAGE`) when
    /// `first_open_with_display` reserved it, or `u32::MAX` on headless SKUs.
    /// Stored as `u32` (packing into `Placement`'s alignment padding) to keep `bar2_bringup`
    /// within the 1,024 B kernel-module stack frame limit.
    display_instance_offset: u32,
}
impl Placement {
    /// The heap once the test released its page: the state the requests of
    /// the later InitLocked bodies start from (`fifo_init`). The requests of
    /// `first_open` are made again on a new heap of the same region.
    pub fn heap_after_test(&self) -> Result<InternalHeap<4>, Error> {
        let mut heap = InternalHeap::<4>::new(self.internal_base, self.internal_end)?;
        if let Some(store) = self.comptag {
            heap.allocate(store.request)?;
        }
        first_open_requests(&mut heap)?;
        Ok(heap)
    }
    pub const fn bar1_instance_block(&self) -> u64 {
        self.reserved_base + self.layout.bar1_instance
    }
    pub const fn bar2_instance_block(&self) -> u64 {
        self.reserved_base + self.layout.bar2_instance
    }
    /// 64 KiB-aligned VRAM physical address of `DisplayInstanceMemory` when
    /// `first_open_with_display` reserved it (including when `Inputs::workaround`
    /// precedes the display reservation), or `None` on headless SKUs.
    pub const fn display_instance_memory(&self) -> Option<u64> {
        if self.display_instance_offset == u32::MAX {
            None
        } else {
            Some(self.reserved_base + self.display_instance_offset as u64)
        }
    }
}

/// Display-engine reservations of `_nv044065rm` and `_nv043815rm` when
/// `OBJDISP` is present and not fused off (`*(OBJDISP+0x190a) == 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DisplayReservation {
    /// `DisplayInstanceMemory+0x48` (`_nv037477rm` = `0x1_0000` on NvDisplay v03_00 / GV100).
    pub instance_bytes: u32,
    /// `OBJDISP+0x438` head count (`4` on GV100); `_nv043815rm` adds
    /// `((heads << 19) + 0x4_0000)` rounded up to 64 KiB to the ISO heap reservation.
    pub heads: u32,
}
impl DisplayReservation {
    /// GV100 NvDisplay v03_00 (`_nv037477rm` = 64 KiB instance memory, 4 display heads).
    pub const GV100: Self = Self {
        instance_bytes: 0x1_0000,
        heads: 4,
    };
}

/// `MemorySystem+0x1388` (`extra_bytes` of `_nv043997rm`) as computed by
/// `_nv044084rm` from `OBJVGA+0xc0` (`_nv060370rm` over [`VGA_WORKSPACE_BASE`]).
///
/// When bit 3 (`VALID`) is set and the register is not a PRI error word,
/// `_nv060370rm` forms `base = ((reg >> 8) as u64) << 16`, and `_nv044084rm`
/// takes `(megabytes << 20) - base`, clamping values above `0xf_ffff` to
/// `0x1_0000`.
pub const fn vga_workspace_extra_bytes(megabytes: u64, vga_base_reg: u32) -> u64 {
    if vga_base_reg >> 20 == 0xbad || vga_base_reg & 8 == 0 {
        return 0;
    }
    let vga_base = ((vga_base_reg >> 8) as u64) << 16;
    let diff = (megabytes << 20).wrapping_sub(vga_base);
    if diff > 0xf_ffff {
        BIG_PAGE
    } else {
        diff
    }
}

/// The first-open chain for a GV100 PF without a display engine, a console
/// region, confidential computing or registry overrides. With zero
/// `attribute_bytes` and `other_heap_bytes` the internal region is a lower
/// bound, and a request that does not fit it fails with [`Error::NoSpace`]
/// instead of being placed.
pub fn first_open(inputs: Inputs) -> Result<Placement, Error> {
    first_open_with_display(inputs, None, None)
}

/// First-open placement for a GV100 PF with optional active display engine
/// (`display`, e.g. Quadro GV100 / TITAN V) and optional `VGA_WORKSPACE_BASE`
/// (`0x625f04`) register word.
///
/// With `display == None` and `vga_workspace == None`, this produces the exact
/// headless Tesla V100 placement of [`first_open`]. When `display` is `Some`:
/// - `_nv044065rm` reserves `display.instance_bytes` (64 KiB aligned) before
///   the BAR1/BAR2 instance blocks and BAR2 page levels;
/// - `_nv044084rm` adds [`vga_workspace_extra_bytes`] to `init_reserved`;
/// - `_nv043815rm` adds `up((heads << 19) + 0x4_0000, 0x1_0000)` to the
///   internal heap reservation (`iso`).
pub fn first_open_with_display(
    inputs: Inputs,
    display: Option<DisplayReservation>,
    vga_workspace: Option<u32>,
) -> Result<Placement, Error> {
    // MemoryManager+340 _nv043988rm.
    let ltc_count = inputs.ltc_count & 0x1f;
    if ltc_count == 0 {
        return Err(Error::Asserted(0x3f1));
    }
    let usable = vram::usable_bytes(inputs.framebuffer_range);
    if usable == 0 {
        return Err(Error::Regions);
    }
    let megabytes = (usable + (MEGABYTE - 1)) >> 20;
    // Three regions result: usable, internal heap, reserved. The table is
    // filled in place: moving it out of a result is a block copy, which the
    // kernel object cannot call.
    let mut table = RegionTable::<4>::new();
    table.push(Region {
        limit: usable - 1,
        performance: ltc_count,
        compressed: true,
        iso: true,
        ..Region::default()
    })?;
    let geometry = comptag_geometry(inputs.ltc_geometry)?;
    // KernelBus PreInit and MemoryManager PreInit.
    let ranges = hidden_range(
        Bar2Ranges {
            visible_limit: DEFAULT_VISIBLE_LIMIT,
            hidden_base: 0,
            hidden_limit: 0,
        },
        || Ok(inputs.hidden_bytes),
    )?;
    let levels = bar2_setup::level_sizes(
        ranges.visible_limit,
        ranges.hidden_base,
        ranges.hidden_limit,
    )
    .map_err(Error::Levels)?;
    let mut prefix = if inputs.workaround { BIG_PAGE } else { 0 };
    let display_instance_offset = match display {
        Some(disp) if disp.instance_bytes != 0 => {
            let disp_off = up(prefix, BIG_PAGE);
            prefix = disp_off + u64::from(disp.instance_bytes);
            disp_off as u32
        }
        _ => u32::MAX,
    };
    let layout = pre_init_reserved_from_offset(prefix, &levels);
    let extra_bytes = match (display, vga_workspace) {
        (Some(_), Some(reg)) => vga_workspace_extra_bytes(megabytes, reg),
        _ => 0,
    };
    // MemorySystem Init sizes the store on the usable size before the
    // reserved region is taken from it.
    let comptag = comptag_store(geometry, ltc_count, usable)?;
    // MemoryManager Init.
    let mut usable_after = usable;
    let base = init_reserved(
        &mut table,
        &mut usable_after,
        BaseInputs {
            megabytes,
            reserved_bytes: layout.size,
            extra_bytes,
            at_bottom: false,
            confidential: false,
        },
    )?;
    let heap_bytes = internal_heap_bytes(
        usable_after,
        comptag.map_or(0, |store| store.request.size),
        inputs.attribute_bytes,
        inputs.other_heap_bytes,
    );
    let iso_bytes = match display {
        Some(disp) => {
            let iso = disp.heads.wrapping_mul(0x8_0000).wrapping_add(0x4_0000);
            up(u64::from(iso), BIG_PAGE)
        }
        None => 0,
    };
    let (internal_base, internal_end) =
        carve_internal_region(&mut table, heap_bytes.wrapping_add(iso_bytes), false)?;
    // At most the range below, the gap above the store and one more.
    let mut heap = InternalHeap::<4>::new(internal_base, internal_end)?;
    let comptag_store = match comptag {
        Some(store) => Some(heap.allocate(store.request)?.address),
        None => None,
    };
    let dummy = Request {
        size: DUMMY_PAGE_BYTES,
        alignment: DUMMY_PAGE_BYTES,
        small_pages: false,
    };
    let mmu_read_page = heap.allocate(dummy)?.address;
    let mmu_write_page = heap.allocate(dummy)?.address;
    let flush_page = heap
        .allocate(Request {
            size: PAGE,
            alignment: PAGE,
            small_pages: false,
        })?
        .address;
    let test = heap.allocate(Request {
        size: 0x10,
        alignment: PAGE,
        small_pages: false,
    })?;
    let mut later = heap;
    let later_wpr_sized_request = later.release(test).and_then(|()| {
        later
            .allocate(WPR_REQUEST_GV100)
            .map(|allocation| allocation.address)
    });
    Ok(Placement {
        usable,
        megabytes,
        ltc_count,
        ranges,
        levels,
        layout,
        comptag,
        reserved_base: base.base,
        reserved_size: base.size,
        usable_after,
        internal_base,
        internal_end,
        comptag_store,
        mmu_read_page,
        mmu_write_page,
        flush_page,
        test_page: test.address,
        later_wpr_sized_request,
        display_instance_offset,
    })
}

/// The requests of `first_open` after the comptag store: two dummy pages,
/// the flush page, and the test page with its release.
fn first_open_requests<const N: usize>(heap: &mut InternalHeap<N>) -> Result<(), Error> {
    let dummy = Request {
        size: DUMMY_PAGE_BYTES,
        alignment: DUMMY_PAGE_BYTES,
        small_pages: false,
    };
    heap.allocate(dummy)?;
    heap.allocate(dummy)?;
    heap.allocate(Request {
        size: PAGE,
        alignment: PAGE,
        small_pages: false,
    })?;
    let test = heap.allocate(Request {
        size: 0x10,
        alignment: PAGE,
        small_pages: false,
    })?;
    heap.release(test)
}

/// The WPR region request of a GV100 with its five clients: 0xc1000 image
/// bytes rounded to the alignment 0x20000 (`gpu::wpr_blob`,
/// reports/gpu-wpr-blob-validation.json).
pub const WPR_REQUEST_GV100: Request = Request {
    size: 0xe_0000,
    alignment: 0x2_0000,
    small_pages: false,
};
/// The same pinned GV100 firmware with no NVDEC Falcon registered.
pub const WPR_REQUEST_GV100_WITHOUT_NVDEC: Request = Request {
    size: 0xa_0000,
    ..WPR_REQUEST_GV100
};
/// Buffers of one runlist owner (KernelFifo _nv040400rm).
pub const RUNLIST_BUFFERS: usize = 2;

/// Framebuffer requests the original makes between the BAR2 test page and
/// the runlist buffers of OBJFIFO InitLocked, in order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitRequests {
    /// OBJACR InitLocked `_nv016953rm`: the primary region descriptor.
    pub wpr: Option<Request>,
    /// The same request again when OBJACR+386 is set (GV100 default).
    pub wpr_shadow: bool,
    /// The PMU InitLocked `_nv051858rm` -> `_nv052601rm` surface: its bytes,
    /// placed with 4 KiB pages. The size comes from the PMU object, which no
    /// oracle of this repository has executed.
    pub pmu_surface_bytes: Option<u64>,
    /// The channel count the channel-id manager holds (register 0x2008).
    pub channels: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitPlacement {
    pub wpr_primary: Option<u64>,
    pub wpr_shadow: Option<u64>,
    pub pmu_surface: Option<u64>,
}

/// The requests of `InitRequests` and then two buffers per entry of
/// `buffers`, in the order the runlist owners are created (the engine table
/// order of each runlist's first engine): size `2 * channels * 16` bytes,
/// alignment 0x1000 (tools/check_gpu_fifo_load_binary.py, rows B).
///
/// The PMU instance block, which the original requests between the shadow
/// and the PMU surface, is not among these requests: use [`init_locked`]
/// for the requests before the buffers and this function with no WPR and no
/// surface for the buffers. On the traced V100 the instance block takes the
/// top page of the 0x1f000-byte hole above the WPR primary, so the addresses
/// below are the same either way.
pub fn fifo_init<const N: usize>(
    heap: &mut InternalHeap<N>,
    requests: InitRequests,
    buffers: &mut [[u64; RUNLIST_BUFFERS]],
) -> Result<InitPlacement, Error> {
    let mut placed = InitPlacement {
        wpr_primary: None,
        wpr_shadow: None,
        pmu_surface: None,
    };
    if let Some(request) = requests.wpr {
        placed.wpr_primary = Some(heap.allocate(request)?.address);
        if requests.wpr_shadow {
            placed.wpr_shadow = Some(heap.allocate(request)?.address);
        }
    }
    if let Some(size) = requests.pmu_surface_bytes {
        placed.pmu_surface = Some(
            heap.allocate(Request {
                size,
                alignment: 0,
                small_pages: true,
            })?
            .address,
        );
    }
    let buffer = Request {
        size: u64::from(requests.channels) * 2 * 0x10,
        alignment: PAGE,
        small_pages: false,
    };
    for pair in buffers.iter_mut() {
        for address in pair.iter_mut() {
            *address = heap.allocate(buffer)?.address;
        }
    }
    Ok(placed)
}

/// The PMU instance block: PMU InitLocked `_nv051858rm` -> `_nv052270rm`
/// (size `_nv052299rm`, contiguous) -> `_nv052601rm` (alignment 0, 4 KiB
/// page size, tag 0xe). `_nv052272rm` binds it at the PMU start (register
/// 0x10a480); it is not released before teardown.
pub const PMU_INSTANCE_BLOCK_REQUEST: Request = Request {
    size: 0x1000,
    alignment: 0,
    small_pages: true,
};

/// A surface of `_nv052601rm`: the PMU super surface of `_nv052583rm` ->
/// `_nv052522rm` with the size of `gpu::pmu_surface_size::super_surface`.
/// The original asks for it without the contiguous flag (constructor
/// `_nv052602rm`, PMU+429 clear) and is given one range when a free range
/// holds it; a heap without such a range is outside this model, which then
/// answers [`Error::NoSpace`].
pub const fn pmu_surface_request(bytes: u64) -> Request {
    Request {
        size: bytes,
        alignment: 0,
        small_pages: true,
    }
}

/// The HS image descriptor of `_nv016741rm`: the byte count rounded up to
/// 0x100 in 32 bits, alignment 0x100, contiguous, tag 0x82.
pub const fn hs_image_request(image_bytes: u32) -> Request {
    Request {
        size: (image_bytes.wrapping_add(0xff) & 0xffff_ff00) as u64,
        alignment: 0x100,
        small_pages: false,
    }
}

/// A Falcon instance block: Falcon+98 `_nv028536rm`, 0x1000 bytes, alignment
/// 0, tag 0x7b. It is a framebuffer request because bits 23:22 of GPU+5308
/// are 3 on a GV100 (`_nv030827rm` after the property initializer
/// `_nv005825rm`).
pub const FALCON_INSTANCE_BLOCK_REQUEST: Request = Request {
    size: 0x1000,
    alignment: 0,
    small_pages: false,
};

/// Page levels of a version 2 address space that maps 4 KiB pages: the root
/// (bits 48:47), three directories and the page table.
pub const FALCON_SPACE_LEVELS: usize = 5;

/// One page level as the walker's callback `_nv013506rm` asks for it: 4 KiB
/// for every level whose entries take no more (all five here: 0x20 bytes for
/// the root, 0x1000 for the others), alignment 0x1000, 4 KiB page size, tag
/// 0xb0. Framebuffer memory is the default of the KernelGmmu constructor
/// `_nv040666rm`, which the location words of a GV100 leave in place. An
/// address space with the pool flag 0x4000 takes its levels elsewhere.
pub const PAGE_LEVEL_REQUEST: Request = Request {
    size: 0x1000,
    alignment: 0x1000,
    small_pages: true,
};

/// The requests of OBJACR InitLocked and PMU InitLocked, which follow the
/// BAR2 test page (`Placement::heap_after_test`) in this order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitLockedRequests {
    /// OBJACR InitLocked `_nv016953rm`: the primary region descriptor.
    pub wpr: Option<Request>,
    /// The same request again when OBJACR+386 is set (GV100 default).
    pub wpr_shadow: bool,
    /// [`PMU_INSTANCE_BLOCK_REQUEST`].
    pub pmu_instance_block: bool,
    /// The super surface: `gpu::pmu_surface_size::super_surface(..).bytes`.
    pub pmu_surface_bytes: Option<u64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InitLockedPlacement {
    pub wpr_primary: Option<Allocation>,
    pub wpr_shadow: Option<Allocation>,
    pub pmu_instance_block: Option<Allocation>,
    pub pmu_surface: Option<Allocation>,
}

/// Makes the requests of `requests` in the original order. A request that
/// fails leaves the earlier ones granted, as the original does.
///
/// Not among them: the surface at PMU+f08 (`_nv052623rm`), which exists only
/// under predicates of the PMU object tree and is system memory unless that
/// object says otherwise. The traced runlist buffers leave no room for it
/// in the framebuffer.
pub fn init_locked<const N: usize>(
    heap: &mut InternalHeap<N>,
    requests: InitLockedRequests,
) -> Result<InitLockedPlacement, Error> {
    let mut placed = InitLockedPlacement {
        wpr_primary: None,
        wpr_shadow: None,
        pmu_instance_block: None,
        pmu_surface: None,
    };
    if let Some(request) = requests.wpr {
        placed.wpr_primary = Some(heap.allocate(request)?);
        if requests.wpr_shadow {
            placed.wpr_shadow = Some(heap.allocate(request)?);
        }
    }
    if requests.pmu_instance_block {
        placed.pmu_instance_block = Some(heap.allocate(PMU_INSTANCE_BLOCK_REQUEST)?);
    }
    if let Some(bytes) = requests.pmu_surface_bytes {
        placed.pmu_surface = Some(heap.allocate(pmu_surface_request(bytes))?);
    }
    Ok(placed)
}

/// The framebuffer requests of the HS ACR load on SEC2, in the original
/// order: the image (`_nv016741rm`), the instance block (Falcon+98), the
/// root level when the instance block is initialized and the root pinned,
/// and the lower levels when the image is mapped at 0x1000. With a
/// copy-engine channel the original makes and releases that channel's
/// requests before the image; this is the order without one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HsLoad {
    pub image: Allocation,
    pub instance_block: Allocation,
    /// Root first, page table last.
    pub levels: [Allocation; FALCON_SPACE_LEVELS],
}
impl HsLoad {
    /// Makes the seven requests. When one fails the earlier ones are
    /// released again and the heap is as it was.
    pub fn allocate<const N: usize>(
        heap: &mut InternalHeap<N>,
        image_bytes: u32,
    ) -> Result<Self, Error> {
        let image = heap.allocate(hs_image_request(image_bytes))?;
        let instance_block = match heap.allocate(FALCON_INSTANCE_BLOCK_REQUEST) {
            Ok(granted) => granted,
            Err(error) => {
                heap.release(image)?;
                return Err(error);
            }
        };
        let mut placed = Self {
            image,
            instance_block,
            levels: [Allocation {
                address: 0,
                bytes: 0,
            }; FALCON_SPACE_LEVELS],
        };
        for level in 0..FALCON_SPACE_LEVELS {
            match heap.allocate(PAGE_LEVEL_REQUEST) {
                Ok(granted) => placed.levels[level] = granted,
                Err(error) => {
                    placed.release_first(heap, level)?;
                    return Err(error);
                }
            }
        }
        Ok(placed)
    }

    /// Returns every range to the heap.
    pub fn release<const N: usize>(self, heap: &mut InternalHeap<N>) -> Result<(), Error> {
        self.release_first(heap, FALCON_SPACE_LEVELS)
    }

    /// Releases the first `levels` levels, the instance block and the image,
    /// in the reverse order of the requests: every state of the free list
    /// on the way is one it had while they were made, so no release can run
    /// out of entries.
    fn release_first<const N: usize>(
        &self,
        heap: &mut InternalHeap<N>,
        levels: usize,
    ) -> Result<(), Error> {
        for level in (0..levels).rev() {
            heap.release(self.levels[level])?;
        }
        heap.release(self.instance_block)?;
        heap.release(self.image)
    }
}

/// Page levels of the BAR1 address space that kbusInitBar1 `_nv039462rm`
/// makes in KernelBus PostLoad: the root and the two directories above the
/// 512 MiB entries, each a [`PAGE_LEVEL_REQUEST`] (walker callback
/// `_nv013506rm`; tools/check_gpu_bar1_setup_binary.py, events `a:b0`).
pub const BAR1_LEVELS: usize = 3;

/// Makes the three requests, root first. They follow everything the Load
/// stage requested: on the traced V100 the PMU then holds 0x7fdf7e000
/// (instance block) and 0x7fdf7d000..0x7fdf78000 (its six levels), and the
/// HS load on SEC2, whose root was 0x7fdf77000, has released its requests,
/// so these are 0x7fdf77000, 0x7fdf76000 and 0x7fdf75000 (the first is
/// transcript line 165458). When one fails the earlier ones are released
/// again and the heap is as it was.
pub fn bar1_levels<const N: usize>(
    heap: &mut InternalHeap<N>,
) -> Result<[Allocation; BAR1_LEVELS], Error> {
    let mut levels = [Allocation {
        address: 0,
        bytes: 0,
    }; BAR1_LEVELS];
    for index in 0..BAR1_LEVELS {
        match heap.allocate(PAGE_LEVEL_REQUEST) {
            Ok(granted) => levels[index] = granted,
            Err(error) => {
                for level in levels[..index].iter().rev() {
                    heap.release(*level)?;
                }
                return Err(error);
            }
        }
    }
    Ok(levels)
}

/// `NV_XVE_REV_ID` (`0x88008`): PCI revision and class code word.
pub const PCI_CLASS_REGISTER: u32 = 0x8_8008;

/// Failure returned by [`verify_vga_display_class`], identifying whether the
/// MMIO read itself failed (`Io`) or returned a PRI/bus error signature
/// (`BadRegisterWord`) along with the offending register offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DisplayVerifyError {
    Io { errno: i32, register: u32 },
    BadRegisterWord(u32),
}

impl DisplayVerifyError {
    #[inline]
    pub const fn errno(self) -> i32 {
        match self {
            Self::Io { errno, .. } => errno,
            Self::BadRegisterWord(_) => -95,
        }
    }
}

/// Verified PCI class and (for VGA-class `0x030000` boards) NvDisplay fuse
/// classification captured once during `stage::pre_init` before `mc_reset` /
/// `mc_load` mutate engine state, and reused verbatim by `compute_placement`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifiedDisplayClass {
    /// Raw `NV_XVE_REV_ID` / `PCI_CLASS_REGISTER` (`0x88008`) word.
    pub pci_class: u32,
    /// `Some(true)` on a `0x030000` VGA board with `NV_FUSE_STATUS_OPT_DISPLAY`
    /// bit 0 == 0 (display unfused); `Some(false)` on a `0x030000` board with
    /// bit 0 == 1 (fused off); `None` on non-VGA boards (e.g. headless 3D
    /// controllers `0x030200`) where the display fuse is not queried.
    pub vga_display_present: Option<bool>,
}

impl VerifiedDisplayClass {
    /// Returns `true` when this board is a display-equipped VGA SKU whose
    /// `NV_FUSE_STATUS_OPT_DISPLAY` fuse is unfused (`vga_display_present == Some(true)`).
    #[inline]
    pub const fn display_present(self) -> bool {
        matches!(self.vga_display_present, Some(true))
    }

    /// Value for `mc_reset` / `mc_load`'s `gpu_1f70_190a` input: `Some(false)`
    /// keeps `PMC_ENABLE` bit 30 (`PDISP`) enabled when VGA display is unfused;
    /// `None` otherwise.
    #[inline]
    pub const fn mc_gpu_1f70_190a(self) -> Option<bool> {
        match self.vga_display_present {
            Some(true) => Some(false),
            _ => None,
        }
    }
}

/// Verifies `PCI_CLASS_REGISTER` (`0x88008`) and, for VGA-class (`0x030000`)
/// boards, `NV_FUSE_STATUS_OPT_DISPLAY` (`0x21c04`) before engine reset/load
/// mutates hardware state.
///
/// Fails closed (`Err`) on unreadable registers or PRI/bus error signatures
/// (`0xbadXXXXX` or `u32::MAX`) so an unreadable display fuse is never
/// silently treated as display-absent before `mc_reset` / `mc_load` could
/// clear `PDISP`.
pub fn verify_vga_display_class<F: FnOnce() -> Result<u32, i32>>(
    pci_class: Result<u32, i32>,
    read_display_fuse: F,
) -> Result<VerifiedDisplayClass, DisplayVerifyError> {
    let class = pci_class.map_err(|errno| DisplayVerifyError::Io {
        errno,
        register: PCI_CLASS_REGISTER,
    })?;
    if class == u32::MAX || (class >> 20) == 0xbad {
        return Err(DisplayVerifyError::BadRegisterWord(PCI_CLASS_REGISTER));
    }
    if class >> 8 != 0x03_0000 {
        return Ok(VerifiedDisplayClass {
            pci_class: class,
            vga_display_present: None,
        });
    }
    let opt_disp = read_display_fuse().map_err(|errno| DisplayVerifyError::Io {
        errno,
        register: DISPLAY_FUSE,
    })?;
    if opt_disp == u32::MAX || (opt_disp >> 20) == 0xbad {
        return Err(DisplayVerifyError::BadRegisterWord(DISPLAY_FUSE));
    }
    Ok(VerifiedDisplayClass {
        pci_class: class,
        vga_display_present: Some((opt_disp & 1) == 0),
    })
}

#[cfg(test)]
#[path = "placement_tests.rs"]
mod tests;
