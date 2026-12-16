//! KernelBus InitLocked BAR2 bring-up as a register and PRAMIN sequence.
//!
//! This is the kernel half of the original InitLocked body 039592 from the
//! default PRAMIN window to the end of the BAR2 pattern test: BAR2 GPU address
//! space 039566 (page levels and instance block through the BAR0 window),
//! commit 039325 (bind 039307, page-level mapping, flush pointer 039577) and
//! the test 039656. `tools/check_gpu_bar2_setup_binary.py` runs those original
//! instructions; the ignored tests compare every access with it and with the
//! physical transcript of a Tesla V100.
//!
//! The same body runs on GP106 (chip HAL 0x20, Pascal) with one measured
//! difference: KernelBus+1c0 binds 039578 instead of the GV100 flush-pointer
//! setup 039577, so there is no bus-flush page in the BAR2 space and every
//! "flush after a mapping" is the register flush instead of a read of that
//! page. `FlushPointer` carries that decision explicitly and
//! `tools/gp106/bar2_setup.py` produced the GP106 oracle the tests replay.
//!
//! What the original takes from other subsystems is an input here: the range
//! limits, the reserved-memory base and the two framebuffer pages come from the
//! caller. The CPU objects of the original (walker state, descriptors, the
//! mapping cache) have no counterpart; only the device-visible effects are
//! produced. The caller must hold the GPU attached and out of reset, own the
//! framebuffer ranges named by the plan, and serialize every PRAMIN user.
use super::{bar2, pramin, ramin, Aperture, Architecture, Protection, Pte, K4};
use crate::gpu::gr_golden::is_pri_error;
use crate::rmapi::status::INVALID_STATE;
use nv_rs_abi::NvStatus;

/// Status of an expired original timeout check.
pub const TIMEOUT: NvStatus = NvStatus(0x65);
/// Value of NV_PBUS_BAR2_BLOCK the bind writes is `bar2::encode_bind`.
const BAR2_BLOCK: u32 = 0x1714;
const BIND_STATUS: u32 = 0x1710;
const BAR2_BIND_BUSY: u32 = 0xc;
const WINDOW: u32 = 0x1700;
const PRAMIN: u32 = 0x70_0000;
const PRAMIN_BYTES: u64 = 0x10_0000;
const FLUSH: u32 = 0x7_0000;
const MMU_CONTROL: u32 = 0x10_0c80;
const MMU_INVALIDATE_PDB: u32 = 0x10_0cb8;
const MMU_INVALIDATE_PDB_HIGH: u32 = 0x10_0cec;
const MMU_INVALIDATE: u32 = 0x10_0cbc;
/// Trigger, all VA, hub TLB only: the BAR address-space invalidate of 040843.
const INVALIDATE_BAR: u32 = 0x8000_0005;
/// Invalid and volatile: the sparse entry the format family holds for version 2.
pub const SPARSE_PTE: u64 = 8;
const PAGE: u64 = 0x1000;
const TABLE_SPAN: u64 = 1 << 21;
/// One lowest directory covers 512 MiB; larger spaces are outside this module.
const SINGLE_DIRECTORY: u64 = 1 << 29;
const PATTERN: u32 = 0xabcd_abcd;
const TEST_WORDS: u32 = 4;
/// Level-2 cache flags the GV100 test passes: all, clean, wait for FB pull.
pub const L2_FLAGS: u32 = 0x31;
/// Offsets inside the instance block (address limit low and high).
const ADDRESS_LIMIT_LOW: u64 = 0x208;
const ADDRESS_LIMIT_HIGH: u64 = 0x20c;

/// The four original polling loops. `line` is the value each passes to its
/// timeout check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    Bind,
    Flush,
    InvalidateQueue,
    InvalidateAck,
}
impl Wait {
    pub const fn line(self) -> u32 {
        match self {
            Self::Bind => 0x15d8,
            Self::Flush => 0x2a3,
            Self::InvalidateQueue => 0xb2,
            Self::InvalidateAck => 0xdd,
        }
    }
}

/// Device access of the bring-up. BAR0 offsets are register offsets; PRAMIN is
/// 0x700000..0x7fffff. BAR2 offsets are relative to the 16 MiB RM aperture the
/// caller mapped before `commit` (the original maps `rm_aperture_limit + 1`
/// bytes write-combined in 039563).
pub trait Io {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus>;
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus>;
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus>;
    /// The original copies page-table entries bytewise; a 32-bit store of the
    /// same bytes is used here.
    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus>;
    /// Flush the CPU write-combine buffer (original 049631).
    fn write_combine_flush(&mut self);
    /// Start the default GPU timeout of one loop. `Flush` also resets the
    /// thread timeout first; `InvalidateQueue` covers the acknowledge loop too
    /// and is started with the flags 0x105 of 040843.
    fn timeout_start(&mut self, wait: Wait);
    /// The original timeout check: OK while time remains, `TIMEOUT` once expired.
    fn timeout_check(&mut self, wait: Wait) -> NvStatus;
    /// Level-2 cache invalidate and evict of the memory system (041683). The
    /// test calls it three times; it is a service of another engine.
    fn l2_invalidate_evict(&mut self, flags: u32) -> Result<(), NvStatus>;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// PRAMIN readback of the first pattern word.
    PraminStore,
    /// The same word after the level-2 cache service.
    PraminAfterEvict,
    /// A word written through BAR2 read through PRAMIN.
    Bar2ToPramin(u32),
    /// A word written through PRAMIN read through BAR2.
    PraminToBar2(u32),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The inputs describe a layout this module does not implement.
    Unsupported,
    /// The inputs contradict each other.
    Layout,
    /// An address is outside the encodable range.
    Address,
    Register(NvStatus),
    Window(pramin::Error),
    /// A bind or flush loop saw its timeout expire.
    Timeout(Wait),
    /// An invalidate loop got a nonzero status from its timeout check.
    Wait(Wait, NvStatus),
    /// The pattern test failed; the test mapping was removed again.
    Verify(Check),
    /// The level-2 cache service failed; the test mapping was removed again.
    Cache(NvStatus),
}
/// The status the BAR1/BAR2 users of this module return for `error`: the
/// status a register, wait or cache step carried, [`TIMEOUT`] for an expired
/// loop, and an invalid argument for everything else.
pub fn status(error: Error) -> NvStatus {
    match error {
        Error::Register(status) | Error::Wait(_, status) | Error::Cache(status) => status,
        Error::Timeout(_) => TIMEOUT,
        _ => NvStatus::INVALID_ARGUMENT,
    }
}

/// Byte offset of the entry of `va` in page level `level`: 0 the root with
/// four entries, 1 and 2 the directories of 8-byte entries, 3 the dual
/// directory of 16-byte entries, 4 a page table.
pub fn entry_offset(level: usize, va: u64) -> u32 {
    (match level {
        0 => (va >> 47 & 3) * 8,
        1 => (va >> 38 & 0x1ff) * 8,
        2 => (va >> 29 & 0x1ff) * 8,
        3 => (va >> 21 & 0xff) * 16,
        _ => (va >> 12 & 0x1ff) * 8,
    }) as u32
}

impl From<pramin::Error> for Error {
    fn from(error: pramin::Error) -> Self {
        Self::Window(error)
    }
}

/// What the original reads from its engine objects before BAR2 setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inputs {
    /// KernelBus cpuVisibleLimit; the visible range starts at 0. 32 MiB - 1
    /// unless the BAR2 aperture size registry override of the public source is set.
    pub visible_limit: u64,
    /// KernelBus cpuInvisibleBase and cpuInvisibleLimit, computed by 039317
    /// from the fault-buffer and FIFO demand (`bar2::HiddenDemand`).
    pub hidden_base: u64,
    pub hidden_limit: u64,
    /// KernelBus rmApertureLimit: 16 MiB - 1 unless overridden.
    pub rm_aperture_limit: u64,
    /// MemoryManager rsvdMemoryBase (043997): start of the RM reserved region
    /// near the top of the framebuffer.
    pub reserved_base: u64,
    /// Window base 039592 selects first: framebuffer size minus 1 MiB on the
    /// path taken with the fixture and on the traced V100.
    pub default_window: u64,
    /// Framebuffer page 039577 allocates for flush reads through BAR2.
    pub flush_page: u64,
    /// Framebuffer page 039656 allocates for the pattern test.
    pub verify_page: u64,
}
impl Inputs {
    /// Ranges from the existing board plan; the remaining values are still inputs.
    pub fn from_board(
        board: &bar2::BoardPlan,
        rm_aperture_limit: u64,
        reserved_base: u64,
        default_window: u64,
        flush_page: u64,
        verify_page: u64,
    ) -> Result<Self, Error> {
        let visible = board.visible().ok_or(Error::Unsupported)?;
        if visible.start() != 0 || board.format().big_page_size() != 65536 {
            return Err(Error::Unsupported);
        }
        Ok(Self {
            visible_limit: visible.end_exclusive() - 1,
            hidden_base: board.hidden().start(),
            hidden_limit: board.hidden().end_exclusive() - 1,
            rm_aperture_limit,
            reserved_base,
            default_window,
            flush_page,
            verify_page,
        })
    }
}

/// Derived layout. Field meanings follow the original KernelBus members.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    inputs: Inputs,
    va_limit: u64,
    directory_offset: u64,
    table_offset: u64,
    reserved_end_offset: u64,
    directory_count: u32,
    table_count: u32,
    table_bytes: u64,
    level_pages: u64,
    flush_pointer: FlushPointer,
}

fn directory_bytes(base: u64, limit: u64, shift: u8, entry: u64) -> u64 {
    let per = 1u64 << shift;
    let entries = (limit - (base & !(per - 1))).div_ceil(per);
    (entries * entry).next_multiple_of(PAGE)
}

/// Sizes of the BAR2 page levels: 039455 (VA limit), 039445 (directory
/// bytes, KernelBus+158) and 039447 (table bytes, KernelBus+150).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelSizes {
    pub va_limit: u64,
    /// Sum of the four directory levels, each rounded to pages.
    pub directory_bytes: u64,
    pub table_count: u64,
    /// Bytes of one table.
    pub table_bytes: u64,
    /// Bytes of all tables.
    pub tables_bytes: u64,
}

pub fn level_sizes(
    visible_limit: u64,
    hidden_base: u64,
    hidden_limit: u64,
) -> Result<LevelSizes, Error> {
    let page_aligned = |value: u64| value & (PAGE - 1) == 0;
    let visible_end = visible_limit.checked_add(1).ok_or(Error::Layout)?;
    let hidden_end = hidden_limit.checked_add(1).ok_or(Error::Layout)?;
    if visible_limit == 0 || !page_aligned(visible_end) {
        return Err(Error::Layout);
    }
    let hidden = hidden_limit != 0;
    if hidden
        && (!page_aligned(hidden_base)
            || !page_aligned(hidden_end)
            || hidden_limit <= hidden_base
            || hidden_base <= visible_limit)
    {
        return Err(Error::Layout);
    }
    let va_limit = if hidden { hidden_limit } else { visible_limit };
    if va_limit >= SINGLE_DIRECTORY {
        return Err(Error::Unsupported);
    }
    let contiguous = !hidden || visible_end == hidden_base;
    let mut directories = 0;
    for (shift, entry) in [(47u8, 8u64), (38, 8), (29, 8), (21, 16)] {
        let per = 1u64 << shift;
        directories += if contiguous || visible_limit & !(per - 1) == hidden_base & !(per - 1) {
            directory_bytes(0, va_limit, shift, entry)
        } else {
            directory_bytes(hidden_base, hidden_limit, shift, entry)
                + directory_bytes(0, visible_limit, shift, entry)
        };
    }
    let span = visible_end + if hidden { hidden_end - hidden_base } else { 0 };
    let table_count = span.div_ceil(TABLE_SPAN);
    let (table_bytes, tables_bytes) = if span < TABLE_SPAN {
        let bytes = span.div_ceil(PAGE) * 8;
        (bytes, bytes)
    } else {
        (PAGE, table_count * PAGE)
    };
    Ok(LevelSizes {
        va_limit,
        directory_bytes: directories,
        table_count,
        table_bytes,
        tables_bytes,
    })
}

/// Whether the chip's KernelBus binds a bus-flush pointer at `KernelBus+1c0`.
///
/// GV100 binds 039577 (`kbusSetupCpuPointerForBusFlush_GV100`): it allocates a
/// 4 KiB uncached framebuffer page and maps it into the BAR2 space, and every
/// later flush verifies through that page. GP106 binds 039578, which is
/// `return 0`: the BAR2 space has no flush page, nothing is mapped below the
/// page levels and the flushes are the register ones only. Measured by running
/// both original binders under `tools/gp106/bar2_setup.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlushPointer {
    Present,
    Absent,
}
impl FlushPointer {
    pub const fn present(self) -> bool {
        matches!(self, Self::Present)
    }
}

impl Plan {
    /// Layout arithmetic of 039455 (VA limit), 039445 (directories), 039447
    /// (tables) and 044075 (placement behind the two instance blocks that
    /// 044065 puts at offsets 0 and 0x1000 of reserved memory).
    pub fn new(inputs: Inputs) -> Result<Self, Error> {
        Self::build(inputs, FlushPointer::Present)
    }
    /// The same layout for a chip whose bus-flush pointer binding is `pointer`.
    /// Only `FlushPointer::present` decides whether `Inputs::flush_page` is
    /// used, so the GV100 plan is unchanged by construction.
    pub fn build(inputs: Inputs, pointer: FlushPointer) -> Result<Self, Error> {
        let i = inputs;
        let page_aligned = |value: u64| value & (PAGE - 1) == 0;
        let rm_end = i.rm_aperture_limit.checked_add(1).ok_or(Error::Layout)?;
        if !page_aligned(rm_end)
            || !page_aligned(i.reserved_base)
            || (pointer.present() && !page_aligned(i.flush_page))
            || !page_aligned(i.verify_page)
            || i.default_window & 0xffff != 0
        {
            return Err(Error::Layout);
        }
        if i.rm_aperture_limit > i.visible_limit {
            return Err(Error::Layout);
        }
        let levels = level_sizes(i.visible_limit, i.hidden_base, i.hidden_limit)?;
        let (va_limit, directories, table_count, table_bytes, tables) = (
            levels.va_limit,
            levels.directory_bytes,
            levels.table_count,
            levels.table_bytes,
            levels.tables_bytes,
        );
        let directory_offset = 0x2000;
        let table_offset = (directory_offset + directories).next_multiple_of(PAGE);
        let reserved_end_offset = (table_offset + tables).next_multiple_of(PAGE);
        let plan = Self {
            inputs,
            va_limit,
            directory_offset,
            table_offset,
            reserved_end_offset,
            directory_count: (directories / PAGE) as u32,
            table_count: table_count as u32,
            table_bytes,
            level_pages: (directories + tables).div_ceil(PAGE),
            flush_pointer: pointer,
        };
        let last = plan.table_index(va_limit >> 21).ok_or(Error::Layout)?;
        let used = last.max(
            plan.table_index(i.visible_limit >> 21)
                .ok_or(Error::Layout)?,
        ) + 1;
        if used > table_count {
            return Err(Error::Unsupported);
        }
        let end = i
            .reserved_base
            .checked_add(reserved_end_offset)
            .ok_or(Error::Address)?;
        if end > 1 << 37
            || (pointer.present() && i.flush_page >= 1 << 37)
            || i.verify_page >= 1 << 37
        {
            return Err(Error::Address);
        }
        // Persistent mappings grow down from the page below the last one of the
        // RM aperture; the test page is the first one from the bottom. A chip
        // without a bus-flush pointer maps only the test page, so it needs one
        // page fewer below the page levels.
        let top = i.rm_aperture_limit + 1 - PAGE;
        let below = if pointer.present() { 2 * PAGE } else { PAGE };
        if plan.level_pages * PAGE + below > top {
            return Err(Error::Layout);
        }
        let overlaps = |page: u64| page + PAGE > i.reserved_base && page < end;
        if overlaps(i.verify_page)
            || (pointer.present() && (overlaps(i.flush_page) || i.flush_page == i.verify_page))
        {
            return Err(Error::Layout);
        }
        Ok(plan)
    }
    pub const fn inputs(&self) -> Inputs {
        self.inputs
    }
    /// Whether this plan maps a bus-flush page below the page levels.
    pub const fn flush_pointer(&self) -> FlushPointer {
        self.flush_pointer
    }
    pub const fn va_limit(&self) -> u64 {
        self.va_limit
    }
    /// BAR1 instance block slot; not written by this module.
    pub const fn bar1_instance_block(&self) -> u64 {
        self.inputs.reserved_base
    }
    pub const fn instance_block(&self) -> u64 {
        self.inputs.reserved_base + PAGE
    }
    pub const fn directory_offset(&self) -> u64 {
        self.directory_offset
    }
    pub const fn table_offset(&self) -> u64 {
        self.table_offset
    }
    pub const fn reserved_end_offset(&self) -> u64 {
        self.reserved_end_offset
    }
    /// Root directory; the next three pages hold the lower directories.
    pub const fn page_directory(&self) -> u64 {
        self.inputs.reserved_base + self.directory_offset
    }
    pub const fn page_tables(&self) -> u64 {
        self.inputs.reserved_base + self.table_offset
    }
    pub const fn directory_count(&self) -> u32 {
        self.directory_count
    }
    pub const fn table_count(&self) -> u32 {
        self.table_count
    }
    /// Pages of the page-level mapping (directories and tables).
    pub const fn level_pages(&self) -> u64 {
        self.level_pages
    }
    /// BAR2 offset where the page levels are mapped.
    pub const fn page_levels_va(&self) -> u64 {
        self.inputs.rm_aperture_limit + 1 - PAGE - self.level_pages * PAGE
    }
    /// BAR2 offset reserved for the bus-flush page when `FlushPointer::Present`.
    /// Callers supporting chips without a flush pointer should use `flush_pointer_va`.
    pub const fn flush_va(&self) -> u64 {
        self.page_levels_va() - PAGE
    }
    /// BAR2 offset of the bus-flush page, or `None` when `FlushPointer::Absent`.
    pub const fn flush_pointer_va(&self) -> Option<u64> {
        if self.flush_pointer.present() {
            Some(self.flush_va())
        } else {
            None
        }
    }
    pub const fn verify_va(&self) -> u64 {
        0
    }
    /// BAR2 bytes the caller must map before `commit`.
    pub const fn bar2_mapping_bytes(&self) -> u64 {
        self.inputs.rm_aperture_limit + 1
    }
    fn hidden(&self) -> Option<(u64, u64)> {
        (self.inputs.hidden_limit != 0)
            .then_some((self.inputs.hidden_base, self.inputs.hidden_limit))
    }
    /// Allocation order of the walker: the visible range first, then the tables
    /// the hidden range adds.
    fn table_index(&self, slot: u64) -> Option<u64> {
        let visible_last = self.inputs.visible_limit >> 21;
        if slot <= visible_last {
            return Some(slot);
        }
        let (base, limit) = self.hidden()?;
        let first = base >> 21;
        if slot < first || slot > limit >> 21 {
            return None;
        }
        let shared = (visible_last + 1).saturating_sub(first);
        Some(visible_last + 1 + (slot - first) - shared)
    }
    fn table(&self, slot: u64) -> Option<u64> {
        Some(self.page_tables() + self.table_index(slot)? * self.table_bytes)
    }
    fn entry(&self, va: u64) -> Result<u64, Error> {
        Ok(self.table(va >> 21).ok_or(Error::Layout)? + super::leaf_entry_offset(va))
    }
    /// BAR2 offset of a page-level word once the levels are mapped.
    fn level_offset(&self, address: u64) -> u32 {
        (self.page_levels_va() + (address - self.page_directory())) as u32
    }
}

struct Bar0<'a, I>(&'a mut I);
impl<I: Io> pramin::Registers for Bar0<'_, I> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.0.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.write32(offset, value)
    }
}

fn directory_entry(table: u64) -> u64 {
    // Video aperture, not volatile (012117).
    ((table >> 12) << 8) | 2
}
fn mapped_entry(page: u64) -> Result<u64, Error> {
    super::encode_pte(
        Architecture::Volta,
        Pte {
            address: page,
            aperture: Aperture::Video,
            protection: Protection::ReadWriteAtomic,
            cached: true,
            access_counters_disabled: false,
        },
        K4,
    )
    .map_err(|_| Error::Address)
}

/// The accessor 039504: a word inside the current 1 MiB window is accessed in
/// place, anything else moves the window to the word's 64 KiB base first. The
/// bootstrap never moves it back.
fn pramin_offset<I: Io>(
    io: &mut I,
    window: &mut pramin::Window,
    address: u64,
) -> Result<u32, Error> {
    let mut base = window.base(&mut Bar0(io))?;
    if address < base || address - base + 4 > PRAMIN_BYTES {
        base = address & !0xffff;
        window.set_base(&mut Bar0(io), base)?;
    }
    Ok(PRAMIN + (address - base) as u32)
}
fn pramin_write<I: Io>(
    io: &mut I,
    window: &mut pramin::Window,
    address: u64,
    value: u32,
) -> Result<(), Error> {
    let offset = pramin_offset(io, window, address)?;
    io.write32(offset, value).map_err(Error::Register)
}
fn pramin_write64<I: Io>(
    io: &mut I,
    window: &mut pramin::Window,
    address: u64,
    value: u64,
) -> Result<(), Error> {
    pramin_write(io, window, address, value as u32)?;
    pramin_write(io, window, address + 4, (value >> 32) as u32)
}

/// 039592 start: select the default window (039556 through KernelBus+3e0).
pub fn set_default_window<I: Io>(
    io: &mut I,
    window: &mut pramin::Window,
    plan: &Plan,
) -> Result<(), Error> {
    Ok(window.set_base(&mut Bar0(io), plan.inputs.default_window)?)
}

/// 039566: build the BAR2 page levels and the instance block through PRAMIN.
/// Root directory page cleared, instance block (address limit, then page
/// directory base high and low), the directory chain, and one sparse entry per
/// 4 KiB of the visible and then of the hidden range.
pub fn setup_gpu_va_space<I: Io>(
    io: &mut I,
    window: &mut pramin::Window,
    plan: &Plan,
) -> Result<(), Error> {
    let root = plan.page_directory();
    let original = window.base(&mut Bar0(io))?;
    window.set_base(&mut Bar0(io), root & !0xffff)?;
    for index in 0..512 {
        pramin_write64(io, window, root + index * 8, 0)?;
    }
    let pdb = ramin::encode_pdb(
        Some(ramin::RootDescriptor {
            dma_address: root,
            aperture: ramin::Aperture::Video,
            volatile: false,
        }),
        ramin::Target::Base,
        false,
        ramin::BaseFeatures {
            version2: true,
            big_page_64k: true,
        },
    )
    .map_err(|_| Error::Address)?;
    let block = plan.instance_block();
    pramin_write(
        io,
        window,
        block + ADDRESS_LIMIT_LOW,
        plan.va_limit as u32 | 0xfff,
    )?;
    pramin_write(
        io,
        window,
        block + ADDRESS_LIMIT_HIGH,
        (plan.va_limit >> 32) as u32,
    )?;
    pramin_write(
        io,
        window,
        block + u64::from(pdb.high.offset),
        pdb.high.value,
    )?;
    pramin_write(io, window, block + u64::from(pdb.low.offset), pdb.low.value)?;
    for level in 0..3 {
        let directory = root + level * PAGE;
        pramin_write64(io, window, directory, directory_entry(directory + PAGE))?;
    }
    let lowest = root + 3 * PAGE;
    let visible = (0, plan.inputs.visible_limit);
    let mut reserved_through = None;
    for (base, limit) in [Some(visible), plan.hidden()].into_iter().flatten() {
        for slot in base >> 21..=limit >> 21 {
            if reserved_through.is_some_and(|last| slot <= last) {
                continue;
            }
            let table = plan.table(slot).ok_or(Error::Layout)?;
            pramin_write64(io, window, lowest + slot * 16, 0)?;
            pramin_write64(io, window, lowest + slot * 16 + 8, directory_entry(table))?;
        }
        reserved_through = Some(limit >> 21);
        let mut va = base;
        while va <= limit {
            pramin_write64(io, window, plan.entry(va)?, SPARSE_PTE)?;
            va += PAGE;
        }
    }
    Ok(window.set_base(&mut Bar0(io), original)?)
}

fn bind<I: Io>(io: &mut I, plan: &Plan) -> Result<(), Error> {
    let value = bar2::encode_bind(
        bar2::BindMode::Virtual,
        Some(bar2::InstanceLocation {
            address: plan.instance_block(),
            aperture: ramin::Aperture::Video,
        }),
    )
    .map_err(|_| Error::Address)?;
    io.write32(BAR2_BLOCK, value).map_err(Error::Register)?;
    wait_for_bind(io, false)
}

fn wait_for_bind<I: Io>(io: &mut I, checked: bool) -> Result<(), Error> {
    io.write_combine_flush();
    io.timeout_start(Wait::Bind);
    let mut last = NvStatus::OK;
    loop {
        let word = read_bind_register(io, BIND_STATUS, checked)?;
        if word & BAR2_BIND_BUSY == 0 {
            return Ok(());
        }
        if last == TIMEOUT {
            return Err(Error::Timeout(Wait::Bind));
        }
        last = io.timeout_check(Wait::Bind);
    }
}

/// 018613 through 039553: flush register write and poll.
fn flush_register<I: Io>(io: &mut I) -> Result<(), Error> {
    io.timeout_start(Wait::Flush);
    io.write32(FLUSH, 1).map_err(Error::Register)?;
    let mut last = NvStatus::OK;
    while io.read32(FLUSH).map_err(Error::Register)? & 3 != 0 {
        if last == TIMEOUT {
            return Err(Error::Timeout(Wait::Flush));
        }
        last = io.timeout_check(Wait::Flush);
    }
    Ok(())
}

/// 040843 for the BAR2 address space: wait for queue space (040639), page
/// directory base (040941), trigger and wait for the acknowledge (040663).
fn invalidate<I: Io>(io: &mut I, plan: &Plan) -> Result<(), Error> {
    invalidate_space(io, plan.page_directory(), INVALIDATE_BAR)
}

/// The invalidate of 040843 for the address space whose root directory is at
/// `root`, with the caller's command word (0x80000005 for the BAR space).
pub fn invalidate_space<I: Io>(io: &mut I, root: u64, command: u32) -> Result<(), Error> {
    io.timeout_start(Wait::InvalidateQueue);
    while io.read32(MMU_CONTROL).map_err(Error::Register)? & 0xff_0000 == 0 {
        let status = io.timeout_check(Wait::InvalidateQueue);
        if status != NvStatus::OK {
            return Err(Error::Wait(Wait::InvalidateQueue, status));
        }
    }
    io.write32(MMU_INVALIDATE_PDB, ((root >> 12) as u32) << 4)
        .map_err(Error::Register)?;
    io.write32(MMU_INVALIDATE_PDB_HIGH, (root >> 40) as u32 & 0xf_ffff)
        .map_err(Error::Register)?;
    io.write32(MMU_INVALIDATE, command)
        .map_err(Error::Register)?;
    while io.read32(MMU_CONTROL).map_err(Error::Register)? & 0x8000 == 0 {
        let status = io.timeout_check(Wait::InvalidateAck);
        if status != NvStatus::OK {
            return Err(Error::Wait(Wait::InvalidateAck, status));
        }
    }
    Ok(())
}

fn bar2_write64<I: Io>(io: &mut I, offset: u32, value: u64) -> Result<(), Error> {
    io.bar2_write32(offset, value as u32)
        .map_err(Error::Register)?;
    io.bar2_write32(offset + 4, (value >> 32) as u32)
        .map_err(Error::Register)
}

/// 039638 while the page levels are not mapped yet: the entries of the
/// page-level mapping itself go through PRAMIN, one group per page table with
/// a readback of the group's last entry (013924).
fn map_page_levels<I: Io>(
    io: &mut I,
    window: &mut pramin::Window,
    plan: &Plan,
) -> Result<(), Error> {
    let root = plan.page_directory();
    let original = window.base(&mut Bar0(io))?;
    window.set_base(&mut Bar0(io), root & !0xffff)?;
    let first = plan.page_levels_va();
    let mut page = 0;
    while page < plan.level_pages {
        let slot = (first + page * PAGE) >> 21;
        let mut last = 0;
        while page < plan.level_pages && (first + page * PAGE) >> 21 == slot {
            last = plan.entry(first + page * PAGE)?;
            pramin_write64(io, window, last, mapped_entry(root + page * PAGE)?)?;
            page += 1;
        }
        for word in 0..2 {
            let offset = pramin_offset(io, window, last + word * 4)?;
            io.read32(offset).map_err(Error::Register)?;
        }
    }
    window.set_base(&mut Bar0(io), original)?;
    io.write_combine_flush();
    flush_register(io)?;
    invalidate(io, plan)
}

/// 039325: bind the instance block (039307), map the page levels into the top
/// of the RM aperture, then map the flush page below them (039577). From here
/// on page-table entries are written through BAR2.
///
/// A chip that binds no bus-flush pointer at `KernelBus+1c0` (GP106, 039578
/// `return 0`) stops after the page levels: the flush page, its entry write,
/// the write-combine flush and the extra invalidate that 039577 implies do not
/// happen at all. `flush_read` then falls back to the register flush, which is
/// what the original does on that chip instead of the BAR2 read.
pub fn commit<I: Io>(io: &mut I, window: &mut pramin::Window, plan: &Plan) -> Result<(), Error> {
    bind(io, plan)?;
    map_page_levels(io, window, plan)?;
    let Some(flush_va) = plan.flush_pointer_va() else {
        return Ok(());
    };
    let entry = plan.level_offset(plan.entry(flush_va)?);
    bar2_write64(io, entry, mapped_entry(plan.inputs.flush_page)?)?;
    io.write_combine_flush();
    flush_register(io)?;
    invalidate(io, plan)
}

/// The flush the original uses after a mapping (`KernelBus+390`: GV100 039387,
/// GP106 039386): one read of the flush page through BAR2 when the chip has a
/// bus-flush pointer, and the register flush (write 0x70000 = 1, poll) when it
/// has none. Both were executed: the GV100 traces read 0x3f7000 through BAR2,
/// the GP106 traces run `tr ts:0 w:70000:1 r:70000:0` at every one of those
/// three points.
fn flush_read<I: Io>(io: &mut I, plan: &Plan) -> Result<(), Error> {
    let Some(flush_va) = plan.flush_pointer_va() else {
        return flush_register(io);
    };
    io.bar2_read32(flush_va as u32)
        .map(|_| ())
        .map_err(Error::Register)
}

struct WindowSave {
    base: u64,
    target: u32,
}
/// The test addresses the window register directly and leaves the cached base
/// of 039556 untouched.
fn test_window<I: Io>(
    io: &mut I,
    window: &mut pramin::Window,
    page: u64,
) -> Result<WindowSave, Error> {
    let base = window.base(&mut Bar0(io))?;
    let target = io.read32(WINDOW).map_err(Error::Register)? >> 24 & 3;
    set_window_fields(io, page, 0)?;
    Ok(WindowSave { base, target })
}
fn set_window_fields<I: Io>(io: &mut I, base: u64, target: u32) -> Result<(), Error> {
    let value = io.read32(WINDOW).map_err(Error::Register)?;
    io.write32(
        WINDOW,
        value & 0xff00_0000 | (base >> 16) as u32 & 0xff_ffff,
    )
    .map_err(Error::Register)?;
    let value = io.read32(WINDOW).map_err(Error::Register)?;
    io.write32(WINDOW, value & 0xfcff_ffff | target << 24)
        .map_err(Error::Register)
}

fn pattern_test<I: Io>(io: &mut I, window: &mut pramin::Window, plan: &Plan) -> Result<(), Error> {
    let page = plan.inputs.verify_page;
    let word = PRAMIN + (page & 0xffff) as u32;
    let save = test_window(io, window, page)?;
    let saved = io.read32(word).map_err(Error::Register)?;
    io.write32(word, PATTERN).map_err(Error::Register)?;
    if io.read32(word).map_err(Error::Register)? != PATTERN {
        return Err(Error::Verify(Check::PraminStore));
    }
    io.l2_invalidate_evict(L2_FLAGS).map_err(Error::Cache)?;
    if io.read32(word).map_err(Error::Register)? != PATTERN {
        return Err(Error::Verify(Check::PraminAfterEvict));
    }
    io.write32(word, saved).map_err(Error::Register)?;
    set_window_fields(io, save.base, save.target)?;
    let va = plan.verify_va() as u32;
    for index in 0..TEST_WORDS {
        io.bar2_write32(va + index * 4, PATTERN)
            .map_err(Error::Register)?;
    }
    io.write_combine_flush();
    io.l2_invalidate_evict(L2_FLAGS).map_err(Error::Cache)?;
    let save = test_window(io, window, page)?;
    for index in 0..TEST_WORDS {
        if io.read32(word + index * 4).map_err(Error::Register)? != PATTERN {
            return Err(Error::Verify(Check::Bar2ToPramin(index)));
        }
        io.write32(word + index * 4, PATTERN + 0x10)
            .map_err(Error::Register)?;
    }
    set_window_fields(io, save.base, save.target)?;
    flush_read(io, plan)?;
    io.l2_invalidate_evict(L2_FLAGS).map_err(Error::Cache)?;
    for index in 0..TEST_WORDS {
        if io.bar2_read32(va + index * 4).map_err(Error::Register)? != PATTERN + 0x10 {
            return Err(Error::Verify(Check::PraminToBar2(index)));
        }
    }
    Ok(())
}

/// 039656: map the test page at BAR2 offset 0, check that a word stored
/// through PRAMIN reads back, that four words stored through BAR2 are seen
/// through PRAMIN, and that four words stored through PRAMIN are seen through
/// BAR2; then make the entry sparse again. As in the original, a failed
/// comparison leaves the PRAMIN window register at the test page while the
/// cached base still names the previous one; only `teardown` repairs that.
pub fn verify<I: Io>(io: &mut I, window: &mut pramin::Window, plan: &Plan) -> Result<(), Error> {
    let entry = plan.level_offset(plan.entry(plan.verify_va())?);
    bar2_write64(io, entry, mapped_entry(plan.inputs.verify_page)?)?;
    io.write_combine_flush();
    flush_read(io, plan)?;
    invalidate(io, plan)?;
    let outcome = pattern_test(io, window, plan);
    if matches!(outcome, Err(Error::Register(_) | Error::Window(_))) {
        return outcome;
    }
    // Unmapping only flushes; the entry is rewritten when the cached mapping
    // is released with its descriptor.
    io.write_combine_flush();
    flush_read(io, plan)?;
    bar2_write64(io, entry, SPARSE_PTE)?;
    io.write_combine_flush();
    flush_read(io, plan)?;
    invalidate(io, plan)?;
    outcome
}

/// What a later mapping through the bound BAR2 space needs from this module:
/// the BAR2 offset of the entry of `va`, the entry of a framebuffer page, a
/// directory entry, the two flushes and the BAR-space invalidate.
impl Plan {
    pub fn entry_offset(&self, va: u64) -> Result<u32, Error> {
        Ok(self.level_offset(self.entry(va)?))
    }
    /// VRAM physical address of the leaf PTE for `va`, usable via PRAMIN even after BAR2 CPU unmap.
    pub fn entry_vram_phys(&self, va: u64) -> Result<u64, Error> {
        self.entry(va)
    }
}
pub fn page_entry(page: u64) -> Result<u64, Error> {
    mapped_entry(page)
}
pub const fn directory_pointer(table: u64) -> u64 {
    ((table >> 12) << 8) | 2
}
pub fn flush_bus<I: Io>(io: &mut I) -> Result<(), Error> {
    flush_register(io)
}
pub fn flush_page_read<I: Io>(io: &mut I, plan: &Plan) -> Result<(), Error> {
    flush_read(io, plan)
}
pub fn invalidate_bar<I: Io>(io: &mut I, plan: &Plan) -> Result<(), Error> {
    invalidate(io, plan)
}

/// The BAR2 part of the InitLocked body 039592 in its original order.
pub fn init_locked<I: Io>(
    io: &mut I,
    window: &mut pramin::Window,
    plan: &Plan,
) -> Result<(), Error> {
    set_default_window(io, window, plan)?;
    setup_gpu_va_space(io, window, plan)?;
    commit(io, window, plan)?;
    verify(io, window, plan)
}

/// Return BAR2 to physical mode: the register tail of 039604 (read the block
/// register, clear the mode bit, read it again), then the default window as the
/// public StateDestroy does. The cached window base is dropped first, because
/// a failed pattern test leaves the register at the test page while the cache
/// still names the default. The framebuffer words written by the setup are
/// left as they are; the original rewrites all of them on its next setup.
pub fn teardown<I: Io>(io: &mut I, window: &mut pramin::Window, plan: &Plan) -> Result<(), Error> {
    unbind(io)?;
    *window = pramin::Window::new();
    set_default_window(io, window, plan)
}

/// The register tail of 039604 alone.
pub fn unbind<I: Io>(io: &mut I) -> Result<(), Error> {
    unbind_readback(io, false).map(|_| ())
}

pub fn unbind_checked<I: Io>(io: &mut I) -> Result<(), Error> {
    if unbind_readback(io, true)? & 0x8000_0000 != 0 {
        return Err(Error::Register(NvStatus::STATE_IN_USE));
    }
    wait_for_bind(io, true)
}

fn unbind_readback<I: Io>(io: &mut I, checked: bool) -> Result<u32, Error> {
    let value = read_bind_register(io, BAR2_BLOCK, checked)?;
    io.write32(BAR2_BLOCK, value & 0x7fff_ffff)
        .map_err(Error::Register)?;
    read_bind_register(io, BAR2_BLOCK, checked)
}

fn read_bind_register<I: Io>(io: &mut I, register: u32, checked: bool) -> Result<u32, Error> {
    let word = io.read32(register).map_err(Error::Register)?;
    if checked && is_pri_error(word) {
        return Err(Error::Register(INVALID_STATE));
    }
    Ok(word)
}

#[cfg(test)]
#[path = "bar2_setup_tests.rs"]
mod tests;
