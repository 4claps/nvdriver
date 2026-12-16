//! The GV100 BAR1 address space on BAR0 and BAR2: page levels, instance
//! block, bind, mappings of framebuffer memory and their removal, and the
//! unload, for a GV100 whose BAR2 space `mmu::bar2_setup` bound.
//!
//! Original functions (580.178.04, chip HAL 0x23). [A] is the instruction
//! level (REA assembly or relocation-aware disassembly), [E] is
//! `tools/check_gpu_bar1_setup_binary.py` (oracle
//! `target/gpu-stage/original-bar1-setup.txt`): the functions below executed
//! with everything under them on a BAR2 space the original bring-up bound in
//! the same emulation; the ignored test `compare_original_bar1_setup` replays
//! every row. [T] is the physical trace of the original on a Tesla V100
//! (BAR0 lines 138651-138655, 165442-165465, 167098-167137 and the BAR2
//! extract of the same intervals; test `traced_setup_is_reproduced`).
//!
//! * KernelBus InitLocked (_nv039595rm) ends with _nv044030rm on the BAR1
//!   instance block: a zero fill through a BAR2 mapping that stays
//!   (`Space::instance_block_zero`) [E][T]. The block is the first page of
//!   the reserved region (_nv044065rm, _nv043997rm).
//! * KernelBus PostLoad (_nv039597rm [A]) calls KernelBus+470 _nv039462rm
//!   (kbusInitBar1 [A]) unless GPU+69e4 is 4 or KernelBus+acf5 is set:
//!   `Space::init`. The length is KernelBus+5d0, which _nv039375rm takes from
//!   the PCI size of BAR1 (KernelBus+558) and lowers to the registry value
//!   RMBar1ApertureSizeMB when that is smaller (`aperture_bytes`) [E].
//!   vmmCreateVaspace _nv060601rm (class 0x90f1, flags 0x04080081) pins the
//!   root and makes the whole range sparse: three levels, each a 4 KiB page
//!   of `mmu::placement::PAGE_LEVEL_REQUEST` (tag 0xb0) mapped through BAR2
//!   and zeroed, and one sparse entry per 512 MiB [E][T]. The address heap
//!   covers [0, length - 0x1001]. Unless KernelBif+350 is 1 or both +331 and
//!   +332 are set, KernelBus+1f0 _nv039280rm reserves [0, 0x80000) for the
//!   peer mailbox (`mailbox_reserved`); the reservation invalidates the
//!   space [E]. KernelBus+498 _nv039293rm [A] then writes the instance block
//!   (_nv040832rm: limit, root high, root low | 0xc00), flushes
//!   (KernelBus+4a8, _nv039553rm) and binds: KernelBus+4e8 _nv039290rm [A]
//!   writes 0x1704 = 0x80000000 | block >> 12 and polls 0x1710 until bits
//!   1:0 are clear, unless GPU+917, the word GPU+918 or GPU+926 is set. A
//!   bind timeout (0x65) destroys the space again [E].
//! * A mapping (KernelBus+480 _nv039502rm, single-range wrapper
//!   _nv039501rm, both through _nv013917rm and dmaAllocMapping _nv026096rm):
//!   `Space::map`. The address is the lowest free one (the highest with the
//!   downward flag), aligned to the page size and to 64 KiB at least, and the
//!   mapping covers whole 64 KiB groups: a 4 KiB object gets sixteen entries,
//!   which repeat its pages in order [E]. The range is first made sparse again in the tables that exist and
//!   the space invalidated (0x80000005); then the missing levels are made,
//!   the entries written, the space invalidated with 0x800000c5 and the bus
//!   flushed twice [E][T]. A lowest directory is a 4 KiB page; a table of
//!   64 KiB pages is a 0x100-byte piece of a page the walker callback
//!   _nv013506rm splits in sixteen (from offset 0xf00 down; every request
//!   first asks for a new page and returns it when a piece is free) [E]; a
//!   table of 4 KiB pages is a page. What a new level does not map is
//!   written sparse when the entry above it was sparse [E].
//! * The removal (KernelBus+488 _nv039630rm, _nv039629rm, dmaFreeMapping
//!   _nv026107rm): `Space::unmap`. Entries become sparse again; a table of
//!   4 KiB pages that maps nothing is released when its slot has a table of
//!   64 KiB pages; directories and tables of 64 KiB pages stay [E].
//! * KernelFifo PostLoad (_nv040427rm) maps the preallocated USERD
//!   (_nv040366rm: channels * 0x200 bytes, 4 KiB pages, flags 0x4a4 =
//!   downward) and writes its address to 0x2254 through KernelFifo+208
//!   _nv040417rm [A], which `fifo::load::set_bar1_userd_base` implements.
//! * KernelBus PreUnload (_nv039601rm [A]), when flag bit 0 is clear and
//!   GPU+69e4 is not 1: _nv039357rm (the mailbox reservation, then
//!   vmmDestroyVaspace _nv060602rm: every level zeroed and released;
//!   `Space::destroy`) and KernelBus+478 _nv039617rm: 0x1704 is read and
//!   written back with bits 31, 29 and 28 clear (`unbind`) [A][E].
//!
//! Entries [E]: a directory entry is `(table >> 12) << 8 | 2`; the lowest
//! directory holds 16-byte entries: `(pieces >> 8) << 4 | 2` for the table of
//! 64 KiB pages, then `(table >> 12) << 8 | 2` for the table of 4 KiB pages,
//! or a 2 MiB page entry with a zero second half; a page entry is
//! `(page >> 12) << 8 | 1`, with bit 6 for a read-only mapping; a sparse
//! entry is 8.
//!
//! Refused here: an aperture above 256 GiB or not a multiple of 2 MiB (`SLOT`;
//! apertures that end inside a 512 MiB directory allocate a lowest directory
//! with sparse entries for the slots inside the aperture), a GPU
//! marked lost or in reset (GPU+917, +918, +926: the original then skips the
//! bind wait [A] and its flushes and invalidates change too [E]), more than `DIRECTORIES` lowest directories, `TABLES` slots with
//! tables, `MAPPINGS` mappings or sixteen tables of 64 KiB pages; memory
//! that is not aligned to its page size; system memory; `destroy` with a
//! mapping of a kind above. After a small- or big-page map allocation fails,
//! the space only accepts `unbind`. The console mapping, a virtual function and
//! the reuse database of _nv039502rm (a second mapping of the same range returns the
//! first one's address and counts) have no counterpart.
#![allow(clippy::needless_range_loop)]
use super::bar2_setup::{self, status, Plan};
use crate::gpu::gr_golden::is_pri_error;
use crate::rmapi::status::INVALID_STATE;
use core::num::NonZeroU8;
use nv_rs_abi::NvStatus;

const PAGE: u64 = 0x1000;
const GROUP: u64 = 0x1_0000;
const SLOT: u64 = 0x20_0000;
const DIRECTORY: u64 = 1 << 29;
/// NV_PBUS_BAR1_BLOCK and the bind status.
pub const BAR1_BLOCK: u32 = 0x1704;
pub const BAR1_BLOCK_ENABLE: u32 = 1 << 31;
const BAR1_BLOCK_INSTANCE: u32 = 0x0fff_ffff;
pub const BIND_STATUS: u32 = 0x1710;
const BAR1_BIND_BUSY: u32 = 3;
const FLUSH: u32 = 0x7_0000;
/// Line the bind loop passes to its timeout check.
pub const BIND_LINE: u32 = 0x1b8a;
/// The invalidate after a range was reserved: trigger, all VA, hub only.
pub const INVALIDATE_RESERVE: u32 = 0x8000_0005;
/// The invalidate after entries changed (transcript line 167132).
pub const INVALIDATE_ENTRIES: u32 = 0x8000_00c5;
/// The peer mailbox reservation of _nv039280rm.
pub const MAILBOX_BYTES: u64 = 0x8_0000;
/// The reservation ends below this address whatever the aperture.
const MAILBOX_LIMIT: u64 = 0x4_0000_0000;
/// The largest aperture one page of sparse entries describes here.
pub const APERTURE_LIMIT: u64 = 1 << 38;
pub const DIRECTORIES: usize = 5;
pub const TABLES: usize = 8;
pub const MAPPINGS: usize = 16;
const _: () = assert!(MAPPINGS <= u8::MAX as usize);
const PIECES: usize = 16;
const PIECE_BYTES: u32 = 0x100;
const SPARSE: u64 = 8;
const SLOTS: usize = 256;
const GROUPS: usize = 32;
/// Offsets inside the instance block.
const PDB_LOW: u32 = 0x200;
const PDB_HIGH: u32 = 0x204;
const VA_LIMIT_WORD: u32 = 0x208;

/// What the level callback asks its allocator for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LevelRequest {
    /// A level of one page: 0x1000 bytes, alignment 0x1000.
    Page,
    /// The page a table of 64 KiB pages is a piece of: 0x1000 bytes,
    /// alignment 0x100. Both are `mmu::placement::PAGE_LEVEL_REQUEST` on the
    /// heap, which rounds the alignment to the page.
    Pieces,
}

/// Device access and the services of other modules.
pub trait Io: bar2_setup::Io + Sized {
    fn flush_posted_writes(&mut self, plan: &Plan) -> Result<(), NvStatus> {
        bar2_setup::flush_page_read(self, plan).map_err(status)
    }
    /// A byte copy into BAR2 (the original's os_mem_copy).
    fn bar2_copy_to(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus>;
    /// A byte fill of BAR2 (os_mem_set).
    fn bar2_fill(&mut self, offset: u32, value: u8, bytes: u32) -> Result<(), NvStatus>;
    /// One 64-bit store.
    fn bar2_write64(&mut self, offset: u32, value: u64) -> Result<(), NvStatus>;
    fn allocate_level(&mut self, request: LevelRequest) -> Result<Result<u64, NvStatus>, NvStatus>;
    fn release_level(&mut self, address: u64) -> Result<(), NvStatus>;
    /// A free BAR2 offset for a new mapping of `bytes` (the bus's mapping
    /// cache gives its lowest free one).
    fn bar2_place(&mut self, address: u64, bytes: u32) -> Result<u32, NvStatus>;
    /// The mapping at `offset` is given up with its descriptor; its entries
    /// are left as they are.
    fn bar2_drop(&mut self, offset: u32, bytes: u32) -> Result<(), NvStatus>;
    /// Start of the bind wait (the default GPU timeout).
    fn bind_timeout_start(&mut self);
    /// The timeout check of the bind loop (`BIND_LINE`).
    fn bind_timeout_check(&mut self) -> NvStatus;
}

/// _nv039375rm: the PCI size of BAR1, lowered to the registry value
/// RMBar1ApertureSizeMB when that is present, not zero and smaller.
pub const fn aperture_bytes(pci_bytes: u64, registry_megabytes: Option<u32>) -> u64 {
    match registry_megabytes {
        Some(megabytes) if megabytes != 0 && ((megabytes as u64) << 20) < pci_bytes => {
            (megabytes as u64) << 20
        }
        _ => pci_bytes,
    }
}

/// Whether _nv039462rm reserves the peer mailbox: not when KernelBif+350 is
/// 1, and not when both KernelBif+331 and +332 are set (both are 0 on a
/// GV100: `reports/gv100-engine-hal-bindings.json`).
pub const fn mailbox_reserved(bif_331: bool, bif_332: bool, bif_350: u32) -> bool {
    bif_350 != 1 && !(bif_331 && bif_332)
}

/// The value _nv039290rm writes for an instance block in the framebuffer.
pub const fn bind_word(instance_block: u64) -> u32 {
    ((instance_block >> 12) as u32 & BAR1_BLOCK_INSTANCE) | BAR1_BLOCK_ENABLE
}

/// What the bring-up takes from other objects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inputs {
    /// `aperture_bytes`.
    pub aperture: u64,
    /// MemoryManager reserved base: the BAR1 instance block.
    pub instance_block: u64,
    /// `mailbox_reserved`.
    pub mailbox: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageSize {
    Small,
    Big,
    Huge,
}
impl PageSize {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Small => PAGE,
            Self::Big => GROUP,
            Self::Huge => SLOT,
        }
    }
}

/// One mapping request. The original takes the page size from the call's
/// flags (0x400, 0x800, 0x1000) and otherwise from the descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mapping {
    /// Framebuffer address of the first byte; consecutive memory.
    pub address: u64,
    pub bytes: u64,
    pub page: PageSize,
    /// BUS_MAP_FB_FLAGS_MAP_DOWNWARDS (bit 2).
    pub downward: bool,
    /// BUS_MAP_FB_FLAGS_READ_ONLY (bit 3).
    pub read_only: bool,
}

// Every field below is an integer, a bool or an array of them, and no
// struct here is larger than 64 bytes when it is copied: the kernel build
// allows neither library memory routines nor large stack frames, and it
// keeps a `Space` in zeroed storage. The all-zero byte pattern is
// `Space::new` of zeroed `Inputs`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Level {
    address: u64,
    bar2: u32,
}
const NO_LEVEL: Level = Level {
    address: 0,
    bar2: 0,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Slot {
    /// Zero: inside a new directory, not written yet.
    Invalid,
    Sparse,
    Huge,
    /// Number of the slot's entry in `Space::tables`.
    Tables(u8),
}

/// A lowest directory: one bit per 2 MiB slot in each set.
#[derive(Debug)]
struct Directory {
    present: bool,
    reusable: bool,
    released: bool,
    /// Index in the level above.
    index: u16,
    level: Level,
    sparse: [u64; 4],
    huge: [u64; 4],
    tabled: [u64; 4],
}

/// The tables of one slot: one bit per 64 KiB group in each set. A group
/// in neither set of a table is zero there.
#[derive(Clone, Copy, Debug)]
struct Tables {
    present: bool,
    /// Entry of `Space::directories` and slot in it.
    directory: u8,
    slot: u8,
    has_big: bool,
    /// Piece number of the table of 64 KiB pages.
    big: u8,
    has_small: bool,
    small_detached_by: Option<NonZeroU8>,
    small_released: bool,
    small: Level,
    big_sparse: u32,
    big_mapped: u32,
    small_sparse: u32,
    small_mapped: u32,
}
impl Tables {
    fn big(&self) -> Option<u8> {
        self.has_big.then_some(self.big)
    }
    fn small(&self) -> Option<Level> {
        (self.has_small && self.small_detached_by.is_none() && !self.small_released)
            .then_some(self.small)
    }
    /// The table of 4 KiB pages holds nothing but zeros.
    fn small_empty(&self) -> bool {
        self.small_sparse | self.small_mapped == 0
    }
}
const NO_TABLES: Tables = Tables {
    present: false,
    directory: 0,
    slot: 0,
    has_big: false,
    big: 0,
    has_small: false,
    small_detached_by: None,
    small_released: false,
    small: NO_LEVEL,
    big_sparse: 0,
    big_mapped: 0,
    small_sparse: 0,
    small_mapped: 0,
};

/// Groups `first..first + count` of a slot as a bit set.
fn groups(first: usize, count: usize) -> u32 {
    if count >= GROUPS {
        u32::MAX
    } else {
        ((1u32 << count) - 1) << first
    }
}

/// The page whose pieces are the tables of 64 KiB pages.
#[derive(Debug)]
struct Pieces {
    present: bool,
    address: u64,
    /// Free piece numbers; the last one is taken first.
    free: [u8; PIECES],
    free_count: u8,
    /// Pieces that have a BAR2 mapping, and its offset.
    mapped: u16,
    bar2: [u32; PIECES],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum RangeKind {
    Vacant = 0,
    Mailbox,
    PendingHuge,
    Mapped,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    kind: RangeKind,
    checked_unmap_pending: bool,
    /// 0, 1, 2: 4 KiB, 64 KiB, 2 MiB pages.
    page: u8,
    va: u64,
    bytes: u64,
}
const NO_RANGE: Range = Range {
    kind: RangeKind::Vacant,
    checked_unmap_pending: false,
    page: 0,
    va: 0,
    bytes: 0,
};

/// The BAR1 address space. About 1.2 KiB (test
/// `the_space_fits_kernel_storage`).
#[derive(Debug)]
pub struct Space {
    inputs: Inputs,
    /// The instance block's BAR2 mapping.
    block_placed: bool,
    block_mapping: Confirmation,
    block_zero: Confirmation,
    block: u32,
    /// Root and the two directories below it, as far as they exist.
    upper_count: u8,
    top_level_released: bool,
    upper: [Level; 3],
    failed_init_level: Level,
    failed_init_level_state: FailedInitLevel,
    directories: [Directory; DIRECTORIES],
    tables: [Tables; TABLES],
    pieces: Pieces,
    ranges: [Range; MAPPINGS],
    created: bool,
    init_confirmation: Confirmation,
    bound: bool,
    bind_retirement_pending: bool,
    failed: bool,
    checked_teardown: bool,
    destroying: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Invalidate {
    Stock,
    Checked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Confirmation {
    Unconfirmed = 0,
    Stock,
    Checked,
}

impl Confirmation {
    fn satisfies(self, policy: Invalidate) -> bool {
        self == Self::Checked || (self == Self::Stock && policy == Invalidate::Stock)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum FailedInitLevel {
    None = 0,
    Placed,
    Cleared,
    ReleaseOnly,
    Released,
}

impl Invalidate {
    fn confirmation(self) -> Confirmation {
        match self {
            Self::Stock => Confirmation::Stock,
            Self::Checked => Confirmation::Checked,
        }
    }

    /// The original ignores flush and invalidate wait failures on these paths [E].
    fn complete(self, outcome: Result<(), bar2_setup::Error>) -> Result<(), NvStatus> {
        match outcome {
            Err(bar2_setup::Error::Timeout(_) | bar2_setup::Error::Wait(..))
                if self == Self::Stock =>
            {
                Ok(())
            }
            outcome => outcome.map_err(status),
        }
    }
}

fn flush_read<I: Io>(io: &mut I, plan: &Plan) -> Result<(), NvStatus> {
    io.flush_posted_writes(plan)
}

/// The end of an access through a mapping that stays in place.
fn unmap_kept<I: Io>(io: &mut I, plan: &Plan) -> Result<(), NvStatus> {
    io.write_combine_flush();
    flush_read(io, plan)
}

/// _nv039553rm -> OBJBUS+268 _nv018613rm: the flush register is written and
/// polled until bits 1:0 are clear. After an expired timeout check with the
/// bits still set the original reads the register twice more for its two
/// diagnostics and goes on; its callers here ignore the status [E].
fn bus_flush<I: Io>(io: &mut I, policy: Invalidate) -> Result<(), NvStatus> {
    io.timeout_start(bar2_setup::Wait::Flush);
    io.write32(FLUSH, 1)?;
    let mut last = NvStatus::OK;
    while io.read32(FLUSH)? & 3 != 0 {
        if last == bar2_setup::TIMEOUT {
            io.read32(FLUSH)?;
            io.read32(FLUSH)?;
            if matches!(policy, Invalidate::Checked) {
                return Err(bar2_setup::TIMEOUT);
            }
            break;
        }
        last = io.timeout_check(bar2_setup::Wait::Flush);
    }
    Ok(())
}

/// The entry of a new BAR2 mapping of one page, the flushes and the
/// invalidate of the BAR2 space.
fn bar2_map<I: Io>(
    io: &mut I,
    plan: &Plan,
    offset: u32,
    address: u64,
    policy: Invalidate,
) -> Result<(), NvStatus> {
    let (at, entry) = bar2_mapping_entry(plan, offset, address)?;
    publish_bar2_entry(io, plan, at, entry, policy)
}

fn bar2_mapping_entry(plan: &Plan, offset: u32, address: u64) -> Result<(u32, u64), NvStatus> {
    let entry = bar2_setup::page_entry(address & !(PAGE - 1)).map_err(status)?;
    let at = plan.entry_offset(u64::from(offset)).map_err(status)?;
    Ok((at, entry))
}

fn publish_bar2_entry<I: Io>(
    io: &mut I,
    plan: &Plan,
    at: u32,
    entry: u64,
    policy: Invalidate,
) -> Result<(), NvStatus> {
    io.bar2_copy_to(at, &entry.to_le_bytes())?;
    unmap_kept(io, plan)?;
    policy.complete(bar2_setup::invalidate_bar(io, plan))
}

fn page_entry(address: u64, read_only: bool) -> Result<u64, NvStatus> {
    let entry = bar2_setup::page_entry(address).map_err(status)?;
    Ok(if read_only { entry | 0x40 } else { entry })
}

/// Encodes a GV100 MMU v2 `PDE0` dual entry `(lo, hi)` pointing to optional 64 KiB (`pieces`,
/// 256-byte aligned) and 4 KiB (`table`, 4 KiB aligned) page tables in `VID_MEM`.
#[inline]
pub const fn dual_entry_words(pieces: Option<u64>, table: Option<u64>) -> (u64, u64) {
    let low = match pieces {
        Some(address) => ((address >> 8) << 4) | 2,
        None => 0,
    };
    let high = match table {
        Some(address) => bar2_setup::directory_pointer(address),
        None => 0,
    };
    (low, high)
}

fn dual_entry(pieces: Option<u64>, table: Option<u64>) -> [u8; 16] {
    let (low, high) = dual_entry_words(pieces, table);
    words(low, high)
}

fn words(low: u64, high: u64) -> [u8; 16] {
    let mut entry = [0u8; 16];
    for (destination, source) in entry
        .iter_mut()
        .zip(low.to_le_bytes().into_iter().chain(high.to_le_bytes()))
    {
        *destination = core::hint::black_box(source);
    }
    entry
}

fn wide(low: u64) -> [u8; 16] {
    words(low, 0)
}

/// The 2 MiB slots and 64 KiB groups a range covers inside one directory.
#[derive(Clone, Copy, Debug)]
struct Span {
    directory: u16,
    first_slot: usize,
    last_slot: usize,
    va: u64,
    end: u64,
}
impl Span {
    /// Groups of `slot` inside the range: first and count.
    fn groups(&self, slot: usize) -> (usize, usize) {
        let base = (u64::from(self.directory) << 29) + ((slot as u64) << 21);
        let start = self.va.max(base);
        let end = self.end.min(base + SLOT);
        (
            ((start - base) / GROUP) as usize,
            ((end - start) / GROUP) as usize,
        )
    }
    fn whole(&self, slot: usize) -> bool {
        self.groups(slot).1 == GROUPS
    }
}

const NO_DIRECTORY: Directory = Directory {
    present: false,
    reusable: false,
    released: false,
    index: 0,
    level: NO_LEVEL,
    sparse: [0; 4],
    huge: [0; 4],
    tabled: [0; 4],
};

impl Space {
    pub const fn new(inputs: Inputs) -> Self {
        Self {
            inputs,
            block_placed: false,
            block_mapping: Confirmation::Unconfirmed,
            block_zero: Confirmation::Unconfirmed,
            block: 0,
            upper_count: 0,
            top_level_released: false,
            upper: [NO_LEVEL; 3],
            failed_init_level: NO_LEVEL,
            failed_init_level_state: FailedInitLevel::None,
            directories: [NO_DIRECTORY; DIRECTORIES],
            tables: [NO_TABLES; TABLES],
            pieces: Pieces {
                present: false,
                address: 0,
                free: [0; PIECES],
                free_count: 0,
                mapped: 0,
                bar2: [0; PIECES],
            },
            ranges: [NO_RANGE; MAPPINGS],
            created: false,
            init_confirmation: Confirmation::Unconfirmed,
            bound: false,
            bind_retirement_pending: false,
            failed: false,
            checked_teardown: false,
            destroying: false,
        }
    }

    /// For a `Space` in zeroed storage (see the note above the structs):
    /// the inputs of the bring-up. Refused once anything exists.
    pub fn set_inputs(&mut self, inputs: Inputs) -> Result<(), NvStatus> {
        if self.created
            || self.block_placed
            || self.upper_count != 0
            || self.failed
            || self.failed_init_level_state != FailedInitLevel::None
        {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        self.inputs = inputs;
        Ok(())
    }

    /// Framebuffer address of the root directory while the space exists.
    pub fn root(&self) -> Option<u64> {
        let root_released = self.upper_count == 1 && self.top_level_released;
        (self.upper_count != 0 && !root_released).then_some(self.upper[0].address)
    }
    pub const fn needs_destroy(&self) -> bool {
        self.created
    }

    pub const fn is_bound(&self) -> bool {
        self.bound
    }
    /// Whether a mapping exists (the mailbox reservation is none).
    pub fn in_use(&self) -> bool {
        self.ranges
            .iter()
            .any(|range| range.kind == RangeKind::Mapped)
    }
    /// The last address the address heap gives out.
    pub const fn heap_limit(&self) -> u64 {
        self.inputs.aperture - PAGE - 1
    }

    fn check_inputs(&self) -> Result<(), NvStatus> {
        let inputs = self.inputs;
        let reserved = if inputs.mailbox { MAILBOX_BYTES } else { 0 };
        if inputs.aperture & (SLOT - 1) != 0
            || inputs.instance_block & (PAGE - 1) != 0
            || inputs.aperture > APERTURE_LIMIT
            || inputs.aperture < reserved + GROUP + PAGE
        {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(())
    }

    fn usable(&self) -> Result<(), NvStatus> {
        if self.failed || !self.created {
            Err(NvStatus::NOT_SUPPORTED)
        } else {
            Ok(())
        }
    }

    fn upper_level(&self, index: usize) -> Result<Level, NvStatus> {
        if index < usize::from(self.upper_count) {
            Ok(self.upper[index])
        } else {
            Err(NvStatus::INVALID_ARGUMENT)
        }
    }

    /// The instance block's mapping: made when it is first needed, kept.
    fn block_offset<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        policy: Invalidate,
    ) -> Result<u32, NvStatus> {
        if !self.block_placed {
            self.block = io.bar2_place(self.inputs.instance_block, PAGE as u32)?;
            self.block_placed = true;
        }
        if !self.block_mapping.satisfies(policy) {
            bar2_map(io, plan, self.block, self.inputs.instance_block, policy)?;
            self.block_mapping = policy.confirmation();
        }
        Ok(self.block)
    }

    /// _nv044030rm at the end of KernelBus InitLocked: the zero fill of the
    /// instance block through a mapping that stays.
    pub fn instance_block_zero<I: Io>(&mut self, io: &mut I, plan: &Plan) -> Result<(), NvStatus> {
        self.instance_block_zero_with(io, plan, Invalidate::Stock)
    }

    pub fn instance_block_zero_checked<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
    ) -> Result<(), NvStatus> {
        self.instance_block_zero_with(io, plan, Invalidate::Checked)
    }

    fn instance_block_zero_with<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        policy: Invalidate,
    ) -> Result<(), NvStatus> {
        self.check_inputs()?;
        if self.block_zero.satisfies(policy) || self.created {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let offset = self.block_offset(io, plan, policy)?;
        Self::fill_run(io, plan, offset, PAGE as u32)?;
        self.block_zero = policy.confirmation();
        Ok(())
    }

    /// A zeroed page level, mapped and left mapped.
    fn level<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        policy: Invalidate,
    ) -> Result<Result<Level, NvStatus>, NvStatus> {
        let address = match io.allocate_level(LevelRequest::Page)? {
            Ok(address) => address,
            Err(status) => return Ok(Err(status)),
        };
        let bar2 = match io.bar2_place(address, PAGE as u32) {
            Ok(bar2) => bar2,
            Err(err) => {
                if io.release_level(address).is_err() && policy == Invalidate::Checked {
                    self.failed_init_level = Level { address, bar2: 0 };
                    self.failed_init_level_state = FailedInitLevel::ReleaseOnly;
                }
                return Err(err);
            }
        };
        let level = Level { address, bar2 };
        let pte = bar2_mapping_entry(plan, bar2, address);
        let publication_attempted = pte.is_ok();
        let outcome = pte
            .and_then(|(at, entry)| publish_bar2_entry(io, plan, at, entry, policy))
            .and_then(|()| io.bar2_fill(bar2, 0, PAGE as u32))
            .and_then(|()| unmap_kept(io, plan));
        if let Err(err) = outcome {
            if policy == Invalidate::Checked && publication_attempted {
                self.failed_init_level = level;
                self.failed_init_level_state = FailedInitLevel::Placed;
            } else {
                let released = io.release_level(address);
                let dropped = io.bar2_drop(bar2, PAGE as u32);
                if policy == Invalidate::Checked {
                    self.failed_init_level = level;
                    self.failed_init_level_state = match (released.is_ok(), dropped.is_ok()) {
                        (true, true) => FailedInitLevel::None,
                        (true, false) => FailedInitLevel::Released,
                        (false, true) => FailedInitLevel::ReleaseOnly,
                        (false, false) => FailedInitLevel::Cleared,
                    };
                }
            }
            return Err(err);
        }
        Ok(Ok(level))
    }

    pub fn release_failed_init_levels_after_bar2_retirement<I: Io>(
        &mut self,
        io: &mut I,
    ) -> Result<(), NvStatus> {
        self.retire_failed_init_levels(io, None)
    }

    fn retire_failed_init_levels<I: Io>(
        &mut self,
        io: &mut I,
        plan: Option<&Plan>,
    ) -> Result<(), NvStatus> {
        if self.created {
            return Ok(());
        }
        loop {
            if self.failed_init_level_state == FailedInitLevel::None {
                self.failed_init_level = if self.directories[0].present {
                    self.directories[0].present = false;
                    self.directories[0].level
                } else if self.upper_count != 0 {
                    self.upper_count -= 1;
                    self.upper[usize::from(self.upper_count)]
                } else {
                    return Ok(());
                };
                self.failed_init_level_state = FailedInitLevel::Placed;
            }
            if self.failed_init_level_state == FailedInitLevel::Placed {
                if let Some(plan) = plan {
                    let at = plan
                        .entry_offset(u64::from(self.failed_init_level.bar2))
                        .map_err(status)?;
                    publish_bar2_entry(io, plan, at, bar2_setup::SPARSE_PTE, Invalidate::Checked)?;
                }
                self.failed_init_level_state = FailedInitLevel::Cleared;
            }
            if self.failed_init_level_state == FailedInitLevel::Released {
                io.bar2_drop(self.failed_init_level.bar2, PAGE as u32)?;
            } else {
                if self.failed_init_level_state == FailedInitLevel::Cleared {
                    io.bar2_drop(self.failed_init_level.bar2, PAGE as u32)?;
                    self.failed_init_level_state = FailedInitLevel::ReleaseOnly;
                }
                io.release_level(self.failed_init_level.address)?;
            }
            self.failed_init_level_state = FailedInitLevel::None;
        }
    }

    fn copy_run<I: Io>(
        io: &mut I,
        plan: &Plan,
        offset: u32,
        entry: &[u8],
        count: usize,
    ) -> Result<(), NvStatus> {
        if count == 0 {
            return Ok(());
        }
        for index in 0..count {
            io.bar2_copy_to(offset + (index * entry.len()) as u32, entry)?;
        }
        unmap_kept(io, plan)
    }

    fn fill_run<I: Io>(io: &mut I, plan: &Plan, offset: u32, bytes: u32) -> Result<(), NvStatus> {
        if bytes == 0 {
            return Ok(());
        }
        io.bar2_fill(offset, 0, bytes)?;
        unmap_kept(io, plan)
    }

    fn invalidate<I: Io>(
        &self,
        io: &mut I,
        command: u32,
        policy: Invalidate,
    ) -> Result<(), NvStatus> {
        let root = self.root().ok_or(NvStatus::INVALID_ARGUMENT)?;
        policy.complete(bar2_setup::invalidate_space(io, root, command))
    }

    /// The end of every change of entries: flush read, invalidate, two bus
    /// flushes.
    fn commit<I: Io>(&self, io: &mut I, plan: &Plan, policy: Invalidate) -> Result<(), NvStatus> {
        flush_read(io, plan)?;
        self.invalidate(io, INVALIDATE_ENTRIES, policy)?;
        bus_flush(io, policy)?;
        bus_flush(io, policy)
    }

    /// The allocation of a level failed while the bring-up built the
    /// directory chain: the entry above is written sparse, the request is
    /// made once more, the entry is cleared and what exists is released.
    fn unwind_create<I: Io>(&mut self, io: &mut I, plan: &Plan) -> Result<(), NvStatus> {
        let made = usize::from(self.upper_count);
        let parent = self.upper_level(made - 1)?;
        Self::copy_run(io, plan, parent.bar2, &SPARSE.to_le_bytes(), 1)?;
        if let Ok(address) = io.allocate_level(LevelRequest::Page)? {
            // Not executed by the oracle: the second request succeeding. The
            // page is returned and the failure stands.
            io.release_level(address)?;
        }
        for index in (0..made).rev() {
            let level = self.upper_level(index)?;
            Self::fill_run(io, plan, level.bar2, 8)?;
            if index + 1 < made {
                let child = self.upper_level(index + 1)?;
                io.release_level(child.address)?;
                io.bar2_drop(child.bar2, PAGE as u32)?;
                self.upper_count = (index + 1) as u8;
            }
        }
        let root = self.upper_level(0)?;
        io.release_level(root.address)?;
        io.bar2_drop(root.bar2, PAGE as u32)?;
        self.upper_count = 0;
        Ok(())
    }

    /// Best-effort release of directory levels created during an aborted `init`
    /// before `self.created` is set, leaving `Space` empty so no allocated page
    /// or BAR2 window leaks when a BAR2 write returns `Err`.
    fn release_init_levels<I: Io>(&mut self, io: &mut I) {
        for directory in self.directories.iter_mut() {
            if directory.present {
                let _ = io.release_level(directory.level.address);
                let _ = io.bar2_drop(directory.level.bar2, PAGE as u32);
                directory.present = false;
            }
        }
        while self.upper_count != 0 {
            self.upper_count -= 1;
            let level = self.upper[usize::from(self.upper_count)];
            let _ = io.release_level(level.address);
            let _ = io.bar2_drop(level.bar2, PAGE as u32);
        }
    }

    fn init_levels<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        policy: Invalidate,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        // The root: a zeroed page whose four entries are cleared again.
        let root = match self.level(io, plan, policy)? {
            Ok(root) => root,
            Err(status) => return Ok(Err(status)),
        };
        self.upper[0] = root;
        self.upper_count = 1;
        io.bar2_fill(root.bar2, 0, 32)?;
        unmap_kept(io, plan)?;
        for index in 1..3 {
            let level = match self.level(io, plan, policy)? {
                Ok(level) => level,
                Err(status) => {
                    if policy == Invalidate::Stock {
                        self.unwind_create(io, plan)?;
                    }
                    return Ok(Err(status));
                }
            };
            let parent = self.upper_level(index - 1)?;
            self.upper[index] = level;
            self.upper_count = index as u8 + 1;
            Self::copy_run(
                io,
                plan,
                parent.bar2,
                &bar2_setup::directory_pointer(level.address).to_le_bytes(),
                1,
            )?;
        }
        let lowest = self.upper_level(2)?;
        let full = (self.inputs.aperture / DIRECTORY) as usize;
        let partial_slots = ((self.inputs.aperture % DIRECTORY) / SLOT) as usize;
        if full != 0 {
            Self::copy_run(io, plan, lowest.bar2, &SPARSE.to_le_bytes(), full)?;
        }
        if partial_slots != 0 {
            // An aperture ending inside a 512 MiB PDE1 entry (e.g. 256 MiB BAR1 on
            // Quadro GV100 / TITAN V) allocates one lowest directory (PDE0) and marks
            // only its slots inside `[0, aperture)` sparse, leaving slots above it zero.
            let level = match self.level(io, plan, policy)? {
                Ok(level) => level,
                Err(status) => {
                    if policy == Invalidate::Stock {
                        if full != 0 {
                            Self::fill_run(io, plan, lowest.bar2, (full * 8) as u32)?;
                        }
                        self.unwind_create(io, plan)?;
                    }
                    return Ok(Err(status));
                }
            };
            {
                let directory = &mut self.directories[0];
                directory.present = true;
                directory.reusable = true;
                directory.released = false;
                directory.index = full as u16;
                directory.level = level;
                for word in 0..4 {
                    directory.sparse[word] = 0;
                    directory.huge[word] = 0;
                    directory.tabled[word] = 0;
                }
            }
            Self::copy_run(
                io,
                plan,
                lowest.bar2 + (full * 8) as u32,
                &bar2_setup::directory_pointer(level.address).to_le_bytes(),
                1,
            )?;
            Self::copy_run(io, plan, level.bar2, &wide(SPARSE), partial_slots)?;
            for slot in 0..partial_slots {
                self.set_slot(0, slot, true, false, false);
            }
        }
        Ok(Ok(root.address))
    }

    /// KernelBus+470 _nv039462rm. Returns the original's status: 0, the
    /// allocator's status, or 0x65 after a bind timeout; in both failures
    /// the space is gone again as the original leaves it.
    pub fn init<I: Io>(&mut self, io: &mut I, plan: &Plan) -> Result<NvStatus, NvStatus> {
        self.init_with(io, plan, Invalidate::Stock)
    }

    /// Checked variant of [`Self::init`] for runtime holds: waits for checked
    /// invalidation/bus-flush completion and on bind timeout leaves the root and
    /// binding intact so [`Self::destroy_checked`] and [`unbind`] can retire them.
    pub fn init_checked<I: Io>(&mut self, io: &mut I, plan: &Plan) -> Result<NvStatus, NvStatus> {
        self.init_with(io, plan, Invalidate::Checked)
    }

    fn init_with<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        policy: Invalidate,
    ) -> Result<NvStatus, NvStatus> {
        self.check_inputs()?;
        if self.failed {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        if self.bound && !self.destroying && self.init_confirmation.satisfies(policy) {
            return Ok(NvStatus::OK);
        }
        if self.created {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if policy == Invalidate::Checked {
            self.retire_failed_init_levels(io, Some(plan))?;
        } else if self.failed_init_level_state != FailedInitLevel::None || self.upper_count != 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if policy == Invalidate::Checked && self.block_placed && !self.block_zero.satisfies(policy)
        {
            self.instance_block_zero_with(io, plan, policy)?;
        }
        let root = match self.init_levels(io, plan, policy) {
            Ok(Ok(root)) => root,
            Ok(Err(status)) => return Ok(status),
            Err(err) => {
                if policy == Invalidate::Stock {
                    self.release_init_levels(io);
                }
                return Err(err);
            }
        };
        self.created = true;
        self.checked_teardown = policy == Invalidate::Checked;
        if self.inputs.mailbox {
            let limit = self.heap_limit().min(MAILBOX_LIMIT - 1);
            let va = self
                .place(MAILBOX_BYTES, GROUP, false, limit)
                .ok_or(NvStatus::NOT_SUPPORTED)?;
            self.record(Range {
                kind: RangeKind::Mailbox,
                checked_unmap_pending: false,
                page: 1,
                va,
                bytes: MAILBOX_BYTES,
            })?;
            flush_read(io, plan)?;
            self.invalidate(io, INVALIDATE_RESERVE, policy)?;
        }
        // _nv039293rm: kgmmuInstBlkInit, KernelBus+4a8(1), _nv039553rm, bind.
        let block = self.block_offset(io, plan, policy)?;
        io.bar2_write64(block + VA_LIMIT_WORD, self.inputs.aperture - 1)?;
        io.bar2_write32(block + PDB_HIGH, (root >> 32) as u32)?;
        io.bar2_write32(block + PDB_LOW, root as u32 & 0xffff_f000 | 0xc00)?;
        unmap_kept(io, plan)?;
        flush_read(io, plan)?;
        flush_read(io, plan)?;
        bus_flush(io, policy)?;
        let bind = bind_word(self.inputs.instance_block);
        self.bind_retirement_pending = true;
        io.write32(BAR1_BLOCK, bind)?;
        io.write_combine_flush();
        self.bound = true;
        if !wait_for_bind(io, policy)? {
            if policy == Invalidate::Stock {
                self.destroy(io, plan)?;
            }
            return Ok(bar2_setup::TIMEOUT);
        }
        if policy == Invalidate::Checked {
            let block = read_bind_register(io, BAR1_BLOCK, policy)?;
            if block & (BAR1_BLOCK_ENABLE | BAR1_BLOCK_INSTANCE) != bind {
                return Err(INVALID_STATE);
            }
        }
        self.checked_teardown = false;
        self.init_confirmation = policy.confirmation();
        Ok(NvStatus::OK)
    }

    fn record(&mut self, range: Range) -> Result<usize, NvStatus> {
        let slot = self
            .ranges
            .iter()
            .position(|entry| entry.kind == RangeKind::Vacant)
            .ok_or(NvStatus::NOT_SUPPORTED)?;
        self.ranges[slot] = range;
        Ok(slot)
    }

    /// The address heap: the lowest free range (the highest when
    /// `downward`) of `bytes` aligned to `alignment`, ending at or below
    /// `limit`.
    fn place(&self, bytes: u64, alignment: u64, downward: bool, limit: u64) -> Option<u64> {
        // The end of a range that overlaps `[va, va + bytes)`, and its start.
        let clash = |va: u64| {
            self.ranges
                .iter()
                .find(|range| {
                    range.kind != RangeKind::Vacant
                        && va < range.va + range.bytes
                        && range.va < va + bytes
                })
                .map(|range| (range.va, range.va + range.bytes))
        };
        if bytes == 0 || bytes - 1 > limit {
            return None;
        }
        if downward {
            let mut va = (limit + 1 - bytes) & !(alignment - 1);
            loop {
                match clash(va) {
                    None => return Some(va),
                    Some((start, _)) => va = start.checked_sub(bytes)? & !(alignment - 1),
                }
            }
        }
        let mut va = 0u64;
        loop {
            if va.checked_add(bytes - 1)? > limit {
                return None;
            }
            match clash(va) {
                None => return Some(va),
                Some((_, end)) => va = end.next_multiple_of(alignment),
            }
        }
    }

    fn directory_at(&self, index: u16) -> Option<usize> {
        self.directories
            .iter()
            .position(|directory| directory.present && directory.index == index)
    }

    fn directory_level(&self, at: usize) -> Result<Level, NvStatus> {
        match self.directories.get(at) {
            Some(directory) if directory.present => Ok(directory.level),
            _ => Err(NvStatus::INVALID_ARGUMENT),
        }
    }

    fn slot(&self, at: usize, slot: usize) -> Slot {
        let Some(directory) = self.directories.get(at) else {
            return Slot::Invalid;
        };
        let (word, bit) = (slot >> 6 & 3, 1u64 << (slot & 63));
        if directory.tabled[word] & bit != 0 {
            let number = self.tables.iter().position(|tables| {
                tables.present
                    && usize::from(tables.directory) == at
                    && usize::from(tables.slot) == slot
            });
            match number {
                Some(number) => Slot::Tables(number as u8),
                None => Slot::Invalid,
            }
        } else if directory.huge[word] & bit != 0 {
            Slot::Huge
        } else if directory.sparse[word] & bit != 0 {
            Slot::Sparse
        } else {
            Slot::Invalid
        }
    }

    /// Sets the kind of a slot. `tabled` is set with the slot's `Tables`.
    fn set_slot(&mut self, at: usize, slot: usize, sparse: bool, huge: bool, tabled: bool) {
        let Some(directory) = self.directories.get_mut(at) else {
            return;
        };
        let (word, bit) = (slot >> 6 & 3, 1u64 << (slot & 63));
        let put = |set: &mut [u64; 4], on: bool| {
            if on {
                set[word] |= bit;
            } else {
                set[word] &= !bit;
            }
        };
        put(&mut directory.sparse, sparse);
        put(&mut directory.huge, huge);
        put(&mut directory.tabled, tabled);
    }

    fn tables_at(&self, number: u8) -> Result<Tables, NvStatus> {
        match self.tables.get(usize::from(number)) {
            Some(tables) if tables.present => Ok(*tables),
            _ => Err(NvStatus::INVALID_ARGUMENT),
        }
    }

    fn put_tables(&mut self, number: u8, tables: Tables) {
        if let Some(entry) = self.tables.get_mut(usize::from(number)) {
            *entry = tables;
        }
    }

    /// Gives the slot's tables up.
    fn drop_tables(&mut self, number: u8) {
        if let Some(entry) = self.tables.get_mut(usize::from(number)) {
            entry.present = false;
        }
    }

    fn piece_level(&self, piece: u8) -> Result<Level, NvStatus> {
        let pieces = &self.pieces;
        if !pieces.present || pieces.mapped >> piece & 1 == 0 {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let inside = u32::from(piece) * PIECE_BYTES;
        Ok(Level {
            address: pieces.address + u64::from(inside),
            bar2: pieces.bar2[usize::from(piece)] + inside,
        })
    }

    /// A zeroed table of 64 KiB pages: the callback asks for a page, returns
    /// it when a piece is free and takes the piece.
    fn piece<I: Io>(&mut self, io: &mut I, plan: &Plan) -> Result<Result<u8, NvStatus>, NvStatus> {
        let page = match io.allocate_level(LevelRequest::Pieces)? {
            Ok(address) => address,
            Err(status) => return Ok(Err(status)),
        };
        if self.pieces.present {
            io.release_level(page)?;
        } else {
            let pieces = &mut self.pieces;
            pieces.present = true;
            pieces.address = page;
            pieces.mapped = 0;
            for number in 0..PIECES {
                pieces.free[number] = core::hint::black_box(number as u8);
            }
            pieces.free_count = PIECES as u8;
        }
        if self.pieces.free_count == 0 {
            // A second page of pieces was not executed.
            self.failed = true;
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.pieces.free_count -= 1;
        let piece = self.pieces.free[usize::from(self.pieces.free_count)];
        if self.pieces.mapped >> piece & 1 == 0 {
            let bar2 = io.bar2_place(self.pieces.address, PAGE as u32)?;
            bar2_map(io, plan, bar2, self.pieces.address, Invalidate::Stock)?;
            self.pieces.bar2[usize::from(piece)] = bar2;
            self.pieces.mapped |= 1 << piece;
        }
        let level = self.piece_level(piece)?;
        io.bar2_fill(level.bar2, 0, PIECE_BYTES)?;
        unmap_kept(io, plan)?;
        Ok(Ok(piece))
    }

    fn piece_release(&mut self, piece: u8) -> Result<(), NvStatus> {
        let pieces = &mut self.pieces;
        if !pieces.present || usize::from(pieces.free_count) >= PIECES {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        pieces.free[usize::from(pieces.free_count)] = piece;
        pieces.free_count += 1;
        Ok(())
    }

    fn spans(va: u64, bytes: u64) -> impl Iterator<Item = Span> {
        let end = va + bytes;
        (va >> 29..=(end - 1) >> 29).map(move |directory| {
            let base = directory << 29;
            let start = va.max(base);
            let stop = end.min(base + DIRECTORY);
            Span {
                directory: directory as u16,
                first_slot: ((start - base) >> 21) as usize,
                last_slot: ((stop - 1 - base) >> 21) as usize,
                va: start,
                end: stop,
            }
        })
    }

    /// What `map` refuses, found before the first access.
    fn mappable(&self, va: u64, bytes: u64, page: PageSize) -> Result<(), NvStatus> {
        if self.directories.iter().any(|d| d.present && !d.reusable) {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let first_slot = va / SLOT;
        let last_slot = (va + bytes - 1) / SLOT;
        if self.ranges.iter().any(|range| {
            range.checked_unmap_pending
                && range.va / SLOT <= last_slot
                && (range.va + range.bytes - 1) / SLOT >= first_slot
        }) {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let mut new_directories = 0;
        let mut new_tables = 0;
        let mut new_pieces = 0;
        for span in Self::spans(va, bytes) {
            let Some(at) = self.directory_at(span.directory) else {
                new_directories += 1;
                if page != PageSize::Huge {
                    new_tables += span.last_slot - span.first_slot + 1;
                }
                continue;
            };
            for slot in span.first_slot..=span.last_slot {
                match self.slot(at, slot) {
                    Slot::Huge => return Err(NvStatus::INVALID_ARGUMENT),
                    Slot::Tables(number) => {
                        let tables = self.tables_at(number)?;
                        let (first, count) = span.groups(slot);
                        if (tables.big_mapped | tables.small_mapped) & groups(first, count) != 0 {
                            return Err(NvStatus::INVALID_ARGUMENT);
                        }
                        if page == PageSize::Big && !tables.has_big {
                            new_pieces += 1;
                        }
                    }
                    Slot::Invalid | Slot::Sparse => {
                        if page != PageSize::Huge {
                            new_tables += 1;
                        }
                    }
                }
            }
        }
        let free_directories = self
            .directories
            .iter()
            .filter(|directory| !directory.present)
            .count();
        let free_tables = self.tables.iter().filter(|tables| !tables.present).count();
        let free_pieces = if self.pieces.present {
            usize::from(self.pieces.free_count)
        } else {
            PIECES
        };
        if new_directories > free_directories
            || new_tables > free_tables
            || (page != PageSize::Small && new_tables + new_pieces > free_pieces)
            || (page == PageSize::Small && new_directories * 2 > free_pieces)
        {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(())
    }

    /// The address heap's range is made sparse again where tables exist.
    fn reserve<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        va: u64,
        bytes: u64,
    ) -> Result<(), NvStatus> {
        for span in Self::spans(va, bytes) {
            let Some(at) = self.directory_at(span.directory) else {
                continue;
            };
            for slot in span.first_slot..=span.last_slot {
                let Slot::Tables(number) = self.slot(at, slot) else {
                    continue;
                };
                let mut tables = self.tables_at(number)?;
                let (first, count) = span.groups(slot);
                let set = groups(first, count);
                match (tables.big(), tables.small()) {
                    (Some(piece), small) => {
                        if let Some(small) = small {
                            Self::fill_run(
                                io,
                                plan,
                                small.bar2 + (first * 0x80) as u32,
                                (count * 0x80) as u32,
                            )?;
                        }
                        let big = self.piece_level(piece)?;
                        Self::copy_run(
                            io,
                            plan,
                            big.bar2 + (first * 8) as u32,
                            &SPARSE.to_le_bytes(),
                            count,
                        )?;
                        tables.small_sparse &= !set;
                        tables.small_mapped &= !set;
                        tables.big_mapped &= !set;
                        tables.big_sparse |= set;
                    }
                    (None, Some(small)) => {
                        Self::copy_run(
                            io,
                            plan,
                            small.bar2 + (first * 0x80) as u32,
                            &SPARSE.to_le_bytes(),
                            count * 16,
                        )?;
                        tables.small_mapped &= !set;
                        tables.small_sparse |= set;
                    }
                    (None, None) => return Err(NvStatus::INVALID_ARGUMENT),
                }
                self.put_tables(number, tables);
            }
        }
        flush_read(io, plan)?;
        self.invalidate(io, INVALIDATE_RESERVE, Invalidate::Stock)
    }

    /// Tables for slot `slot` of directory entry `at`.
    fn new_tables(&mut self, at: usize, slot: usize, tables: Tables) -> Result<u8, NvStatus> {
        let number = self
            .tables
            .iter()
            .position(|entry| !entry.present)
            .ok_or(NvStatus::NOT_SUPPORTED)?;
        self.tables[number] = Tables {
            present: true,
            directory: at as u8,
            slot: slot as u8,
            ..tables
        };
        self.set_slot(at, slot, false, false, true);
        Ok(number as u8)
    }

    /// A table of 64 KiB pages for `slot`: the piece, the directory entry
    /// and, when `sparse`, sparse entries for the groups outside the range.
    #[allow(clippy::too_many_arguments)]
    fn big_table<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        at: usize,
        slot: usize,
        first: usize,
        count: usize,
        sparse: bool,
    ) -> Result<Result<u8, NvStatus>, NvStatus> {
        let directory = self.directory_level(at)?;
        let piece = match self.piece(io, plan)? {
            Ok(piece) => piece,
            Err(status) => return Ok(Err(status)),
        };
        let big = self.piece_level(piece)?;
        Self::copy_run(
            io,
            plan,
            directory.bar2 + (slot * 16) as u32,
            &dual_entry(Some(big.address), None),
            1,
        )?;
        let mut big_sparse = 0;
        if sparse {
            Self::copy_run(io, plan, big.bar2, &SPARSE.to_le_bytes(), first)?;
            Self::copy_run(
                io,
                plan,
                big.bar2 + ((first + count) * 8) as u32,
                &SPARSE.to_le_bytes(),
                GROUPS - first - count,
            )?;
            big_sparse = !groups(first, count);
        }
        let number = self.new_tables(
            at,
            slot,
            Tables {
                has_big: true,
                big: piece,
                big_sparse,
                ..NO_TABLES
            },
        )?;
        Ok(Ok(number))
    }

    /// The tables of a slot leave the space: zeroed, the directory entry
    /// cleared, piece and page given back.
    fn clear_tables<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        directory: Level,
        slot: usize,
        number: u8,
        policy: Invalidate,
    ) -> Result<(), NvStatus> {
        let mut tables = self.tables_at(number)?;
        if tables.small_detached_by.is_some() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        if let Some(small) = tables.small() {
            Self::fill_run(io, plan, small.bar2, PAGE as u32)?;
        }
        if let Some(piece) = tables.big() {
            let big = self.piece_level(piece)?;
            Self::fill_run(io, plan, big.bar2, PIECE_BYTES)?;
        }
        Self::fill_run(io, plan, directory.bar2 + (slot * 16) as u32, 16)?;
        if matches!(policy, Invalidate::Checked)
            && (tables.has_big || (tables.has_small && !tables.small_released))
        {
            self.commit(io, plan, policy)?;
        }
        if let Some(piece) = tables.big() {
            self.piece_release(piece)?;
            tables.has_big = false;
            self.put_tables(number, tables);
        }
        if tables.has_small {
            if !tables.small_released {
                io.release_level(tables.small.address)?;
                tables.small_released = true;
                self.put_tables(number, tables);
            }
            io.bar2_drop(tables.small.bar2, PAGE as u32)?;
        }
        self.drop_tables(number);
        Ok(())
    }

    /// A new lowest directory for `span`: what the range does not cover
    /// stays sparse (the slots below it, the groups around it in a slot it
    /// covers in part, the slots above it).
    fn new_directory<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        span: Span,
    ) -> Result<Result<usize, NvStatus>, NvStatus> {
        let lowest = self.upper_level(2)?;
        let level = match self.level(io, plan, Invalidate::Stock)? {
            Ok(level) => level,
            Err(status) => return Ok(Err(status)),
        };
        let at = self
            .directories
            .iter()
            .position(|directory| !directory.present)
            .ok_or(NvStatus::NOT_SUPPORTED)?;
        {
            let directory = &mut self.directories[at];
            directory.present = true;
            directory.reusable = false;
            directory.released = false;
            directory.index = span.directory;
            directory.level = level;
            for word in 0..4 {
                directory.sparse[word] = 0;
                directory.huge[word] = 0;
                directory.tabled[word] = 0;
            }
        }
        Self::copy_run(
            io,
            plan,
            lowest.bar2 + u32::from(span.directory) * 8,
            &bar2_setup::directory_pointer(level.address).to_le_bytes(),
            1,
        )?;
        Self::copy_run(io, plan, level.bar2, &wide(SPARSE), span.first_slot)?;
        for slot in 0..SLOTS {
            if slot < span.first_slot || slot > span.last_slot {
                self.set_slot(at, slot, true, false, false);
            }
        }
        for slot in [span.first_slot, span.last_slot] {
            if span.whole(slot) || self.slot(at, slot) != Slot::Invalid {
                continue;
            }
            let (first, count) = span.groups(slot);
            if let Err(status) = self.big_table(io, plan, at, slot, first, count, true)? {
                return Ok(Err(status));
            }
        }
        Self::copy_run(
            io,
            plan,
            level.bar2 + ((span.last_slot + 1) * 16) as u32,
            &wide(SPARSE),
            SLOTS - 1 - span.last_slot,
        )?;
        self.directories[at].reusable = true;
        Ok(Ok(at))
    }

    /// The levels and entries of one directory's part of a mapping.
    fn map_span<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        span: Span,
        mapping: Mapping,
        start: u64,
    ) -> Result<Result<(), NvStatus>, NvStatus> {
        let at = match self.directory_at(span.directory) {
            Some(at) => {
                if !self.directories[at].reusable {
                    return Err(NvStatus::INVALID_ARGUMENT);
                }
                at
            }
            None => match self.new_directory(io, plan, span)? {
                Ok(at) => at,
                Err(status) => return Ok(Err(status)),
            },
        };
        let level = self.directory_level(at)?;
        if mapping.page == PageSize::Huge {
            // Sparse entries are cleared first; tables that map nothing go.
            for slot in span.first_slot..=span.last_slot {
                match self.slot(at, slot) {
                    Slot::Sparse => {
                        Self::fill_run(io, plan, level.bar2 + (slot * 16) as u32, 16)?;
                    }
                    Slot::Tables(number) => {
                        self.clear_tables(io, plan, level, slot, number, Invalidate::Stock)?
                    }
                    Slot::Invalid => {}
                    Slot::Huge => return Err(NvStatus::INVALID_ARGUMENT),
                }
            }
            for slot in span.first_slot..=span.last_slot {
                let base = (u64::from(span.directory) << 29) + ((slot as u64) << 21);
                let entry = page_entry(mapping.address + (base - start), mapping.read_only)?;
                self.set_slot(at, slot, false, true, false);
                io.bar2_copy_to(level.bar2 + (slot * 16) as u32, &wide(entry))?;
            }
            unmap_kept(io, plan)?;
            return Ok(Ok(()));
        }
        for slot in span.first_slot..=span.last_slot {
            let (first, count) = span.groups(slot);
            let set = groups(first, count);
            let base = (u64::from(span.directory) << 29) + ((slot as u64) << 21);
            let physical = mapping.address + (base + first as u64 * GROUP - start);
            let before = self.slot(at, slot);
            let number = match (before, mapping.page) {
                (Slot::Tables(number), _) => number,
                (_, PageSize::Big) => {
                    let sparse = before == Slot::Sparse;
                    match self.big_table(io, plan, at, slot, first, count, sparse)? {
                        Ok(number) => number,
                        Err(status) => return Ok(Err(status)),
                    }
                }
                _ => self.new_tables(at, slot, NO_TABLES)?,
            };
            let mut tables = self.tables_at(number)?;
            if mapping.page == PageSize::Big {
                let big = match tables.big() {
                    Some(piece) => self.piece_level(piece)?,
                    None => {
                        // The slot has a table of 4 KiB pages only: a new
                        // piece, and both tables in the directory entry.
                        let piece = match self.piece(io, plan)? {
                            Ok(piece) => piece,
                            Err(status) => return Ok(Err(status)),
                        };
                        let big = self.piece_level(piece)?;
                        Self::copy_run(
                            io,
                            plan,
                            level.bar2 + (slot * 16) as u32,
                            &dual_entry(
                                Some(big.address),
                                tables.small().map(|small| small.address),
                            ),
                            1,
                        )?;
                        tables.has_big = true;
                        tables.big = piece;
                        big
                    }
                };
                if let Some(small) = tables.small() {
                    Self::fill_run(
                        io,
                        plan,
                        small.bar2 + (first * 0x80) as u32,
                        (count * 0x80) as u32,
                    )?;
                    tables.small_sparse &= !set;
                    tables.small_mapped &= !set;
                }
                for index in 0..count {
                    let entry = page_entry(physical + index as u64 * GROUP, mapping.read_only)?;
                    io.bar2_copy_to(
                        big.bar2 + ((first + index) * 8) as u32,
                        &entry.to_le_bytes(),
                    )?;
                }
                unmap_kept(io, plan)?;
                tables.big_sparse &= !set;
                tables.big_mapped |= set;
                self.put_tables(number, tables);
                continue;
            }
            let big = match tables.big() {
                Some(piece) => Some(self.piece_level(piece)?),
                None => None,
            };
            let small = match tables.small() {
                Some(small) => small,
                None => {
                    if tables.small_detached_by.is_some() {
                        return Err(NvStatus::INVALID_ARGUMENT);
                    }
                    let small = match self.level(io, plan, Invalidate::Stock)? {
                        Ok(small) => small,
                        Err(status) => {
                            self.put_tables(number, tables);
                            return Ok(Err(status));
                        }
                    };
                    Self::copy_run(
                        io,
                        plan,
                        level.bar2 + (slot * 16) as u32,
                        &dual_entry(big.map(|big| big.address), Some(small.address)),
                        1,
                    )?;
                    if big.is_none() && before == Slot::Sparse {
                        Self::copy_run(io, plan, small.bar2, &SPARSE.to_le_bytes(), first * 16)?;
                        Self::copy_run(
                            io,
                            plan,
                            small.bar2 + ((first + count) * 0x80) as u32,
                            &SPARSE.to_le_bytes(),
                            (GROUPS - first - count) * 16,
                        )?;
                        tables.small_sparse = !set;
                    }
                    tables.has_small = true;
                    tables.small = small;
                    small
                }
            };
            if let Some(big) = big {
                Self::fill_run(io, plan, big.bar2 + (first * 8) as u32, (count * 8) as u32)?;
                tables.big_sparse &= !set;
                tables.big_mapped &= !set;
            }
            // Entries past the memory's last page repeat it from its first
            // page: the page array of the mapped descriptor is indexed
            // modulo its length.
            let pages = mapping.bytes.div_ceil(PAGE);
            let first_page = (physical - mapping.address) / PAGE;
            for index in 0..count * 16 {
                let page = (first_page + index as u64) % pages;
                let entry = page_entry(mapping.address + page * PAGE, mapping.read_only)?;
                io.bar2_copy_to(
                    small.bar2 + ((first * 16 + index) * 8) as u32,
                    &entry.to_le_bytes(),
                )?;
            }
            unmap_kept(io, plan)?;
            tables.small_sparse &= !set;
            tables.small_mapped |= set;
            if let Some(piece) = tables.big().filter(|_| tables.small_mapped == u32::MAX) {
                // The table of 4 KiB pages now maps the whole slot: the
                // table of 64 KiB pages leaves the directory entry.
                Self::copy_run(
                    io,
                    plan,
                    level.bar2 + (slot * 16) as u32,
                    &dual_entry(None, Some(small.address)),
                    1,
                )?;
                self.piece_release(piece)?;
                tables.has_big = false;
                tables.big_sparse = 0;
                tables.big_mapped = 0;
            }
            self.put_tables(number, tables);
        }
        Ok(Ok(()))
    }

    /// _nv039501rm / _nv039502rm for framebuffer memory. Returns the
    /// address in the space or the allocator's status. A partial huge mapping
    /// stays reserved for teardown until its entries have been removed.
    pub fn map<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        mapping: Mapping,
    ) -> Result<Result<u64, NvStatus>, NvStatus> {
        self.usable()?;
        if self.init_confirmation == Confirmation::Unconfirmed || !self.bound || self.destroying {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let page = mapping.page.bytes();
        let alignment = page.max(GROUP);
        if mapping.bytes == 0
            || mapping.address & (page - 1) != 0
            || mapping.address.checked_add(mapping.bytes).is_none()
            || self
                .ranges
                .iter()
                .all(|range| range.kind != RangeKind::Vacant)
        {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let bytes = mapping
            .bytes
            .checked_next_multiple_of(alignment)
            .ok_or(NvStatus::NOT_SUPPORTED)?;
        if (mapping.address + bytes) >> 37 != 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let va = self
            .place(bytes, alignment, mapping.downward, self.heap_limit())
            .ok_or(NvStatus::NOT_SUPPORTED)?;
        self.mappable(va, bytes, mapping.page)?;
        self.reserve(io, plan, va, bytes)?;
        let page = match mapping.page {
            PageSize::Small => 0,
            PageSize::Big => 1,
            PageSize::Huge => 2,
        };
        let pending = if mapping.page == PageSize::Huge {
            Some(self.record(Range {
                kind: RangeKind::PendingHuge,
                checked_unmap_pending: false,
                page,
                va,
                bytes,
            })?)
        } else {
            None
        };
        for span in Self::spans(va, bytes) {
            if let Err(status) = self.map_span(io, plan, span, mapping, va)? {
                self.failed = pending.is_none();
                return Ok(Err(status));
            }
        }
        self.commit(io, plan, Invalidate::Stock)?;
        if let Some(entry) = pending {
            self.ranges[entry].kind = RangeKind::Mapped;
        } else {
            self.record(Range {
                kind: RangeKind::Mapped,
                checked_unmap_pending: false,
                page,
                va,
                bytes,
            })?;
        }
        Ok(Ok(va))
    }

    /// _nv039629rm / _nv039630rm for the mapping `map` returned at `va`.
    pub fn unmap<I: Io>(&mut self, io: &mut I, plan: &Plan, va: u64) -> Result<NvStatus, NvStatus> {
        self.unmap_with(io, plan, va, Invalidate::Stock)
    }

    pub fn unmap_checked<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        va: u64,
    ) -> Result<NvStatus, NvStatus> {
        self.unmap_with(io, plan, va, Invalidate::Checked)
    }

    fn has_detached_small_tables(&self) -> bool {
        self.tables
            .iter()
            .any(|tables| tables.present && tables.small_detached_by.is_some())
    }

    fn stock_teardown_blocked(&self) -> bool {
        self.checked_teardown
            || self.ranges.iter().any(|range| range.checked_unmap_pending)
            || self.has_detached_small_tables()
    }

    fn unmap_with<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        va: u64,
        policy: Invalidate,
    ) -> Result<NvStatus, NvStatus> {
        self.usable()?;
        if matches!(policy, Invalidate::Stock) && self.stock_teardown_blocked() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let at = self
            .ranges
            .iter()
            .position(|range| range.kind == RangeKind::Mapped && range.va == va)
            .ok_or(NvStatus::INVALID_ARGUMENT)?;
        // _nv043703rm before dmaFreeMapping.
        io.write_combine_flush();
        self.remove(io, plan, at, policy)?;
        Ok(NvStatus::OK)
    }

    /// dmaFreeMapping _nv026107rm for the range in entry `entry`.
    fn remove<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        entry: usize,
        policy: Invalidate,
    ) -> Result<(), NvStatus> {
        let range = self.ranges[entry];
        let range_id = NonZeroU8::new((entry + 1) as u8).unwrap();
        let pending = range.kind == RangeKind::PendingHuge;
        if matches!(policy, Invalidate::Checked) {
            self.ranges[entry].checked_unmap_pending = true;
        }
        flush_read(io, plan)?;
        for span in Self::spans(range.va, range.bytes) {
            let Some(at) = self.directory_at(span.directory) else {
                if pending {
                    continue;
                }
                return Err(NvStatus::INVALID_ARGUMENT);
            };
            let level = self.directory_level(at)?;
            if range.page == 2 {
                self.remove_huge(io, plan, at, level, span, pending)?;
                continue;
            }
            for slot in span.first_slot..=span.last_slot {
                let Slot::Tables(number) = self.slot(at, slot) else {
                    return Err(NvStatus::INVALID_ARGUMENT);
                };
                let mut tables = self.tables_at(number)?;
                let (first, count) = span.groups(slot);
                let set = groups(first, count);
                match (tables.big(), tables.small()) {
                    (Some(piece), small) => {
                        let big = self.piece_level(piece)?;
                        if let Some(small) = small {
                            Self::fill_run(
                                io,
                                plan,
                                small.bar2 + (first * 0x80) as u32,
                                (count * 0x80) as u32,
                            )?;
                            tables.small_sparse &= !set;
                            tables.small_mapped &= !set;
                        }
                        Self::copy_run(
                            io,
                            plan,
                            big.bar2 + (first * 8) as u32,
                            &SPARSE.to_le_bytes(),
                            count,
                        )?;
                        tables.big_mapped &= !set;
                        tables.big_sparse |= set;
                        if let Some(small) = small.filter(|_| tables.small_empty()) {
                            Self::copy_run(
                                io,
                                plan,
                                level.bar2 + (slot * 16) as u32,
                                &dual_entry(Some(big.address), None),
                                1,
                            )?;
                            if matches!(policy, Invalidate::Checked) {
                                tables.small_detached_by = Some(range_id);
                            } else {
                                io.release_level(small.address)?;
                                io.bar2_drop(small.bar2, PAGE as u32)?;
                                tables.has_small = false;
                            }
                        }
                    }
                    (None, Some(small)) => {
                        Self::copy_run(
                            io,
                            plan,
                            small.bar2 + (first * 0x80) as u32,
                            &SPARSE.to_le_bytes(),
                            count * 16,
                        )?;
                        tables.small_mapped &= !set;
                        tables.small_sparse |= set;
                    }
                    (None, None) if tables.small_detached_by == Some(range_id) => {}
                    (None, None) => return Err(NvStatus::INVALID_ARGUMENT),
                }
                self.put_tables(number, tables);
            }
        }
        self.commit(io, plan, policy)?;
        if matches!(policy, Invalidate::Checked) {
            self.release_detached_small_tables(io, range_id)?;
        }
        self.ranges[entry] = NO_RANGE;
        Ok(())
    }

    fn release_detached_small_tables<I: Io>(
        &mut self,
        io: &mut I,
        range_id: NonZeroU8,
    ) -> Result<(), NvStatus> {
        for tables in self.tables.iter_mut() {
            if tables.small_detached_by == Some(range_id) {
                if !tables.small_released {
                    io.release_level(tables.small.address)?;
                    tables.small_released = true;
                }
                io.bar2_drop(tables.small.bar2, PAGE as u32)?;
                tables.has_small = false;
                tables.small_detached_by = None;
                tables.small_released = false;
                tables.small = NO_LEVEL;
            }
        }
        Ok(())
    }

    fn remove_huge<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        at: usize,
        level: Level,
        span: Span,
        pending: bool,
    ) -> Result<(), NvStatus> {
        let mut slot = span.first_slot;
        while slot <= span.last_slot {
            if pending && self.slot(at, slot) != Slot::Huge {
                slot += 1;
                continue;
            }
            let first = slot;
            slot += 1;
            while slot <= span.last_slot && (!pending || self.slot(at, slot) == Slot::Huge) {
                slot += 1;
            }
            Self::copy_run(
                io,
                plan,
                level.bar2 + (first * 16) as u32,
                &wide(SPARSE),
                slot - first,
            )?;
            for entry in first..slot {
                self.set_slot(at, entry, true, false, false);
            }
        }
        Ok(())
    }

    fn destroy_directories<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        policy: Invalidate,
    ) -> Result<(), NvStatus> {
        let lowest = self.upper_level(2)?;
        let entries = self.inputs.aperture.div_ceil(DIRECTORY) as usize;
        let mut index = 0;
        while index < entries {
            let Some(at) = self.directory_at(index as u16) else {
                let mut run = 1;
                while index + run < entries && self.directory_at((index + run) as u16).is_none() {
                    run += 1;
                }
                Self::fill_run(io, plan, lowest.bar2 + (index * 8) as u32, (run * 8) as u32)?;
                index += run;
                continue;
            };
            let level = self.directory_level(at)?;
            if !self.directories[at].released {
                let mut slot = 0;
                while slot < SLOTS {
                    match self.slot(at, slot) {
                        Slot::Tables(number) => {
                            self.clear_tables(io, plan, level, slot, number, policy)?;
                            slot += 1;
                        }
                        Slot::Sparse => {
                            let mut run = 1;
                            while slot + run < SLOTS && self.slot(at, slot + run) == Slot::Sparse {
                                run += 1;
                            }
                            Self::fill_run(
                                io,
                                plan,
                                level.bar2 + (slot * 16) as u32,
                                (run * 16) as u32,
                            )?;
                            slot += run;
                        }
                        Slot::Invalid => slot += 1,
                        Slot::Huge => return Err(NvStatus::INVALID_ARGUMENT),
                    }
                }
                Self::fill_run(io, plan, lowest.bar2 + (index * 8) as u32, 8)?;
                if matches!(policy, Invalidate::Checked) {
                    self.commit(io, plan, policy)?;
                }
                io.release_level(level.address)?;
                self.directories[at].released = true;
            }
            io.bar2_drop(level.bar2, PAGE as u32)?;
            self.directories[at].present = false;
            self.directories[at].reusable = false;
            self.directories[at].released = false;
            index += 1;
        }
        Ok(())
    }

    /// kbusDestroyBar1 _nv039357rm: the mailbox reservation is given back
    /// (an invalidate and two bus flushes), then every level is zeroed and
    /// released from the lowest up. The instance block and its mapping
    /// stay, and so does register 0x1704: `unbind` follows in the unload.
    /// Mappings that still exist are removed first, lowest address first,
    /// as the destructor does (it logs each one).
    pub fn destroy<I: Io>(&mut self, io: &mut I, plan: &Plan) -> Result<(), NvStatus> {
        self.destroy_with(io, plan, Invalidate::Stock)
    }

    pub fn destroy_checked<I: Io>(&mut self, io: &mut I, plan: &Plan) -> Result<(), NvStatus> {
        self.destroy_with(io, plan, Invalidate::Checked)
    }

    fn destroy_with<I: Io>(
        &mut self,
        io: &mut I,
        plan: &Plan,
        policy: Invalidate,
    ) -> Result<(), NvStatus> {
        if !self.created || self.failed {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        if matches!(policy, Invalidate::Stock) && self.stock_teardown_blocked() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        self.destroying = true;
        if matches!(policy, Invalidate::Checked) {
            self.checked_teardown = true;
        }
        if let Some(entry) = self
            .ranges
            .iter()
            .position(|range| range.kind == RangeKind::Mailbox)
        {
            flush_read(io, plan)?;
            self.commit(io, plan, policy)?;
            self.ranges[entry].kind = RangeKind::Vacant;
        }
        loop {
            let mut next: Option<(u64, usize)> = None;
            for (entry, range) in self.ranges.iter().enumerate() {
                if matches!(range.kind, RangeKind::Mapped | RangeKind::PendingHuge)
                    && next.is_none_or(|(va, _)| range.va < va)
                {
                    next = Some((range.va, entry));
                }
            }
            let Some((_, entry)) = next else { break };
            self.remove(io, plan, entry, policy)?;
        }
        if self.upper_count == 3 && !self.top_level_released {
            self.destroy_directories(io, plan, policy)?;
        }
        while self.upper_count > 1 {
            let index = usize::from(self.upper_count) - 2;
            let child_idx = index + 1;
            let parent = self.upper_level(index)?;
            let child = self.upper_level(child_idx)?;
            if !self.top_level_released {
                Self::fill_run(io, plan, parent.bar2, 8)?;
                if matches!(policy, Invalidate::Checked) {
                    self.commit(io, plan, policy)?;
                }
                io.release_level(child.address)?;
                self.top_level_released = true;
            }
            io.bar2_drop(child.bar2, PAGE as u32)?;
            self.top_level_released = false;
            self.upper_count = index as u8 + 1;
        }
        if policy == Invalidate::Checked && self.bind_retirement_pending {
            let value = read_bind_register(io, BAR1_BLOCK, policy)?;
            io.write32(BAR1_BLOCK, value & 0x4fff_ffff)?;
            if read_bind_register(io, BAR1_BLOCK, policy)? & BAR1_BLOCK_ENABLE != 0 {
                return Err(INVALID_STATE);
            }
            if !wait_for_bind(io, policy)? {
                return Err(bar2_setup::TIMEOUT);
            }
            self.unbound();
            self.bind_retirement_pending = false;
        }
        if self.upper_count != 0 {
            let root = self.upper_level(0)?;
            if !self.top_level_released {
                io.release_level(root.address)?;
                self.top_level_released = true;
            }
            io.bar2_drop(root.bar2, PAGE as u32)?;
            self.top_level_released = false;
            self.upper_count = 0;
        }
        if self.pieces.present {
            while self.pieces.free_count != 0 {
                let piece = self.pieces.free[usize::from(self.pieces.free_count - 1)];
                if self.pieces.mapped >> piece & 1 != 0 {
                    io.bar2_drop(self.pieces.bar2[usize::from(piece)], PAGE as u32)?;
                }
                self.pieces.free_count -= 1;
            }
            io.release_level(self.pieces.address)?;
            self.pieces.present = false;
            self.pieces.mapped = 0;
        }
        for tables in self.tables.iter_mut() {
            tables.present = false;
        }
        self.checked_teardown = false;
        self.destroying = false;
        self.init_confirmation = Confirmation::Unconfirmed;
        self.created = false;
        Ok(())
    }

    /// The caller ran `unbind` (or gave the device up): the space keeps no
    /// claim on the bind.
    pub fn unbound(&mut self) {
        self.bound = false;
    }
}

fn read_bind_register<I: Io>(
    io: &mut I,
    register: u32,
    policy: Invalidate,
) -> Result<u32, NvStatus> {
    let word = io.read32(register)?;
    if policy == Invalidate::Checked && is_pri_error(word) {
        return Err(INVALID_STATE);
    }
    Ok(word)
}

fn wait_for_bind<I: Io>(io: &mut I, policy: Invalidate) -> Result<bool, NvStatus> {
    io.bind_timeout_start();
    let mut last = NvStatus::OK;
    loop {
        let word = read_bind_register(io, BIND_STATUS, policy)?;
        if word & BAR1_BIND_BUSY == 0 {
            return Ok(true);
        }
        if last == bar2_setup::TIMEOUT {
            return Ok(false);
        }
        last = io.bind_timeout_check();
    }
}

/// KernelBus+478 _nv039617rm: 0x1704 is read and written back with the mode
/// bit 31 and the target bits 29:28 clear. Nothing is polled.
pub fn unbind<I: Io>(io: &mut I) -> Result<(), NvStatus> {
    let value = io.read32(BAR1_BLOCK)?;
    io.write32(BAR1_BLOCK, value & 0x4fff_ffff)
}

/// Result of inspecting a GPU's runtime BAR1 identity map before resolving the
/// physical BAR1 aperture exposed to `nvidia_rs_modeset` (`modeset_bar1_window`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeBar1Window {
    /// Verified runtime BAR1 identity window: VRAM `[0, bytes)` is mapped at
    /// `pci_bar1 + base`.
    Mapped { base: u64, bytes: u64 },
    /// Runtime manages the BAR1 page tables for this GPU (e.g. Volta GV100 / GSP-RM),
    /// but no identity window was established (failed map or not yet brought up).
    /// Must not fall back to the raw PCI BAR1 aperture.
    Unmapped,
    /// Legacy pre-Volta aperture with no runtime-managed BAR1 identity table:
    /// uses the raw PCI BAR1 base and size.
    LegacyAperture,
}

/// Resolves the physical `(bar1_phys_base, bar1_mapped_bytes)` window for the
/// modeset VRAM allocator and BAR1 query paths.
///
/// Keeps a failed or unestablished runtime identity map (`RuntimeBar1Window::Unmapped`)
/// distinct from a valid legacy aperture (`RuntimeBar1Window::LegacyAperture`) so
/// BAR1-mappable allocations and queries fail closed (`bar1_mapped == 0`) until a
/// runtime BAR1 window is verified.
pub const fn resolve_modeset_bar1_window(
    pci_bar1: u64,
    pci_bar1_size: u64,
    runtime: RuntimeBar1Window,
) -> (u64, u64) {
    match runtime {
        RuntimeBar1Window::Mapped { base, bytes } => {
            if pci_bar1 == 0 || bytes == 0 {
                return (pci_bar1, 0);
            }
            match pci_bar1.checked_add(base) {
                Some(phys) => (phys, bytes),
                None => (0, 0),
            }
        }
        RuntimeBar1Window::Unmapped => (pci_bar1, 0),
        RuntimeBar1Window::LegacyAperture => {
            if pci_bar1 == 0 {
                (0, 0)
            } else {
                (pci_bar1, pci_bar1_size)
            }
        }
    }
}

/// Validates a video-memory BAR1 mapping range `[offset, offset + length)` against a
/// runtime-managed BAR1 identity window (when `identity_bytes != 0`) and returns the
/// BAR1 aperture offset `identity_base + offset`.
///
/// When `identity_bytes == 0` (legacy pre-Volta or GSP-RM path that does not use the
/// Volta `bar1_identity_*` window), only overflow is checked so those paths preserve
/// their existing aperture and doorbell checks unchanged.
pub const fn bar1_identity_offset_checked(
    offset: u64,
    length: u64,
    identity_base: u64,
    identity_bytes: u64,
) -> Option<u64> {
    let Some(vram_end) = offset.checked_add(length) else {
        return None;
    };
    if identity_bytes != 0 && vram_end > identity_bytes {
        return None;
    }
    let Some(bar1_offset) = offset.checked_add(identity_base) else {
        return None;
    };
    if bar1_offset.checked_add(length).is_none() {
        return None;
    }
    Some(bar1_offset)
}

#[cfg(test)]
#[path = "bar1_setup_tests.rs"]
mod tests;
