//! Direct bring-up option `bringup_bar1`: the GV100 BAR1 bring-up of
//! KernelBus PostLoad (core `mmu::bar1_setup`: page levels, instance block,
//! bind of register 0x1704), a proof that the bound space works without
//! userspace, and the unload (KernelBus PreUnload: destroy and unbind).
//!
//! It runs inside the BAR2 step of `adapter_start::bar2_bringup`, after the
//! selected level's own steps returned and before the BAR2 teardown, so it
//! needs `bringup >= 4`. The original makes the same accesses in PostLoad
//! with the engines still loaded; none of them depends on a loaded engine
//! (BAR2 memory, the MMU invalidate registers, the flush register, 0x1704
//! and 0x1710), and running after the levels' own unloads leaves the
//! hardware-verified sequences of levels 1 to 9 as they are. The USERD base
//! 0x2254 belongs to the host load and is not written here.
//!
//! Placement. The page levels come from the heap model in the original's
//! order (`placement::bar1_levels`): the requests that share the top of the
//! internal heap at PostLoad are placed first on a fresh model (the PMU
//! instance block and the PMU's six page levels), so the root is the page
//! the original uses on the same board (0x7fdf77000 on the traced V100).
//! Eight pages are taken: three levels, up to four for the proof's mapping,
//! and the lowest as the page the proof maps. They are free framebuffer
//! memory to every level that ran before; nothing else is allocated.
//!
//! Proof. One page is mapped at a BAR1 address (`Space::map`, 4 KiB pages),
//! that address is mapped for the CPU through PCI resource 1
//! (`nv_rs_pci_bar1_*`), the same page is mapped at a BAR2 offset, and a
//! word is written and read through the three paths: BAR1 to BAR2, BAR2 to
//! BAR1, BAR1 to PRAMIN, PRAMIN to BAR1. The first two decide the result:
//! both go through the GPU MMU. The PRAMIN comparisons are noted only: the
//! original brackets its own PRAMIN/BAR2 test with the level-2 cache service
//! (`_nv041683rm`), which has no implementation here. The word is restored.
//!
//! End state. The mapping is removed, the space destroyed (every level
//! zeroed), 0x1704 unbound as KernelBus PreUnload leaves it, the BAR2
//! entries of this option made sparse again and the PRAMIN window register
//! restored. The instance block page and the eight heap pages keep what was
//! written last (zeros, the instance block words 0x200..0x20c).
use crate::{dma::LinuxDma, gpu::LockedGpuRegisters, nvdec_bringup::Storage};
use core::ffi::c_void;
#[cfg(not(nv_rs_edu_guest))]
use core::{mem::size_of, ptr::addr_of_mut};
#[cfg(not(nv_rs_edu_guest))]
use crate::rmapi_engine::{pci_read32_checked, pci_write32_checked};
#[cfg(not(nv_rs_edu_guest))]
use nv_rs_core::dma::{Backing, DeviceMapping};
use nv_rs_abi::NvStatus;
use nv_rs_core::{
    dma::Backend,
    gpu::{
        acr_inputs::{FLUSH_ADDRESS_REGISTER, FLUSH_ADDRESS_SHIFT, FLUSH_BYTES},
        registers::RegisterIo,
    },
    mmu::{
        bar1_setup::{self, LevelRequest, Mapping, PageSize, Space},
        bar2_setup, placement,
    },
};

unsafe extern "C" {
    fn nv_rs_bringup_note(pci: *mut c_void, code: u32, value: u32);
    fn nv_rs_pci_bus_master(pci: *mut c_void, enabled: bool) -> i32;
    fn nv_rs_pci_bar1_bytes(pci: *mut c_void, bytes: *mut u64) -> i32;
    fn nv_rs_pci_bar1_map(pci: *mut c_void, offset: u64, bytes: u64) -> i32;
    fn nv_rs_pci_bar1_unmap(pci: *mut c_void);
    fn nv_rs_pci_bar1_read32(pci: *mut c_void, offset: u64, value: *mut u32) -> i32;
    fn nv_rs_pci_bar1_write32(pci: *mut c_void, offset: u64, value: u32) -> i32;
    #[cfg(not(nv_rs_edu_guest))]
    fn nv_rs_runtime_park_wait(pci: *mut c_void) -> i32;
    fn nv_rs_runtime_gr_reset_complete(pci: *mut c_void, rc: i32);
    fn nv_rs_runtime_hshub_get_args(pci: *mut c_void, out_cfg4: *mut u32);
    fn nv_rs_runtime_hshub_complete(pci: *mut c_void, rc: i32);
}

/// Note codes of this option. tools/run_hardware_first_open.py names them.
/// Stage reached: `STAGE_*` in the high half, 1 in the low half on failure.
pub(crate) const NOTE_STAGE: u32 = 0x4231_0001;
/// PCI size of BAR1 in MiB.
const NOTE_APERTURE: u32 = 0x4231_0002;
/// Root directory, in 4 KiB pages.
const NOTE_ROOT: u32 = 0x4231_0003;
/// Status of the bring-up (`Space::init`); 0x8000_0000 | status for a
/// device or provider error.
const NOTE_INIT: u32 = 0x4231_0004;
/// 0x1704 after the bind, then 0x1710.
const NOTE_BLOCK: u32 = 0x4231_0005;
const NOTE_BIND_STATUS: u32 = 0x4231_0006;
/// Address of the proof's mapping in the space, in 4 KiB pages.
const NOTE_MAP: u32 = 0x4231_0007;
/// Words read back: written through BAR1 and read through BAR2; written
/// through BAR2 and read through BAR1; BAR1 to PRAMIN; PRAMIN to BAR1.
const NOTE_BAR1_TO_BAR2: u32 = 0x4231_0008;
const NOTE_BAR2_TO_BAR1: u32 = 0x4231_0009;
const NOTE_BAR1_TO_PRAMIN: u32 = 0x4231_000a;
const NOTE_PRAMIN_TO_BAR1: u32 = 0x4231_000b;
const NOTE_UNMAP: u32 = 0x4231_000c;
const NOTE_DESTROY: u32 = 0x4231_000d;
/// 0x1704 after the unbind.
const NOTE_BLOCK_AFTER: u32 = 0x4231_000e;
/// 0 when the bind completed and both MMU comparisons were equal and the
/// teardown completed; else a `RESULT_*` value.
const NOTE_RESULT: u32 = 0x4231_000f;
/// 0x1704 at entry.
const NOTE_BLOCK_BEFORE: u32 = 0x4231_0010;
/// The page the proof maps, in 4 KiB pages.
const NOTE_DATA_PAGE: u32 = 0x4231_0011;
#[cfg(not(nv_rs_edu_guest))]
const NOTE_RUNTIME_DEACTIVATE: u32 = 0x4231_0012;

pub(crate) const STAGE_NOT_RUN: u32 = 0xffff_0000;
const STAGE_INPUTS: u32 = 0x0001_0000;
const STAGE_ZERO: u32 = 0x0002_0000;
const STAGE_INIT: u32 = 0x0003_0000;
const STAGE_MAP: u32 = 0x0004_0000;
const STAGE_PROOF: u32 = 0x0005_0000;
const STAGE_UNMAP: u32 = 0x0006_0000;
const STAGE_DESTROY: u32 = 0x0007_0000;
const STAGE_UNBIND: u32 = 0x0008_0000;

const RESULT_PASS: u32 = 0;
const RESULT_INPUTS: u32 = 1;
const RESULT_INIT: u32 = 2;
const RESULT_MAP: u32 = 3;
const RESULT_COMPARE: u32 = 4;
const RESULT_TEARDOWN: u32 = 5;

/// Words of the proof.
pub(crate) const WORD_BAR1: u32 = 0xb1a5_0001;
pub(crate) const WORD_BAR2: u32 = 0xb2a5_0002;
pub(crate) const WORD_PRAMIN: u32 = 0xb3a5_0003;

const PAGE: u64 = 0x1000;
const PRAMIN_WINDOW_REGISTER: u32 = 0x1700;
const PRAMIN: u32 = 0x70_0000;
/// Pages taken from the heap model.
const POOL: usize = 8;
/// BAR2 mappings this option makes at most: the instance block, seven
/// levels and pieces, the proof's page.
const BAR2_SLOTS: u32 = 12;
/// First BAR2 offset used. Offset 0 is the BAR2 test page's place.
const BAR2_BASE: u32 = 0x1000;
#[cfg(not(nv_rs_edu_guest))]
const BAR2_BASE_RUNTIME: u32 = 0x10_0000;
const PCI_COMMAND: u32 = 0x88004;
const PCI_BUS_MASTER: u32 = 0x4;

fn failure(status: NvStatus) -> u32 {
    0x8000_0000 | status.0
}

struct Bar1LevelPool {
    pages: [u64; POOL],
    used: [bool; POOL],
}

impl Bar1LevelPool {
    fn allocate(&mut self) -> Result<Result<u64, NvStatus>, NvStatus> {
        let Some(index) = self.used.iter().position(|used| !used) else {
            return Ok(Err(NvStatus(0x51)));
        };
        self.used[index] = true;
        Ok(Ok(self.pages[index]))
    }

    fn release(&mut self, address: u64) -> Result<(), NvStatus> {
        let index = self.pages.iter().position(|&page| page == address).ok_or(NvStatus::INVALID_ARGUMENT)?;
        if !self.used[index] {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        self.used[index] = false;
        Ok(())
    }
}

struct Bar1Io<'a, 'pages> {
    registers: &'a mut LockedGpuRegisters,
    check_pri_reads: bool,
    default_us: u32,
    deadline_ns: u64,
    /// Pages of the pool, highest first, and which are in use.
    pool: Bar1LevelPool,
    /// BAR2 offsets handed out.
    placed: u32,
    /// First BAR2 offset used by this instance (`BAR2_BASE` or `BAR2_BASE_RUNTIME`).
    bar2_base: u32,
    pages: Option<&'pages mut [u64; BAR2_SLOTS as usize]>,
}
impl Bar1Io<'_, '_> {
    fn pci(&self) -> *mut c_void {
        self.registers.pci_token()
    }
    fn note(&self, code: u32, value: u32) {
        unsafe { nv_rs_bringup_note(self.pci(), code, value) };
    }
    fn bar1_read(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let mut value = 0;
        match unsafe { nv_rs_pci_bar1_read32(self.pci(), u64::from(offset), &mut value) } {
            0 => Ok(value),
            _ => Err(NvStatus(0xffff)),
        }
    }
    fn bar1_write(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        match unsafe { nv_rs_pci_bar1_write32(self.pci(), u64::from(offset), value) } {
            0 => Ok(()),
            _ => Err(NvStatus(0xffff)),
        }
    }
    /// A word of framebuffer memory through the PRAMIN window, with the
    /// window register put back.
    fn pramin(&mut self, address: u64, store: Option<u32>) -> Result<u32, NvStatus> {
        let saved = self.registers.read32(PRAMIN_WINDOW_REGISTER)?;
        self.registers
            .write32(PRAMIN_WINDOW_REGISTER, (address >> 16) as u32)?;
        let offset = PRAMIN + (address & 0xffff) as u32;
        let outcome = match store {
            Some(value) => self.registers.write32(offset, value).map(|()| value),
            None => self.registers.read32(offset),
        };
        self.registers.write32(PRAMIN_WINDOW_REGISTER, saved)?;
        outcome
    }
}
fn bar1_deadline(default_us: u32) -> u64 {
    crate::clock::LinuxClock.monotonic_ns().saturating_add(u64::from(default_us) * 1000)
}

fn bar1_wait(deadline_ns: u64) -> NvStatus {
    if crate::clock::LinuxClock.monotonic_ns() < deadline_ns {
        NvStatus::OK
    } else {
        bar2_setup::TIMEOUT
    }
}

impl bar2_setup::Io for Bar1Io<'_, '_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let value = self.registers.read32(offset)?;
        if self.check_pri_reads {
            validate_pri_read(value)
        } else {
            Ok(value)
        }
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.registers.write32(offset, value)
    }
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        crate::bar2_io::read32(self.pci(), offset)
    }
    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        crate::bar2_io::write32(self.pci(), offset, value)
    }
    /// The mappings are uncached, so stores are not buffered.
    fn write_combine_flush(&mut self) {}
    fn timeout_start(&mut self, _wait: bar2_setup::Wait) {
        self.deadline_ns = bar1_deadline(self.default_us);
    }
    fn timeout_check(&mut self, _wait: bar2_setup::Wait) -> NvStatus {
        bar1_wait(self.deadline_ns)
    }
    /// Not used by the BAR1 module.
    fn l2_invalidate_evict(&mut self, _flags: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}
impl bar1_setup::Io for Bar1Io<'_, '_> {
    /// The original copies bytes; the same bytes go out as 32-bit stores.
    fn bar2_copy_to(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        if offset & 3 != 0 || bytes.len() & 3 != 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let len = u32::try_from(bytes.len()).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
        if offset.checked_add(len).is_none() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        for (index, word) in bytes.chunks_exact(4).enumerate() {
            let value = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            bar2_setup::Io::bar2_write32(self, offset + 4 * index as u32, value)?;
        }
        Ok(())
    }
    fn bar2_fill(&mut self, offset: u32, value: u8, bytes: u32) -> Result<(), NvStatus> {
        if offset & 3 != 0 || bytes & 3 != 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        if offset.checked_add(bytes).is_none() {
            return Err(NvStatus::INVALID_ARGUMENT);
        }
        let word = u32::from_le_bytes([value; 4]);
        let mut done = 0;
        while done < bytes {
            bar2_setup::Io::bar2_write32(self, offset + done, word)?;
            done += 4;
        }
        Ok(())
    }
    fn bar2_write64(&mut self, offset: u32, value: u64) -> Result<(), NvStatus> {
        bar2_setup::Io::bar2_write32(self, offset, value as u32)?;
        bar2_setup::Io::bar2_write32(self, offset + 4, (value >> 32) as u32)
    }
    /// The highest free page of the pool, which is what the heap gives for
    /// consecutive 4 KiB requests.
    fn allocate_level(&mut self, _: LevelRequest) -> Result<Result<u64, NvStatus>, NvStatus> {
        self.pool.allocate()
    }
    fn release_level(&mut self, address: u64) -> Result<(), NvStatus> {
        self.pool.release(address)
    }
    /// Offsets are handed out once and upwards; the entries are made sparse
    /// again at the end of the option.
    fn bar2_place(&mut self, address: u64, bytes: u32) -> Result<u32, NvStatus> {
        if u64::from(bytes) != PAGE || self.placed >= BAR2_SLOTS {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let offset = self.bar2_base + self.placed * PAGE as u32;
        if let Some(pages) = self.pages.as_mut() {
            pages[self.placed as usize] = address;
        }
        self.placed += 1;
        Ok(offset)
    }
    fn bar2_drop(&mut self, _offset: u32, _bytes: u32) -> Result<(), NvStatus> {
        Ok(())
    }
    fn bind_timeout_start(&mut self) {
        bar2_setup::Io::timeout_start(self, bar2_setup::Wait::Bind);
    }
    fn bind_timeout_check(&mut self) -> NvStatus {
        bar2_setup::Io::timeout_check(self, bar2_setup::Wait::Bind)
    }
}

/// The pages of this option from a fresh heap model: after the requests the
/// original holds at KernelBus PostLoad at the top of the internal heap
/// (the PMU instance block, then the PMU's six page levels), the three
/// BAR1 levels and five more pages, highest first.
fn pool(computed: &placement::Placement) -> Option<[u64; POOL]> {
    let mut heap = computed.heap_after_test().ok()?;
    placement::init_locked(
        &mut heap,
        placement::InitLockedRequests {
            wpr: None,
            wpr_shadow: false,
            pmu_instance_block: true,
            pmu_surface_bytes: None,
        },
    )
    .ok()?;
    let mut held = 0;
    while held < 6 {
        heap.allocate(placement::PAGE_LEVEL_REQUEST).ok()?;
        held += 1;
    }
    let levels = placement::bar1_levels(&mut heap).ok()?;
    let mut pages = [0u64; POOL];
    let mut index = 0;
    while index < POOL {
        pages[index] = if index < placement::BAR1_LEVELS {
            levels[index].address
        } else {
            heap.allocate(placement::PAGE_LEVEL_REQUEST).ok()?.address
        };
        // The module takes "the highest free page": the pool must descend.
        if index > 0 && pages[index] + PAGE != pages[index - 1] {
            return None;
        }
        index += 1;
    }
    Some(pages)
}

pub(crate) fn not_run(pci: *mut c_void) {
    unsafe { nv_rs_bringup_note(pci, NOTE_STAGE, STAGE_NOT_RUN) };
}

/// The proof: see the module text. Returns whether both MMU comparisons
/// were equal.
fn proof(io: &mut Bar1Io<'_, '_>, page: u64, bar2: u32) -> Result<bool, NvStatus> {
    let saved = io.pramin(page, None)?;
    let outcome = (|| -> Result<bool, NvStatus> {
        io.bar1_write(0, WORD_BAR1)?;
        bar2_setup::flush_bus(io).map_err(|_| bar2_setup::TIMEOUT)?;
        let through_bar2 = bar2_setup::Io::bar2_read32(io, bar2)?;
        io.note(NOTE_BAR1_TO_BAR2, through_bar2);
        let through_pramin = io.pramin(page, None)?;
        io.note(NOTE_BAR1_TO_PRAMIN, through_pramin);
        bar2_setup::Io::bar2_write32(io, bar2, WORD_BAR2)?;
        bar2_setup::flush_bus(io).map_err(|_| bar2_setup::TIMEOUT)?;
        let through_bar1 = io.bar1_read(0)?;
        io.note(NOTE_BAR2_TO_BAR1, through_bar1);
        io.pramin(page, Some(WORD_PRAMIN))?;
        let after_pramin = io.bar1_read(0)?;
        io.note(NOTE_PRAMIN_TO_BAR1, after_pramin);
        Ok(through_bar2 == WORD_BAR1 && through_bar1 == WORD_BAR2)
    })();
    let restored = io.pramin(page, Some(saved));
    match outcome {
        Ok(matched) => {
            restored?;
            Ok(matched)
        }
        Err(err) => Err(err),
    }
}

/// Runs the option on the bound BAR2 space of `plan`. `Ok` only when the
/// bind completed, both MMU comparisons were equal and the teardown
/// completed.
#[inline(never)]
pub(crate) fn run(
    guard: &mut LockedGpuRegisters,
    plan: &bar2_setup::Plan,
    computed: &placement::Placement,
    default_us: u32,
) -> Result<(), i32> {
    let pci = guard.pci_token();
    let note = |code, value| unsafe { nv_rs_bringup_note(pci, code, value) };
    let mut aperture = 0u64;
    let sized = unsafe { nv_rs_pci_bar1_bytes(pci, &mut aperture) };
    let pages = pool(computed);
    note(NOTE_APERTURE, (aperture >> 20) as u32);
    let (Some(pages), 0) = (pages, sized) else {
        note(NOTE_STAGE, STAGE_INPUTS | 1);
        note(NOTE_RESULT, RESULT_INPUTS);
        return Err(-95);
    };
    let before = guard.read(bar1_setup::BAR1_BLOCK)?;
    note(NOTE_BLOCK_BEFORE, before);
    let data_page = pages[POOL - 1];
    note(NOTE_DATA_PAGE, (data_page >> 12) as u32);
    let mut used = [false; POOL];
    // The last page is the proof's data page, never a level.
    used[POOL - 1] = true;
    let mut io = Bar1Io {
        registers: guard,
        check_pri_reads: false,
        default_us,
        deadline_ns: 0,
        pool: Bar1LevelPool { pages, used },
        placed: 0,
        bar2_base: BAR2_BASE,
        pages: None,
    };
    // The space lives in zeroed kernel storage: it is too large for a
    // stack frame of this module.
    let storage = Storage::zeroed(core::mem::size_of::<Space>())
        .filter(|storage| storage.aligned_for::<Space>());
    let Some(storage) = storage else {
        note(NOTE_STAGE, STAGE_INPUTS | 1);
        note(NOTE_RESULT, RESULT_INPUTS);
        return Err(-12);
    };
    // Every field of `Space` is an integer, a bool or an array of them and
    // the all-zero pattern is `Space::new` of zeroed inputs (core
    // `mmu::bar1_setup`, note above its structs); the storage is zeroed,
    // aligned, large enough, owned by this function and outlives `space`.
    let space = unsafe { &mut *storage.pointer.cast::<Space>().as_ptr() };
    // No registry override is read (the original's RMBar1ApertureSizeMB),
    // and the GV100 KernelBif properties +331 and +332 are 0, +350 is not
    // the BAR1 peer type on one GPU: the mailbox range is reserved.
    let inputs = space.set_inputs(bar1_setup::Inputs {
        aperture: bar1_setup::aperture_bytes(aperture, None),
        instance_block: computed.bar1_instance_block(),
        mailbox: bar1_setup::mailbox_reserved(false, false, 0),
    });
    if inputs.is_err() {
        note(NOTE_STAGE, STAGE_INPUTS | 1);
        note(NOTE_RESULT, RESULT_INPUTS);
        return Err(-95);
    }
    // Space::map / unmap issue NV_PFB_PRI_MMU_INVALIDATE with SYS_MEMBAR_TRUE
    // (0x8000_00c5), which requires a live sysmem flush page at 0x100c10 and
    // PCI bus mastering to complete on hardware. Program our own 32-bit DMA
    // flush page before enabling bus mastering, and restore both before
    // releasing the page.
    let Ok(mut dma) = (unsafe { LinuxDma::from_owned_pci(pci, 32) }) else {
        note(NOTE_STAGE, STAGE_INPUTS | 1);
        note(NOTE_RESULT, RESULT_INPUTS);
        return Err(-12);
    };
    let Ok(flush_backing) = dma.allocate(FLUSH_BYTES, PAGE) else {
        let _ = dma.close_in_place();
        note(NOTE_STAGE, STAGE_INPUTS | 1);
        note(NOTE_RESULT, RESULT_INPUTS);
        return Err(-12);
    };
    let Ok(flush_mapping) = dma.map(&flush_backing) else {
        let _ = dma.release(&flush_backing);
        let _ = dma.close_in_place();
        note(NOTE_STAGE, STAGE_INPUTS | 1);
        note(NOTE_RESULT, RESULT_INPUTS);
        return Err(-12);
    };
    let Ok(saved_flush) = io.registers.read32(FLUSH_ADDRESS_REGISTER) else {
        let _ = dma.unmap(&flush_backing, &flush_mapping);
        let _ = dma.release(&flush_backing);
        let _ = dma.close_in_place();
        note(NOTE_STAGE, STAGE_INPUTS | 1);
        note(NOTE_RESULT, RESULT_INPUTS);
        return Err(-5);
    };
    if io
        .registers
        .write32(
            FLUSH_ADDRESS_REGISTER,
            (flush_mapping.address >> FLUSH_ADDRESS_SHIFT) as u32,
        )
        .is_err()
    {
        let _ = dma.unmap(&flush_backing, &flush_mapping);
        let _ = dma.release(&flush_backing);
        let _ = dma.close_in_place();
        note(NOTE_STAGE, STAGE_INPUTS | 1);
        note(NOTE_RESULT, RESULT_INPUTS);
        return Err(-5);
    }
    let master_was_on = match io.registers.read32(PCI_COMMAND) {
        Ok(cmd) if cmd != u32::MAX => cmd & PCI_BUS_MASTER != 0,
        _ => {
            let _ = io.registers.write32(FLUSH_ADDRESS_REGISTER, saved_flush);
            let _ = dma.unmap(&flush_backing, &flush_mapping);
            let _ = dma.release(&flush_backing);
            let _ = dma.close_in_place();
            note(NOTE_STAGE, STAGE_INPUTS | 1);
            note(NOTE_RESULT, RESULT_INPUTS);
            return Err(-5);
        }
    };
    if !master_was_on && unsafe { nv_rs_pci_bus_master(pci, true) } != 0 {
        let _ = io.registers.write32(FLUSH_ADDRESS_REGISTER, saved_flush);
        let _ = dma.unmap(&flush_backing, &flush_mapping);
        let _ = dma.release(&flush_backing);
        let _ = dma.close_in_place();
        note(NOTE_STAGE, STAGE_INPUTS | 1);
        note(NOTE_RESULT, RESULT_INPUTS);
        return Err(-5);
    }
    let mut result = RESULT_PASS;
    // KernelBus InitLocked tail: the instance block's zero fill.
    let zeroed = space.instance_block_zero(&mut io, plan);
    note(NOTE_STAGE, STAGE_ZERO | u32::from(zeroed.is_err()));
    let initialized = match zeroed {
        Ok(()) => space.init(&mut io, plan),
        Err(status) => Err(status),
    };
    note(
        NOTE_INIT,
        match initialized {
            Ok(status) => status.0,
            Err(status) => failure(status),
        },
    );
    note(
        NOTE_STAGE,
        STAGE_INIT | u32::from(initialized != Ok(NvStatus::OK)),
    );
    if let Some(root) = space.root() {
        note(NOTE_ROOT, (root >> 12) as u32);
    }
    if let Ok(block) = io.registers.read32(bar1_setup::BAR1_BLOCK) {
        note(NOTE_BLOCK, block);
    }
    if let Ok(status) = io.registers.read32(bar1_setup::BIND_STATUS) {
        note(NOTE_BIND_STATUS, status);
    }
    if initialized != Ok(NvStatus::OK) {
        result = RESULT_INIT;
    }
    let mut mapped = None;
    if result == RESULT_PASS {
        let outcome = space.map(
            &mut io,
            plan,
            Mapping {
                address: data_page,
                bytes: PAGE,
                page: PageSize::Small,
                downward: false,
                read_only: false,
            },
        );
        match outcome {
            Ok(Ok(va)) => {
                note(NOTE_MAP, (va >> 12) as u32);
                mapped = Some(va);
            }
            Ok(Err(status)) => note(NOTE_MAP, 0x4000_0000 | status.0),
            Err(status) => note(NOTE_MAP, failure(status)),
        }
        note(NOTE_STAGE, STAGE_MAP | u32::from(mapped.is_none()));
        if mapped.is_none() {
            result = RESULT_MAP;
        }
    }
    if let Some(va) = mapped {
        // The same page at a BAR2 offset, and the CPU mapping of the BAR1
        // address.
        let compared = bar1_setup::Io::bar2_place(&mut io, data_page, PAGE as u32)
            .and_then(|offset| {
                let entry =
                    bar2_setup::page_entry(data_page).map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                let at = plan
                    .entry_offset(u64::from(offset))
                    .map_err(|_| NvStatus::INVALID_ARGUMENT)?;
                bar1_setup::Io::bar2_write64(&mut io, at, entry)?;
                bar2_setup::flush_page_read(&mut io, plan).map_err(|_| bar2_setup::TIMEOUT)?;
                bar2_setup::invalidate_bar(&mut io, plan).map_err(|_| bar2_setup::TIMEOUT)?;
                Ok(offset)
            })
            .and_then(|offset| {
                match unsafe { nv_rs_pci_bar1_map(pci, va, PAGE) } {
                    0 => {}
                    _ => return Err(NvStatus(0xffff)),
                }
                let outcome = proof(&mut io, data_page, offset);
                unsafe { nv_rs_pci_bar1_unmap(pci) };
                outcome
            });
        note(NOTE_STAGE, STAGE_PROOF | u32::from(compared != Ok(true)));
        if compared != Ok(true) {
            result = RESULT_COMPARE;
        }
        let unmapped = space.unmap(&mut io, plan, va);
        note(
            NOTE_UNMAP,
            match unmapped {
                Ok(status) => status.0,
                Err(status) => failure(status),
            },
        );
        note(
            NOTE_STAGE,
            STAGE_UNMAP | u32::from(unmapped != Ok(NvStatus::OK)),
        );
        if unmapped != Ok(NvStatus::OK) && result == RESULT_PASS {
            result = RESULT_TEARDOWN;
        }
    }
    // KernelBus PreUnload: the space, when one exists, then the unbind. The
    // unbind is attempted whatever happened before.
    if space.needs_destroy() {
        let destroyed = space.destroy(&mut io, plan);
        note(
            NOTE_DESTROY,
            match destroyed {
                Ok(()) => 0,
                Err(status) => failure(status),
            },
        );
        note(NOTE_STAGE, STAGE_DESTROY | u32::from(destroyed.is_err()));
        if destroyed.is_err() && result == RESULT_PASS {
            result = RESULT_TEARDOWN;
        }
    }
    let unbound = bar1_setup::unbind(&mut io);
    space.unbound();
    note(NOTE_STAGE, STAGE_UNBIND | u32::from(unbound.is_err()));
    match io.registers.read32(bar1_setup::BAR1_BLOCK) {
        Ok(block) => {
            note(NOTE_BLOCK_AFTER, block);
            if block & bar1_setup::BAR1_BLOCK_ENABLE != 0 && result == RESULT_PASS {
                result = RESULT_TEARDOWN;
            }
        }
        Err(status) => note(NOTE_BLOCK_AFTER, failure(status)),
    }
    if unbound.is_err() && result == RESULT_PASS {
        result = RESULT_TEARDOWN;
    }
    // The BAR2 entries of this option become sparse again.
    let mut slot = 0;
    let mut cleaned = Ok(());
    while slot < io.placed {
        let offset = u64::from(BAR2_BASE) + u64::from(slot) * PAGE;
        if let Ok(at) = plan.entry_offset(offset) {
            if let Err(status) = bar1_setup::Io::bar2_write64(&mut io, at, bar2_setup::SPARSE_PTE) {
                cleaned = Err(status);
            }
        }
        slot += 1;
    }
    if io.placed != 0 {
        let flushed = bar2_setup::flush_page_read(&mut io, plan)
            .and_then(|()| bar2_setup::invalidate_bar(&mut io, plan));
        if flushed.is_err() {
            cleaned = Err(bar2_setup::TIMEOUT);
        }
    }
    if cleaned.is_err() && result == RESULT_PASS {
        result = RESULT_TEARDOWN;
    }
    let mastering_quiesced = if !master_was_on {
        let rc = unsafe { nv_rs_pci_bus_master(pci, false) };
        rc == 0
    } else {
        true
    };
    let flush_restored = io
        .registers
        .write32(FLUSH_ADDRESS_REGISTER, saved_flush)
        .is_ok();
    if (!mastering_quiesced || !flush_restored) && result == RESULT_PASS {
        result = RESULT_TEARDOWN;
    }
    if mastering_quiesced && flush_restored {
        let _ = dma.unmap(&flush_backing, &flush_mapping);
        let _ = dma.release(&flush_backing);
        let _ = dma.close_in_place();
    }
    // Otherwise `dma` drops open: `LinuxDma::drop` logs the leak and retains the
    // mapping, backing page, and PCI lease rather than freeing DMA memory the
    // device may still reach.
    note(NOTE_RESULT, result);
    if result == RESULT_PASS {
        Ok(())
    } else {
        Err(-5)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum RuntimeHoldError {
    Startup(i32),
    Retirement(RuntimeRetirement),
}

#[derive(Clone, Copy)]
pub(crate) struct RuntimeRetirement {
    pub(crate) startup: Result<(), i32>,
    pub(crate) error: i32,
    pub(crate) slot: usize,
}

#[cfg(not(nv_rs_edu_guest))]
struct RuntimeHoldState {
    space: Space,
    plan: bar2_setup::Plan,
    pages: [u64; BAR2_SLOTS as usize],
    bar2_disable_pending: bool,
    pool: Bar1LevelPool,
    mapped_va: Option<u64>,
    saved_pramin_window: Option<u32>,
    default_us: u32,
    flush: Option<RuntimeFlush>,
}

#[cfg(not(nv_rs_edu_guest))]
pub(crate) struct DeferredRuntimeHold(Storage);

#[cfg(not(nv_rs_edu_guest))]
impl DeferredRuntimeHold {
    #[inline(never)]
    fn new(plan: &bar2_setup::Plan, default_us: u32) -> Option<Self> {
        let storage = Storage::zeroed(size_of::<RuntimeHoldState>())
            .filter(|storage| storage.aligned_for::<RuntimeHoldState>())?;
        let state = storage.pointer.cast::<RuntimeHoldState>().as_ptr();
        unsafe {
            addr_of_mut!((*state).plan).write(*plan);
            addr_of_mut!((*state).mapped_va).write(None);
            addr_of_mut!((*state).saved_pramin_window).write(None);
            addr_of_mut!((*state).default_us).write(default_us);
            addr_of_mut!((*state).flush).write(None);
        }
        Some(Self(storage))
    }

    fn state(&mut self) -> &mut RuntimeHoldState {
        unsafe { self.0.pointer.cast::<RuntimeHoldState>().as_mut() }
    }

    #[inline(never)]
    pub(crate) fn finish_deferred_runtime_hold(
        &mut self,
        pci: *mut c_void,
        retire_engine: impl FnOnce() -> bool,
    ) -> Result<(), i32> {
        let state = self.state();
        if let Some(flush) = state.flush.as_mut() {
            let command = pci_read32_checked(pci, u64::from(PCI_COMMAND)).map_err(|_| -5)?;
            if command == u32::MAX {
                return Err(-5);
            }
            if command & PCI_BUS_MASTER != 0 {
                flush.master_was_on = true;
                flush.retire_disabled_master = false;
            } else if !flush.retire_disabled_master {
                flush.master_was_on = false;
            }
        }
        state.retire_flush(pci)?;
        let mut io = PraminBar1Io {
            pci,
            pages: &state.pages,
            pool: &mut state.pool,
            saved_window: &mut state.saved_pramin_window,
            default_us: state.default_us,
            deadline_ns: 0,
        };
        if state.bar2_disable_pending {
            bar2_setup::unbind_checked(&mut io).map_err(|_| -5)?;
            state.bar2_disable_pending = false;
        }
        state.space.release_failed_init_levels_after_bar2_retirement(&mut io).map_err(|_| -5)?;
        if !state.space.is_bound() && !state.space.needs_destroy() {
            return retire_engine().then_some(()).ok_or(-16);
        }
        let flush = state.flush.insert(RuntimeFlush::new(pci)?);
        let result = flush.program(pci).and_then(|()| {
            io.restore_window().map_err(|_| -5)?;
            if !retire_engine() {
                return Err(-16);
            }
            release_runtime_space(&mut state.space, &mut state.mapped_va, &state.plan, &mut io)
                .map_err(|_| -5)
        });
        state.retire_flush(pci)?;
        result
    }

    pub(crate) fn confirm_bar2_disabled(&mut self) {
        self.state().bar2_disable_pending = false;
    }

    #[cfg(test)]
    pub(crate) fn require_bar2_disable_for_test(&mut self) {
        self.state().bar2_disable_pending = true;
    }

    #[cfg(test)]
    pub(crate) fn mapped_va_for_test(&mut self) -> Option<u64> {
        self.state().mapped_va
    }

    #[cfg(test)]
    pub(crate) fn seed_programmed_flush_for_test(
        &mut self,
        pci: *mut c_void,
        previous: u32,
        master_was_on: bool,
    ) {
        let mut flush = RuntimeFlush::new(pci).unwrap();
        flush.previous = previous;
        flush.master_was_on = master_was_on;
        flush.programmed = true;
        self.state().flush = Some(flush);
    }

    pub(crate) fn retire_removed(&mut self) {
        if let Some(flush) = self.state().flush.as_mut() {
            // The PCI owner has drained DMA and retains the device until this context closes.
            let _ = unsafe { flush.dma.force_close() };
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
impl RuntimeHoldState {
    fn retire_flush(&mut self, pci: *mut c_void) -> Result<(), i32> {
        if let Some(flush) = self.flush.as_mut() {
            flush.retire(pci)?;
            self.flush = None;
        }
        Ok(())
    }
}

#[cfg(not(nv_rs_edu_guest))]
impl Drop for DeferredRuntimeHold {
    fn drop(&mut self) {
        unsafe { core::ptr::drop_in_place(self.0.pointer.cast::<RuntimeHoldState>().as_ptr()) };
    }
}

#[cfg(not(nv_rs_edu_guest))]
struct RuntimeFlush {
    dma: LinuxDma,
    backing: Option<Backing>,
    mapping: Option<DeviceMapping>,
    previous: u32,
    master_was_on: bool,
    retire_disabled_master: bool,
    programmed: bool,
}

#[cfg(not(nv_rs_edu_guest))]
impl RuntimeFlush {
    #[inline(never)]
    fn new(pci: *mut c_void) -> Result<Self, i32> {
        let previous = read_pri32(pci, FLUSH_ADDRESS_REGISTER).map_err(|_| -5)?;
        let command = pci_read32_checked(pci, u64::from(PCI_COMMAND)).map_err(|_| -5)?;
        if command == u32::MAX {
            return Err(-5);
        }
        let mut dma = unsafe { LinuxDma::from_owned_pci(pci, 32) }.map_err(|e| e.0)?;
        let backing = match dma.allocate(FLUSH_BYTES, PAGE) {
            Ok(backing) => backing,
            Err(error) => {
                dma.close_in_place().map_err(|e| e.0)?;
                return Err(error.0);
            }
        };
        let mapping = match dma.map(&backing) {
            Ok(mapping) => mapping,
            Err(error) => {
                dma.release(&backing).map_err(|e| e.0)?;
                dma.close_in_place().map_err(|e| e.0)?;
                return Err(error.0);
            }
        };
        Ok(Self {
            dma,
            backing: Some(backing),
            mapping: Some(mapping),
            previous,
            master_was_on: command & PCI_BUS_MASTER != 0,
            retire_disabled_master: false,
            programmed: false,
        })
    }

    fn program(&mut self, pci: *mut c_void) -> Result<(), i32> {
        let address = self.mapping.ok_or(-5)?.address;
        let reg = u64::from(FLUSH_ADDRESS_REGISTER);
        let value = (address >> FLUSH_ADDRESS_SHIFT) as u32;
        self.programmed = true;
        pci_write32_checked(pci, reg, value).map_err(|_| -5)?;
        if pci_read32_checked(pci, reg) != Ok(value) {
            return Err(-5);
        }
        if !self.master_was_on {
            let error = unsafe { nv_rs_pci_bus_master(pci, true) };
            if error != 0 {
                return Err(error);
            }
        }
        Ok(())
    }

    fn disable_bus_master(pci: *mut c_void) -> i32 {
        let rc = unsafe { nv_rs_pci_bus_master(pci, false) };
        #[cfg(all(test, not(nv_rs_edu_guest)))]
        if rc == 0 && take_fail_bus_master_disable_after_clear() {
            return -16;
        }
        rc
    }

    #[inline(never)]
    fn retire(&mut self, pci: *mut c_void) -> Result<(), i32> {
        if self.programmed {
            self.retire_disabled_master = true;
            let error = Self::disable_bus_master(pci);
            if error != 0 {
                return Err(error);
            }
            let reg = u64::from(FLUSH_ADDRESS_REGISTER);
            pci_write32_checked(pci, reg, self.previous).map_err(|_| -5)?;
            if read_pri32(pci, FLUSH_ADDRESS_REGISTER) != Ok(self.previous) {
                return Err(-5);
            }
            if self.master_was_on {
                let error = unsafe { nv_rs_pci_bus_master(pci, true) };
                if error != 0 {
                    return Err(error);
                }
            }
            self.retire_disabled_master = false;
            self.programmed = false;
        }
        if let Some(backing) = self.backing {
            if let Some(mapping) = self.mapping {
                self.dma.unmap(&backing, &mapping).map_err(|e| e.0)?;
                self.mapping = None;
            }
            self.dma.release(&backing).map_err(|e| e.0)?;
            self.backing = None;
        }
        self.dma.close_in_place().map_err(|e| e.0)
    }
}

#[cfg(not(nv_rs_edu_guest))]
struct PraminBar1Io<'a> {
    pci: *mut c_void,
    pages: &'a [u64; BAR2_SLOTS as usize],
    pool: &'a mut Bar1LevelPool,
    saved_window: &'a mut Option<u32>,
    default_us: u32,
    deadline_ns: u64,
}

#[cfg(not(nv_rs_edu_guest))]
impl PraminBar1Io<'_> {
    fn restore_window(&mut self) -> Result<(), NvStatus> {
        if let Some(saved) = *self.saved_window {
            pci_write32_checked(self.pci, u64::from(PRAMIN_WINDOW_REGISTER), saved)?;
            *self.saved_window = None;
        }
        Ok(())
    }

    fn write_words(&mut self, offset: u32, words: impl Iterator<Item = u32>) -> Result<(), NvStatus> {
        let relative = offset.checked_sub(BAR2_BASE_RUNTIME).ok_or(NvStatus::INVALID_ARGUMENT)?;
        let page = self.pages.get((u64::from(relative) / PAGE) as usize).ok_or(NvStatus::INVALID_ARGUMENT)?;
        let window = u64::from(PRAMIN_WINDOW_REGISTER);
        if self.saved_window.is_none() {
            *self.saved_window = Some(read_pri32(self.pci, PRAMIN_WINDOW_REGISTER)?);
        }
        let address = page + (u64::from(relative) % PAGE);
        let start = u64::from(PRAMIN) + (address & 0xffff);
        let written = (|| {
            pci_write32_checked(self.pci, window, (address >> 16) as u32)?;
            for (i, word) in words.enumerate() {
                pci_write32_checked(self.pci, start + 4 * i as u64, word)?;
            }
            Ok(())
        })();
        written.and(self.restore_window())
    }
}

fn validate_pri_read(value: u32) -> Result<u32, NvStatus> {
    if value == u32::MAX || value >> 20 == 0xbad {
        return Err(nv_rs_core::rmapi::status::INVALID_STATE);
    }
    Ok(value)
}

#[cfg(not(nv_rs_edu_guest))]
fn read_pri32(pci: *mut c_void, offset: u32) -> Result<u32, NvStatus> {
    validate_pri_read(pci_read32_checked(pci, u64::from(offset))?)
}

#[cfg(not(nv_rs_edu_guest))]
impl bar2_setup::Io for PraminBar1Io<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        read_pri32(self.pci, offset)
    }

    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        pci_write32_checked(self.pci, u64::from(offset), value)
    }

    fn bar2_read32(&mut self, _offset: u32) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }

    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.write_words(offset, core::iter::once(value))
    }

    fn write_combine_flush(&mut self) {}

    fn timeout_start(&mut self, _wait: bar2_setup::Wait) {
        self.deadline_ns = bar1_deadline(self.default_us);
    }

    fn timeout_check(&mut self, _wait: bar2_setup::Wait) -> NvStatus {
        bar1_wait(self.deadline_ns)
    }

    fn l2_invalidate_evict(&mut self, _flags: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

#[cfg(not(nv_rs_edu_guest))]
impl bar1_setup::Io for PraminBar1Io<'_> {
    fn flush_posted_writes(&mut self, _plan: &bar2_setup::Plan) -> Result<(), NvStatus> {
        bar2_setup::flush_bus(self).map_err(bar2_setup::status)
    }

    fn bar2_copy_to(&mut self, offset: u32, bytes: &[u8]) -> Result<(), NvStatus> {
        self.write_words(offset, bytes.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes))
    }

    fn bar2_fill(&mut self, offset: u32, value: u8, bytes: u32) -> Result<(), NvStatus> {
        self.write_words(offset, core::iter::repeat_n(u32::from_le_bytes([value; 4]), (bytes / 4) as usize))
    }

    fn bar2_write64(&mut self, offset: u32, value: u64) -> Result<(), NvStatus> {
        self.write_words(offset, [value as u32, (value >> 32) as u32].into_iter())
    }

    fn allocate_level(&mut self, _request: LevelRequest) -> Result<Result<u64, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }

    fn release_level(&mut self, address: u64) -> Result<(), NvStatus> {
        self.pool.release(address)
    }

    fn bar2_place(&mut self, _address: u64, _bytes: u32) -> Result<u32, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }

    fn bar2_drop(&mut self, _offset: u32, _bytes: u32) -> Result<(), NvStatus> {
        Ok(())
    }

    fn bind_timeout_start(&mut self) {
        bar2_setup::Io::timeout_start(self, bar2_setup::Wait::Bind);
    }

    fn bind_timeout_check(&mut self) -> NvStatus {
        bar2_setup::Io::timeout_check(self, bar2_setup::Wait::Bind)
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn release_runtime_space(
    space: &mut Space,
    mapped_va: &mut Option<u64>,
    plan: &bar2_setup::Plan,
    io: &mut impl bar1_setup::Io,
) -> Result<(), NvStatus> {
    if let Some(va) = *mapped_va {
        space.unmap_checked(io, plan, va)?;
        *mapped_va = None;
    }
    if space.needs_destroy() {
        space.destroy_checked(io, plan)?;
    }
    Ok(())
}

#[cfg(not(nv_rs_edu_guest))]
fn clear_runtime_bar2_slots(io: &mut Bar1Io<'_, '_>, plan: &bar2_setup::Plan) -> Result<(), NvStatus> {
    let mut result = Ok(());
    for slot in 0..io.placed {
        let offset = u64::from(BAR2_BASE_RUNTIME) + u64::from(slot) * PAGE;
        let cleared = plan.entry_offset(offset).map_err(bar2_setup::status).and_then(|at| {
            bar1_setup::Io::bar2_write64(io, at, bar2_setup::SPARSE_PTE)
        });
        result = result.and(cleared);
    }
    if io.placed != 0 {
        let flushed = bar2_setup::flush_page_read(io, plan)
            .and_then(|()| bar2_setup::invalidate_bar(io, plan))
            .map_err(bar2_setup::status);
        result = result.and(flushed);
    }
    result
}

/// Persistent BAR1 bring-up + runtime hold inside Level 9 (`runtime_engines=1`).
/// Uses BAR2 offsets starting at `0x10_0000` (1 MiB) so PMU's low BAR2 mappings
/// remain untouched. Maps a 128 MiB 1:1 identity window (`0..0x0800_0000`) with
/// 2 MiB huge pages so CPU `mmap` of `0x40` VRAM allocations works directly.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
pub(crate) fn run_runtime_hold(
    guard: &mut LockedGpuRegisters,
    plan: &bar2_setup::Plan,
    computed: &placement::Placement,
    default_us: u32,
    main_ctx_size: u64,
    nvlink_ready: bool,
    golden: &nv_rs_core::gpu::gr_golden::GoldenRegions<'_>,
    on_gr_reset: &mut dyn FnMut(&mut LockedGpuRegisters) -> bool,
    on_tick: &mut dyn FnMut(&mut LockedGpuRegisters),
    on_hshub_update: &mut dyn FnMut(&mut LockedGpuRegisters, u32, u32, u32, u32) -> bool,
) -> Result<(), RuntimeHoldError> {
    const IDENTITY_BYTES: u64 = 0x7fe0_0000; // 2 GiB - 2 MiB (4 PDE0s starting at VA 0x20_0000)
    let pci = guard.pci_token();
    let mut aperture = 0u64;
    if unsafe { nv_rs_pci_bar1_bytes(pci, &mut aperture) } != 0 || aperture == 0 {
        return Err(RuntimeHoldError::Startup(-19));
    }
    let Some(pages) = pool(computed) else {
        return Err(RuntimeHoldError::Startup(-95));
    };
    let Some(mut hold) = DeferredRuntimeHold::new(plan, default_us) else {
        return Err(RuntimeHoldError::Startup(-12));
    };
    let state = hold.state();
    let space = &mut state.space;
    let mut io = Bar1Io {
        registers: guard,
        check_pri_reads: true,
        default_us,
        deadline_ns: 0,
        pool: Bar1LevelPool { pages, used: [false; POOL] },
        placed: 0,
        bar2_base: BAR2_BASE_RUNTIME,
        pages: Some(&mut state.pages),
    };
    let inputs = space.set_inputs(bar1_setup::Inputs {
        aperture: bar1_setup::aperture_bytes(aperture, None),
        instance_block: computed.bar1_instance_block(),
        mailbox: bar1_setup::mailbox_reserved(false, false, 0),
    });
    if inputs.is_err() {
        return Err(RuntimeHoldError::Startup(-5));
    }
    let slot = unsafe { crate::rmapi_node::reserve_runtime_bar1(pci) }.map_err(RuntimeHoldError::Startup)?;
    let initialized = space.instance_block_zero_checked(&mut io, plan)
        .and_then(|()| space.init_checked(&mut io, plan));
    let (started, startup) = if initialized == Ok(NvStatus::OK) {
        let clamped_vram = nv_rs_core::mmu::vram::clamp_vram_bytes(
            computed.usable,
            crate::adapter_start::effective_vram_limit_mb(pci),
        );
        let (_, _, video_last) = crate::rmapi_engine::gv100_vram_window(clamped_vram);
        let use_dynamic =
            nv_rs_core::mmu::bar1_dynamic::should_use_dynamic_bar1(aperture, video_last);
        // When PCI BAR1 is smaller than usable VRAM (Quadro GV100 256 MiB / 32 GiB, TITAN V
        // 256 MiB / 12 GiB), leave `Space::init`'s sparse BAR1 page tables untouched for
        // `LiveEngine::init_dynamic_bar1` (`kbusInitBar1_GM107` / `kbusMapFbAperture_GM107`).
        // On full-aperture Tesla V100 boards, keep the 2 MiB huge-page 1:1 VRAM identity map.
        let map_bytes = if use_dynamic {
            0
        } else {
            IDENTITY_BYTES.min(aperture.saturating_sub(0x40_0000)) & !0x1f_ffff
        };
        let mapped = if map_bytes != 0 {
            space
                .map(
                    &mut io,
                    plan,
                    Mapping {
                        address: 0,
                        bytes: map_bytes,
                        page: PageSize::Huge,
                        downward: false,
                        read_only: false,
                    },
                )
                .ok()
                .and_then(Result::ok)
        } else {
            None
        };
        if !use_dynamic {
            io.note(NOTE_MAP, mapped.map_or(u32::MAX, |va| (va >> 12) as u32));
        }
        let startup = unsafe {
            crate::rmapi_node::activate_runtime(
                pci,
                main_ctx_size,
                mapped.unwrap_or(0),
                if mapped.is_some() { map_bytes } else { 0 },
                use_dynamic,
                computed.usable,
                nvlink_ready,
                golden,
                plan,
            )
        };
        let startup = startup.and_then(|()| unsafe {
            loop {
                match nv_rs_runtime_park_wait(pci) {
                    0 => break Ok(()),
                    error if error < 0 => break Err(error),
                    1 => {
                        let ok = on_gr_reset(io.registers);
                        nv_rs_runtime_gr_reset_complete(pci, if ok { 0 } else { -5 });
                        #[cfg(not(nv_rs_edu_guest))]
                        crate::rmapi_engine::notify_gr_reset_complete(pci);
                    }
                    3 => {
                        let mut cfg = [0u32; 4];
                        nv_rs_runtime_hshub_get_args(pci, cfg.as_mut_ptr());
                        let ok = on_hshub_update(io.registers, cfg[0], cfg[1], cfg[2], cfg[3]);
                        nv_rs_runtime_hshub_complete(pci, if ok { 0 } else { -5 });
                    }
                    _ => {
                        on_tick(io.registers);
                    }
                }
            }
        });
        state.mapped_va = mapped;
        (true, startup)
    } else {
        (false, Err(-5))
    };
    let mut io = Bar1Io { pages: None, ..io };
    let retirement = if started {
        unsafe { crate::rmapi_node::deactivate_runtime(pci) }
    } else {
        Ok(())
    };
    let cleanup = retirement.and_then(|()| {
        release_runtime_space(&mut state.space, &mut state.mapped_va, plan, &mut io).map_err(|_| -5)
    });
    let slots = clear_runtime_bar2_slots(&mut io, plan);
    let slots = slots.and_then(|()| state.space.release_failed_init_levels_after_bar2_retirement(&mut io));
    for i in 0..POOL {
        state.pool.pages[i] = io.pool.pages[i];
        state.pool.used[i] = io.pool.used[i];
    }
    let result = compose_runtime_hold_result(
        startup,
        cleanup,
        slots,
        slot,
        |error| io.note(NOTE_RUNTIME_DEACTIVATE, error as u32),
        |status| io.note(NOTE_DESTROY, failure(status)),
    );
    let deferred = if matches!(result, Err(RuntimeHoldError::Retirement(_))) {
        state.bar2_disable_pending = true;
        Some(hold)
    } else {
        None
    };
    unsafe { crate::rmapi_node::complete_runtime_bar1(slot, deferred) };
    result
}

#[cfg(not(nv_rs_edu_guest))]
fn compose_runtime_hold_result(
    startup: Result<(), i32>,
    cleanup: Result<(), i32>,
    slots: Result<(), NvStatus>,
    slot: usize,
    mut on_cleanup_err: impl FnMut(i32),
    mut on_slots_err: impl FnMut(NvStatus),
) -> Result<(), RuntimeHoldError> {
    if let Err(error) = cleanup {
        on_cleanup_err(error);
        if let Err(status) = slots {
            on_slots_err(status);
        }
        return Err(RuntimeHoldError::Retirement(RuntimeRetirement { startup, error, slot }));
    }
    if let Err(status) = slots {
        on_slots_err(status);
        return Err(RuntimeHoldError::Retirement(RuntimeRetirement { startup, error: -5, slot }));
    }
    startup.map_err(RuntimeHoldError::Startup)
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
std::thread_local! {
    static TEST_FAIL_DISABLE_MASTER_AFTER_CLEAR: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) fn set_fail_bus_master_disable_after_clear_for_test(fail: bool) {
    TEST_FAIL_DISABLE_MASTER_AFTER_CLEAR.with(|cell| cell.set(fail));
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
fn take_fail_bus_master_disable_after_clear() -> bool {
    TEST_FAIL_DISABLE_MASTER_AFTER_CLEAR.with(|cell| cell.replace(false))
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
pub(crate) fn runtime_hold_fixture() -> (DeferredRuntimeHold, u64, u64) {
    use bar2_setup::Wait;

    struct Staging<'a> {
        pages: &'a mut [u64; BAR2_SLOTS as usize],
        placed: u32,
    }

    impl bar2_setup::Io for Staging<'_> {
        fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
            Ok(if offset == 0x100c80 { 0x18000 } else { 0 })
        }
        fn write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { Ok(()) }
        fn bar2_read32(&mut self, _: u32) -> Result<u32, NvStatus> { Ok(0) }
        fn bar2_write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { Ok(()) }
        fn write_combine_flush(&mut self) {}
        fn timeout_start(&mut self, _: Wait) {}
        fn timeout_check(&mut self, _: Wait) -> NvStatus { bar2_setup::TIMEOUT }
        fn l2_invalidate_evict(&mut self, _: u32) -> Result<(), NvStatus> { Ok(()) }
    }

    impl bar1_setup::Io for Staging<'_> {
        fn bar2_copy_to(&mut self, _: u32, _: &[u8]) -> Result<(), NvStatus> { Ok(()) }
        fn bar2_fill(&mut self, _: u32, _: u8, _: u32) -> Result<(), NvStatus> { Ok(()) }
        fn bar2_write64(&mut self, _: u32, _: u64) -> Result<(), NvStatus> { Ok(()) }
        fn allocate_level(&mut self, _: LevelRequest) -> Result<Result<u64, NvStatus>, NvStatus> {
            Ok(Ok(0x20_0000 + u64::from(self.placed) * PAGE))
        }
        fn release_level(&mut self, _: u64) -> Result<(), NvStatus> { Ok(()) }
        fn bar2_place(&mut self, address: u64, bytes: u32) -> Result<u32, NvStatus> {
            assert_eq!(u64::from(bytes), PAGE);
            let offset = BAR2_BASE_RUNTIME + self.placed * bytes;
            self.pages[self.placed as usize] = address;
            self.placed += 1;
            Ok(offset)
        }
        fn bar2_drop(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { Ok(()) }
        fn bind_timeout_start(&mut self) {}
        fn bind_timeout_check(&mut self) -> NvStatus { bar2_setup::TIMEOUT }
    }

    let plan = bar2_setup::Plan::new(bar2_setup::Inputs {
        visible_limit: 0x1ff_ffff,
        hidden_base: 0x200_0000,
        hidden_limit: 0xa09_0fff,
        rm_aperture_limit: 0xff_ffff,
        reserved_base: 0x7_fffa_0000,
        default_window: 0x7_fff0_0000,
        flush_page: 0x7_fdf7_f000,
        verify_page: 0x7_fdf7_e000,
    }).unwrap();
    let mut hold = DeferredRuntimeHold::new(&plan, 0).unwrap();
    let state = hold.state();
    state.space.set_inputs(bar1_setup::Inputs {
        aperture: 0x1000_0000,
        instance_block: 0x10_0000,
        mailbox: true,
    }).unwrap();
    let mut io = Staging { pages: &mut state.pages, placed: 0 };
    state.space.instance_block_zero(&mut io, &plan).unwrap();
    assert_eq!(state.space.init(&mut io, &plan), Ok(NvStatus::OK));
    let va = state.space.map(&mut io, &plan, Mapping {
        address: 0x40_0000,
        bytes: PageSize::Huge.bytes(),
        page: PageSize::Huge,
        downward: false,
        read_only: false,
    }).unwrap().unwrap();
    state.mapped_va = Some(va);
    let placed = io.placed as usize;
    for (index, &page) in state.pages[1..placed].iter().enumerate() {
        state.pool.pages[index] = page;
        state.pool.used[index] = true;
    }
    let pte = state.pages[4] + (va >> 21) * 16;
    let root = state.space.root().unwrap();
    (hold, pte, root)
}

#[cfg(all(test, not(nv_rs_edu_guest)))]
mod runtime_hold_tests {
    use super::*;

    unsafe extern "C" {
        fn fixture_pci_create() -> *mut c_void;
        fn fixture_pci_close(pci: *mut c_void) -> i32;
        fn fixture_fault_size_lock() -> i32;
        fn fixture_fault_size_unlock();
        fn fixture_register_accesses() -> u32;
        fn fixture_vram_enable(scrub: bool);
        fn fixture_vram_disable();
        fn fixture_vram_window_value() -> u32;
        fn fixture_vram_word(physical: u64) -> u32;
    }

    #[test]
    fn bar2_slot_cleanup_failure_reports_retirement_error_and_keeps_diagnostic_eligible() {
        // Case 1: Outer cleanup succeeded, BAR2 slot cleanup failed -> Retirement(-5) + NOTE_DESTROY.
        let mut cleanup_note = None;
        let mut slots_note = None;
        let res = compose_runtime_hold_result(
            Ok(()),
            Ok(()),
            Err(bar2_setup::TIMEOUT),
            0,
            |err| cleanup_note = Some(err),
            |st| slots_note = Some(failure(st)),
        );
        assert!(matches!(
            res,
            Err(RuntimeHoldError::Retirement(RuntimeRetirement { startup: Ok(()), error: -5, slot: 0 }))
        ));
        assert_eq!(cleanup_note, None);
        assert_eq!(slots_note, Some(failure(bar2_setup::TIMEOUT)));

        // Case 2: Outer cleanup succeeded, BAR2 slot cleanup succeeded, startup failed ->
        // Startup error (so BAR1 diagnostic stays eligible).
        let mut cleanup_note = None;
        let mut slots_note = None;
        let res = compose_runtime_hold_result(
            Err(-19),
            Ok(()),
            Ok(()),
            0,
            |err| cleanup_note = Some(err),
            |st| slots_note = Some(failure(st)),
        );
        assert!(matches!(res, Err(RuntimeHoldError::Startup(-19))));
        assert_eq!(cleanup_note, None);
        assert_eq!(slots_note, None);

        // Case 3: Outer cleanup succeeded, BAR2 slot cleanup failed, startup also failed ->
        // Retirement preserving startup error + error -5.
        let mut cleanup_note = None;
        let mut slots_note = None;
        let res = compose_runtime_hold_result(
            Err(-19),
            Ok(()),
            Err(NvStatus::INVALID_ARGUMENT),
            0,
            |err| cleanup_note = Some(err),
            |st| slots_note = Some(failure(st)),
        );
        assert!(matches!(
            res,
            Err(RuntimeHoldError::Retirement(RuntimeRetirement { startup: Err(-19), error: -5, slot: 0 }))
        ));
        assert_eq!(cleanup_note, None);
        assert_eq!(slots_note, Some(failure(NvStatus::INVALID_ARGUMENT)));
    }

    #[test]
    fn runtime_bar1_saves_only_a_valid_pramin_window() {
        unsafe {
            let pci = fixture_pci_create();
            assert_eq!(fixture_fault_size_lock(), 0);
            fixture_vram_enable(false);
            let mut pages = [0; BAR2_SLOTS as usize];
            pages[0] = 0x1_0000;
            let mut io = PraminBar1Io {
                pci,
                pages: &pages,
                pool: &mut Bar1LevelPool { pages: [0; POOL], used: [false; POOL] },
                saved_window: &mut None,
                default_us: 0,
                deadline_ns: 0,
            };

            for rejected in [0xbad0_0100, u32::MAX] {
                pci_write32_checked(pci, u64::from(PRAMIN_WINDOW_REGISTER), rejected).unwrap();
                let before = fixture_register_accesses();
                assert_eq!(
                    io.write_words(BAR2_BASE_RUNTIME, core::iter::once(0x1234)),
                    Err(nv_rs_core::rmapi::status::INVALID_STATE),
                );
                assert_eq!(*io.saved_window, None);
                io.restore_window().unwrap();
                assert_eq!(fixture_register_accesses() - before, 1);
            }

            let valid = 0xa000_0070;
            pci_write32_checked(pci, u64::from(PRAMIN_WINDOW_REGISTER), valid).unwrap();
            assert_eq!(io.write_words(BAR2_BASE_RUNTIME, core::iter::once(0x1234)), Ok(()));
            assert_eq!(*io.saved_window, None);
            assert_eq!(fixture_vram_window_value(), valid);
            assert_eq!(fixture_vram_word(pages[0]), 0x1234);

            fixture_vram_disable();
            fixture_fault_size_unlock();
            assert_eq!(fixture_pci_close(pci), 0);
        }
    }

    #[test]
    fn runtime_bar1_mmio_refuses_rejected_invalidate_acknowledgements() {
        use crate::gpu::{GpuLease, ProbeInfo, nv_rs_gpu_prepare_owned, nv_rs_gpu_release_driver};

        unsafe extern "C" {
            fn fixture_tlb_config(fail: bool, busy: bool);
            fn fixture_tlb_set_ack(ack: u32);
            fn fixture_tlb_disable();
        }

        unsafe extern "C" fn lock(_: *mut c_void) -> i32 {
            unsafe { fixture_fault_size_lock() }
        }
        unsafe extern "C" fn unlock(_: *mut c_void) {
            unsafe { fixture_fault_size_unlock() }
        }
        unsafe extern "C" fn destroy(_: *mut c_void) {}
        unsafe extern "C" fn retry(_: *mut c_void) {
            std::process::abort();
        }

        let mut storage = core::mem::MaybeUninit::uninit();
        let info = ProbeInfo {
            vendor:    0x10de,
            device:    0x1db5,
            subvendor: 0x10de,
            subdevice: 0,
            boot0:     0x1400_00a1,
            boot1:     0,
            boot42:    0x1400_0000,
        };
        unsafe {
            let pci = fixture_pci_create();
            let gpu = storage.as_mut_ptr();
            assert_eq!(
                nv_rs_gpu_prepare_owned(pci, &info, gpu, pci, Some(destroy), Some(retry), Some(lock), Some(unlock)),
                0,
            );
            let lease = GpuLease::acquire_pinned(gpu).unwrap();
            let mut registers = lease.lock_register_io().unwrap();
            let mut io = Bar1Io {
                registers: &mut registers,
                check_pri_reads: true,
                default_us: 1,
                deadline_ns: 0,
                pool: Bar1LevelPool { pages: [0; POOL], used: [false; POOL] },
                placed: 0,
                bar2_base: BAR2_BASE_RUNTIME,
                pages: None,
            };
            let rejected = Err(bar2_setup::Error::Register(nv_rs_core::rmapi::status::INVALID_STATE));
            for (word, expected) in [(0x8000, Ok(())), (u32::MAX, rejected), (0xbad0_8000, rejected)] {
                for checked in [true, false] {
                    io.check_pri_reads = checked;
                    fixture_tlb_config(false, false);
                    fixture_tlb_set_ack(word);
                    assert_eq!(
                        bar2_setup::invalidate_space(&mut io, 0x8000, 0x8000_0005),
                        if checked { expected } else { Ok(()) },
                    );
                }
            }
            drop(registers);
            fixture_tlb_disable();
            drop(lease);
            nv_rs_gpu_release_driver(gpu);
            assert_eq!(fixture_pci_close(pci), 0);
        }
    }

    #[test]
    fn runtime_hold_init_checked_keeps_root_and_binding_on_bind_timeout_for_checked_teardown() {
        use bar2_setup::Wait;

        struct HoldIo<'a> {
            pages: &'a mut [u64; BAR2_SLOTS as usize],
            placed: u32,
            bound: bool,
            unbind_stalled: bool,
            bind_status: u32,
            invalidate_stalled: bool,
        }

        impl bar2_setup::Io for HoldIo<'_> {
            fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
                match offset {
                    bar1_setup::BIND_STATUS => Ok(self.bind_status),
                    bar1_setup::BAR1_BLOCK => Ok(if self.bound { 0x8000_0100 } else { 0x100 }),
                    0x10_0c80 => Ok(if self.invalidate_stalled { 0x1_0000 } else { 0x20_8001 }),
                    _ => Ok(0),
                }
            }
            fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
                if offset == bar1_setup::BAR1_BLOCK
                    && (value & bar1_setup::BAR1_BLOCK_ENABLE != 0 || !self.unbind_stalled)
                {
                    self.bound = value & bar1_setup::BAR1_BLOCK_ENABLE != 0;
                }
                Ok(())
            }
            fn bar2_read32(&mut self, _: u32) -> Result<u32, NvStatus> { Ok(0) }
            fn bar2_write32(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { Ok(()) }
            fn write_combine_flush(&mut self) {}
            fn timeout_start(&mut self, _: Wait) {}
            fn timeout_check(&mut self, _: Wait) -> NvStatus { bar2_setup::TIMEOUT }
            fn l2_invalidate_evict(&mut self, _: u32) -> Result<(), NvStatus> { Ok(()) }
        }

        impl bar1_setup::Io for HoldIo<'_> {
            fn bar2_copy_to(&mut self, _: u32, _: &[u8]) -> Result<(), NvStatus> { Ok(()) }
            fn bar2_fill(&mut self, _: u32, _: u8, _: u32) -> Result<(), NvStatus> { Ok(()) }
            fn bar2_write64(&mut self, _: u32, _: u64) -> Result<(), NvStatus> { Ok(()) }
            fn allocate_level(&mut self, _: LevelRequest) -> Result<Result<u64, NvStatus>, NvStatus> {
                Ok(Ok(0x20_0000 + u64::from(self.placed) * PAGE))
            }
            fn release_level(&mut self, _: u64) -> Result<(), NvStatus> { Ok(()) }
            fn bar2_place(&mut self, address: u64, bytes: u32) -> Result<u32, NvStatus> {
                let offset = BAR2_BASE_RUNTIME + self.placed * bytes;
                self.pages[self.placed as usize] = address;
                self.placed += 1;
                Ok(offset)
            }
            fn bar2_drop(&mut self, _: u32, _: u32) -> Result<(), NvStatus> { Ok(()) }
            fn bind_timeout_start(&mut self) {}
            fn bind_timeout_check(&mut self) -> NvStatus { bar2_setup::TIMEOUT }
        }

        let plan = bar2_setup::Plan::new(bar2_setup::Inputs {
            visible_limit: 0x1ff_ffff,
            hidden_base: 0x200_0000,
            hidden_limit: 0xa09_0fff,
            rm_aperture_limit: 0xff_ffff,
            reserved_base: 0x7_fffa_0000,
            default_window: 0x7_fff0_0000,
            flush_page: 0x7_fdf7_f000,
            verify_page: 0x7_fdf7_e000,
        })
        .unwrap();
        let mut hold = DeferredRuntimeHold::new(&plan, 0).unwrap();
        let state = hold.state();
        state
            .space
            .set_inputs(bar1_setup::Inputs {
                aperture: 0x1000_0000,
                instance_block: 0x10_0000,
                mailbox: true,
            })
            .unwrap();
        let mut io = HoldIo {
            pages: &mut state.pages,
            placed: 0,
            bound: false,
            unbind_stalled: true,
            bind_status: 3,
            invalidate_stalled: false,
        };
        state.space.instance_block_zero(&mut io, &plan).unwrap();
        assert_eq!(state.space.init_checked(&mut io, &plan), Ok(bar2_setup::TIMEOUT));
        assert!(state.space.root().is_some());
        assert!(state.space.is_bound());

        assert_eq!(
            state.space.map(&mut io, &plan, Mapping {
                address: 0,
                bytes: PAGE,
                page: PageSize::Small,
                downward: false,
                read_only: false,
            }),
            Err(NvStatus::NOT_SUPPORTED)
        );

        // With stalled invalidate queue, checked teardown fails and keeps root + binding.
        io.invalidate_stalled = true;
        assert_eq!(
            release_runtime_space(&mut state.space, &mut state.mapped_va, &plan, &mut io),
            Err(bar2_setup::TIMEOUT)
        );
        assert!(state.space.root().is_some());
        assert!(state.space.is_bound());

        io.invalidate_stalled = false;
        let result = release_runtime_space(&mut state.space, &mut state.mapped_va, &plan, &mut io);
        assert!(matches!(
            compose_runtime_hold_result(Ok(()), result.map_err(|_| -5), Ok(()), 0, |_| {}, |_| {}),
            Err(RuntimeHoldError::Retirement(_))
        ));
        let root = state.space.root();
        assert!(root.is_some());
        assert!(state.space.is_bound());

        io.unbind_stalled = false;
        for status in [1, 2] {
            io.bind_status = status;
            assert_eq!(
                release_runtime_space(&mut state.space, &mut state.mapped_va, &plan, &mut io),
                Err(bar2_setup::TIMEOUT)
            );
            assert!(!io.bound);
            assert_eq!(state.space.root(), root);
            assert!(state.space.is_bound());
        }

        io.bind_status = 0;
        assert_eq!(
            release_runtime_space(&mut state.space, &mut state.mapped_va, &plan, &mut io),
            Ok(())
        );
        assert!(state.space.root().is_none());
        assert!(!state.space.is_bound());
    }
}
