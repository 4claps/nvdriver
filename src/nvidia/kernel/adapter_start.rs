//! CPU timeout configuration at the adapter factory boundary.
use crate::{
    acr_bringup, bar1_bringup, device_software, fifo_bringup,
    firmware_pack::{self, LoadedPack},
    gpu::{GpuLease, LockedGpuRegisters},
    gpu_registry, gr_bringup,
    hypervisor::BuildProduct,
    irq::ColdRegistration,
    nvdec_bringup, pmu_bringup, runtime_threads,
    scheduling::{Diagnostics, ThreadServices},
    thread_state, timeout_runtime,
};
use nv_rs_abi::NvStatus;
use nv_rs_core::gpu::{
    bringup::ExecutedStatus,
    bus_stage, mc_load, mc_reset,
    stage::{self, Nv033863Record, Sanity},
    thread_timeout::Node,
    timer::init as timer_init,
};
// used only by the codegen audit's PMU wrappers (see `PmuWaitError`)
#[cfg(feature = "codegen_audit")]
use crate::pci::{PmuStartup, PmuStartupOwner};
#[cfg(feature = "codegen_audit")]
use nv_rs_core::gpu::{pmu_sequence, pmu_wait, timeout};
use nv_rs_core::mmu::{bar2_setup, placement, pramin};

unsafe extern "C" {
    fn nv_rs_rm_api_lock();
    fn nv_rs_rm_api_unlock();
    fn nv_rs_hardware_inventory() -> bool;
    fn nv_rs_bringup_level() -> u32;
    fn nv_rs_bringup_bar1() -> bool;
    fn nv_rs_runtime_engines() -> bool;
    fn nv_rs_nvlink_enabled() -> bool;
    fn nv_rs_bringup_note(pci: *mut core::ffi::c_void, code: u32, value: u32);
    fn nv_rs_open_trace_enabled() -> i32;
    fn nv_rs_os_busy_us(microseconds: u32);
    fn nv_rs_vram_limit_mb() -> u32;
    fn nv_rs_vram_limit_mb_map_copy(out: *mut u8, cap: usize) -> usize;
    fn nv_rs_force_pcie_gen() -> u32;
    fn nv_rs_gp100_cold_post() -> bool;
    fn nv_rs_force_pcie_gen_map_copy(out: *mut u8, cap: usize) -> usize;
    fn nv_rs_p100_hbm_ndiv() -> u32;
    fn nv_rs_p100_hbm_ndiv_map_copy(out: *mut u8, cap: usize) -> usize;
    fn nv_rs_hbm_clock_arch_log(
        arch_id: u32,
        from_khz: u32,
        to_khz: u32,
        from_ndiv: u32,
        to_ndiv: u32,
        lock_us: u32,
    );
    fn nv_rs_gddr5x_timing_profile() -> u32;
    fn nv_rs_gddr5x_timing_map_copy(out: *mut u8, cap: usize) -> usize;
    fn nv_rs_gddr5x_timing_log(profile: u32, from_t0: u32, to_t0: u32, from_t1: u32, to_t1: u32);
    fn nv_rs_pci_bdf(
        pci: *mut core::ffi::c_void,
        domain: *mut u16,
        bus: *mut u8,
        dev: *mut u8,
        func: *mut u8,
    ) -> bool;
    fn nv_rs_pci_upstream_max_gen(pci: *mut core::ffi::c_void) -> u32;
    fn nv_rs_pci_upstream_get_target_gen(pci: *mut core::ffi::c_void) -> u32;
    fn nv_rs_pci_upstream_set_target_gen(pci: *mut core::ffi::c_void, target_gen: u32) -> i32;
    fn nv_rs_gm107_clocks() -> u32;
    fn nv_rs_gm107_start_n() -> u32;
    fn nv_rs_pci_bar2_map(pci: *mut core::ffi::c_void, bytes: u64) -> i32;
    fn nv_rs_pci_bar2_unmap(pci: *mut core::ffi::c_void);
    fn nv_rs_hardware_inventory_log(pci: *mut core::ffi::c_void, offset: u32, value: u32);
    fn nv_rs_hardware_inventory_firmware(
        pci: *mut core::ffi::c_void,
        error: i32,
        records: u32,
        bytes: u32,
    );
    #[cfg(nv_rs_edu_guest)]
    fn vm_verify_open_irq(pci: *mut core::ffi::c_void, mode: u32) -> i32;
}

struct ApiGuard;

impl ApiGuard {
    unsafe fn acquire() -> Self {
        unsafe {
            nv_rs_rm_api_lock();
            Self
        }
    }
}

impl Drop for ApiGuard {
    fn drop(&mut self) {
        unsafe { nv_rs_rm_api_unlock() };
    }
}

// The ordinary startup path has no diagnostic callbacks. If configuration
// requests one, return the service error rather than claiming it executed.
struct UnavailableDiagnostics;
impl Diagnostics for UnavailableDiagnostics {
    fn print_node(&mut self, _: &Node) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn configured_timeout(&mut self, _: u64) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn assert_timeout(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn log_yield(&mut self) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

fn status_errno(status: NvStatus) -> i32 {
    match status {
        NvStatus(0x51) => -12,
        NvStatus::NOT_SUPPORTED => -95,
        _ => -5,
    }
}

/// Configure the first software graph under its operation lock. The caller
/// supplies the real entry point address for the registry trace.
/// # Safety
/// The caller holds the selected adapter's access policy in process context.
/// Lock order is GPU operation, then software manager. Registration, clock
/// reads, current-entry reset, and release do not reenter the manager.
pub unsafe fn configure_timeout(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    caller: u64,
) -> Result<(), i32> {
    unsafe {
        configure_timeout_with(lease, guard, |registry, view| {
            let mut services = ThreadServices::new(UnavailableDiagnostics);
            let mut current = registry
                .enter(0, caller, &mut services)
                .map_err(status_errno)?
                .ok_or(-95)?;
            initialize_timeout(view, &mut current, &mut services)
        })
    }
}

unsafe fn configure_timeout_with(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    configure: impl FnOnce(&thread_state::Registry, device_software::View<'_>) -> Result<(), i32>,
) -> Result<(), i32> {
    unsafe {
        runtime_threads::with_configuration(|registry| {
            device_software::with(lease, guard, |view| {
                match view.record.phase() {
                    timeout_runtime::Phase::Configured => return Ok(()),
                    timeout_runtime::Phase::Fresh => {}
                    _ => return Err(-5),
                }
                configure(registry, view)
            })
            .map_err(|error| error.kernel)?
        })?
    }
}

fn initialize_timeout(
    mut view: device_software::View<'_>,
    current: &mut thread_state::Entry<'_>,
    services: &mut ThreadServices<UnavailableDiagnostics>,
) -> Result<(), i32> {
    let mut product = BuildProduct::current().map_err(|_| -95)?;
    view.initialize_timeout(current, &mut product, services)
        .map_err(|error| match error {
            timeout_runtime::Error::Parent(errno) => errno,
            timeout_runtime::Error::Service(status) => status_errno(status),
            _ => -5,
        })
}

/// Read-only GV100 registers logged for bring-up when the module parameter
/// asks for it: identity, interrupt and engine enables, PTIMER, the FIFO
/// configuration with its PBDMA runlist masks, the 64 device-info words, the
/// local memory range and the control and security words of the PMU, SEC2,
/// FECS and GPCCS Falcons. Each entry is a first offset and a word count.
static INVENTORY: [(u32, u32); 23] = [
    (0x0000_0000, 2),
    (0x0000_0a00, 1),
    (0x0000_0100, 2),
    (0x0000_0140, 2),
    (0x0000_0200, 1),
    (0x0000_1100, 1),
    (0x0000_1140, 1),
    (0x0000_9080, 1),
    (0x0000_9400, 1),
    (0x0000_9410, 1),
    (0x0008_8000, 4),
    (0x0000_2004, 1),
    (0x0000_2390, 16),
    (0x0002_2700, 64),
    (0x0010_0ce0, 1),
    (0x0010_a100, 1),
    (0x0010_a240, 1),
    (0x0008_7100, 1),
    (0x0008_7240, 1),
    (0x0040_9100, 1),
    (0x0040_9240, 1),
    (0x0041_a100, 1),
    (0x0041_a240, 1),
];

/// Diagnostic only. It performs no writes and is not part of initialization.
fn log_register_inventory(lease: &GpuLease) -> Result<(), i32> {
    let mut guard = unsafe { lease.lock_register_io() }?;
    for &(first, count) in INVENTORY.iter() {
        for index in 0..count {
            let offset = first + index * 4;
            let value = guard.read(offset)?;
            unsafe { nv_rs_hardware_inventory_log(guard.pci_token(), offset, value) };
        }
    }
    Ok(())
}

/// Diagnostic only. It performs no writes and is not part of initialization.
fn log_inventory(lease: &GpuLease) -> Result<(), i32> {
    log_register_inventory(lease)?;
    // Report whether the packed firmware container is installed and well
    // formed. Nothing is decoded or sent to the GPU here.
    let guard = unsafe { lease.lock_register_io() }?;
    let pci = guard.pci_token();
    drop(guard);
    let (error, records, bytes) = match unsafe { LoadedPack::request_gv100(pci) } {
        Ok(loaded) => match loaded.pack() {
            Ok(pack) => (0, pack.len(), loaded.size() as u32),
            Err(_) => (-22, 0, 0),
        },
        Err(firmware_pack::Error::Request(error)) => (error, 0, 0),
        Err(firmware_pack::Error::Format(_)) => (-22, 0, 0),
    };
    unsafe { nv_rs_hardware_inventory_firmware(pci, error, records, bytes) };
    Ok(())
}

struct McRegisters<'a>(&'a mut LockedGpuRegisters);
impl nv_rs_core::gpu::registers::RegisterIo for McRegisters<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.0.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.write32(offset, value)
    }
}
impl mc_load::Io for McRegisters<'_> {
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }
}

/// Note codes logged by the first-open hardware bring-up stages.
const NOTE_MC_RESET: u32 = 0x4d43_0003;
const NOTE_MC_RESET_ENABLE: u32 = 0x4d43_0004;
const NOTE_CE_PREBOND: u32 = 0x5343_0002;
const NOTE_RESET_DIAGNOSTIC: u32 = 0x4d43_00d0;
const NOTE_MC_LOAD: u32 = 0x4d43_0001;
/// The PMC enable word or the bus interrupt mask could not be written back
/// at the end of first-open teardown (or the registers could not be locked
/// for it): the value that PMC enable should have.
const NOTE_RESTORE_FAILED: u32 = 0x4d43_00fe;

/// Services of the first-open engine reset _nv043609rm for the unified
/// first-open stage path. The full reset reaches only the register, delay
/// and bus methods; the partial-reset callees have no provider here.
pub(crate) struct McReset<'a>(pub(crate) &'a mut LockedGpuRegisters);
impl McReset<'_> {
    fn note(&mut self, value: u32) {
        unsafe { nv_rs_bringup_note(self.0.pci_token(), NOTE_RESET_DIAGNOSTIC, value) };
    }
}
impl nv_rs_core::gpu::registers::RegisterIo for McReset<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.0.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.0.write32(offset, value)
    }
}
impl bus_stage::Diagnostics for McReset<'_> {
    fn log(&mut self, _module: u32, location: u32) -> Result<(), NvStatus> {
        self.note(location);
        Ok(())
    }
    fn log_status(
        &mut self,
        _module: u32,
        location: u32,
        _status: NvStatus,
    ) -> Result<(), NvStatus> {
        self.note(location);
        Ok(())
    }
    fn log_bus_timeout(
        &mut self,
        _module: u32,
        location: u32,
        address: u32,
        detail: u32,
        _bit0: u32,
    ) -> Result<(), NvStatus> {
        self.note(location);
        self.note(address);
        self.note(detail);
        Ok(())
    }
    fn assert_failed(&mut self, line: u32) -> Result<(), NvStatus> {
        self.note(line);
        Ok(())
    }
    fn nv046747(&mut self, _status: NvStatus, line: u32) -> Result<(), NvStatus> {
        self.note(line);
        Ok(())
    }
    fn nv046752(&mut self, _level: u32, _status: NvStatus, line: u32) -> Result<(), NvStatus> {
        self.note(line);
        Ok(())
    }
}
/// The function at OBJBUS+220 uses none of these; StateLoad proper does, and
/// its providers (BAR2 instance block, system-memory flush, GPU+22c8 object)
/// do not exist yet.
impl bus_stage::LoadServices for McReset<'_> {
    fn nv030976(&mut self, _region: u32) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_slot_5c8(&mut self, _region: u32) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_1f80_slot_4e8(&mut self) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn bar2_instance_address(&mut self) -> Result<u64, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn bar2_instance_aperture(&mut self) -> Result<u8, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv039553(&mut self) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv036619(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_22c8_11d8_present(&mut self) -> Result<bool, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv019282(&mut self, _id: u32, _byte: u8) -> Result<u8, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv019141(&mut self, _id: u32, _byte: u8) -> Result<u8, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}
impl mc_reset::Services for McReset<'_> {
    fn delay_us(&mut self, microseconds: u32) -> Result<(), NvStatus> {
        unsafe { nv_rs_os_busy_us(microseconds) };
        Ok(())
    }
    /// Needs the FIFO engine table; only the partial reset asks for it.
    fn fifo_engine_reset_bit(
        &mut self,
        _descriptor: u32,
    ) -> Result<Result<u32, NvStatus>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    /// Needs the constructed timer object; only the partial reset calls it.
    fn timer_slot_180(&mut self, _argument: u32) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    /// _nv018640rm on a bus object as its GV100 constructor leaves it: the
    /// function reads only the interrupt mask word at OBJBUS+668.
    fn bus_slot_220(&mut self) -> Result<ExecutedStatus, NvStatus> {
        let state = bus_stage::State {
            bus_460: 0,
            bus_461: 0,
            bus_467: 0,
            bus_469: 0,
            bus_5e4: 0,
            bus_5e8: 0,
            bus_5f0: 0,
            bus_664: 0,
            bus_668: bus_stage::INTERRUPT_MASK_AT_CONSTRUCT,
            gpu_4dd8: 0,
            gpu_1ec0_4384: 0,
        };
        let (_, status) = bus_stage::load_slot_220(self, state)?;
        Ok(ExecutedStatus::completed(status))
    }
    fn log_status(
        &mut self,
        _module: u32,
        location: u32,
        _status: NvStatus,
    ) -> Result<(), NvStatus> {
        self.note(location);
        Ok(())
    }
    fn nv046747(&mut self, _status: NvStatus, line: u32) -> Result<(), NvStatus> {
        self.note(line);
        Ok(())
    }
}
const NOTE_TIMER_INIT: u32 = 0x544d_0001;
const NOTE_TIMER_DIAGNOSTIC: u32 = 0x544d_00d0;

struct TimerInit<'a> {
    registers: &'a mut LockedGpuRegisters,
    clock: crate::clock::LinuxClock,
}
impl nv_rs_core::gpu::registers::RegisterIo for TimerInit<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        self.registers.read32(offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        self.registers.write32(offset, value)
    }
}
impl timer_init::Io for TimerInit<'_> {
    fn system_time(&mut self) -> Result<timer_init::SystemTime, NvStatus> {
        Ok(self.clock.system_time())
    }
    fn diagnostic(&mut self, event: timer_init::Diagnostic) -> Result<(), NvStatus> {
        let value = match event {
            timer_init::Diagnostic::ControlMessage4e => 0x4e,
            timer_init::Diagnostic::ControlMessage50 => 0x50,
            timer_init::Diagnostic::Assertion50 => 0x1050,
        };
        unsafe { nv_rs_bringup_note(self.registers.pci_token(), NOTE_TIMER_DIAGNOSTIC, value) };
        Ok(())
    }
}

/// GV100 timer StateInitLocked _nv059663rm. The timer object is not
/// constructed here: its byte 24e is the value the GV100 property initializer
/// _nv005844rm selects (clear) and its busy word starts at zero as the
/// original constructor leaves it.
fn timer_init_locked(lease: &GpuLease, guard: &mut LockedGpuRegisters) -> Result<NvStatus, i32> {
    let selection = unsafe {
        device_software::with(lease, guard, |view| {
            view.parent.with_image(|image| timer_init::Selection {
                gpu_90b: image[0x90b] != 0,
                timer_24e: false,
                gpu_998: image[0x998] != 0,
                gpu_69e4: u32::from_le_bytes([
                    image[0x69e4],
                    image[0x69e5],
                    image[0x69e6],
                    image[0x69e7],
                ]),
                gpu_e01: image[0xe01] != 0,
            })
        })
    }
    .map_err(|error| error.kernel)??;
    let mut state = timer_init::InitState::from_owner(0);
    let mut io = TimerInit {
        registers: guard,
        clock: crate::clock::LinuxClock,
    };
    timer_init::initialize_locked(&mut io, &mut state, &selection)
        .map(|executed| executed.status())
        .map_err(status_errno)
}

/// Note codes of the BAR2 bring-up level.
const NOTE_BAR2_STAGE: u32 = 0x4232_0001;
const NOTE_BAR2_BLOCK: u32 = 0x4232_0002;
const NOTE_BAR2_SELF_MAP: u32 = 0x4232_0003;
const NOTE_BAR2_PRAMIN: u32 = 0x4232_0004;
const NOTE_BAR2_VERIFY: u32 = 0x4232_0005;
const NOTE_BAR2_TEARDOWN: u32 = 0x4232_0006;

/// Placement notes. 0x10 to 0x17 carry the register words the placement is
/// computed from, in the order of `placement_register`; the fault-buffer
/// words are the value of the last read.
const NOTE_PLACEMENT_INPUT: u32 = 0x4232_0010;
const NOTE_PLACEMENT_CLASS: u32 = 0x4232_0018;
const NOTE_PLACEMENT_HIDDEN_LIMIT: u32 = 0x4232_0020;
/// Addresses are noted in 4 KiB pages.
const NOTE_PLACEMENT_RESERVED_BASE: u32 = 0x4232_0021;
const NOTE_PLACEMENT_RESERVED_SIZE: u32 = 0x4232_0022;
const NOTE_PLACEMENT_COMPTAG_STORE: u32 = 0x4232_0023;
const NOTE_PLACEMENT_MMU_READ_PAGE: u32 = 0x4232_0024;
const NOTE_PLACEMENT_MMU_WRITE_PAGE: u32 = 0x4232_0025;
const NOTE_PLACEMENT_FLUSH_PAGE: u32 = 0x4232_0026;
const NOTE_PLACEMENT_TEST_PAGE: u32 = 0x4232_0027;
const NOTE_PLACEMENT_WPR_SIZED: u32 = 0x4232_0028;
/// Base of the internal heap region with the cross-object sizes taken as
/// zero, which is the highest base the original can have.
const NOTE_PLACEMENT_INTERNAL_BASE: u32 = 0x4232_0029;
const NOTE_PLACEMENT_REFUSAL: u32 = 0x4232_002f;
/// Refusal reasons of the placement (value of `NOTE_PLACEMENT_REFUSAL`).
const REFUSAL_NOT_3D_CONTROLLER: u32 = 1;
const REFUSAL_REGISTER_WORD: u32 = 2;
/// Detail: `placement_error_code`.
const REFUSAL_PLACEMENT: u32 = 3;
/// The placement registers in note order. A match and not a table: the
/// module must not reference statics through the GOT.
const fn placement_register(index: usize) -> u32 {
    match index {
        0 => placement::FRAMEBUFFER_RANGE,
        1 => placement::ACCESS_COUNTER_ENTRIES,
        2 => FAULT_BUFFER_0_SIZE,
        3 => FAULT_BUFFER_1_SIZE,
        4 => placement::FIFO_CHANNELS,
        5 => placement::COPY_ENGINE_0_CAPABILITIES,
        6 => placement::LTC_GEOMETRY,
        _ => placement::LTC_COUNT,
    }
}
const FAULT_BUFFER_0_SIZE: u32 = 0x10_0e34;
const FAULT_BUFFER_1_SIZE: u32 = 0x10_0e48;
/// PCI configuration word 8 (revision and class code) in the BAR0 mirror.
const PCI_CLASS_REGISTER: u32 = 0x8_8008;
const PRAMIN_WINDOW_REGISTER: u32 = 0x1700;

struct Bar2Io<'a> {
    registers: &'a mut LockedGpuRegisters,
    default_us: u32,
    deadline_ns: u64,
}
impl bar2_setup::Io for Bar2Io<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        nv_rs_core::gpu::registers::RegisterIo::read32(self.registers, offset)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        nv_rs_core::gpu::registers::RegisterIo::write32(self.registers, offset, value)
    }
    fn bar2_read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        crate::bar2_io::read32(self.registers.pci_token(), offset)
    }
    fn bar2_write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        crate::bar2_io::write32(self.registers.pci_token(), offset, value)
    }
    /// The mapping is uncached, so stores are not buffered.
    fn write_combine_flush(&mut self) {}
    fn timeout_start(&mut self, _wait: bar2_setup::Wait) {
        self.deadline_ns = crate::clock::LinuxClock
            .monotonic_ns()
            .saturating_add(u64::from(self.default_us) * 1000);
    }
    fn timeout_check(&mut self, _wait: bar2_setup::Wait) -> NvStatus {
        if crate::clock::LinuxClock.monotonic_ns() < self.deadline_ns {
            NvStatus::OK
        } else {
            bar2_setup::TIMEOUT
        }
    }
    /// The memory system's level-2 cache service (_nv041683rm) is not
    /// implemented, so the pattern test stops at its first use.
    fn l2_invalidate_evict(&mut self, _flags: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

/// Register access of the placement chain. It remembers the first and the
/// last value read from each placement register.
struct PlacementIo<'a> {
    registers: &'a mut LockedGpuRegisters,
    first: [Option<u32>; 8],
    last: [u32; 8],
}
impl nv_rs_core::gpu::registers::RegisterIo for PlacementIo<'_> {
    fn read32(&mut self, offset: u32) -> Result<u32, NvStatus> {
        let value = nv_rs_core::gpu::registers::RegisterIo::read32(self.registers, offset)?;
        let mut index = 0;
        while index < 8 {
            if placement_register(index) == offset {
                self.first[index].get_or_insert(value);
                self.last[index] = value;
            }
            index += 1;
        }
        Ok(value)
    }
    fn write32(&mut self, offset: u32, value: u32) -> Result<(), NvStatus> {
        nv_rs_core::gpu::registers::RegisterIo::write32(self.registers, offset, value)
    }
}
impl nv_rs_core::gpu::gmmu_fault_buffer_size::Services for PlacementIo<'_> {
    /// Only the rewrite form of _nv040937rm logs; its predicates are clear here.
    fn log(&mut self, _module: u32, _location: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv046745(&mut self, _line: u32) -> Result<(), NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
}

fn placement_error_code(error: placement::Error) -> u32 {
    match error {
        placement::Error::Asserted(line) => 0x1000_0000 | line,
        placement::Error::Status(status) => 0x2000_0000 | status,
        placement::Error::Levels(error) => 0x3000_0000 | (bar2_error_code(error) & 0xff),
        placement::Error::Regions => 0x4000_0000,
        placement::Error::NoSpace => 0x5000_0000,
        placement::Error::Capacity => 0x6000_0000,
        placement::Error::Foreign => 0x7000_0000,
        placement::Error::Register(status) => 0x8000_0000 | status.0,
    }
}

/// The first-open placement from the registers of this board, read in the
/// original order: LTC count and framebuffer range (region table,
/// _nv043988rm), LTC geometry (_nv045238rm), then the hidden-range chain of
/// _nv039316rm, which also rewrites the two fault-buffer size registers with
/// bit 30 set as _nv040937rm does. Those two registers are written back
/// afterwards if that changed them.
///
/// Refused, with the reason noted: a board whose PCI base/sub-class is neither
/// 3D controller (`0x030200`, headless Tesla V100) nor VGA controller
/// (`0x030000`, display-equipped Quadro GV100 / TITAN V), a register word with
/// the PRI error signature, and every input for which the original asserts or
/// fails. On `0x030000` boards with display not fused off (`0x21c04` bit 0 == 0),
/// `first_open_with_display` adds the 64 KiB `DisplayInstanceMemory` prefix
/// (`_nv037477rm`), any active `VGA_WORKSPACE_BASE` (`0x625f04`) reservation
/// (`_nv060370rm` / `_nv044084rm`), and the 4-head ISO internal-heap
/// reservation (`_nv043815rm`).
/// Assumed and not checked here: no registry override of the original
/// (RMBug1848110War, RMBar2ApertureSizeMB, RMSetMmuDummyPageSize,
/// OverrideFbSize, instance-location overrides), the GV100 defaults of the
/// objects this path does not construct (`HiddenConfig::GV100_FIRST_OPEN`),
/// and no retired page inside the top of the internal heap region.
#[inline(never)]
fn compute_placement(
    guard: &mut LockedGpuRegisters,
    verified_display: Option<placement::VerifiedDisplayClass>,
) -> Result<placement::Placement, i32> {
    let pci = guard.pci_token();
    let note = |code, value| unsafe { nv_rs_bringup_note(pci, code, value) };
    let refuse = |reason, detail| {
        note(NOTE_PLACEMENT_REFUSAL, reason);
        note(NOTE_PLACEMENT_REFUSAL, detail);
        note(NOTE_BAR2_STAGE, 0xffff_0001);
        Err(-95)
    };
    let verified = match verified_display {
        Some(v) => v,
        None => match placement::verify_vga_display_class(guard.read(PCI_CLASS_REGISTER), || {
            guard.read(placement::DISPLAY_FUSE)
        }) {
            Ok(v) => v,
            Err(placement::DisplayVerifyError::BadRegisterWord(reg)) => {
                return refuse(REFUSAL_REGISTER_WORD, reg);
            }
            Err(placement::DisplayVerifyError::Io { errno, .. }) => return Err(errno),
        },
    };
    let class = verified.pci_class;
    note(NOTE_PLACEMENT_CLASS, class);
    let base_class = class >> 8;
    if base_class != 0x03_0200 && base_class != 0x03_0000 {
        return refuse(REFUSAL_NOT_3D_CONTROLLER, class);
    }
    // Reuse the VGA display classification verified during pre_init before mc_reset /
    // mc_load ran so display-aware placement is always consistent with PDISP state.
    let (display, vga_workspace) = match verified.vga_display_present {
        Some(true) => {
            let vga = guard.read(placement::VGA_WORKSPACE_BASE)?;
            if vga == u32::MAX || vga >> 20 == 0xbad {
                return refuse(REFUSAL_REGISTER_WORD, placement::VGA_WORKSPACE_BASE);
            }
            (Some(placement::DisplayReservation::GV100), Some(vga))
        }
        Some(false) | None => (None, None),
    };
    let mut io = PlacementIo {
        registers: guard,
        first: [None; 8],
        last: [0; 8],
    };
    let read = |io: &mut PlacementIo, offset| {
        nv_rs_core::gpu::registers::RegisterIo::read32(io, offset).map_err(|_| -5)
    };
    let ltc_count = read(&mut io, placement::LTC_COUNT)?;
    let framebuffer_range = read(&mut io, placement::FRAMEBUFFER_RANGE)?;
    let ltc_geometry = read(&mut io, placement::LTC_GEOMETRY)?;
    let hidden =
        placement::hidden_aperture_bytes(&mut io, placement::HiddenConfig::GV100_FIRST_OPEN);
    let (first, last) = (io.first, io.last);
    // _nv040937rm leaves bit 30 set; this path leaves the registers as found.
    let mut index = 2;
    while index < 4 {
        if let Some(found) = first[index] {
            if found != last[index] {
                guard.write(placement_register(index), found)?;
            }
        }
        index += 1;
    }
    // A read the PRI hub rejected returns 0xbadXXXXX.
    let mut rejected = None;
    let mut index = 0;
    while index < 8 {
        note(NOTE_PLACEMENT_INPUT + index as u32, last[index]);
        if first[index].is_some() && last[index] >> 20 == 0xbad && rejected.is_none() {
            rejected = Some(placement_register(index));
        }
        index += 1;
    }
    if let Some(register) = rejected {
        return refuse(REFUSAL_REGISTER_WORD, register);
    }
    let computed = hidden.and_then(|hidden_bytes| {
        placement::first_open_with_display(
            placement::Inputs {
                framebuffer_range,
                hidden_bytes,
                ltc_geometry,
                ltc_count,
                workaround: false,
                attribute_bytes: 0,
                other_heap_bytes: 0,
            },
            display,
            vga_workspace,
        )
    });
    let computed = match computed {
        Ok(computed) => computed,
        Err(error) => return refuse(REFUSAL_PLACEMENT, placement_error_code(error)),
    };
    let pages = |address: u64| (address >> 12) as u32;
    note(
        NOTE_PLACEMENT_HIDDEN_LIMIT,
        computed.ranges.hidden_limit as u32,
    );
    note(NOTE_PLACEMENT_RESERVED_BASE, pages(computed.reserved_base));
    note(NOTE_PLACEMENT_RESERVED_SIZE, computed.reserved_size as u32);
    note(
        NOTE_PLACEMENT_COMPTAG_STORE,
        computed.comptag_store.map_or(0, pages),
    );
    note(NOTE_PLACEMENT_MMU_READ_PAGE, pages(computed.mmu_read_page));
    note(
        NOTE_PLACEMENT_MMU_WRITE_PAGE,
        pages(computed.mmu_write_page),
    );
    note(NOTE_PLACEMENT_FLUSH_PAGE, pages(computed.flush_page));
    note(NOTE_PLACEMENT_TEST_PAGE, pages(computed.test_page));
    note(
        NOTE_PLACEMENT_WPR_SIZED,
        computed.later_wpr_sized_request.map_or(0xffff_ffff, pages),
    );
    note(NOTE_PLACEMENT_INTERNAL_BASE, pages(computed.internal_base));
    Ok(computed)
}

fn bar2_error_code(error: bar2_setup::Error) -> u32 {
    match error {
        bar2_setup::Error::Unsupported => 1,
        bar2_setup::Error::Layout => 2,
        bar2_setup::Error::Address => 3,
        bar2_setup::Error::Window(_) => 4,
        bar2_setup::Error::Verify(_) => 5,
        bar2_setup::Error::Register(status) => 0x1000_0000 | status.0,
        bar2_setup::Error::Timeout(wait) => 0x2000_0000 | wait.line(),
        bar2_setup::Error::Wait(wait, _) => 0x3000_0000 | wait.line(),
        bar2_setup::Error::Cache(status) => 0x5000_0000 | status.0,
    }
}

/// Levels 5 to 9 when they run with BAR2 bound, and their results.
struct Upper<'a> {
    firmware: Option<&'a Result<LoadedPack, crate::firmware_pack::Error>>,
    /// The level asked for: 7, 8 or 9.
    level: u32,
    /// Whether `upper_levels` was reached.
    ran: bool,
    nvdec: Option<Result<(), i32>>,
    fifo: Option<Result<(), i32>>,
    graphics: Option<Result<(), i32>>,
    acr: Option<Result<(), i32>>,
    pmu: Option<Result<(), i32>>,
}

/// Levels 5 and 6 inside the BAR2 step, with level 7, level 8 or level 9.
///
/// Level 7 runs Graphics InitLocked, StateLoad and StateUnload
/// (`gr_bringup`) between the host load and the host unload of level 6, on
/// the heap as level 6 has it alone. No ACR routine is called at level 7.
///
/// Level 8 is the ACR level and does not run the Graphics level: the
/// requests the original makes before the runlist buffers come first on the
/// heap model (`acr_bringup::place_first`); when they cannot be made, level 6
/// runs on the heap as it does alone and level 8 refuses.
///
/// Level 9 places the same requests and then runs the ACR level between the
/// host load and the host unload of level 6, with `pmu_bringup` inside it
/// between the ACR load and the ACR unload: the host stays loaded and the
/// regions stay set while Graphics is loaded and the firmware processors are
/// started, as in the original.
#[inline(never)]
fn upper_levels(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    plan: &bar2_setup::Plan,
    computed: &placement::Placement,
    upper: &mut Upper<'_>,
) {
    let pci = guard.pci_token();
    upper.ran = true;
    let acr = upper.level >= 8;
    let top_not_run = |pci| {
        if acr {
            acr_bringup::not_run(pci);
            if upper.level >= 9 {
                pmu_bringup::not_run(pci);
            }
        } else {
            gr_bringup::not_run(pci);
        }
    };
    let Some(firmware) = upper.firmware else {
        top_not_run(pci);
        return;
    };
    let nvdec = nvdec_bringup::run(lease, guard, firmware);
    upper.nvdec = Some(nvdec.map(|_| ()));
    let Ok(nvdec_present) = nvdec else {
        unsafe { nv_rs_bringup_note(pci, fifo_bringup::NOTE_STAGE, fifo_bringup::STAGE_NOT_RUN) };
        top_not_run(pci);
        return;
    };
    let mut heap = computed.heap_after_test().ok();
    if !acr {
        let mut graphics = gr_bringup::Level::new(lease, firmware, computed);
        let fifo = fifo_bringup::run(lease, guard, heap, Some(&mut graphics));
        upper.fifo = Some(fifo.map(|_| ()));
        // The host load did not complete, so the level was not called.
        upper.graphics = Some(graphics.result.unwrap_or_else(|| {
            gr_bringup::not_run(pci);
            Err(-95)
        }));
        return;
    }
    let mut placed = None;
    if let Some((after, first)) = heap
        .as_ref()
        .and_then(|model| acr_bringup::place_first(pci, model, nvdec_present))
    {
        heap = Some(after);
        placed = Some(first);
    }
    if upper.level >= 9 {
        let mut level = pmu_bringup::Level {
            lease,
            firmware,
            plan,
            computed,
            placed,
            acr: None,
            result: None,
            skip_reset: None,
            falcons_started: false,
        };
        let fifo = fifo_bringup::run(lease, guard, heap, Some(&mut level));
        upper.fifo = Some(fifo.map(|_| ()));
        level.post_unload(guard);
        // Without a completed host load neither level was called.
        upper.acr = Some(level.acr.unwrap_or_else(|| {
            acr_bringup::not_run(pci);
            Err(-95)
        }));
        upper.pmu = Some(level.result.unwrap_or_else(|| {
            pmu_bringup::not_run(pci);
            Err(-95)
        }));
        return;
    }
    let fifo = fifo_bringup::run(lease, guard, heap, None);
    upper.fifo = Some(fifo.map(|_| ()));
    match fifo {
        Ok(after) => {
            upper.acr = Some(acr_bringup::run(
                lease,
                guard,
                firmware,
                plan,
                computed.comptag_store,
                after,
                placed,
                None,
            ));
        }
        Err(_) => acr_bringup::not_run(pci),
    }
}

/// Bring-up level 4: the BAR2 part of the GV100 KernelBus InitLocked body
/// (_nv039592rm) on the placement computed from this board's registers
/// (`compute_placement`), a read of the first page-directory words through
/// the new BAR2 mapping and through PRAMIN, then the unbind tail and the
/// saved window. Framebuffer words it wrote stay written. On success it
/// returns the heap model after the test page was released, from which a
/// later level places its own requests.
///
/// With `upper`, levels 5 to 8 run while the space is bound, between the
/// read-back diagnostics and the unbind tail, as the original has BAR2 bound
/// from KernelBus InitLocked on. The register accesses of each level are the
/// same either way.
///
/// With `bar1` (module parameter `bringup_bar1`), the BAR1 option
/// (`bar1_bringup::run`) follows while the space is still bound, and its
/// result is stored there. Without it no BAR1 access is made and the
/// function is as it was for levels 4 to 9.
#[inline(never)]
fn bar2_diag_verify(
    pci: *mut core::ffi::c_void,
    io: &mut Bar2Io<'_>,
    window: &mut pramin::Window,
    plan: &bar2_setup::Plan,
) {
    let note = |code, value| unsafe { nv_rs_bringup_note(pci, code, value) };
    let offset = plan.page_levels_va() as u32;
    for word in [offset, offset + 4] {
        match bar2_setup::Io::bar2_read32(io, word) {
            Ok(value) => note(NOTE_BAR2_SELF_MAP, value),
            Err(status) => note(NOTE_BAR2_SELF_MAP, 0x8000_0000 | status.0),
        }
    }
    let directory = plan.page_directory();
    let through_pramin =
        bar2_setup::Io::write32(io, PRAMIN_WINDOW_REGISTER, (directory >> 16) as u32).and_then(
            |()| {
                let low = bar2_setup::Io::read32(io, 0x70_0000 + (directory & 0xffff) as u32)?;
                let high = bar2_setup::Io::read32(io, 0x70_0004 + (directory & 0xffff) as u32)?;
                Ok((low, high))
            },
        );
    match through_pramin {
        Ok((low, high)) => {
            note(NOTE_BAR2_PRAMIN, low);
            note(NOTE_BAR2_PRAMIN, high);
        }
        Err(status) => note(NOTE_BAR2_PRAMIN, 0x8000_0000 | status.0),
    }
    *window = pramin::Window::new();
    let verified = bar2_setup::set_default_window(io, window, plan)
        .and_then(|()| bar2_setup::verify(io, window, plan));
    note(
        NOTE_BAR2_VERIFY,
        match verified {
            Ok(()) => 0,
            Err(error) => bar2_error_code(error),
        },
    );
}

#[inline(never)]
fn bar2_setup_run(
    pci: *mut core::ffi::c_void,
    io: &mut Bar2Io<'_>,
    window: &mut pramin::Window,
    plan: &bar2_setup::Plan,
) -> Result<(), bar2_setup::Error> {
    let note = |code, value| unsafe { nv_rs_bringup_note(pci, code, value) };
    let mut outcome = bar2_setup::set_default_window(io, window, plan);
    note(NOTE_BAR2_STAGE, 0x0001_0000 | u32::from(outcome.is_err()));
    if outcome.is_ok() {
        outcome = bar2_setup::setup_gpu_va_space(io, window, plan);
        note(NOTE_BAR2_STAGE, 0x0002_0000 | u32::from(outcome.is_err()));
    }
    if outcome.is_ok() {
        outcome = bar2_setup::commit(io, window, plan);
        note(NOTE_BAR2_STAGE, 0x0003_0000 | u32::from(outcome.is_err()));
    }
    outcome
}

#[inline(never)]
fn bar2_bringup(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    verified_display: Option<placement::VerifiedDisplayClass>,
    upper: Option<&mut Upper<'_>>,
    bar1: Option<&mut Option<Result<(), i32>>>,
) -> Result<Option<placement::InternalHeap<4>>, i32> {
    let pci = guard.pci_token();
    let note = |code, value| unsafe { nv_rs_bringup_note(pci, code, value) };
    let default_us = unsafe {
        device_software::with(lease, guard, |mut view| {
            view.with_timeout_data(|data| data.default_us)
        })
    }
    .map_err(|error| error.kernel)?
    .map_err(|_| -95)?;
    let computed = compute_placement(guard, verified_display)?;
    let saved_window = guard.read(PRAMIN_WINDOW_REGISTER)?;
    let inputs = bar2_setup::Inputs {
        visible_limit: computed.ranges.visible_limit,
        hidden_base: computed.ranges.hidden_base,
        hidden_limit: computed.ranges.hidden_limit,
        rm_aperture_limit: placement::DEFAULT_RM_APERTURE_LIMIT,
        // `bar2_setup::Plan` places [BAR1_inst, BAR2_inst, PD, PT] starting at
        // `reserved_base`. On display-enabled GV100 SKUs, DisplayInstanceMemory
        // precedes BAR1_inst inside `[computed.reserved_base .. bar1_instance_block())`;
        // on headless Tesla V100 `layout.bar1_instance == 0` so this is identical.
        reserved_base: computed.bar1_instance_block(),
        // _nv039600rm: MemoryManager+830 megabytes less 1 MiB.
        default_window: (computed.megabytes << 20) - 0x10_0000,
        flush_page: computed.flush_page,
        verify_page: computed.test_page,
    };
    let plan = match bar2_setup::Plan::new(inputs) {
        Ok(plan) => plan,
        Err(error) => {
            note(NOTE_BAR2_STAGE, 0xffff_0002);
            note(NOTE_BAR2_STAGE, bar2_error_code(error));
            return Err(-95);
        }
    };
    let mapped = unsafe { nv_rs_pci_bar2_map(pci, plan.bar2_mapping_bytes()) };
    if mapped != 0 {
        note(NOTE_BAR2_STAGE, 0xffff_0003);
        return Err(mapped);
    }
    let mut window = pramin::Window::new();
    let mut io = Bar2Io {
        registers: guard,
        default_us,
        deadline_ns: 0,
    };
    let outcome = bar2_setup_run(pci, &mut io, &mut window, &plan);
    if let Err(error) = outcome {
        note(NOTE_BAR2_STAGE, bar2_error_code(error));
    }
    if let Ok(block) = bar2_setup::Io::read32(&mut io, 0x1714) {
        note(NOTE_BAR2_BLOCK, block);
    }
    if outcome.is_ok() {
        bar2_diag_verify(pci, &mut io, &mut window, &plan);
    }
    if let (Some(upper), Ok(())) = (upper, &outcome) {
        upper_levels(lease, guard, &plan, &computed, upper);
    }
    if let Some(bar1) = bar1 {
        *bar1 = Some(match outcome {
            Ok(()) => bar1_bringup::run(guard, &plan, &computed, default_us),
            Err(_) => {
                bar1_bringup::not_run(pci);
                Err(-95)
            }
        });
    }
    let mut io = Bar2Io {
        registers: guard,
        default_us,
        deadline_ns: 0,
    };
    let torn_down = bar2_setup::teardown(&mut io, &mut window, &plan);
    note(
        NOTE_BAR2_TEARDOWN,
        match torn_down {
            Ok(()) => 0,
            Err(error) => bar2_error_code(error),
        },
    );
    unsafe { nv_rs_pci_bar2_unmap(pci) };
    guard.write(PRAMIN_WINDOW_REGISTER, saved_window)?;
    match (outcome, torn_down) {
        (Ok(()), Ok(())) => Ok(computed.heap_after_test().ok()),
        _ => Err(-5),
    }
}

/// Unified owner of the GPU lock interval and hardware bring-up stages for
/// the unicast first-open stage wrappers (`stage::pre_init` / `_nv031503rm`,
/// `stage::init` / `_nv031501rm`, `stage::load` / `_nv031502rm`) and teardown.
///
/// The original takes every GPU lock for the INIT module. This owner takes
/// the selected GPU's operation mutex while the caller holds the RM API lock.
///
/// `level == 0` keeps the default no-write gate: `stage::pre_init` runs the
/// retained GPU image sanity check and stops at `state_pre_init` with
/// `NvStatus::NOT_SUPPORTED` (`-EOPNOTSUPP`), performing zero register writes.
///
/// `level >= 1` (selected by `bringup=1..=9` or `runtime_engines=1` which sets
/// `level = 9`) executes the real GV100 hardware bring-up stages through the
/// faithful unicast stage pipeline:
/// - `stage::pre_init` (`_nv031503rm`): sanity gate, cold-POST VBIOS PMU
///   Devinit (`_nv031121rm` / `_nv000283rm`) if `0x2240c` bit 1 is clear,
///   PMC/BUS register save, and pre-stage engine reset (`_nv043609rm`,
///   level >= 3).
/// - `stage::init` (`_nv031501rm`): `OBJMC` engine enable (`mc_load::load`)
///   and `OBJTMR` `StateInitLocked` (`timer_init_locked`, level >= 2).
/// - `stage::load` (`_nv031502rm`): `KernelBus` BAR2 setup (`bar2_bringup`,
///   level >= 4), Levels 5–9 (`nvdec_bringup`, `fifo_bringup`, `gr_bringup` +
///   golden GR context, `acr_bringup`, `pmu_bringup` + SEC2/FECS/GPCCS),
///   `bar1_bringup` (when `bringup_bar1=1` or persistent `run_runtime_hold`
///   when `runtime_engines=1`), reverse-order engine unload, and the faithful
///   `stage::load` tail (`gpu_e01`, `nv038618`, `gpu_4de7_and_52f9`,
///   `link_encryption`, `attach_mask`, `set_system_encryption`,
///   `record_init_status`).
/// - `teardown()`: optional post-bring-up inventory pass, unconditional
///   `PMC_ENABLE` / `BUS_INTR_EN_0` restore, and ACR WPR region check.
struct StageOwner<'a> {
    lease: &'a GpuLease,
    guard: Option<LockedGpuRegisters>,
    firmware: Option<Result<LoadedPack, firmware_pack::Error>>,
    level: u32,
    runtime: bool,
    inventory: bool,
    bar1_option: bool,
    pci_token: *mut core::ffi::c_void,
    probed_gpu: stage::ProbedGpu,
    verified_display: Option<placement::VerifiedDisplayClass>,
    gpu_1f70_190a: Option<bool>,
    gpu_52fc: bool,
    gpu_6d29: bool,
    gpu_e01: bool,
    gpu_4de7_and_52f9: bool,
    system_encryption: bool,
    saved_regs: Option<(u32, u32)>,
    mc_reset_status: Option<Result<NvStatus, NvStatus>>,
    mc_load_status: Option<Result<NvStatus, NvStatus>>,
    timer_status: Option<Result<NvStatus, i32>>,
    bar2_result: Option<Result<Option<placement::InternalHeap<4>>, i32>>,
    nvdec_result: Option<Result<(), i32>>,
    fifo_result: Option<Result<(), i32>>,
    graphics_result: Option<Result<(), i32>>,
    acr_result: Option<Result<(), i32>>,
    pmu_result: Option<Result<(), i32>>,
    bar1_result: Option<Result<(), i32>>,
    upper_ran: bool,
    stage_errno: Option<i32>,
}

impl<'a> StageOwner<'a> {
    fn new(
        lease: &'a GpuLease,
        firmware: Option<Result<LoadedPack, firmware_pack::Error>>,
        level: u32,
        runtime: bool,
        inventory: bool,
        bar1_option: bool,
    ) -> Self {
        Self {
            lease,
            guard: None,
            firmware,
            level,
            runtime,
            inventory,
            bar1_option,
            pci_token: core::ptr::null_mut(),
            probed_gpu: stage::ProbedGpu {
                gpu_id: 0,
                init_attempted: false,
                init_status: NvStatus::OK,
            },
            verified_display: None,
            gpu_1f70_190a: None,
            gpu_52fc: false,
            gpu_6d29: false,
            gpu_e01: false,
            gpu_4de7_and_52f9: false,
            system_encryption: false,
            saved_regs: None,
            mc_reset_status: None,
            mc_load_status: None,
            timer_status: None,
            bar2_result: None,
            nvdec_result: None,
            fifo_result: None,
            graphics_result: None,
            acr_result: None,
            pmu_result: None,
            bar1_result: None,
            upper_ran: false,
            stage_errno: None,
        }
    }

    fn note_status(pci: *mut core::ffi::c_void, code: u32, status: Result<NvStatus, NvStatus>) {
        let value = match status {
            Ok(status) => status.0,
            Err(status) => 0x8000_0000 | status.0,
        };
        unsafe { nv_rs_bringup_note(pci, code, value) };
    }

    #[inline(never)]
    fn run_pre_init(&mut self) -> Result<ExecutedStatus, NvStatus> {
        let guard = self.guard.as_mut().ok_or(NvStatus::INVALID_LOCK_STATE)?;
        self.pci_token = guard.pci_token();
        // Original _nv000790rm pre-stage order:
        // 1. PTIMER InitLocked (line 649) so PTIMER ticks for Devinit delays.
        // 2. Cold-POST via VBIOS PMU Devinit (_nv000283rm, line 741) if 0x2240c bit 1 is clear.
        // 3. Engine reset (_nv043609rm, step 15 A.4).
        #[cfg(not(nv_rs_edu_guest))]
        {
            let pre_devinit = guard.read(nv_rs_core::gpu::vbios_devinit::REG_DEVINIT_COMPLETED);
            let verified_cold_reset =
                matches!(pre_devinit, Ok(w) if crate::gpu::is_verified_cold_reset_word(w));
            if pre_devinit.unwrap_or(0)
                & nv_rs_core::gpu::vbios_devinit::DEVINIT_COMPLETED_BIT
                == 0
            {
                let _ = timer_init_locked(self.lease, guard);
                crate::devinit_bringup::cold_post_if_needed(guard, self.firmware.as_ref());
            }
            if verified_cold_reset {
                guard.retire_gv100_recovery_after_verified_reset();
            }
        }
        let image_fields = unsafe {
            device_software::with(self.lease, guard, |view| {
                view.parent.with_image(|image| {
                    let word = |at: usize| {
                        u32::from_le_bytes([image[at], image[at + 1], image[at + 2], image[at + 3]])
                    };
                    (
                        image[0x52fc] != 0,
                        image[0x6d29] != 0,
                        image[0xe01] != 0,
                        image[0x4de7] != 0 && image[0x52f9] != 0,
                        word(0xca4),
                        word(0x69e4),
                        word(0xdec),
                    )
                })
            })
        };
        let (gpu_52fc, gpu_6d29, gpu_e01, gpu_4de7_and_52f9, gpu_id, gpu_69e4, gpu_dec) =
            match image_fields {
                Ok(Ok(fields)) => fields,
                Ok(Err(errno)) => {
                    self.stage_errno = Some(errno);
                    return Err(NvStatus(0x40));
                }
                Err(error) => {
                    self.stage_errno = Some(error.kernel);
                    return Err(NvStatus(0x40));
                }
            };
        self.gpu_52fc = gpu_52fc;
        self.gpu_6d29 = gpu_6d29;
        self.gpu_e01 = gpu_e01;
        self.gpu_4de7_and_52f9 = gpu_4de7_and_52f9;
        self.probed_gpu.gpu_id = gpu_id;
        // On VGA-class GV100 boards with display not fused off (`0x21c04` bit 0 == 0),
        // stock 580.178.04 instantiates OBJDISP (`gpu+0x1f70`) with `+0x190a == 0`,
        // keeping `PMC_ENABLE` bit 30 (`PDISP`) enabled across `mc_reset` and `mc_load`.
        // Verify PCI class and (for VGA) display fuse once before mutating any engine
        // state, failing closed on unreadable/PRI-error registers so PDISP is never
        // cleared on a display-equipped board, and reuse the verified result in
        // `compute_placement`.
        #[cfg(not(nv_rs_edu_guest))]
        {
            let verified_display = match placement::verify_vga_display_class(
                guard.read(PCI_CLASS_REGISTER),
                || guard.read(placement::DISPLAY_FUSE),
            ) {
                Ok(v) => v,
                Err(err) => {
                    self.stage_errno = Some(err.errno());
                    return Err(NvStatus(0x40));
                }
            };
            self.verified_display = Some(verified_display);
            self.gpu_1f70_190a = verified_display.mc_gpu_1f70_190a();
        }
        let saved = match guard.read(mc_load::PMC_ENABLE) {
            Ok(v) => v,
            Err(errno) => {
                self.stage_errno = Some(errno);
                return Err(NvStatus(0x40));
            }
        };
        let saved_bus_mask = match guard.read(bus_stage::BUS_INTR_EN_0) {
            Ok(v) => v,
            Err(errno) => {
                self.stage_errno = Some(errno);
                return Err(NvStatus(0x40));
            }
        };
        self.saved_regs = Some((saved, saved_bus_mask));
        if self.level >= 3
            && unsafe { nv_rs_runtime_engines() && nv_rs_nvlink_enabled() }
            && nv_rs_core::gpu::nvlink_gv100::prebond_gv100_ce_pce2lce(guard)
        {
            // CEs were left disabled with another PCE2LCE map (warm handoff from stock, #134).
            unsafe { nv_rs_bringup_note(self.pci_token, NOTE_CE_PREBOND, 1) };
        }
        if self.level >= 3 {
            let mut state = mc_reset::State {
                gpu_96c: 0,
                gpu_de8: 0,
                mc_1c0: 0,
                kernel_bif_2358: 0,
                intr_16d0: 0,
            };
            let reset = mc_reset::reset_engines(
                &mut McReset(guard),
                mc_reset::Inputs {
                    gpu_1f70_190a: self.gpu_1f70_190a,
                    gpu_52fc,
                    gpu_6d29,
                    gpu_2328_7f9: None,
                    gpu_69e4,
                    gpu_dec,
                },
                &mut state,
                mc_reset::EngineList::all(),
                0,
            );
            Self::note_status(self.pci_token, NOTE_MC_RESET, reset);
            unsafe { nv_rs_bringup_note(self.pci_token, NOTE_MC_RESET_ENABLE, state.gpu_de8) };
            self.mc_reset_status = Some(reset);
        }
        Ok(ExecutedStatus::completed(NvStatus::OK))
    }

    #[inline(never)]
    fn run_init(&mut self) -> Result<ExecutedStatus, NvStatus> {
        let guard = self.guard.as_mut().ok_or(NvStatus::INVALID_LOCK_STATE)?;
        let outcome = match self.mc_reset_status {
            None | Some(Ok(NvStatus::OK)) => mc_load::load(
                &mut McRegisters(guard),
                mc_load::Inputs {
                    gpu_1f70_190a: self.gpu_1f70_190a,
                    gpu_52fc: self.gpu_52fc,
                    gpu_6d29: self.gpu_6d29,
                },
            ),
            Some(Ok(status)) | Some(Err(status)) => Err(status),
        };
        Self::note_status(self.pci_token, NOTE_MC_LOAD, outcome);
        self.mc_load_status = Some(outcome);
        if self.level >= 2 && outcome == Ok(NvStatus::OK) {
            let timer = timer_init_locked(self.lease, guard);
            Self::note_status(
                self.pci_token,
                NOTE_TIMER_INIT,
                timer.map_err(|_| NvStatus::NOT_SUPPORTED),
            );
            self.timer_status = Some(timer);
        }
        Ok(ExecutedStatus::completed(NvStatus::OK))
    }

    #[inline(never)]
    fn run_load(&mut self) -> Result<ExecutedStatus, NvStatus> {
        let guard = self.guard.as_mut().ok_or(NvStatus::INVALID_LOCK_STATE)?;
        let pci = self.pci_token;
        let outcome = self.mc_load_status.unwrap_or(Err(NvStatus::NOT_SUPPORTED));
        // Levels 7 to 9 keep BAR2 bound until their own end, so levels 5 and
        // up run inside the BAR2 step (`upper_levels`); otherwise they follow it.
        let mut upper = Upper {
            firmware: self.firmware.as_ref(),
            level: self.level,
            ran: false,
            nvdec: None,
            fifo: None,
            graphics: None,
            acr: None,
            pmu: None,
        };
        let mut bar1: Option<Result<(), i32>> = None;
        let bar2 = if self.level >= 4 && outcome == Ok(NvStatus::OK) {
            Some(bar2_bringup(
                self.lease,
                guard,
                self.verified_display,
                if self.level >= 7 {
                    Some(&mut upper)
                } else {
                    None
                },
                if self.bar1_option {
                    Some(&mut bar1)
                } else {
                    None
                },
            ))
        } else {
            if self.bar1_option {
                // The option needs the bound BAR2 space of level 4.
                bar1_bringup::not_run(pci);
                bar1 = Some(Err(-95));
            }
            None
        };
        let ran = upper.ran;
        let (upper_nvdec, upper_fifo, graphics, acr, pmu) = (
            upper.nvdec,
            upper.fifo,
            upper.graphics,
            upper.acr,
            upper.pmu,
        );
        let nvdec = match &self.firmware {
            _ if ran => upper_nvdec,
            Some(firmware) if outcome == Ok(NvStatus::OK) => {
                Some(nvdec_bringup::run(self.lease, guard, firmware).map(|_| ()))
            }
            _ => None,
        };
        // After level 5 completed, on the heap model level 4 computed.
        let fifo = match (&bar2, &nvdec) {
            _ if ran => upper_fifo,
            (Some(Ok(heap)), Some(Ok(()))) if self.level >= 6 => {
                Some(fifo_bringup::run(self.lease, guard, *heap, None).map(|_| ()))
            }
            _ => {
                if self.level >= 6 {
                    unsafe {
                        nv_rs_bringup_note(
                            pci,
                            fifo_bringup::NOTE_STAGE,
                            fifo_bringup::STAGE_NOT_RUN,
                        )
                    };
                }
                None
            }
        };
        if self.level >= 8 && !ran {
            acr_bringup::not_run(pci);
            if self.level >= 9 {
                pmu_bringup::not_run(pci);
            }
        } else if self.level == 7 && !ran {
            gr_bringup::not_run(pci);
        }
        self.upper_ran = ran;
        self.bar2_result = bar2;
        self.nvdec_result = nvdec;
        self.fifo_result = fifo;
        self.graphics_result = graphics;
        self.acr_result = acr;
        self.pmu_result = pmu;
        self.bar1_result = bar1;
        Ok(ExecutedStatus::completed(NvStatus::OK))
    }

    #[inline(never)]
    fn teardown(&mut self) -> Result<(), i32> {
        let Some((saved, saved_bus_mask)) = self.saved_regs.take() else {
            return Ok(());
        };
        // (Review finding F6.) The inventory is logged with the level's state,
        // as before, but its failure no longer skips the restores: both writes
        // are attempted whatever the inventory, the lock or the other write
        // returned, and the first error is reported afterwards.
        let inventory_result = if self.inventory {
            log_inventory(self.lease)
        } else {
            Ok(())
        };
        let mut regions_clear = true;
        let restored = match unsafe { self.lease.lock_register_io() }
            .or_else(|_| unsafe { self.lease.lock_register_io() })
        {
            Ok(mut guard) => {
                let pmc = guard.write(mc_load::PMC_ENABLE, saved);
                unsafe { nv_rs_os_busy_us(2) };
                let bus = if self.mc_reset_status.is_some() {
                    guard.write(bus_stage::BUS_INTR_EN_0, saved_bus_mask)
                } else {
                    Ok(())
                };
                let restored = nv_rs_core::gpu::level_guard::first_error([pmc, bus]);
                // Levels 8 and 9: the protected regions once more, as the last
                // register access of the run.
                if self.level >= 8 && self.upper_ran {
                    regions_clear = acr_bringup::regions_clear_at_end(&mut guard);
                }
                restored
            }
            Err(error) => Err(error),
        };
        if restored.is_err() && !self.pci_token.is_null() {
            unsafe { nv_rs_bringup_note(self.pci_token, NOTE_RESTORE_FAILED, saved) };
        }
        inventory_result?;
        restored?;
        if !regions_clear {
            return Err(-5);
        }
        Ok(())
    }

    #[inline(never)]
    fn finish_result(
        &mut self,
        pre_init_outcome: Result<NvStatus, NvStatus>,
        init_outcome: Option<Result<NvStatus, NvStatus>>,
        load_outcome: Option<Result<NvStatus, NvStatus>>,
    ) -> Result<(), i32> {
        let teardown_result = self.teardown();
        teardown_result?;
        if let Some(errno) = self.stage_errno {
            return Err(errno);
        }
        if let Some(outcome) = self.mc_load_status {
            match outcome {
                Ok(NvStatus::OK) => {}
                Ok(status) | Err(status) => return Err(status_errno(status)),
            }
        }
        match self.timer_status {
            None | Some(Ok(NvStatus::OK)) => {}
            Some(Ok(status)) => return Err(status_errno(status)),
            Some(Err(error)) => return Err(error),
        }
        self.bar2_result
            .map_or(Ok(()), |result| result.map(|_| ()))?;
        self.nvdec_result.unwrap_or(Ok(()))?;
        self.fifo_result.unwrap_or(Ok(()))?;
        self.graphics_result.unwrap_or(Ok(()))?;
        self.acr_result.unwrap_or(Ok(()))?;
        self.pmu_result.unwrap_or(Ok(()))?;
        self.bar1_result.unwrap_or(Ok(()))?;
        let pre_status = pre_init_outcome.map_err(status_errno)?;
        if pre_status != NvStatus::OK {
            return Err(status_errno(pre_status));
        }
        if let Some(outcome) = init_outcome {
            let status = outcome.map_err(status_errno)?;
            if status != NvStatus::OK {
                return Err(status_errno(status));
            }
        }
        if let Some(outcome) = load_outcome {
            let status = outcome.map_err(status_errno)?;
            if status != NvStatus::OK {
                return Err(status_errno(status));
            }
        }
        if self.runtime {
            Ok(())
        } else {
            Err(-95)
        }
    }
}

impl stage::Services for StageOwner<'_> {
    fn acquire_gpu_locks(&mut self) -> Result<ExecutedStatus, NvStatus> {
        if self.guard.is_some() {
            return Err(NvStatus::INVALID_LOCK_STATE);
        }
        // First open runs on one sleepable task, which also drops the guard.
        let guard = unsafe { self.lease.lock_register_io() };
        self.guard = Some(guard.map_err(|_| NvStatus(0x40))?);
        Ok(ExecutedStatus::completed(NvStatus::OK))
    }
    fn release_gpu_locks(&mut self) {
        self.guard = None;
    }
    fn sanity(&mut self) -> Result<Sanity, NvStatus> {
        let guard = self.guard.as_mut().ok_or(NvStatus::INVALID_LOCK_STATE)?;
        unsafe {
            device_software::with(self.lease, guard, |view| {
                view.parent.with_image(|image| Sanity {
                    gpu_908: u32::from_le_bytes([
                        image[0x908],
                        image[0x909],
                        image[0x90a],
                        image[0x90b],
                    ]),
                    connected_915: image[0x915] != 0,
                    gpu_917: image[0x917] != 0,
                    gpu_918: u16::from_le_bytes([image[0x918], image[0x919]]),
                    gpu_91d: image[0x91d] != 0,
                })
            })
        }
        .map_err(|_| NvStatus(0x40))?
        .map_err(|_| NvStatus(0x40))
    }
    fn state_pre_init(&mut self) -> Result<ExecutedStatus, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.run_pre_init()
    }
    fn state_init(&mut self) -> Result<ExecutedStatus, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.run_init()
    }
    fn state_load(&mut self, _flags: u32) -> Result<ExecutedStatus, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.run_load()
    }
    fn record_init_status(&mut self, status: NvStatus) -> Result<(), NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        let mut table = [self.probed_gpu];
        let _ = stage::set_init_status(&mut table, self.probed_gpu.gpu_id, status);
        self.probed_gpu = table[0];
        Ok(())
    }
    fn gpu_e01(&mut self) -> Result<bool, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(self.gpu_e01)
    }
    fn nv038618(&mut self) -> Result<bool, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(false)
    }
    fn nv033863(&mut self) -> Result<Option<Nv033863Record>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv026825(&mut self, _: Nv033863Record) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn gpu_4de7_and_52f9(&mut self) -> Result<bool, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(self.gpu_4de7_and_52f9)
    }
    fn instance_3b124(&mut self) -> Result<Option<bool>, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn nv060518(&mut self) -> Result<ExecutedStatus, NvStatus> {
        Err(NvStatus::NOT_SUPPORTED)
    }
    fn link_encryption(&mut self) -> Result<bool, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(false)
    }
    fn attach_mask(&mut self) -> Result<u32, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(1)
    }
    fn system_encryption(&mut self) -> Result<bool, NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        Ok(self.system_encryption)
    }
    fn set_system_encryption(&mut self, enabled: bool) -> Result<(), NvStatus> {
        if self.level == 0 {
            return Err(NvStatus::NOT_SUPPORTED);
        }
        self.system_encryption = enabled;
        Ok(())
    }
    fn diagnostic(&mut self, _: stage::Diagnostic) {}
}

#[inline(never)]
pub(crate) fn effective_force_pcie_gen(pci: *mut core::ffi::c_void) -> u32 {
    let global = unsafe { nv_rs_force_pcie_gen() };
    let (mut domain, mut bus, mut dev, mut func) = (0u16, 0u8, 0u8, 0u8);
    if unsafe { nv_rs_pci_bdf(pci, &mut domain, &mut bus, &mut dev, &mut func) } {
        let mut buf = [core::mem::MaybeUninit::<u8>::uninit(); 256];
        let n = unsafe { nv_rs_force_pcie_gen_map_copy(buf.as_mut_ptr().cast::<u8>(), 256) }
            .min(256);
        if n > 0 {
            let slice = unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), n) };
            return nv_rs_core::gpu::pcie_bif::effective_pcie_gen_for_bdf(
                global, slice, domain, bus, dev, func,
            );
        }
    }
    global
}

/// Applies the opt-in `force_pcie_gen` / `force_pcie_gen_map` override (#168), clamping to both
/// the GPU's `device_max` and the upstream root port / bridge `PCI_EXP_LNKCAP` max speed.
/// Returns `Some((before, target, after))` if a link speed transition was attempted and succeeded.
#[inline(never)]
pub(crate) fn apply_opt_in_pcie_gen_override<R: nv_rs_core::gpu::registers::RegisterIo>(
    pci: *mut core::ffi::c_void,
    io: &mut R,
    device_max: nv_rs_core::gpu::pcie_bif::PcieSpeed,
    delay_us: impl FnMut(u32),
) -> Option<(
    nv_rs_core::gpu::pcie_bif::PcieSpeed,
    nv_rs_core::gpu::pcie_bif::PcieSpeed,
    nv_rs_core::gpu::pcie_bif::PcieSpeed,
)> {
    let req_gen = effective_force_pcie_gen(pci);
    let upstream_raw = unsafe { nv_rs_pci_upstream_max_gen(pci) };
    nv_rs_core::gpu::pcie_bif::apply_pcie_gen_override_with_upstream(
        req_gen,
        device_max,
        upstream_raw,
        || unsafe { nv_rs_pci_upstream_get_target_gen(pci) },
        |target_gen| unsafe { nv_rs_pci_upstream_set_target_gen(pci, target_gen) },
        io,
        delay_us,
    )
}

#[inline(never)]
fn run_first_open_stages(
    lease: &GpuLease,
    inventory: bool,
    runtime: bool,
    level: u32,
) -> Result<(), i32> {
    if inventory {
        log_inventory(lease)?;
    }
    // Opt-in PCIe link-speed override for Volta / CMP 100-210 & legacy hosts (#168).
    #[cfg(not(nv_rs_edu_guest))]
    if level >= 1 {
        let pci = lease.pci_token();
        if effective_force_pcie_gen(pci) >= 2 {
            let mut guard = unsafe { lease.lock_register_io() }?;
            let _ = apply_opt_in_pcie_gen_override(
                pci,
                &mut guard,
                nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen3,
                |us| unsafe { nv_rs_os_busy_us(us) },
            );
        }
    }
    // Level 5+ needs the firmware container. Request it while the register lock
    // is not held (`request_firmware` may sleep).
    let firmware = if level >= 5 {
        let pci = unsafe { lease.lock_register_io() }?.pci_token();
        Some(unsafe { LoadedPack::request_gv100(pci) })
    } else {
        None
    };
    let bar1_option = unsafe { nv_rs_bringup_bar1() };
    let mut stages = StageOwner::new(lease, firmware, level, runtime, inventory, bar1_option);
    let pre_init_outcome = stage::pre_init(&mut stages);
    let mut init_outcome = None;
    let mut load_outcome = None;
    if level >= 1 && pre_init_outcome == Ok(NvStatus::OK) {
        let init = stage::init(&mut stages);
        init_outcome = Some(init);
        if init == Ok(NvStatus::OK) {
            load_outcome = Some(stage::load(&mut stages, 0));
        }
    }
    stages.finish_result(pre_init_outcome, init_outcome, load_outcome)
}

/// Note codes for Maxwell (`GM107`–`GM206`) & Pascal (`GP100`–`GP108`) pre-GSP bring-up.
const NOTE_LEGACY_CHIP: u32 = 0x4c47_0001;
const NOTE_LEGACY_STAGE: u32 = 0x4c47_0002;
const NOTE_LEGACY_ACR: u32 = 0x4c47_0003;
const NOTE_LEGACY_FECS_SZ: u32 = 0x4c47_0004;
const NOTE_LEGACY_FW: u32 = 0x4c47_0005;
const NOTE_LEGACY_ACR_MB0: u32 = 0x4c47_0006;
const NOTE_LEGACY_HBM_RESTORE_FAIL: u32 = 0x4c47_0007;
const NOTE_LEGACY_HBM_LOCK_FAIL: u32 = 0x4c47_0008;

const LEGACY_ACR_MAX_IMAGE: usize = 24_576;
/// GM107 FECS/GPCCS boot: microseconds until init-complete, or a negative errno.
const NOTE_LEGACY_CTXSW: u32 = 0x4c47_0007;
/// PMC_ENABLE (`0x200`) at the two pre-activate stages, to locate where GM107 drops the
/// copy-engine bits (hwtest 7: CE0 bit 6 and GRCE bit 21 in reset vs stock; the other two
/// stages are noted in rmapi_engine as 47470074 / 47470075).
const NOTE_LEGACY_PMC_WARM: u32 = 0x4c47_0008; // first BAR0 read of this bring-up
const NOTE_LEGACY_PMC_CTXSW: u32 = 0x4c47_0009; // after boot_gm10x_ctxsw
// hwtest 10: nouveau's GM107 bring-up order (`nvkm_mc_reset` of PFIFO bit 8 + GR bit 12, then
// `gk104_fifo_init`) run before the FECS ctxsw, since `0x2640` still said "TSG 2" before our
// first submit in tests 6-10.
const NOTE_LEGACY_PMC_RESET: u32 = 0x4c47_000a; // 0x200 after the PFIFO/GR mc reset
const NOTE_LEGACY_PBDMA_ENABLE: u32 = 0x4c47_000b; // 0x204 read back after writing all ones
const NOTE_LEGACY_PBDMA_MAP: u32 = 0x4c47_000c; // 0x2390 PBDMA0 -> runlist map

/// GM107 GR netlist descriptor (580.178.04 `nv-kernel.o_binary`), carried in `gm20x.fw`.
/// Stock GM107 runs this one: its FECS code is byte-identical to FECS IMEM dumped under the
/// stock driver. The earlier pick, 0x114_82b8, has FECS ucode that hangs on a 0x122230/34
/// handshake GM107 never answers.
const GM10X_NETLIST: u32 = 0x114_7e08;
/// Decoded netlist storage: the record declares 74,120 bytes.
const GM10X_NETLIST_BYTES: usize = 0x1_4000;

struct Gm10xCtxswScratch {
    ws: nv_rs_core::gpu::firmware_unpack::Workspace,
    netlist: [u8; GM10X_NETLIST_BYTES],
}

/// Writes `data` to a Falcon's DMEM and `code` to its IMEM from offset 0 through the
/// auto-incrementing PIO ports (`+0x1c0/0x1c4` DMEM, `+0x180/0x184` IMEM with one tag per
/// 256-byte block at `+0x188`), as nouveau `gf100_gr_init_fw` and nvgpu
/// `gr_gk20a_load_ctxsw_ucode_segments` do for non-secure ctxsw ucode.
fn falcon_load_nonsecure(
    guard: &mut LockedGpuRegisters,
    base: u32,
    code: &[u8],
    data: &[u8],
) -> Result<(), i32> {
    let word = |bytes: &[u8], off: usize| -> u32 {
        let mut w = [0u8; 4];
        for (k, slot) in w.iter_mut().enumerate() {
            if let Some(&b) = bytes.get(off + k) {
                *slot = b;
            }
        }
        u32::from_le_bytes(w)
    };
    guard.write(base + 0x1c0, 0x0100_0000)?;
    let mut off = 0;
    while off < data.len() {
        guard.write(base + 0x1c4, word(data, off))?;
        off += 4;
    }
    guard.write(base + 0x180, 0x0100_0000)?;
    for block in 0..code.len().div_ceil(256) {
        guard.write(base + 0x188, block as u32)?;
        for j in 0..64 {
            guard.write(base + 0x184, word(code, block * 256 + j * 4))?;
        }
    }
    Ok(())
}

/// Sends one FECS ctxsw method the way nouveau `gf100_gr_fecs_ctrl_ctxsw` / nvgpu
/// `gr_gk20a_submit_fecs_method_op` do: clear `CTXSW_MAILBOX(0)` through its clear register
/// (`0x409840`), write the data (`0x409500`) and the method (`0x409504`), then poll
/// `CTXSW_MAILBOX(0)` (`0x409800`) for a non-zero reply (up to 2 ms).
fn gm10x_fecs_method(guard: &mut LockedGpuRegisters, method: u32, data: u32) -> Result<u32, i32> {
    guard.write(0x0040_9840, u32::MAX)?;
    guard.write(0x0040_9500, data)?;
    guard.write(0x0040_9504, method)?;
    for _ in 0..100 {
        let reply = guard.read(0x0040_9800)?;
        if reply != 0 {
            return Ok(reply);
        }
        unsafe { nv_rs_os_busy_us(20) };
    }
    Err(-110)
}

/// hwtest 10: nouveau's GM107 bring-up order, run before the FECS ctxsw.
///
/// 1. PMC reset of PFIFO (bit 8) and GR (bit 12): mask off, mask on, read back. Nouveau's
///    `gk104_mc_reset[]` lists only FIFO (bit 8) plus PMU (bit 13); bit 12 is the GR bit from
///    the pre-GK104 tables (`subdev/mc/gf100.c:30`), included here as requested.
/// 2. `gk104_fifo_init` (`engine/fifo/gk104.c:665-691`): PBDMA enable, per-PBDMA `0x4013c`
///    mask / `0x40108` INTR ack / `0x4010c` INTREN plus the HCE pair `0x40148`/`0x4014c`,
///    `0x2254` BAR1 base, `0x2100` PFIFO intr ack, `0x2140` control enable.
///
/// Tests 6-10 all saw `0x2640` = `0x10021002` ("TSG 2") before our first submit with the
/// runlists unschedulable-looking; this is what nouveau leaves behind before any runlist work.
#[inline(never)]
/// 29bw: retrain the GPU's PCIe link to 8 GT/s. The die comes to us at 2.5 GT/s: stock
/// raises the link during its init and drops it back to 2.5 GT/s when it unloads (warm-stock),
/// and every host and die-to-die copy then ran at the Gen1 x8 ceiling (~1.6 GB/s, 29bv).
/// Sequence copied from the stock GM107 trace (mmio-mmio2.txt l.309542-309551; nouveau
/// gk104_pcie_set_link_speed uses the same 0x8c040 field): 0x8b8c0 bit 2 set, 0x8c040 speed
/// field bits 19:18 = 0 (8 GT/s), trigger bit 0, wait for it to clear, 0x8b8c0 bit 2 restored.
/// Link status before/after: 0x88088 (PCIe Link Status mirror, speed in bits 19:16).
fn gm107_pcie_link_gen3(guard: &mut LockedGpuRegisters, pci: *mut core::ffi::c_void) {
    const NOTE_PCIE_LNKSTA_BEFORE: u32 = 0x4c47_0020;
    const NOTE_PCIE_LNKSTA_AFTER: u32 = 0x4c47_0021;
    const NOTE_PCIE_TRIGGER_POLLS: u32 = 0x4c47_0022;
    let before = guard.read(0x8_8088).unwrap_or(0);
    unsafe { nv_rs_bringup_note(pci, NOTE_PCIE_LNKSTA_BEFORE, before) };
    let b8c0 = guard.read(0x8_b8c0).unwrap_or(0);
    let _ = guard.write(0x8_b8c0, b8c0 | 0x4);
    let cfg = guard.read(0x8_c040).unwrap_or(0) & !0x000c_0000;
    let _ = guard.write(0x8_c040, cfg);
    let _ = guard.write(0x8_c040, cfg | 0x1);
    // Stock saw bit 0 clear after ~7.4 ms; bound the wait well past that.
    let mut polls = 0u32;
    while polls < 200_000 {
        if guard.read(0x8_c040).unwrap_or(0) & 0x1 == 0 {
            break;
        }
        polls += 1;
    }
    let _ = guard.write(0x8_b8c0, b8c0);
    unsafe {
        nv_rs_bringup_note(pci, NOTE_PCIE_TRIGGER_POLLS, polls);
        nv_rs_bringup_note(pci, NOTE_PCIE_LNKSTA_AFTER, guard.read(0x8_8088).unwrap_or(0));
    }
}

/// GM107: the CPU side of stock's switch to P0 clocks, replayed verbatim from the stock trace
/// (mmio-mmio2.txt l.309443-309485 voltage, 309605-309712 GPCPLL and the 0x137040 PLL,
/// 310932-310972 the 0x1370e0 PLL). Stock tears these back down to boot clocks when it
/// unloads, so after the warm step the dies ran at ~365 MHz effective SM clock; with this
/// they run at stock's 936 MHz (hwtest 29cy). `gm107_start_n` picks another NDIV for the final
/// slide (stock: 37), the same field the `gm107_gpc_n` sysfs file moves. The memory clock (a PMU
/// script on stock) is not changed here. Skipped unless the PLLs are in the state stock started from.
/// Polls: PLL lock = bit 17 of the PLL config; NDIV slide done = 0x1328a0 bit 24 (nvgpu
/// `trim_gpc_bcast_gpcpll_ndiv_slowdown_debug` `pll_dynramp_done_synced`).
fn gm107_clocks_up(guard: &mut LockedGpuRegisters, pci: *mut core::ffi::c_void) {
    const NOTE_CLK_RESULT: u32 = 0x4c47_0030;
    const NOTE_CLK_SRC: u32 = 0x4c47_0031;
    const LOCK: u32 = 0x2_0000;
    let rd = |g: &mut LockedGpuRegisters, r: u32| g.read(r).unwrap_or(0);
    let wr = |g: &mut LockedGpuRegisters, r: u32, v: u32| {
        let _ = g.write(r, v);
    };
    let wait = |g: &mut LockedGpuRegisters, r: u32, bit: u32| -> bool {
        (0..100_000).any(|_| g.read(r).unwrap_or(0) & bit != 0)
    };
    let note = |code: u32| unsafe { nv_rs_bringup_note(pci, NOTE_CLK_RESULT, code) };
    if unsafe { nv_rs_gm107_clocks() } == 0 {
        return note(0xd15a);
    }
    if rd(guard, 0x13_7100) != 0
        || rd(guard, 0x13_7000) != 0x1_0000
        || rd(guard, 0x13_7040) != 0x1_0000
        || rd(guard, 0x13_70e0) != 0x1_0000
    {
        return note(0xbad0);
    }
    // 1. Voltage: PWM period 0x60, duty -> 0x2e -> 0x46 (bit 31 = latch).
    wr(guard, 0x2_0340, 0x60);
    wr(guard, 0x2_0344, 0x8000_002e);
    unsafe { nv_rs_os_busy_us(300) };
    wr(guard, 0x2_0340, 0x60);
    wr(guard, 0x2_0344, 0x8000_0046);
    unsafe { nv_rs_os_busy_us(1300) };
    // 2. GPCPLL.
    for (r, v) in [
        (0x13_7140, 0x8710_0606),
        (0x13_7120, 0x3),
        (0x13_7004, 0x2_1408),
        (0x13_701c, 0x4100_1d14),
        (0x13_7014, 0xe600_1e80),
        (0x13_7010, 0xe24),
        (0x13_7014, 0xe600_1e00),
        (0x13_7014, 0xe600_1e80),
        (0x13_7010, 0xe1a),
        (0x13_7014, 0xe600_1e00),
        (0x13_7014, 0xe600_1e00),
        (0x13_7000, 0x1_0001),
        (0x13_7000, 0x1_0021),
    ] {
        wr(guard, r, v);
    }
    if !wait(guard, 0x13_7000, LOCK) {
        return note(0xbad1);
    }
    for (r, v) in [
        (0x13_7000, 0x1_0025),
        (0x13_7100, 0x1),
        (0x13_7160, 0x1000_0003),
        (0x13_7004, 0x1_1408),
        (0x13_7014, 0xe600_1e80),
        (0x13_7010, 0xe1a),
        (0x13_7014, 0xe600_1e00),
        (0x13_701c, 0x4140_1d14),
        (0x13_700c, 0x0200_f4f0),
        (0x13_7004, 0x1_0008 | (unsafe { nv_rs_gm107_start_n() } << 8)),
        (0x13_701c, 0xc140_1d14),
    ] {
        wr(guard, r, v);
    }
    if !wait(guard, 0x13_28a0, 0x100_0000) {
        return note(0xbad2);
    }
    for (r, v) in [(0x13_700c, 0x0200_f4f4), (0x13_701c, 0x4140_1d14), (0x13_701c, 0x4100_1d14)] {
        wr(guard, r, v);
    }
    // 3. PLL 0x137040.
    for (r, v) in [
        (0x13_7148, 0x8120_0202),
        (0x13_7128, 0x3),
        (0x13_7044, 0x1_441d),
        (0x13_7040, 0x1_0001),
    ] {
        wr(guard, r, v);
    }
    if !wait(guard, 0x13_7040, LOCK) {
        return note(0xbad3);
    }
    for (r, v) in [(0x13_7040, 0x1_0005), (0x13_7100, 0x5), (0x13_7168, 0x3000_0003)] {
        wr(guard, r, v);
    }
    // 4. PLL 0x1370e0.
    for (r, v) in [
        (0x13_715c, 0x8120_0202),
        (0x13_713c, 0x3),
        (0x13_70e4, 0x1_2711),
        (0x13_70e0, 0x1_0001),
    ] {
        wr(guard, r, v);
    }
    if !wait(guard, 0x13_70e0, LOCK) {
        return note(0xbad4);
    }
    for (r, v) in [
        (0x13_70e0, 0x1_0005),
        (0x13_726c, 0x8120_0002),
        (0x13_717c, 0x6000_0003),
        (0x13_717c, 0x6000_0103),
        (0x13_7270, 0x8120_0301),
    ] {
        wr(guard, r, v);
    }
    unsafe { nv_rs_bringup_note(pci, NOTE_CLK_SRC, rd(guard, 0x13_7100)) };
    note(0x600d);
}

fn gm107_mc_reset_and_fifo_init(
    guard: &mut LockedGpuRegisters,
    pci: *mut core::ffi::c_void,
) {
    const PMC_RESET_PFIFO_GR: u32 = 0x0000_1100; // bit 8 = PFIFO, bit 12 = GR
    let pmc = guard.read(0x200).unwrap_or(0);
    let _ = guard.write(0x200, pmc & !PMC_RESET_PFIFO_GR);
    let cleared = guard.read(0x200).unwrap_or(0);
    let _ = guard.write(0x200, cleared | PMC_RESET_PFIFO_GR);
    unsafe {
        nv_rs_bringup_note(pci, NOTE_LEGACY_PMC_RESET, guard.read(0x200).unwrap_or(0));
    }
    // hwtest 29o: stock runs with PMC_ENABLE 0xbc35f16d by the golden save (mmio-mmio2.txt
    // l.304153); ours was 0xf011312c, missing bits 0, 6, 14, 15, 18, 21, 26, 27
    // (0x0c24c041). FECS's context-load handshake (0x2771 -> 0xdbf: 0x122230 = 0x1e,
    // poll 0x122234) reads 0xbadf5000 and never completes (29l/29n). Enable the units
    // stock has on (bit 30, on here and off in stock, is left alone).
    const STOCK_PMC_EXTRA: u32 = 0x0c24_c041;
    let pmc_before = guard.read(0x200).unwrap_or(0);
    let _ = guard.write(0x200, pmc_before | STOCK_PMC_EXTRA);
    unsafe {
        nv_rs_bringup_note(pci, 0x4747_0e30, pmc_before);
        nv_rs_bringup_note(pci, 0x4747_0e31, guard.read(0x200).unwrap_or(0));
    }
    // Nouveau counts PBDMAs by writing all-ones to the enable register and popping the read
    // back (`engine/fifo/gk104.c:597-598`), then enables `(1 << n) - 1` (`:672`).
    let _ = guard.write(0x204, 0xffff_ffff);
    let enable = guard.read(0x204).unwrap_or(0);
    let pbdma_nr = usize::min(enable.count_ones() as usize, 8usize);
    unsafe {
        nv_rs_bringup_note(pci, NOTE_LEGACY_PBDMA_ENABLE, enable);
    }
    let _ = guard.write(0x204, (1u32 << pbdma_nr) - 1u32);
    for i in 0..pbdma_nr {
        let base = 0x40100u32 + (i as u32) * 0x2000u32;
        let ctl = guard.read(base + 0x3c).unwrap_or(0);
        let _ = guard.write(base + 0x3c, ctl & !0x1000_0100u32);
        let _ = guard.write(base + 0x08, 0xffff_ffff);
        let _ = guard.write(base + 0x0c, 0xffff_feff);
        let _ = guard.write(base + 0x48, 0xffff_ffff);
        let _ = guard.write(base + 0x4c, 0xffff_ffff);
    }
    // Nouveau ORs the BAR1 offset of the user context into `0x2254` (`fifo->user.bar.offset
    // >> 12`); we keep 0, which is what activate_legacy already writes there.
    let _ = guard.write(0x2254, 0x1000_0000);
    let _ = guard.write(0x2100, 0xffff_ffff);
    let _ = guard.write(0x2140, 0x7fff_ffff);
    // 29t: the rest of stock's GM107 FIFO init (mmio-mmio2.txt l.304167-304190), copied
    // verbatim: 0x2528, the PBDMA interrupt enables / timeouts, 0x26a4/0x26ac/0x2a04, 0xe208.
    for &(reg, val) in GM107_STOCK_FIFO_INIT.iter() {
        let _ = guard.write(reg, val);
    }
    unsafe {
        nv_rs_bringup_note(pci, NOTE_LEGACY_PBDMA_MAP, guard.read(0x2390).unwrap_or(0));
    }
}

/// Stock GM107 FIFO init writes our bring-up did not make (mmio-mmio2.txt l.304167-304190).
static GM107_STOCK_FIFO_INIT: [(u32, u32); 17] = [
    (0x2528, 0x8000_0000),
    (0x4_013c, 0xefef_f6ff), (0x4_0108, 0xffff_ffff), (0x4_010c, 0xffff_f7ff),
    (0x4_0148, 0xffff_ffff), (0x4_014c, 0xffff_ffff),
    (0x4_213c, 0xefef_f6ff), (0x4_2108, 0xffff_ffff), (0x4_210c, 0xffff_f7ff),
    (0x4_2148, 0xffff_ffff), (0x4_214c, 0xffff_ffff),
    (0x26a4, 0xc242), (0x26ac, 0x100), (0x2a04, 0xbfff_ffff),
    (0x4_012c, 0xffff), (0x4_212c, 0xffff), (0xe208, 0x600),
];

/// hwtest 29: decode + stash the GM107 PMU image (bundle 0x11437b8 tag 0x23,
/// descriptor 0x114f638, 0x1d700 B — the "GM20x PMU LS" image stock boots non-secure
/// on GM107; every descriptor field matches handoff/stock-pmu-boot.txt). `run_gm107_golden`
/// picks it up via `gm107_pmu_image_ref` and boots the PMU before the golden replay.
/// Returns 0 on success, negative on failure (noted by the caller).
fn unpack_gm107_pmu_image(
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
) -> i32 {
    use nv_rs_core::gpu::firmware_unpack;

    const PMU_IMAGE_DESCRIPTOR: u32 = 0x114_f638;
    const PMU_IMAGE_BYTES: usize = 0x1_d700;

    unsafe extern "C" {
        fn nv_rs_clock_store_alloc(bytes: usize) -> *mut core::ffi::c_void;
    }
    struct ScratchGuard(*mut core::ffi::c_void);
    impl Drop for ScratchGuard {
        fn drop(&mut self) {
            unsafe extern "C" {
                fn nv_rs_clock_store_free(pointer: *mut core::ffi::c_void) -> i32;
            }
            let _ = unsafe { nv_rs_clock_store_free(self.0) };
        }
    }

    struct Scratch {
        ws: firmware_unpack::Workspace,
        image: [u8; PMU_IMAGE_BYTES],
    }

    let record = match pack.descriptor(PMU_IMAGE_DESCRIPTOR) {
        Some(r) => r,
        None => return -2,
    };
    let ptr = unsafe {
        nv_rs_clock_store_alloc(core::mem::size_of::<Scratch>())
    };
    if ptr.is_null() {
        return -12;
    }
    let _free = ScratchGuard(ptr);
    let scratch = unsafe { &mut *ptr.cast::<Scratch>() };
    let bytes = match firmware_unpack::unpack(
        record.header,
        record.stored,
        &mut scratch.image,
        &mut scratch.ws,
        firmware_unpack::Limits {
            max_output: PMU_IMAGE_BYTES,
            max_blocks: 4096,
            max_symbols: 1 << 24,
        },
    ) {
        Ok(unpacked) => unpacked.bytes(),
        Err(_) => return -22,
    };
    let src = match scratch.image.get(..bytes) {
        Some(s) => s,
        None => return -22,
    };
    #[cfg(not(nv_rs_edu_guest))]
    crate::rmapi_engine::stash_gm107_pmu_image(src);
    0
}

/// GM107 has no ACR, so its FECS and GPCCS run the ctxsw ucode of the GM10x GR netlist
/// loaded non-secure: regions 0/1 are FECS data/code, 2/3 GPCCS data/code. Once FECS reports
/// init-complete (`CTXSW_MAILBOX(0)` bit 0), sets the ctxsw watchdog (method `0x21`) and asks
/// for the GR context image size (method `0x10`). Returns (microseconds to init-complete,
/// image size).
#[inline(never)]
fn boot_gm10x_ctxsw(
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
) -> Result<(u32, u32), i32> {
    use nv_rs_core::gpu::{
        firmware_unpack::{self, Limits},
        gr_netlist,
    };

    unsafe extern "C" {
        fn nv_rs_clock_store_alloc(bytes: usize) -> *mut core::ffi::c_void;
    }
    struct ScratchGuard(*mut core::ffi::c_void);
    impl Drop for ScratchGuard {
        fn drop(&mut self) {
            unsafe extern "C" {
                fn nv_rs_clock_store_free(pointer: *mut core::ffi::c_void) -> i32;
            }
            let _ = unsafe { nv_rs_clock_store_free(self.0) };
        }
    }

    let record = pack.descriptor(GM10X_NETLIST).ok_or(-2)?;
    let ptr = unsafe { nv_rs_clock_store_alloc(core::mem::size_of::<Gm10xCtxswScratch>()) };
    if ptr.is_null() {
        return Err(-12);
    }
    let _free = ScratchGuard(ptr);
    let scratch = unsafe { &mut *ptr.cast::<Gm10xCtxswScratch>() };
    let bytes = firmware_unpack::unpack(
        record.header,
        record.stored,
        &mut scratch.netlist,
        &mut scratch.ws,
        Limits {
            max_output: GM10X_NETLIST_BYTES,
            max_blocks: 4096,
            max_symbols: 1 << 24,
        },
    )
    .map_err(|_| -22)?
    .bytes();
    let decoded = scratch.netlist.get(..bytes).ok_or(-22)?;
    let netlist = gr_netlist::Netlist::parse(
        decoded,
        gr_netlist::Limits {
            max_bytes: bytes,
            max_regions: 4096,
        },
    )
    .map_err(|_| -22)?;
    let region = |id: u32| netlist.get(id).map(|r| r.bytes).ok_or(-22);
    // Hand the decoded netlist to `activate_legacy` (which owns the VRAM allocator)
    // so it can replay regions 4/5/6/7 and save the golden context (FECS `0x09`).
    #[cfg(not(nv_rs_edu_guest))]
    crate::rmapi_engine::stash_gm107_netlist(decoded);
    let (fecs_data, fecs_code) = (region(0)?, region(1)?);
    let (gpccs_data, gpccs_code) = (region(2)?, region(3)?);

    const GM107_STOCK_GR_HW_INIT_ON: bool = true; // 29ac: full stock block
    if GM107_STOCK_GR_HW_INIT_ON {
        // 29ad bisect: skip the GR debug/config words 0x400080..0x400090.
        const SKIP: [u32; 4] = [0x40_0080, 0x40_0088, 0x40_008c, 0x40_0090];
        for &(reg, val) in GM107_STOCK_GR_HW_INIT.iter() {
            if SKIP.contains(&reg) {
                continue;
            }
            guard.write(reg, val)?;
        }
    }
    for &(reg, val) in GM107_STOCK_GR_GATING.iter() {
        guard.write(reg, val)?;
    }
    guard.write(0x0000_0260, 0)?;
    falcon_load_nonsecure(guard, 0x0040_9000, fecs_code, fecs_data)?;
    falcon_load_nonsecure(guard, 0x0041_a000, gpccs_code, gpccs_data)?;
    guard.write(0x0000_0260, 1)?;
    // Clear CTXSW_MAILBOX(0) and both DMACTLs, then start GPCCS and FECS.
    guard.write(0x0040_9840, u32::MAX)?;
    guard.write(0x0041_a10c, 0)?;
    guard.write(0x0040_910c, 0)?;
    guard.write(0x0041_a100, 2)?;
    guard.write(0x0040_9100, 2)?;
    let mut waited = 0u32;
    while guard.read(0x0040_9800)? & 1 == 0 {
        if waited >= 2_000_000 {
            return Err(-110);
        }
        unsafe { nv_rs_os_busy_us(20) };
        waited += 20;
    }
    // The watchdog method has no reply; send it and clear the mailbox again.
    guard.write(0x0040_9840, u32::MAX)?;
    guard.write(0x0040_9500, 0x3fff_ffff)?; // 29aa: stock value (was nouveau 0x7fffffff)
    guard.write(0x0040_9504, 0x21)?;
    let image_size = gm10x_fecs_method(guard, 0x10, 0)?;
    // 29aa: stock also asks for the zcull (0x16) and PM (0x25) image sizes before any bind
    // (mmio-mmio2.txt l.318922/318929); the FECS method history in DMEM showed we skipped them.
    let _ = gm10x_fecs_method(guard, 0x16, 0);
    let _ = gm10x_fecs_method(guard, 0x25, 0);
    Ok((waited, image_size))
}

struct LegacyAcrScratch {
    ws: nv_rs_core::gpu::firmware_unpack::Workspace,
    image: [u8; LEGACY_ACR_MAX_IMAGE],
    meta: [u8; 64],
}

/// Loads and runs the REA-verified Maxwell/Pascal ACR HS Falcon binary from the packed
/// `gm20x.fw` / `gp100.fw` / `gp10x.fw` container onto `falcon_base` (`0x10a000` PMU or
/// `0x087000` SEC2), returning `MAILBOX0` after Falcon halt.
#[inline(never)]
fn run_legacy_acr_hs_falcon(
    guard: &mut LockedGpuRegisters,
    pack: &nv_rs_core::gpu::firmware_pack::Pack<'_>,
    chip_id: nv_rs_core::gpu::legacy_hal::chip::ChipId,
    falcon_base: u32,
) -> Result<u32, i32> {
    use nv_rs_core::gpu::firmware_unpack::{self, Limits};

    unsafe extern "C" {
        fn nv_rs_clock_store_alloc(bytes: usize) -> *mut core::ffi::c_void;
    }

    let Some((acr_bundle, sig_bundle)) = chip_id.acr_firmware_bundles() else {
        return Ok(0);
    };

    let img_rec = pack.tagged(acr_bundle, 0x23).ok_or(-2)?;
    let hdr_rec = pack.tagged(acr_bundle, 0x18).ok_or(-2)?;
    let ptr = unsafe { nv_rs_clock_store_alloc(core::mem::size_of::<LegacyAcrScratch>()) };
    if ptr.is_null() {
        return Err(-12);
    }
    struct ScratchGuard(*mut core::ffi::c_void);
    impl Drop for ScratchGuard {
        fn drop(&mut self) {
            unsafe extern "C" {
                fn nv_rs_clock_store_free(pointer: *mut core::ffi::c_void) -> i32;
            }
            let _ = unsafe { nv_rs_clock_store_free(self.0) };
        }
    }
    let _free = ScratchGuard(ptr);
    let scratch = unsafe { &mut *ptr.cast::<LegacyAcrScratch>() };

    let limits = Limits {
        max_output: LEGACY_ACR_MAX_IMAGE,
        max_blocks: 1024,
        max_symbols: 1_000_000,
    };
    let img_len = firmware_unpack::unpack(
        img_rec.header,
        img_rec.stored,
        &mut scratch.image,
        &mut scratch.ws,
        limits,
    )
    .map_err(|_| -22)?
    .bytes();
    let hdr_len = firmware_unpack::unpack(
        hdr_rec.header,
        hdr_rec.stored,
        &mut scratch.meta,
        &mut scratch.ws,
        Limits {
            max_output: 64,
            max_blocks: 64,
            max_symbols: 4096,
        },
    )
    .map_err(|_| -22)?
    .bytes();
    if hdr_len < 36 {
        return Err(-22);
    }

    let rd32 = |buf: &[u8], off: usize| -> u32 {
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    };
    let os_code_off = rd32(&scratch.meta, 0) as usize;
    let os_code_sz = rd32(&scratch.meta, 4) as usize;
    let os_data_off = rd32(&scratch.meta, 8) as usize;
    let os_data_sz = rd32(&scratch.meta, 12) as usize;
    let app_code_off = rd32(&scratch.meta, 20) as usize;
    let app_code_sz = rd32(&scratch.meta, 24) as usize;

    // Patch 16-byte HS signature (prod tag 0x3d when SCP debug-mode bit is clear, else dbg 0x39).
    if let Some(loc_rec) = pack.tagged(sig_bundle, 0x3b) {
        if loc_rec.stored.len() >= 4 {
            let patch_loc = rd32(loc_rec.stored, 0) as usize;
            let scp_ctl = guard.read(falcon_base + 0x1008).unwrap_or(0);
            let is_debug = (scp_ctl & (1 << 20)) != 0;
            let sig_rec = if is_debug {
                pack.tagged(sig_bundle, 0x39)
                    .or_else(|| pack.tagged(sig_bundle, 0x3d))
            } else {
                pack.tagged(sig_bundle, 0x3d)
                    .or_else(|| pack.tagged(sig_bundle, 0x39))
            };
            if let Some(sig) = sig_rec {
                if sig.stored.len() >= 16 && patch_loc + 16 <= img_len {
                    for i in 0..16 {
                        scratch.image[patch_loc + i] = sig.stored[i];
                    }
                }
            }
        }
    }

    // Wait for Falcon IMEM/DMEM scrubbing idle (`DMACTL` bits 2:1).
    for _ in 0..10_000 {
        let dma = guard.read(falcon_base + 0x10c)?;
        if (dma & 0x6) == 0 {
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }

    // Helper: upload a 4-byte aligned IMEM slice (with optional SEC bit for HS app code).
    let mut load_imem =
        |dst_off: usize, src_off: usize, len: usize, sec: bool| -> Result<(), i32> {
            if src_off + len > img_len {
                return Err(-22);
            }
            let sec_bit = if sec { 1u32 << 28 } else { 0 };
            guard.write(
                falcon_base + 0x180,
                (dst_off as u32 & 0xffff) | (1 << 24) | sec_bit,
            )?;
            let mut off = 0usize;
            while off < len {
                if (dst_off + off) % 256 == 0 {
                    guard.write(falcon_base + 0x188, ((dst_off + off) >> 8) as u32)?;
                }
                let w = rd32(&scratch.image, src_off + off);
                guard.write(falcon_base + 0x184, w)?;
                off += 4;
            }
            Ok(())
        };

    load_imem(os_code_off, os_code_off, os_code_sz, false)?;
    load_imem(app_code_off, app_code_off, app_code_sz, true)?;

    // Upload OS/app data into DMEM (`DMEMC` +0x1c0 auto-inc, `DMEMD` +0x1c4).
    if os_data_off + os_data_sz > img_len {
        return Err(-22);
    }
    guard.write(falcon_base + 0x1c0, 1 << 24)?;
    let mut off = 0usize;
    while off < os_data_sz {
        let w = rd32(&scratch.image, os_data_off + off);
        guard.write(falcon_base + 0x1c4, w)?;
        off += 4;
    }

    // Kick Falcon HS execution at BOOTVEC=0 and wait for CPUCTL.HALTED (bit 4).
    guard.write(falcon_base + 0x040, 0)?;
    guard.write(falcon_base + 0x104, 0)?;
    guard.write(falcon_base + 0x100, 0x2)?;
    for _ in 0..200_000 {
        let cpuctl = guard.read(falcon_base + 0x100)?;
        if (cpuctl & 0x10) != 0 {
            break;
        }
        unsafe { nv_rs_os_busy_us(1) };
    }
    guard.read(falcon_base + 0x040)
}

/// Executes a slice of `legacy_hal::MmioOp` against a locked BAR0 register guard,
/// returning the last read value (if any). A poll that reads a lost BAR0 or never
/// matches reports `-5` (`-EIO`) / `-110` (`-ETIMEDOUT`) instead of continuing
/// silently with a stale readback.
#[inline(never)]
fn exec_legacy_mmio_ops(
    guard: &mut LockedGpuRegisters,
    ops: &[nv_rs_core::gpu::legacy_hal::MmioOp],
) -> Result<u32, i32> {
    use nv_rs_core::gpu::legacy_hal::MmioOp;
    nv_rs_core::gpu::legacy_hal::pre_gsp_boot::exec_mmio_ops(
        |op| match op {
            MmioOp::Write32 { reg, val } => guard.write(reg, val).map(|()| 0),
            MmioOp::Read32 { reg } => guard.read(reg),
            MmioOp::Poll32 { .. } => Err(-22),
        },
        ops,
        || unsafe { nv_rs_os_busy_us(1) },
    )
    .map_err(|error| match error {
        nv_rs_core::gpu::legacy_hal::pre_gsp_boot::ExecError::Register(errno) => errno,
        nv_rs_core::gpu::legacy_hal::pre_gsp_boot::ExecError::BusLost => -5,
        nv_rs_core::gpu::legacy_hal::pre_gsp_boot::ExecError::Timeout => -110,
    })
}

/// Live pre-GSP bring-up for Maxwell (`GM107`–`GM206`) and Pascal (`GP100`–`GP108`),
/// wired directly to `nv_rs_core::gpu::legacy_hal::{chip, mmu_v1, mmu_v2_pascal, pre_gsp_boot, fifo}`.
///
/// GV100 (Volta) never enters this function and remains 100% on the existing faithful
/// `run_first_open_stages` path.
#[inline(never)]
fn boot_maxwell_pascal_pre_gsp(
    lease: &GpuLease,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
    level: u32,
    runtime: bool,
) -> Result<(), i32> {
    use nv_rs_core::gpu::legacy_hal::chip::ChipId;
    if !runtime || level == 0 || profile.id != ChipId::Gp100 {
        return boot_maxwell_pascal_pre_gsp_inner(lease, profile, level, runtime);
    }
    let mut guard = unsafe { lease.lock_register_io()? };
    let owner_slot = crate::gpu_registry::key_for(lease)?.index() as usize;
    PascalFlushOwnerStore::prepare(owner_slot, &mut guard)?;
    let page = match PascalFlushPage::allocate(owner_slot, &mut guard) {
        Ok(page) => page,
        Err(error) => {
            PascalFlushOwnerStore::cancel(owner_slot, guard.pci_token());
            return Err(error);
        }
    };
    let configured = page.program(&mut guard);
    if let Err(error) = configured {
        return retire_pascal_flush_page(page, &mut guard).and(Err(error));
    }
    drop(guard);

    let result = boot_maxwell_pascal_pre_gsp_inner(lease, profile, level, runtime);
    let mut guard = match unsafe { lease.lock_register_io() } {
        Ok(guard) => guard,
        Err(error) => {
            if let Err(page) = PascalFlushOwnerStore::retain_reserved(page) {
                return Err(PascalFlushRetireFailure {
                    error: -16,
                    owner: Some(page),
                }
                .preserve());
            }
            return Err(error);
        }
    };
    let retired = retire_pascal_flush_page(page, &mut guard);
    result.and(retired)
}

fn retire_pascal_flush_page(
    page: PascalFlushPage,
    guard: &mut LockedGpuRegisters,
) -> Result<(), i32> {
    match page.retire(guard) {
        Ok(()) => Ok(()),
        Err(failure) => Err(failure.preserve()),
    }
}

#[allow(dead_code)] // backing/mapping tokens document and retain the force-close ownership set
struct PascalFlushPage {
    owner_slot: usize,
    pci: *mut core::ffi::c_void,
    dma: crate::dma::LinuxDma,
    backing: nv_rs_core::dma::Backing,
    mapping: nv_rs_core::dma::DeviceMapping,
}

enum PascalFlushOwnerState {
    Reserved(*mut core::ffi::c_void),
    Retiring(*mut core::ffi::c_void),
    Retained(PascalFlushPage),
    RetainedConflict(PascalFlushPage, PascalFlushPage),
    MarkerConflict(*mut core::ffi::c_void, PascalFlushPage),
}

struct PascalFlushOwnerStore(
    core::cell::UnsafeCell<[Option<PascalFlushOwnerState>; crate::gpu_registry::MAX_GPUS]>,
);

// Every access is serialized by the same IRQ-saving registry lock that owns
// the stable GPU slot index. DMA cleanup and MMIO happen only after releasing it.
unsafe impl Sync for PascalFlushOwnerStore {}

static PASCAL_FLUSH_OWNERS: PascalFlushOwnerStore = PascalFlushOwnerStore(
    core::cell::UnsafeCell::new([const { None }; crate::gpu_registry::MAX_GPUS]),
);

impl PascalFlushOwnerStore {
    fn lock() -> usize {
        unsafe extern "C" {
            fn nv_rs_gpu_registry_lock() -> usize;
        }
        unsafe { nv_rs_gpu_registry_lock() }
    }

    fn unlock(flags: usize) {
        unsafe extern "C" {
            fn nv_rs_gpu_registry_unlock(flags: usize);
        }
        unsafe { nv_rs_gpu_registry_unlock(flags) }
    }

    fn prepare(slot: usize, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        let pci = guard.pci_token();
        let flags = Self::lock();
        let slots = unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() };
        let target = &mut slots[slot];
        let retained = match target.take() {
            None => {
                *target = Some(PascalFlushOwnerState::Reserved(pci));
                None
            }
            Some(PascalFlushOwnerState::Retained(page)) if page.pci == pci => {
                *target = Some(PascalFlushOwnerState::Retiring(pci));
                Some(page)
            }
            Some(state) => {
                *target = Some(state);
                Self::unlock(flags);
                return Err(-16);
            }
        };
        Self::unlock(flags);
        if let Some(page) = retained {
            match page.retire_unreserved(guard) {
                Ok(()) => Self::transition_marker(slot, pci, true, None)?,
                Err(failure) => {
                    let error = failure.error;
                    Self::transition_marker(slot, pci, false, failure.owner)?;
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    fn cancel(slot: usize, pci: *mut core::ffi::c_void) {
        let flags = Self::lock();
        let target = &mut unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() }[slot];
        if matches!(target, Some(PascalFlushOwnerState::Reserved(owner)) if *owner == pci) {
            *target = None;
        }
        Self::unlock(flags);
    }

    fn begin_retire(page: &PascalFlushPage) -> Result<(), i32> {
        let slot = page.owner_slot;
        let flags = Self::lock();
        let target = &mut unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() }[slot];
        let result = match target {
            Some(PascalFlushOwnerState::Reserved(pci)) if *pci == page.pci => {
                *target = Some(PascalFlushOwnerState::Retiring(page.pci));
                Ok(())
            }
            _ => Err(-16),
        };
        Self::unlock(flags);
        result
    }

    fn retain_reserved(page: PascalFlushPage) -> Result<(), PascalFlushPage> {
        let slot = page.owner_slot;
        let pci = page.pci;
        let flags = Self::lock();
        let target = &mut unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() }[slot];
        if matches!(target, Some(PascalFlushOwnerState::Reserved(owner)) if *owner == pci) {
            *target = Some(PascalFlushOwnerState::Retained(page));
            Self::unlock(flags);
            return Ok(());
        }
        Self::unlock(flags);
        Err(page)
    }

    fn transition_marker(
        slot: usize,
        pci: *mut core::ffi::c_void,
        reserve: bool,
        retained: Option<PascalFlushPage>,
    ) -> Result<(), i32> {
        let flags = Self::lock();
        let target = &mut unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() }[slot];
        let result = if matches!(target, Some(PascalFlushOwnerState::Retiring(owner)) if *owner == pci)
        {
            *target = retained.map(PascalFlushOwnerState::Retained).or_else(|| {
                reserve.then_some(PascalFlushOwnerState::Reserved(pci))
            });
            Ok(())
        } else {
            Err(-16)
        };
        Self::unlock(flags);
        result
    }

    fn retain_retiring(page: PascalFlushPage) {
        let slot = page.owner_slot;
        let pci = page.pci;
        let flags = Self::lock();
        let target = &mut unsafe { &mut *PASCAL_FLUSH_OWNERS.0.get() }[slot];
        *target = match target.take() {
            Some(PascalFlushOwnerState::Retiring(owner)) if owner == pci => {
                Some(PascalFlushOwnerState::Retained(page))
            }
            Some(PascalFlushOwnerState::Retained(prior)) => {
                Some(PascalFlushOwnerState::RetainedConflict(prior, page))
            }
            Some(PascalFlushOwnerState::Reserved(owner))
            | Some(PascalFlushOwnerState::Retiring(owner)) => {
                Some(PascalFlushOwnerState::MarkerConflict(owner, page))
            }
            Some(PascalFlushOwnerState::RetainedConflict(first, second)) => {
                // A conflict state rejects every new prepare, so a third owner
                // cannot be produced through the serialized runtime path.
                *target = Some(PascalFlushOwnerState::RetainedConflict(first, second));
                Self::unlock(flags);
                return;
            }
            Some(PascalFlushOwnerState::MarkerConflict(owner, prior)) => {
                *target = Some(PascalFlushOwnerState::MarkerConflict(owner, prior));
                Self::unlock(flags);
                return;
            }
            None => Some(PascalFlushOwnerState::Retained(page)),
        };
        Self::unlock(flags);
    }
}

struct PascalFlushRetireFailure {
    error: i32,
    owner: Option<PascalFlushPage>,
}

impl PascalFlushRetireFailure {
    fn preserve(self) -> i32 {
        let error = self.error;
        if let Some(owner) = self.owner {
            PascalFlushOwnerStore::retain_retiring(owner);
        }
        error
    }
}

impl PascalFlushPage {
    fn allocate(owner_slot: usize, guard: &mut LockedGpuRegisters) -> Result<Self, i32> {
        use nv_rs_core::dma::Backend;
        use nv_rs_core::gpu::acr_inputs::FLUSH_BYTES;
        let mut dma = unsafe { crate::dma::LinuxDma::from_owned_pci(guard.pci_token(), 32) }
            .map_err(|error| error.0)?;
        let backing = match dma.allocate(FLUSH_BYTES, FLUSH_BYTES) {
            Ok(backing) => backing,
            Err(error) => return dma.close_in_place().map_err(|e| e.0).and(Err(error.0)),
        };
        let mapping = match dma.map(&backing) {
            Ok(mapping) => mapping,
            Err(error) => {
                dma.release(&backing).map_err(|e| e.0)?;
                dma.close_in_place().map_err(|e| e.0)?;
                return Err(error.0);
            }
        };
        if mapping.address == 0 || mapping.address % FLUSH_BYTES != 0
            || mapping.address.checked_add(FLUSH_BYTES).is_none_or(|end| end > 1u64 << 32)
        {
            dma.unmap(&backing, &mapping).map_err(|e| e.0)?;
            dma.release(&backing).map_err(|e| e.0)?;
            dma.close_in_place().map_err(|e| e.0)?;
            return Err(-22);
        }
        Ok(Self {
            owner_slot,
            pci: guard.pci_token(),
            dma,
            backing,
            mapping,
        })
    }

    fn program(&self, guard: &mut LockedGpuRegisters) -> Result<(), i32> {
        use nv_rs_core::gpu::acr_inputs::{FLUSH_ADDRESS_REGISTER, FLUSH_ADDRESS_SHIFT};
        let previous = guard.read(FLUSH_ADDRESS_REGISTER)?;
        let address = (self.mapping.address >> FLUSH_ADDRESS_SHIFT) as u32;
        unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_00e0, previous) };
        guard.write(FLUSH_ADDRESS_REGISTER, address)?;
        if guard.read(FLUSH_ADDRESS_REGISTER)? != address {
            return Err(-5);
        }
        unsafe { nv_rs_bringup_note(guard.pci_token(), 0x4c47_00e1, address) };
        Ok(())
    }

    fn retire(self, guard: &mut LockedGpuRegisters) -> Result<(), PascalFlushRetireFailure> {
        if let Err(error) = PascalFlushOwnerStore::begin_retire(&self) {
            return Err(PascalFlushRetireFailure { error, owner: Some(self) });
        }
        let slot = self.owner_slot;
        let pci = self.pci;
        match self.retire_unreserved(guard) {
            Ok(()) => PascalFlushOwnerStore::transition_marker(slot, pci, false, None)
                .map_err(|error| PascalFlushRetireFailure { error, owner: None }),
            Err(failure) => Err(failure),
        }
    }

    fn retire_unreserved(
        mut self,
        guard: &mut LockedGpuRegisters,
    ) -> Result<(), PascalFlushRetireFailure> {
        use nv_rs_core::gpu::acr_inputs::FLUSH_ADDRESS_REGISTER;
        unsafe extern "C" {
            fn nv_rs_pci_quiesce_dma(pci: *mut core::ffi::c_void) -> i32;
        }
        let status = unsafe { nv_rs_pci_quiesce_dma(guard.pci_token()) };
        if status != 0 {
            return Err(PascalFlushRetireFailure { error: status, owner: Some(self) });
        }
        // Do not republish the previous driver's retired IOVA. Keep the
        // new mapping alive if clearing the register cannot be verified.
        let idle = match guard.read(0x88004) {
            Ok(idle) => idle,
            Err(error) => return Err(PascalFlushRetireFailure { error, owner: Some(self) }),
        };
        if idle == u32::MAX || (idle & 0xfff0_0000) == 0xbad0_0000 || idle & 4 != 0 {
            return Err(PascalFlushRetireFailure { error: -5, owner: Some(self) });
        }
        if let Err(error) = guard.write(FLUSH_ADDRESS_REGISTER, 0) {
            return Err(PascalFlushRetireFailure { error, owner: Some(self) });
        }
        match guard.read(FLUSH_ADDRESS_REGISTER) {
            Ok(0) => {}
            Ok(_) => return Err(PascalFlushRetireFailure { error: -5, owner: Some(self) }),
            Err(error) => return Err(PascalFlushRetireFailure { error, owner: Some(self) }),
        }
        // All device reachability checks above have succeeded. Let the one
        // owned DMA context retire its mapping, backing and PCI reference as a
        // single cleanup operation; a partial unmap must never be retried.
        if let Err(error) = unsafe { self.dma.force_close() } {
            return Err(PascalFlushRetireFailure {
                error: error.0,
                owner: Some(self),
            });
        }
        Ok(())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn nv_rs_gp107_runtime_quarantined(_pci: *mut core::ffi::c_void) -> bool {
    #[cfg(not(nv_rs_edu_guest))]
    {
        crate::gp107_firmware::is_quarantined(_pci)
    }
    #[cfg(nv_rs_edu_guest)]
    {
        false
    }
}

/// GP100 park loop lock (`gp100_park_lock`): the mode at the start, 1 blocking or 0 trying.
#[cfg(not(nv_rs_edu_guest))]
const NOTE_PARK_LOCK_MODE: u32 = 0x4c47_0484;
/// A 60 s window of the park loop's node mutex use that saw contention (a wait of 10 ms or
/// more, or a gap of 1.5 s or more between once-a-second ticks), 4 values: locks taken, the
/// longest wait (ms), the longest hold (us), the longest gap between ticks that got the mutex
/// (ms). `gp100_park_lock::Stats::window_end`.
#[cfg(not(nv_rs_edu_guest))]
const NOTE_PARK_LOCK: u32 = 0x4c47_0485;
/// The same 4 values over the whole run, when the park loop ends.
#[cfg(not(nv_rs_edu_guest))]
const NOTE_PARK_LOCK_END: u32 = 0x4c47_0486;

#[cfg(not(nv_rs_edu_guest))]
unsafe extern "C" {
    fn nv_rs_rmapi_node_lock();
    fn nv_rs_rmapi_node_trylock() -> i32;
    fn nv_rs_rmapi_node_unlock();
}

/// The park loop takes the node mutex: waiting for it (`mutex_lock`) or only trying. Returns
/// when it was taken (monotonic ns); None: tried and busy.
#[cfg(not(nv_rs_edu_guest))]
fn park_node_lock(
    block: bool,
    stats: &mut nv_rs_core::gpu::gp100_park_lock::Stats,
) -> Option<u64> {
    let start = crate::ga10x_gsp::now_ns();
    unsafe {
        if block {
            nv_rs_rmapi_node_lock();
        } else if nv_rs_rmapi_node_trylock() == 0 {
            return None;
        }
    }
    let now = crate::ga10x_gsp::now_ns();
    stats.locked(now.saturating_sub(start));
    Some(now)
}

#[cfg(not(nv_rs_edu_guest))]
fn park_node_unlock(taken: u64, stats: &mut nv_rs_core::gpu::gp100_park_lock::Stats) {
    unsafe { nv_rs_rmapi_node_unlock() };
    stats.unlocked(crate::ga10x_gsp::now_ns().saturating_sub(taken));
}

#[cfg(not(nv_rs_edu_guest))]
fn note_park_lock(pci: *mut core::ffi::c_void, code: u32, values: [u32; 4]) {
    for value in values {
        unsafe { nv_rs_bringup_note(pci, code, value) };
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn park_legacy_runtime(
    pci: *mut core::ffi::c_void,
    mut clock: Option<&mut crate::gp107_firmware::RuntimeClockControl<'_, '_>>,
    mut hold: Option<&mut crate::gp107_firmware::Gp100Hold<'_, '_>>,
    mut power: Option<&mut crate::gp100_power::Gp100Power>,
) -> Result<bool, i32> {
    use nv_rs_core::gpu::gp100_park_lock::{self as park_lock, Mode, Stats};
    unsafe extern "C" {
        fn nv_rs_runtime_park_wait(pci: *mut core::ffi::c_void) -> i32;
        fn nv_rs_runtime_gr_reset_complete(pci: *mut core::ffi::c_void, rc: i32);
        fn nv_rs_runtime_hshub_complete(pci: *mut core::ffi::c_void, rc: i32);
        fn nv_rs_runtime_set_clock_available(pci: *mut core::ffi::c_void, available: bool);
        fn nv_rs_runtime_clock_tick_due(pci: *mut core::ffi::c_void) -> bool;
        fn nv_rs_runtime_get_clock_request(pci: *mut core::ffi::c_void, args: *mut u32) -> bool;
        fn nv_rs_runtime_complete_clock_request(pci: *mut core::ffi::c_void, status: u32);
        fn nv_rs_runtime_set_park_ms(pci: *mut core::ffi::c_void, ms: u32);
        fn nv_rs_runtime_refuse_requests(pci: *mut core::ffi::c_void);
        fn nv_rs_gp100_park_lock() -> u32;
    }
    unsafe {
        if clock.is_some() {
            nv_rs_runtime_set_clock_available(pci, true);
        }
        // How the node mutex is taken (`gp100_park_lock`). Waiting for it is safe only when no
        // holder can wait for this thread: with no clock control there is no clock request to
        // serve, and the GR reset and HSHUB requests (answered -95 here anyway) are answered
        // by their submitters from before the first park on.
        let mode = park_lock::mode(nv_rs_gp100_park_lock(), clock.is_some(), hold.is_some());
        let block = mode == Mode::Block;
        if block {
            nv_rs_runtime_refuse_requests(pci);
        }
        if hold.is_some() {
            nv_rs_bringup_note(pci, NOTE_PARK_LOCK_MODE, u32::from(block));
        }
        let mut stats = Stats::new(crate::ga10x_gsp::now_ns());
        // GP100 idle clocks (`gp100_pmu_idle_s`): wake every 100 ms while the plan holds, to
        // look for work (park event 6 between the once-a-second wakes).
        let mut park_ms = 0;
        let mut set_park_ms = |hold: Option<&crate::gp107_firmware::Gp100Hold<'_, '_>>| {
            let want = hold.map_or(0, |hold| hold.poll_ms());
            if want != park_ms {
                park_ms = want;
                nv_rs_runtime_set_park_ms(pci, want);
            }
        };
        set_park_ms(hold.as_deref());
        loop {
            let event = nv_rs_runtime_park_wait(pci);
            if event == 6 {
                // A short wake: one look for work under the node mutex (a full tick at once
                // when the idle state changed, or for the next sample of a limit move's arrival
                // watch); nothing else. The mutex is only tried, except for a watch's samples
                // with `Mode::Block`.
                if let Some(hold) = hold.as_deref_mut() {
                    let wait = park_lock::short_wake_blocks(mode, hold.watching());
                    if hold.holding() {
                        if let Some(taken) = park_node_lock(wait, &mut stats) {
                            hold.set_client_starts(crate::rmapi_node::gp100_client_starts(pci));
                            if hold.poll(crate::rmapi_node::gp100_clock_limit(pci)) {
                                crate::rmapi_node::gp100_plan_state(pci, true, hold.held_clocks());
                            }
                            park_node_unlock(taken, &mut stats);
                        }
                    }
                }
                set_park_ms(hold.as_deref());
                continue;
            }
            // The node mutex, once taken in this wake, is kept until its end.
            let mut taken = None;
            match event {
                1 => nv_rs_runtime_gr_reset_complete(pci, -95),
                2 => {
                    // GP100 board power (`gp100_pwr_sensor`): the I2C reads run here, before the
                    // node mutex is taken and with no lock held.
                    let power_mw = power.as_deref_mut().and_then(|power| power.tick());
                    // The thermal ceiling (`gp100_thermal`): a sensor read with no lock, every
                    // second even while an ioctl stream holds the node mutex.
                    if let Some(hold) = hold.as_deref_mut() {
                        hold.thermal();
                    }
                    taken = park_node_lock(block, &mut stats);
                    if taken.is_some() {
                        stats.tick(crate::ga10x_gsp::now_ns());
                        // Or from NVIDIA's firmware (`gp100_pmgr`): one status GET while the plan
                        // holds, under the node mutex (it also guards the PRAMIN window).
                        let cap_mw = crate::rmapi_node::gp100_power_cap(pci);
                        let pmgr_mw = hold.as_deref_mut().and_then(|hold| hold.power(cap_mw));
                        let power_mw = pmgr_mw.or(power_mw);
                        // utilization.gpu and utilization.memory from the PMU idle counters
                        // (`gp100_util`).
                        let util = hold.as_deref_mut().and_then(|hold| hold.utilization());
                        crate::rmapi_node::update_live_telemetry(
                            pci,
                            0,
                            util,
                            power_mw,
                            None,
                        );
                    } else {
                        // An ioctl holds the node mutex (a CUDA program start holds it for
                        // seconds). The facts wait for the next tick, but hwmon serves a
                        // temperature for 2 s only: publish the sensor alone, which needs
                        // neither the facts nor the PRAMIN window.
                        crate::rmapi_node::publish_temperature_only(pci);
                    }
                }
                3 => nv_rs_runtime_hshub_complete(pci, -95),
                4 => {
                    let mut args = [0; 5];
                    let status = match clock.as_deref_mut() {
                        Some(clock) if nv_rs_runtime_get_clock_request(pci, args.as_mut_ptr()) => {
                            let status = clock.service(Some(args));
                            // The submitting ioctl still owns the node lock
                            // until completion. A stream of requests must not
                            // keep an expired tick waiting for an idle ioctl.
                            if nv_rs_runtime_clock_tick_due(pci) {
                                let _ = clock.service(None);
                            }
                            status
                        }
                        _ => 0x56,
                    };
                    nv_rs_runtime_complete_clock_request(pci, status);
                }
                5 | 0 if hold.is_some() => {
                    note_park_lock(
                        pci,
                        NOTE_PARK_LOCK_END,
                        stats.totals(crate::ga10x_gsp::now_ns()),
                    );
                    return Ok(event != 5);
                }
                5 => return Ok(false),
                // A failed readiness publication (suspend revoked the PCI lease): the RM API
                // lock is still held and the runtime never parked.
                event if event < 0 => return Err(event),
                _ => return Ok(true),
            }
            if let Some(clock) = clock.as_deref_mut() {
                // The node mutex also protects the PRAMIN window used by RM and UVM.
                // An ioctl can hold it while waiting for its clock request, so a
                // periodic tick must leave the deadline pending when the node is busy
                // (with a clock control the mode is always `Mode::Try`).
                if taken.is_none() {
                    taken = park_node_lock(false, &mut stats);
                }
                if taken.is_some() && nv_rs_runtime_clock_tick_due(pci) {
                    let _ = clock.service(None);
                }
            }
            // GP100 step 15: the held rung's time limit and guard latch, and the application
            // clock limit the vpstate controls set (`nvidia-smi -ac`), at every wake (at least
            // once a second), under the node mutex that also guards the PRAMIN window. The
            // facts then show the rung held (graphics clock; N/A once the hold ended).
            if let Some(hold) = hold.as_deref_mut() {
                if hold.holding() {
                    if taken.is_none() {
                        taken = park_node_lock(block, &mut stats);
                    }
                    if taken.is_some() {
                        hold.set_client_starts(crate::rmapi_node::gp100_client_starts(pci));
                        hold.tick(crate::rmapi_node::gp100_clock_limit(pci));
                        crate::rmapi_node::gp100_plan_state(pci, true, hold.held_clocks());
                    }
                }
            }
            if let Some(taken) = taken {
                park_node_unlock(taken, &mut stats);
            }
            if let Some(values) = stats.window_end(crate::ga10x_gsp::now_ns()) {
                if hold.is_some() {
                    note_park_lock(pci, NOTE_PARK_LOCK, values);
                }
            }
            set_park_ms(hold.as_deref());
        }
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn serve_gp107_runtime(
    pci: *mut core::ffi::c_void,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
    fb_bytes: u64,
    resources: &crate::gp107_firmware::Gp107RuntimeResources,
    golden: Option<crate::gp107_firmware::ImageBuffer>,
    clock: Option<&mut crate::gp107_firmware::RuntimeClockControl<'_, '_>>,
    hold: Option<&mut crate::gp107_firmware::Gp100Hold<'_, '_>>,
) -> Result<(), crate::gp107_firmware::Gp107RuntimeError> {
    use crate::gp107_firmware::Gp107RuntimeError;

    unsafe {
        let _api = ApiGuard::acquire();
        if let Err(error) = crate::rmapi_node::activate_legacy_runtime(
            pci,
            profile,
            resources.template_bytes,
            fb_bytes,
            true,
            Some(resources),
            golden.as_ref().map(|buf| buf.bytes()),
        ) {
            return if crate::rmapi_node::legacy_bar1_retained(pci) {
                Err(Gp107RuntimeError::Uncertain(error))
            } else {
                Err(Gp107RuntimeError::Clean(error))
            };
        }
        drop(golden);
        // GP100: take the first telemetry sample (HBM2 PLL clock, temperature) before the first
        // client is let in, as the unsigned legacy path does, so the first nvidia-smi does not
        // see the pre-runtime N/A. The park loop refreshes it every second. With `gp100_pmgr`
        // board power too: the reading the bring-up took when the plan started to hold (no
        // PMU traffic here); without one, power stays N/A until the first tick, as before.
        if profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp100 {
            let power_mw = hold.as_deref().and_then(|hold| hold.first_power());
            crate::rmapi_node::update_live_telemetry(pci, 0, None, power_mw, None);
        }
        nv_rs_bringup_note(pci, NOTE_LEGACY_STAGE, 3);
        let gp100 = profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp100;
        if gp100 {
            crate::gp100_events::start(pci);
        }
        // GP100 with the clock plan held: answer the vpstate controls and show the held rung
        // from the first client on (the park loop's ticks keep both current).
        let held = hold.as_deref().filter(|hold| hold.holding()).map(|hold| hold.held_clocks());
        if let Some(clocks) = held {
            crate::rmapi_node::gp100_plan_state(pci, true, clocks);
        }
        // GP100 board power (`gp100_pwr_sensor`): parameter, board, PMU plan and VBIOS layout
        // checks here (PROM reads only); the I2C port is first touched in the park loop.
        let mut power = if gp100 {
            let settings = crate::gp107_firmware::gp100_plan_settings(pci);
            crate::gp100_power::prepare(pci, settings.rtos, settings.step)
        } else {
            None
        };
        // `deactivate_runtime_checked` clears both under the node lock.
        let stopped = park_legacy_runtime(pci, clock, hold, power.as_mut()).unwrap_or(true);
        if let Some(power) = &power {
            power.finish();
        }
        if gp100 {
            crate::gp100_events::stop(pci);
        }
        crate::rmapi_node::deactivate_runtime_checked(pci, !stopped)
            .map_err(Gp107RuntimeError::Uncertain)
    }
}

#[cfg(not(nv_rs_edu_guest))]
fn note_gp107_firmware(
    pci: *mut core::ffi::c_void,
    firmware: &crate::gp107_firmware::PreparedFirmware,
) -> Result<(), i32> {
    let (wpr_bytes, load_bytes, unload_bytes) = firmware.sizes()?;
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_0010, wpr_bytes);
        nv_rs_bringup_note(pci, 0x4c47_0011, load_bytes);
        nv_rs_bringup_note(pci, 0x4c47_0012, unload_bytes);
    }
    Ok(())
}

#[cfg(not(nv_rs_edu_guest))]
fn note_gp107_retirement(pci: *mut core::ffi::c_void) {
    let retained = crate::gp107_firmware::is_quarantined(pci);
    unsafe { nv_rs_bringup_note(pci, 0x4c47_0035, u32::from(!retained)) };
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn try_gp107_runtime_clock(
    lease: &GpuLease,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
    graphics: &crate::gp107_firmware::PascalGraphics<'_>,
    shadow: u64,
    fb_bytes: u64,
) -> Result<bool, i32> {
    use crate::gp107_firmware::{self, Gp107ClockRunError};
    unsafe extern "C" {
        fn nv_rs_gp107_pmu_runtime_clock_control() -> bool;
    }
    if !unsafe { nv_rs_gp107_pmu_runtime_clock_control() } {
        return Ok(false);
    }
    let pci = lease.pci_token();
    let (firmware, board) = match gp107_firmware::prepare_runtime_clock(lease, shadow) {
        Ok(prepared) => prepared,
        Err(error) => {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_01b5, error as u32) };
            return Ok(false);
        }
    };
    note_gp107_firmware(pci, &firmware)?;
    let result = firmware.run_runtime_with_clock(
        lease,
        shadow,
        fb_bytes,
        graphics,
        &board,
        |resources, golden, clock| {
            serve_gp107_runtime(pci, profile, fb_bytes, resources, golden, Some(clock), None)
        },
    );
    note_gp107_retirement(pci);
    match result {
        Ok(()) => Ok(true),
        Err(Gp107ClockRunError::Fallback(error)) => {
            unsafe { nv_rs_bringup_note(pci, 0x4c47_01b5, error as u32) };
            Ok(false)
        }
        Err(Gp107ClockRunError::Fatal(error)) => Err(error),
    }
}

#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn try_gp107_signed_runtime(
    lease: &GpuLease,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
) -> Result<bool, i32> {
    use crate::gp107_firmware;
    unsafe extern "C" {
        fn nv_rs_runtime_is_current(pci: *mut core::ffi::c_void) -> bool;
    }
    let pci = lease.pci_token();
    if !unsafe { nv_rs_runtime_is_current(pci) } {
        return Ok(false);
    }
    let (fb_bytes, debug) = {
        let mut guard = unsafe { lease.lock_register_io()? };
        (
            nv_rs_core::mmu::vram::read_usable_bytes(|reg| guard.read(reg))?,
            guard.read(0x8_7408)? & 0x0010_0000 != 0,
        )
    };
    let fb_bytes = nv_rs_core::mmu::vram::clamp_vram_bytes(fb_bytes, effective_vram_limit_mb(pci));
    if fb_bytes <= 512 << 20 {
        const NOTE_GP107_INSUFFICIENT_VRAM_MIB: u32 = 0x4c47_0026;
        unsafe {
            nv_rs_bringup_note(pci, NOTE_GP107_INSUFFICIENT_VRAM_MIB, (fb_bytes >> 20) as u32)
        };
        return Err(-19);
    }
    let shadow = fb_bytes.checked_sub(0x0800_0000).ok_or(-19)?;
    let (_, runtime_floor, _) = nv_rs_core::mmu::vram::legacy_vram_window(fb_bytes);
    if shadow <= runtime_floor {
        return Ok(false);
    }
    let protected = shadow.checked_add(0x40000).ok_or(-19)?;
    let graphics = match unsafe { crate::gp107_gr::NonContextInit::request(pci, true) } {
        Ok(graphics) => graphics,
        Err(-2) => return Ok(false),
        Err(error) => return Err(error),
    };
    let graphics = gp107_firmware::PascalGraphics::Gp107(&graphics);
    if try_gp107_runtime_clock(lease, profile, &graphics, shadow, fb_bytes)? {
        return Ok(true);
    }
    let firmware = match unsafe { gp107_firmware::prepare(pci, shadow, protected, debug) } {
        Ok(firmware) => firmware,
        Err(-2) => return Ok(false),
        Err(error) => return Err(error),
    };
    note_gp107_firmware(pci, &firmware)?;
    let result = firmware.run_runtime(lease, shadow, fb_bytes, &graphics, |resources, golden| {
        serve_gp107_runtime(pci, profile, fb_bytes, resources, golden, None, None)
    });
    note_gp107_retirement(pci);
    result.map(|()| true)
}

/// Restores any pending GP100 HBM2 baseline, then applies the opt-in clock (`p100_hbm_ndiv`,
/// default stock) and records its baseline in `KernelGpu`. Shared by the legacy GP100 path and the
/// GP100 signed runtime, which both call it before the ACR/FECS bring-up.
#[inline(never)]
fn tune_gp100_hbm(
    lease: &GpuLease,
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
) -> Result<(), i32> {
    if let Some(pending) = lease.gp100_hbm_baseline() {
        if restore_gp100_hbm_baseline(pci, guard, pending) {
            lease.clear_gp100_hbm_baseline();
        } else {
            return Err(-5);
        }
    }
    if !lease.reserve_gp100_hbm_slot() {
        // Retained baseline table full: leave GP100 at stock rather than tuning without recovery storage.
    } else {
        match apply_opt_in_gp100_hbm(pci, guard) {
            Gp100HbmTuneOutcome::Unchanged => {
                lease.release_unused_gp100_hbm_slot();
            }
            Gp100HbmTuneOutcome::Tuned { baseline } => {
                lease.record_gp100_hbm_baseline(baseline);
            }
            Gp100HbmTuneOutcome::FailedUnverified { baseline } => {
                lease.record_gp100_hbm_baseline(baseline);
                if restore_gp100_hbm_baseline(pci, guard, baseline) {
                    lease.clear_gp100_hbm_baseline();
                }
                return Err(-5);
            }
        }
    }
    Ok(())
}

/// Teardown counterpart of `tune_gp100_hbm` for the GP100 signed runtime: restore the recorded
/// baseline, as the legacy path does after its runtime parks.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn restore_gp100_hbm_after_runtime(
    lease: &GpuLease,
    pci: *mut core::ffi::c_void,
) -> Result<(), i32> {
    let Some(base) = lease.gp100_hbm_baseline() else {
        return Ok(());
    };
    let mut guard = match unsafe { lease.lock_register_io() } {
        Ok(guard) => guard,
        Err(err) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_HBM_LOCK_FAIL, err as u32) };
            return Err(err);
        }
    };
    if restore_gp100_hbm_baseline(pci, &mut guard, base) {
        lease.clear_gp100_hbm_baseline();
        Ok(())
    } else {
        Err(-5)
    }
}

/// GP100 PCIe: PTOP lists LCE 0..5, but the runtime hands out only the copy engines the PCE
/// crossbar feeds (stock CE0, CE1 and the GRCE CE2; `LiveEngine::engine_runlist`). Notes:
/// 0x4c470340 present mask, 0x4c470341 the runlists of LCE 0..3 and 0x4c470342 of LCE 4..5 (one
/// byte each, 0xff = not handed out).
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn note_gp100_copy_engines(pci: *mut core::ffi::c_void, guard: &mut LockedGpuRegisters) {
    use nv_rs_core::gpu::legacy_hal::{fifo, mmu_v1};
    use nv_rs_core::rmapi::providers::kernel_ce::{self, CeMapping};
    let mut words = [u32::MAX; kernel_ce::REGISTERS.len()];
    for (word, register) in words.iter_mut().zip(kernel_ce::REGISTERS) {
        if let Ok(value) = guard.read(register) {
            *word = value;
        }
    }
    let present = CeMapping::gp100_pcie_present(&words);
    let ptop = (0..64).map(|index| {
        guard
            .read(mmu_v1::NV_PTOP_DEVICE_INFO_BASE + index * 4)
            .unwrap_or(u32::MAX)
    });
    let mut copies = [u8::MAX; 6];
    if let Some(runlists) = fifo::pascal_copy_runlists(ptop) {
        for (index, slot) in copies.iter_mut().enumerate() {
            if (present >> index) & 1 != 0 {
                *slot = runlists[index].unwrap_or(u8::MAX);
            }
        }
    }
    unsafe {
        nv_rs_bringup_note(pci, 0x4c47_0340, present);
        nv_rs_bringup_note(pci, 0x4c47_0341, u32::from_le_bytes([copies[0], copies[1], copies[2], copies[3]]));
        nv_rs_bringup_note(pci, 0x4c47_0342, u32::from(copies[4]) | (u32::from(copies[5]) << 8));
    }
}

/// The legacy runtime is up. A GP100 gets here only after its signed runtime fell back
/// (`gp100_runtime_fallback`): its own stage value and, once per device and bind, a warning,
/// never "runtime up". Out of line to keep the caller's frame as it was.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn note_legacy_runtime_up(
    lease: &GpuLease,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
) {
    use nv_rs_core::gpu::gp100_fallback as fallback;
    unsafe extern "C" {
        fn nv_rs_gp100_runtime_fallback_log(
            pci: *mut core::ffi::c_void,
            reason: u32,
            a: u32,
            b: u32,
            c: u32,
            name: *const u8,
        );
    }
    let pci = lease.pci_token();
    let gp100 = profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp100;
    let stage = fallback::legacy_runtime_up_stage(gp100);
    unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_STAGE, stage) };
    if gp100 && lease.first_gp100_fallback_warning(fallback::LEGACY_UP_BIT) {
        let reason = fallback::LEGACY_UP_LOG_REASON;
        unsafe { nv_rs_gp100_runtime_fallback_log(pci, reason, 0, 0, 0, core::ptr::null()) };
    }
}

/// The GP100 signed runtime was not taken and the caller falls back to the legacy Pascal path,
/// on which FECS/GPCCS never start. Always the reason's bring-up note
/// (`nv_rs_core::gpu::gp100_fallback::note`); once per device and bind a kernel warning with the
/// reason in words (`nv_rs_gp100_runtime_fallback_log`). `detail` is the log's three numbers;
/// for the firmware reasons they come from a probe of the nvidia/gp100 set, which only requests
/// files (no register access). Always `Ok(false)`, the value the exit returned before.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gp100_runtime_fallback(
    lease: &GpuLease,
    reason: nv_rs_core::gpu::gp100_fallback::Fallback,
    mut detail: [u32; 3],
) -> Result<bool, i32> {
    use nv_rs_core::gpu::gp100_fallback::{Fallback, Survey, FIRMWARE};
    unsafe extern "C" {
        fn nv_rs_firmware_probe(pci: *mut core::ffi::c_void, name: *const u8) -> i32;
        fn nv_rs_gp100_runtime_fallback_log(
            pci: *mut core::ffi::c_void,
            reason: u32,
            a: u32,
            b: u32,
            c: u32,
            name: *const u8,
        );
    }
    let pci = lease.pci_token();
    let mut name = core::ptr::null();
    let value = match reason {
        Fallback::NotRuntimeThread => 0,
        Fallback::VramTooSmall => detail[0],
        Fallback::GrFirmwareMissing | Fallback::AcrFirmwareMissing => {
            let survey = Survey::run(|file| unsafe { nv_rs_firmware_probe(pci, file.as_ptr()) });
            if let Some(file) = survey.first_name() {
                name = file.as_ptr();
            }
            detail = [survey.missing, FIRMWARE.len() as u32, survey.log_flags()];
            survey.note_value()
        }
    };
    unsafe { nv_rs_bringup_note(pci, reason.note(), value) };
    if lease.first_gp100_fallback_warning(reason.bit()) {
        unsafe {
            nv_rs_gp100_runtime_fallback_log(
                pci,
                reason as u32,
                detail[0],
                detail[1],
                detail[2],
                name,
            )
        };
    }
    Ok(false)
}

/// GP100 (Tesla P100): the signed runtime with the gm200-style ACR on the PMU and the GP100 GR
/// tables. No PMU clock or boost path exists for this chip; the opt-in HBM2 clock (#207) is applied
/// before the bring-up and restored after teardown, as on the legacy GP100 path. Missing
/// nvidia/gp100 firmware (-2) falls back to the legacy path. Every fallback (`Ok(false)`) goes
/// through `gp100_runtime_fallback`, which says why in a note and a kernel warning.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn try_gp100_signed_runtime(
    lease: &GpuLease,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
) -> Result<bool, i32> {
    use crate::gp107_firmware;
    use nv_rs_core::gpu::gp100_fallback::Fallback;
    unsafe extern "C" {
        fn nv_rs_runtime_is_current(pci: *mut core::ffi::c_void) -> bool;
    }
    let pci = lease.pci_token();
    if !unsafe { nv_rs_runtime_is_current(pci) } {
        return gp100_runtime_fallback(lease, Fallback::NotRuntimeThread, [0; 3]);
    }
    // The clock plan parameters for this start (automatic on a plain load), before the register
    // lock (the private image is requested from the file system). Marked for `prepare` and
    // `RtosStorage::allocate` until this function returns.
    let plan = gp100_plan_choice(lease);
    let (fb_bytes, debug, rtos_hwcfg) = {
        let mut guard = unsafe { lease.lock_register_io()? };
        // Opt-in cold POST of a never-started P100 from its own VBIOS (module parameter
        // gp100_cold_post, default off), before the PMU fuse and VRAM-size reads. Off: no call, no
        // register access.
        if unsafe { nv_rs_gp100_cold_post() } {
            crate::gp100_devinit::post_if_cold(&mut guard)?;
        }
        // The HS ACR runs on the PMU: take the debug/production signature choice from the PMU's
        // own debug fuse (Nouveau gm200_pmu_flcn .debug = 0xc08, gm200_flcn_fw_signature).
        let debug = gp107_firmware::gm200_pmu_debug_fuse(&mut guard)?;
        // PMU RTOS (gp100_pmu_rtos 1 to 4, or 4 by the automatic plan; 0 by default otherwise):
        // the PMU configuration word sizes DMEM. Any other value refuses the start rather than
        // guessing a mode.
        let rtos_hwcfg = match plan.settings.rtos {
            0 => None,
            1..=4 => Some(guard.read(0x10_a108)?),
            _ => return Err(-22),
        };
        (
            nv_rs_core::mmu::vram::read_usable_bytes(|reg| guard.read(reg))?,
            debug,
            rtos_hwcfg,
        )
    };
    let fb_bytes = nv_rs_core::mmu::vram::clamp_vram_bytes(fb_bytes, effective_vram_limit_mb(pci));
    if fb_bytes <= 512 << 20 {
        const NOTE_GP107_INSUFFICIENT_VRAM_MIB: u32 = 0x4c47_0026;
        unsafe {
            nv_rs_bringup_note(pci, NOTE_GP107_INSUFFICIENT_VRAM_MIB, (fb_bytes >> 20) as u32)
        };
        return Err(-19);
    }
    // gp100_vram_reserve (default 0: shadow at fb - 128 MiB, arena floor from
    // legacy_vram_window, as before the parameter). activate_legacy reads the same layout.
    let reserve = gp100_vram_reserve();
    let layout = nv_rs_core::mmu::vram::gp100_vram_layout(fb_bytes, reserve);
    if reserve != 0 {
        // 0x4c47_040b: setting << 16 | reserved MiB (only for a setting other than 0).
        let value = reserve << 16 | (layout.reserved >> 20) as u32 & 0xffff;
        unsafe { nv_rs_bringup_note(pci, 0x4c47_040b, value) };
    }
    let shadow = layout.shadow;
    let runtime_floor = layout.arena_floor;
    if shadow <= runtime_floor {
        let mib = |bytes: u64| (bytes >> 20) as u32;
        return gp100_runtime_fallback(
            lease,
            Fallback::VramTooSmall,
            [mib(fb_bytes), mib(shadow), mib(runtime_floor)],
        );
    }
    let gp100 = match unsafe { crate::gp100_gr::NonContextInit::request(pci, true) } {
        Ok(graphics) => graphics,
        Err(error) => match Fallback::for_missing_firmware(true, error) {
            Some(reason) => return gp100_runtime_fallback(lease, reason, [0; 3]),
            None => return Err(error),
        },
    };
    let graphics = gp107_firmware::PascalGraphics::Gp100(&gp100);
    // With gp100_pmu_rtos every failure, a missing gp100.fw included, fails the start instead
    // of falling back, so one dmesg tells which path ran.
    let firmware = match unsafe { gp107_firmware::prepare_gm200(pci, shadow, debug, rtos_hwcfg) } {
        Ok(firmware) => firmware,
        Err(error) => match Fallback::for_missing_firmware(false, error) {
            Some(reason) if rtos_hwcfg.is_none() => {
                return gp100_runtime_fallback(lease, reason, [0; 3]);
            }
            _ => return Err(error),
        },
    };
    note_gp107_firmware(pci, &firmware)?;
    {
        let mut guard = unsafe { lease.lock_register_io()? };
        tune_gp100_hbm(lease, pci, &mut guard)?;
        note_gp100_copy_engines(pci, &mut guard);
    }
    // The SM order gp100_gr programmed reaches 0x2080121b through the runtime resources
    // (`Gp107RuntimeResources::pes_masks`, recorded by `activate_legacy_runtime`).
    let result =
        firmware.run_runtime_gp100(lease, shadow, fb_bytes, &graphics, |resources, golden, hold| {
            serve_gp107_runtime(pci, profile, fb_bytes, resources, golden, None, hold)
        });
    note_gp107_retirement(pci);
    let restored = restore_gp100_hbm_after_runtime(lease, pci);
    result.and(restored).map(|()| true)
}

/// The clock plan parameters of one GP100 runtime start (`gp100_plan_default`). While it lives
/// and the plan was chosen automatically, the device is marked (`gp100_pmu::plan_choice`) so the
/// firmware preparation and the RTOS allocation see `Settings::PLAN`; dropped at the end of
/// `try_gp100_signed_runtime`, after teardown.
#[cfg(not(nv_rs_edu_guest))]
struct Gp100PlanChoice {
    pci: *mut core::ffi::c_void,
    settings: nv_rs_core::gpu::gp100_plan_default::Settings,
    marked: bool,
}

#[cfg(not(nv_rs_edu_guest))]
impl Drop for Gp100PlanChoice {
    fn drop(&mut self) {
        if self.marked {
            crate::gp107_firmware::gp100_plan_marks::clear(self.pci);
        }
    }
}

/// Chooses the clock plan parameters (`gp100_pmu::choose_plan`), marks the device for an
/// automatic plan, and on a plain load says once per device and bind which way it went (the plan,
/// or the boot clocks and why). An explicit load logs nothing new.
#[cfg(not(nv_rs_edu_guest))]
#[inline(never)]
fn gp100_plan_choice(lease: &GpuLease) -> Gp100PlanChoice {
    use nv_rs_core::gpu::gp100_plan_default::{Choice, Refusal, Why, INFO_BIT, NOTE_CHOICE};
    unsafe extern "C" {
        fn nv_rs_gp100_plan_default_log(pci: *mut core::ffi::c_void, reason: u32, a: u32, b: u32);
    }
    let pci = lease.pci_token();
    let (mut choice, bus) = unsafe { crate::gp107_firmware::gp100_choose_plan(pci) };
    let marked = choice == Choice::Plan && crate::gp107_firmware::gp100_plan_marks::mark(pci);
    if choice == Choice::Plan && !marked {
        choice = Choice::Boot(Refusal::new(Why::Slot, 0));
    }
    unsafe { nv_rs_bringup_note(pci, NOTE_CHOICE, choice.note()) };
    let logged = match choice {
        Choice::Given(_) => None,
        Choice::Plan => Some((0, u32::from(bus), 0)),
        Choice::Boot(refusal) => Some(match refusal.why {
            Why::File | Why::Image => (refusal.why as u32, u32::from(bus), refusal.detail),
            why => (why as u32, refusal.detail, 0),
        }),
    };
    if let Some((reason, a, b)) = logged {
        if lease.first_gp100_fallback_warning(INFO_BIT) {
            unsafe { nv_rs_gp100_plan_default_log(pci, reason, a, b) };
        }
    }
    Gp100PlanChoice {
        pci,
        settings: choice.settings(),
        marked,
    }
}

#[inline(never)]
fn boot_maxwell_pascal_pre_gsp_inner(
    lease: &GpuLease,
    profile: &'static nv_rs_core::gpu::legacy_hal::chip::ChipProfile,
    level: u32,
    runtime: bool,
) -> Result<(), i32> {
    use nv_rs_core::gpu::legacy_hal::{mmu_v2_pascal, pre_gsp_boot, MmioOp};

    let pci = lease.pci_token();
    unsafe {
        unsafe extern "C" {
            fn nv_rs_pci_bus_master(pci: *mut core::ffi::c_void, enable: bool) -> i32;
        }
        let _ = nv_rs_pci_bus_master(pci, true);
        open_trace_note(pci, 0x06);
        nv_rs_bringup_note(pci, NOTE_LEGACY_CHIP, profile.hal_index);
        nv_rs_bringup_note(pci, NOTE_LEGACY_STAGE, 1);
    }
    if level == 0 {
        return Err(-95);
    }
    #[cfg(not(nv_rs_edu_guest))]
    if runtime
        && profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp107
        && try_gp107_signed_runtime(lease, profile)?
    {
        return Ok(());
    }
    #[cfg(not(nv_rs_edu_guest))]
    if runtime
        && profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp100
        && try_gp100_signed_runtime(lease, profile)?
    {
        return Ok(());
    }

    // Load the Maxwell/Pascal pre-GSP firmware pack (gm20x.fw / gp100.fw / gp10x.fw) in
    // sleepable context before locking BAR0 register I/O.
    let legacy_fw = unsafe { LoadedPack::request_legacy(pci, profile.id) };
    match &legacy_fw {
        Ok(loaded) => {
            let count = loaded.pack().map(|p| p.len()).unwrap_or(0);
            unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_FW, count) };
        }
        Err(_) => {
            unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_FW, 0) };
        }
    }

    let mut guard = unsafe { lease.lock_register_io() }?;

    // Warm-stock PMC_ENABLE: the first BAR0 read of this bring-up, before any of our writes.
    // hwtest 7 ended with CE0 (bit 6) and GRCE (bit 21) in reset; this says whether they
    // were already down when we took the die over from the harness's warm stock.
    unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_PMC_WARM, guard.read(0x200).unwrap_or(0)) };

    // 0. 3-tier VRAM sizing (Maxwell: per-FBPA CSTATUS sum of `_nv043986rm`/`_nv043987rm`,
    //    Pascal `0x100ce0` bitfield; stock uses `_nv041679rm` from GP102, GP100 takes `_nv043987rm`),
    //    NV_PMC_ENABLE (0x200) & NV_PTOP_DEVICE_INFO (0x22700, _nv028142rm) runlist discovery.
    let family = if profile.id.is_pascal() {
        nv_rs_core::gpu::chip_arch::ArchFamily::Pascal
    } else if profile.id.is_maxwell_gen1() {
        // GM107/GM108 (HAL 0x18/0x19) take `_nv043986rm`; `hal_index <= 1` never matched (#245).
        nv_rs_core::gpu::chip_arch::ArchFamily::Maxwell1
    } else {
        nv_rs_core::gpu::chip_arch::ArchFamily::Maxwell2
    };
    #[cfg(nv_rs_edu_guest)]
    let posted_vram = None;
    #[cfg(not(nv_rs_edu_guest))]
    let posted_vram = if runtime && profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp104 {
        crate::devinit_bringup::gp104_runtime_vram(&mut guard, lease.device()?, &legacy_fw)?
    } else {
        None
    };
    let probed_vram_bytes = posted_vram.or_else(|| {
        nv_rs_core::mmu::vram::read_vram_bytes_for_family(family, |reg| guard.read(reg).ok())
    });
    // Capacity admission precedes every dependent hardware setup (PCIe and HBM
    // restore/tune below): a cold GP100 with no physical probe fails here with
    // -5 before any NEW obligation is created. Pre-existing retained state is
    // not orphaned: a pending HBM/GDDR5X baseline stays owned by the lease and
    // is retried on the next open, and the wrapper-owned flush page is retired
    // or retained by its own path - this early return does not claim complete
    // initial hardware quiescence. The configured vram_limit_mb clamp is
    // applied after admission, so a probed board with a small administrative
    // limit stays admitted and is clamped, never rejected.
    let probed = probed_vram_bytes.is_some();
    // Tesla M60 / P40 are gated like GP100 (no synthetic 16 GiB admission without a physical probe).
    let pci_device = lease.device()?;
    let vram_bytes = match nv_rs_core::mmu::vram::legacy_runtime_capacity(
        profile.id,
        pci_device,
        probed,
        probed_vram_bytes.unwrap_or(0),
        effective_vram_limit_mb(pci),
    ) {
        Some(bytes) => bytes,
        None => {
            // No NEW obligation exists yet, but a retained HBM baseline from
            // an earlier session still belongs to this board: attempt its
            // restore so repeated failed opens cannot leave it dangling.
            // Tuning and initialization stay refused.
            if profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp100 {
                if let Some(pending) = lease.gp100_hbm_baseline() {
                    if restore_gp100_hbm_baseline(pci, &mut guard, pending) {
                        lease.clear_gp100_hbm_baseline();
                    }
                }
            }
            return Err(-5);
        }
    };
    // USERD-BAR1 eligibility keeps the base semantics for every legacy chip
    // (physically probed and clamped to at least 256 MiB); it is deliberately
    // independent of the GP100 admission gate above.
    // USERD eligibility uses the base pre-promotion computation: the
    // probed value (or the absent-probe fallback) clamped by the limit.
    // A small measured probe must NOT be promoted by the RM fallback when
    // deciding whether USERD BAR1 setup may run.
    let eligible_bytes = nv_rs_core::mmu::vram::clamp_vram_bytes(
        probed_vram_bytes.unwrap_or(16 * 1024 * 1024 * 1024),
        effective_vram_limit_mb(pci),
    );
    let userd_eligible =
        nv_rs_core::mmu::vram::legacy_userd_eligible(probed_vram_bytes.is_some(), eligible_bytes);
    // Opt-in PCIe link-speed override (Gen1->Gen2/Gen3 for P104-100/P106-100/CMP 100-100, #168).
    let _ = apply_opt_in_pcie_gen_override(
        pci,
        &mut guard,
        nv_rs_core::gpu::pcie_bif::PcieSpeed::Gen3,
        |us| unsafe { nv_rs_os_busy_us(us) },
    );
    // Opt-in GP100 (Tesla P100 / CMP 100-100) HBM2 clock override (default 0=stock, #1 #170).
    // Any pending baseline from an earlier failed restore or unverified tune lives in `KernelGpu`
    // (outliving this call) and MUST be restored before any new tuning or ACR/FECS bring-up.
    if profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gp100 {
        tune_gp100_hbm(lease, pci, &mut guard)?;
    }
    // Opt-in Pascal GP102/GP104 GDDR5X runtime memory-timing tightening (#171).
    // Any pending baseline from an earlier failed restore or failed rollback lives in
    // `RETAINED_GDDR5X_BASELINES` (outliving this call) and MUST be restored before any
    // new tuning or ACR/FECS bring-up.
    if profile.id.is_pascal() {
        if let Some(pending) = load_retained_gddr5x_baseline(pci) {
            if nv_rs_core::gpu::gddr5x_timings::restore_baseline(&mut guard, &pending).is_ok() {
                clear_retained_gddr5x_baseline(pci);
            } else {
                return Err(-5);
            }
        }
        match apply_opt_in_gddr5x_timings(pci, &mut guard) {
            Gddr5xApplyOutcome::Unchanged => {}
            Gddr5xApplyOutcome::Applied(snap) => {
                retain_gddr5x_baseline(pci, snap);
            }
            Gddr5xApplyOutcome::RollbackFailed(snap) => {
                retain_gddr5x_baseline(pci, snap);
                if nv_rs_core::gpu::gddr5x_timings::restore_baseline(&mut guard, &snap).is_ok() {
                    clear_retained_gddr5x_baseline(pci);
                }
                return Err(-5);
            }
        }
    }

    let init_res: Result<u64, i32> = (|| {
        let _pmc_enable = guard.read(0x0000_0200).unwrap_or(0);
        let _ptop = pre_gsp_boot::parse_ptop_device_info(|reg| guard.read(reg).ok());
        // 1. ACR bootstrap plan (`_nv016915rm` GM10X unsupported, `_nv016827rm` GM20X PMU,
        //    `_nv016828rm` GP100 PMU, `_nv016888rm` GP102..GP108 SEC2) + WPR1 bounds query
        //    + live HS Falcon ACR execution when the extracted firmware pack is installed.
        let mut gm10x_image_size: Option<u32> = None;
        match pre_gsp_boot::acr_bootstrap_plan(profile.id) {
            Ok(plan) => {
                unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_ACR, plan.falcon_base) };
                let wpr_ops = pre_gsp_boot::encode_wpr_query_mmio();
                let _ = exec_legacy_mmio_ops(&mut guard, &wpr_ops)?;
                if let Ok(loaded) = &legacy_fw {
                    if let Ok(pack) = loaded.pack() {
                        if let Ok(mb0) = run_legacy_acr_hs_falcon(
                            &mut guard,
                            &pack,
                            profile.id,
                            plan.falcon_base,
                        ) {
                            unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_ACR_MB0, mb0) };
                        }
                    }
                }
            }
            Err(_) => {
                // GM107/GM108: ACR not supported (`0x56`), proceed cleanly without ACR.
                unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_ACR, 0) };
                // GM107: boot FECS/GPCCS non-secure from the GM10x netlist, so the image-size
                // discovery below gets an answer.
                if profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gm107 {
                    if let Ok(loaded) = &legacy_fw {
                        if let Ok(pack) = loaded.pack() {
                            // hwtest 10: nouveau's order - `nvkm_mc_reset` of PFIFO (bit 8) and
                            // GR (bit 12), then `gk104_fifo_init` - before the FECS ctxsw.
                            gm107_mc_reset_and_fifo_init(&mut guard, pci);
                            gm107_pcie_link_gen3(&mut guard, pci);
                            let result = match boot_gm10x_ctxsw(&mut guard, &pack) {
                                Ok((us, size)) => {
                                    gm10x_image_size = Some(size);
                                    us
                                }
                                Err(error) => error as u32,
                            };
                            unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_CTXSW, result) };
                            // Decode + stash the PMU image (descriptor 0x114f638) for the
                            // memory-clock switch at the end of run_gm107_golden.
                            unsafe {
                                nv_rs_bringup_note(
                                    pci,
                                    0x4747_0d18,
                                    unpack_gm107_pmu_image(&pack) as u32,
                                );
                            }
                            let pmc_after_ctxsw = guard.read(0x200).unwrap_or(0);
                            unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_PMC_CTXSW, pmc_after_ctxsw) };
                        }
                    }
                }
            }
        }

        // 2. PMU PRI engine reset (`_nv052252rm` on GP102..GP108: `0x10a3c0` + 10 readbacks).
        if profile.pmu_pri_reset {
            let mut pmu_ops = [MmioOp::Read32 { reg: 0 }; 11];
            if let Ok(n) = pre_gsp_boot::pmu_pri_reset_mmio(profile.id, false, &mut pmu_ops) {
                let _ = exec_legacy_mmio_ops(&mut guard, &pmu_ops[..n])?;
            }
        }

        // 3. Pascal `0xb069` single-queue replayable fault interrupt (`_nv040696rm`: `0x160 = 0x200`).
        if profile.id.is_pascal() {
            if let Ok(op) =
                mmu_v2_pascal::fault_intr_mmio(mmu_v2_pascal::PASCAL_FAULT_QUEUE_REPLAYABLE, true)
            {
                let _ = exec_legacy_mmio_ops(&mut guard, &[op])?;
            }
        }

        // 4. FECS golden context size discovery (`FECS_METHOD_DISCOVER_IMAGE_SIZE = 0x10`).
        //    GM107 already asked its non-secure FECS (`boot_gm10x_ctxsw`); its golden context
        //    is generated later (`run_gm107_golden`), so it sends no further method here.
        let fecs_size = match gm10x_image_size {
            Some(size) => size,
            None => {
                let fecs_ops = pre_gsp_boot::fecs_method_push_mmio(
                    pre_gsp_boot::FECS_METHOD_DISCOVER_IMAGE_SIZE,
                    0,
                );
                exec_legacy_mmio_ops(&mut guard, &fecs_ops)?
            }
        };
        let main_ctx_size = if gm10x_image_size.is_some() && fecs_size >= 0x1000 {
            u64::from(fecs_size)
        } else if fecs_size >= 0x1000
            && fecs_size != u32::MAX
            && (fecs_size & 0xffff_0000) != 0xbadf_0000
        {
            // Trigger golden GR context save via FECS when FECS responded with a valid image size.
            let save_ops =
                pre_gsp_boot::fecs_method_push_mmio(pre_gsp_boot::FECS_METHOD_GOLDEN_IMAGE_SAVE, 0);
            let _ = exec_legacy_mmio_ops(&mut guard, &save_ops);
            u64::from(fecs_size)
        } else {
            0x18_0000
        };
        unsafe {
            nv_rs_bringup_note(pci, NOTE_LEGACY_FECS_SZ, main_ctx_size as u32);
            nv_rs_bringup_note(pci, NOTE_LEGACY_STAGE, 2);
        }
        Ok(main_ctx_size)
    })();
    let main_ctx_size = match init_res {
        Ok(sz) => sz,
        Err(err) => {
            if let Some(base) = lease.gp100_hbm_baseline() {
                if restore_gp100_hbm_baseline(pci, &mut guard, base) {
                    lease.clear_gp100_hbm_baseline();
                }
            }
            if let Some(snap) = load_retained_gddr5x_baseline(pci) {
                if nv_rs_core::gpu::gddr5x_timings::restore_baseline(&mut guard, &snap).is_ok() {
                    clear_retained_gddr5x_baseline(pci);
                }
            }
            return Err(err);
        }
    };
    // Stock raises the clocks after its golden context too.
    if profile.id == nv_rs_core::gpu::legacy_hal::chip::ChipId::Gm107 {
        gm107_clocks_up(&mut guard, pci);
    }

    drop(guard);

    #[cfg(not(nv_rs_edu_guest))]
    if runtime {
        unsafe {
            // `nv_rs_runtime_park_wait` drops the RM API lock while parked and takes it
            // again at stop, so the caller must own it across activate, park and
            // deactivate, as the GV100 path (`ApiGuard`) and `ga10x::open` do. Without
            // it this thread exits holding the lock and the next remove deadlocks.
            let _api = ApiGuard::acquire();
            crate::rmapi_node::activate_legacy_runtime(
                pci,
                profile,
                main_ctx_size,
                vram_bytes,
                userd_eligible,
                None,
                None,
            )?;
            crate::rmapi_node::update_live_telemetry(pci, 0, None, None, None);
            note_legacy_runtime_up(lease, profile);
            let park_err = park_legacy_runtime(pci, None, None, None).err();
            let mut restore_err: Option<i32> = None;
            if profile.id.is_pascal() {
                match lease.lock_register_io() {
                    Ok(mut g) => {
                        if let Some(base) = lease.gp100_hbm_baseline() {
                            if restore_gp100_hbm_baseline(pci, &mut g, base) {
                                lease.clear_gp100_hbm_baseline();
                            } else {
                                restore_err = Some(-5);
                            }
                        }
                        if let Some(snap) = load_retained_gddr5x_baseline(pci) {
                            if nv_rs_core::gpu::gddr5x_timings::restore_baseline(&mut g, &snap)
                                .is_ok()
                            {
                                clear_retained_gddr5x_baseline(pci);
                            } else if restore_err.is_none() {
                                restore_err = Some(-5);
                            }
                        }
                        if let Ok(op) = mmu_v2_pascal::fault_intr_mmio(
                            mmu_v2_pascal::PASCAL_FAULT_QUEUE_REPLAYABLE,
                            false,
                        ) {
                            let _ = exec_legacy_mmio_ops(&mut g, &[op]);
                        }
                    }
                    Err(err) => {
                        if lease.gp100_hbm_baseline().is_some() {
                            nv_rs_bringup_note(pci, NOTE_LEGACY_HBM_LOCK_FAIL, err as u32);
                            restore_err = Some(err);
                        }
                        if load_retained_gddr5x_baseline(pci).is_some() && restore_err.is_none() {
                            restore_err = Some(err);
                        }
                    }
                }
            }
            crate::rmapi_node::deactivate_runtime(pci);
            return match restore_err.or(park_err) {
                Some(err) => Err(err),
                None => Ok(()),
            };
        }
    }

    let mut restore_err: Option<i32> = None;
    let has_gp100_hbm = lease.gp100_hbm_baseline().is_some();
    let has_gddr5x = load_retained_gddr5x_baseline(pci).is_some();
    if has_gp100_hbm || has_gddr5x {
        match unsafe { lease.lock_register_io() } {
            Ok(mut g) => {
                if let Some(base) = lease.gp100_hbm_baseline() {
                    if restore_gp100_hbm_baseline(pci, &mut g, base) {
                        lease.clear_gp100_hbm_baseline();
                    } else {
                        restore_err = Some(-5);
                    }
                }
                if let Some(snap) = load_retained_gddr5x_baseline(pci) {
                    if nv_rs_core::gpu::gddr5x_timings::restore_baseline(&mut g, &snap).is_ok() {
                        clear_retained_gddr5x_baseline(pci);
                    } else if restore_err.is_none() {
                        restore_err = Some(-5);
                    }
                }
            }
            Err(err) => {
                if has_gp100_hbm {
                    unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_HBM_LOCK_FAIL, err as u32) };
                }
                restore_err = Some(err);
            }
        }
    }

    if let Some(err) = restore_err {
        Err(err)
    } else if runtime {
        Ok(())
    } else {
        Err(-95)
    }
}

/// `gp100_vram_reserve` (module parameter, read-only after load), normalised: 0, 1, 2 or 3
/// (`nv_rs_core::mmu::vram::gp100_vram_reserve_setting`; the shim logs a bad value once).
#[cfg(not(nv_rs_edu_guest))]
pub(crate) fn gp100_vram_reserve() -> u32 {
    unsafe extern "C" {
        fn nv_rs_gp100_vram_reserve() -> u32;
    }
    nv_rs_core::mmu::vram::gp100_vram_reserve_setting(unsafe { nv_rs_gp100_vram_reserve() })
}

#[cfg(nv_rs_edu_guest)]
pub(crate) fn gp100_vram_reserve() -> u32 {
    0
}

/// Resolves the effective opt-in downward VRAM ceiling (MiB) for `pci`, honoring
/// per-BDF `vram_limit_mb_map` overrides over the global `vram_limit_mb` (#174).
/// Kept `#[inline(never)]` so the 256-byte map buffer stays out of caller frames.
#[inline(never)]
pub(crate) fn effective_vram_limit_mb(pci: *mut core::ffi::c_void) -> u32 {
    let global = unsafe { nv_rs_vram_limit_mb() };
    let mut map_buf = core::mem::MaybeUninit::<[u8; 256]>::uninit();
    let map_len =
        unsafe { nv_rs_vram_limit_mb_map_copy(map_buf.as_mut_ptr().cast::<u8>(), 256) }.min(256);
    if map_len == 0 {
        return global;
    }
    let mut dom = 0u16;
    let mut bus = 0u8;
    let mut dev = 0u8;
    let mut func = 0u8;
    if unsafe { nv_rs_pci_bdf(pci, &mut dom, &mut bus, &mut dev, &mut func) } {
        let slice = unsafe { core::slice::from_raw_parts(map_buf.as_ptr().cast::<u8>(), map_len) };
        nv_rs_core::mmu::vram::effective_vram_limit_mb_for_bdf(global, slice, dom, bus, dev, func)
    } else {
        global
    }
}

enum Gp100HbmTuneOutcome {
    Unchanged,
    Tuned {
        baseline: nv_rs_core::gpu::hbm_clock::HbmCoeff,
    },
    FailedUnverified {
        baseline: nv_rs_core::gpu::hbm_clock::HbmCoeff,
    },
}

#[inline(never)]
fn restore_gp100_hbm_baseline(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
    base: nv_rs_core::gpu::hbm_clock::HbmCoeff,
) -> bool {
    let ok = nv_rs_core::gpu::hbm_clock::restore_hbm_for_profile(
        guard,
        &nv_rs_core::gpu::hbm_clock::PROFILE_GP100,
        base,
        |us| unsafe { nv_rs_os_busy_us(us) },
    );
    if !ok {
        unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_HBM_RESTORE_FAIL, base.0) };
    }
    ok
}

/// Applies opt-in GP100 (Tesla P100 / CMP 100-100) HBM2 clock override (#1, #170).
/// Kept `#[inline(never)]` so the 256-byte BDF map buffer stays out of the caller's frame.
#[inline(never)]
fn apply_opt_in_gp100_hbm(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
) -> Gp100HbmTuneOutcome {
    use nv_rs_core::gpu::hbm_clock::{
        effective_hbm_ndiv_for_bdf, set_hbm_ndiv_for_profile, HbmArch, HbmUnlockStatus,
        PROFILE_GP100,
    };
    let global_ndiv = unsafe { nv_rs_p100_hbm_ndiv() };
    let mut map_buf = core::mem::MaybeUninit::<[u8; 256]>::uninit();
    let map_len =
        unsafe { nv_rs_p100_hbm_ndiv_map_copy(map_buf.as_mut_ptr().cast::<u8>(), 256) }.min(256);
    let mut dom = 0u16;
    let mut bus = 0u8;
    let mut dev = 0u8;
    let mut func = 0u8;
    let target = if map_len > 0
        && unsafe { nv_rs_pci_bdf(pci, &mut dom, &mut bus, &mut dev, &mut func) }
    {
        let slice = unsafe { core::slice::from_raw_parts(map_buf.as_ptr().cast::<u8>(), map_len) };
        effective_hbm_ndiv_for_bdf(global_ndiv, slice, dom, bus, dev, func)
    } else if global_ndiv > u32::from(u8::MAX) {
        u8::MAX
    } else {
        global_ndiv as u8
    };
    if target == 0 {
        return Gp100HbmTuneOutcome::Unchanged;
    }
    match set_hbm_ndiv_for_profile(guard, &PROFILE_GP100, target, |us| unsafe {
        nv_rs_os_busy_us(us);
    }) {
        HbmUnlockStatus::Unlocked { from, to, lock_us } => {
            unsafe {
                nv_rs_hbm_clock_arch_log(
                    HbmArch::Gp100.log_id(),
                    PROFILE_GP100.coeff_khz(from),
                    PROFILE_GP100.coeff_khz(to),
                    u32::from(from.ndiv()),
                    u32::from(to.ndiv()),
                    lock_us,
                );
            }
            Gp100HbmTuneOutcome::Tuned { baseline: from }
        }
        HbmUnlockStatus::FailedUnverified { from } => {
            unsafe { nv_rs_bringup_note(pci, NOTE_LEGACY_HBM_RESTORE_FAIL, from.0) };
            Gp100HbmTuneOutcome::FailedUnverified { baseline: from }
        }
        _ => Gp100HbmTuneOutcome::Unchanged,
    }
}

struct RetainedGddr5xBaseline {
    bdf_key: core::sync::atomic::AtomicU64,
    boot0: core::sync::atomic::AtomicU32,
    config3: core::sync::atomic::AtomicU32,
    config4: core::sync::atomic::AtomicU32,
}

#[allow(clippy::declare_interior_mutable_const)]
const EMPTY_RETAINED_GDDR5X: RetainedGddr5xBaseline = RetainedGddr5xBaseline {
    bdf_key: core::sync::atomic::AtomicU64::new(0),
    boot0: core::sync::atomic::AtomicU32::new(0),
    config3: core::sync::atomic::AtomicU32::new(0),
    config4: core::sync::atomic::AtomicU32::new(0),
};

static RETAINED_GDDR5X_BASELINES: [RetainedGddr5xBaseline; 16] = [EMPTY_RETAINED_GDDR5X; 16];

fn gddr5x_pci_key(pci: *mut core::ffi::c_void) -> u64 {
    let mut dom = 0u16;
    let mut bus = 0u8;
    let mut dev = 0u8;
    let mut func = 0u8;
    if unsafe { nv_rs_pci_bdf(pci, &mut dom, &mut bus, &mut dev, &mut func) } {
        (1u64 << 63)
            | (u64::from(dom) << 16)
            | (u64::from(bus) << 8)
            | (u64::from(dev) << 3)
            | u64::from(func)
    } else {
        (1u64 << 62) | (pci as usize as u64)
    }
}

fn retain_gddr5x_baseline(
    pci: *mut core::ffi::c_void,
    snap: nv_rs_core::gpu::gddr5x_timings::Gddr5xTimingSnapshot,
) {
    use core::sync::atomic::Ordering;
    let key = gddr5x_pci_key(pci);
    for slot in RETAINED_GDDR5X_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            // Preserve the original factory snapshot if already retained.
            return;
        }
    }
    for slot in RETAINED_GDDR5X_BASELINES.iter() {
        if slot
            .bdf_key
            .compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            slot.boot0.store(snap.boot0, Ordering::Release);
            slot.config3.store(snap.config3, Ordering::Release);
            slot.config4.store(snap.config4, Ordering::Release);
            return;
        }
    }
}

fn load_retained_gddr5x_baseline(
    pci: *mut core::ffi::c_void,
) -> Option<nv_rs_core::gpu::gddr5x_timings::Gddr5xTimingSnapshot> {
    use core::sync::atomic::Ordering;
    let key = gddr5x_pci_key(pci);
    for slot in RETAINED_GDDR5X_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            let boot0 = slot.boot0.load(Ordering::Acquire);
            if boot0 == 0 {
                return None;
            }
            return Some(nv_rs_core::gpu::gddr5x_timings::Gddr5xTimingSnapshot {
                boot0,
                fbio_broadcast: 0,
                timing1_refresh: 0,
                config0: 0,
                config1: 0,
                config2: 0,
                config3: slot.config3.load(Ordering::Acquire),
                config4: slot.config4.load(Ordering::Acquire),
            });
        }
    }
    None
}

fn clear_retained_gddr5x_baseline(pci: *mut core::ffi::c_void) {
    use core::sync::atomic::Ordering;
    let key = gddr5x_pci_key(pci);
    for slot in RETAINED_GDDR5X_BASELINES.iter() {
        if slot.bdf_key.load(Ordering::Acquire) == key {
            slot.boot0.store(0, Ordering::Release);
            slot.config3.store(0, Ordering::Release);
            slot.config4.store(0, Ordering::Release);
            slot.bdf_key.store(0, Ordering::Release);
            return;
        }
    }
}

enum Gddr5xApplyOutcome {
    Unchanged,
    Applied(nv_rs_core::gpu::gddr5x_timings::Gddr5xTimingSnapshot),
    RollbackFailed(nv_rs_core::gpu::gddr5x_timings::Gddr5xTimingSnapshot),
}

/// Applies opt-in Pascal GP102/GP104 GDDR5X runtime memory timings (#171).
/// Kept `#[inline(never)]` so the 256-byte BDF map buffer stays out of the caller's frame.
#[inline(never)]
fn apply_opt_in_gddr5x_timings(
    pci: *mut core::ffi::c_void,
    guard: &mut LockedGpuRegisters,
) -> Gddr5xApplyOutcome {
    use nv_rs_core::gpu::gddr5x_timings::{
        apply_profile, effective_profile_for_bdf, Gddr5xTimingError, Gddr5xTimingProfile,
    };
    let global_raw = unsafe { nv_rs_gddr5x_timing_profile() };
    let mut map_buf = core::mem::MaybeUninit::<[u8; 256]>::uninit();
    let map_len =
        unsafe { nv_rs_gddr5x_timing_map_copy(map_buf.as_mut_ptr().cast::<u8>(), 256) }.min(256);
    let mut dom = 0u16;
    let mut bus = 0u8;
    let mut dev = 0u8;
    let mut func = 0u8;
    let target =
        if map_len > 0 && unsafe { nv_rs_pci_bdf(pci, &mut dom, &mut bus, &mut dev, &mut func) } {
            let map_slice =
                unsafe { core::slice::from_raw_parts(map_buf.as_ptr().cast::<u8>(), map_len) };
            effective_profile_for_bdf(global_raw, map_slice, dom, bus, dev, func)
        } else {
            Gddr5xTimingProfile::from_raw(global_raw).unwrap_or(Gddr5xTimingProfile::Stock)
        };
    if target == Gddr5xTimingProfile::Stock {
        return Gddr5xApplyOutcome::Unchanged;
    }
    match apply_profile(guard, target) {
        Ok(outcome) => {
            unsafe {
                nv_rs_gddr5x_timing_log(
                    outcome.profile.as_u32(),
                    u32::from(outcome.from_t0),
                    u32::from(outcome.to_t0),
                    u32::from(outcome.from_t1),
                    u32::from(outcome.to_t1),
                );
            }
            Gddr5xApplyOutcome::Applied(outcome.snapshot)
        }
        Err(Gddr5xTimingError::RollbackFailed { baseline }) => {
            Gddr5xApplyOutcome::RollbackFailed(baseline)
        }
        Err(_) => Gddr5xApplyOutcome::Unchanged,
    }
}

/// Resolves `(runtime_engines, bringup_level)` uniformly across GSP-RM, Maxwell/Pascal,
/// and GV100 bring-up: an explicit `bringup=N` (`N > 0`) diagnostic staging request always
/// takes precedence over the default `runtime_engines=1` runtime mode.
#[inline]
unsafe fn resolve_bringup_mode() -> (bool, u32) {
    let bringup_req = unsafe { nv_rs_bringup_level() };
    let runtime = if bringup_req > 0 {
        false
    } else {
        unsafe { nv_rs_runtime_engines() }
    };
    let level = if runtime { 9 } else { bringup_req };
    (runtime, level)
}

/// Emit an open-path trace step (note `0x4c4700f0`) when the `open_trace`
/// module parameter is enabled. Used to time the sequence between the
/// device-node open and the first legacy bring-up note.
fn open_trace_note(pci: *mut core::ffi::c_void, step: u32) {
    if unsafe { nv_rs_open_trace_enabled() } != 0 {
        unsafe { nv_rs_bringup_note(pci, 0x4c47_00f0, step) };
    }
}

/// # Safety
/// A published owner serializes device-node access against destruction of
/// the key storage. This entry runs in sleepable VFS context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_first_open(key: *const gpu_registry::Key) -> i32 {
    unsafe {
        if key.is_null()
            || !(key as usize).is_multiple_of(core::mem::align_of::<gpu_registry::Key>())
        {
            return -22;
        }
        let result: Result<(), i32> = (|| {
            let lease = gpu_registry::acquire(key.read())?;
            open_trace_note(lease.pci_token(), 0x02);
            lease.with_open_power(|| {
                open_trace_note(lease.pci_token(), 0x03);
                // Detect architecture from (PMC_BOOT_0, PMC_BOOT_42):
                // - Turing / Ampere / Ada / Hopper / Blackwell -> GSP-RM firmware loader & live RPC session.
                // - Maxwell (GM107-GM206) / Pascal (GP100-GP108) -> pre-GSP legacy_hal bring-up & runtime.
                // - Volta (GV100) -> existing pre-GSP faithful first-open path (100% unchanged).
                let boot = lease.boot()?;
                open_trace_note(lease.pci_token(), 0x04);
                let boot_id =
                    nv_rs_core::gpu::chip_arch::BootId::from_pmc_boot(boot.boot0, boot.boot42);
                if crate::gsp_bringup::is_gsp_rm_arch(&boot_id) {
                    // A GSP-RM card has no pre-GSP stage path, and that path's entry
                    // is the only cold-open caller of the inventory, so record the
                    // read-only registers here. The inventory describes the card,
                    // not the level: `boot_gsp_rm` returns at its level-0 gate
                    // before any other read. No write is made and no GSP register
                    // state is touched. The GV100 firmware container probe stays on
                    // the pre-GSP path, where that container is the one consumed.
                    if nv_rs_hardware_inventory() {
                        log_register_inventory(&lease)?;
                    }
                    let (_runtime, level) = resolve_bringup_mode();
                    return crate::gsp_bringup::boot_gsp_rm(&lease, boot_id, level);
                }
                if let Some(legacy_profile) =
                    nv_rs_core::gpu::legacy_hal::chip::profile_for_pmc_boot(boot.boot0, boot.boot42)
                {
                    open_trace_note(lease.pci_token(), 0x05);
                    let (runtime, level) = resolve_bringup_mode();
                    return boot_maxwell_pascal_pre_gsp(&lease, legacy_profile, level, runtime);
                }
                let (pci_token, _irq) = {
                    let mut guard = lease.lock_register_io()?;
                    let pci_token = guard.pci_token();
                    device_software::admit_cold_irq(&lease, &mut guard)?;
                    let irq = ColdRegistration::register(&mut guard)?;
                    #[cfg(nv_rs_edu_guest)]
                    if vm_verify_open_irq(guard.pci_token(), irq.mode()) != 0 {
                        return Err(-5);
                    }
                    (pci_token, irq)
                };
                #[cfg(not(nv_rs_edu_guest))]
                struct ColdIrqPublish(*mut core::ffi::c_void);
                #[cfg(not(nv_rs_edu_guest))]
                impl Drop for ColdIrqPublish {
                    fn drop(&mut self) {
                        crate::rmapi_engine::set_cold_irq_handle(self.0, core::ptr::null_mut());
                    }
                }
                #[cfg(not(nv_rs_edu_guest))]
                crate::rmapi_engine::set_cold_irq_handle(pci_token, _irq.raw_ptr());
                #[cfg(not(nv_rs_edu_guest))]
                let _irq_pub = ColdIrqPublish(pci_token);
                runtime_threads::with(|registry| {
                    let mut services = ThreadServices::new(UnavailableDiagnostics);
                    let mut current = registry
                        .enter(
                            nv_rs_core::gpu::thread_timeout::NODE_DEVICE_INIT,
                            nv_rs_gpu_first_open as *const () as u64,
                            &mut services,
                        )
                        .map_err(status_errno)?
                        .ok_or(-95)?;
                    let _api = ApiGuard::acquire();
                    let mut guard = lease.lock_register_io()?;
                    #[cfg(nv_rs_edu_guest)]
                    let prepared = device_software::prepare_edu(&lease, &mut guard);
                    #[cfg(not(nv_rs_edu_guest))]
                    let prepared = device_software::prepare(&lease, &mut guard);
                    prepared.map_err(|error| error.kernel)?;
                    configure_timeout_with(&lease, &mut guard, |owner, view| {
                        if !core::ptr::eq(owner, current.registry()) {
                            return Err(-19);
                        }
                        initialize_timeout(view, &mut current, &mut services)
                    })?;
                    drop(guard);
                    let inventory = nv_rs_hardware_inventory();
                    let (runtime, level) = resolve_bringup_mode();
                    run_first_open_stages(&lease, inventory, runtime, level)
                })?
            })?
        })();
        result.map_or_else(|error| error, |()| 0)
    }
}

/// The PMU readiness wrappers below are the native-codegen audit's targets (`codegen_audit.rs`,
/// `tools/check_native_codegen.py`): the module itself does not call them.
#[cfg(feature = "codegen_audit")]
#[derive(Debug)]
#[allow(
    dead_code,
    reason = "the payloads are the cause, kept for `Debug`; the audit only compiles the wrappers"
)]
pub(crate) enum PmuWaitError {
    Device(device_software::Error),
    TimeoutAssociation(timeout_runtime::Error),
    Service(NvStatus),
}

/// Drive PMU readiness with the actual timeout record for this locked GPU.
/// # Safety
/// The caller owns the startup phase, same-GPU PMU lifecycle, IRQ dispatcher
/// and any firmware storage. Providers must not reacquire the operation lock.
#[cfg(feature = "codegen_audit")]
pub(crate) unsafe fn wait_pmu_ready(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    services: &mut dyn pmu_wait::Services,
    io: &mut dyn timeout::Io,
    mode: pmu_wait::Mode,
) -> Result<ExecutedStatus, PmuWaitError> {
    unsafe {
        let data = pmu_timeout_data(lease, guard)?;
        pmu_wait::wait(services, io, &data, mode).map_err(PmuWaitError::Service)
    }
}

#[cfg(feature = "codegen_audit")]
unsafe fn pmu_timeout_data(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
) -> Result<timeout::Data, PmuWaitError> {
    unsafe {
        device_software::with(lease, guard, |mut view| {
            view.with_timeout_data(|data| timeout::Data {
                default_us: data.default_us,
                default_flags: data.default_flags,
                gpu: data.gpu,
            })
        })
        .map_err(PmuWaitError::Device)?
        .map_err(PmuWaitError::TimeoutAssociation)
    }
}

/// # Safety
/// The supplied startup owns the serialized services for this GPU for the
/// duration of the wait. Its callbacks must not reacquire the GPU operation lock.
#[cfg(feature = "codegen_audit")]
pub(crate) unsafe fn wait_pmu_startup<O: PmuStartupOwner + ?Sized>(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    startup: &mut PmuStartup<'_, '_, '_, O>,
    io: &mut dyn timeout::Io,
    mode: pmu_wait::Mode,
) -> Result<ExecutedStatus, PmuWaitError> {
    unsafe {
        if !lease.matches_pci(startup.pci_token()) {
            return Err(PmuWaitError::Service(NvStatus(0x40)));
        }
        wait_pmu_ready(lease, guard, startup, io, mode)
    }
}

/// # Safety
/// Same GPU and serialization contract as the startup wait. The completion
/// receiver must remain valid if the command remains in flight after an error.
#[cfg(feature = "codegen_audit")]
pub(crate) unsafe fn submit_pmu_sync<O: PmuStartupOwner + ?Sized>(
    lease: &GpuLease,
    guard: &mut LockedGpuRegisters,
    startup: &mut PmuStartup<'_, '_, '_, O>,
    io: &mut dyn timeout::Io,
    request: pmu_sequence::Request<'_>,
    timeout_us: u32,
    flags: u32,
) -> Result<Result<pmu_sequence::Submitted, pmu_sequence::Error>, PmuWaitError> {
    unsafe {
        if !lease.matches_pci(startup.pci_token()) {
            return Err(PmuWaitError::Service(NvStatus(0x40)));
        }
        let data = pmu_timeout_data(lease, guard)?;
        let mut deadline =
            timeout::Token::start(io, &data, timeout_us, flags).map_err(PmuWaitError::Service)?;
        Ok(startup.submit_sync(io, &data, &mut deadline, request))
    }
}

/// Note codes for PM suspend/resume hardware health checks.
const NOTE_PM_ALIVE: u32 = 0x504d_0001;
const NOTE_PM_LOST: u32 = 0x504d_00ee;

/// Validate `PMC_BOOT_0` readback against the probed GPU identity.
/// Mirrors 580.178.04 `nv_check_gpu_state` (`nv.c:4336-4341`): `0xffff_ffff`
/// or a mismatched `PMC_BOOT_0` reports `-ENODEV` (`NV_ERR_GPU_IS_LOST`).
pub const fn verify_boot0_alive(expected_boot0: u32, observed_boot0: u32) -> Result<(), i32> {
    if observed_boot0 == u32::MAX || observed_boot0 == 0 || observed_boot0 != expected_boot0 {
        Err(-19)
    } else {
        Ok(())
    }
}

/// Verify BAR0 `PMC_BOOT_0` is reachable and matches the probed chip across
/// S3/S4 suspend/resume and RTD3 runtime resume.
/// # Safety
/// `storage` is a live `KernelGpu` owned by the PCI driver.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nv_rs_gpu_pm_verify_alive(storage: *mut crate::gpu::KernelGpu) -> i32 {
    unsafe {
        let lease = match GpuLease::acquire_pinned(storage) {
            Ok(lease) => lease,
            Err(err) => return err,
        };
        let expected = match lease.boot() {
            Ok(boot) => boot.boot0,
            Err(err) => return err,
        };
        let mut guard = match lease.lock_register_io() {
            Ok(guard) => guard,
            Err(err) => return err,
        };
        let observed = match guard.read(0x0000_0000) {
            Ok(val) => val,
            Err(err) => return err,
        };
        match verify_boot0_alive(expected, observed) {
            Ok(()) => {
                // Check NV_PBUS_VBIOS_SCRATCH(4) (0x1410) bit 6 (devinit completed) on resume
                // so cold-POSTed GPUs after D3cold/S3 are flagged for full re-init.
                let vbios_scratch = guard.read(0x0000_1410).unwrap_or(0);
                let devinit_done = (vbios_scratch & (1 << 6)) != 0;
                nv_rs_bringup_note(
                    guard.pci_token(),
                    NOTE_PM_ALIVE,
                    if devinit_done { observed } else { observed | 1 },
                );
                0
            }
            Err(err) => {
                nv_rs_bringup_note(guard.pci_token(), NOTE_PM_LOST, observed);
                err
            }
        }
    }
}

#[cfg(test)]
mod pm_verify_tests {
    use super::verify_boot0_alive;

    #[test]
    fn boot0_alive_accepts_exact_match_and_rejects_lost_gpu() {
        const GV100_BOOT0: u32 = 0x1400_00a1;
        assert_eq!(verify_boot0_alive(GV100_BOOT0, GV100_BOOT0), Ok(()));
        assert_eq!(verify_boot0_alive(GV100_BOOT0, u32::MAX), Err(-19));
        assert_eq!(verify_boot0_alive(GV100_BOOT0, 0), Err(-19));
        assert_eq!(verify_boot0_alive(GV100_BOOT0, 0x1680_00a1), Err(-19));
    }
}

/// 29y: stock GM107 GR clock-gating block (BLCG/SLCG), mmio-mmio2.txt l.304010-304128, verbatim.
/// Stock writes it before the ctxsw falcons load; it includes GPCCS 0x41a890/0x41a8b0/0x41a894.
static GM107_STOCK_GR_GATING: [(u32, u32); 119] = [
    (0x4041f0, 0x00004046),
    (0x409890, 0x00000045),
    (0x4098b0, 0x0000007f),
    (0x407000, 0x00004041),
    (0x405bf0, 0x00004044),
    (0x4078c0, 0x00000042),
    (0x406000, 0x00004044),
    (0x405860, 0x00004042),
    (0x40590c, 0x00004044),
    (0x408040, 0x00004044),
    (0x408810, 0x00004042),
    (0x408818, 0x00004042),
    (0x408a80, 0x00004042),
    (0x408a88, 0x00004042),
    (0x408a90, 0x00004042),
    (0x408a98, 0x00004042),
    (0x408aa0, 0x00004042),
    (0x408aa8, 0x00004042),
    (0x4089a8, 0x00004042),
    (0x4089b0, 0x00000042),
    (0x4089b8, 0x00004042),
    (0x41a890, 0x00000042),
    (0x41a8b0, 0x0000007f),
    (0x418c70, 0x00004044),
    (0x418cf0, 0x00004044),
    (0x419020, 0x00004042),
    (0x419038, 0x00000042),
    (0x418898, 0x00000042),
    (0x419a40, 0x00004042),
    (0x419a48, 0x00004042),
    (0x419a50, 0x00004042),
    (0x419a58, 0x00004042),
    (0x419a60, 0x00004042),
    (0x419a68, 0x00004042),
    (0x419a70, 0x00004042),
    (0x419a78, 0x00004042),
    (0x419a80, 0x00004042),
    (0x419cd4, 0x00000002),
    (0x419cdc, 0x00000002),
    (0x419c70, 0x00004045),
    (0x419fd0, 0x00000044),
    (0x419fd8, 0x00000045),
    (0x419fe0, 0x00000044),
    (0x419fe8, 0x00000042),
    (0x419ff0, 0x00000045),
    (0x419ff8, 0x00000002),
    (0x419f90, 0x00000002),
    (0x418500, 0x00004044),
    (0x418608, 0x00004042),
    (0x418688, 0x00004042),
    (0x418718, 0x00000042),
    (0x418828, 0x00000044),
    (0x418bbc, 0x00004042),
    (0x418970, 0x00004042),
    (0x418d70, 0x00004044),
    (0x418f0c, 0x00004044),
    (0x418e0c, 0x00004044),
    (0x419868, 0x00000042),
    (0x41be28, 0x00000042),
    (0x41bfe8, 0x00004044),
    (0x41bed0, 0x00004044),
    (0x13c820, 0x0001007f),
    (0x13cbe0, 0x00000042),
    (0x4041f4, 0x00000002),
    (0x409894, 0x00000000),
    (0x407004, 0x00000000),
    (0x4078c4, 0x00000000),
    (0x406004, 0x00000000),
    (0x405864, 0x00000000),
    (0x405910, 0xfffffff0),
    (0x408044, 0x00000000),
    (0x408814, 0x00000000),
    (0x40881c, 0x00000000),
    (0x408a84, 0x00000000),
    (0x408a8c, 0x00000000),
    (0x408a94, 0x00000000),
    (0x408a9c, 0x00000000),
    (0x408aa4, 0x00000000),
    (0x408aac, 0x00000000),
    (0x4089ac, 0x00000000),
    (0x408a24, 0x00000000),
    (0x41a894, 0x00000000),
    (0x418c74, 0xffffffc0),
    (0x418cf4, 0xfffffffe),
    (0x419024, 0x000001fe),
    (0x41889c, 0x00000000),
    (0x419d64, 0x00000000),
    (0x419a44, 0x00000000),
    (0x419a4c, 0x00000000),
    (0x419a54, 0x00000000),
    (0x419a5c, 0x00000000),
    (0x419a64, 0x00000000),
    (0x419a6c, 0x00000000),
    (0x419a74, 0x00000000),
    (0x419a7c, 0x00000000),
    (0x419a84, 0x00000000),
    (0x419cd8, 0x00000000),
    (0x419ce0, 0x00000000),
    (0x419c74, 0x0000001e),
    (0x419fd4, 0x00000000),
    (0x419fdc, 0x00000000),
    (0x419fe4, 0x00000000),
    (0x419ff4, 0x00000000),
    (0x419ffc, 0x00000000),
    (0x418504, 0x0001fffe),
    (0x41860c, 0x00000000),
    (0x41868c, 0x00000000),
    (0x41871c, 0x00000000),
    (0x418388, 0x00000000),
    (0x41882c, 0x00000000),
    (0x418bc0, 0x00000004),
    (0x418974, 0x00000028),
    (0x418d74, 0xffffffe0),
    (0x418f10, 0xffffffe0),
    (0x418e10, 0xfffffffe),
    (0x41986c, 0x00001fc4),
    (0x41be2c, 0x04135fc0),
    (0x41bfec, 0xfffffff0),
    (0x41bed4, 0xfffffffe),
];

/// 29ac: stock GM107 GR hardware init before the ctxsw falcons load, mmio-mmio2.txt
/// l.303291-303603, verbatim (PMU 0x10a004 write dropped). Includes the GPC MMU setup
/// (0x418880.. and the 0x4188b4/0x4188b8 write/read scratch pages near the top of VRAM,
/// above the range our allocator uses), GR config words, interrupt and exception enables.
static GM107_STOCK_GR_HW_INIT: [(u32, u32); 289] = [
    (0x400500, 0x00000000),
    (0x418880, 0x00000000),
    (0x418890, 0x00000000),
    (0x418894, 0x00000000),
    (0x4188b4, 0x01ff6600),
    (0x4188b8, 0x01ff6800),
    (0x40880c, 0x00000000),
    (0x408910, 0x00000000),
    (0x408984, 0x00000000),
    (0x41a8a0, 0x00000000),
    (0x400080, 0x003003c2),
    (0x400088, 0x0001bfe7),
    (0x40008c, 0x00060000),
    (0x400090, 0x00000030),
    (0x40013c, 0x003901f3),
    (0x400140, 0x00000100),
    (0x400144, 0x00000000),
    (0x400148, 0x00000110),
    (0x400138, 0x00000000),
    (0x400130, 0x00000000),
    (0x400134, 0x00000000),
    (0x400124, 0x00000002),
    (0x40415c, 0x00000000),
    (0x404170, 0x00000000),
    (0x4041b4, 0x00000000),
    (0x404488, 0x00000000),
    (0x40448c, 0x00000000),
    (0x407808, 0x00000000),
    (0x406024, 0x00000000),
    (0x405844, 0x00ffffff),
    (0x405850, 0x00000000),
    (0x405900, 0x00000000),
    (0x405908, 0x00000000),
    (0x40803c, 0x00000010),
    (0x407010, 0x00000000),
    (0x407040, 0x40440424),
    (0x407048, 0x0000000a),
    (0x405b44, 0x00000000),
    (0x405b50, 0x00000000),
    (0x418408, 0x00000000),
    (0x4184a0, 0x00000000),
    (0x418604, 0x00000000),
    (0x418680, 0x00000000),
    (0x418714, 0x00000000),
    (0x418384, 0x00000000),
    (0x418388, 0x00000000),
    (0x418814, 0x00000000),
    (0x418818, 0x00000000),
    (0x41881c, 0x00000000),
    (0x418b04, 0x00000000),
    (0x4188c8, 0x00000000),
    (0x4188cc, 0x00000000),
    (0x4188d0, 0x00010000),
    (0x4188d4, 0x00010201),
    (0x418910, 0x00010001),
    (0x418914, 0x00000301),
    (0x418918, 0x00800000),
    (0x418930, 0x00000000),
    (0x418934, 0x00000000),
    (0x418980, 0x77777770),
    (0x418984, 0x77777777),
    (0x418988, 0x77777777),
    (0x41898c, 0x77777777),
    (0x418c04, 0x00000000),
    (0x418c88, 0x00000000),
    (0x418d00, 0x00000000),
    (0x418f00, 0x00000400),
    (0x418f08, 0x00000000),
    (0x418e08, 0x00000000),
    (0x41900c, 0x00000000),
    (0x419018, 0x00000000),
    (0x418884, 0x00000000),
    (0x419dc4, 0x00000000),
    (0x419dc8, 0x00000501),
    (0x419dd0, 0x00000000),
    (0x419dd4, 0x00000100),
    (0x419dd8, 0x00000001),
    (0x419ddc, 0x00000002),
    (0x419de0, 0x00000001),
    (0x419d0c, 0x00000000),
    (0x419d10, 0x00000014),
    (0x419ab0, 0x00000000),
    (0x419ab8, 0x000000e7),
    (0x419abc, 0x00000000),
    (0x419acc, 0x000000ff),
    (0x419ac0, 0x00000000),
    (0x419aa8, 0x00000000),
    (0x419aac, 0x00000000),
    (0x419ad0, 0x00000000),
    (0x419ad4, 0x00000000),
    (0x419ae0, 0x00000000),
    (0x419ae4, 0x00000000),
    (0x419af0, 0x00000000),
    (0x419af4, 0x00000000),
    (0x419af8, 0x00000000),
    (0x419afc, 0x00000000),
    (0x419900, 0x000000ff),
    (0x41980c, 0x00000010),
    (0x419844, 0x00000000),
    (0x419838, 0x000000ff),
    (0x419850, 0x00000004),
    (0x419854, 0x00000000),
    (0x419858, 0x00000000),
    (0x419894, 0x00100401),
    (0x419898, 0x00100401),
    (0x41989c, 0x00100401),
    (0x419c98, 0x00000000),
    (0x419cc0, 0x00000000),
    (0x419cc4, 0x00000000),
    (0x419c0c, 0x00000000),
    (0x419e30, 0x000000ff),
    (0x419e00, 0x00000000),
    (0x419ea0, 0x00000000),
    (0x419ee4, 0x00000000),
    (0x419ea4, 0x00000100),
    (0x419ea8, 0x01000000),
    (0x419ee8, 0x00000091),
    (0x419eb4, 0x00000000),
    (0x419ebc, 0x00000000),
    (0x419ec0, 0x00000000),
    (0x419edc, 0x000c1810),
    (0x419ed8, 0x00000000),
    (0x419ee0, 0x00000000),
    (0x419f74, 0x00005155),
    (0x419f80, 0x00000000),
    (0x419f84, 0x00000000),
    (0x419f88, 0x00000000),
    (0x419f8c, 0x00000000),
    (0x419ccc, 0x00000000),
    (0x419cd0, 0x00000000),
    (0x419c80, 0x3f006022),
    (0x419c88, 0x00000000),
    (0x41be50, 0x000000ff),
    (0x41be04, 0x00000000),
    (0x41be08, 0x00000004),
    (0x41be0c, 0x00000008),
    (0x41be10, 0x0e3b8bc7),
    (0x41be14, 0x00000000),
    (0x41be18, 0x00000000),
    (0x41be3c, 0x00100401),
    (0x41be40, 0x00100401),
    (0x41be44, 0x00100401),
    (0x41be48, 0x00100401),
    (0x41be4c, 0x00100401),
    (0x41bfd4, 0x00800000),
    (0x41bfdc, 0x00000000),
    (0x41becc, 0x00000000),
    (0x408890, 0x000000ff),
    (0x408850, 0x00000004),
    (0x408878, 0x00c81603),
    (0x40887c, 0x80543432),
    (0x408880, 0x0010581e),
    (0x408884, 0x00001205),
    (0x408974, 0x000000ff),
    (0x408914, 0x00000000),
    (0x408918, 0x00000000),
    (0x40891c, 0x00000000),
    (0x408920, 0x00000000),
    (0x408924, 0x00000000),
    (0x408928, 0x00000000),
    (0x40892c, 0x00000000),
    (0x408930, 0x00000000),
    (0x408950, 0x00000000),
    (0x408954, 0x0000ffff),
    (0x408958, 0x00000034),
    (0x40895c, 0x8531a003),
    (0x408960, 0x0561985a),
    (0x408964, 0x04e15c4f),
    (0x408968, 0x02808833),
    (0x40896c, 0x01f02438),
    (0x408970, 0x00012c00),
    (0x408988, 0x08040201),
    (0x40898c, 0x80402010),
    (0x419e5c, 0x00000000),
    (0x419e58, 0x00000000),
    (0x419ed8, 0x80000f90),
    (0x419ee0, 0x0feef37a),
    (0x419ee0, 0x11111111),
    (0x419ee0, 0x24924911),
    (0x419ee0, 0x00000049),
    (0x419ee0, 0x00000000),
    (0x419ad0, 0x00000000),
    (0x419ad4, 0x0feef37a),
    (0x419ad4, 0x11111111),
    (0x419ad4, 0x24924911),
    (0x419ad4, 0x00000049),
    (0x419ad4, 0x00000000),
    (0x419ae0, 0x00000000),
    (0x419ae4, 0x0feef37a),
    (0x419ae4, 0x11111111),
    (0x419ae4, 0x24924911),
    (0x419ae4, 0x00000049),
    (0x419ae4, 0x00000000),
    (0x419af0, 0xfc000f90),
    (0x419af4, 0x0feef37a),
    (0x419af4, 0x11111111),
    (0x419af4, 0x24924911),
    (0x419af4, 0x00000049),
    (0x419af4, 0x00000000),
    (0x419af8, 0x00000000),
    (0x419afc, 0x0feef37a),
    (0x419afc, 0x11111111),
    (0x419afc, 0x24924911),
    (0x419afc, 0x00000049),
    (0x419afc, 0x00000000),
    (0x503018, 0x00000001),
    (0x418980, 0x00043210),
    (0x418984, 0x00000000),
    (0x418988, 0x00000000),
    (0x41898c, 0x00000000),
    (0x500914, 0x00000105),
    (0x500910, 0x00040005),
    (0x500918, 0x0019999a),
    (0x41bfd4, 0x0019999a),
    (0x4188ac, 0x00000002),
    (0x408850, 0x00000002),
    (0x408958, 0x00000032),
    (0x400500, 0x00010001),
    (0x400100, 0xffffffff),
    (0x40013c, 0xffffffff),
    (0x400124, 0x00000002),
    (0x409c24, 0x000e0000),
    (0x404000, 0xc0000000),
    (0x404600, 0xc0000000),
    (0x408030, 0xc0000000),
    (0x406018, 0xc0000000),
    (0x404490, 0xc0000000),
    (0x407020, 0x40000000),
    (0x405840, 0xc0000000),
    (0x405844, 0x00ffffff),
    (0x419cc0, 0x00000008),
    (0x50448c, 0xc0000000),
    (0x504c8c, 0xc0000000),
    (0x50548c, 0xc0000000),
    (0x505c8c, 0xc0000000),
    (0x50648c, 0xc0000000),
    (0x503038, 0xc0000000),
    (0x503238, 0xc0000000),
    (0x500420, 0xc0000000),
    (0x500900, 0xc0000000),
    (0x500824, 0xc0000000),
    (0x501028, 0xc0000000),
    (0x504508, 0xffffffff),
    (0x50450c, 0xffffffff),
    (0x504224, 0xc0000000),
    (0x500084, 0xc0000000),
    (0x504430, 0xc0000000),
    (0x50464c, 0x00000005),
    (0x504d08, 0xffffffff),
    (0x504d0c, 0xffffffff),
    (0x504a24, 0xc0000000),
    (0x500084, 0xc0000000),
    (0x504c30, 0xc0000000),
    (0x504e4c, 0x00000005),
    (0x505508, 0xffffffff),
    (0x50550c, 0xffffffff),
    (0x505224, 0xc0000000),
    (0x500084, 0xc0000000),
    (0x505430, 0xc0000000),
    (0x50564c, 0x00000005),
    (0x505d08, 0xffffffff),
    (0x505d0c, 0xffffffff),
    (0x505a24, 0xc0000000),
    (0x500084, 0xc0000000),
    (0x505c30, 0xc0000000),
    (0x505e4c, 0x00000005),
    (0x506508, 0xffffffff),
    (0x50650c, 0xffffffff),
    (0x506224, 0xc0000000),
    (0x500084, 0xc0000000),
    (0x506430, 0xc0000000),
    (0x50664c, 0x00000005),
    (0x502c90, 0xffffffff),
    (0x502c94, 0xffffffff),
    (0x410144, 0x40000000),
    (0x410070, 0x40000000),
    (0x410204, 0xffffffff),
    (0x410208, 0xffffffff),
    (0x410544, 0x40000000),
    (0x410470, 0x40000000),
    (0x410604, 0xffffffff),
    (0x410608, 0xffffffff),
    (0x400108, 0xffffffff),
    (0x400138, 0xffffffff),
    (0x400118, 0xffffffff),
    (0x400130, 0xffffffff),
    (0x40011c, 0xffffffff),
    (0x400134, 0xffffffff),
    (0x400054, 0x2c350f63),
];
